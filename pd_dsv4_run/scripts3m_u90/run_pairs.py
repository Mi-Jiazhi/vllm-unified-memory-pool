#!/usr/bin/env python3
# ruff: noqa: E501, SIM105
"""64-card Unified KV + MTP 4P4D AgentX run, driven from the head host.

Four host pairs each run one mode-3 P/D deployment (P and D PP2 x TP4, stage k on
host k, Unified KV peer fetch within the pair) through pair_up.sh: store, MPS,
engines, pair proxy, smoke_3m.py, then pair_hold.sh samples the pair and holds it
until this script touches its STOP file. Once every pair is READY, a front proxy
on this host (ukv_pair_proxy.py --sticky-prefill --pair-decode) pins each AgentX
session to one pair, and one AIPerf client runs `inferencex-agentx-mvp` against
it with the 12-node report's settings (seed 42, thinking high, window + 600 s
grace, request timeout 10,800 s, session headers from the correlation id).

Usage: run_4p4d.py --tag TAG --parallel 128 --duration 1800 [--tree ppbmtp2]
                   [--mode-env common_nomtp.env]
Writes RUN_ROOT/TAG/ here and RUN_ROOT/TAG/pair_<name>/ on each pair's A host.

run_pairs.py (ctb A/B): the same with --pairs NAME:A:B ... in place of the four
fixed pairs and --front-port, so several runs, each on its pair's A host, can
compare trees side by side. --burst adds AIPerf's --burst-phase-starts (every
lane's first request at the WARMUP and the PROFILING start).

--shared-store-host IP runs one Mooncake master on this host (IP:50061) for every
pair, as the native 4P4D runs share one store: each pair's store_master_3m.sh then
registers its own pool with it, so any P loads any session's prefix.
--prefill-routing round_robin (with a shared store) sends each request to the next
P like the native runs' proxy instead of pinning sessions to pairs; D still
follows its P's pair.
"""

import argparse
import json
import os
import resource
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

AGX = "/dockerdata/ukv3m/agentx_repro"
SCRIPTS = f"{AGX}/scripts3m"
RUN_ROOT = f"{AGX}/runs4p4d"
CLIENT_PY = f"{AGX}/aiperf-venv/bin/python"
VLLM_PY = "/dockerdata/ukv3m/venv/bin/python"
DATASET_DIR = (
    "/dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/"
    "snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740"
)
MODEL_KINDS = {
    "dsv4": ("sgl-project/DeepSeek-V4-Flash-FP8", "dsv4-flash", 262144, True),
    "glm51": ("zai-org/GLM-5.1-FP8", "glm-5.1", 200000, False),
}
TOKENIZER = "sgl-project/DeepSeek-V4-Flash-FP8"
SERVED_MODEL = "dsv4-flash"
PAIRS = (  # name, A (stage 0, API servers), B
    ("pa", "28.12.129.54", "28.12.128.59"),
    ("pc", "28.12.129.189", "28.12.24.137"),
    ("pd", "28.12.128.93", "28.12.130.4"),
    ("pe", "28.12.25.175", "28.12.25.81"),
)
P_PORT, P2_PORT, D_PORT, FRONT_PORT = 8100, 8101, 8200, 8300
HELPER_PAIRS: tuple = ()
SHARED_MASTER_PORT = 50061
MOONCAKE_DIR = "/dockerdata/ukv3m/venv/lib/python3.12/site-packages/mooncake"
SSH = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=no",
    "-o",
    "UserKnownHostsFile=/dev/null",
    "-o",
    "LogLevel=ERROR",
    "-o",
    "ConnectTimeout=10",
    "-o",
    "ServerAliveInterval=30",
    "-p",
    "36022",
]


def log(message: str) -> None:
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {message}", flush=True)


def ssh(host: str, command: str, timeout: float = 120.0) -> str:
    result = subprocess.run(
        SSH + [f"root@{host}", command], capture_output=True, text=True, timeout=timeout
    )
    return result.stdout


def healthy(url: str, timeout: float = 3.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as response:
            return response.status == 200
    except OSError:
        return False


def post(url: str, body: dict, headers: dict, timeout: float = 900.0) -> str:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **headers},
    )
    with opener.open(request, timeout=timeout) as response:
        return response.read().decode()


def pair_dir(tag: str, name: str) -> str:
    return f"{RUN_ROOT}/{tag}/pair_{name}"


def pair_state(tag: str, name: str, a: str) -> str:
    d = pair_dir(tag, name)
    return (
        ssh(
            a,
            f"if ls {d}/FAILED_* >/dev/null 2>&1; then echo failed; "
            f'elif grep -q "all done" {d}/orchestrator.log 2>/dev/null; then echo done; '
            f"elif ls {d}/p*/*/READY >/dev/null 2>&1; then echo ready; "
            f"else echo starting; fi",
        ).strip()
        or "unreachable"
    )


def idle_gpus(host: str) -> bool:
    used = ssh(
        host, "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"
    ).split()
    return len(used) == 8 and all(float(v) < 2048 for v in used)


def port_open(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=2).close()
        return True
    except OSError:
        return False


def start_shared_master(host: str, run: Path, lease_ttl: int = 0) -> subprocess.Popen:
    if port_open(host, SHARED_MASTER_PORT):
        raise RuntimeError(
            f"{host}:{SHARED_MASTER_PORT} is already serving (a stale shared master?)"
        )
    log_file = (run / "store_master.log").open("w")
    cmd = [
        f"{MOONCAKE_DIR}/mooncake_master",
        "--rpc_address",
        host,
        "--rpc_port",
        str(SHARED_MASTER_PORT),
        "--metrics_port",
        os.environ.get("MOONCAKE_METRICS_PORT", "19003"),
    ]
    if lease_ttl > 0:
        cmd += ["--default_kv_lease_ttl", str(lease_ttl)]
    master = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    for _ in range(120):
        if port_open(host, SHARED_MASTER_PORT):
            return master
        if master.poll() is not None:
            break
        time.sleep(1)
    raise RuntimeError(
        f"shared mooncake_master on {host}:{SHARED_MASTER_PORT} did not come up"
    )


def stop_pairs(tag: str) -> None:
    for name, a, _ in PAIRS + HELPER_PAIRS:
        ssh(a, f"mkdir -p {pair_dir(tag, name)} && touch {pair_dir(tag, name)}/STOP")


def wait_pairs_done(tag: str, timeout: float = 900.0) -> dict:
    deadline = time.monotonic() + timeout
    states = {}
    while time.monotonic() < deadline:
        states = {name: pair_state(tag, name, a) for name, a, _ in PAIRS + HELPER_PAIRS}
        if all(s in ("done", "failed") for s in states.values()):
            break
        time.sleep(15)
    return states


def main() -> None:
    global PAIRS, HELPER_PAIRS, FRONT_PORT
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--parallel", type=int, default=128)
    parser.add_argument("--duration", type=int, default=1800)
    parser.add_argument("--grace", type=float, default=600.0)
    parser.add_argument("--tree", default="ppbmtp2")
    # Deployment config sourced by run_3m_mtp.sh after common.env.
    parser.add_argument("--mode-env", default="common_mtp.env")
    parser.add_argument("--ready-timeout", type=float, default=3600.0)
    parser.add_argument("--pairs", nargs="+", required=True, help="NAME:A:B")
    parser.add_argument(
        "--helper-pairs",
        nargs="*",
        default=[],
        help="NAME:A:B pure 2x Store-Prefill pairs (5P3D)",
    )
    parser.add_argument("--front-port", type=int, default=FRONT_PORT)
    parser.add_argument("--burst", action="store_true")
    parser.add_argument(
        "--front-proxy", default="ukv_pair_proxy.py", help="proxy script in scripts3m"
    )
    parser.add_argument(
        "--shared-store-host", help="this host's IP as the pairs reach it"
    )
    parser.add_argument(
        "--store-lease-ttl",
        type=int,
        default=int(os.environ.get("STORE_LEASE_TTL", "0")),
    )
    parser.add_argument(
        "--model-kind",
        choices=("dsv4", "glm51"),
        default=os.environ.get("UKV_MODEL_KIND_GROUP", "dsv4"),
    )
    parser.add_argument(
        "--prefill-routing",
        choices=("sticky", "round_robin", "least_loaded", "token_aware"),
        default="sticky",
    )
    parser.add_argument("--forward-prompt-token-ids", action="store_true")
    parser.add_argument("--decode-token-soft-cap", type=int, default=6_000_000)
    parser.add_argument("--handoff-inflight-soft-cap", type=int, default=12)
    parser.add_argument("--helper-min-tokens", type=int, default=2048)
    parser.add_argument("--helper-hop-overhead-tokens", type=int, default=100000)
    parser.add_argument("--helper-max-inflight", type=int, default=0)
    args = parser.parse_args()
    global TOKENIZER, SERVED_MODEL
    TOKENIZER, SERVED_MODEL, max_context, inject_thinking = MODEL_KINDS[args.model_kind]
    if (
        args.prefill_routing in ("round_robin", "least_loaded", "token_aware")
        or args.helper_pairs
    ) and not args.shared_store_host:
        parser.error(
            "dynamic routing / --helper-pairs needs --shared-store-host (per-pair stores miss)"
        )
    PAIRS = tuple(tuple(spec.split(":")) for spec in args.pairs)
    HELPER_PAIRS = tuple(tuple(spec.split(":")) for spec in args.helper_pairs)
    all_pairs = PAIRS + HELPER_PAIRS
    FRONT_PORT = args.front_port
    # The front proxy holds three sockets per in-flight request (client, P, D); a
    # burst start of a few hundred lanes overruns the ssh session's 1024 soft limit.
    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))

    run = Path(RUN_ROOT) / args.tag
    run.mkdir(parents=True, exist_ok=False)
    status = {
        "tag": args.tag,
        "parallel": args.parallel,
        "duration": args.duration,
        "tree": args.tree,
        "mode_env": args.mode_env,
        "front_proxy": args.front_proxy,
        "pairs": PAIRS,
        "helper_pairs": HELPER_PAIRS,
        "shared_store_host": args.shared_store_host,
        "prefill_routing": args.prefill_routing,
        "start_wall": time.time(),
        "status": "starting",
    }

    def save() -> None:
        (run / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    signal.signal(
        signal.SIGTERM,
        lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")),
    )
    front = client = master = None
    started = False
    try:
        busy = [h for _, a, b in all_pairs for h in (a, b) if not idle_gpus(h)]
        if busy:
            raise RuntimeError(f"GPUs busy on {busy}")
        shared = ""
        if args.shared_store_host:
            master = start_shared_master(
                args.shared_store_host, run, args.store_lease_ttl
            )
            shared = f"AGX_SHARED_STORE={args.shared_store_host}:{SHARED_MASTER_PORT} "
            log(
                f"shared mooncake_master up on {args.shared_store_host}:{SHARED_MASTER_PORT} (lease_ttl={args.store_lease_ttl})"
            )
        elif args.store_lease_ttl > 0:
            shared = f"STORE_LEASE_TTL={args.store_lease_ttl} "
        started = True
        for name, a, _ in PAIRS:
            d = pair_dir(args.tag, name)
            ssh(
                a,
                f"mkdir -p {d} && cd {SCRIPTS} && ({shared}UKV_TREE_NAME={args.tree} "
                f"UKV_MODE_ENV={args.mode_env} "
                f"setsid nohup bash pair_up.sh pair_{name}.env {d} {d}/STOP > {d}.out 2>&1 < /dev/null &)",
            )
        for name, a, _ in HELPER_PAIRS:
            d = pair_dir(args.tag, name)
            ssh(
                a,
                f"mkdir -p {d} && cd {SCRIPTS} && ({shared}UKV_TREE_NAME={args.tree} "
                f"UKV_MODE_ENV={args.mode_env} "
                f"setsid nohup bash pair_up_2p.sh pair_{name}.env {d} {d}/STOP > {d}.out 2>&1 < /dev/null &)",
            )
        log("pairs launched")
        deadline = time.monotonic() + args.ready_timeout
        while True:
            states = {name: pair_state(args.tag, name, a) for name, a, _ in all_pairs}
            status["pair_states"] = states
            if any(s in ("failed", "done") for s in states.values()):
                raise RuntimeError(f"a pair failed before READY: {states}")
            if all(s == "ready" for s in states.values()):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"pairs not READY: {states}")
            time.sleep(20)
        status["ready_wall"] = time.time()
        log(
            f"all pairs READY after {status['ready_wall'] - status['start_wall']:.0f} s"
        )

        a_hosts = [a for _, a, _ in PAIRS]
        h_hosts = [a for _, a, _ in HELPER_PAIRS for _ in (P_PORT, P2_PORT)]
        h_ports = [str(p) for _ in HELPER_PAIRS for p in (P_PORT, P2_PORT)]
        routing_flags = []
        if args.prefill_routing == "sticky":
            routing_flags = ["--sticky-prefill"]
        elif args.prefill_routing == "least_loaded":
            routing_flags = ["--least-loaded"]
        elif args.prefill_routing == "token_aware":
            routing_flags = [
                "--token-aware-least-loaded",
                "--decode-token-soft-cap",
                str(args.decode_token_soft_cap),
                "--handoff-inflight-soft-cap",
                str(args.handoff_inflight_soft_cap),
            ]
        helper_flags = []
        if HELPER_PAIRS:
            helper_flags = [
                "--helper-prefiller-hosts",
                *h_hosts,
                "--helper-prefiller-ports",
                *h_ports,
                "--helper-min-tokens",
                str(args.helper_min_tokens),
                "--helper-hop-overhead-tokens",
                str(args.helper_hop_overhead_tokens),
                "--helper-max-inflight",
                str(args.helper_max_inflight),
            ]
        all_a_hosts = [a for _, a, _ in all_pairs]
        front_cmd = [
            VLLM_PY,
            f"{SCRIPTS}/{args.front_proxy}",
            "--host",
            "0.0.0.0",
            "--port",
            str(FRONT_PORT),
            "--prefiller-hosts",
            *a_hosts,
            "--prefiller-ports",
            *[str(P_PORT)] * len(a_hosts),
            "--decoder-hosts",
            *a_hosts,
            "--decoder-ports",
            *[str(D_PORT)] * len(a_hosts),
            *helper_flags,
            *routing_flags,
            "--pair-decode",
            *(["--forward-prompt-token-ids"] if args.forward_prompt_token_ids else []),
            *(["--inject-thinking-high"] if inject_thinking else []),
            "--request-log",
            str(run / "requests.jsonl"),
        ]
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            HF_HOME="/dockerdata/.cache/huggingface",
            AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID="true",
            no_proxy=",".join(["127.0.0.1", "localhost"] + all_a_hosts),
            NO_PROXY=",".join(["127.0.0.1", "localhost"] + all_a_hosts),
        )
        for key in (
            "http_proxy",
            "https_proxy",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "all_proxy",
            "ALL_PROXY",
        ):
            env.pop(key, None)
        front_log = (run / "front_proxy.log").open("w", buffering=1)
        front = subprocess.Popen(
            front_cmd,
            stdout=front_log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        for _ in range(60):
            if healthy(f"http://127.0.0.1:{FRONT_PORT}/healthcheck"):
                break
            time.sleep(2)
        else:
            raise RuntimeError("front proxy did not become ready")
        # One routed request per pair end to end; logged apart from the benchmark.
        for i, (name, _, _) in enumerate(PAIRS):
            post(
                f"http://127.0.0.1:{FRONT_PORT}/v1/completions",
                {
                    "model": SERVED_MODEL,
                    "prompt": f"Front proxy check for pair {name}.",
                    "max_tokens": 16,
                    "temperature": 0,
                },
                {"X-PD-Route": f"{i},{i}"},
            )
        for h_idx in range(len(h_hosts)):
            p_target = h_idx % len(PAIRS)
            post(
                f"http://127.0.0.1:{FRONT_PORT}/v1/chat/completions",
                {
                    "model": SERVED_MODEL,
                    "messages": [
                        {
                            "role": "user",
                            "content": f"Helper {h_idx} end-to-end check. " * 80,
                        }
                    ],
                    "max_tokens": 16,
                    "temperature": 0,
                },
                {"X-PD-Route": f"h{h_idx}:{p_target},{p_target}"},
            )
        if (run / "requests.jsonl").exists():
            (run / "requests.jsonl").rename(run / "requests_check.jsonl")
        log("front proxy checked on every pair and helper")

        command = [
            CLIENT_PY,
            "-m",
            "aiperf",
            "profile",
            "--scenario",
            "inferencex-agentx-mvp",
            "--url",
            f"http://127.0.0.1:{FRONT_PORT}",
            "--endpoint-type",
            "chat",
            "--model",
            SERVED_MODEL,
            "--concurrency",
            str(args.parallel),
            "--benchmark-duration",
            str(float(args.duration)),
            "--random-seed",
            "42",
            "--use-server-token-count",
            "--artifact-dir",
            str(run / "perf_out" / "aiperf"),
            "--ui",
            "simple",
            "--tokenizer",
            TOKENIZER,
            "--request-timeout-seconds",
            "10800",
            "--benchmark-grace-period",
            str(args.grace),
            "--max-context-length",
            str(max_context),
            "--num-dataset-entries",
            str(args.parallel),
            "--hf-weka-dataset",
            DATASET_DIR,
            "--unsafe-override",
        ]
        if args.burst:
            command.append("--burst-phase-starts")
        status["command"] = command
        status["client_start_wall"] = time.time()
        status["status"] = "running"
        save()
        aiperf_log = run / "perf_out" / "aiperf" / "logs" / "aiperf.log"
        with (run / "client.log").open("w", buffering=1) as client_log:
            client = subprocess.Popen(
                command,
                cwd=run,
                stdout=client_log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            checks = 0
            while client.poll() is None:
                time.sleep(30)
                if (
                    aiperf_log.exists()
                    and "entered FAILED state" in aiperf_log.read_text(errors="ignore")
                ):
                    raise RuntimeError(
                        "AIPerf record processor failed; no records will be exported"
                    )
                checks += 1
                if checks % 4 == 0:
                    states = {
                        name: pair_state(args.tag, name, a) for name, a, _ in all_pairs
                    }
                    if any(s != "ready" for s in states.values()):
                        raise RuntimeError(
                            f"a pair left READY during the run: {states}"
                        )
        status["client_end_wall"] = time.time()
        status["client_returncode"] = client.returncode
        if client.returncode != 0:
            raise RuntimeError(f"AIPerf client exited with {client.returncode}")
        # A failed warmup request cancels the run, yet AIPerf still exits 0.
        if aiperf_log.exists() and "aborting run early" in aiperf_log.read_text(
            errors="ignore"
        ):
            raise RuntimeError("AIPerf aborted the run early (terminal warmup failure)")
        status["status"] = "completed"
    except BaseException as exc:
        status["status"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        log(status["error"])
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for process in (client, front):
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
        if started:
            stop_pairs(args.tag)
            status["pair_end_states"] = wait_pairs_done(args.tag)
        if master is not None and master.poll() is None:
            os.killpg(master.pid, signal.SIGTERM)
            try:
                master.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(master.pid, signal.SIGKILL)
        status["end_wall"] = time.time()
        save()
        log(f"end {status['status']} pairs={status.get('pair_end_states')}")


if __name__ == "__main__":
    main()
