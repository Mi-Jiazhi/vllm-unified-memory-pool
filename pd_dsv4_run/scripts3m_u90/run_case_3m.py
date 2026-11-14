#!/usr/bin/env python3
# ruff: noqa: E501, SIM105
"""Run isolated AgentX cases on one two-host pair for the three-mode comparison.

pd_dsv4_run/PLAN_agentx_pro_3modes_2node.md. Derived from scripts/run_case_2node.py;
every deployment loads the frozen headrb1 tree and runs P with
MultiConnector[Nixl, MooncakeStore] against a fresh store on A:

  native-tp8-store   UKV_ENABLE=0, split: P TP8 on A, D TP8 on B (API on B)
  native-pp2-store   UKV_ENABLE=0, pp: P and D PP2 x TP4, stage k on host k
  ukv-store          UKV_ENABLE=1, pp, as native-pp2-store plus Unified KV

Each case: GPU-idle check on both hosts -> store -> (MPS for Unified KV) -> D and
P halves on A and B -> proxy -> optional hook commands (smoke checks) -> 1 Hz
sampler -> AIPerf `inferencex-agentx-mvp` (skipped when the case duration is 0)
-> teardown and GPU-free wait on both hosts.

Env: PAIR_A (this host), PAIR_B, PAIR_B_SSH_PORT, AGX_ROOT, the UKV_* serving
knobs of start_3m.sh, AGX_REQUEST_TIMEOUT (AIPerf request timeout, default
3600), AGX_STORE_POOL (default "600 GB").
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import IO

DATASET_SHA256 = "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef"
MODEL_KINDS = {
    "pro": ("sgl-project/DeepSeek-V4-Flash-FP8", "dsv4-flash", 262144, True),
    "flash": ("sgl-project/DeepSeek-V4-Flash-FP8", "dsv4-flash", 262144, True),
    "glm51": ("zai-org/GLM-5.1-FP8", "glm-5.1", 200000, False),
}
_MK = MODEL_KINDS.get(os.environ.get("UKV_MODEL_KIND", "pro"), MODEL_KINDS["pro"])
TOKENIZER = _MK[0]
SERVED_MODEL = os.environ.get("UKV_SERVED_MODEL", _MK[1])
MAX_CONTEXT = _MK[2]
INJECT_THINKING_HIGH = _MK[3]
MPS_PIPE = "/tmp/ukv-mps/pipe"
MPS_LOG = "/tmp/ukv-mps/log"
# deployment -> (label, env)
DEPLOYMENTS = {
    "native-tp8-store": (
        "native_tp8_store",
        {"UKV_ENABLE": "0", "UKV_LAYOUT": "split", "UKV_PP": "1", "UKV_TP": "8"},
    ),
    "native-pp2-store": (
        "native_pp2tp4_store",
        {"UKV_ENABLE": "0", "UKV_LAYOUT": "pp", "UKV_PP": "2", "UKV_TP": "4"},
    ),
    "ukv-store": (
        "ukv_store",
        {"UKV_ENABLE": "1", "UKV_LAYOUT": "pp", "UKV_PP": "2", "UKV_TP": "4"},
    ),
    "ukv-2p-store": (
        "ukv_2p_store",
        {
            "UKV_ENABLE": "1",
            "UKV_PURE_STORE_P": "1",
            "UKV_MPS": "0",
            "UKV_LAYOUT": "pp",
            "UKV_PP": "2",
            "UKV_TP": "4",
        },
    ),
}
A_IP = os.environ["PAIR_A"]
B_IP = os.environ["PAIR_B"]
SSH_B = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=no",
    "-o",
    "ServerAliveInterval=30",
    "-p",
    os.environ.get("PAIR_B_SSH_PORT", "22"),
    f"root@{B_IP}",
]
P_PORT = int(os.environ.get("UKV_P_PORT", "8100"))
P2_PORT = int(os.environ.get("UKV_P2_PORT", "8101"))
D_PORT = int(os.environ.get("UKV_D_PORT", "8200"))
PROXY_PORT = int(os.environ.get("AGX_PROXY_PORT", "8192"))
# Env handed to B's halves (the launcher derives the rest itself).
B_ENV_KEYS = (
    "MODEL_PATH",
    "VLLM_PYTHON",
    "HF_HUB_OFFLINE",
    "HF_HOME",
    "VLLM_NO_USAGE_STATS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "PAIR_A",
    "PAIR_B",
    "PAIR_B_SSH_PORT",
    "AGX_ROOT",
)
GPU_QUERY = "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"


def _ssh_b(
    command: str,
    timeout: float = 120.0,
    check: bool = False,
    stdin: str | None = None,
) -> str:
    result = subprocess.run(
        SSH_B + [command],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )
    return result.stdout


def _b_roles(layout: str, pure_2p: bool = False) -> tuple[str, ...]:
    if pure_2p:
        return ("prefill", "prefill2")
    return ("decode",) if layout == "split" else ("decode", "prefill")


def _a_roles(layout: str, pure_2p: bool = False) -> tuple[str, ...]:
    if pure_2p:
        return ("prefill", "prefill2")
    return ("prefill",) if layout == "split" else ("decode", "prefill")


def _start_b(
    case: Path, env: dict, scripts: Path, layout: str, pure_2p: bool = False
) -> None:
    """Start B's halves in their own sessions."""
    exports = {
        key: env[key] for key in env if key.startswith("UKV_") or key in B_ENV_KEYS
    }
    exports["UKV_NODE_RANK"] = "1"
    script = "".join(
        f"export {key}={shlex.quote(value)}\n" for key, value in sorted(exports.items())
    )
    _ssh_b(f"mkdir -p {case} && cat > {case}/env_b.sh", stdin=script, check=True)
    for role in _b_roles(layout, pure_2p):
        _ssh_b(
            f"cd {case} && source env_b.sh && : > {role}_b.log && "
            f"(setsid bash {scripts}/start_3m.sh {role} >> {role}_b.log 2>&1 < /dev/null & "
            f"echo $! > {case}/b_{role}.pgid)",
            check=True,
        )


def _b_sessions(case: Path, layout: str, pure_2p: bool = False) -> str:
    return " ".join(
        f"$(cat {case}/b_{role}.pgid 2>/dev/null)" for role in _b_roles(layout, pure_2p)
    )


def _b_alive(case: Path, layout: str, pure_2p: bool = False) -> bool:
    checks = " && ".join(
        f"kill -0 $(cat {case}/b_{role}.pgid) 2>/dev/null"
        for role in _b_roles(layout, pure_2p)
    )
    return "alive" in _ssh_b(f"{checks} && echo alive")


def _follow_b(case: Path, layout: str, pure_2p: bool = False) -> list[subprocess.Popen]:
    """Append B's logs to this host's prefill.log / decode.log, whole lines per write.

    mawk reads a pipe in blocks unless interactive, so a burst's last lines (e.g. the
    final peer fetch READY) could sit unprocessed until more output or EOF arrived.
    """
    followers = []
    for role in _b_roles(layout, pure_2p):
        command = (
            f'{shlex.join(SSH_B)} "tail -n +1 -F {case}/{role}_b.log" '
            f"| awk -W interactive '{{print; fflush()}}' >> {case}/{role}.log"
        )
        followers.append(
            subprocess.Popen(
                ["bash", "-c", command],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        )
    return followers


def _stop_b(case: Path, layout: str, grace: int = 90, pure_2p: bool = False) -> None:
    """TERM B's engines (the session leaders), KILL what is left after the grace period.

    A group-wide signal would also hit the workers and peer-fetch children
    mid-operation, which faults their teardown.
    """
    sessions = _b_sessions(case, layout, pure_2p)
    _ssh_b(
        f"for s in {sessions}; do kill -TERM $s 2>/dev/null; done; "
        f"for i in $(seq {grace}); do left=0; for s in {sessions}; do pgrep -s $s >/dev/null && left=1; done; "
        f"[ $left = 0 ] && break; sleep 1; done; "
        f"for s in {sessions}; do pkill -KILL -s $s 2>/dev/null; done; "
        f'pkill -f "tail -n \\+1 -F {case}/" 2>/dev/null; true',
        timeout=grace + 60,
    )


def _healthy(url: str, timeout: float = 2.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as response:
            return response.status == 200
    except OSError:
        return False


def _start(
    command: list[str], log_path: Path, env: dict, cwd: Path
) -> tuple[subprocess.Popen, IO]:
    # Append mode: B's followed log lines land in the same file, and the
    # engine's own file offset would overwrite them otherwise.
    log_path.write_text("")
    sink = log_path.open("a", buffering=1)
    process = subprocess.Popen(
        command,
        cwd=cwd,
        stdout=sink,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    return process, sink


def _stop(process: subprocess.Popen | None, timeout: float = 120.0) -> None:
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    # Workers re-parented to init keep the group id; do not let them hold GPUs.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _wait_services(
    engines: list[subprocess.Popen],
    case: Path,
    layout: str,
    timeout: float = 2400.0,
    pure_2p: bool = False,
) -> None:
    d_host = B_IP if layout == "split" else "127.0.0.1"
    second_port = P2_PORT if pure_2p else D_PORT
    deadline = time.monotonic() + timeout
    checks = 0
    while time.monotonic() < deadline:
        for process in engines:
            if process.poll() is not None:
                raise RuntimeError(
                    f"an engine on A exited during startup: {process.returncode}"
                )
        if checks % 3 == 0 and not _b_alive(case, layout, pure_2p):
            raise RuntimeError("B's engine half exited during startup")
        checks += 1
        if _healthy(f"http://127.0.0.1:{P_PORT}/health") and _healthy(
            f"http://{d_host}:{second_port}/health"
        ):
            return
        time.sleep(10)
    raise TimeoutError(f"P/D services did not become healthy in {timeout:.0f} s")


# Bounce the MPS daemon on B. The script goes in on stdin (bash -s): a command
# line naming nvidia-cuda-mps would match its own pkill.
_MPS_STOP_SH = (
    f"export CUDA_MPS_PIPE_DIRECTORY={MPS_PIPE} CUDA_MPS_LOG_DIRECTORY={MPS_LOG}; "
    f"[ -S {MPS_PIPE}/control ] && (echo quit | timeout 30 nvidia-cuda-mps-control >/dev/null 2>&1; "
    f"sleep 3); pkill -f nvidia-cuda-mps; sleep 2; "
    f"rm -f {MPS_PIPE}/control {MPS_PIPE}/control_lock {MPS_PIPE}/control_privileged; true"
)
_MPS_START_SH = (
    f"{_MPS_STOP_SH}; mkdir -p {MPS_PIPE} {MPS_LOG}; "
    f"CUDA_MPS_PIPE_DIRECTORY={MPS_PIPE} CUDA_MPS_LOG_DIRECTORY={MPS_LOG} "
    f"nvidia-cuda-mps-control -d < /dev/null > /dev/null 2>&1; sleep 2"
)


def _stop_mps() -> None:
    subprocess.run(
        ["bash", "-s"], input=_MPS_STOP_SH, text=True, check=False, capture_output=True
    )
    _ssh_b("bash -s", stdin=_MPS_STOP_SH)


def _start_mps() -> None:
    subprocess.run(
        ["bash", "-s"], input=_MPS_START_SH, text=True, check=False, capture_output=True
    )
    if not Path(MPS_PIPE, "control").exists():
        raise RuntimeError("MPS daemon did not start on A")
    _ssh_b("bash -s", stdin=_MPS_START_SH)
    if "up" not in _ssh_b(f"[ -S {MPS_PIPE}/control ] && echo up"):
        raise RuntimeError("MPS daemon did not start on B")


def _store(scripts: Path, env: dict, *args: str) -> None:
    subprocess.run(
        ["bash", str(scripts / "store_master_3m.sh"), *args], env=env, check=True
    )


def _post(url: str, body: dict, timeout: float = 600.0) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with opener.open(request, timeout=timeout) as response:
            response.read()
    except Exception:
        pass


def _peer_fetch_warmup(decode_log: Path, ranks: int, timeout: float = 600.0) -> int:
    """Send short requests until every decode rank's peer-fetch session is READY."""
    deadline = time.monotonic() + timeout
    sent = 0
    while time.monotonic() < deadline:
        text = decode_log.read_text(errors="ignore")
        # Worker_TP<i>, or Worker_PP<k>_TP<i> under pipeline parallelism.
        ready = {
            m.group(1)
            for line in text.splitlines()
            if "peer fetch READY" in line
            for m in [re.search(r"(Worker_(?:PP\d+_)?TP\d+)", line)]
            if m
        }
        if len(ready) >= ranks:
            return sent
        _post(
            f"http://127.0.0.1:{PROXY_PORT}/v1/completions",
            {
                "model": SERVED_MODEL,
                "prompt": "Unified KV peer fetch warmup.",
                "max_tokens": 16,
                "temperature": 0,
            },
        )
        sent += 1
        time.sleep(2)
    raise TimeoutError("peer fetch did not reach READY on every decode rank")


def _gpu_used() -> tuple[list[float], list[float]]:
    local = subprocess.run(
        GPU_QUERY.split(), capture_output=True, text=True, check=False
    ).stdout.split()
    remote = _ssh_b(GPU_QUERY).split()
    return [float(v) for v in local], [float(v) for v in remote]


def _check_gpus_idle() -> None:
    # A host agent keeps ~68 MiB on every GPU; anything above 2 GiB is a process.
    local, remote = _gpu_used()
    if len(local) != 8 or len(remote) != 8 or any(v >= 2048 for v in local + remote):
        raise RuntimeError(f"GPUs not idle before the case: A={local} B={remote}")


def _wait_gpu_free(timeout: float = 300.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        local, remote = _gpu_used()
        if (
            len(local) == 8
            and len(remote) == 8
            and all(v < 2048 for v in local + remote)
        ):
            return
        time.sleep(5)
    raise RuntimeError("GPU processes remained after teardown")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_case(
    args: argparse.Namespace, parallel: int, duration: int, run_root: Path
) -> None:
    scripts = Path(args.scripts_dir).resolve()
    label, mode_env = DEPLOYMENTS[args.deployment]
    ukv = mode_env["UKV_ENABLE"] == "1"
    pure_2p = mode_env.get("UKV_PURE_STORE_P") == "1"
    layout = mode_env["UKV_LAYOUT"]
    case = run_root / f"{label}_p{parallel}"
    case.mkdir(parents=True, exist_ok=False)

    env = os.environ.copy()
    env.update(
        {
            "MODEL_PATH": args.model_path,
            "VLLM_PYTHON": args.vllm_python,
            "HF_HUB_OFFLINE": "1",
            "HF_HOME": args.hf_home,
            "VLLM_NO_USAGE_STATS": "1",
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "no_proxy": f"127.0.0.1,localhost,{A_IP},{B_IP}",
            "NO_PROXY": f"127.0.0.1,localhost,{A_IP},{B_IP}",
            "UKV_STORE": "1",
            "UKV_NODE_RANK": "0",
            **mode_env,
        }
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
    pool = env.get("AGX_STORE_POOL", "600 GB")
    request_timeout = float(env.get("AGX_REQUEST_TIMEOUT", "3600"))
    followers: list[subprocess.Popen] = []
    b_started = False
    engines: list[subprocess.Popen] = []
    helpers: list[subprocess.Popen] = []
    sinks: list[IO] = []
    status = {
        "deployment": args.deployment,
        "label": label,
        "parallel": parallel,
        "duration": duration,
        "pair": {"A": A_IP, "B": B_IP},
        "status": "starting",
        "case_start_wall": time.time(),
        "env_overrides": {
            key: env[key] for key in sorted(env) if key.startswith(("UKV_", "AGX_"))
        },
        "store_pool": pool,
        "request_timeout_s": request_timeout,
        "vllm_python": args.vllm_python,
    }
    try:
        _check_gpus_idle()
        if (ukv and not pure_2p and env.get("UKV_MPS", "1") == "1") or env.get(
            "UKV_FORCE_MPS"
        ) == "1":
            _start_mps()
        # A store left by an earlier case would leak its keys into this one.
        _store(scripts, env, "--stop")
        _store(scripts, env, str(case / "store"), pool)
        for role in _a_roles(layout, pure_2p):
            process, sink = _start(
                ["bash", str(scripts / "start_3m.sh"), role],
                case / f"{role}.log",
                env,
                case,
            )
            engines.append(process)
            sinks.append(sink)
        if layout == "split":
            (case / "decode.log").write_text("")
        b_started = True
        _start_b(case, env, scripts, layout, pure_2p)
        followers = _follow_b(case, layout, pure_2p)
        _wait_services(engines, case, layout, pure_2p=pure_2p)
        status["services_ready_wall"] = time.time()

        d_host = B_IP if layout == "split" else "127.0.0.1"
        if pure_2p:
            # Warm up both pure store prefillers directly; no pair decode proxy needed.
            for p_port in (P_PORT, P2_PORT):
                _post(
                    f"http://127.0.0.1:{p_port}/v1/completions",
                    {
                        "model": SERVED_MODEL,
                        "prompt": "Pure store prefiller warmup.",
                        "max_tokens": 1,
                        "temperature": 0,
                    },
                )
        else:
            proxy_command = [
                args.vllm_python,
                str(scripts / "ukv_proxy.py"),
                "--port",
                str(PROXY_PORT),
                "--prefiller-hosts",
                "127.0.0.1",
                "--prefiller-ports",
                str(P_PORT),
                "--decoder-hosts",
                d_host,
                "--decoder-ports",
                str(D_PORT),
                *(["--inject-thinking-high"] if INJECT_THINKING_HIGH else []),
                "--request-log",
                str(case / "requests.jsonl"),
            ]
            if not ukv:
                proxy_command.append("--no-require-unified-kv-handoff")
            proxy, sink = _start(proxy_command, case / "proxy.log", env, case)
            helpers.append(proxy)
            sinks.append(sink)
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline and not _healthy(
                f"http://127.0.0.1:{PROXY_PORT}/healthcheck"
            ):
                if proxy.poll() is not None:
                    raise RuntimeError(
                        f"proxy exited during startup: {proxy.returncode}"
                    )
                time.sleep(2)
            if not _healthy(f"http://127.0.0.1:{PROXY_PORT}/healthcheck"):
                raise RuntimeError("proxy did not become ready")
            if ukv:
                status["peer_fetch_warmup_requests"] = _peer_fetch_warmup(
                    case / "decode.log",
                    ranks=int(mode_env["UKV_PP"]) * int(mode_env["UKV_TP"]),
                )
            else:
                # Opens the P/D NIXL handshake before any timed request.
                _post(
                    f"http://127.0.0.1:{PROXY_PORT}/v1/completions",
                    {
                        "model": SERVED_MODEL,
                        "prompt": "NIXL handshake warmup.",
                        "max_tokens": 16,
                        "temperature": 0,
                    },
                )
            # Keep requests.jsonl to the benchmark's own traffic.
            if (case / "requests.jsonl").exists():
                (case / "requests.jsonl").rename(case / "requests_warmup.jsonl")

        hook_env = dict(
            env,
            P_URL=f"http://127.0.0.1:{P_PORT}",
            D_URL=f"http://{d_host}:{P2_PORT if pure_2p else D_PORT}",
            PROXY_URL=f"http://127.0.0.1:{PROXY_PORT}",
            CASE_DIR=str(case),
        )
        status["hooks"] = []
        for index, hook in enumerate(args.hook or []):
            with (case / f"hook{index}.log").open("w", buffering=1) as hook_log:
                result = subprocess.run(
                    ["bash", "-c", hook],
                    cwd=case,
                    stdout=hook_log,
                    stderr=subprocess.STDOUT,
                    env=hook_env,
                )
            status["hooks"].append({"command": hook, "returncode": result.returncode})
            if result.returncode != 0:
                raise RuntimeError(
                    f"hook {index} failed with {result.returncode}: {hook}"
                )
        if (case / "requests.jsonl").exists():
            (case / "requests.jsonl").rename(case / "requests_hooks.jsonl")

        if duration > 0:
            sampler_command = [
                args.client_python,
                str(scripts / "kv_sampler.py"),
                "--prefill-port",
                str(P_PORT),
                "--decode-port",
                str(D_PORT),
                "--decode-host",
                d_host,
                "--remote-gpu-ssh",
                shlex.join(SSH_B),
                "--interval",
                "1",
                # Warmup can exceed an hour at high parallel; teardown stops the sampler.
                "--duration",
                str(duration + 21600),
                "--output",
                str(case / "metrics.jsonl"),
            ]
            sampler, sink = _start(sampler_command, case / "sampler.log", env, case)
            helpers.append(sampler)
            sinks.append(sink)

            command = [
                args.client_python,
                "-m",
                "aiperf",
                "profile",
                "--scenario",
                "inferencex-agentx-mvp",
                "--url",
                f"http://127.0.0.1:{PROXY_PORT}",
                "--endpoint-type",
                "chat",
                "--model",
                SERVED_MODEL,
                "--concurrency",
                str(parallel),
                "--benchmark-duration",
                str(float(duration)),
                "--random-seed",
                "42",
                "--use-server-token-count",
                "--artifact-dir",
                str(case / "perf_out" / "aiperf"),
                "--ui",
                "simple",
                "--tokenizer",
                TOKENIZER,
                "--request-timeout-seconds",
                str(request_timeout),
                "--benchmark-grace-period",
                "600.0",
                "--max-context-length",
                str(MAX_CONTEXT),
                "--num-dataset-entries",
                str(parallel),
                "--hf-weka-dataset",
                str(Path(args.dataset_dir).resolve()),
                "--unsafe-override",
            ]
            status["command"] = command
            status["client_start_wall"] = time.time()
            (case / "status.json").write_text(
                json.dumps(status, indent=2), encoding="utf-8"
            )
            with (case / "client.log").open("w", buffering=1) as client_log:
                result = subprocess.run(
                    command,
                    cwd=case,
                    stdout=client_log,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
            status["client_end_wall"] = time.time()
            status["client_returncode"] = result.returncode
            if result.returncode != 0:
                raise RuntimeError(f"AIPerf client exited with {result.returncode}")
        status["status"] = "completed"
    except BaseException as exc:
        status["status"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        # A second Ctrl-C must not abandon engines mid-teardown.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        (case / "status.json").write_text(
            json.dumps(status, indent=2), encoding="utf-8"
        )
        for process in reversed(helpers):
            _stop(process)
        # TERM the head's API servers first, then B's sessions, so neither
        # stage waits on a peer stage that is already gone.
        for process in engines:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
        if b_started:
            _stop_b(case, layout, pure_2p=pure_2p)
        deadline = time.monotonic() + 240.0
        for process in engines:
            try:
                process.wait(timeout=max(1.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        for follower in followers:
            try:
                os.killpg(follower.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        if b_started:
            names = " ".join(f"{role}_b.log" for role in _b_roles(layout, pure_2p))
            pulled = subprocess.run(
                f'{shlex.join(SSH_B)} "tar -C {case} -cf - {names} env_b.sh" | tar -C {case} -xf -',
                shell=True,
                check=False,
            )
            status["b_logs_copied"] = pulled.returncode == 0
        for sink in sinks:
            sink.close()
        try:
            _store(scripts, env, "--stop")
        except subprocess.CalledProcessError:
            status["store_stop_failed"] = True
        if (ukv and not pure_2p) or env.get("UKV_FORCE_MPS") == "1":
            _stop_mps()
        try:
            _wait_gpu_free()
        finally:
            status["teardown_end_wall"] = time.time()
            (case / "status.json").write_text(
                json.dumps(status, indent=2), encoding="utf-8"
            )
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, _interrupt)


def _interrupt(signum, frame) -> None:
    raise KeyboardInterrupt(f"signal {signum}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-root", required=True, help="new directory for this run (must not exist)"
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        required=True,
        help="PARALLEL:DURATION_SECONDS, e.g. 64:1800; duration 0 = hooks only",
    )
    parser.add_argument("--scripts-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--model-path", required=True)
    parser.add_argument(
        "--dataset-dir",
        required=True,
        help="cc-traces-weka-062126-256k snapshot dir with traces.jsonl",
    )
    parser.add_argument(
        "--hf-home", required=True, help="HF_HOME that caches the tokenizer Hub id"
    )
    parser.add_argument("--vllm-python", required=True)
    parser.add_argument(
        "--client-python",
        required=True,
        help="python that has aiperf==0.12.0 installed",
    )
    parser.add_argument("--deployment", choices=sorted(DEPLOYMENTS), required=True)
    parser.add_argument(
        "--hook",
        action="append",
        help="shell command run after the proxy is up and before AIPerf (repeatable); "
        "env: P_URL, D_URL, PROXY_URL, CASE_DIR",
    )
    args = parser.parse_args()

    digest = _sha256(Path(args.dataset_dir) / "traces.jsonl")
    if digest != DATASET_SHA256:
        raise SystemExit(f"traces.jsonl sha256 mismatch: {digest}")
    # The sweep's SIGTERM becomes a normal exit so the current case tears down.
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    run_root = Path(args.run_root).resolve()
    run_root.mkdir(parents=True, exist_ok=False)
    for value in args.cases:
        parallel, duration = value.split(":")
        run_case(args, int(parallel), int(duration), run_root)


if __name__ == "__main__":
    main()
