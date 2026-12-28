#!/usr/bin/env python3
"""Run isolated cases on one 2P1D group: a Unified KV pair plus a standalone P2.

pd_dsv4_run/PLAN_p2_import_handoff.md. Derived from scripts3m/run_case_3m.py
(deployment ukv-store): P1 and D are PP2 x TP4 over hosts A and B (P on GPU
0-3, D on GPU 4-7, stage k on host k), P2 is PP2 x TP4 on host C. Runs on A.

Each case: GPU-idle check on A, B, C -> store on A -> MPS on A, B -> D and P1
halves on A and B, P2 on C -> p2i_proxy -> peer-fetch warmup (direct) and one
imported request (opens the P1 <- P2 NIXL handshake) -> hooks -> 1 Hz samplers
(P1/D and P2) -> AIPerf `inferencex-agentx-mvp` (skipped when the duration is
0) -> teardown and GPU-free wait on all three hosts.

Env: PAIR_A (this host), PAIR_B, PAIR_C, PAIR_B_SSH_PORT, PAIR_C_SSH_PORT,
AGX_ROOT, the UKV_* knobs of start_3m.sh and start_p2.sh, AGX_IMPORT_POLICY
(none | all | followup, default followup), AGX_REQUEST_TIMEOUT (default 3600),
AGX_STORE_POOL (default "600 GB").
"""

import argparse
import contextlib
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
# AIPerf resolves the tokenizer as a Hub id from HF_HOME in offline mode.
TOKENIZER = "sgl-project/DeepSeek-V4-Flash-FP8"
SERVED_MODEL = "dsv4-flash"
MPS_PIPE = "/tmp/ukv-mps/pipe"
MPS_LOG = "/tmp/ukv-mps/log"
MODE_ENV = {"UKV_ENABLE": "1", "UKV_LAYOUT": "pp", "UKV_PP": "2", "UKV_TP": "4"}
A_IP = os.environ["PAIR_A"]
B_IP = os.environ["PAIR_B"]
C_IP = os.environ["PAIR_C"]
P_PORT = int(os.environ.get("UKV_P_PORT", "8100"))
D_PORT = int(os.environ.get("UKV_D_PORT", "8200"))
P2_PORT = int(os.environ.get("UKV_P2_PORT", "8100"))
PROXY_PORT = int(os.environ.get("AGX_PROXY_PORT", "8192"))
# Env handed to the remote halves (the launchers derive the rest).
REMOTE_ENV_KEYS = (
    "MODEL_PATH",
    "VLLM_PYTHON",
    "HF_HUB_OFFLINE",
    "HF_HOME",
    "VLLM_NO_USAGE_STATS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "PAIR_A",
    "PAIR_B",
    "PAIR_C",
    "PAIR_B_SSH_PORT",
    "AGX_ROOT",
)
GPU_QUERY = "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"


def _ssh(host: str, port: str) -> list[str]:
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "ServerAliveInterval=30",
        "-p",
        port,
        f"root@{host}",
    ]


class Remote:
    """One remote host: its engine roles, launcher and log suffix."""

    def __init__(self, tag: str, host: str, port: str, roles: dict[str, list[str]]):
        self.tag, self.host, self.ssh = tag, host, _ssh(host, port)
        # role -> launcher argv (relative to the scripts dir)
        self.roles = roles

    def run(
        self,
        command: str,
        timeout: float = 120.0,
        check: bool = False,
        stdin: str | None = None,
    ) -> str:
        result = subprocess.run(
            self.ssh + [command],
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=check,
        )
        return result.stdout

    def log(self, role: str) -> str:
        return f"{role}_{self.tag}.log"

    def start(self, case: Path, env: dict, scripts: Path, extra: dict) -> None:
        exports = {
            k: env[k] for k in env if k.startswith("UKV_") or k in REMOTE_ENV_KEYS
        }
        exports.update(extra)
        script = "".join(
            f"export {k}={shlex.quote(v)}\n" for k, v in sorted(exports.items())
        )
        env_file = f"env_{self.tag}.sh"
        self.run(
            f"mkdir -p {case} && cat > {case}/{env_file}", stdin=script, check=True
        )
        for role, (launcher, *launcher_args) in self.roles.items():
            command = shlex.join([str(scripts / launcher), *launcher_args])
            self.run(
                f"cd {case} && source {env_file} && : > {self.log(role)} && "
                f"(setsid bash {command} >> {self.log(role)} 2>&1 < /dev/null & "
                f"echo $! > {case}/{self.tag}_{role}.pgid)",
                check=True,
            )

    def sessions(self, case: Path) -> str:
        return " ".join(
            f"$(cat {case}/{self.tag}_{role}.pgid 2>/dev/null)" for role in self.roles
        )

    def alive(self, case: Path) -> bool:
        checks = " && ".join(
            f"kill -0 $(cat {case}/{self.tag}_{role}.pgid) 2>/dev/null"
            for role in self.roles
        )
        return "alive" in self.run(f"{checks} && echo alive")

    def follow(self, case: Path, local_names: dict[str, str]) -> list[subprocess.Popen]:
        """Append the remote logs to local files, whole lines per write."""
        followers = []
        for role in self.roles:
            command = (
                f'{shlex.join(self.ssh)} "tail -n +1 -F {case}/{self.log(role)}" '
                f"| awk '{{print; fflush()}}' >> {case}/{local_names[role]}"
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

    def stop(self, case: Path, grace: int = 90) -> None:
        """TERM the session leaders, KILL what is left after the grace period.

        A group-wide signal would also hit the workers and peer-fetch children
        mid-operation, which faults their teardown.
        """
        sessions = self.sessions(case)
        self.run(
            f"for s in {sessions}; do kill -TERM $s 2>/dev/null; done; "
            f"for i in $(seq {grace}); do left=0; for s in {sessions}; do "
            f"pgrep -s $s >/dev/null && left=1; done; "
            f"[ $left = 0 ] && break; sleep 1; done; "
            f"for s in {sessions}; do pkill -KILL -s $s 2>/dev/null; done; "
            f'pkill -f "tail -n \\+1 -F {case}/" 2>/dev/null; true',
            timeout=grace + 60,
        )

    def pull_logs(self, case: Path) -> bool:
        names = " ".join(
            [self.log(role) for role in self.roles] + [f"env_{self.tag}.sh"]
        )
        pulled = subprocess.run(
            f'{shlex.join(self.ssh)} "tar -C {case} -cf - {names}" | tar -C {case} -xf -',
            shell=True,
            check=False,
        )
        return pulled.returncode == 0

    def gpu_used(self) -> list[float]:
        return [float(v) for v in self.run(GPU_QUERY).split()]


B = Remote(
    "b",
    B_IP,
    os.environ.get("PAIR_B_SSH_PORT", "22"),
    {"decode": ["start_3m.sh", "decode"], "prefill": ["start_3m.sh", "prefill"]},
)
C = Remote("c", C_IP, os.environ.get("PAIR_C_SSH_PORT", "22"), {"p2": ["start_p2.sh"]})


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
    # Append mode: followed remote lines land in the same file.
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
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)


def _wait_services(
    engines: list[subprocess.Popen], case: Path, timeout: float = 2400.0
) -> None:
    deadline = time.monotonic() + timeout
    checks = 0
    urls = (
        f"http://127.0.0.1:{P_PORT}/health",
        f"http://127.0.0.1:{D_PORT}/health",
        f"http://{C_IP}:{P2_PORT}/health",
    )
    while time.monotonic() < deadline:
        for process in engines:
            if process.poll() is not None:
                raise RuntimeError(
                    f"an engine on A exited during startup: {process.returncode}"
                )
        if checks % 3 == 0:
            for remote in (B, C):
                if not remote.alive(case):
                    raise RuntimeError(f"{remote.tag}'s engine exited during startup")
        checks += 1
        if all(_healthy(url) for url in urls):
            return
        time.sleep(10)
    raise TimeoutError(f"services did not become healthy in {timeout:.0f} s")


# Bounce the MPS daemon. The script goes in on stdin (bash -s): a command line
# naming nvidia-cuda-mps would match its own pkill.
_MPS_STOP_SH = (
    f"export CUDA_MPS_PIPE_DIRECTORY={MPS_PIPE} CUDA_MPS_LOG_DIRECTORY={MPS_LOG}; "
    f"[ -S {MPS_PIPE}/control ] && (echo quit | timeout 30 nvidia-cuda-mps-control "
    f">/dev/null 2>&1; sleep 3); pkill -f nvidia-cuda-mps; sleep 2; "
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
    B.run("bash -s", stdin=_MPS_STOP_SH)


def _start_mps() -> None:
    subprocess.run(
        ["bash", "-s"], input=_MPS_START_SH, text=True, check=False, capture_output=True
    )
    if not Path(MPS_PIPE, "control").exists():
        raise RuntimeError("MPS daemon did not start on A")
    B.run("bash -s", stdin=_MPS_START_SH)
    if "up" not in B.run(f"[ -S {MPS_PIPE}/control ] && echo up"):
        raise RuntimeError("MPS daemon did not start on B")


def _store(scripts: Path, env: dict, *args: str) -> None:
    subprocess.run(
        ["bash", str(scripts / "store_master_3m.sh"), *args], env=env, check=True
    )


def _post(url: str, body: dict, route: str, timeout: float = 600.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-PD-Route": route},
    )
    try:
        with opener.open(request, timeout=timeout) as response:
            response.read()
        return True
    except Exception:
        return False


def _peer_fetch_warmup(decode_log: Path, ranks: int, timeout: float = 600.0) -> int:
    """Send short direct requests until every decode rank's peer fetch is READY."""
    deadline = time.monotonic() + timeout
    sent = 0
    while time.monotonic() < deadline:
        text = decode_log.read_text(errors="ignore")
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
            "direct",
        )
        sent += 1
        time.sleep(2)
    raise TimeoutError("peer fetch did not reach READY on every decode rank")


def _import_warmup(attempts: int = 10) -> int:
    """One imported request end to end; the first opens P1's handshake to P2."""
    for attempt in range(1, attempts + 1):
        if _post(
            f"http://127.0.0.1:{PROXY_PORT}/v1/completions",
            {
                "model": SERVED_MODEL,
                "prompt": "Unified KV import warmup.",
                "max_tokens": 16,
                "temperature": 0,
            },
            "import",
        ):
            return attempt
        time.sleep(5)
    raise RuntimeError("no imported request succeeded")


def _gpu_used() -> list[list[float]]:
    local = subprocess.run(
        GPU_QUERY.split(), capture_output=True, text=True, check=False
    ).stdout.split()
    return [[float(v) for v in local], B.gpu_used(), C.gpu_used()]


def _check_gpus_idle() -> None:
    # A host agent keeps ~68 MiB on every GPU; anything above 2 GiB is a process.
    used = _gpu_used()
    if any(len(h) != 8 or any(v >= 2048 for v in h) for h in used):
        raise RuntimeError(f"GPUs not idle before the case: A, B, C = {used}")


def _wait_gpu_free(timeout: float = 300.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        used = _gpu_used()
        if all(len(h) == 8 and all(v < 2048 for v in h) for h in used):
            return
        time.sleep(5)
    raise RuntimeError("GPU processes remained after teardown")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sampler(args, scripts, case, env, name, p_host, p_port, d_host, d_port, ssh):
    command = [
        args.client_python,
        str(scripts / "kv_sampler.py"),
        "--prefill-host",
        p_host,
        "--prefill-port",
        str(p_port),
        "--decode-host",
        d_host,
        "--decode-port",
        str(d_port),
        "--remote-gpu-ssh",
        shlex.join(ssh),
        "--interval",
        "1",
        "--duration",
        str(args.sampler_duration),
        "--output",
        str(case / f"{name}.jsonl"),
    ]
    return _start(command, case / f"{name}_sampler.log", env, case)


def run_case(args: argparse.Namespace, parallel: int, duration: int, run_root: Path):
    scripts = Path(args.scripts_dir).resolve()
    policy = os.environ.get("AGX_IMPORT_POLICY", "followup")
    case = run_root / f"p2i_{policy}_p{parallel}"
    case.mkdir(parents=True, exist_ok=False)

    env = os.environ.copy()
    hosts = f"127.0.0.1,localhost,{A_IP},{B_IP},{C_IP}"
    env.update(
        {
            "MODEL_PATH": args.model_path,
            "VLLM_PYTHON": args.vllm_python,
            "HF_HUB_OFFLINE": "1",
            "HF_HOME": args.hf_home,
            "VLLM_NO_USAGE_STATS": "1",
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "no_proxy": hosts,
            "NO_PROXY": hosts,
            "UKV_STORE": "1",
            "UKV_NODE_RANK": "0",
            # Session headers for --import followup (and subagent parents).
            "AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID": "1",
            **MODE_ENV,
        }
    )
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        env.pop(key, None)
    for key in ("all_proxy", "ALL_PROXY"):
        env.pop(key, None)
    pool = env.get("AGX_STORE_POOL", "600 GB")
    request_timeout = float(env.get("AGX_REQUEST_TIMEOUT", "3600"))
    followers: list[subprocess.Popen] = []
    remotes_started: list[Remote] = []
    engines: list[subprocess.Popen] = []
    helpers: list[subprocess.Popen] = []
    sinks: list[IO] = []
    status = {
        "deployment": "ukv-store-2p1d-import",
        "import_policy": policy,
        "parallel": parallel,
        "duration": duration,
        "hosts": {"A": A_IP, "B": B_IP, "C": C_IP},
        "status": "starting",
        "case_start_wall": time.time(),
        "env_overrides": {
            k: env[k] for k in sorted(env) if k.startswith(("UKV_", "AGX_"))
        },
        "store_pool": pool,
        "request_timeout_s": request_timeout,
        "vllm_python": args.vllm_python,
    }
    try:
        _check_gpus_idle()
        if env.get("UKV_MPS", "1") == "1":
            _start_mps()
        # A store left by an earlier case would leak its keys into this one.
        _store(scripts, env, "--stop")
        _store(scripts, env, str(case / "store"), pool)
        if env.get("UKV_P2_STORE") == "1":
            # store_master_3m.sh configures A and B only; P2's client differs
            # only in its own address.
            config = json.loads(Path("/tmp/mooncake_3m.json").read_text())
            config["local_hostname"] = C_IP
            C.run("cat > /tmp/mooncake_3m.json", stdin=json.dumps(config), check=True)
        for role in ("decode", "prefill"):
            process, sink = _start(
                ["bash", str(scripts / "start_3m.sh"), role],
                case / f"{role}.log",
                env,
                case,
            )
            engines.append(process)
            sinks.append(sink)
        (case / "p2.log").write_text("")
        remotes_started = [B, C]
        B.start(case, env, scripts, {"UKV_NODE_RANK": "1"})
        C.start(case, env, scripts, {})
        followers = B.follow(case, {"decode": "decode.log", "prefill": "prefill.log"})
        followers += C.follow(case, {"p2": "p2.log"})
        _wait_services(engines, case)
        status["services_ready_wall"] = time.time()

        proxy_command = [
            args.vllm_python,
            str(scripts / "p2i_proxy.py"),
            "--port",
            str(PROXY_PORT),
            "--p1",
            f"127.0.0.1:{P_PORT}",
            "--d",
            f"127.0.0.1:{D_PORT}",
            "--p2",
            f"{C_IP}:{P2_PORT}",
            "--import",
            policy,
            "--inject-thinking-high",
            "--request-log",
            str(case / "requests.jsonl"),
        ]
        proxy, sink = _start(proxy_command, case / "proxy.log", env, case)
        helpers.append(proxy)
        sinks.append(sink)
        deadline = time.monotonic() + 300
        url = f"http://127.0.0.1:{PROXY_PORT}/healthcheck"
        while time.monotonic() < deadline and not _healthy(url):
            if proxy.poll() is not None:
                raise RuntimeError(f"proxy exited during startup: {proxy.returncode}")
            time.sleep(2)
        if not _healthy(url):
            raise RuntimeError("proxy did not become ready")
        status["peer_fetch_warmup_requests"] = _peer_fetch_warmup(
            case / "decode.log", ranks=int(MODE_ENV["UKV_PP"]) * int(MODE_ENV["UKV_TP"])
        )
        status["import_warmup_attempts"] = _import_warmup()
        # Keep requests.jsonl to the benchmark's own traffic.
        if (case / "requests.jsonl").exists():
            (case / "requests.jsonl").rename(case / "requests_warmup.jsonl")

        hook_env = dict(
            env,
            P_URL=f"http://127.0.0.1:{P_PORT}",
            D_URL=f"http://127.0.0.1:{D_PORT}",
            P2_URL=f"http://{C_IP}:{P2_PORT}",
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
            # Warmup can exceed an hour at high parallel; teardown stops them.
            args.sampler_duration = duration + 21600
            for name, p_host, p_port, d_host, d_port, ssh in (
                ("metrics", "127.0.0.1", P_PORT, "127.0.0.1", D_PORT, B.ssh),
                ("metrics_p2", C_IP, P2_PORT, C_IP, P2_PORT, C.ssh),
            ):
                sampler, sink = _sampler(
                    args, scripts, case, env, name, p_host, p_port, d_host, d_port, ssh
                )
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
                "262144",
                "--num-dataset-entries",
                str(parallel),
                "--hf-weka-dataset",
                str(Path(args.dataset_dir).resolve()),
                "--unsafe-override",
            ]
            status["command"] = command
            status["client_start_wall"] = time.time()
            (case / "status.json").write_text(json.dumps(status, indent=2))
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
        (case / "status.json").write_text(json.dumps(status, indent=2))
        for process in reversed(helpers):
            _stop(process)
        # TERM the head's API servers first, then the remote sessions, so no
        # stage waits on a peer stage that is already gone.
        for process in engines:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
        for remote in remotes_started:
            remote.stop(case)
        deadline = time.monotonic() + 240.0
        for process in engines:
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=max(1.0, deadline - time.monotonic()))
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        for follower in followers:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(follower.pid, signal.SIGTERM)
        for remote in remotes_started:
            status[f"{remote.tag}_logs_copied"] = remote.pull_logs(case)
        for sink in sinks:
            sink.close()
        try:
            _store(scripts, env, "--stop")
        except subprocess.CalledProcessError:
            status["store_stop_failed"] = True
        _stop_mps()
        try:
            _wait_gpu_free()
        finally:
            status["teardown_end_wall"] = time.time()
            (case / "status.json").write_text(json.dumps(status, indent=2))
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, _interrupt)


def _interrupt(signum, frame) -> None:
    raise KeyboardInterrupt(f"signal {signum}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, help="new directory for this run")
    parser.add_argument(
        "--cases",
        nargs="+",
        required=True,
        help="PARALLEL:DURATION_SECONDS, e.g. 64:1800; duration 0 = hooks only",
    )
    parser.add_argument("--scripts-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--hf-home", required=True)
    parser.add_argument("--vllm-python", required=True)
    parser.add_argument("--client-python", required=True)
    parser.add_argument(
        "--hook",
        action="append",
        help="shell command run after the warmups and before AIPerf (repeatable); "
        "env: P_URL, D_URL, P2_URL, PROXY_URL, CASE_DIR",
    )
    args = parser.parse_args()

    digest = _sha256(Path(args.dataset_dir) / "traces.jsonl")
    if digest != DATASET_SHA256:
        raise SystemExit(f"traces.jsonl sha256 mismatch: {digest}")
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    run_root = Path(args.run_root).resolve()
    run_root.mkdir(parents=True, exist_ok=False)
    for value in args.cases:
        parallel, duration = value.split(":")
        run_case(args, int(parallel), int(duration), run_root)


if __name__ == "__main__":
    main()
