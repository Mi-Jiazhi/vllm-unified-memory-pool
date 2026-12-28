#!/usr/bin/env python3
"""Run one AgentX case on a 1P1D pair (single-host TP8 P and D) of the
speculative-decoding comparison; runs on the P host.

GPU-idle check on both hosts -> Mooncake store on P's host (P_STORE=1) -> P and
D (start_spec.sh) -> reference proxy (mc_proxy.py, thinking=high) -> P/D
handshake -> /metrics snapshot -> 1 Hz sampler -> AIPerf
`inferencex-agentx-mvp` with --burst-phase-starts -> /metrics snapshot ->
teardown, D's log copied next to P's.

Env: AGX_ROOT; start_spec.sh knobs (SPEC_*, D_*, P_STORE, RETENTION) are passed
through to both instances.
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import IO, List, Optional, Tuple

TOKENIZER = 'sgl-project/DeepSeek-V4-Flash-FP8'
SERVED_MODEL = 'dsv4-pro'
PROXY_PORT = 8192
P_PORT, P_BOOTSTRAP, D_PORT = 8100, 8998, 8200
GPU_QUERY = 'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits'
PASS_PREFIXES = ('SPEC_', 'D_', 'P_STORE', 'P_GPU_MEM_UTIL', 'RETENTION', 'MAIN_', 'HF_OVERRIDES',
                 'GC_FREEZE_INTERVAL', 'RUNNER_V2')


def _ssh(ip: str) -> List[str]:
    return ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=/dev/null',
            '-o', 'LogLevel=ERROR', '-o', 'ServerAliveInterval=30', '-p', '36022', f'root@{ip}']


def _run_ssh(ip: str, command: str, timeout: float = 120.0, check: bool = False,
             stdin: Optional[str] = None) -> str:
    result = subprocess.run(_ssh(ip) + [command], input=stdin, capture_output=True, text=True,
                            timeout=timeout, check=check)
    return result.stdout


def _healthy(url: str, timeout: float = 2.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as response:
            return response.status == 200
    except OSError:
        return False


def _get(url: str, timeout: float = 10.0) -> str:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as response:
        return response.read().decode()


def _post(url: str, body: dict, timeout: float = 600.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
    try:
        with opener.open(request, timeout=timeout) as response:
            response.read()
            return response.status == 200
    except Exception:
        return False


def _gpus_free(hosts: List[str]) -> bool:
    # A host agent keeps ~68 MiB on every GPU; anything above 2 GiB is a process.
    for host in hosts:
        values = [float(v) for v in _run_ssh(host, GPU_QUERY).split()]
        if len(values) != 8 or any(v >= 2048 for v in values):
            return False
    return True


def _start(command: List[str], log_path: Path, env: dict, cwd: Path) -> Tuple[subprocess.Popen, IO]:
    sink = log_path.open('w', buffering=1)
    process = subprocess.Popen(command, cwd=cwd, stdout=sink, stderr=subprocess.STDOUT, env=env,
                               start_new_session=True)
    return process, sink


def _stop(process: Optional[subprocess.Popen], timeout: float = 120.0) -> None:
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


class Part:
    def __init__(self, role: str, host: str, port: int, case: Path):
        self.role, self.host, self.port, self.case = role, host, port, case
        self.tag = 'p0' if role == 'prefill' else 'd0'
        self.parts = case / 'parts'

    @property
    def url(self) -> str:
        return f'http://{self.host}:{self.port}'

    def start(self, env: dict, scripts: Path) -> None:
        exports = {k: v for k, v in env.items() if k.startswith(PASS_PREFIXES)}
        exports.update(MODEL_PATH=env['MODEL_PATH'], GROUP_HOSTS=env['GROUP_HOSTS'], INST_PORT=str(self.port),
                       INST_BOOTSTRAP_PORT=str(P_BOOTSTRAP))
        script = ''.join(f'export {k}={shlex.quote(v)}\n' for k, v in sorted(exports.items()))
        _run_ssh(self.host, f'mkdir -p {self.parts} && cat > {self.parts}/env_{self.tag}.sh', stdin=script,
                 check=True)
        _run_ssh(self.host, f'cd {self.parts} && source env_{self.tag}.sh && : > {self.tag}.log && '
                 f'(setsid bash {scripts}/start_spec.sh {self.role} >> {self.tag}.log 2>&1 < /dev/null & '
                 f'echo $! > {self.parts}/{self.tag}.pgid)', check=True)

    def alive(self) -> bool:
        return _run_ssh(self.host, f'kill -0 $(cat {self.parts}/{self.tag}.pgid) 2>/dev/null && echo up').strip() == 'up'

    def stop(self, grace: int = 90) -> subprocess.Popen:
        s = f'$(cat {self.parts}/{self.tag}.pgid 2>/dev/null)'
        command = (f's={s}; [ -n "$s" ] || exit 0; kill -TERM $s 2>/dev/null; '
                   f'for i in $(seq {grace}); do pgrep -s $s >/dev/null || break; sleep 1; done; '
                   f'pkill -KILL -s $s 2>/dev/null; true')
        return subprocess.Popen(_ssh(self.host) + [command], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run_case(args: argparse.Namespace) -> None:
    scripts = Path(args.scripts_dir).resolve()
    case = Path(args.run_root).resolve() / args.label
    (case / 'parts').mkdir(parents=True, exist_ok=False)
    hosts = [args.p_host, args.d_host]
    no_proxy = ','.join(['127.0.0.1', 'localhost'] + hosts)
    env = dict(os.environ)
    env.update({
        'MODEL_PATH': args.model_path, 'GROUP_HOSTS': ' '.join(hosts), 'VLLM_PYTHON': args.vllm_python,
        'HF_HUB_OFFLINE': '1', 'HF_HOME': args.hf_home, 'VLLM_NO_USAGE_STATS': '1',
        'no_proxy': no_proxy, 'NO_PROXY': no_proxy,
        # Session affinity headers for the sticky proxy (subagents carry the parent's id).
        'AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID': 'true',
    })
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        env.pop(key, None)
    use_store = env.get('P_STORE', '1') == '1'
    p = Part('prefill', args.p_host, args.p_port, case)
    d = Part('decode', args.d_host, D_PORT, case)
    helpers: List[subprocess.Popen] = []
    sinks: List[IO] = []
    started: List[Part] = []
    store = ['bash', str(scripts / 'store_spec.sh')]
    status = {
        'label': args.label, 'p_host': args.p_host, 'd_host': args.d_host, 'model_path': args.model_path,
        'parallel': args.parallel, 'duration': args.duration, 'grace': args.grace, 'status': 'starting',
        'env_overrides': {k: env[k] for k in sorted(env) if k.startswith(PASS_PREFIXES)},
        'case_start_wall': time.time(),
    }

    def save() -> None:
        (case / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')

    try:
        if not _gpus_free(hosts):
            raise RuntimeError('GPUs not idle before the case')
        if use_store:
            subprocess.run(store + ['--stop'], env=env, check=True)
            subprocess.run(store + [str(case / 'store'), args.pool], env=env, check=True)
        for part in (p, d):
            started.append(part)
            part.start(env, scripts)
        follower = subprocess.Popen(
            ['bash', '-c', f'{shlex.join(_ssh(d.host))} "tail -n +1 -F {d.parts}/d0.log" '
                           f"| awk '{{print; fflush()}}' > {d.parts}/d0.log"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        deadline = time.monotonic() + 3600
        while not (_healthy(f'{p.url}/health') and _healthy(f'{d.url}/health')):
            if time.monotonic() > deadline:
                raise TimeoutError('instances did not become healthy in 3600 s')
            for part in (p, d):
                if not part.alive():
                    raise RuntimeError(f'{part.tag} exited during startup')
            time.sleep(15)
        status['services_ready_wall'] = time.time()
        save()

        proxy, sink = _start([
            args.vllm_python, str(scripts / 'mc_proxy.py'), '--port', str(PROXY_PORT),
            '--prefiller-hosts', p.host, '--prefiller-ports', str(p.port),
            '--prefiller-bootstrap-ports', str(P_BOOTSTRAP),
            '--decoder-hosts', d.host, '--decoder-ports', str(d.port),
            '--inject-thinking-high', '--request-log', str(case / 'requests.jsonl'),
            '--prefill-routing', 'session', '--decode-routing', 'least_loaded',
            '--handoff-log', str(case / 'handoff.jsonl'),
        ], case / 'proxy.log', env, case)
        helpers.append(proxy)
        sinks.append(sink)
        deadline = time.monotonic() + 300
        while not _healthy(f'http://127.0.0.1:{PROXY_PORT}/healthcheck'):
            if proxy.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError('proxy did not become ready')
            time.sleep(2)
        if not _post(f'http://127.0.0.1:{PROXY_PORT}/v1/completions',
                     {'model': SERVED_MODEL, 'prompt': 'Mooncake handshake warmup.', 'max_tokens': 16,
                      'temperature': 0}):
            raise RuntimeError('handshake request failed')
        for log in ('requests', 'handoff'):
            if (case / f'{log}.jsonl').exists():
                (case / f'{log}.jsonl').rename(case / f'{log}_warmup.jsonl')

        for part in (p, d):
            (case / f'metrics_{part.tag}_before.txt').write_text(_get(f'{part.url}/metrics'))
        sampler, sink = _start([
            args.client_python, str(scripts / 'kv_sampler_spec.py'), '--local-ip', p.host,
            '--instance', f'p0=prefill@{p.host}:{p.port}', '--instance', f'd0=decode@{d.host}:{d.port}',
            '--remote-gpu-ssh', f'{d.host}={shlex.join(_ssh(d.host))}',
            '--interval', '1', '--duration', str(args.duration + 21600),
            '--output', str(case / 'metrics.jsonl'),
        ], case / 'sampler.log', env, scripts)
        helpers.append(sampler)
        sinks.append(sink)

        command = [
            args.client_python, '-m', 'aiperf', 'profile',
            '--scenario', 'inferencex-agentx-mvp',
            '--url', f'http://127.0.0.1:{PROXY_PORT}',
            '--endpoint-type', 'chat',
            '--model', SERVED_MODEL,
            '--concurrency', str(args.parallel),
            '--benchmark-duration', str(float(args.duration)),
            '--random-seed', '42',
            '--use-server-token-count',
            '--artifact-dir', str(case / 'perf_out' / 'aiperf'),
            '--ui', 'simple',
            '--tokenizer', TOKENIZER,
            '--request-timeout-seconds', str(args.request_timeout),
            '--benchmark-grace-period', str(args.grace),
            '--max-context-length', '262144',
            '--num-dataset-entries', str(args.parallel),
            '--hf-weka-dataset', str(Path(args.dataset_dir).resolve()),
            '--burst-phase-starts',
            '--unsafe-override',
        ]
        status['command'] = command
        status['client_start_wall'] = time.time()
        save()
        aiperf_log = case / 'perf_out' / 'aiperf' / 'logs' / 'aiperf.log'
        with (case / 'client.log').open('w', buffering=1) as client_log:
            client = subprocess.Popen(command, cwd=case, stdout=client_log, stderr=subprocess.STDOUT, env=env,
                                      start_new_session=True)
            helpers.append(client)
            while client.poll() is None:
                time.sleep(30)
                if aiperf_log.exists() and 'entered FAILED state' in aiperf_log.read_text(errors='ignore'):
                    raise RuntimeError('AIPerf record processor failed; no records will be exported')
                if not d.alive() or not p.alive():
                    raise RuntimeError('an instance exited during the run')
        status['client_end_wall'] = time.time()
        status['client_returncode'] = client.returncode
        for part in (p, d):
            try:
                (case / f'metrics_{part.tag}_after.txt').write_text(_get(f'{part.url}/metrics'))
            except OSError as exc:
                status[f'metrics_{part.tag}_after_error'] = str(exc)
        if client.returncode != 0:
            raise RuntimeError(f'AIPerf client exited with {client.returncode}')
        status['status'] = 'completed'
    except BaseException as exc:
        status['status'] = 'failed'
        status['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        save()
        for process in reversed(helpers):
            _stop(process)
        for stopper in [part.stop() for part in started]:
            try:
                stopper.wait(timeout=150)
            except subprocess.TimeoutExpired:
                stopper.kill()
        try:
            os.killpg(follower.pid, signal.SIGTERM)
        except (NameError, ProcessLookupError):
            pass
        subprocess.run(f'{shlex.join(_ssh(d.host))} "tar -C {d.parts} -cf - ." | tar -C {d.parts} -xf -',
                       shell=True, check=False)
        for sink in sinks:
            sink.close()
        if use_store:
            subprocess.run(store + ['--stop'], env=env, check=False)
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline and not _gpus_free(hosts):
            time.sleep(5)
        status['teardown_end_wall'] = time.time()
        save()


def _interrupt(signum, frame) -> None:
    raise KeyboardInterrupt(f'signal {signum}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--p-host', required=True)
    parser.add_argument('--d-host', required=True)
    parser.add_argument('--p-port', type=int, default=P_PORT)
    parser.add_argument('--parallel', type=int, required=True)
    parser.add_argument('--duration', type=int, default=900)
    parser.add_argument('--grace', type=int, default=600)
    parser.add_argument('--request-timeout', type=int, default=10800)
    parser.add_argument('--pool', default='700 GB')
    parser.add_argument('--scripts-dir', default=str(Path(__file__).resolve().parent))
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--dataset-dir', required=True)
    parser.add_argument('--hf-home', default='/dockerdata/.cache/huggingface')
    parser.add_argument('--vllm-python', default='/dockerdata/.vllm_main/bin/python')
    parser.add_argument('--client-python', default='/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, _interrupt)
    run_case(args)


if __name__ == '__main__':
    main()
