#!/usr/bin/env python3
"""Run isolated 4P4D AgentX cases against a Mooncake PD deployment.

Each case: start fresh D and P vLLM services -> start the Mooncake-bootstrap PD proxy
(thinking-high injection + request log) -> 1 Hz /metrics sampler -> AIPerf
`inferencex-agentx-mvp` client -> tear everything down and wait until the GPUs are free.

``--deployment ukv-pre|ukv-post|ukv-head|ukv-store`` swaps the Mooncake deployment
for Unified KV (NIXL pull + peer fetch + conserve pool, start_ukv_4p4d.sh +
ukv_proxy.py): the MPS daemon is restarted before each case, decode waits until
every rank's peer-fetch session is READY, and the AIPerf command is unchanged.
``ukv-head`` and ``ukv-store`` load the same code and differ only in the
Mooncake store: ``ukv-store`` starts an empty store (master + pool owner,
logs in ``<case>/store``) before the engines and stops it after them.
``mooncake-store`` is the Mooncake baseline with P's CPU offload replaced by
such a store (start_pd_store_4p4d.sh, pool ``PD_STORE_POOL``).
"""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import IO, List, Optional, Tuple

DATASET_SHA256 = 'e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef'
# AIPerf resolves the tokenizer as a Hub id (from HF_HOME in offline mode); an absolute snapshot
# path is wrongly treated as a Hub id, so keep the Hub id here.
TOKENIZER = 'sgl-project/DeepSeek-V4-Flash-FP8'
SERVED_MODEL = 'dsv4-flash'
MPS_PIPE = '/tmp/ukv-mps/pipe'
MPS_LOG = '/tmp/ukv-mps/log'
DEPLOYMENTS = {
    'mooncake': '4p4d',
    'mooncake-store': '4p4d_store',
    'ukv-pre': 'ukv_pre',
    'ukv-post': 'ukv_post',
    'ukv-head': 'ukv_head',
    'ukv-store': 'ukv_store',
}
# Unified KV deployment -> (code tree, Mooncake store on).
UKV_VARIANTS = {
    'ukv-pre': ('pre', False),
    'ukv-post': ('post', False),
    'ukv-head': ('headfix', False),
    'ukv-store': ('headfix', True),
}
STORE_POOL_DEFAULT = '256 GB'
# The baseline stores every computed block, not just finalized prefixes.
PD_STORE_POOL_DEFAULT = '512 GB'
# Without an explicit interval only store-exporting producers sparsify window
# tails; pin it so ukv-head and ukv-store retain the same pages.
P_RETENTION_INTERVAL_DEFAULT = '4096'


def _healthy(url: str, timeout: float = 2.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as response:
            return response.status == 200
    except OSError:
        return False


def _start(command: List[str], log_path: Path, env: dict, cwd: Path) -> Tuple[subprocess.Popen, IO]:
    sink = log_path.open('w', buffering=1)
    process = subprocess.Popen(command, cwd=cwd, stdout=sink, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    return process, sink


def _stop(process: Optional[subprocess.Popen], timeout: float = 120.0) -> None:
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


def _stop_engines(engines: List[subprocess.Popen], timeout: float = 240.0) -> None:
    """Stop Unified KV engines the way run_unified_kv_pd_longbench.sh does.

    SIGTERM goes to the API servers only and to both roles at once: a group-wide
    SIGINT also hits the peer-fetch subprocesses mid-recv, after which shutdown
    stalls until the kill timeout.
    """
    live = [process for process in engines if process.poll() is None]
    for process in live:
        process.send_signal(signal.SIGTERM)
    deadline = time.monotonic() + timeout
    for process in live:
        try:
            process.wait(timeout=max(1.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for process in engines:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def _wait_services(prefill: subprocess.Popen, decode: subprocess.Popen, timeout: float = 1800.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if prefill.poll() is not None:
            raise RuntimeError(f'prefill exited during startup: {prefill.returncode}')
        if decode.poll() is not None:
            raise RuntimeError(f'decode exited during startup: {decode.returncode}')
        if _healthy('http://127.0.0.1:8100/health') and _healthy('http://127.0.0.1:8200/health'):
            return
        time.sleep(10)
    raise TimeoutError('P/D services did not become healthy in 30 minutes')


def _stop_mps() -> None:
    mps_env = dict(os.environ, CUDA_MPS_PIPE_DIRECTORY=MPS_PIPE, CUDA_MPS_LOG_DIRECTORY=MPS_LOG)
    if os.path.exists(f'{MPS_PIPE}/control'):
        subprocess.run(['nvidia-cuda-mps-control'], input='quit\n', text=True, env=mps_env,
                       timeout=30, check=False, capture_output=True)
        time.sleep(3)
    subprocess.run(['pkill', '-f', 'nvidia-cuda-mps'], check=False)
    time.sleep(2)
    for name in ('control', 'control_lock', 'control_privileged'):
        Path(MPS_PIPE, name).unlink(missing_ok=True)


def _start_mps() -> None:
    _stop_mps()
    Path(MPS_PIPE).mkdir(parents=True, exist_ok=True)
    Path(MPS_LOG).mkdir(parents=True, exist_ok=True)
    mps_env = dict(os.environ, CUDA_MPS_PIPE_DIRECTORY=MPS_PIPE, CUDA_MPS_LOG_DIRECTORY=MPS_LOG)
    subprocess.run(['nvidia-cuda-mps-control', '-d'], env=mps_env, check=True)
    time.sleep(2)


def _stop_store() -> None:
    subprocess.run(['pkill', '-f', 'mooncake_client'], check=False)
    subprocess.run(['pkill', '-f', 'mooncake_master'], check=False)
    time.sleep(3)


def _start_store(scripts: Path, log_dir: Path, pool: str) -> None:
    """Start an empty store: master on :50051, standalone pool owner on :50052."""
    subprocess.run(['bash', str(scripts / 'store_master.sh'), str(log_dir), pool, 'rdma'], check=True)


def _post(url: str, body: dict, timeout: float = 120.0) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    try:
        with opener.open(request, timeout=timeout) as response:
            response.read()
    except Exception:
        pass


def _peer_fetch_warmup(decode_log: Path, timeout: float = 600.0, ranks: int = 4) -> int:
    """Send short requests until every decode rank's peer-fetch session is READY."""
    deadline = time.monotonic() + timeout
    sent = 0
    while time.monotonic() < deadline:
        text = decode_log.read_text(errors='ignore')
        # Worker_TP<i>, or Worker_PP<k>_TP<i> under pipeline parallelism.
        ready = {m.group(1) for line in text.splitlines() if 'peer fetch READY' in line
                 for m in [re.search(r'(Worker_(?:PP\d+_)?TP\d+)', line)] if m}
        if len(ready) >= ranks:
            return sent
        _post('http://127.0.0.1:8192/v1/completions',
              {'model': SERVED_MODEL, 'prompt': 'Unified KV peer fetch warmup.', 'max_tokens': 16, 'temperature': 0})
        sent += 1
        time.sleep(2)
    raise TimeoutError('peer fetch did not reach READY on every decode rank')


def _wait_gpu_free(timeout: float = 300.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        raw = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.split()
        # nvidia-smi reports host PIDs here, and a host agent keeps ~68 MiB on
        # every GPU, so wait on memory instead of on the compute-app list.
        if raw and all(float(used) < 2048 for used in raw):
            return
        time.sleep(5)
    raise RuntimeError('GPU processes remained after teardown')


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run_case(args: argparse.Namespace, parallel: int, duration: int, run_root: Path) -> None:
    scripts = Path(args.scripts_dir).resolve()
    ukv = args.deployment.startswith('ukv-')
    case = run_root / f'{DEPLOYMENTS[args.deployment]}_p{parallel}'
    case.mkdir(parents=True, exist_ok=False)

    env = os.environ.copy()
    env.update(
        {
            'MODEL_PATH': args.model_path,
            'VLLM_PYTHON': args.vllm_python,
            'HF_HUB_OFFLINE': '1',
            'HF_HOME': args.hf_home,
            'VLLM_NO_USAGE_STATS': '1',
            'OMP_NUM_THREADS': '4',
            'OPENBLAS_NUM_THREADS': '4',
            'no_proxy': '127.0.0.1,localhost',
            'NO_PROXY': '127.0.0.1,localhost',
        }
    )
    store = False
    if ukv:
        variant, store = UKV_VARIANTS[args.deployment]
        # UKV_VARIANT_OVERRIDE swaps the code tree (e.g. headring) only.
        variant = env.get('UKV_VARIANT_OVERRIDE') or variant
        env['UKV_VARIANT'] = variant
        env['UKV_STORE'] = '1' if store else '0'
        if variant.startswith('head'):
            env.setdefault('UKV_P_RETENTION_INTERVAL', P_RETENTION_INTERVAL_DEFAULT)
        if store:
            env.setdefault('UKV_STORE_POOL', STORE_POOL_DEFAULT)
    elif args.deployment == 'mooncake-store':
        store = True
        env.setdefault('PD_STORE_POOL', PD_STORE_POOL_DEFAULT)
    processes: List[Optional[subprocess.Popen]] = []
    sinks: List[IO] = []
    status = {
        'deployment': args.deployment,
        'parallel': parallel,
        'duration': duration,
        'status': 'starting',
        'env_overrides': {
            key: env[key]
            for key in (
                'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT',
                'UKV_VARIANT',
                'UKV_STORE',
                'UKV_STORE_POOL',
                'UKV_P_RETENTION_INTERVAL',
                'UKV_APC_RESTORE_TIMEOUT_S',
                'UKV_STORE_EXPORT_AT_HANDOFF',
                'UKV_STORE_EXPORT_TAIL_SEGMENTS',
                'UKV_STORE_CHECKPOINT_STEP_WRITE',
                'UKV_HIT_PROBE',
                'UKV_D_STAGING_MAX_BYTES',
                'UKV_D_STAGING_ADDRESSING',
                'UKV_DECODE_GPU_MEM_UTIL',
                'UKV_VARIANT_OVERRIDE',
                'UKV_PP',
                'UKV_TP',
                'UKV_MODEL_KIND',
                'PD_STORE_POOL',
            )
            if key in env
        },
        'vllm_python': args.vllm_python,
    }
    if ukv:
        launcher = scripts / 'start_ukv_4p4d.sh'
    elif store:
        launcher = scripts / 'start_pd_store_4p4d.sh'
    else:
        launcher = scripts / 'start_pd_4p4d.sh'
    try:
        if ukv:
            _start_mps()
            # A store left by an earlier case would leak its keys into this one.
            _stop_store()
            if store:
                _start_store(scripts, case / 'store', env['UKV_STORE_POOL'])
        else:
            _stop_mps()
            if store:
                _stop_store()
                _start_store(scripts, case / 'store', env['PD_STORE_POOL'])
        decode, sink = _start(['bash', str(launcher), 'decode'], case / 'decode.log', env, case)
        processes.append(decode)
        sinks.append(sink)
        prefill, sink = _start(['bash', str(launcher), 'prefill'], case / 'prefill.log', env, case)
        processes.append(prefill)
        sinks.append(sink)
        _wait_services(prefill, decode)
        status['services_ready_wall'] = time.time()

        if ukv:
            proxy_command = [
                args.vllm_python,
                str(scripts / 'ukv_proxy.py'),
                '--port', '8192',
                '--prefiller-hosts', '127.0.0.1',
                '--prefiller-ports', '8100',
                '--decoder-hosts', '127.0.0.1',
                '--decoder-ports', '8200',
                '--inject-thinking-high',
                '--request-log', str(case / 'requests.jsonl'),
            ]
        else:
            proxy_command = [
                args.vllm_python,
                str(scripts / 'pd_proxy.py'),
                '--port', '8192',
                '--prefiller-hosts', '127.0.0.1',
                '--prefiller-ports', '8100',
                '--prefiller-bootstrap-ports', '8998',
                '--decoder-hosts', '127.0.0.1',
                '--decoder-ports', '8200',
                '--inject-thinking-high',
                '--request-log', str(case / 'requests.jsonl'),
            ]
        proxy, sink = _start(
            proxy_command,
            case / 'proxy.log',
            env,
            case,
        )
        processes.append(proxy)
        sinks.append(sink)
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline and not _healthy('http://127.0.0.1:8192/healthcheck'):
            if proxy.poll() is not None:
                raise RuntimeError(f'proxy exited during startup: {proxy.returncode}')
            time.sleep(2)
        if not _healthy('http://127.0.0.1:8192/healthcheck'):
            raise RuntimeError('proxy did not become ready (prefiller bootstrap query failed?)')
        if ukv:
            status['peer_fetch_warmup_requests'] = _peer_fetch_warmup(
                case / 'decode.log',
                ranks=int(env.get('UKV_PP', '1')) * int(env.get('UKV_TP', '4')),
            )
            # Keep requests.jsonl to the benchmark's own traffic.
            if (case / 'requests.jsonl').exists():
                (case / 'requests.jsonl').rename(case / 'requests_warmup.jsonl')

        sampler, sink = _start(
            [
                args.client_python,
                str(scripts / 'kv_sampler.py'),
                '--prefill-port', '8100',
                '--decode-port', '8200',
                '--interval', '1',
                # Warmup can exceed an hour at high parallel; teardown stops the sampler.
                '--duration', str(duration + 14400),
                '--output', str(case / 'metrics.jsonl'),
            ],
            case / 'sampler.log',
            env,
            case,
        )
        processes.append(sampler)
        sinks.append(sink)

        command = [
            args.client_python, '-m', 'aiperf', 'profile',
            '--scenario', 'inferencex-agentx-mvp',
            '--url', 'http://127.0.0.1:8192',
            '--endpoint-type', 'chat',
            '--model', SERVED_MODEL,
            '--concurrency', str(parallel),
            '--benchmark-duration', str(float(duration)),
            '--random-seed', '42',
            '--use-server-token-count',
            '--artifact-dir', str(case / 'perf_out' / 'aiperf'),
            '--ui', 'simple',
            '--tokenizer', TOKENIZER,
            '--request-timeout-seconds', '3600.0',
            '--benchmark-grace-period', '600.0',
            '--max-context-length', '262144',
            '--num-dataset-entries', str(parallel),
            '--hf-weka-dataset', str(Path(args.dataset_dir).resolve()),
            '--unsafe-override',
        ]
        status['command'] = command
        status['client_start_wall'] = time.time()
        with (case / 'client.log').open('w', buffering=1) as client_log:
            result = subprocess.run(command, cwd=case, stdout=client_log, stderr=subprocess.STDOUT, env=env)
        status['client_end_wall'] = time.time()
        status['client_returncode'] = result.returncode
        status['status'] = 'completed' if result.returncode == 0 else 'failed'
        if result.returncode != 0:
            raise RuntimeError(f'AIPerf client exited with {result.returncode}')
    except Exception as exc:
        status['status'] = 'failed'
        status['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        # A second Ctrl-C must not abandon engines mid-teardown.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        (case / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
        if ukv:
            for process in reversed(processes[2:]):
                _stop(process)
            _stop_engines(processes[:2])
        else:
            for process in reversed(processes):
                _stop(process)
        for sink in sinks:
            sink.close()
        if store:
            _stop_store()
        if ukv:
            _stop_mps()
        _wait_gpu_free()
        signal.signal(signal.SIGINT, signal.default_int_handler)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', required=True, help='new directory for this run (must not exist)')
    parser.add_argument('--cases', nargs='+', required=True, help='PARALLEL:DURATION_SECONDS, e.g. 32:1800')
    parser.add_argument('--scripts-dir', default=str(Path(__file__).resolve().parent))
    parser.add_argument('--model-path', required=True, help='DeepSeek-V4-Flash-FP8 snapshot directory')
    parser.add_argument('--dataset-dir', required=True, help='cc-traces-weka-062126-256k snapshot dir with traces.jsonl')
    parser.add_argument('--hf-home', required=True, help='HF_HOME that caches the tokenizer Hub id')
    parser.add_argument('--vllm-python', required=True, help='python that has vllm + mooncake installed')
    parser.add_argument('--client-python', required=True, help='python that has aiperf==0.12.0 installed')
    parser.add_argument('--deployment', choices=sorted(DEPLOYMENTS), default='mooncake')
    args = parser.parse_args()

    digest = _sha256(Path(args.dataset_dir) / 'traces.jsonl')
    if digest != DATASET_SHA256:
        raise SystemExit(f'traces.jsonl sha256 mismatch: {digest}')
    run_root = Path(args.run_root).resolve()
    run_root.mkdir(parents=True, exist_ok=False)
    for value in args.cases:
        parallel, duration = value.split(':')
        run_case(args, int(parallel), int(duration), run_root)


if __name__ == '__main__':
    main()
