"""Run AgentX 256K cases on a cross-node PD Mooncake RDMA deployment (1P1D, NP1D with ``PD_P_PEERS``, 1PND with
``PD_D_PEERS``, or one D instance spanning ``PD_D_HOST`` and the headless ``PD_D_DP_PEERS`` with attention DP or
``PD_D_PP_PEERS`` with pipeline parallelism).

Run this on the P host. D runs on ``PD_D_HOST``, every extra prefiller in ``PD_P_PEERS`` and every extra decoder in
``PD_D_PEERS`` runs on its own host,
each over SSH in its own process group whose PGID is recorded so teardown never signals anything this script did not
start. Every case starts fresh P/D services, the Mooncake bootstrap proxy and a 1 Hz cross-node sampler, runs EvalScope
AgentX, then tears everything down and copies the remote logs back into the case directory. A host-wide lock refuses a
second concurrent orchestrator.

With ``PD_KV_BACKEND=mooncake_store`` every case also starts a fresh ``mooncake_master`` on the P host before any
vLLM service (so each case begins with an empty store) and stops it after all of them have exited.

``--client staircase`` replaces AgentX with ``bench_decode_staircase.py`` (one P, one D instance): a case
``G:SECONDS`` grows D's decode batch G requests at a time (0 = one per D engine) for at most SECONDS, with D started
without a prefix cache.
"""

import argparse
import fcntl
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import IO, Dict, List, Optional, Tuple

ROOT = Path('/dockerdata/evalscope')
PYTHON = Path('/dockerdata/pd_swe_perf_run2/.venv_perf/bin/python')
EVALSCOPE = Path('/dockerdata/pd_swe_perf_run2/.venv_perf/bin/evalscope')
VLLM_PYTHON = Path('/dockerdata/.vllm/bin/python')
PROXY = Path('/dockerdata/pd_swe_perf_run2/proxy/pd_proxy.py')
SERVICE_SCRIPT = ROOT / 'history_script' / 'start_pd_agentx_1p1d_xnode.sh'
SAMPLER = ROOT / 'history_script' / 'kv_sampler_xnode.py'
DATASET = (
    '/dockerdata/.cache/huggingface/hub/'
    'datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/'
    '8fecd2fc56694469f758f0afbbb6335ad3043740'
)
P_HOST = os.environ.get('PD_P_HOST', '28.12.25.181')
D_HOST = os.environ.get('PD_D_HOST', '28.12.131.19')
# Extra prefill hosts; each runs the same prefill service as P_HOST and the proxy spreads sessions across all of them.
P_PEERS = [host for host in os.environ.get('PD_P_PEERS', '').split(',') if host]
PREFILL_ROUTING = os.environ.get('PD_PREFILL_ROUTING', 'session')
# Extra decode hosts; each runs the same decode service as D_HOST.
D_PEERS = [host for host in os.environ.get('PD_D_PEERS', '').split(',') if host]
DECODE_ROUTING = os.environ.get('PD_DECODE_ROUTING', 'least_loaded')
# Headless hosts of one multi-node data-parallel D instance whose API server runs on D_HOST (attention DP, TP1 per
# rank, MoE EP across all PD_D_DP_SIZE ranks, split evenly over D_HOST and these hosts).
D_DP_PEERS = [host for host in os.environ.get('PD_D_DP_PEERS', '').split(',') if host]
D_DP_SIZE = int(os.environ.get('PD_D_DP_SIZE', '1'))
D_DP_RPC_PORT = os.environ.get('PD_D_DP_RPC_PORT', '13345')
# Headless hosts of one multi-node pipeline-parallel D instance: one PP stage of TP8 per host, D_HOST runs stage 0.
D_PP_PEERS = [host for host in os.environ.get('PD_D_PP_PEERS', '').split(',') if host]
D_PP_SIZE = int(os.environ.get('PD_D_PP_SIZE', '1'))
D_MASTER_PORT = os.environ.get('PD_D_MASTER_PORT', '13355')
# Every headless host of the decode instance on D_HOST.
D_HEADLESS = [*D_DP_PEERS, *D_PP_PEERS]
# host:pid entries that were checked by hand to belong to someone else and to hold no GPU memory or ports we need.
IGNORE_PIDS = {entry for entry in os.environ.get('PD_IGNORE_PIDS', '').split(',') if entry}
SSH_PORT = os.environ.get('PD_SSH_PORT', '36000')
KV_BACKEND = os.environ.get('PD_KV_BACKEND', 'simple_cpu')
MOONCAKE_MASTER = Path('/dockerdata/.vllm/bin/mooncake_master')
# Below the 32768-60999 ephemeral range so an outgoing SSH connection can never hold the port.
STORE_MASTER_PORT = int(os.environ.get('PD_STORE_MASTER_PORT', '18051'))
STORE_METRICS_PORT = int(os.environ.get('PD_STORE_METRICS_PORT', '18052'))
LOCK_PATH = '/tmp/run_agentx_pd_1p1d_xnode.lock'
REMOTE_ROOT = '/dockerdata/agentx_1p1d'
REMOTE_SCRIPT = f'{REMOTE_ROOT}/start_pd_agentx_1p1d_xnode.sh'
# AIPerf resolves a Hub id from HF_HOME in offline mode but treats a snapshot path as a Hub id.
MODELS: Dict[str, Dict[str, object]] = {
    'dsv4': {
        'served_name': 'dsv4-flash',
        'tokenizer': 'sgl-project/DeepSeek-V4-Flash-FP8',
        'proxy_args': ['--inject-thinking-high'],
    },
    'dsv4pro': {
        'served_name': 'dsv4-pro',
        'tokenizer': 'deepseek-ai/DeepSeek-V4-Pro',
        'proxy_args': ['--inject-thinking-high'],
    },
    'm3': {
        'served_name': 'minimax-m3',
        'tokenizer': 'MiniMaxAI/MiniMax-M3',
        'proxy_args': ['--chat-template-kwargs', json.dumps({'thinking_mode': 'enabled'})],
        # The M3 reasoning parser reads thinking_mode from the request it parses, so send it on D too.
        'smoke_kwargs': {'thinking_mode': 'enabled'},
    },
}
SMOKE = ROOT / 'history_script' / 'smoke_pd_prefix_xnode.py'
STAIRCASE = ROOT / 'history_script' / 'bench_decode_staircase.py'
# Forwarded to both P and D when set in the orchestrator environment.
SERVICE_ENV_KEYS = (
    'PD_NO_PROXY_HOSTS',
    'PD_RDMA_DEVS',
    'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT',
    'CPU_OFFLOAD_BYTES',
    'PREFIX_CACHE_RETENTION_INTERVAL',
    'D_MAX_NUM_SEQS',
    'D_GPU_MEM_UTIL',
    'P_GPU_MEM_UTIL',
    'M3_EXTRA_ARGS',
    'M3_D_COMPILE',
    'DSV4_D_COMPILE',
    'DSV4_LAYER_SUBSET',
    'CUDA_HOME',
    'D_KV_CACHE_MEMORY',
    'D_PROFILER_DIR',
    'PYTHONPATH',
    'PD_KV_BACKEND',
    'PD_STORE_MASTER',
    'STORE_SEGMENT_BYTES',
    'STORE_LOCAL_BUFFER',
    'STORE_MAX_MR_SIZE',
    'PD_STORE_D_SAVE_DECODE',
    'PD_STORE_D_LOOKUP',
    'D_MOE_BACKEND',
    'D_MOE_TUNED_CONFIG_FOLDER',
    'D_PREFILL_TAIL_AS_DECODE',
    'P_PREFILL_TOKEN_SHARD',
    'P_SCHED_ADMIT_DIAG',
    'D_SCHED_ADMIT_EVENTS',
    'D_GC_FREEZE_INTERVAL',
    'D_NO_PREFIX_CACHE',
    'D_DP_SIZE',
    'D_DP_SIZE_LOCAL',
    'D_DP_ADDRESS',
    'D_DP_RPC_PORT',
    'D_PP_SIZE',
    'D_NNODES',
    'D_MASTER_ADDR',
    'D_MASTER_PORT',
)
# Kernel symptoms of RDMA memory (de)registration overload; any new one after a case stops the sweep.
KERNEL_WARN_PATTERN = 'soft lockup|rcu_sched self-detected|health compromised|blocked for more than'
KERNEL_WARN_ABORT = os.environ.get('PD_ABORT_ON_KERNEL_WARN', '1') == '1'


def _ssh(host: str, command: str, check: bool = True, timeout: float = 120.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        ['ssh', '-p', SSH_PORT, '-o', 'BatchMode=yes', host, command],
        capture_output=True,
        text=True,
        check=check,
        timeout=timeout,
    )


def _healthy(url: str, timeout: float = 2.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as response:
            return response.status == 200
    except OSError:
        return False


def _start(command: List[str], log_path: Path, env: Dict[str, str]) -> tuple[subprocess.Popen, IO]:
    sink = log_path.open('w', buffering=1)
    process = subprocess.Popen(
        command, cwd=ROOT, stdout=sink, stderr=subprocess.STDOUT, env=env, start_new_session=True
    )
    return process, sink


def _stop(process: Optional[subprocess.Popen], timeout: float = 180.0) -> None:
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


def _ssh_quiet(host: str, command: str, timeout: float = 120.0) -> Optional[subprocess.CompletedProcess]:
    """``_ssh`` for teardown paths: a host stalled in the kernel must not abort the rest of the teardown."""
    try:
        return _ssh(host, command, check=False, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f'ssh {host} timed out after {timeout:.0f}s: {command}', flush=True)
        return None


def _remote_group_alive(host: str, pgid: int) -> bool:
    result = _ssh_quiet(host, f'kill -0 -- -{pgid} 2>/dev/null')
    return result is None or result.returncode == 0


def _start_remote(
    host: str, model: str, role: str, remote_case: str, env: Dict[str, str], extra: Optional[Dict[str, str]] = None
) -> int:
    exports = ' '.join(
        f'{key}={shlex.quote(value)}'
        for key, value in [*((key, env[key]) for key in SERVICE_ENV_KEYS if key in env), *(extra or {}).items()]
    )
    # Braces keep `&` on setsid alone: backgrounding the whole `&&` list would fork a subshell that holds the
    # SSH channel open and make `$!` the subshell instead of the new session leader (PGID).
    command = (
        f'mkdir -p {remote_case} && cd {REMOTE_ROOT} && '
        f'{{ setsid nohup env {exports} bash {REMOTE_SCRIPT} {model} {role} '
        f'> {remote_case}/{role}.log 2>&1 < /dev/null & echo $!; }}'
    )
    return int(_ssh(host, command).stdout.strip().splitlines()[-1])


def _stop_remote(groups: List[Tuple[str, int]], timeout: float = 180.0) -> None:
    """SIGTERM every remote group at once, wait for all of them, then SIGKILL stragglers."""
    alive = [(host, pgid) for host, pgid in groups if _remote_group_alive(host, pgid)]
    # Commands backgrounded by a non-interactive shell start with SIGINT ignored, so begin with SIGTERM.
    for host, pgid in alive:
        _ssh_quiet(host, f'kill -TERM -- -{pgid}')
    deadline = time.monotonic() + timeout
    while alive and time.monotonic() < deadline:
        time.sleep(5)
        alive = [(host, pgid) for host, pgid in alive if _remote_group_alive(host, pgid)]
    for host, pgid in alive:
        _ssh_quiet(host, f'kill -KILL -- -{pgid}')


def _host_shell(host: str, command: str) -> Optional[str]:
    if host == P_HOST:
        return subprocess.run(['bash', '-c', command], capture_output=True, text=True, check=False).stdout
    result = _ssh_quiet(host, command, timeout=60)
    return result.stdout if result else None


def _kernel_uptimes() -> Dict[str, Optional[float]]:
    """Per host kernel uptime in seconds, the clock dmesg stamps its lines with (None when unreachable)."""
    uptimes: Dict[str, Optional[float]] = {}
    for host in _all_hosts():
        output = _host_shell(host, 'cut -d" " -f1 /proc/uptime')
        try:
            uptimes[host] = float(output) if output else None
        except ValueError:
            uptimes[host] = None
    return uptimes


def _kernel_warnings_since(uptimes: Dict[str, Optional[float]]) -> Dict[str, Optional[int]]:
    """Per host count of ``KERNEL_WARN_PATTERN`` lines stamped after ``uptimes[host]`` (None when unknown)."""
    counts: Dict[str, Optional[int]] = {}
    for host in _all_hosts():
        since = uptimes.get(host)
        if since is None:
            counts[host] = None
            continue
        output = _host_shell(
            host,
            f"dmesg | grep -E '{KERNEL_WARN_PATTERN}' | sed -E 's/^\\[ *([0-9.]+)\\].*/\\1/' "
            f"| awk -v t={since} '$1 > t {{n++}} END {{print n + 0}}'",
        )
        counts[host] = int(output.strip()) if output and output.strip().isdigit() else None
    return counts


def _not_ignored(host: str, lines: str) -> str:
    kept = [line for line in lines.splitlines() if line.split() and f'{host}:{line.split()[0]}' not in IGNORE_PIDS]
    return '\n'.join(kept)


def _gpu_apps(host: str) -> str:
    query = 'nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits'
    if host == P_HOST:
        raw = subprocess.run(query.split(), capture_output=True, text=True, check=False).stdout
    else:
        result = _ssh_quiet(host, query)
        raw = result.stdout if result else 'unreachable'
    return _not_ignored(host, raw.strip())


def _vllm_servers(host: str) -> str:
    """Running ``vllm ... serve`` processes; nvidia-smi alone misses servers that are still starting up."""
    # The bracket keeps pgrep from matching the remote shell whose command line carries the pattern.
    pattern = '[v]llm.entrypoints.cli.main serve'
    if host == P_HOST:
        raw = subprocess.run(['pgrep', '-af', pattern], capture_output=True, text=True, check=False).stdout
    else:
        raw = _ssh(host, f"pgrep -af '{pattern}' || true", check=False).stdout
    return _not_ignored(host, raw.strip())


def _all_hosts() -> List[str]:
    return [P_HOST, *P_PEERS, D_HOST, *D_PEERS, *D_HEADLESS]


def _decode_hosts() -> List[str]:
    return [D_HOST, *D_PEERS]


def _wait_gpu_free(timeout: float = 600.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not any(_gpu_apps(host) for host in _all_hosts()):
            return
        time.sleep(10)
    raise RuntimeError('GPU processes remained after teardown')


def _port_free(port: int) -> bool:
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(('0.0.0.0', port))
        except OSError:
            return False
    return True


def _start_store_master(case: Path, env: Dict[str, str]) -> Tuple[subprocess.Popen, IO, List[str]]:
    busy = [port for port in (STORE_MASTER_PORT, STORE_METRICS_PORT) if not _port_free(port)]
    if busy:
        raise RuntimeError(f'Mooncake master ports already in use on {P_HOST}: {busy}')
    command = [
        str(MOONCAKE_MASTER),
        '--rpc_port',
        str(STORE_MASTER_PORT),
        '--metrics_port',
        str(STORE_METRICS_PORT),
    ]
    master, sink = _start(command, case / 'mooncake_master.log', env)
    deadline = time.monotonic() + 60
    while not _healthy(f'http://127.0.0.1:{STORE_METRICS_PORT}/metrics'):
        if master.poll() is not None or time.monotonic() > deadline:
            returncode = master.poll()
            _stop(master)
            sink.close()
            raise RuntimeError(f'Mooncake master did not come up (returncode={returncode})')
        time.sleep(1)
    return master, sink, command


def _wait_services(
    local: List[subprocess.Popen], remote_groups: List[Tuple[str, int]], health_urls: List[str], timeout: float = 3600.0
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for process in local:
            if process.poll() is not None:
                raise RuntimeError(f'{process.args[:2]} exited during startup: {process.returncode}')
        for host, pgid in remote_groups:
            if not _remote_group_alive(host, pgid):
                raise RuntimeError(f'remote service on {host} exited during startup')
        if all(_healthy(url) for url in health_urls):
            return
        time.sleep(15)
    raise TimeoutError('P/D services did not become healthy in time')


def run_case(model: str, parallel: int, duration: int, args: argparse.Namespace, run_root: Path) -> None:
    staircase = args.client == 'staircase'
    case = run_root / (f'{model}_stair_g{parallel}' if staircase else f'{model}_p{parallel}')
    case.mkdir(parents=True, exist_ok=False)
    remote_case = f'{REMOTE_ROOT}/runs/{run_root.name}/{case.name}'
    spec = MODELS[model]
    scenario = {
        'name': 'agentx',
        'variant': '256k',
        'mode': 'smoke',
        'trace_limit': parallel,
        'max_context_length': 262144,
        'request_timeout_seconds': args.request_timeout,
        'benchmark_grace_period': args.grace,
    }
    env = os.environ.copy()
    env.update(
        {
            'HF_HUB_OFFLINE': '1',
            'HF_HOME': '/dockerdata/.cache/huggingface',
            'VLLM_NO_USAGE_STATS': '1',
            'OMP_NUM_THREADS': '4',
            'OPENBLAS_NUM_THREADS': '4',
            'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT': str(args.mooncake_timeout),
        }
    )
    if staircase:
        # Every staircase request shares one long prefix; a D prefix cache would share its KV across requests.
        env.setdefault('D_NO_PREFIX_CACHE', '1')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        env.pop(key, None)
    env['no_proxy'] = env['NO_PROXY'] = env['PD_NO_PROXY_HOSTS'] = ','.join(['127.0.0.1', 'localhost', *_all_hosts()])
    use_store = KV_BACKEND == 'mooncake_store'
    if use_store:
        env['PD_KV_BACKEND'] = KV_BACKEND
        env.setdefault('PD_STORE_MASTER', f'{P_HOST}:{STORE_MASTER_PORT}')
    if D_DP_PEERS:
        env['D_DP_SIZE'] = str(D_DP_SIZE)
        env['D_DP_SIZE_LOCAL'] = str(D_DP_SIZE // (1 + len(D_DP_PEERS)))
        env['D_DP_ADDRESS'] = D_HOST
        env['D_DP_RPC_PORT'] = D_DP_RPC_PORT
    if D_PP_PEERS:
        env['D_PP_SIZE'] = str(D_PP_SIZE)
        env['D_NNODES'] = str(1 + len(D_PP_PEERS))
        env['D_MASTER_ADDR'] = D_HOST
        env['D_MASTER_PORT'] = D_MASTER_PORT

    processes: List[Optional[subprocess.Popen]] = []
    sinks: List[IO] = []
    remote_groups: List[Tuple[str, int]] = []
    master: Optional[subprocess.Popen] = None
    master_sink: Optional[IO] = None
    status: Dict[str, object] = {
        'model': model,
        'parallel': parallel,
        'duration': duration,
        'scenario': scenario,
        'status': 'starting',
        'p_host': P_HOST,
        'p_peers': P_PEERS,
        'd_host': D_HOST,
        'd_peers': D_PEERS,
        'd_dp_peers': D_DP_PEERS,
        'd_dp_size': D_DP_SIZE if D_DP_PEERS else None,
        'd_pp_peers': D_PP_PEERS,
        'd_pp_size': D_PP_SIZE if D_PP_PEERS else None,
        'prefill_routing': PREFILL_ROUTING,
        'decode_routing': DECODE_ROUTING,
        'kv_backend': KV_BACKEND,
        'ignore_pids': sorted(IGNORE_PIDS),
        'env_overrides': {key: env[key] for key in SERVICE_ENV_KEYS if key in env},
        'case_start_wall': time.time(),
        'kernel_uptime_at_start': _kernel_uptimes(),
    }
    try:
        busy = [host for host in _all_hosts() if _gpu_apps(host)]
        if busy:
            raise RuntimeError(f'GPUs are not free before the case starts: {busy}')
        running = [host for host in _all_hosts() if _vllm_servers(host)]
        if running:
            raise RuntimeError(f'a vLLM server is already running on {running}')
        for host in (*P_PEERS, *_decode_hosts(), *D_HEADLESS):
            subprocess.run(
                ['scp', '-P', SSH_PORT, '-o', 'BatchMode=yes', str(SERVICE_SCRIPT), f'{host}:{REMOTE_SCRIPT}'],
                check=True,
            )
        if use_store:
            master, master_sink, master_command = _start_store_master(case, env)
            status['store_master_command'] = master_command
            status['store_master_pgid'] = master.pid
        decode_pgid = _start_remote(D_HOST, model, 'decode', remote_case, env)
        remote_groups.append((D_HOST, decode_pgid))
        status['decode_pgid'] = decode_pgid
        for host in D_PEERS:
            remote_groups.append((host, _start_remote(host, model, 'decode', remote_case, env)))
        status['decode_peer_pgids'] = {host: pgid for host, pgid in remote_groups if host in D_PEERS}
        for index, host in enumerate(D_DP_PEERS, start=1):
            start_rank = str(index * int(env['D_DP_SIZE_LOCAL']))
            remote_groups.append(
                (host, _start_remote(host, model, 'decode', remote_case, env, {'D_DP_START_RANK': start_rank}))
            )
        status['decode_dp_peer_pgids'] = {host: pgid for host, pgid in remote_groups if host in D_DP_PEERS}
        for index, host in enumerate(D_PP_PEERS, start=1):
            remote_groups.append(
                (host, _start_remote(host, model, 'decode', remote_case, env, {'D_NODE_RANK': str(index)}))
            )
        status['decode_pp_peer_pgids'] = {host: pgid for host, pgid in remote_groups if host in D_PP_PEERS}
        for host in P_PEERS:
            remote_groups.append((host, _start_remote(host, model, 'prefill', remote_case, env)))
        status['prefill_peer_pgids'] = {host: pgid for host, pgid in remote_groups if host in P_PEERS}
        prefill, sink = _start(['bash', str(SERVICE_SCRIPT), model, 'prefill'], case / 'prefill.log', env)
        processes.append(prefill)
        sinks.append(sink)
        health_urls = [
            'http://127.0.0.1:8100/health',
            *(f'http://{host}:8100/health' for host in P_PEERS),
            *(f'http://{host}:8200/health' for host in _decode_hosts()),
        ]
        _wait_services([prefill, *([master] if master else [])], remote_groups, health_urls)
        status['services_ready_wall'] = time.time()

        prefill_hosts = [P_HOST, *P_PEERS]
        proxy_command = [
            str(VLLM_PYTHON),
            str(PROXY),
            '--host',
            '127.0.0.1',
            '--port',
            '8192',
            '--prefiller-hosts',
            *prefill_hosts,
            '--prefiller-ports',
            *(['8100'] * len(prefill_hosts)),
            '--prefiller-bootstrap-ports',
            *(['8998'] * len(prefill_hosts)),
            '--decoder-hosts',
            *_decode_hosts(),
            '--decoder-ports',
            *(['8200'] * len(_decode_hosts())),
            '--prefill-routing',
            PREFILL_ROUTING,
            '--decode-routing',
            DECODE_ROUTING,
            '--request-log',
            str(case / 'requests.jsonl'),
            *(['--handoff-log', str(case / 'handoff.jsonl')] if os.environ.get('PD_PROXY_HANDOFF_LOG') == '1' else []),
            # The staircase sends token-id completions, which have no chat template to inject into.
            *([] if staircase else spec['proxy_args']),
        ]
        proxy, sink = _start(proxy_command, case / 'proxy.log', env)
        processes.append(proxy)
        sinks.append(sink)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline and not _healthy('http://127.0.0.1:8192/healthcheck'):
            if proxy.poll() is not None:
                raise RuntimeError(f'proxy exited during startup: {proxy.returncode}')
            time.sleep(2)
        if not _healthy('http://127.0.0.1:8192/healthcheck'):
            raise RuntimeError('proxy did not become healthy')

        if args.prefix_smoke:
            smoke = [
                str(VLLM_PYTHON),
                str(SMOKE),
                '--model',
                str(spec['served_name']),
                '--prefill-metrics',
                'http://127.0.0.1:8100/metrics',
                *(f'http://{host}:8100/metrics' for host in P_PEERS),
                '--decode-metrics',
                *(f'http://{host}:8200/metrics' for host in _decode_hosts()),
            ]
            if spec.get('smoke_kwargs'):
                smoke += ['--chat-template-kwargs', json.dumps(spec['smoke_kwargs'])]
            if use_store:
                smoke.append('--store-checks')
            if args.first_token_checks:
                smoke += ['--first-token-checks', str(args.first_token_checks)]
            with (case / 'smoke_prefix.jsonl').open('w') as smoke_log:
                subprocess.run(smoke, cwd=ROOT, stdout=smoke_log, stderr=subprocess.STDOUT, env=env, check=True, timeout=1800)
            status['prefix_smoke'] = str(case / 'smoke_prefix.jsonl')
            if args.prefix_smoke_only:
                status['status'] = 'completed'
                return

        sampler_command = [
            str(PYTHON),
            str(SAMPLER),
            '--decode-url',
            f'http://{D_HOST}:8200/metrics',
            '--decode-ssh-host',
            D_HOST,
            '--duration',
            str(duration + 6 * 3600),
            '--output',
            str(case / 'metrics.jsonl'),
        ]
        for host in P_PEERS:
            sampler_command += ['--prefill-peer', host]
        for host in D_PEERS:
            sampler_command += ['--decode-peer', host]
        for host in D_HEADLESS:
            sampler_command += ['--decode-gpu-peer', host]
        if use_store:
            sampler_command += ['--store-master-url', f'http://127.0.0.1:{STORE_METRICS_PORT}/metrics']
        sampler, sink = _start(sampler_command, case / 'sampler.log', env)
        processes.append(sampler)
        sinks.append(sink)

        if staircase:
            command = [
                str(VLLM_PYTHON),
                str(STAIRCASE),
                '--url',
                'http://127.0.0.1:8192',
                '--model',
                str(spec['served_name']),
                '--decode-metrics',
                f'http://{D_HOST}:8200/metrics',
                '--prefill-metrics',
                'http://127.0.0.1:8100/metrics',
                '--group-size',
                str(parallel),
                '--max-seconds',
                str(duration),
                '--out',
                str(case / 'staircase'),
                *shlex.split(args.staircase_args),
            ]
        else:
            command = [
                str(EVALSCOPE),
                'perf',
                '--scenario',
                json.dumps(scenario),
                '--model',
                str(spec['served_name']),
                '--tokenizer-path',
                str(spec['tokenizer']),
                '--url',
                'http://127.0.0.1:8192/v1/chat/completions',
                '--parallel',
                str(parallel),
                '--duration',
                str(duration),
                '--dataset-path',
                DATASET,
                '--seed',
                '42',
                '--outputs-dir',
                str(case / 'perf_out'),
            ]
        status['command'] = command
        status['proxy_command'] = proxy_command
        status['client_start_wall'] = time.time()
        with (case / 'client.log').open('w', buffering=1) as client_log:
            result = subprocess.run(command, cwd=ROOT, stdout=client_log, stderr=subprocess.STDOUT, env=env)
        status['client_end_wall'] = time.time()
        status['client_returncode'] = result.returncode
        status['status'] = 'completed' if result.returncode == 0 else 'failed'
        if result.returncode != 0:
            raise RuntimeError(f'{args.client} client exited with {result.returncode}')
    except BaseException as exc:  # SIGTERM arrives as SystemExit
        status['status'] = 'failed'
        status['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        (case / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
        for process in reversed(processes):
            _stop(process)
        for sink in sinks:
            sink.close()
        _stop_remote(remote_groups)
        for host, _ in remote_groups:
            if host == D_HOST:
                role, target = 'decode', case
            elif host in D_PEERS or host in D_HEADLESS:
                role, target = 'decode', case / f'decode_{host}.log'
            else:
                role, target = 'prefill', case / f'prefill_{host}.log'
            try:
                subprocess.run(
                    ['scp', '-P', SSH_PORT, '-o', 'BatchMode=yes', f'{host}:{remote_case}/{role}.log', str(target)],
                    check=False,
                    timeout=600,
                )
            except subprocess.TimeoutExpired:
                print(f'copying {role}.log from {host} timed out', flush=True)
        # Last, so every vLLM rank has unmounted its segment before the master goes away.
        _stop(master)
        if master_sink is not None:
            master_sink.close()
        _wait_gpu_free()
        status['teardown_end_wall'] = time.time()
        counts = _kernel_warnings_since(status['kernel_uptime_at_start'])
        status['kernel_warnings_during_case'] = counts
        new_warnings = {host: count for host, count in counts.items() if count != 0}
        (case / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
        if new_warnings and KERNEL_WARN_ABORT:
            (run_root / 'KERNEL_WARN_ABORT').write_text(f'{case.name} {json.dumps(new_warnings)}\n', encoding='utf-8')
            # SystemExit bypasses --keep-going: no further case may load these hosts.
            raise SystemExit(f'new kernel warnings after {case.name}: {new_warnings}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', required=True)
    parser.add_argument('--model', choices=sorted(MODELS), required=True)
    parser.add_argument('--cases', nargs='+', required=True, help='parallel:duration')
    parser.add_argument('--request-timeout', type=float, default=10800.0)
    parser.add_argument('--mooncake-timeout', type=int, default=10800)
    parser.add_argument('--grace', type=float, default=600.0)
    parser.add_argument('--keep-going', action='store_true', help='continue with the next case after a failure')
    parser.add_argument('--prefix-smoke', action='store_true', help='run the answer/prefix-reuse smoke before AgentX')
    parser.add_argument('--prefix-smoke-only', action='store_true', help='with --prefix-smoke, skip AgentX')
    parser.add_argument(
        '--first-token-checks', type=int, default=0, help='with --prefix-smoke, compare N prompts prefiller-alone vs P/D'
    )
    parser.add_argument(
        '--client',
        choices=('agentx', 'staircase'),
        default='agentx',
        help='staircase: bench_decode_staircase.py, each case G:SECONDS (G requests per step, 0 = one per D engine)',
    )
    parser.add_argument('--staircase-args', default='', help='extra bench_decode_staircase.py arguments, one string')
    args = parser.parse_args()
    if args.client == 'staircase' and (P_PEERS or D_PEERS):
        # The prefix warm-up and the KV / preemption checks read exactly one P and one D instance.
        raise SystemExit('--client staircase needs one P and one D instance (unset PD_P_PEERS / PD_D_PEERS)')
    # Started with `setsid nohup ... &`, this process inherits SIGINT=ignored, which children would inherit too and
    # then ignore the SIGINT teardown. A Python handler is reset to default on exec, so children get SIG_DFL.
    # SIGTERM becomes SystemExit so the per-case `finally` still tears down P, proxy, sampler and the remote services.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    lock = open(LOCK_PATH, 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f'another orchestrator holds {LOCK_PATH}; refusing to start a concurrent sweep')
    lock.write(f'{os.getpid()} {args.run_root}\n')
    lock.flush()
    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    for host in (*P_PEERS, *_decode_hosts(), *D_HEADLESS):
        _ssh(host, f'mkdir -p {REMOTE_ROOT}/runs/{run_root.name}')
    for value in args.cases:
        parallel, duration = value.split(':')
        try:
            run_case(args.model, int(parallel), int(duration), args, run_root)
        except Exception:
            if not args.keep_going:
                raise


if __name__ == '__main__':
    main()
