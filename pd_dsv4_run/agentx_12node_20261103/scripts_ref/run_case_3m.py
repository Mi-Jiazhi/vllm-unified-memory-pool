#!/usr/bin/env python3
"""Run isolated AgentX cases on one two-host pair for the three-mode comparison.

pd_dsv4_run/PLAN_agentx_pro_3modes_2node.md. Derived from scripts/run_case_2node.py;
every deployment loads the frozen headrb1 tree and runs P with
MultiConnector[Nixl, MooncakeStore] against a fresh store on A:

  native-tp8-store   UKV_ENABLE=0, split: P TP8 on A, D TP8 on B (API on B)
  native-pp2-store   UKV_ENABLE=0, pp: P and D PP2 x TP4, stage k on host k
  ukv-store          UKV_ENABLE=1, pp, as native-pp2-store plus Unified KV
  blog-s1            UKV_ENABLE=0, quad (PLAN_agentx_pro_blog_layouts_4node.md):
                     P PP2 x TP8 on A + B, D PP2 x TP8 on QUAD_D_A + QUAD_D_B,
                     MoE-TP (no expert parallel) on both

Each case: GPU-idle check on every host -> store -> (MPS for Unified KV) -> D and
P halves on A and the remote hosts -> proxy -> optional hook commands (smoke
checks) -> 1 Hz sampler -> AIPerf `inferencex-agentx-mvp` (skipped when the case
duration is 0) -> teardown and GPU-free wait on every host.

Env: PAIR_A (this host), PAIR_B, PAIR_B_SSH_PORT, QUAD_D_A / QUAD_D_B and their
*_SSH_PORT (quad), AGX_ROOT, the UKV_* serving knobs of start_3m.sh,
AGX_REQUEST_TIMEOUT (AIPerf request timeout, default 3600), AGX_STORE_POOL
(default "600 GB"), UKV_STORE_POOL_B (second pool owner on B).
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
from typing import IO, List, NamedTuple, Optional, Tuple

DATASET_SHA256 = 'e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef'
# AIPerf resolves the tokenizer as a Hub id (from HF_HOME in offline mode); an
# absolute snapshot path is wrongly treated as a Hub id, so keep the Hub id here.
TOKENIZER = 'sgl-project/DeepSeek-V4-Flash-FP8'
SERVED_MODEL = 'dsv4-flash'
MPS_PIPE = '/tmp/ukv-mps/pipe'
MPS_LOG = '/tmp/ukv-mps/log'
# deployment -> (label, env, defaults the caller's env may override)
DEPLOYMENTS = {
    'native-tp8-store': ('native_tp8_store',
                         {'UKV_ENABLE': '0', 'UKV_LAYOUT': 'split', 'UKV_PP': '1', 'UKV_TP': '8'}, {}),
    'native-pp2-store': ('native_pp2tp4_store',
                         {'UKV_ENABLE': '0', 'UKV_LAYOUT': 'pp', 'UKV_PP': '2', 'UKV_TP': '4'}, {}),
    'ukv-store': ('ukv_store', {'UKV_ENABLE': '1', 'UKV_LAYOUT': 'pp', 'UKV_PP': '2', 'UKV_TP': '4'}, {}),
    'blog-s1': ('blog_s1', {'UKV_ENABLE': '0', 'UKV_LAYOUT': 'quad', 'UKV_PP': '2', 'UKV_TP': '8'},
                {'UKV_P_EP': '0', 'UKV_D_EP': '0'}),
}
A_IP = os.environ['PAIR_A']
B_IP = os.environ['PAIR_B']
D_A_IP = os.environ.get('QUAD_D_A', '')
D_B_IP = os.environ.get('QUAD_D_B', '')


def _ssh(ip: str, port_var: str) -> List[str]:
    return ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no', '-o', 'ServerAliveInterval=30',
            '-p', os.environ.get(port_var, '22'), f'root@{ip}']


SSH_B = _ssh(B_IP, 'PAIR_B_SSH_PORT')


class Remote(NamedTuple):
    """A host other than A: its tag names env_<tag>.sh, <role>_<tag>.log and <tag>_<role>.pgid."""
    tag: str
    ip: str
    ssh: List[str]
    roles: Tuple[str, ...]
    node_rank: str
P_PORT = int(os.environ.get('UKV_P_PORT', '8100'))
D_PORT = int(os.environ.get('UKV_D_PORT', '8200'))
PROXY_PORT = int(os.environ.get('AGX_PROXY_PORT', '8192'))
# Env handed to the remote halves (the launcher derives the rest itself).
B_ENV_KEYS = ('MODEL_PATH', 'VLLM_PYTHON', 'HF_HUB_OFFLINE', 'HF_HOME', 'VLLM_NO_USAGE_STATS',
              'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'PAIR_A', 'PAIR_B', 'PAIR_B_SSH_PORT', 'AGX_ROOT',
              'QUAD_D_A', 'QUAD_D_B')
GPU_QUERY = 'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits'


def _run_ssh(ssh: List[str], command: str, timeout: float = 120.0, check: bool = False,
             stdin: Optional[str] = None) -> str:
    result = subprocess.run(ssh + [command], input=stdin, capture_output=True, text=True,
                            timeout=timeout, check=check)
    return result.stdout


def _ssh_b(command: str, timeout: float = 120.0, check: bool = False, stdin: Optional[str] = None) -> str:
    return _run_ssh(SSH_B, command, timeout, check, stdin)


def _remotes(layout: str) -> List[Remote]:
    if layout == 'split':
        return [Remote('b', B_IP, SSH_B, ('decode',), '1')]
    if layout == 'quad':
        if not (D_A_IP and D_B_IP):
            raise RuntimeError('UKV_LAYOUT=quad needs QUAD_D_A and QUAD_D_B')
        return [Remote('b', B_IP, SSH_B, ('prefill',), '1'),
                Remote('c', D_A_IP, _ssh(D_A_IP, 'QUAD_D_A_SSH_PORT'), ('decode',), '0'),
                Remote('d', D_B_IP, _ssh(D_B_IP, 'QUAD_D_B_SSH_PORT'), ('decode',), '1')]
    return [Remote('b', B_IP, SSH_B, ('decode', 'prefill'), '1')]


def _a_roles(layout: str) -> Tuple[str, ...]:
    return ('prefill',) if layout in ('split', 'quad') else ('decode', 'prefill')


def _d_host(layout: str) -> str:
    """Where D's API server listens, as seen from A."""
    return {'split': B_IP, 'quad': D_A_IP}.get(layout, '127.0.0.1')


def _start_remote(remote: Remote, case: Path, env: dict, scripts: Path) -> None:
    """Start the remote host's halves in their own sessions."""
    exports = {key: env[key] for key in env if key.startswith('UKV_') or key in B_ENV_KEYS}
    exports['UKV_NODE_RANK'] = remote.node_rank
    script = ''.join(f'export {key}={shlex.quote(value)}\n' for key, value in sorted(exports.items()))
    tag = remote.tag
    _run_ssh(remote.ssh, f'mkdir -p {case} && cat > {case}/env_{tag}.sh', stdin=script, check=True)
    for role in remote.roles:
        _run_ssh(remote.ssh, f'cd {case} && source env_{tag}.sh && : > {role}_{tag}.log && '
                 f'(setsid bash {scripts}/start_3m.sh {role} >> {role}_{tag}.log 2>&1 < /dev/null & '
                 f'echo $! > {case}/{tag}_{role}.pgid)', check=True)


def _sessions(remote: Remote, case: Path) -> str:
    return ' '.join(f'$(cat {case}/{remote.tag}_{role}.pgid 2>/dev/null)' for role in remote.roles)


def _remote_alive(remote: Remote, case: Path) -> bool:
    checks = ' && '.join(f'kill -0 $(cat {case}/{remote.tag}_{role}.pgid) 2>/dev/null' for role in remote.roles)
    return 'alive' in _run_ssh(remote.ssh, f'{checks} && echo alive')


def _follow_remote(remote: Remote, case: Path) -> List[subprocess.Popen]:
    """Append the remote logs to this host's prefill.log / decode.log, whole lines per write."""
    followers = []
    for role in remote.roles:
        command = (f'{shlex.join(remote.ssh)} "tail -n +1 -F {case}/{role}_{remote.tag}.log" '
                   f"| awk '{{print; fflush()}}' >> {case}/{role}.log")
        followers.append(subprocess.Popen(['bash', '-c', command], stdin=subprocess.DEVNULL,
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                          start_new_session=True))
    return followers


def _stop_remotes(remotes: List[Remote], case: Path, grace: int = 90) -> None:
    """TERM the remote engines (the session leaders), KILL what is left after the grace period.

    All hosts get TERM first so no stage waits on a peer that is already gone.
    A group-wide signal would also hit the workers and peer-fetch children
    mid-operation, which faults their teardown.
    """
    def stop(remote: Remote) -> subprocess.Popen:
        sessions = _sessions(remote, case)
        command = (f'for s in {sessions}; do kill -TERM $s 2>/dev/null; done; '
                   f'for i in $(seq {grace}); do left=0; for s in {sessions}; do pgrep -s $s >/dev/null && left=1; '
                   f'done; [ $left = 0 ] && break; sleep 1; done; '
                   f'for s in {sessions}; do pkill -KILL -s $s 2>/dev/null; done; '
                   f'pkill -f "tail -n \\+1 -F {case}/" 2>/dev/null; true')
        return subprocess.Popen(remote.ssh + [command], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    for process in [stop(remote) for remote in remotes]:
        try:
            process.wait(timeout=grace + 60)
        except subprocess.TimeoutExpired:
            process.kill()


def _healthy(url: str, timeout: float = 2.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as response:
            return response.status == 200
    except OSError:
        return False


def _start(command: List[str], log_path: Path, env: dict, cwd: Path) -> Tuple[subprocess.Popen, IO]:
    # Append mode: B's followed log lines land in the same file, and the
    # engine's own file offset would overwrite them otherwise.
    log_path.write_text('')
    sink = log_path.open('a', buffering=1)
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


def _wait_services(engines: List[subprocess.Popen], case: Path, layout: str, timeout: float = 2400.0) -> None:
    d_host = _d_host(layout)
    deadline = time.monotonic() + timeout
    checks = 0
    while time.monotonic() < deadline:
        for process in engines:
            if process.poll() is not None:
                raise RuntimeError(f'an engine on A exited during startup: {process.returncode}')
        if checks % 3 == 0:
            for remote in _remotes(layout):
                if not _remote_alive(remote, case):
                    raise RuntimeError(f'the engine half on {remote.ip} exited during startup')
        checks += 1
        if _healthy(f'http://127.0.0.1:{P_PORT}/health') and _healthy(f'http://{d_host}:{D_PORT}/health'):
            return
        time.sleep(10)
    raise TimeoutError(f'P/D services did not become healthy in {timeout:.0f} s')


# Bounce the MPS daemon on B. The script goes in on stdin (bash -s): a command
# line naming nvidia-cuda-mps would match its own pkill.
_MPS_STOP_SH = (f'export CUDA_MPS_PIPE_DIRECTORY={MPS_PIPE} CUDA_MPS_LOG_DIRECTORY={MPS_LOG}; '
                f'[ -S {MPS_PIPE}/control ] && (echo quit | timeout 30 nvidia-cuda-mps-control >/dev/null 2>&1; '
                f'sleep 3); pkill -f nvidia-cuda-mps; sleep 2; '
                f'rm -f {MPS_PIPE}/control {MPS_PIPE}/control_lock {MPS_PIPE}/control_privileged; true')
_MPS_START_SH = (f'{_MPS_STOP_SH}; mkdir -p {MPS_PIPE} {MPS_LOG}; '
                 f'CUDA_MPS_PIPE_DIRECTORY={MPS_PIPE} CUDA_MPS_LOG_DIRECTORY={MPS_LOG} '
                 f'nvidia-cuda-mps-control -d < /dev/null > /dev/null 2>&1; sleep 2')


def _stop_mps() -> None:
    subprocess.run(['bash', '-s'], input=_MPS_STOP_SH, text=True, check=False, capture_output=True)
    _ssh_b('bash -s', stdin=_MPS_STOP_SH)


def _start_mps() -> None:
    subprocess.run(['bash', '-s'], input=_MPS_START_SH, text=True, check=False, capture_output=True)
    if not Path(MPS_PIPE, 'control').exists():
        raise RuntimeError('MPS daemon did not start on A')
    _ssh_b('bash -s', stdin=_MPS_START_SH)
    if 'up' not in _ssh_b(f'[ -S {MPS_PIPE}/control ] && echo up'):
        raise RuntimeError('MPS daemon did not start on B')


def _store(scripts: Path, env: dict, *args: str) -> None:
    subprocess.run(['bash', str(scripts / 'store_master_3m.sh'), *args], env=env, check=True)


def _post(url: str, body: dict, timeout: float = 600.0) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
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
        text = decode_log.read_text(errors='ignore')
        # Worker_TP<i>, or Worker_PP<k>_TP<i> under pipeline parallelism.
        ready = {m.group(1) for line in text.splitlines() if 'peer fetch READY' in line
                 for m in [re.search(r'(Worker_(?:PP\d+_)?TP\d+)', line)] if m}
        if len(ready) >= ranks:
            return sent
        _post(f'http://127.0.0.1:{PROXY_PORT}/v1/completions',
              {'model': SERVED_MODEL, 'prompt': 'Unified KV peer fetch warmup.', 'max_tokens': 16, 'temperature': 0})
        sent += 1
        time.sleep(2)
    raise TimeoutError('peer fetch did not reach READY on every decode rank')


def _gpu_used(layout: str) -> dict:
    """MiB in use per GPU, keyed by host IP (A first)."""
    local = subprocess.run(GPU_QUERY.split(), capture_output=True, text=True, check=False).stdout.split()
    used = {A_IP: [float(v) for v in local]}
    for remote in _remotes(layout):
        used[remote.ip] = [float(v) for v in _run_ssh(remote.ssh, GPU_QUERY).split()]
    return used


def _gpus_free(used: dict) -> bool:
    # A host agent keeps ~68 MiB on every GPU; anything above 2 GiB is a process.
    return all(len(values) == 8 and all(v < 2048 for v in values) for values in used.values())


def _check_gpus_idle(layout: str) -> None:
    used = _gpu_used(layout)
    if not _gpus_free(used):
        raise RuntimeError(f'GPUs not idle before the case: {used}')


def _wait_gpu_free(layout: str, timeout: float = 300.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _gpus_free(_gpu_used(layout)):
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
    label, mode_env, mode_defaults = DEPLOYMENTS[args.deployment]
    ukv = mode_env['UKV_ENABLE'] == '1'
    layout = mode_env['UKV_LAYOUT']
    remotes = _remotes(layout)
    d_host = _d_host(layout)
    case = run_root / f'{label}_p{parallel}'
    case.mkdir(parents=True, exist_ok=False)

    no_proxy = ','.join(['127.0.0.1', 'localhost', A_IP] + [remote.ip for remote in remotes])
    env = dict(mode_defaults)
    env.update(os.environ)
    env.update(
        {
            'MODEL_PATH': args.model_path,
            'VLLM_PYTHON': args.vllm_python,
            'HF_HUB_OFFLINE': '1',
            'HF_HOME': args.hf_home,
            'VLLM_NO_USAGE_STATS': '1',
            'OMP_NUM_THREADS': '4',
            'OPENBLAS_NUM_THREADS': '4',
            'no_proxy': no_proxy,
            'NO_PROXY': no_proxy,
            'UKV_STORE': '1',
            'UKV_NODE_RANK': '0',
            **mode_env,
        }
    )
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        env.pop(key, None)
    pool = env.get('AGX_STORE_POOL', '600 GB')
    request_timeout = float(env.get('AGX_REQUEST_TIMEOUT', '3600'))
    followers: List[subprocess.Popen] = []
    started: List[Remote] = []
    engines: List[subprocess.Popen] = []
    helpers: List[subprocess.Popen] = []
    sinks: List[IO] = []
    status = {
        'deployment': args.deployment,
        'label': label,
        'parallel': parallel,
        'duration': duration,
        'pair': {'A': A_IP, **{remote.tag.upper(): remote.ip for remote in remotes}},
        'status': 'starting',
        'case_start_wall': time.time(),
        'env_overrides': {key: env[key] for key in sorted(env) if key.startswith(('UKV_', 'AGX_'))},
        'store_pool': pool,
        'request_timeout_s': request_timeout,
        'vllm_python': args.vllm_python,
    }
    try:
        _check_gpus_idle(layout)
        if (ukv and env.get('UKV_MPS', '1') == '1') or env.get('UKV_FORCE_MPS') == '1':
            _start_mps()
        # A store left by an earlier case would leak its keys into this one.
        _store(scripts, env, '--stop')
        _store(scripts, env, str(case / 'store'), pool)
        for role in _a_roles(layout):
            process, sink = _start(['bash', str(scripts / 'start_3m.sh'), role], case / f'{role}.log', env, case)
            engines.append(process)
            sinks.append(sink)
        if 'decode' not in _a_roles(layout):
            (case / 'decode.log').write_text('')
        for remote in remotes:
            started.append(remote)
            _start_remote(remote, case, env, scripts)
            followers += _follow_remote(remote, case)
        _wait_services(engines, case, layout)
        status['services_ready_wall'] = time.time()

        proxy_command = [
            args.vllm_python, str(scripts / 'ukv_proxy.py'),
            '--port', str(PROXY_PORT),
            '--prefiller-hosts', '127.0.0.1', '--prefiller-ports', str(P_PORT),
            '--decoder-hosts', d_host, '--decoder-ports', str(D_PORT),
            '--inject-thinking-high',
            '--request-log', str(case / 'requests.jsonl'),
        ]
        if not ukv:
            proxy_command.append('--no-require-unified-kv-handoff')
        proxy, sink = _start(proxy_command, case / 'proxy.log', env, case)
        helpers.append(proxy)
        sinks.append(sink)
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline and not _healthy(f'http://127.0.0.1:{PROXY_PORT}/healthcheck'):
            if proxy.poll() is not None:
                raise RuntimeError(f'proxy exited during startup: {proxy.returncode}')
            time.sleep(2)
        if not _healthy(f'http://127.0.0.1:{PROXY_PORT}/healthcheck'):
            raise RuntimeError('proxy did not become ready')
        if ukv:
            status['peer_fetch_warmup_requests'] = _peer_fetch_warmup(
                case / 'decode.log', ranks=int(mode_env['UKV_PP']) * int(mode_env['UKV_TP']))
        else:
            # Opens the P/D NIXL handshake before any timed request.
            _post(f'http://127.0.0.1:{PROXY_PORT}/v1/completions',
                  {'model': SERVED_MODEL, 'prompt': 'NIXL handshake warmup.', 'max_tokens': 16, 'temperature': 0})
        # Keep requests.jsonl to the benchmark's own traffic.
        if (case / 'requests.jsonl').exists():
            (case / 'requests.jsonl').rename(case / 'requests_warmup.jsonl')

        hook_env = dict(env, P_URL=f'http://127.0.0.1:{P_PORT}', D_URL=f'http://{d_host}:{D_PORT}',
                        PROXY_URL=f'http://127.0.0.1:{PROXY_PORT}', CASE_DIR=str(case))
        status['hooks'] = []
        for index, hook in enumerate(args.hook or []):
            with (case / f'hook{index}.log').open('w', buffering=1) as hook_log:
                result = subprocess.run(['bash', '-c', hook], cwd=case, stdout=hook_log, stderr=subprocess.STDOUT,
                                        env=hook_env)
            status['hooks'].append({'command': hook, 'returncode': result.returncode})
            if result.returncode != 0:
                raise RuntimeError(f'hook {index} failed with {result.returncode}: {hook}')
        if (case / 'requests.jsonl').exists():
            (case / 'requests.jsonl').rename(case / 'requests_hooks.jsonl')

        if duration > 0:
            sampler_command = [
                args.client_python, str(scripts / 'kv_sampler.py'),
                '--prefill-port', str(P_PORT), '--decode-port', str(D_PORT), '--decode-host', d_host,
                *[arg for remote in remotes for arg in ('--remote-gpu-ssh', shlex.join(remote.ssh))],
                '--interval', '1',
                # Warmup can exceed an hour at high parallel; teardown stops the sampler.
                '--duration', str(duration + 21600),
                '--output', str(case / 'metrics.jsonl'),
            ]
            sampler, sink = _start(sampler_command, case / 'sampler.log', env, case)
            helpers.append(sampler)
            sinks.append(sink)

            command = [
                args.client_python, '-m', 'aiperf', 'profile',
                '--scenario', 'inferencex-agentx-mvp',
                '--url', f'http://127.0.0.1:{PROXY_PORT}',
                '--endpoint-type', 'chat',
                '--model', SERVED_MODEL,
                '--concurrency', str(parallel),
                '--benchmark-duration', str(float(duration)),
                '--random-seed', '42',
                '--use-server-token-count',
                '--artifact-dir', str(case / 'perf_out' / 'aiperf'),
                '--ui', 'simple',
                '--tokenizer', TOKENIZER,
                '--request-timeout-seconds', str(request_timeout),
                '--benchmark-grace-period', '600.0',
                '--max-context-length', '262144',
                '--num-dataset-entries', str(parallel),
                '--hf-weka-dataset', str(Path(args.dataset_dir).resolve()),
                '--unsafe-override',
            ]
            status['command'] = command
            status['client_start_wall'] = time.time()
            (case / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
            with (case / 'client.log').open('w', buffering=1) as client_log:
                result = subprocess.run(command, cwd=case, stdout=client_log, stderr=subprocess.STDOUT, env=env)
            status['client_end_wall'] = time.time()
            status['client_returncode'] = result.returncode
            if result.returncode != 0:
                raise RuntimeError(f'AIPerf client exited with {result.returncode}')
        status['status'] = 'completed'
    except BaseException as exc:
        status['status'] = 'failed'
        status['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        # A second Ctrl-C must not abandon engines mid-teardown.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        (case / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
        for process in reversed(helpers):
            _stop(process)
        # TERM the head's API servers first, then the remote sessions, so no
        # stage waits on a peer stage that is already gone.
        for process in engines:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
        if started:
            _stop_remotes(started, case)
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
        for remote in started:
            names = ' '.join(f'{role}_{remote.tag}.log' for role in remote.roles)
            pulled = subprocess.run(
                f'{shlex.join(remote.ssh)} "tar -C {case} -cf - {names} env_{remote.tag}.sh" | tar -C {case} -xf -',
                shell=True, check=False)
            status[f'{remote.tag}_logs_copied'] = pulled.returncode == 0
        for sink in sinks:
            sink.close()
        try:
            _store(scripts, env, '--stop')
        except subprocess.CalledProcessError:
            status['store_stop_failed'] = True
        if ukv or env.get('UKV_FORCE_MPS') == '1':
            _stop_mps()
        try:
            _wait_gpu_free(layout)
        finally:
            status['teardown_end_wall'] = time.time()
            (case / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, _interrupt)


def _interrupt(signum, frame) -> None:
    raise KeyboardInterrupt(f'signal {signum}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', required=True, help='new directory for this run (must not exist)')
    parser.add_argument('--cases', nargs='+', required=True,
                        help='PARALLEL:DURATION_SECONDS, e.g. 64:1800; duration 0 = hooks only')
    parser.add_argument('--scripts-dir', default=str(Path(__file__).resolve().parent))
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--dataset-dir', required=True, help='cc-traces-weka-062126-256k snapshot dir with traces.jsonl')
    parser.add_argument('--hf-home', required=True, help='HF_HOME that caches the tokenizer Hub id')
    parser.add_argument('--vllm-python', required=True)
    parser.add_argument('--client-python', required=True, help='python that has aiperf==0.12.0 installed')
    parser.add_argument('--deployment', choices=sorted(DEPLOYMENTS), required=True)
    parser.add_argument('--hook', action='append',
                        help='shell command run after the proxy is up and before AIPerf (repeatable); '
                             'env: P_URL, D_URL, PROXY_URL, CASE_DIR')
    args = parser.parse_args()

    digest = _sha256(Path(args.dataset_dir) / 'traces.jsonl')
    if digest != DATASET_SHA256:
        raise SystemExit(f'traces.jsonl sha256 mismatch: {digest}')
    # The sweep's SIGTERM becomes a normal exit so the current case tears down.
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    run_root = Path(args.run_root).resolve()
    run_root.mkdir(parents=True, exist_ok=False)
    for value in args.cases:
        parallel, duration = value.split(':')
        run_case(args, int(parallel), int(duration), run_root)


if __name__ == '__main__':
    main()
