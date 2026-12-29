#!/usr/bin/env python3
"""Run AgentX cases on one four- or eight-host group of the layout comparison.

Multi-instance form of scripts4n/run_case_3m.py (native vLLM P/D, no Unified
KV). Every P runs MultiConnector[Nixl, MooncakeStore] against one store on the
group head; the proxy keeps each AgentX session on one P (--sticky-prefill).

  A  2P2D, four TP8 instances, one per host: P0 P1 D0 D1
  B  3P1D, four TP8 instances, one per host: P0 P1 P2 D0
  C  3P1D, four PP4 x TP2 instances, stage k on host k: GPUs 0-1 P0, 2-3 P1,
     4-5 P2, 6-7 D0 on every host
  E  2P2D, four PP2 x TP4 instances (UKV_STACK=main only): hosts 0-1 carry P0
     (GPUs 0-3) and D0 (GPUs 4-7), hosts 2-3 carry P1 and D1; stage k on the
     pair's host k
  H  3P1D (UKV_STACK=main only): hosts 0-1 carry a PP2 x TP4 P0 (GPUs 0-3) and
     D0 (GPUs 4-7) as in E, P1 and P2 are TP8 on hosts 2 and 3

Eight-host groups (UKV_STACK=main only):
  A8  4P4D, TP8: P0-P3 on hosts 0-3, D0-D3 on hosts 4-7
  B8  5P3D, TP8: P0-P4 on hosts 0-4, D0-D2 on hosts 5-7
  E8  4P4D, PP2 x TP4: E on four host pairs (P_i / D_i on hosts 2i, 2i+1)
  H8  5P3D: E's pairs on hosts 0-5 (P0-P2 / D0-D2), P3 and P4 TP8 on hosts 6, 7
  A8m, B8m, E8m  as A8, B8, E8 (the MTP + Humming D round)
  H8m 5P3D: as H8, but P3 and P4 are single-host PP2 x TP4 on hosts 6, 7
Three-host gate (UKV_STACK=main only):
  G3  hosts 0-1 carry a PP2 x TP4 P0 (GPUs 0-3) and D0 (GPUs 4-7) as in E,
      P1 is a single-host PP2 x TP4 on host 2
Two-host pair (UKV_STACK=main only):
  A2  1P1D, TP8: P0 on host 0, D0 on host 1

Each case: GPU-idle check on every host -> store -> every instance part (one
SSH session per part, head included) -> proxy -> NIXL handshake for every P/D
pair -> hooks -> 1 Hz sampler -> AIPerf `inferencex-agentx-mvp` (skipped when
the duration is 0) -> teardown and GPU-free wait on every host.

UKV_STACK=main (PLAN_agentx_12node_main_baseline.md) runs every part with
start_main.sh instead: upstream vLLM main, P -> D over MooncakeConnector with
the reference proxy (mc_proxy.py), the MAIN_* knobs; layouts A, B, E and H.

Env: GROUP_HOSTS (four or eight IPs, this host first), AGX_ROOT, the UKV_* serving knobs
of start_inst.sh (or MAIN_* of start_main.sh), AGX_STORE_POOL ("700 GB"),
AGX_REQUEST_TIMEOUT (10800), AGX_GRACE (600), AGX_BURST_PHASE_STARTS (1: AIPerf
--burst-phase-starts, which bursts both the WARMUP and the PROFILING start),
MAIN_MODEL_KIND (dsv4 | glm51: AIPerf tokenizer, served name, trace context cap
and the proxy's DeepSeek-V4 thinking injection).
"""

import argparse
import hashlib
import json
import os
import resource
import shlex
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import IO, List, NamedTuple, Optional, Tuple

DATASET_SHA256 = os.environ.get(
    'AGX_DATASET_SHA256',
    'e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef',
)


class ModelKind(NamedTuple):
    # AIPerf resolves the tokenizer as a Hub id (from HF_HOME in offline mode).
    tokenizer: str
    served: str
    # AIPerf drops whole traces whose recorded peak (prompt + output) exceeds this.
    max_context: int
    inject_thinking_high: bool


# GLM-5.1's 202752 window less room for the chat template and re-tokenization drift.
MODEL_KINDS = {
    'dsv4': ModelKind('sgl-project/DeepSeek-V4-Flash-FP8', 'dsv4-flash', 262144, True),
    'glm51': ModelKind('zai-org/GLM-5.1-FP8', 'glm-5.1', 200000, False),
    'dsv32': ModelKind('deepseek-ai/DeepSeek-V3.2', 'deepseek-v3.2', 160000, False),
}
MODEL_KIND = MODEL_KINDS[os.environ.get('MAIN_MODEL_KIND', 'dsv4')]
MODEL_KIND = MODEL_KIND._replace(
    max_context=int(
        os.environ.get(
            'AGX_MAX_CONTEXT_LENGTH',
            os.environ.get('MAIN_MAX_MODEL_LEN', MODEL_KIND.max_context),
        )
    )
)
TOKENIZER = MODEL_KIND.tokenizer
SERVED_MODEL = MODEL_KIND.served
PROXY_PORT = 8192
GPU_QUERY = 'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits'
PART_ENV_KEYS = ('MODEL_PATH', 'VLLM_PYTHON', 'HF_HUB_OFFLINE', 'HF_HOME', 'VLLM_NO_USAGE_STATS',
                 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'AGX_ROOT', 'GROUP_HOSTS')


class Instance(NamedTuple):
    name: str
    role: str
    tp: int
    hosts: Tuple[str, ...]
    gpus: str
    port: int
    master_port: int
    side_port: int
    bootstrap_port: int = 0
    # Pipeline stages; 0 = one per host (a single host with pp > 1 runs PP x TP on its GPUs).
    pp: int = 0
    dp: int = 1

    @property
    def url(self) -> str:
        return f'http://{self.hosts[0]}:{self.port}'


def topology(group: str, hosts: List[str]) -> List[Instance]:
    def p(i: int, tp: int, inst_hosts, gpus: str, pp: int = 0, dp: int = 1) -> Instance:
        return Instance(f'p{i}', 'prefill', tp, tuple(inst_hosts), gpus, 8100 + i, 29610 + 10 * i, 5559 + 10 * i,
                        8998 + i, pp, dp)

    def d(j: int, tp: int, inst_hosts, gpus: str, pp: int = 0, dp: int = 1) -> Instance:
        return Instance(f'd{j}', 'decode', tp, tuple(inst_hosts), gpus, 8200 + j, 29710 + 10 * j, 5659 + 10 * j,
                        0, pp, dp)

    all_gpus = '0,1,2,3,4,5,6,7'
    group = {'A8m': 'A8', 'B8m': 'B8', 'E8m': 'E8'}.get(group, group)
    if group == 'A':
        return [p(0, 8, hosts[:1], all_gpus), p(1, 8, hosts[1:2], all_gpus),
                d(0, 8, hosts[2:3], all_gpus), d(1, 8, hosts[3:4], all_gpus)]
    if group == 'B':
        return [p(i, 8, hosts[i:i + 1], all_gpus) for i in range(3)] + [d(0, 8, hosts[3:4], all_gpus)]
    if group == 'C':
        return [p(i, 2, hosts, f'{2 * i},{2 * i + 1}') for i in range(3)] + [d(0, 2, hosts, '6,7')]
    if group == 'E':
        # Two host pairs, each with one PP2 x TP4 P (GPUs 0-3) and D (GPUs 4-7).
        return [p(i, 4, hosts[2 * i:2 * i + 2], '0,1,2,3') for i in range(2)] + \
               [d(j, 4, hosts[2 * j:2 * j + 2], '4,5,6,7') for j in range(2)]
    if group == 'H':
        return [p(0, 4, hosts[:2], '0,1,2,3'), p(1, 8, hosts[2:3], all_gpus), p(2, 8, hosts[3:4], all_gpus),
                d(0, 4, hosts[:2], '4,5,6,7')]
    if group == 'A8':
        return [p(i, 8, hosts[i:i + 1], all_gpus) for i in range(4)] + \
               [d(j, 8, hosts[4 + j:5 + j], all_gpus) for j in range(4)]
    if group == 'A8p2':
        return [p(i, 4, hosts[i:i + 1], all_gpus, pp=2) for i in range(4)] + \
               [d(j, 8, hosts[4 + j:5 + j], all_gpus) for j in range(4)]
    if group == 'B8':
        return [p(i, 8, hosts[i:i + 1], all_gpus) for i in range(5)] + \
               [d(j, 8, hosts[5 + j:6 + j], all_gpus) for j in range(3)]
    if group == 'B8p2':
        return [p(i, 4, hosts[i:i + 1], all_gpus, pp=2) for i in range(5)] + \
               [d(j, 8, hosts[5 + j:6 + j], all_gpus) for j in range(3)]
    if group == 'E8':
        return [p(i, 4, hosts[2 * i:2 * i + 2], '0,1,2,3') for i in range(4)] + \
               [d(j, 4, hosts[2 * j:2 * j + 2], '4,5,6,7') for j in range(4)]
    if group == 'H8':
        return [p(i, 4, hosts[2 * i:2 * i + 2], '0,1,2,3') for i in range(3)] + \
               [p(3, 8, hosts[6:7], all_gpus), p(4, 8, hosts[7:8], all_gpus)] + \
               [d(j, 4, hosts[2 * j:2 * j + 2], '4,5,6,7') for j in range(3)]
    if group == 'H8m':
        return [p(i, 4, hosts[2 * i:2 * i + 2], '0,1,2,3') for i in range(3)] + \
               [p(3, 4, hosts[6:7], all_gpus, pp=2), p(4, 4, hosts[7:8], all_gpus, pp=2)] + \
               [d(j, 4, hosts[2 * j:2 * j + 2], '4,5,6,7') for j in range(3)]
    if group == 'G3':
        return [p(0, 4, hosts[:2], '0,1,2,3'), p(1, 4, hosts[2:3], all_gpus, pp=2),
                d(0, 4, hosts[:2], '4,5,6,7')]
    if group == 'A2':
        return [p(0, 8, hosts[:1], all_gpus), d(0, 8, hosts[1:2], all_gpus)]
    if group == 'A2dp8':
        return [p(0, 1, hosts[:1], all_gpus, pp=1, dp=8), d(0, 8, hosts[1:2], all_gpus)]
    if group == 'A8dp8':
        return [p(i, 1, hosts[i:i + 1], all_gpus, pp=1, dp=8) for i in range(4)] + \
               [d(j, 8, hosts[4 + j:5 + j], all_gpus) for j in range(4)]
    if group == 'A4dp8d':
        # 2P2D (4 hosts): D0..D1 on hosts[0..1] (PP1xDP8+EP8), P0..P1 on hosts[2..3] (PP1xDP8+EP8)
        return [p(i, 1, hosts[2 + i:3 + i], all_gpus, pp=1, dp=8) for i in range(2)] + \
               [d(j, 1, hosts[j:j + 1], all_gpus, pp=1, dp=8) for j in range(2)]
    if group == 'A8dp8d':
        # D0..D3 on hosts[0..3] (head is D0 with u=0.93 & >2.1TB RAM), P0..P3 on hosts[4..7]; both DP8+EP8
        return [p(i, 1, hosts[4 + i:5 + i], all_gpus, pp=1, dp=8) for i in range(4)] + \
               [d(j, 1, hosts[j:j + 1], all_gpus, pp=1, dp=8) for j in range(4)]
    if group == 'C8dp8':
        return [p(i, 1, hosts[i:i + 1], all_gpus, pp=1, dp=8) for i in range(3)] + \
               [d(j, 8, hosts[3 + j:4 + j], all_gpus) for j in range(5)]
    raise ValueError(group)


EIGHT_HOST_LAYOUTS = ('A8', 'A8p2', 'A8dp8', 'A8dp8d', 'C8dp8', 'B8', 'B8p2', 'E8', 'H8', 'A8m', 'B8m', 'E8m', 'H8m')
HOSTS_NEEDED = {**{layout: 8 for layout in EIGHT_HOST_LAYOUTS}, 'G3': 3, 'A2': 2, 'A2dp8': 2, 'A4dp8d': 4}


HOSTS = os.environ['GROUP_HOSTS'].split()
HEAD = HOSTS[0]
MAIN_STACK = os.environ.get('UKV_STACK', 'ukv') == 'main'


def _ssh(ip: str) -> List[str]:
    # Recreated containers come back with new host keys.
    return ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=/dev/null',
            '-o', 'LogLevel=ERROR', '-o', 'ServerAliveInterval=30', '-p', '36022', f'root@{ip}']


def _run_ssh(ip: str, command: str, timeout: float = 120.0, check: bool = False,
             stdin: Optional[str] = None) -> str:
    result = subprocess.run(_ssh(ip) + [command], input=stdin, capture_output=True, text=True,
                            timeout=timeout, check=check)
    return result.stdout


def _parts(instances: List[Instance]) -> List[Tuple[Instance, int, str]]:
    return [(inst, rank, host) for inst in instances for rank, host in enumerate(inst.hosts)]


def _tag(inst: Instance, rank: int) -> str:
    return f'{inst.name}_r{rank}'


def _start_part(inst: Instance, rank: int, host: str, case: Path, env: dict, scripts: Path) -> None:
    prefixes = ('UKV_', 'MAIN_') if MAIN_STACK else ('UKV_',)
    exports = {key: env[key] for key in env if key.startswith(prefixes) or key in PART_ENV_KEYS}
    exports.update(INST_TP=str(inst.tp), INST_PP=str(inst.pp or len(inst.hosts)), INST_DP=str(inst.dp),
                   INST_HOSTS=' '.join(inst.hosts),
                   INST_NODE_RANK=str(rank), INST_GPUS=inst.gpus, INST_PORT=str(inst.port),
                   INST_MASTER_PORT=str(inst.master_port), INST_SIDE_PORT=str(inst.side_port),
                   INST_BOOTSTRAP_PORT=str(inst.bootstrap_port),
                   UKV_STORE='1' if inst.role == 'prefill' else '0')
    script = ''.join(f'export {key}={shlex.quote(value)}\n' for key, value in sorted(exports.items()))
    tag = _tag(inst, rank)
    parts = case / 'parts'
    launcher = 'start_main.sh' if MAIN_STACK else 'start_inst.sh'
    _run_ssh(host, f'mkdir -p {parts} && cat > {parts}/env_{tag}.sh', stdin=script, check=True)
    _run_ssh(host, f'cd {parts} && source env_{tag}.sh && : > {tag}.log && '
             f'(setsid bash {scripts}/{launcher} {inst.role} >> {tag}.log 2>&1 < /dev/null & '
             f'echo $! > {parts}/{tag}.pgid)', check=True)


def _follow(inst: Instance, rank: int, host: str, case: Path) -> Optional[subprocess.Popen]:
    """Mirror a remote part's log into the same path on the head, whole lines per write."""
    if host == HEAD:
        return None
    path = case / 'parts' / f'{_tag(inst, rank)}.log'
    command = (f'{shlex.join(_ssh(host))} "tail -n +1 -F {path}" '
               f"| awk '{{print; fflush()}}' > {path}")
    return subprocess.Popen(['bash', '-c', command], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True)


def _alive(parts: List[Tuple[Instance, int, str]], case: Path) -> List[str]:
    """Tags of the parts whose session leader is gone."""
    dead = []
    for host in sorted({h for _, _, h in parts}):
        tags = [_tag(inst, rank) for inst, rank, h in parts if h == host]
        checks = '; '.join(f'kill -0 $(cat {case}/parts/{t}.pgid) 2>/dev/null || echo {t}' for t in tags)
        dead += _run_ssh(host, checks).split()
    return dead


def _stop_parts(parts: List[Tuple[Instance, int, str]], case: Path, grace: int = 90) -> None:
    """TERM every part's session leader at once, KILL what is left after the grace period.

    A group-wide signal would also hit the workers mid-operation, which faults
    their teardown; all hosts get TERM first so no stage waits on a peer that
    is already gone.
    """
    def stop(host: str) -> subprocess.Popen:
        sessions = ' '.join(f'$(cat {case}/parts/{_tag(inst, rank)}.pgid 2>/dev/null)'
                            for inst, rank, h in parts if h == host)
        command = (f'for s in {sessions}; do kill -TERM $s 2>/dev/null; done; '
                   f'for i in $(seq {grace}); do left=0; for s in {sessions}; do pgrep -s $s >/dev/null && left=1; '
                   f'done; [ $left = 0 ] && break; sleep 1; done; '
                   f'for s in {sessions}; do pkill -KILL -s $s 2>/dev/null; done; true')
        return subprocess.Popen(_ssh(host) + [command], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    for process in [stop(host) for host in sorted({h for _, _, h in parts})]:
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


def _wait_services(instances: List[Instance], parts, case: Path, timeout: float = 2400.0) -> None:
    deadline = time.monotonic() + timeout
    checks = 0
    while time.monotonic() < deadline:
        if checks % 3 == 0:
            dead = _alive(parts, case)
            if dead:
                raise RuntimeError(f'instance parts exited during startup: {dead}')
        checks += 1
        if all(_healthy(f'{inst.url}/health') for inst in instances):
            return
        time.sleep(10)
    raise TimeoutError(f'instances did not become healthy in {timeout:.0f} s')


def _post(url: str, body: dict, headers: dict, timeout: float = 600.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json', **headers})
    try:
        with opener.open(request, timeout=timeout) as response:
            response.read()
            return response.status == 200
    except Exception:
        return False


def _gpu_used() -> dict:
    return {host: [float(v) for v in _run_ssh(host, GPU_QUERY).split()] for host in HOSTS}


def _gpus_free(used: dict) -> bool:
    # A host agent/shared container keeps up to ~2.8 GiB on local head GPU; anything above 4 GiB is a vLLM process.
    return all(len(values) == 8 and all(v < 4096 for v in values) for values in used.values())


def _wait_gpu_free(timeout: float = 300.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _gpus_free(_gpu_used()):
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
    instances = topology(args.layout or args.group, HOSTS)
    if MAIN_STACK and (args.layout or args.group) not in ('A', 'B', 'E', 'H', 'G3', 'A2', 'A2dp8', 'A4dp8d') + EIGHT_HOST_LAYOUTS:
        raise SystemExit('UKV_STACK=main runs layouts A, B (single-host TP8), E (PP2 x TP4), H, G3, A2, A2dp8, A4dp8d and the '
                         'eight-host ones only')
    if not MAIN_STACK and (args.layout or args.group) in ('H', 'G3', 'A2', 'A2dp8', 'A4dp8d') + EIGHT_HOST_LAYOUTS:
        raise SystemExit(f'layout {args.layout or args.group} needs UKV_STACK=main')
    parts = _parts(instances)
    prefill = [inst for inst in instances if inst.role == 'prefill']
    decode = [inst for inst in instances if inst.role == 'decode']
    case = run_root / f'{args.label or args.group}_p{parallel}'
    (case / 'parts').mkdir(parents=True, exist_ok=False)

    no_proxy = ','.join(['127.0.0.1', 'localhost'] + HOSTS)
    env = dict(os.environ)
    env.update({
        'MODEL_PATH': args.model_path, 'VLLM_PYTHON': args.vllm_python, 'HF_HUB_OFFLINE': '1',
        'HF_HOME': args.hf_home, 'VLLM_NO_USAGE_STATS': '1', 'OMP_NUM_THREADS': '4',
        'OPENBLAS_NUM_THREADS': '4', 'no_proxy': no_proxy, 'NO_PROXY': no_proxy,
        # Session affinity headers for the sticky proxy (subagents carry the parent's id).
        'AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID': 'true',
        'MAIN_SERVED_MODEL': SERVED_MODEL,
    })
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        env.pop(key, None)
    pool = env.get('AGX_STORE_POOL', '700 GB')
    request_timeout = float(env.get('AGX_REQUEST_TIMEOUT', '10800'))
    grace = float(env.get('AGX_GRACE', '600'))
    followers: List[subprocess.Popen] = []
    helpers: List[subprocess.Popen] = []
    sinks: List[IO] = []
    started: List[Tuple[Instance, int, str]] = []
    status = {
        'group': args.layout or args.group,
        'host_group': args.group,
        'label': args.label or args.group,
        'parallel': parallel,
        'duration': duration,
        'grace': grace,
        'max_context_length': MODEL_KIND.max_context,
        'decode_watermark': float(env.get('MAIN_D_WATERMARK', '0.0')),
        'dataset_dir': str(Path(args.dataset_dir).resolve()),
        'dataset_sha256': DATASET_SHA256,
        'dataset_entries': int(env.get('AGX_DATASET_ENTRIES', parallel)),
        'trajectory_start_min_ratio': env.get('AGX_TRAJ_MIN_RATIO'),
        'trajectory_start_max_ratio': env.get('AGX_TRAJ_MAX_RATIO'),
        'hosts': HOSTS,
        'instances': [inst._asdict() for inst in instances],
        'status': 'starting',
        'stack': 'main' if MAIN_STACK else 'ukv',
        'case_start_wall': time.time(),
        'env_overrides': {key: env[key] for key in sorted(env) if key.startswith(('UKV_', 'AGX_', 'MAIN_'))},
        'store_pool': pool,
        'request_timeout_s': request_timeout,
    }
    store = ['bash', str(scripts / 'store_12n.sh')]
    try:
        used = _gpu_used()
        if not _gpus_free(used):
            raise RuntimeError(f'GPUs not idle before the case: {used}')
        # A store left by an earlier case would leak its keys into this one.
        subprocess.run(store + ['--stop'], env=env, check=True)
        subprocess.run(store + [str(case / 'store'), pool], env=env, check=True)
        for inst, rank, host in parts:
            started.append((inst, rank, host))
            _start_part(inst, rank, host, case, env, scripts)
            follower = _follow(inst, rank, host, case)
            if follower is not None:
                followers.append(follower)
        _wait_services(instances, parts, case)
        status['services_ready_wall'] = time.time()

        endpoints = [
            '--prefiller-hosts', *[inst.hosts[0] for inst in prefill],
            '--prefiller-ports', *[str(inst.port) for inst in prefill],
            '--decoder-hosts', *[inst.hosts[0] for inst in decode],
            '--decoder-ports', *[str(inst.port) for inst in decode],
            *(['--inject-thinking-high'] if MODEL_KIND.inject_thinking_high else []),
            '--request-log', str(case / 'requests.jsonl'),
        ]
        if MAIN_STACK or env.get('UKV_PD_CONNECTOR', 'nixl') == 'mooncake':
            # The reference proxy: session-sticky P, D by in-flight request bytes.
            proxy_command = [
                args.vllm_python, str(scripts / 'mc_proxy.py'), '--port', str(PROXY_PORT), *endpoints,
                '--prefiller-bootstrap-ports', *[str(inst.bootstrap_port) for inst in prefill],
                '--prefiller-dp-size', str(prefill[0].dp),
                '--prefill-routing', 'session', '--decode-routing', 'least_loaded',
                '--handoff-log', str(case / 'handoff.jsonl'),
                '--pd-protocol', 'nixl' if env.get('MAIN_PD_TRANSPORT') == 'nixl' else 'mooncake',
            ]
        else:
            proxy_command = [
                args.vllm_python, str(scripts / 'ukv_proxy.py'), '--port', str(PROXY_PORT), *endpoints,
                '--no-require-unified-kv-handoff', '--sticky-prefill',
            ]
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
        # Opens every D -> P handshake (NIXL or Mooncake bootstrap) before any timed request.
        for i, p_inst in enumerate(prefill):
            for dp_r in range(p_inst.dp):
                for j in range(len(decode)):
                    route = f'{i}:{dp_r},{j}' if p_inst.dp > 1 else f'{i},{j}'
                    ok = _post(f'http://127.0.0.1:{PROXY_PORT}/v1/completions',
                               {'model': SERVED_MODEL, 'prompt': 'NIXL handshake warmup.', 'max_tokens': 16,
                                'temperature': 0}, {'X-PD-Route': route})
                    if not ok:
                        raise RuntimeError(f'handshake warmup p{i}:dp{dp_r} -> d{j} failed')
        for log in ('requests', 'handoff'):
            if (case / f'{log}.jsonl').exists():
                (case / f'{log}.jsonl').rename(case / f'{log}_warmup.jsonl')

        hook_env = dict(env, P_URL=prefill[0].url, D_URL=decode[0].url,
                        PROXY_URL=f'http://127.0.0.1:{PROXY_PORT}', CASE_DIR=str(case))
        status['hooks'] = []
        for index, hook in enumerate(args.hook or []):
            with (case / f'hook{index}.log').open('w', buffering=1) as hook_log:
                result = subprocess.run(['bash', '-c', hook], cwd=case, stdout=hook_log,
                                        stderr=subprocess.STDOUT, env=hook_env)
            status['hooks'].append({'command': hook, 'returncode': result.returncode})
            if result.returncode != 0:
                raise RuntimeError(f'hook {index} failed with {result.returncode}: {hook}')
        for log in ('requests', 'handoff'):
            if (case / f'{log}.jsonl').exists():
                (case / f'{log}.jsonl').rename(case / f'{log}_hooks.jsonl')

        if duration > 0:
            sampler_command = [
                args.client_python, str(scripts / 'kv_sampler_12n.py'), '--local-ip', HEAD,
                *[a for inst in instances for a in ('--instance', f'{inst.name}={inst.role}@{inst.hosts[0]}:{inst.port}')],
                *[a for host in HOSTS[1:] for a in ('--remote-gpu-ssh', f'{host}={shlex.join(_ssh(host))}')],
                '--interval', '1',
                # Warmup can take hours at high parallel; teardown stops the sampler.
                '--duration', str(duration + 21600),
                '--output', str(case / 'metrics.jsonl'),
            ]
            sampler, sink = _start(sampler_command, case / 'sampler.log', env, scripts)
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
                '--benchmark-grace-period', str(grace),
                '--max-context-length', str(MODEL_KIND.max_context),
                '--num-dataset-entries', env.get('AGX_DATASET_ENTRIES', str(parallel)),
                '--hf-weka-dataset', str(Path(args.dataset_dir).resolve()),
                '--unsafe-override',
            ]
            if env.get('AGX_BURST_PHASE_STARTS') == '1':
                command.append('--burst-phase-starts')
            if env.get('AGX_TRAJ_MIN_RATIO'):
                command.extend(['--trajectory-start-min-ratio', env['AGX_TRAJ_MIN_RATIO']])
            if env.get('AGX_TRAJ_MAX_RATIO'):
                command.extend(['--trajectory-start-max-ratio', env['AGX_TRAJ_MAX_RATIO']])
            status['command'] = command
            status['client_start_wall'] = time.time()
            (case / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
            aiperf_log = case / 'perf_out' / 'aiperf' / 'logs' / 'aiperf.log'
            with (case / 'client.log').open('w', buffering=1) as client_log:
                client = subprocess.Popen(command, cwd=case, stdout=client_log, stderr=subprocess.STDOUT, env=env,
                                          start_new_session=True)
                helpers.append(client)
                while client.poll() is None:
                    time.sleep(30)
                    # A record processor that missed the dataset-configured
                    # notification dies; the run then records nothing and the
                    # client never finishes processing.
                    if aiperf_log.exists() and 'entered FAILED state' in aiperf_log.read_text(errors='ignore'):
                        raise RuntimeError('AIPerf record processor failed; no records will be exported')
            status['client_end_wall'] = time.time()
            status['client_returncode'] = client.returncode
            if client.returncode != 0:
                raise RuntimeError(f'AIPerf client exited with {client.returncode}')
            # A failed warmup request cancels the run, yet AIPerf still exits 0.
            if aiperf_log.exists() and 'aborting run early' in aiperf_log.read_text(errors='ignore'):
                raise RuntimeError('AIPerf aborted the run early (terminal warmup failure)')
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
        if started:
            _stop_parts(started, case)
        for follower in followers:
            try:
                os.killpg(follower.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for host in sorted({h for _, _, h in started} - {HEAD}):
            pulled = subprocess.run(f'{shlex.join(_ssh(host))} "tar -C {case}/parts -cf - ." '
                                    f'| tar -C {case}/parts -xf -', shell=True, check=False)
            status.setdefault('logs_copied', {})[host] = pulled.returncode == 0
        for sink in sinks:
            sink.close()
        try:
            subprocess.run(store + ['--stop'], env=env, check=True)
        except subprocess.CalledProcessError:
            status['store_stop_failed'] = True
        try:
            _wait_gpu_free()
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
    parser.add_argument('--group',
                        choices=('A', 'B', 'C', 'M', 'N', 'X', 'Y', 'U', 'V', 'G', 'W', 'Q', 'R', 'S', 'T', 'K', 'H2', 'H3', 'H2D', 'H2D4', 'C1D4', 'D32P96', 'G2D4', 'TL1', 'TL2', 'TL3', 'TL4'),
                        required=True,
                        help='host group (GROUP_HOSTS); also the layout unless --layout is given')
    parser.add_argument('--layout', choices=('A', 'B', 'C', 'E', 'H', 'G3', 'A2', 'A2dp8', 'A4dp8d') + EIGHT_HOST_LAYOUTS, default=None)
    parser.add_argument('--label', default=None, help='case directory prefix (default: the group)')
    parser.add_argument('--cases', nargs='+', required=True,
                        help='PARALLEL:DURATION_SECONDS, e.g. 128:1800; duration 0 = hooks only')
    parser.add_argument('--scripts-dir', default=str(Path(__file__).resolve().parent))
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--dataset-dir', required=True)
    parser.add_argument('--hf-home', required=True)
    parser.add_argument('--vllm-python', required=True)
    parser.add_argument('--client-python', required=True)
    parser.add_argument('--hook', action='append',
                        help='shell command run after the proxy is up and before AIPerf (repeatable); '
                             'env: P_URL, D_URL, PROXY_URL, CASE_DIR')
    args = parser.parse_args()
    need = HOSTS_NEEDED.get(args.layout or args.group, 4)
    if len(HOSTS) != need:
        raise SystemExit(f'layout {args.layout or args.group} needs {need} hosts: {HOSTS}')

    digest = _sha256(Path(args.dataset_dir) / 'traces.jsonl')
    if digest != DATASET_SHA256:
        raise SystemExit(f'traces.jsonl sha256 mismatch: {digest}')
    # The proxy holds three sockets per in-flight request (client, P, D); a burst
    # phase start of ~400 requests overruns the ssh session's 1024 soft limit.
    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    run_root = Path(args.run_root).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    for value in args.cases:
        parallel, duration = value.split(':')
        run_case(args, int(parallel), int(duration), run_root)


if __name__ == '__main__':
    main()
