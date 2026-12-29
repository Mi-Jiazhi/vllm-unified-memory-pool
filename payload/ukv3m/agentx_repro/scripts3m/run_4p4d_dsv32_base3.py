#!/usr/bin/env python3
"""64-card GLM-5.1-FP8 Base3 (Non-UKV PP2xTP4) 4P4D AgentX formal benchmark.

Architecture (4 pairs = 8 nodes = 64 H20-3e GPUs):
  Each pair (host_a = PP0, host_b = PP1):
    - 1 Prefill engine on GPUs 0,1,2,3 (PP2 x TP4, 40,38, u=0.90, chunk=8192,
      Humming 0.1.18 indexed, No-MTP, port 8100, side_port 5559,
      MultiConnector [MooncakeStoreConnector(kv_both), NixlConnector(kv_producer)])
    - 1 Decode engine on GPUs 4,5,6,7 (PP2 x TP4, 40,38, u=0.90, wm=0.05,
      Humming 0.1.18 indexed, No-MTP, port 8200, side_port 5659,
      NixlConnector(kv_consumer) nostore)
  Shared Mooncake Master on pair 0 host_a (port 50061), lease TTL 60000ms.
  Front proxy: scripts12n/mc_proxy.py --pd-protocol nixl --prefill-routing session --decode-routing least_loaded
  Client: AIPerf inferencex-agentx-mvp (duration 1800s, grace 600s, seed 42, --burst-phase-starts).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import resource
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

AGX = '/dockerdata/ukv3m/agentx_repro'
SCRIPTS12N = f'{AGX}/scripts12n'
RUN_ROOT = f'{AGX}/runs4p4d'
CLIENT_PY = f'{AGX}/aiperf-venv/bin/python'
VLLM_PY = '/dockerdata/ukv3m/venv_hk0118/bin/python'
TREE = f'{AGX}/trees/kc1_glm_p16_dp4:{AGX}/trees/kc1_glm_p16_dp4_ext'
MODEL_PATH = (
    '/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V3.2/snapshots/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6'
)
DATASET_DIR = (
    '/dockerdata/.cache/huggingface/hub/'
    'datasets--semianalysisai--cc-traces-weka-062126-256k/'
    'snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740'
)
SERVED_MODEL = 'deepseek-v3.2'
TOKENIZER = 'deepseek-ai/DeepSeek-V3.2'
DEVS_8NIC = (
    'mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,'
    'mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8'
)
UCX_8NIC = (
    'mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,'
    'mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1'
)
DEFAULT_PAIRS = (
    ('h1', '28.12.25.175', '28.12.25.81'),
    ('h2', '28.12.128.166', '28.12.131.87'),
    ('h3', '28.12.25.88', '28.12.130.121'),
    ('h4', '28.12.129.189', '28.12.24.101'),
)
SHARED_MASTER_PORT = 50061
SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR',
    '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def log(msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {msg}', flush=True)


def ssh(host: str, cmd: str, timeout: float = 180.0) -> str:
    res = subprocess.run(
        SSH + [f'root@{host}', cmd], capture_output=True, text=True, timeout=timeout
    )
    return res.stdout


def healthy(url: str, timeout: float = 3.0) -> bool:
    try:
        with OPENER.open(url, timeout=timeout) as resp:
            return resp.status == 200
    except OSError:
        return False


def post(url: str, body: dict, headers: dict, timeout: float = 900.0) -> str:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', **headers},
        method='POST',
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def port_open(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=2).close()
        return True
    except OSError:
        return False


def cleanup_host(host: str) -> None:
    cmd = (
        '/tmp/killvllm.sh >/dev/null 2>&1 || true; '
        'ps -eo pid=,args= | awk -v me=$$ '
        "'{pid=$1; $1=\"\"; a=$0; "
        'if (pid != me && (a ~ /mooncake_client|mooncake_master|nvidia-cuda-mps|unified_kv_mps_worker/)) print pid}\' '
        '| xargs -r kill -9 2>/dev/null || true; '
        'rm -rf /tmp/ukv-mps /tmp/ukv-mps-dp* /tmp/ukv_nvls_* /dev/shm/ukv_* 2>/dev/null || true'
    )
    ssh(host, cmd, timeout=90)


def start_shared_master(master_host: str, run_dir: str, lease_ttl: int) -> None:
    mc_dir = ssh(
        master_host,
        f'{VLLM_PY} -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))"',
    ).strip()
    ssh(master_host, f'mkdir -p {run_dir}/store')
    ssh(
        master_host,
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; '
        f'(setsid nohup {mc_dir}/mooncake_master '
        f'--rpc_address {master_host} --rpc_port {SHARED_MASTER_PORT} '
        f'--metrics_port 19003 --default_kv_lease_ttl {lease_ttl} '
        f'> {run_dir}/store/master.log 2>&1 < /dev/null &)',
    )
    for _ in range(60):
        if port_open(master_host, SHARED_MASTER_PORT):
            log(f'shared mooncake_master READY on {master_host}:{SHARED_MASTER_PORT} (lease_ttl={lease_ttl}ms)')
            return
        time.sleep(1)
    raise RuntimeError(f'mooncake_master failed to start on {master_host}:{SHARED_MASTER_PORT}')


def _start_pool_owner(
    name: str,
    host: str,
    mc_dir: str,
    master_host: str,
    run_dir: str,
    pool_gb: int,
    log_name: str,
) -> None:
    pool_port = int(ssh(
        host,
        f'{VLLM_PY} -c "'
        f'import socket\n'
        f'for p in range(19552, 19560):\n'
        f'  s = socket.socket()\n'
        f'  s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n'
        f'  try:\n'
        f'    s.bind((\'{host}\', p))\n'
        f'    s.close()\n'
        f'    print(p)\n'
        f'    break\n'
        f'  except OSError:\n'
        f'    s.close()\n'
        f'"',
    ).strip() or '19552')
    ssh(
        host,
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; '
        f'export MC_MAX_MR_SIZE=1073741824; '
        f'(setsid nohup {mc_dir}/mooncake_client '
        f'--host {host} --port {pool_port} '
        f'--master_server_address {master_host}:{SHARED_MASTER_PORT} '
        f'--metadata_server P2PHANDSHAKE --protocol rdma '
        f'--device_names {DEVS_8NIC} --global_segment_size "{pool_gb} GB" '
        f'> {run_dir}/pair_{name}/store/{log_name} 2>&1 < /dev/null &)',
    )
    time.sleep(5)
    for _ in range(300):
        if port_open(host, pool_port):
            log(f'[{name}] mooncake_client pool ({pool_gb}GB) READY on {host}:{pool_port}')
            return
        time.sleep(2)
    raise RuntimeError(f'[{name}] mooncake_client failed on {host}:{pool_port}')


def setup_pair_store(
    name: str,
    host_a: str,
    host_b: str,
    master_host: str,
    run_dir: str,
    pool_gb: int,
    pool_all_hosts: bool = False,
) -> None:
    mc_dir = ssh(
        host_a,
        f'{VLLM_PY} -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))"',
    ).strip()
    for h in (host_a, host_b):
        cfg = json.dumps({
            'mode': 'standalone-store',
            'metadata_server': 'P2PHANDSHAKE',
            'master_server_address': f'{master_host}:{SHARED_MASTER_PORT}',
            'local_hostname': h,
            'global_segment_size': 0,
            'local_buffer_size': '2GB',
            'protocol': 'rdma',
            'device_name': DEVS_8NIC,
            'enable_offload': False,
        }, indent=2)
        ssh(h, f"mkdir -p {run_dir}/pair_{name}/store && cat > /tmp/mooncake_base3.json <<'EOF'\n{cfg}\nEOF")
    if pool_all_hosts:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            futs = [
                ex.submit(_start_pool_owner, name, host_a, mc_dir, master_host, run_dir, pool_gb, f'client_{host_a}.log'),
                ex.submit(_start_pool_owner, name, host_b, mc_dir, master_host, run_dir, pool_gb, f'client_{host_b}.log'),
            ]
            for f in futs:
                f.result()
    else:
        _start_pool_owner(name, host_a, mc_dir, master_host, run_dir, pool_gb, 'client.log')


def launch_pair(
    name: str,
    host_a: str,
    host_b: str,
    all_hosts: list[str],
    run_dir: str,
    p_util: float,
    d_util: float,
    d_watermark: float,
    pp_part: str,
    p_chunk: int,
    tree: str = TREE,
    spec_flag: str = '',
    max_model_len: int = 163840,
    model_flags: str = '',
    extra_env: str = '',
) -> None:
    pdir = f'{run_dir}/pair_{name}'
    no_proxy = ','.join(['127.0.0.1', 'localhost'] + all_hosts)
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_PREFIX_CACHE_RETENTION_INTERVAL '
        f'CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{tree}"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        f'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 '
        f'VLLM_ENGINE_READY_TIMEOUT_S=3600 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 '
        f'VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax '
        f'VLLM_PP_LAYER_PARTITION={pp_part} VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
        f'VLLM_HUMMING_MOE_GEMM_TYPE=indexed '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'{extra_env} '
        f'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 '
        f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_base3.json MC_MAX_MR_SIZE=1073741824 '
        f'UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 '
        f'NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all '
        f'UCX_NET_DEVICES={UCX_8NIC} '
        f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False; '
    )
    p_kv = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":'
        '{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},'
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'
    )
    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
    d_comp = json.dumps({
        'cudagraph_mode': 'FULL_AND_PIECEWISE',
        'cudagraph_capture_sizes': [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
            18, 20, 24, 28, 32, 48, 64,
        ],
        'max_cudagraph_capture_size': 64,
    }, separators=(',', ':'))

    for rank, h in ((0, host_a), (1, host_b)):
        p_node = '--port 8100' if rank == 0 else '--headless'
        d_node = '--port 8200' if rank == 0 else '--headless'
        p_cmd = (
            f'mkdir -p {pdir} && {common_env}'
            f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
            f'VLLM_NIXL_SIDE_CHANNEL_PORT=5559; '
            f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{model_path}" '
            f'--served-model-name {served_model} {model_flags} '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len {max_model_len} --enable-chunked-prefill '
            f'--tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 0,1,2,3 '
            f'--distributed-executor-backend mp --nnodes 2 --node-rank {rank} '
            f'--master-addr {host_a} --master-port 29500 {p_node} '
            f'--seed 42 --no-enable-log-requests --host 0.0.0.0 '
            f'--max-num-batched-tokens {p_chunk} --enable-prefix-caching '
            f'--gpu-memory-utilization {p_util} --max-num-seqs 128 '
            f'--enforce-eager --moe-backend humming '
            f'{spec_flag}'
            f'--kv-transfer-config \'{p_kv}\' '
            f'> {pdir}/prefill_pp{rank}.log 2>&1 < /dev/null &)'
        )
        d_cmd = (
            f'mkdir -p {pdir} && {common_env}'
            f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
            f'VLLM_NIXL_SIDE_CHANNEL_PORT=5659 '
            f'VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1; '
            f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{model_path}" '
            f'--served-model-name {served_model} {model_flags} '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len {max_model_len} --enable-chunked-prefill '
            f'--tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 4,5,6,7 '
            f'--distributed-executor-backend mp --nnodes 2 --node-rank {rank} '
            f'--master-addr {host_a} --master-port 29600 {d_node} '
            f'--seed 42 --no-enable-log-requests --host 0.0.0.0 '
            f'--enable-prefix-caching --max-num-batched-tokens 2048 --max-num-seqs 256 '
            f'--gpu-memory-utilization {d_util} --watermark {d_watermark} --moe-backend humming '
            f'{spec_flag}'
            f'--compilation-config \'{d_comp}\' '
            f'--kv-transfer-config \'{d_kv}\' '
            f'> {pdir}/decode_pp{rank}.log 2>&1 < /dev/null &)'
        )
        ssh(h, p_cmd)
        ssh(h, d_cmd)
    log(f'[{name}] Launched Base3 1xP + 1xD (PP2xTP4) on {host_a} + {host_b}')


def parse_metrics_snapshot(url: str) -> dict:
    out: dict = {}
    try:
        with OPENER.open(f'{url}/metrics', timeout=5.0) as resp:
            text = resp.read().decode()
        for line in text.splitlines():
            if line.startswith('#') or not line.strip():
                continue
            for key in (
                'vllm:generation_tokens_total',
                'vllm:prompt_tokens_total',
                'vllm:num_requests_running',
                'vllm:num_requests_waiting',
                'vllm:kv_cache_usage_perc',
                'vllm:num_preemptions_total',
            ):
                if line.startswith(key):
                    parts = line.rsplit(' ', 1)
                    if len(parts) == 2:
                        try:
                            out[key] = float(parts[1])
                        except ValueError:
                            pass
    except Exception:
        pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--parallel', type=int, default=128)
    ap.add_argument('--duration', type=int, default=1800)
    ap.add_argument('--grace', type=float, default=600.0)
    ap.add_argument('--p-util', type=float, default=0.90)
    ap.add_argument('--d-util', type=float, default=0.90)
    ap.add_argument('--d-watermark', type=float, default=0.05)
    ap.add_argument('--p-chunk', type=int, default=8192)
    ap.add_argument('--pp-partition', default='31,30')
    ap.add_argument('--pool-gb', type=int, default=450)
    ap.add_argument('--pool-all-hosts', action='store_true')
    ap.add_argument('--lease-ttl', type=int, default=60000)
    ap.add_argument('--front-port', type=int, default=8300)
    ap.add_argument('--skip-cleanup', action='store_true')
    ap.add_argument('--pairs', nargs='*', default=[])
    ap.add_argument('--dataset-dir', default=DATASET_DIR)
    ap.add_argument('--max-context-length', type=int, default=160000)
    ap.add_argument('--max-model-len', type=int, default=163840)
    ap.add_argument('--tree', default=TREE, help='PYTHONPATH override (vllm code tree)')
    ap.add_argument('--spec-method', choices=('none', 'mtp', 'dspark'), default='none')
    ap.add_argument('--spec-k', type=int, default=1)
    ap.add_argument(
        '--model-flags',
        default='--trust-remote-code --reasoning-parser deepseek_v3 '
        '--tokenizer-mode deepseek_v32',
        help='Engine CLI flags injected after --served-model-name',
    )
    ap.add_argument('--model-path', default=MODEL_PATH)
    ap.add_argument('--served-model', default=SERVED_MODEL)
    ap.add_argument(
        '--extra-env',
        default='',
        help='Extra env assignments for both engines (space separated)',
    )
    args = ap.parse_args()

    pairs = (
        tuple(tuple(p.split(':')) for p in args.pairs)
        if args.pairs
        else DEFAULT_PAIRS
    )
    all_hosts = [h for _, a, b in pairs for h in (a, b)]
    master_host = pairs[0][1]

    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))

    run = Path(RUN_ROOT) / args.tag
    run.mkdir(parents=True, exist_ok=True)
    status = {
        'tag': args.tag,
        'mode': 'base3_pp2_4p4d',
        'parallel': args.parallel,
        'duration': args.duration,
        'grace': args.grace,
        'p_util': args.p_util,
        'd_util': args.d_util,
        'd_watermark': args.d_watermark,
        'p_chunk': args.p_chunk,
        'pp_partition': args.pp_partition,
        'pool_gb': args.pool_gb,
        'pool_all_hosts': args.pool_all_hosts,
        'mtp': args.spec_method != 'none',
        'spec_method': args.spec_method,
        'spec_k': args.spec_k if args.spec_method != 'none' else 0,
        'dataset_dir': args.dataset_dir,
        'max_context_length': args.max_context_length,
        'max_model_len': args.max_model_len,
        'tree': args.tree,
        'pairs': pairs,
        'start_wall': time.time(),
        'status': 'starting',
    }

    def save_status() -> None:
        (run / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')

    signal.signal(
        signal.SIGTERM,
        lambda s, f: (_ for _ in ()).throw(KeyboardInterrupt('SIGTERM')),
    )
    front = client = None
    try:
        log(f'=== Cleaning all {len(all_hosts)} hosts ===')
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_hosts)) as ex:
            list(ex.map(cleanup_host, all_hosts))
        time.sleep(3)

        log(f'=== Starting shared Mooncake master on {master_host}:{SHARED_MASTER_PORT} ===')
        start_shared_master(master_host, str(run), args.lease_ttl)

        n_pool_hosts = len(all_hosts) if args.pool_all_hosts else len(pairs)
        log(f'=== Starting {n_pool_hosts} x {args.pool_gb}GB RDMA MooncakeStore pools in parallel ===')
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(pairs)) as ex:
            futs = [
                ex.submit(setup_pair_store, name, a, b, master_host, str(run), args.pool_gb, args.pool_all_hosts)
                for name, a, b in pairs
            ]
            for f in futs:
                f.result()

        log(f'=== Launching {len(pairs)} Base3 pairs (PP2xTP4 P + PP2xTP4 D) in parallel ===')
        _spec_flag = (
            f"--speculative-config '{{\"method\":\"{args.spec_method}\",\"num_speculative_tokens\":{args.spec_k}}}' "
            if args.spec_method != 'none'
            else ''
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(pairs)) as ex:
            futs = [
                ex.submit(
                    launch_pair,
                    name, a, b, all_hosts, str(run),
                    args.p_util, args.d_util, args.d_watermark,
                    args.pp_partition, args.p_chunk,
                    args.tree, _spec_flag, args.max_model_len,
                    args.model_flags, args.extra_env,
                    args.model_path, args.served_model,
                )
                for name, a, b in pairs
            ]
            for f in futs:
                f.result()

        endpoints = []
        for name, a, _ in pairs:
            endpoints.append((f'{name}_p', f'http://{a}:8100/health'))
            endpoints.append((f'{name}_d', f'http://{a}:8200/health'))
        log(f'Waiting for {len(endpoints)} endpoints to report /health...')
        deadline = time.monotonic() + 900.0
        while True:
            up = {k: healthy(u) for k, u in endpoints}
            n_up = sum(up.values())
            if n_up == len(endpoints):
                break
            if time.monotonic() > deadline:
                down = [k for k, v in up.items() if not v]
                raise TimeoutError(f'Endpoints did not become healthy: {down}')
            log(f'  health: {n_up}/{len(endpoints)} up')
            time.sleep(15)
        status['ready_wall'] = time.time()
        log(f'All {len(endpoints)} endpoints HEALTHY in {status["ready_wall"] - status["start_wall"]:.0f}s!')

        p_hosts = [a for _, a, _ in pairs]
        p_ports = ['8100' for _ in pairs]
        d_hosts = [a for _, a, _ in pairs]
        d_ports = ['8200' for _ in pairs]
        front_cmd = [
            VLLM_PY, f'{SCRIPTS12N}/mc_proxy.py',
            '--host', '0.0.0.0', '--port', str(args.front_port),
            '--prefiller-hosts', *p_hosts,
            '--prefiller-ports', *p_ports,
            '--decoder-hosts', *d_hosts,
            '--decoder-ports', *d_ports,
            '--pd-protocol', 'nixl',
            '--prefill-routing', 'session',
            '--decode-routing', 'least_loaded',
            '--request-log', str(run / 'requests.jsonl'),
            '--handoff-log', str(run / 'handoff.jsonl'),
        ]
        env = dict(
            os.environ,
            HF_HUB_OFFLINE='1',
            HF_HOME='/dockerdata/.cache/huggingface',
            AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID='true',
            AIPERF_DATASET_MMAP_BASE_PATH=f'{AGX}/aiperf_mmap_cache',
            no_proxy=','.join(['127.0.0.1', 'localhost'] + all_hosts),
            NO_PROXY=','.join(['127.0.0.1', 'localhost'] + all_hosts),
        )
        for k in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
            env.pop(k, None)
        front_log = (run / 'front_proxy.log').open('w', buffering=1)
        front = subprocess.Popen(
            front_cmd, stdout=front_log, stderr=subprocess.STDOUT,
            env=env, start_new_session=True,
        )
        for _ in range(60):
            if healthy(f'http://127.0.0.1:{args.front_port}/healthcheck'):
                break
            time.sleep(2)
        else:
            raise RuntimeError('front proxy did not become ready')

        log('Pre-warming & verifying 4 Base3 P->D paths (19 * 27 = 513)...')
        def _check(idx: int) -> tuple[int, bool]:
            out = json.loads(post(
                f'http://127.0.0.1:{args.front_port}/v1/chat/completions',
                {
                    'model': SERVED_MODEL,
                    'messages': [{'role': 'user', 'content': 'Compute 19 * 27. Reply with just the number.'}],
                    'max_tokens': 256,
                    'temperature': 0.0,
                },
                {'X-Correlation-ID': f'base3-warm-{idx}'},
            ))
            msg = out['choices'][0]['message']
            txt = (
                (msg.get('content') or '')
                + (msg.get('reasoning') or '')
                + (msg.get('reasoning_content') or '')
            )
            ok = '513' in txt
            log(f'  warm[{idx}]: ok={ok}')
            return idx, ok

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(pairs)) as ex:
            warm_res = list(ex.map(_check, range(len(pairs))))
        if not all(ok for _, ok in warm_res):
            raise RuntimeError(f'Pre-warm accuracy check failed: {warm_res}')
        for fn in ('requests.jsonl', 'handoff.jsonl'):
            p = run / fn
            if p.exists():
                p.rename(run / fn.replace('.jsonl', '_check.jsonl'))
        log('Base3 4P4D pre-warm & accuracy verified (4/4 = 513)!')

        aiperf_cmd = [
            CLIENT_PY, '-m', 'aiperf', 'profile',
            '--scenario', 'inferencex-agentx-mvp',
            '--url', f'http://127.0.0.1:{args.front_port}',
            '--endpoint-type', 'chat',
            '--model', SERVED_MODEL,
            '--concurrency', str(args.parallel),
            '--benchmark-duration', str(float(args.duration)),
            '--random-seed', '42',
            '--use-server-token-count',
            '--artifact-dir', str(run / 'perf_out' / 'aiperf'),
            '--ui', 'simple',
            '--tokenizer', TOKENIZER,
            '--request-timeout-seconds', '10800',
            '--benchmark-grace-period', str(args.grace),
            '--max-context-length', str(args.max_context_length),
            '--num-dataset-entries', str(args.parallel),
            '--hf-weka-dataset', args.dataset_dir,
            '--unsafe-override',
            '--burst-phase-starts',
        ]
        status['command'] = aiperf_cmd
        status['client_start_wall'] = time.time()
        status['status'] = 'running'
        save_status()

        metrics_fp = (run / 'metrics_timeline.jsonl').open('w', buffering=1)
        aiperf_log = run / 'perf_out' / 'aiperf' / 'logs' / 'aiperf.log'
        with (run / 'client.log').open('w', buffering=1) as client_log:
            client = subprocess.Popen(
                aiperf_cmd, cwd=run, stdout=client_log, stderr=subprocess.STDOUT,
                env=env, start_new_session=True,
            )
            prev_gen = None
            prev_t = None
            while client.poll() is None:
                time.sleep(30)
                now = time.time()
                snap = {'t': round(now - status['client_start_wall'], 1), 'wall': now, 'd': {}, 'p': {}}
                tot_gen = 0.0
                tot_d_run = 0.0
                tot_d_wait = 0.0
                tot_d_preempt = 0.0
                d_kvs = []
                p_kvs = []
                for name, a, _ in pairs:
                    dm = parse_metrics_snapshot(f'http://{a}:8200')
                    pm = parse_metrics_snapshot(f'http://{a}:8100')
                    snap['d'][name] = dm
                    snap['p'][name] = pm
                    tot_gen += dm.get('vllm:generation_tokens_total', 0.0)
                    tot_d_run += dm.get('vllm:num_requests_running', 0.0)
                    tot_d_wait += dm.get('vllm:num_requests_waiting', 0.0)
                    tot_d_preempt += dm.get('vllm:num_preemptions_total', 0.0)
                    d_kvs.append(round(dm.get('vllm:kv_cache_usage_perc', 0.0), 3))
                    p_kvs.append(round(pm.get('vllm:kv_cache_usage_perc', 0.0), 3))
                inst_tps = 0.0
                if prev_gen is not None and prev_t is not None and now > prev_t:
                    inst_tps = (tot_gen - prev_gen) / (now - prev_t)
                prev_gen, prev_t = tot_gen, now
                d_kv_spread = (max(d_kvs) - min(d_kvs)) if d_kvs else 0.0
                snap['agg_gen_tok_s'] = round(inst_tps, 1)
                snap['agg_d_running'] = round(tot_d_run, 1)
                snap['agg_d_waiting'] = round(tot_d_wait, 1)
                snap['agg_preemptions'] = int(tot_d_preempt)
                snap['d_kv_spread'] = round(d_kv_spread, 3)
                metrics_fp.write(json.dumps(snap) + '\n')
                log(
                    f'  [t={snap["t"]:6.0f}s] 4D gen={inst_tps:7.1f} tok/s | '
                    f'D_run={tot_d_run:4.0f} D_wait={tot_d_wait:3.0f} preempt={int(tot_d_preempt)} | '
                    f'D_kv={d_kvs} (sp={d_kv_spread:.3f}) | P_kv={p_kvs}'
                )
                if aiperf_log.exists() and 'entered FAILED state' in aiperf_log.read_text(errors='ignore'):
                    raise RuntimeError('AIPerf record processor entered FAILED state')

        metrics_fp.close()
        status['client_end_wall'] = time.time()
        status['client_returncode'] = client.returncode
        if client.returncode != 0:
            raise RuntimeError(f'AIPerf exited with code {client.returncode}')
        if aiperf_log.exists() and 'aborting run early' in aiperf_log.read_text(errors='ignore'):
            raise RuntimeError('AIPerf aborted early')
        status['status'] = 'completed'
        log('=== Base3 4P4D BENCHMARK COMPLETED SUCCESSFULLY ===')
    except BaseException as exc:
        status['status'] = 'failed'
        status['error'] = f'{type(exc).__name__}: {exc}'
        log(f'FAILED: {status["error"]}')
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for proc in (client, front):
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                    proc.wait(timeout=60)
                except Exception:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass
        if not args.skip_cleanup:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_hosts)) as ex:
                list(ex.map(cleanup_host, all_hosts))
        status['end_wall'] = time.time()
        save_status()
        log(f'END status={status["status"]}')


if __name__ == '__main__':
    main()
