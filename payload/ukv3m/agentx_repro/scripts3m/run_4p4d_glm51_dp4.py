#!/usr/bin/env python3
"""64-card GLM-5.1-FP8 UKV 4P4D AgentX formal benchmark with P = PP2x(DP4+EP4) -> D = PP2xTP4.

Architecture (Cluster 2, 4 pairs = 8 nodes = 64 H20-3e GPUs):
  Each pair (host_a = PP0, host_b = PP1):
    - 4 DP Prefill replicas on GPUs 0,1,2,3 (PP2 x TP1 + EP4, Humming 0.1.18, MTP k=2,
      PP partition 42,36, u=0.92, ports 8100..8103, side_ports 5559..5562,
      isolated MPS daemons /tmp/ukv-mps-dp0..3, shared MooncakeStore RDMA 8-NIC pool 450GB/pair)
    - 1 Decode engine on GPUs 4,5,6,7 (PP2 x TP4, Humming 0.1.18, MTP k=2,
      PP partition 42,36, u=0.90, --watermark 0.05, r=0.20, port 8200, side_port 5659)
  Shared Mooncake Master on pair 0 host_a (28.12.25.175:50061), lease TTL 60000ms.
  Front proxy: ukv_pair_proxy_rs.py --prefillers-per-decoder 4 --pair-decode --token-aware-least-loaded
  Client: AIPerf inferencex-agentx-mvp (concurrency P128 or P192, duration 1800s, grace 600s,
          seed 42, max-context-length 200000, --burst-phase-starts).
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
SCRIPTS = f'{AGX}/scripts3m'
RUN_ROOT = f'{AGX}/runs4p4d'
CLIENT_PY = f'{AGX}/aiperf-venv/bin/python'
VLLM_PY = '/dockerdata/ukv3m/venv_hk0118/bin/python'
TREE = f'{AGX}/diag_smcut:{AGX}/trees/kc1_glm_p16_dp4:{AGX}/trees/kc1_glm_p16_dp4_ext'
MODEL_PATH = (
    '/dockerdata/.cache/huggingface/hub/'
    'models--zai-org--GLM-5.1-FP8/snapshots/'
    'f396cf805182f4ca10fa675e1a99815b3ca384db'
)
DATASET_DIR = (
    '/dockerdata/.cache/huggingface/hub/'
    'datasets--semianalysisai--cc-traces-weka-062126-256k/'
    'snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740'
)
SERVED_MODEL = 'glm-5.1'
TOKENIZER = 'zai-org/GLM-5.1-FP8'
DEVS_8NIC = (
    'mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,'
    'mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8'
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


def start_mps_host(host: str) -> None:
    mps_cmd = (
        'for r in 0 1 2 3; do '
        '  export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp$r/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp$r/log; '
        '  rm -rf /tmp/ukv-mps-dp$r; mkdir -p /tmp/ukv-mps-dp$r/pipe /tmp/ukv-mps-dp$r/log; '
        '  (setsid nvidia-cuda-mps-control -d < /dev/null > /dev/null 2>&1 &); '
        'done; '
        'for _ in 1 2 3 4 5 6 7 8 9 10; do '
        '  ok=1; for r in 0 1 2 3; do [ -e /tmp/ukv-mps-dp$r/pipe/control ] || ok=0; done; '
        '  [ "$ok" = 1 ] && { echo "MPS_OK"; exit 0; }; sleep 1; '
        'done; echo "MPS_TIMEOUT"; exit 1'
    )
    out = ssh(host, mps_cmd, timeout=45).strip()
    if 'MPS_OK' not in out:
        raise RuntimeError(f'start_mps_host({host}) failed: {out!r}')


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
    # Pick a clean bindable pool port outside Linux's ephemeral range (32768..60999)
    # so no outgoing TCP socket steals the port during 2-minute RDMA MR registration.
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
        ssh(h, f"mkdir -p {run_dir}/pair_{name}/store && cat > /tmp/mooncake_dp4.json <<'EOF'\n{cfg}\nEOF")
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
    ratio: float,
    tb_slots: int,
    p_util: float,
    d_util: float,
    pp_part: str,
    enable_mtp: bool,
    p_chunk: int = 4096,
    sync_bq: int = 1,
    pp_max_pending_sends: int = 2,
    producer_sjf: int = 1,
    producer_sjf_aging_tok_s: float = 4096.0,
    c4a_permute: int = 0,
    ws_mult: int = 5,
    warm_read_chunk: int = 8192,
    warm_max_inflight: int = 6,
    hg18_decode_opts: int = 0,
    max_new_reqs_per_decode_step: int = 0,
    persistent_ctas: int = 3,
    extra_d_env: str = '',
    extra_p_env: str = '',
    nvls: bool = False,
    smcut_reserve: int = -1,
    smcut_cublas_factor: int = -1,
    d_watermark: float = 0.05,
    staging_max_decode_rows: int = 64,
    nvls_leader_only: bool = False,
    mtp_k: int = 1,
    c4a_permute_keys: str = 'swap',
    numa_pin: bool = False,
    d_profiler_dir: str = '',
    p_profiler_dir: str = '',
    pp_async_metadata: int = 1,
    d_enable_ep: bool = False,
) -> None:
    pdir = f'{run_dir}/pair_{name}'
    post_dispatch = (
        'promote_keys,restore_keys,frees,swap_block_keys,evict_c4a_keys'
        if c4a_permute
        else 'promote_keys,restore_keys,frees'
    )
    wb_async_submit = 0 if hg18_decode_opts or c4a_permute else 1
    if smcut_reserve >= 0:
        p_reserved_sms = smcut_reserve
    elif nvls:
        p_reserved_sms = max(4, persistent_ctas)
    else:
        p_reserved_sms = max(4, 4 * persistent_ctas)
    cublas_factor = (
        smcut_cublas_factor if smcut_cublas_factor >= 0 else (1 if nvls else 2)
    )
    nvls_env = (
        f'UNIFIED_KV_NVLS_MULTICAST=1 UNIFIED_KV_NVLS_CTAS={persistent_ctas} '
        f'UNIFIED_KV_NVLS_GATHER_GRACE_US=100 '
        f'UNIFIED_KV_NVLS_LEADER_ONLY={1 if nvls_leader_only else 0} '
        if nvls
        else 'UNIFIED_KV_NVLS_MULTICAST=0 UNIFIED_KV_NVLS_LEADER_ONLY=0 '
    )
    hg18_d_env = (
        f'UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=1 '
        f'UNIFIED_KV_NIXL_BG_BUILD_DESCS=1 '
        f'UNIFIED_KV_MAX_NEW_REQS_PER_DECODE_STEP={max_new_reqs_per_decode_step} '
        f'UNIFIED_KV_NIXL_NONBLOCK_NOTIF_POLL=1 '
        if hg18_decode_opts
        else 'UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=0 UNIFIED_KV_NIXL_BG_BUILD_DESCS=0 UNIFIED_KV_NIXL_NONBLOCK_NOTIF_POLL=0 '
    )
    full_decode_opt_env = (
        'UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=1 '
        'UNIFIED_KV_PP_STACKED_BLOCK_TABLE_SHADOW=1 '
        'UNIFIED_KV_TOKEN_ROWS_MULTI_CTA=1 '
        'VLLM_BREAKABLE_CUDAGRAPH_COMPILE=1 '
        'UNIFIED_KV_DETECT_PUBLISH_MAP=1 '
        'UNIFIED_KV_MLA_SINGLE_PASS=1 '
        'UNIFIED_KV_MLA_OVERLAP_Q_ABSORB=1 '
        'UNIFIED_KV_FULL_STEP_GRAPH=1 '
        'UNIFIED_KV_DEFER_KV_CACHE_UPDATE=1 '
        'UNIFIED_KV_HOIST_TOKBUF_JOIN=1 '
        'UNIFIED_KV_TOPK_DPM_PDL=1 '
        'UNIFIED_KV_TOKBUF_FILL_PRIORITY=0 '
        'UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe '
        'UNIFIED_KV_DPM_DEAD_STORE_PRUNE=1 '
        'UNIFIED_KV_INDEXER_BATCH_SPLIT=1 '
    )
    no_proxy = ','.join(['127.0.0.1', 'localhost'] + all_hosts)
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_KV_CACHE_LAYOUT VLLM_PREFIX_CACHE_RETENTION_INTERVAL; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{TREE}"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        f'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 '
        f'VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 '
        f'VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'VLLM_PP_LAYER_PARTITION={pp_part} VLLM_PP_EXTRA_INFLIGHT_BATCHES=1 VLLM_PP_ASYNC_METADATA=1 '
        f'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 '
        f'NIXL_BACKEND=UCX UCX_NET_DEVICES=bond1 '
        f'UNIFIED_KV=1 UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16 UNIFIED_KV_RESIDENT_PAGE_RATIO={ratio} '
        f'UNIFIED_KV_WARM_POLICY=score_topk UNIFIED_KV_WARM_PAGE_BUDGET=0 UNIFIED_KV_REQUIRE_HANDOFF=1 '
        f'UNIFIED_KV_CONSERVE_POOL=1 UNIFIED_KV_PEER_FETCH=1 UNIFIED_KV_PEER_FETCH_ROW_ENGINE=auto '
        f'UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=1 '
        f'UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK=1 UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1 '
        f'UNIFIED_KV_STORE_SKIP_LOADED_PREFIX=1 UNIFIED_KV_FIT_CHUNKS_TO_KV=1 '
        f'UNIFIED_KV_PERSISTENT_CTAS={persistent_ctas} UNIFIED_KV_ROW_METADATA_MAX_BYTES=125829120 '
        f'{nvls_env}'
        f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False; '
    )
    mtp_cfg = json.dumps({
        'method': 'mtp',
        'num_speculative_tokens': mtp_k,
        'draft_sample_method': 'probabilistic',
    }, separators=(',', ':'))
    mtp_flag = f"--speculative-config '{mtp_cfg}' " if enable_mtp else ''
    if enable_mtp and mtp_k == 1:
        d_comp_sizes = list(range(1, 45)) + [48, 52, 56, 60, 64, 72, 80, 88, 96, 112, 128]
        d_max_cg = 128
    elif enable_mtp:
        step = mtp_k + 1
        d_comp_sizes = [b * step for b in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32)]
        d_max_cg = max(d_comp_sizes)
    else:
        d_comp_sizes = list(range(1, 33)) + [36, 40, 44, 48, 56, 64]
        d_max_cg = 64

    p_numa_prefix = 'numactl --cpunodebind=0 --preferred=0 ' if numa_pin else ''
    d_numa_prefix = 'numactl --cpunodebind=1 --preferred=1 ' if numa_pin else ''
    d_prof_flag = (
        f"--profiler-config '{json.dumps({'profiler': 'torch', 'torch_profiler_dir': d_profiler_dir}, separators=(',', ':'))}' "
        if d_profiler_dir
        else ''
    )
    p_prof_flag = (
        f"--profiler-config '{json.dumps({'profiler': 'torch', 'torch_profiler_dir': p_profiler_dir}, separators=(',', ':'))}' "
        if p_profiler_dir
        else ''
    )

    # 1. Launch 4 DP Prefill replicas (GPUs 0..3, ports 8100..8103)
    for r in range(4):
        port = 8100 + r
        side_port = 5559 + r
        ctrl_port = 29650 + r * 4
        cmd_port = 29651 + r * 4
        lookup_port = 11 + r
        p_kv = json.dumps({
            'kv_connector': 'MultiConnector',
            'kv_role': 'kv_producer',
            'kv_connector_extra_config': {
                'connectors': [
                    {'kv_connector': 'NixlConnector', 'kv_role': 'kv_producer'},
                    {
                        'kv_connector': 'MooncakeStoreConnector',
                        'kv_role': 'kv_both',
                        'kv_connector_extra_config': {
                            'save_on_finalize': True,
                            'lookup_rpc_port': lookup_port,
                        },
                    },
                ],
            },
        }, separators=(',', ':'))
        for node_rank, h in ((0, host_a), (1, host_b)):
            global_node_rank = r * 2 + node_rank
            node_flags = f'--port {port}' if node_rank == 0 else '--headless'
            if p_profiler_dir and r == 0:
                ssh(h, f'mkdir -p {p_profiler_dir}')
            r_p_prof = p_prof_flag if (p_profiler_dir and r == 0) else ''
            p_cmd = (
                f'{common_env}'
                f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
                f'VLLM_NIXL_SIDE_CHANNEL_PORT={side_port} '
                f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_dp4.json MC_MAX_MR_SIZE=1073741824 '
                f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS={p_reserved_sms} SMCUT_RESERVE={p_reserved_sms} SMCUT_CUBLAS_FACTOR={cublas_factor} '
                f'VLLM_DP_MASTER_IP="{host_a}" VLLM_DP_MASTER_PORT=29560 '
                f'VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT={ws_mult} '
                f'UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=1 UNIFIED_KV_STORE_EXPORT=1 '
                f'UNIFIED_KV_PRODUCER_C4A_PERMUTE={c4a_permute} UNIFIED_KV_C4A_PERMUTE_KEYS={c4a_permute_keys} '
                f'UNIFIED_KV_CTRL_CHANNEL=1 UNIFIED_KV_CTRL_PORT={ctrl_port} UNIFIED_KV_CMD_PORT={cmd_port} '
                f'UNIFIED_KV_ASYNC_STEP_REPORT=1 VLLM_ENGINE_SCHEDULE_AHEAD=0 '
                f'VLLM_PP_EXTRA_INFLIGHT_BATCHES=0 '
                f'UNIFIED_KV_DRAIN_BEFORE_SCHEDULE=0 '
                f'UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=4 '
                f'UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE=1 '
                f'UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS=1024 '
                f'UNIFIED_KV_LATE_RECV_POLL=1 '
                f'UNIFIED_KV_STORE_LOOKUP_PREFETCH=1 '
                f'VLLM_MOONCAKE_LOAD_RECV_THREADS=4 '
                f'UNIFIED_KV_POST_DISPATCH={post_dispatch} '
                f'UNIFIED_KV_PRODUCER_SJF={producer_sjf} '
                f'UNIFIED_KV_PRODUCER_SJF_AGING_TOK_S={producer_sjf_aging_tok_s} '
                f'VLLM_DP_PP_SYNC_BATCH_QUEUE={sync_bq} '
                f'VLLM_PP_ASYNC_METADATA={pp_async_metadata} '
                f'VLLM_PP_MAX_PENDING_SENDS={pp_max_pending_sends} '
                f'SPARSE_ATTN_INDEXER_DECODE_GRAPH=0 {extra_p_env}; '
                f'export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp{r}/pipe '
                f'CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp{r}/log; '
                f'(setsid nohup {p_numa_prefix}{VLLM_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
                f'--served-model-name {SERVED_MODEL} --trust-remote-code --reasoning-parser glm45 '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len 202752 '
                f'--max-num-batched-tokens {p_chunk} --enable-chunked-prefill '
                f'--enable-prefix-caching --gpu-memory-utilization {p_util} --max-num-seqs 128 '
                f'--enforce-eager --no-async-scheduling --seed 42 --no-enable-log-requests '
                f'--host 0.0.0.0 {node_flags} '
                f'--pipeline-parallel-size 2 --tensor-parallel-size 1 '
                f'--data-parallel-size 4 --data-parallel-size-local 1 '
                f'--data-parallel-rank {r} '
                f'--data-parallel-address {host_a} --data-parallel-rpc-port 29550 '
                f'--enable-expert-parallel --moe-backend humming '
                f'--distributed-executor-backend mp '
                f'--nnodes 8 --node-rank {global_node_rank} '
                f'--master-addr {host_a} --master-port 29510 '
                f'--device-ids {r} '
                f'{mtp_flag}'
                f'{r_p_prof}'
                f'--kv-transfer-config \'{p_kv}\' '
                f'> {pdir}/prefill_dp{r}_pp{node_rank}.log 2>&1 < /dev/null &)'
            )
            ssh(h, p_cmd)
        time.sleep(1.0)
    d_comp = json.dumps({
        'cudagraph_mode': 'FULL_AND_PIECEWISE',
        'cudagraph_capture_sizes': d_comp_sizes,
        'max_cudagraph_capture_size': d_max_cg,
    }, separators=(',', ':'))
    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"num_threads":0,"enable_prog_thread":false}}'
    for node_rank, h in ((0, host_a), (1, host_b)):
        node_flags = '--port 8200' if node_rank == 0 else '--headless'
        if d_profiler_dir:
            ssh(h, f'mkdir -p {d_profiler_dir}')
        d_cmd = (
            f'{common_env}'
            f'unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; '
            f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
            f'VLLM_NIXL_SIDE_CHANNEL_PORT=5659 '
            f'VLLM_HUMMING_MOE_GEMM_TYPE=indexed VLLM_HUMMING_MOE_RESERVED_SMS=0 SMCUT_RESERVE=0 '
            f'UNIFIED_KV_ROLE=consumer UNIFIED_KV_PAGE_PLACEMENT=worker '
            f'UNIFIED_KV_PRODUCER_APC=0 UNIFIED_KV_PREFIX_CACHE_RATIO=0 '
            f'UNIFIED_KV_CTRL_CHANNEL=0 UNIFIED_KV_CTRL_PORT=0 UNIFIED_KV_CMD_PORT=0 '
            f'UNIFIED_KV_POLL_NOTIFS_WHILE_BUSY=0 UNIFIED_KV_ASYNC_STEP_REPORT=0 VLLM_ENGINE_SCHEDULE_AHEAD=0 '
            f'VLLM_V1_PP_DECODE_CADENCE=1 VLLM_LAYOUT_GRAPH_MAX_LAYOUTS=24 '
            f'UNIFIED_KV_STAGING_ADDRESSING=token UNIFIED_KV_EVICTION_POLICY=hot '
            f'UNIFIED_KV_TOKEN_BUFFER_SLOTS={tb_slots} '
            f'UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1 UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT={wb_async_submit} '
            f'UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=42 '
            f'UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=192 UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=7680 '
            f'UNIFIED_KV_STAGING_MAX_DECODE_ROWS={staging_max_decode_rows} UNIFIED_KV_STAGING_PARTITIONS=12 '
            f'UNIFIED_KV_FULL_CUDAGRAPH_DECODE=1 UNIFIED_KV_MLA_GRAPH_FRONT=1 '
            f'UNIFIED_KV_TOKEN_FUSED_PUBLISH=1 UNIFIED_KV_NIXL_COALESCE_REGIONS=1 '
            f'VLLM_NIXL_ENABLE_PROG_THREAD=0 '
            f'UNIFIED_KV_NIXL_BG_PULL_THREAD=1 UNIFIED_KV_WARM_WHOLE_FRAME_GROUPS=0 '
            f'UNIFIED_KV_WARM_FRAME_CHUNK=256 '
            f'UNIFIED_KV_WARM_READ_CHUNK={warm_read_chunk} '
            f'UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES={warm_max_inflight} '
            f'{hg18_d_env} {full_decode_opt_env} {extra_d_env}; '
            f'(setsid nohup {d_numa_prefix}{VLLM_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
            f'--served-model-name {SERVED_MODEL} --trust-remote-code --reasoning-parser glm45 '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len 202752 '
            f'--max-num-batched-tokens 2048 --enable-chunked-prefill '
            f'--no-enable-prefix-caching --gpu-memory-utilization {d_util} '
            f'--max-num-seqs 128 --watermark {d_watermark} --seed 42 --no-enable-log-requests '
            f'--host 0.0.0.0 {node_flags} '
            f'--pipeline-parallel-size 2 --tensor-parallel-size 4 '
            f'{"--enable-expert-parallel " if d_enable_ep else ""}'
            f'--distributed-executor-backend mp '
            f'--nnodes 2 --node-rank {node_rank} '
            f'--master-addr {host_a} --master-port 29710 '
            f'--device-ids 4,5,6,7 --moe-backend humming '
            f'--compilation-config \'{d_comp}\' '
            f'{d_prof_flag}'
            f'{mtp_flag}'
            f'--kv-transfer-config \'{d_kv}\' '
            f'> {pdir}/decode_pp{node_rank}.log 2>&1 < /dev/null &)'
        )
        ssh(h, d_cmd)
    log(f'[{name}] Launched 4xP (PP2xTP1+EP4) + 1xD (PP2xTP4) on {host_a} + {host_b}')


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
                'vllm:spec_decode_num_accepted_tokens_total',
                'vllm:spec_decode_num_draft_tokens_total',
                'vllm:spec_decode_num_drafts_total',
                'vllm:prefix_cache_queries_total',
                'vllm:prefix_cache_hits_total',
                'vllm:external_prefix_cache_queries_total',
                'vllm:external_prefix_cache_hits_total',
            ):
                if line.startswith(key):
                    parts = line.rsplit(' ', 1)
                    if len(parts) == 2:
                        try:
                            out[key] = out.get(key, 0.0) + float(parts[1])
                        except ValueError:
                            pass
    except Exception:
        pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--run-root', default=RUN_ROOT)
    ap.add_argument('--dataset-dir', default=DATASET_DIR)
    ap.add_argument('--max-context-length', type=int, default=196000)
    ap.add_argument('--parallel', type=int, default=128)
    ap.add_argument('--duration', type=int, default=1800)
    ap.add_argument('--grace', type=float, default=600.0)
    ap.add_argument('--ratio', type=float, default=0.20)
    ap.add_argument('--tb-slots', type=int, default=1024)
    ap.add_argument('--p-util', type=float, default=0.94)
    ap.add_argument('--d-util', type=float, default=0.90)
    ap.add_argument('--d-watermark', type=float, default=0.05)
    ap.add_argument('--staging-max-decode-rows', type=int, default=64)
    ap.add_argument('--p-chunk', type=int, default=4096)
    ap.add_argument('--sync-bq', type=int, default=1)
    ap.add_argument('--pp-max-pending-sends', type=int, default=2)
    ap.add_argument('--pp-async-metadata', type=int, default=1)
    ap.add_argument('--pp-partition', default='40,38')
    ap.add_argument('--pool-gb', type=int, default=450)
    ap.add_argument('--pool-all-hosts', action='store_true')
    ap.add_argument('--lease-ttl', type=int, default=60000)
    ap.add_argument('--front-port', type=int, default=8300)
    ap.add_argument('--no-mtp', action='store_true', default=True)
    ap.add_argument('--enable-mtp', dest='no_mtp', action='store_false')
    ap.add_argument('--mtp-k', type=int, default=1)
    ap.add_argument('--sticky-prefill', action='store_true')
    ap.add_argument('--producer-sjf', type=int, default=1)
    ap.add_argument('--producer-sjf-aging-tok-s', type=float, default=4096.0)
    ap.add_argument('--c4a-permute', type=int, default=1)
    ap.add_argument('--c4a-permute-keys', default='swap')
    ap.add_argument('--ws-mult', type=int, default=2)
    ap.add_argument('--warm-read-chunk', type=int, default=2048)
    ap.add_argument('--warm-max-inflight', type=int, default=2)
    ap.add_argument('--hg18-decode-opts', type=int, default=1)
    ap.add_argument('--max-new-reqs-per-decode-step', type=int, default=2)
    ap.add_argument('--persistent-ctas', type=int, default=3)
    ap.add_argument('--nvls', action='store_true')
    ap.add_argument('--nvls-leader-only', action='store_true')
    ap.add_argument('--smcut-reserve', type=int, default=-1)
    ap.add_argument('--smcut-cublas-factor', type=int, default=-1)
    ap.add_argument('--extra-d-env', default='')
    ap.add_argument('--extra-p-env', default='')
    ap.add_argument('--d-enable-ep', action='store_true')
    ap.add_argument('--numa-pin', action='store_true')
    ap.add_argument('--d-profiler-dir', default='')
    ap.add_argument('--p-profiler-dir', default='')
    ap.add_argument('--live-soft-caps-only', action='store_true')
    ap.add_argument('--session-balance-weight', type=float, default=0.0)
    ap.add_argument('--max-pair-decode-inflight', type=int, default=0)
    ap.add_argument('--decode-token-soft-cap', type=int, default=2_050_000)
    ap.add_argument('--dp-kv-token-soft-cap', type=int, default=620_000)
    ap.add_argument('--handoff-inflight-soft-cap', type=int, default=10)
    ap.add_argument('--metrics-poll-interval', type=float, default=0.5)
    ap.add_argument('--skip-cleanup', action='store_true')
    ap.add_argument('--pairs', nargs='*', default=[])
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

    run = Path(args.run_root) / args.tag
    run.mkdir(parents=True, exist_ok=True)
    status = {
        'tag': args.tag,
        'model': SERVED_MODEL,
        'max_context_length': args.max_context_length,
        'parallel': args.parallel,
        'duration': args.duration,
        'grace': args.grace,
        'ratio': args.ratio,
        'p_util': args.p_util,
        'd_util': args.d_util,
        'd_watermark': args.d_watermark,
        'staging_max_decode_rows': args.staging_max_decode_rows,
        'p_chunk': args.p_chunk,
        'sync_bq': args.sync_bq,
        'pp_max_pending_sends': args.pp_max_pending_sends,
        'pp_partition': args.pp_partition,
        'pool_gb': args.pool_gb,
        'pool_all_hosts': args.pool_all_hosts,
        'mtp': not args.no_mtp,
        'mtp_k': args.mtp_k if not args.no_mtp else 0,
        'sticky_prefill': args.sticky_prefill,
        'producer_sjf': args.producer_sjf,
        'producer_sjf_aging_tok_s': args.producer_sjf_aging_tok_s,
        'c4a_permute': args.c4a_permute,
        'ws_mult': args.ws_mult,
        'warm_read_chunk': args.warm_read_chunk,
        'warm_max_inflight': args.warm_max_inflight,
        'hg18_decode_opts': args.hg18_decode_opts,
        'max_new_reqs_per_decode_step': args.max_new_reqs_per_decode_step,
        'persistent_ctas': args.persistent_ctas,
        'nvls': args.nvls,
        'nvls_leader_only': args.nvls_leader_only,
        'smcut_reserve': args.smcut_reserve,
        'smcut_cublas_factor': args.smcut_cublas_factor,
        'extra_d_env': args.extra_d_env,
        'decode_token_soft_cap': args.decode_token_soft_cap,
        'dp_kv_token_soft_cap': args.dp_kv_token_soft_cap,
        'handoff_inflight_soft_cap': args.handoff_inflight_soft_cap,
        'metrics_poll_interval': args.metrics_poll_interval,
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

        log(f'=== Starting isolated MPS (dp0..3) on all {len(all_hosts)} hosts ===')
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_hosts)) as ex:
            list(ex.map(start_mps_host, all_hosts))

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

        log(f'=== Launching {len(pairs)} pairs (each: 4x DP P + 1x D) in parallel ===')
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(pairs)) as ex:
            futs = [
                ex.submit(
                    launch_pair,
                    name, a, b, all_hosts, str(run),
                    args.ratio, args.tb_slots, args.p_util, args.d_util,
                    args.pp_partition, not args.no_mtp, args.p_chunk,
                    args.sync_bq, args.pp_max_pending_sends,
                    args.producer_sjf, args.producer_sjf_aging_tok_s,
                    args.c4a_permute, args.ws_mult,
                    args.warm_read_chunk, args.warm_max_inflight,
                    args.hg18_decode_opts, args.max_new_reqs_per_decode_step,
                    args.persistent_ctas, args.extra_d_env, args.extra_p_env,
                    args.nvls, args.smcut_reserve, args.smcut_cublas_factor,
                    args.d_watermark, args.staging_max_decode_rows,
                    args.nvls_leader_only, args.mtp_k, args.c4a_permute_keys,
                    args.numa_pin, args.d_profiler_dir, args.p_profiler_dir,
                    args.pp_async_metadata, args.d_enable_ep,
                )
                for name, a, b in pairs
            ]
            for f in futs:
                f.result()

        # Wait for all 16 P endpoints + 4 D endpoints to become healthy
        endpoints = []
        for name, a, _ in pairs:
            for r in range(4):
                endpoints.append((f'{name}_p_dp{r}', f'http://{a}:{8100 + r}/health'))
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

        # Launch front proxy with 16 prefillers -> 4 decoders (--prefillers-per-decoder 4)
        p_hosts = [a for _, a, _ in pairs for _ in range(4)]
        p_ports = [str(8100 + r) for _ in pairs for r in range(4)]
        d_hosts = [a for _, a, _ in pairs]
        d_ports = ['8200' for _ in pairs]
        front_cmd = [
            VLLM_PY, f'{SCRIPTS}/ukv_pair_proxy_rs.py',
            '--host', '0.0.0.0', '--port', str(args.front_port),
            '--prefiller-hosts', *p_hosts,
            '--prefiller-ports', *p_ports,
            '--decoder-hosts', *d_hosts,
            '--decoder-ports', *d_ports,
            '--prefillers-per-decoder', '4',
            '--pair-decode',
            '--token-aware-least-loaded',
            *(['--sticky-prefill'] if args.sticky_prefill else []),
            '--decode-token-soft-cap', str(args.decode_token_soft_cap),
            '--dp-kv-token-soft-cap', str(args.dp_kv_token_soft_cap),
            '--handoff-inflight-soft-cap', str(args.handoff_inflight_soft_cap),
            '--metrics-poll-interval', str(args.metrics_poll_interval),
            *(['--live-soft-caps-only'] if args.live_soft_caps_only else []),
            *(
                ['--session-balance-weight', str(args.session_balance_weight)]
                if args.session_balance_weight > 0
                else []
            ),
            *(
                ['--max-pair-decode-inflight', str(args.max_pair_decode_inflight)]
                if args.max_pair_decode_inflight > 0
                else []
            ),
            '--forward-prompt-token-ids',
            '--request-log', str(run / 'requests.jsonl'),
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

        # Pre-register all 16 (P_dp -> D_pair) peer-fetch sessions cleanly before AIPerf starts!
        log('Pre-warming & registering all 16 DP prefillers -> 4 paired decoders...')
        def _check_route(p_idx: int) -> tuple[int, str]:
            d_idx = p_idx // 4
            out = json.loads(post(
                f'http://127.0.0.1:{args.front_port}/v1/chat/completions',
                {
                    'model': SERVED_MODEL,
                    'messages': [{'role': 'user', 'content': 'Compute 19 * 27. Reply with just the number.'}],
                    'max_tokens': 256,
                    'temperature': 0.0,
                },
                {'X-PD-Route': f'{p_idx},{d_idx}'},
            ))
            msg = out['choices'][0]['message']
            txt = (
                (msg.get('content') or '')
                + (msg.get('reasoning') or '')
                + (msg.get('reasoning_content') or '')
            )
            return p_idx, txt

        # Run 4 pairs in parallel, 4 dp ranks sequentially within each pair so each D
        # registers its 4 co-located DP producers smoothly in ~40s total.
        def _warm_pair(pair_idx: int) -> list[tuple[int, bool]]:
            res = []
            for r in range(4):
                p_idx = pair_idx * 4 + r
                idx, txt = _check_route(p_idx)
                ok = '513' in txt
                res.append((idx, ok))
                log(f'  route P{idx} -> D{pair_idx}: ok={ok}')
            return res

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(pairs)) as ex:
            warm_res = list(ex.map(_warm_pair, range(len(pairs))))
        if not all(ok for grp in warm_res for _, ok in grp):
            raise RuntimeError(f'Pre-warm accuracy check failed: {warm_res}')
        if (run / 'requests.jsonl').exists():
            (run / 'requests.jsonl').rename(run / 'requests_check.jsonl')
        log('All 16 P -> 4 D peer-fetch sessions READY & accuracy verified (16/16 = 513)!')

        # Launch AIPerf AgentX MVP formal benchmark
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
            tick = 0
            while client.poll() is None:
                time.sleep(10)
                tick += 1
                now = time.time()
                snap = {'t': round(now - status['client_start_wall'], 1), 'wall': now, 'd': {}, 'p': {}, 'p_metrics': {}}
                tot_gen = 0.0
                tot_d_run = 0.0
                tot_d_wait = 0.0
                tot_d_preempt = 0.0
                d_kvs = []
                p_kvs = []
                for name, a, _ in pairs:
                    dm = parse_metrics_snapshot(f'http://{a}:8200')
                    snap['d'][name] = dm
                    tot_gen += dm.get('vllm:generation_tokens_total', 0.0)
                    tot_d_run += dm.get('vllm:num_requests_running', 0.0)
                    tot_d_wait += dm.get('vllm:num_requests_waiting', 0.0)
                    tot_d_preempt += dm.get('vllm:num_preemptions_total', 0.0)
                    d_kvs.append(round(dm.get('vllm:kv_cache_usage_perc', 0.0), 3))
                    pk = []
                    pm_list = []
                    for r in range(4):
                        pm = parse_metrics_snapshot(f'http://{a}:{8100 + r}')
                        pm_list.append(pm)
                        pk.append(round(pm.get('vllm:kv_cache_usage_perc', 0.0), 3))
                    snap['p'][name] = pk
                    snap['p_metrics'][name] = pm_list
                    p_kvs.append(round(sum(pk) / 4.0, 3))
                inst_tps = 0.0
                if prev_gen is not None and prev_t is not None and now > prev_t:
                    inst_tps = (tot_gen - prev_gen) / (now - prev_t)
                prev_gen, prev_t = tot_gen, now
                d_kv_spread = (max(d_kvs) - min(d_kvs)) if d_kvs else 0.0
                p_pair_spreads = [
                    round(max(pk) - min(pk), 3) if pk else 0.0
                    for pk in snap['p'].values()
                ]
                snap['agg_gen_tok_s'] = round(inst_tps, 1)
                snap['agg_d_running'] = round(tot_d_run, 1)
                snap['agg_d_waiting'] = round(tot_d_wait, 1)
                snap['agg_preemptions'] = int(tot_d_preempt)
                snap['d_kv_spread'] = round(d_kv_spread, 3)
                snap['p_pair_kv_spreads'] = p_pair_spreads
                metrics_fp.write(json.dumps(snap) + '\n')
                if tick % 3 == 0:
                    log(
                        f'  [t={snap["t"]:6.0f}s] {len(pairs)}D gen={inst_tps:7.1f} tok/s | '
                        f'D_run={tot_d_run:4.0f} D_wait={tot_d_wait:3.0f} preempt={int(tot_d_preempt)} | '
                        f'D_kv={d_kvs} (sp={d_kv_spread:.3f}) | '
                        f'P_kv_avg={p_kvs} (dp_sp={p_pair_spreads})'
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
        log(f'=== {len(pairs)}P{len(pairs)}D BENCHMARK COMPLETED SUCCESSFULLY ===')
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
        # Pull remote logs (store/master.log, pair_*/prefill_*.log, pair_*/decode_*.log) before cleanup
        local_ips = set(subprocess.run(['hostname', '-I'], capture_output=True, text=True).stdout.split())
        for h in sorted(set(all_hosts) - local_ips):
            try:
                cmd = (
                    f"{' '.join(SSH)} root@{h} "
                    f"\"[ -d {run} ] && tar -C {run} -cf - .\" | tar -C {run} -xf -"
                )
                subprocess.run(cmd, shell=True, check=False, timeout=120)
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
