#!/usr/bin/env python3
"""40-card Mistral-Large-4-1T-A52B-NVFP4 (512K) 3P2D LEASH real-hardware runner.

Supports dual-cluster parallel execution across 10 nodes (80 x H20-3e GPUs):
  Cluster A (40 GPUs):
    - Pair g1: 28.12.25.175 (PP0) + 28.12.25.81 (PP1)     [GPUs 0-7]
    - Pair g2: 28.12.128.166 (PP0) + 28.12.131.87 (PP1)   [GPUs 0-7]
    - Free h1: 28.12.128.85 (PP0) + 28.12.27.86 (PP1)     [GPUs 0-3, NUMA 0]
  Cluster B (40 GPUs):
    - Pair g1: 28.12.24.218 (PP0) + 28.12.128.37 (PP1)    [GPUs 0-7]
    - Pair g2: 28.12.27.154 (PP0) + 28.12.27.87 (PP1)     [GPUs 0-7]
    - Free h1: 28.12.128.85 (PP0) + 28.12.27.86 (PP1)     [GPUs 4-7, NUMA 1]

Uses isolated tree kc1_mistral4_p16_dp4_786k_leash (0-token OOB RDMA import with
thread-safe UNIFIED_KV_OOB_BG_POLL=1 + LEASH hard ledger) and Opt v3 + DSpark k=3.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import resource
import shlex
import signal
import socket
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path

AGX = '/dockerdata/ukv3m/agentx_repro'
SCRIPTS = f'{AGX}/scripts3m'
RUN_ROOT = f'{AGX}/runs12n/leash_3p2d_mistral4_512k_20261206'
CLIENT_PY = f'{AGX}/aiperf-venv/bin/python'
VLLM_PY = '/dockerdata/ukv3m/venv_hk0118/bin/python'
TREE = (
    f'{AGX}/diag_smcut:'
    f'{AGX}/trees/kc1_mistral4_p16_dp4_786k_leash:'
    f'{AGX}/trees/kc1_mistral4_p16_dp4_786k_ext'
)
MODEL_PATH = '/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4'
DATASET_DIR = f'{AGX}/datasets/cc-traces-weka-062126-750k-win-isl512k'
SERVED_MODEL = 'mistral-large-4'
TOKENIZER = 'mistralai/Mistral-Large-4-1T-A52B'
HELPER_FIT_MAX_LEN = 786432
# (Page bytes, slots) per packed region of the 35/37-layer, DSpark-3 model.
# This identifies the layout only; capacity is measured at every launch.
HELPER_FIT_STAGE_PAGES = (
    ((8448, 25), (10496, 35)),
    ((8448, 19), (10496, 28), (73728, 3)),
)
HELPER_FIT_MARGIN_PERCENT = 2
HELPER_CONNECTOR_MARKER = 'Creating v1 connector with name: MultiConnector and engine_id: '
MISTRAL_FLAGS = (
    '--tokenizer-mode mistral --config-format mistral '
    '--load-format mistral --language-model-only'
)
DEVS_8NIC = (
    'mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,'
    'mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8'
)
UCX_8NIC = ','.join(f'mlx5_bond_{i}:1' for i in range(1, 9))

CLUSTER_PRESETS = {
    'A': {
        'pairs': (
            ('g1', '28.12.25.175', '28.12.25.81'),
            ('g2', '28.12.128.166', '28.12.131.87'),
        ),
        'helper': ('h1', '28.12.128.85', '28.12.27.86'),
        'helper_gpu_offset': 0,
        'helper_port_offset': 0,
        'helper_numa': 0,
        'master_port': 50061,
        'master_metrics_port': 19003,
        'pool_port': 19552,
        'front_port': 8196,
    },
    'B': {
        'pairs': (
            ('g1', '28.12.24.218', '28.12.128.37'),
            ('g2', '28.12.27.154', '28.12.27.87'),
        ),
        'helper': ('h1', '28.12.128.85', '28.12.27.86'),
        'helper_gpu_offset': 4,
        'helper_port_offset': 200,
        'helper_numa': 1,
        'master_port': 50062,
        'master_metrics_port': 19004,
        'pool_port': 19553,
        'front_port': 8197,
    },
}

SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR',
    '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def log(msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {msg}', flush=True)


def ssh(host: str, cmd: str, timeout: float = 180.0, *, check: bool = False) -> str:
    res = subprocess.run(
        SSH + [f'root@{host}', cmd], capture_output=True, text=True, timeout=timeout
    )
    if check and res.returncode:
        raise RuntimeError(f'{host}: remote command exited {res.returncode}: {res.stderr.strip()}')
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


def safe_cleanup_host(host: str, keep_mooncake: bool = False) -> None:
    """Kill ONLY vLLM serve/worker, MPS, and optionally Mooncake (never kill aiperf/drivers)."""
    mc_pat = '' if keep_mooncake else ' || a ~ /mooncake_client/ || a ~ /mooncake_master/'
    cmd = (
        'ps -eo pid=,args= | awk -v me=$$ '
        "'{pid=$1; $1=\"\"; a=$0; "
        'if (pid != me && a !~ /awk -v me=/ && (a ~ /entrypoints[.]cli[.]main serve/ '
        '|| a ~ /^ *VLLM::/ || a ~ /unified_kv_mps_worker/ '
        '|| a ~ /nvidia-cuda-mps-control/ || a ~ /nvidia-cuda-mps-server/'
        f'{mc_pat})) '
        'print pid}\' | xargs -r kill -9 2>/dev/null || true; '
        'sleep 3; '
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


def start_shared_master(
    master_host: str,
    master_port: int,
    metrics_port: int,
    run_dir: str,
    lease_ttl: int,
) -> None:
    mc_dir = ssh(
        master_host,
        f'{VLLM_PY} -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))"',
    ).strip()
    ssh(master_host, f'mkdir -p {run_dir}/store')
    ssh(
        master_host,
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; '
        f'(setsid nohup {mc_dir}/mooncake_master '
        f'--rpc_address {master_host} --rpc_port {master_port} '
        f'--metrics_port {metrics_port} --default_kv_lease_ttl {lease_ttl} '
        f'> {run_dir}/store/master.log 2>&1 < /dev/null &)',
    )
    for _ in range(60):
        if port_open(master_host, master_port):
            log(f'shared mooncake_master READY on {master_host}:{master_port}')
            return
        time.sleep(1)
    raise RuntimeError(f'mooncake_master failed to start on {master_host}:{master_port}')


def _start_pool_owner(
    name: str,
    host: str,
    mc_dir: str,
    master_host: str,
    master_port: int,
    pool_port: int,
    run_dir: str,
    pool_gb: int,
    log_name: str,
) -> None:
    ssh(
        host,
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; '
        f'export MC_MAX_MR_SIZE=1073741824; '
        f'(setsid nohup {mc_dir}/mooncake_client '
        f'--host {host} --port {pool_port} '
        f'--master_server_address {master_host}:{master_port} '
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


def write_mooncake_configs(
    name: str,
    host_a: str,
    host_b: str,
    master_host: str,
    master_port: int,
    pool_port: int,
    cfg_path: str,
    run_dir: str,
    pool_gb: int,
) -> None:
    mc_dir = ssh(
        host_a,
        f'{VLLM_PY} -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))"',
    ).strip()
    for h in (host_a, host_b):
        ssh(h, f'mkdir -p {run_dir}/pair_{name}/store')
        cfg = json.dumps({
            'mode': 'standalone-store',
            'metadata_server': 'P2PHANDSHAKE',
            'master_server_address': f'{master_host}:{master_port}',
            'local_hostname': h,
            'global_segment_size': 0,
            'local_buffer_size': '2GB',
            'protocol': 'rdma',
            'device_name': DEVS_8NIC,
            'enable_offload': False,
        }, indent=2)
        ssh(h, f"cat > {cfg_path} <<'EOF'\n{cfg}\nEOF")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(
            _start_pool_owner, name, host_a, mc_dir, master_host, master_port,
            pool_port, run_dir, pool_gb, 'pool_a.log',
        )
        f2 = ex.submit(
            _start_pool_owner, name, host_b, mc_dir, master_host, master_port,
            pool_port, run_dir, pool_gb, 'pool_b.log',
        )
        f1.result()
        f2.result()


def _common_env(
    all_hosts: list[str], ratio: float, pp_partition: str, persistent_ctas: int, nvls: bool
) -> str:
    no_proxy = ','.join(['127.0.0.1', 'localhost'] + all_hosts)
    nvls_env = (
        f'UNIFIED_KV_NVLS_MULTICAST=1 UNIFIED_KV_NVLS_CTAS={persistent_ctas} '
        'UNIFIED_KV_NVLS_GATHER_GRACE_US=100 UNIFIED_KV_NVLS_LEADER_ONLY=0 '
        if nvls else 'UNIFIED_KV_NVLS_MULTICAST=0 UNIFIED_KV_NVLS_LEADER_ONLY=0 '
    )
    return (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_KV_CACHE_LAYOUT '
        f'VLLM_PREFIX_CACHE_RETENTION_INTERVAL VLLM_HUMMING_INPUT_QUANT_CONFIG '
        f'VLLM_HOST_IP VLLM_NIXL_SIDE_CHANNEL_HOST VLLM_NIXL_SIDE_CHANNEL_PORT; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{TREE}"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        f'HF_HOME=/dockerdata/.cache/huggingface VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 '
        f'PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 '
        f'NCCL_IB_HCA=mlx5_bond NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 '
        f'VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax '
        f'VLLM_PP_LAYER_PARTITION={pp_partition} VLLM_PP_EXTRA_INFLIGHT_BATCHES=1 VLLM_PP_ASYNC_METADATA=1 '
        f'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 '
        f'NIXL_BACKEND=UCX UCX_NET_DEVICES="{UCX_8NIC}" UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all '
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


def launch_lender_pair(
    name: str,
    host_a: str,
    host_b: str,
    all_hosts: list[str],
    run_dir: str,
    mc_cfg_path: str,
    cluster_id: str,
    args: argparse.Namespace,
) -> None:
    pdir = f'{run_dir}/pair_{name}'
    for h in (host_a, host_b):
        ssh(h, f'mkdir -p {pdir}')
    common = _common_env(all_hosts, args.ratio, args.pp_partition, args.persistent_ctas, nvls=True)
    spec_cfg = json.dumps({'method': 'dspark', 'num_speculative_tokens': args.mtp_k}, separators=(',', ':'))
    d_comp = json.dumps({
        'cudagraph_mode': 'FULL_AND_PIECEWISE',
        'cudagraph_capture_sizes': [4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 80, 96, 128],
        'max_cudagraph_capture_size': 128,
    }, separators=(',', ':'))

    leash_env = (
        f'UNIFIED_KV_LEASH_LEND_FRAC={args.lend_frac} '
        f'UNIFIED_KV_LEASH_SLACK_FRAC={args.slack_frac} '
        f'UNIFIED_KV_LEASH_WS_PER_TOK={args.ws_per_tok} '
        f'UNIFIED_KV_LEASH_EAGER_RECLAIM=0 '
        f'UNIFIED_KV_LEASH_REDIRECT_ON_REJECT=1 '
        f'UNIFIED_KV_OOB_BG_POLL={args.oob_bg_poll} '
        f'UNIFIED_KV_IMPORT_MAX_RESERVE_BLOCKS={args.import_max_reserve_blocks} '
    )
    extra_p_env = (
        'VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048 '
        'UNIFIED_KV_DYNAMIC_PREFILL_CHUNK=1 UNIFIED_KV_DYNAMIC_CHUNK_MAX=8192 '
        'UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=8 UNIFIED_KV_STORE_LOOKUP_THREADS=8 '
        'VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512 '
        'UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD=1 UNIFIED_KV_MAX_ASYNC_LOADS_PER_STEP=2 '
    )
    extra_d_env = (
        'UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=1 UNIFIED_KV_PP_STACKED_BLOCK_TABLE_SHADOW=1 '
        'UNIFIED_KV_TOKEN_ROWS_MULTI_CTA=1 VLLM_BREAKABLE_CUDAGRAPH_COMPILE=1 '
        'UNIFIED_KV_DETECT_PUBLISH_MAP=1 UNIFIED_KV_MLA_SINGLE_PASS=1 '
        'UNIFIED_KV_MLA_OVERLAP_Q_ABSORB=1 UNIFIED_KV_FULL_STEP_GRAPH=1 '
        'UNIFIED_KV_DEFER_KV_CACHE_UPDATE=1 UNIFIED_KV_HOIST_TOKBUF_JOIN=1 '
        'UNIFIED_KV_TOPK_DPM_PDL=1 UNIFIED_KV_TOKBUF_FILL_PRIORITY=0 '
        'UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe UNIFIED_KV_DPM_DEAD_STORE_PRUNE=1 '
        'UNIFIED_KV_INDEXER_BATCH_SPLIT=1 VLLM_PP_TOKEN_RING_MODE=deferred '
        'UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1 '
        'VLLM_DSPARK_CUDAGRAPH=1 UNIFIED_KV_EARLY_DPM_SHARED_IDX=1 '
        'UNIFIED_KV_EARLY_DPM_NATIVE_IDX=1 UNIFIED_KV_DPM_ACTIVE_PAGES_BUCKET=16384 '
        'UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=1 UNIFIED_KV_NIXL_BG_BUILD_DESCS=1 '
        'UNIFIED_KV_NIXL_NONBLOCK_NOTIF_POLL=1 UNIFIED_KV_MAX_NEW_REQS_PER_DECODE_STEP=4 '
    )

    # 1. Launch 4 DP Lender Prefill replicas (GPUs 0..3, kv_role=kv_both on NixlConnector)
    for r in range(4):
        port = 8100 + r
        side_port = 5559 + r
        ctrl_port = 29650 + r * 4
        cmd_port = 29651 + r * 4
        lookup_port = 11 + r
        p_kv = json.dumps({
            'kv_connector': 'MultiConnector',
            'kv_role': 'kv_both',
            'kv_connector_extra_config': {
                'connectors': [
                    {
                        'kv_connector': 'NixlConnector',
                        'kv_role': 'kv_both',
                        'kv_connector_extra_config': {'engine_ttl': 86400.0},
                    },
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
            p_cmd = (
                f'{common}'
                f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
                f'VLLM_NIXL_SIDE_CHANNEL_PORT={side_port} '
                f'MOONCAKE_CONFIG_PATH={mc_cfg_path} MC_MAX_MR_SIZE=1073741824 '
                f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS={args.persistent_ctas} '
                f'SMCUT_RESERVE={args.persistent_ctas} SMCUT_CUBLAS_FACTOR=1 '
                f'VLLM_DP_MASTER_IP="{host_a}" VLLM_DP_MASTER_PORT=29560 '
                f'VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
                f'UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=1 UNIFIED_KV_STORE_EXPORT=1 '
                f'UNIFIED_KV_PRODUCER_C4A_PERMUTE=0 UNIFIED_KV_C4A_PERMUTE_KEYS=swap '
                f'UNIFIED_KV_CTRL_CHANNEL=1 UNIFIED_KV_CTRL_PORT={ctrl_port} UNIFIED_KV_CMD_PORT={cmd_port} '
                f'UNIFIED_KV_ASYNC_STEP_REPORT=1 VLLM_ENGINE_SCHEDULE_AHEAD=0 '
                f'VLLM_PP_EXTRA_INFLIGHT_BATCHES=0 UNIFIED_KV_DRAIN_BEFORE_SCHEDULE=0 '
                f'UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE=1 '
                f'UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS=1024 UNIFIED_KV_LATE_RECV_POLL=1 '
                f'UNIFIED_KV_STORE_LOOKUP_PREFETCH=1 VLLM_MOONCAKE_LOAD_RECV_THREADS=4 '
                f'UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees '
                f'UNIFIED_KV_PRODUCER_SJF=1 UNIFIED_KV_PRODUCER_SJF_AGING_TOK_S=512.0 '
                f'VLLM_DP_PP_SYNC_BATCH_QUEUE=1 VLLM_PP_ASYNC_METADATA=1 VLLM_PP_MAX_PENDING_SENDS=2 '
                f'UNIFIED_KV_LEASH_STATS_FILE=/tmp/ukv_leash_{cluster_id}_dp{r}.json '
                f'VLLM_EC_PHASE_TRACE={1 if r == 0 else 0} '
                f'SPARSE_ATTN_INDEXER_DECODE_GRAPH=0 {leash_env} {extra_p_env}; '
                f'export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp{r}/pipe '
                f'CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp{r}/log; '
                f'(setsid nohup numactl --cpunodebind=0 --preferred=0 {VLLM_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
                f'--served-model-name {SERVED_MODEL} {MISTRAL_FLAGS} '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len {args.max_model_len} '
                f'--max-num-batched-tokens {args.p_chunk} --enable-chunked-prefill '
                f'--enable-prefix-caching --gpu-memory-utilization {args.p_util} --max-num-seqs 128 '
                f'--enforce-eager --no-async-scheduling --seed 42 --no-enable-log-requests '
                f'--host 0.0.0.0 {node_flags} '
                f'--pipeline-parallel-size 2 --tensor-parallel-size 1 '
                f'--data-parallel-size 4 --data-parallel-size-local 1 --data-parallel-rank {r} '
                f'--data-parallel-address {host_a} --data-parallel-rpc-port 29550 '
                f'--enable-expert-parallel --moe-backend humming '
                f'--distributed-executor-backend mp --nnodes 8 --node-rank {global_node_rank} '
                f'--master-addr {host_a} --master-port 29510 --device-ids {r} '
                f"--speculative-config '{spec_cfg}' "
                f"--kv-transfer-config '{p_kv}' "
                f'> {pdir}/prefill_dp{r}_pp{node_rank}.log 2>&1 < /dev/null &)'
            )
            ssh(h, p_cmd)
        time.sleep(1.8)

    # 2. Launch 1xTP4 Decode engine (GPUs 4..7)
    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"num_threads":0,"enable_prog_thread":false,"engine_ttl":86400.0}}'
    staging_rows = max(args.staging_max_decode_rows, 128)
    for node_rank, h in ((0, host_a), (1, host_b)):
        node_flags = '--port 8200' if node_rank == 0 else '--headless'
        d_cmd = (
            f'{common}'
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
            f'UNIFIED_KV_TOKEN_BUFFER_SLOTS=1024 '
            f'UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1 UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT=0 '
            f'UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=42 '
            f'UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=192 UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=7680 '
            f'UNIFIED_KV_STAGING_MAX_DECODE_ROWS={staging_rows} UNIFIED_KV_STAGING_PARTITIONS=12 '
            f'UNIFIED_KV_FULL_CUDAGRAPH_DECODE=1 UNIFIED_KV_MLA_GRAPH_FRONT=1 '
            f'UNIFIED_KV_TOKEN_FUSED_PUBLISH=1 UNIFIED_KV_NIXL_COALESCE_REGIONS=1 '
            f'VLLM_NIXL_ENABLE_PROG_THREAD=0 UNIFIED_KV_NIXL_BG_PULL_THREAD=1 '
            f'UNIFIED_KV_WARM_WHOLE_FRAME_GROUPS=0 UNIFIED_KV_WARM_FRAME_CHUNK=256 '
            f'UNIFIED_KV_WARM_READ_CHUNK=2048 UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES=2 '
            f'{extra_d_env}; '
            f'(setsid nohup numactl --cpunodebind=1 --preferred=1 {VLLM_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
            f'--served-model-name {SERVED_MODEL} {MISTRAL_FLAGS} '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len {args.max_model_len} '
            f'--max-num-batched-tokens 2048 --enable-chunked-prefill '
            f'--no-enable-prefix-caching --gpu-memory-utilization {args.d_util} '
            f'--max-num-seqs 128 --watermark {args.d_watermark} --seed 42 --no-enable-log-requests '
            f'--host 0.0.0.0 {node_flags} '
            f'--pipeline-parallel-size 2 --tensor-parallel-size 4 '
            f'--distributed-executor-backend mp --nnodes 2 --node-rank {node_rank} '
            f'--master-addr {host_a} --master-port 29710 --device-ids 4,5,6,7 --moe-backend humming '
            f"--compilation-config '{d_comp}' --speculative-config '{spec_cfg}' "
            f"--kv-transfer-config '{d_kv}' "
            f'> {pdir}/decode_pp{node_rank}.log 2>&1 < /dev/null &)'
        )
        ssh(h, d_cmd)
    log(f'[{cluster_id}/{name}] Launched Mistral-4 4xDP Lender P (x={args.lend_frac}, oob_bg={args.oob_bg_poll}) + 1xTP4 D on {host_a}+{host_b}')


def launch_standalone_free_p(
    name: str,
    host_a: str,
    host_b: str,
    all_hosts: list[str],
    run_dir: str,
    mc_cfg_path: str,
    gpu_offset: int,
    port_offset: int,
    numa_node: int,
    cluster_id: str,
    args: argparse.Namespace,
    fit_engine_ids: tuple[str, ...],
) -> None:
    """Launch 1 standalone Free P (4xDP PP2xTP1+EP4 on GPUs gpu_offset..gpu_offset+3)."""
    pdir = f'{run_dir}/pair_{name}'
    for h in (host_a, host_b):
        ssh(h, f'mkdir -p -- {shlex.quote(pdir)}', check=args.helper_idle_fit)
    if args.helper_idle_fit:
        for port in range(8100 + port_offset, 8104 + port_offset):
            if port_open(host_a, port):
                raise RuntimeError(f'Cannot verify a fresh helper: {host_a}:{port} is already listening')
    common = _common_env(all_hosts, args.ratio, args.pp_partition, persistent_ctas=0, nvls=False)
    spec_cfg = json.dumps({'method': 'dspark', 'num_speculative_tokens': args.mtp_k}, separators=(',', ':'))
    extra_p_env = (
        'VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048 '
        'UNIFIED_KV_DYNAMIC_PREFILL_CHUNK=1 UNIFIED_KV_DYNAMIC_CHUNK_MAX=8192 '
        'UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=8 UNIFIED_KV_STORE_LOOKUP_THREADS=8 '
        'VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512 '
        'UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD=1 UNIFIED_KV_MAX_ASYNC_LOADS_PER_STEP=2 '
        'UNIFIED_KV_LEASH_EAGER_RECLAIM=0 '
        f'UNIFIED_KV_OOB_BG_POLL={args.oob_bg_poll} '
    )
    dp_master_port = 29560 + port_offset
    dp_rpc_port = 29550 + port_offset
    torch_master_port = 29510 + port_offset
    for r in range(4):
        port = 8100 + port_offset + r
        side_port = 5559 + port_offset + r
        ctrl_port = 29650 + port_offset + r * 4
        cmd_port = 29651 + port_offset + r * 4
        lookup_port = 11 + (port_offset // 20) + r
        dev_id = gpu_offset + r
        p_kv = json.dumps({
            **({'engine_id': fit_engine_ids[r]} if args.helper_idle_fit else {}),
            'kv_connector': 'MultiConnector',
            'kv_role': 'kv_producer',
            'kv_connector_extra_config': {
                'connectors': [
                    {
                        'kv_connector': 'NixlConnector',
                        'kv_role': 'kv_producer',
                        'kv_connector_extra_config': {'engine_ttl': 86400.0},
                    },
                    {
                        'kv_connector': 'MooncakeStoreConnector',
                        'kv_role': 'kv_both',
                        'kv_connector_extra_config': {
                            'save_on_finalize': False,
                            'lookup_rpc_port': lookup_port,
                        },
                    },
                ],
            },
        }, separators=(',', ':'))
        for node_rank, h in ((0, host_a), (1, host_b)):
            global_node_rank = r * 2 + node_rank
            node_flags = f'--port {port}' if node_rank == 0 else '--headless'
            logfile = shlex.quote(f'{pdir}/prefill_dp{r}_pp{node_rank}.log')
            p_cmd = (
                f'{common}'
                f'unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; '
                f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
                f'VLLM_NIXL_SIDE_CHANNEL_PORT={side_port} '
                f'MOONCAKE_CONFIG_PATH={mc_cfg_path} MC_MAX_MR_SIZE=1073741824 '
                f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS=0 SMCUT_RESERVE=0 '
                f'VLLM_DP_MASTER_IP="{host_a}" VLLM_DP_MASTER_PORT={dp_master_port} '
                f'VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
                f'UNIFIED_KV_ROLE=producer UNIFIED_KV_CONSERVE_POOL=0 '
                f'UNIFIED_KV_PRODUCER_WINDOW_RECYCLING=0 '
                f'UNIFIED_KV_PEER_FETCH=0 UNIFIED_KV_PEER_FETCH_STRICT=0 '
                f'UNIFIED_KV_PRODUCER_APC=0 UNIFIED_KV_STORE_EXPORT=0 '
                f'UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=0 '
                f'UNIFIED_KV_PRODUCER_C4A_PERMUTE=0 UNIFIED_KV_STANDALONE_C4A_PERMUTE=0 '
                f'UNIFIED_KV_C4A_PERMUTE_KEYS=evict UNIFIED_KV_STORE_SYNC_FINAL_PUT=0 '
                f'UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees '
                f'VLLM_EC_PHASE_TRACE={1 if r == 0 else 0} '
                f'UNIFIED_KV_CTRL_CHANNEL=1 UNIFIED_KV_CTRL_PORT={ctrl_port} UNIFIED_KV_CMD_PORT={cmd_port} '
                f'UNIFIED_KV_ASYNC_STEP_REPORT=1 VLLM_ENGINE_SCHEDULE_AHEAD=0 '
                f'VLLM_PP_EXTRA_INFLIGHT_BATCHES=0 UNIFIED_KV_DRAIN_BEFORE_SCHEDULE=0 '
                f'UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE=1 '
                f'UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS=1024 UNIFIED_KV_LATE_RECV_POLL=1 '
                f'UNIFIED_KV_STORE_LOOKUP_PREFETCH=1 VLLM_MOONCAKE_LOAD_RECV_THREADS=4 '
                f'UNIFIED_KV_PRODUCER_SJF=1 UNIFIED_KV_PRODUCER_SJF_AGING_TOK_S=512.0 '
                f'VLLM_DP_PP_SYNC_BATCH_QUEUE=1 VLLM_PP_ASYNC_METADATA=1 VLLM_PP_MAX_PENDING_SENDS=2 '
                f'SPARSE_ATTN_INDEXER_DECODE_GRAPH=0 {extra_p_env}; '
                f'(setsid nohup numactl --cpunodebind={numa_node} --preferred={numa_node} {VLLM_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
                f'--served-model-name {SERVED_MODEL} {MISTRAL_FLAGS} '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len {args.max_model_len} '
                f'--max-num-batched-tokens {args.p_chunk} --enable-chunked-prefill '
                f'--enable-prefix-caching --gpu-memory-utilization {args.p_util} --max-num-seqs 128 '
                f'--enforce-eager --no-async-scheduling --seed 42 --no-enable-log-requests '
                f'--host 0.0.0.0 {node_flags} '
                f'--pipeline-parallel-size 2 --tensor-parallel-size 1 '
                f'--data-parallel-size 4 --data-parallel-size-local 1 --data-parallel-rank {r} '
                f'--data-parallel-address {host_a} --data-parallel-rpc-port {dp_rpc_port} '
                f'--enable-expert-parallel --moe-backend humming '
                f'--distributed-executor-backend mp --nnodes 8 --node-rank {global_node_rank} '
                f'--master-addr {host_a} --master-port {torch_master_port} --device-ids {dev_id} '
                f"--speculative-config '{spec_cfg}' "
                f"--kv-transfer-config '{p_kv}' "
                f'> {logfile} 2>&1 < /dev/null &)'
            )
            ssh(h, p_cmd, check=args.helper_idle_fit)
        time.sleep(1.8)
    log(
        f'[{cluster_id}/{name}] Launched Mistral-4 4xDP Free P '
        f'(GPUs {gpu_offset}..{gpu_offset + 3}, ports {8100 + port_offset}..{8103 + port_offset}) on {host_a}+{host_b}'
    )


def _helper_stage_blocks(text: str, rank: int, port: int, engine_id: str) -> list[int]:
    """Verify a fresh helper API/engine pair and both pre-clamp stage layouts."""
    lines = text.splitlines()

    def records(needle: str, count: int) -> list[str]:
        matches = [line for line in lines if needle in line]
        if len(matches) != count:
            raise ValueError(f'expected {count} {needle!r} record(s), found {len(matches)}')
        return matches

    startup, = records('non-default args:', 1)
    api = re.match(r'\(APIServer pid=[1-9][0-9]*\) ', startup)
    if not api or not all(field in startup for field in (
        f"engine_id='{engine_id}',", "kv_role='kv_producer',",
        f"'model': '{MODEL_PATH}',", f"'port': {port},",
        f"'data_parallel_rank': {rank},", f"'max_model_len': {HELPER_FIT_MAX_LEN},",
    )):
        raise ValueError('startup arguments do not identify this launch, helper, rank, port and model')
    ready, = records('Application startup complete.', 1)
    if not ready.startswith(api[0]):
        raise ValueError('startup and readiness came from different API processes')
    config, = records('Initializing a V1 LLM engine', 1)
    core = re.match(rf'\(EngineCore_DP{rank} pid=[1-9][0-9]*\) ', config)
    if not core or not all(field in config for field in (
        f"with config: model='{MODEL_PATH}',", f' max_seq_len={HELPER_FIT_MAX_LEN},',
        f"SpeculativeConfig(method='dspark', model='{MODEL_PATH}', num_spec_tokens=3)",
        ' tensor_parallel_size=1,', ' pipeline_parallel_size=2,', ' data_parallel_size=4,',
        ' kv_cache_dtype=fp8_ds_mla,',
    )):
        raise ValueError('unexpected engine rank, model, effective maximum length or parallel layout')

    blocks = []
    for stage, line in enumerate(records('packed KV layout:', 2)):
        pages = HELPER_FIT_STAGE_PAGES[stage]
        stride = max(size * slots for size, slots in pages)
        regions = [{'bytes': size * slots, 'slots_by_page_size': {size: slots}}
                   for size, slots in pages]
        layout = re.fullmatch(
            rf'bytes_per_block={stride} num_blocks=([1-9][0-9]{{0,6}}) regions={re.escape(str(regions))}',
            line.partition('packed KV layout: ')[2],
        )
        if not line.startswith(core[0]) or not layout:
            raise ValueError(f'PP{stage}: unexpected engine, stage order, block count or packed layout')
        count = int(layout[1])
        # Even a single full-length request needs main and index pages. No stage
        # can allocate more packed bytes than the entire H20-3e device holds.
        if count < HELPER_FIT_MAX_LEN // 16 + HELPER_FIT_MAX_LEN // 64 or count * stride > 141 * 2**30:
            raise ValueError(f'PP{stage}: implausible physical block count {count} at stride {stride}')
        blocks.append(count)

    # The engine clamps both stages to their minimum. Independently confirm
    # that the local worker actually registered that much backing storage.
    registered, = records('Registering packed KV cache:', 1)
    pp0_stride = max(size * slots for size, slots in HELPER_FIT_STAGE_PAGES[0])
    count = min(blocks)
    worker = re.match(rf'\(Worker_DP{rank}_PP0_EP{rank} pid=[1-9][0-9]*\) ', registered)
    expected = (f'Registering packed KV cache: total_size={count * pp0_stride}, '
                f'block_stride={pp0_stride}, num_blocks={count}, num_regions=1')
    if not worker or not registered.endswith(expected):
        raise ValueError('registered helper storage disagrees with the two stage layouts')
    # The API, engine and worker each log the launch ID. An old engine or
    # worker cannot attest to this run just because the API reused its port.
    links = records(HELPER_CONNECTOR_MARKER, 2)
    expected = f'{HELPER_CONNECTOR_MARKER}{engine_id}_dp{rank}'
    for process in (core[0], worker[0]):
        if not any(s.startswith(process) and s.endswith(expected) for s in links):
            raise ValueError('helper engine or worker does not belong to this launch')
    return blocks


def measure_helper_fit_pool(host: str, run: Path, port_offset: int, engine_ids: tuple[str, ...]) -> dict:
    """Return an auditable lower bound, or fail without using the lender pool."""
    if len(engine_ids) != 4 or len(set(engine_ids)) != 4:
        raise ValueError('four distinct IDs from the current helper launch are required')
    filters = ('non-default args:', 'Initializing a V1 LLM engine', 'packed KV layout:',
               'Registering packed KV cache:', HELPER_CONNECTOR_MARKER, 'Application startup complete.')
    by_rank = {}
    for r, engine_id in enumerate(engine_ids):
        path = run / 'pair_h1' / f'prefill_dp{r}_pp0.log'
        cmd = shlex.join(['grep', '-aF', *(word for s in filters for word in ('-e', s)), '--', str(path)])
        try:
            text = ssh(host, cmd, timeout=30, check=True)
            by_rank[f'dp{r}'] = _helper_stage_blocks(text, r, 8100 + port_offset + r, engine_id)
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f'Cannot verify helper pool at {host}:{path}: {exc}') from exc
    # Homogeneous replicas can differ slightly in available memory. Treat a
    # >10% same-stage spread as suspect rather than accepting an outlier.
    for stage, counts in enumerate(zip(*by_rank.values(), strict=True)):
        if 10 * (max(counts) - min(counts)) > min(counts):
            raise RuntimeError(f'Cannot verify helper pool at {host}:{run}/pair_h1: '
                               f'PP{stage} counts across DP replicas differ by >10%: {counts}')
    raw_min = min(min(stages) for stages in by_rank.values())
    usable = raw_min - 1  # Block zero is the reserved null block.
    margin = (usable * HELPER_FIT_MARGIN_PERCENT + 99) // 100
    return {'helper_fit_blocks_by_dp_pp': by_rank, 'helper_fit_raw_min': raw_min,
            'helper_fit_null_blocks': 1, 'helper_fit_margin_blocks': margin,
            'helper_fit_min_pool_blocks': usable - margin}


def parse_metrics_snapshot(url: str) -> dict:
    out: dict = {}
    keys = (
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
        'vllm:ukv_leash_l_committed_blocks',
        'vllm:ukv_leash_r_local_blocks',
        'vllm:ukv_leash_local_cap_blocks',
        'vllm:ukv_leash_lend_cap_blocks',
        'vllm:ukv_leash_total_blocks',
        'vllm:ukv_leash_violations_total',
        'vllm:ukv_leash_redirects_total',
    )
    try:
        with OPENER.open(f'{url}/metrics', timeout=5.0) as resp:
            text = resp.read().decode()
        for line in text.splitlines():
            if not line or line[0] == '#':
                continue
            for key in keys:
                if line.startswith(key):
                    parts = line.rsplit(' ', 1)
                    if len(parts) == 2:
                        try:
                            out[key] = out.get(key, 0.0) + float(parts[1])
                        except ValueError:
                            pass
                    break
    except Exception:
        pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--cluster', choices=('A', 'B'), default='A')
    ap.add_argument('--run-root', default=RUN_ROOT)
    ap.add_argument('--dataset-dir', default=DATASET_DIR)
    ap.add_argument('--max-model-len', type=int, default=HELPER_FIT_MAX_LEN)
    ap.add_argument('--max-context-length', type=int, default=750000)
    ap.add_argument('--parallel', type=int, default=24)
    ap.add_argument('--duration', type=int, default=600)
    ap.add_argument('--grace', type=float, default=240.0)
    ap.add_argument('--ratio', type=float, default=0.12)
    ap.add_argument('--p-util', type=float, default=0.88)
    ap.add_argument('--d-util', type=float, default=0.90)
    ap.add_argument('--d-watermark', type=float, default=0.05)
    ap.add_argument('--staging-max-decode-rows', type=int, default=96)
    ap.add_argument('--p-chunk', type=int, default=2048)
    ap.add_argument('--pp-partition', default='35,37')
    ap.add_argument('--mtp-k', type=int, default=3)
    ap.add_argument('--pool-gb', type=int, default=600)
    ap.add_argument('--lease-ttl', type=int, default=60000)
    ap.add_argument('--persistent-ctas', type=int, default=4)
    ap.add_argument('--front-port', type=int, default=0)
    ap.add_argument('--lend-frac', type=float, default=0.65)
    ap.add_argument('--slack-frac', type=float, default=0.02)
    ap.add_argument('--ws-per-tok', type=float, default=0.5)
    ap.add_argument('--pool-blocks', type=int, default=114097)
    ap.add_argument('--oob-bg-poll', type=int, default=1)
    ap.add_argument('--leash-policy', choices=('lwg', 'ftg', 'lw_free', 'ft_live', 'at_live', 'kv_bal'), default='ftg')
    ap.add_argument('--leash-spill-kv-cap', type=float, default=0.85)
    ap.add_argument('--leash-local-kv-guard', type=float, default=0.55)
    ap.add_argument('--leash-import-kv-cap', type=float, default=0.96)
    ap.add_argument('--leash-import-probe-timeout', type=float, default=20.0)
    ap.add_argument('--import-max-reserve-blocks', type=int, default=8192)
    ap.add_argument('--metrics-poll-interval', type=float, default=0.2)
    ap.add_argument('--leash-theta', type=float, default=250.0)
    ap.add_argument('--helper-max-lease-inflight', type=int, default=2)
    ap.add_argument('--helper-max-lease-tokens', type=int, default=1250000)
    ap.add_argument('--helper-gate-timeout', type=float, default=600.0)
    ap.add_argument('--helper-idle-fit', action='store_true', help=(
        'Enable idle helper admission only after verifying all fresh helper pools '
        '(requires max model length 786432, PP partition 35,37 and DSpark k=3).'))
    ap.add_argument('--gate-only', action='store_true')
    ap.add_argument('--also-run-20k-gate', action='store_true')
    ap.add_argument('--skip-cleanup-before', action='store_true')
    ap.add_argument('--leave-servers-up', action='store_true')
    ap.add_argument('--keep-mooncake', action='store_true')
    ap.add_argument('--benchmark-id', default='')
    args = ap.parse_args()
    if args.helper_idle_fit and (args.max_model_len, args.pp_partition, args.mtp_k) != (
        HELPER_FIT_MAX_LEN, '35,37', 3,
    ):
        ap.error('--helper-idle-fit requires --max-model-len 786432 --pp-partition 35,37 --mtp-k 3')
    fit_engine_ids = tuple(str(uuid.uuid4()) for _ in range(4)) if args.helper_idle_fit else ()

    preset = CLUSTER_PRESETS[args.cluster]
    pairs = preset['pairs']
    helper = preset['helper']
    h_gpu_off = preset['helper_gpu_offset']
    h_port_off = preset['helper_port_offset']
    h_numa = preset['helper_numa']
    master_port = preset['master_port']
    master_metrics_port = preset['master_metrics_port']
    pool_port = preset['pool_port']
    front_port = args.front_port if args.front_port > 0 else preset['front_port']
    mc_cfg_path = f'/tmp/mooncake_dp4_c{args.cluster}.json'
    cluster_id = f'c{args.cluster}'

    all_hosts = [h for _, a, b in (*pairs, helper) for h in (a, b)]
    master_host = pairs[0][1]

    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))

    run = Path(args.run_root) / args.tag
    run.mkdir(parents=True, exist_ok=True)
    status = {
        'tag': args.tag,
        'cluster': args.cluster,
        'topology': '3p2d',
        'model': SERVED_MODEL,
        'parallel': args.parallel,
        'duration': args.duration,
        'grace': args.grace,
        'ratio': args.ratio,
        'lend_frac': args.lend_frac,
        'leash_policy': args.leash_policy,
        'leash_theta': args.leash_theta,
        'leash_spill_kv_cap': args.leash_spill_kv_cap,
        'leash_local_kv_guard': args.leash_local_kv_guard,
        'leash_import_kv_cap': args.leash_import_kv_cap,
        'leash_import_probe_timeout': args.leash_import_probe_timeout,
        'import_max_reserve_blocks': args.import_max_reserve_blocks,
        'metrics_poll_interval': args.metrics_poll_interval,
        'oob_bg_poll': args.oob_bg_poll,
        'max_model_len': args.max_model_len,
        'pp_partition': args.pp_partition,
        'mtp_k': args.mtp_k,
        'helper_max_lease_inflight': args.helper_max_lease_inflight,
        'helper_max_lease_tokens': args.helper_max_lease_tokens,
        'helper_gate_timeout': args.helper_gate_timeout,
        'helper_idle_fit': args.helper_idle_fit,
        'helper_fit_min_pool_blocks': None,
        'request_log': str(run / 'requests.jsonl'),
        'start_wall': time.time(),
        'status': 'starting',
    }
    if args.helper_idle_fit:
        status.update(helper_fit_host=helper[1], helper_fit_engine_ids=fit_engine_ids,
                      helper_fit_margin_percent=HELPER_FIT_MARGIN_PERCENT)

    def save_status() -> None:
        (run / 'status.json').write_text(json.dumps(status, indent=2))
    save_status()

    front = None
    client = None
    try:
        if not args.skip_cleanup_before:
            log(f'[{cluster_id}] Cleaning up 6 hosts (safe GPU-only, keep_mooncake={args.keep_mooncake})...')
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_hosts)) as ex:
                list(ex.map(lambda h: safe_cleanup_host(h, keep_mooncake=args.keep_mooncake), all_hosts))
        log(f'[{cluster_id}] Starting 4 isolated MPS daemons on lender pair hosts...')
        lender_hosts = [h for _, a, b in pairs for h in (a, b)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(lender_hosts)) as ex:
            list(ex.map(start_mps_host, lender_hosts))

        if not (args.keep_mooncake and port_open(master_host, master_port) and port_open(helper[1], pool_port)):
            start_shared_master(master_host, master_port, master_metrics_port, str(run), args.lease_ttl)
            log(f'[{cluster_id}] Starting 6x{args.pool_gb}GB RDMA MooncakeStore pools (port {pool_port})...')
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                futs = [
                    ex.submit(
                        write_mooncake_configs, name, a, b, master_host, master_port,
                        pool_port, mc_cfg_path, str(run), args.pool_gb,
                    )
                    for name, a, b in (*pairs, helper)
                ]
                for f in futs:
                    f.result()
        else:
            log(f'[{cluster_id}] Reusing live MooncakeStore on {master_host}:{master_port} / pool_port={pool_port}')

        log(f'[{cluster_id}] Launching 2 Unified Lender Pairs + 1 Standalone Free P (40 GPUs)...')
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = [
                ex.submit(launch_lender_pair, name, a, b, all_hosts, str(run), mc_cfg_path, cluster_id, args)
                for name, a, b in pairs
            ]
            futs.append(
                ex.submit(
                    launch_standalone_free_p, helper[0], helper[1], helper[2], all_hosts,
                    str(run), mc_cfg_path, h_gpu_off, h_port_off, h_numa, cluster_id, args,
                    fit_engine_ids,
                )
            )
            for f in futs:
                f.result()

        endpoints = []
        for name, a, _ in pairs:
            endpoints.append((f'{name}_d', f'http://{a}:8200/health'))
            for r in range(4):
                endpoints.append((f'{name}_p{r}', f'http://{a}:{8100 + r}/health'))
        for r in range(4):
            endpoints.append((f'{helper[0]}_free{r}', f'http://{helper[1]}:{8100 + h_port_off + r}/health'))

        log(f'[{cluster_id}] Waiting for {len(endpoints)} endpoints to become healthy...')
        deadline = time.monotonic() + 900.0
        while True:
            up = {k: healthy(u) for k, u in endpoints}
            n_up = sum(up.values())
            if n_up == len(endpoints):
                break
            if time.monotonic() > deadline:
                down = [k for k, v in up.items() if not v]
                raise TimeoutError(f'[{cluster_id}] Endpoints did not become healthy: {down}')
            log(f'[{cluster_id}]   health: {n_up}/{len(endpoints)} up')
            time.sleep(15)
        status['ready_wall'] = time.time()
        log(f'[{cluster_id}] All {len(endpoints)} endpoints HEALTHY!')

        helper_fit_flags = []
        if args.helper_idle_fit:
            status.update(measure_helper_fit_pool(helper[1], run, h_port_off, fit_engine_ids))
            bound = status['helper_fit_min_pool_blocks']
            log(f'[{cluster_id}] Verified helper capacity: min {status["helper_fit_raw_min"]} '
                f'- 1 null - {status["helper_fit_margin_blocks"]} safety margin = {bound} blocks')
            helper_fit_flags = ['--helper-idle-fit', '--helper-fit-min-pool-blocks', str(bound)]
            save_status()

        # Ensure no stale ukv_pair_proxy_leash.py is holding our front_port
        subprocess.run(
            f"ps -eo pid=,args= | awk '{{pid=$1; $1=\"\"; a=$0; if (a ~ /ukv_pair_proxy_leash[.]py/ && a ~ /--port {front_port}/) print pid}}' | xargs -r kill -9 2>/dev/null || true",
            shell=True,
        )
        time.sleep(1)

        p_hosts = [a for _, a, _ in pairs for _ in range(4)]
        p_ports = [str(8100 + r) for _ in pairs for r in range(4)]
        d_hosts = [a for _, a, _ in pairs]
        d_ports = ['8200' for _ in pairs]
        h_hosts = [helper[1] for _ in range(4)]
        h_ports = [str(8100 + h_port_off + r) for r in range(4)]
        front_cmd = [
            VLLM_PY, f'{SCRIPTS}/ukv_pair_proxy_leash.py',
            '--host', '0.0.0.0', '--port', str(front_port),
            '--prefiller-hosts', *p_hosts,
            '--prefiller-ports', *p_ports,
            '--decoder-hosts', *d_hosts,
            '--decoder-ports', *d_ports,
            '--helper-prefiller-hosts', *h_hosts,
            '--helper-prefiller-ports', *h_ports,
            '--helper-mode', 'import',
            *helper_fit_flags,
            '--helper-max-lease-inflight', str(args.helper_max_lease_inflight),
            '--helper-max-lease-tokens', str(args.helper_max_lease_tokens),
            '--helper-prereserve-lender',
            '--helper-gate-timeout', str(args.helper_gate_timeout),
            '--prefillers-per-decoder', '4',
            '--pair-decode',
            '--leash-policy', args.leash_policy,
            '--leash-spill-kv-cap', str(args.leash_spill_kv_cap),
            '--leash-local-kv-guard', str(args.leash_local_kv_guard),
            '--leash-import-kv-cap', str(args.leash_import_kv_cap),
            '--leash-import-probe-timeout', str(args.leash_import_probe_timeout),
            '--leash-theta', str(args.leash_theta),
            '--leash-lend-frac', str(args.lend_frac),
            '--leash-pool-blocks', str(args.pool_blocks),
            '--leash-slack-frac', str(args.slack_frac),
            '--leash-ws-per-tok', str(args.ws_per_tok),
            '--leash-step-budget', str(args.p_chunk),
            '--leash-cold-frac', str(round(1.0 - args.ratio, 4)),
            '--metrics-poll-interval', str(args.metrics_poll_interval),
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
        if args.benchmark_id:
            env['AIPERF_BENCHMARK_ID'] = args.benchmark_id
        for k in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
            env.pop(k, None)
        front_log = (run / 'front_proxy.log').open('w', buffering=1)
        front = subprocess.Popen(
            front_cmd, stdout=front_log, stderr=subprocess.STDOUT,
            env=env, start_new_session=True,
        )
        for _ in range(60):
            if healthy(f'http://127.0.0.1:{front_port}/healthcheck'):
                break
            time.sleep(2)
        else:
            raise RuntimeError(f'[{cluster_id}] front proxy did not become ready')

        def _send_test(route_hdr: str, prompt_text: str, max_toks: int = 128) -> tuple[str, float]:
            t0 = time.monotonic()
            out = json.loads(post(
                f'http://127.0.0.1:{front_port}/v1/chat/completions',
                {
                    'model': SERVED_MODEL,
                    'messages': [{'role': 'user', 'content': prompt_text}],
                    'max_tokens': max_toks,
                    'temperature': 0.0,
                },
                {'X-PD-Route': route_hdr},
            ))
            dt = time.monotonic() - t0
            msg = out['choices'][0]['message']
            txt = (msg.get('content') or '') + (msg.get('reasoning') or '') + (msg.get('reasoning_content') or '')
            return txt, dt

        log(f'[{cluster_id}] Pre-warming 8 direct Lender P -> D routes (parallel)...')
        def _warm_direct(pair_idx: int, r: int) -> None:
            p_idx = pair_idx * 4 + r
            txt, dt = _send_test(f'{p_idx},{pair_idx}', 'Compute 19 * 27. Reply with just the number.')
            ok = '513' in txt
            log(f'[{cluster_id}]   direct P{p_idx} -> D{pair_idx}: ok={ok} ({dt:.2f}s)')
            if not ok:
                raise RuntimeError(f'Direct warmup failed on P{p_idx}: {txt!r}')

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [
                ex.submit(_warm_direct, pair_idx, r)
                for pair_idx in range(len(pairs))
                for r in range(4)
            ]
            for f in futs:
                f.result()

        log(f'[{cluster_id}] Pre-warming 8 0-token OOB RDMA import routes (parallel)...')
        def _warm_import(h_idx: int, pair_idx: int) -> None:
            p_idx = pair_idx * 4 + h_idx
            txt, dt = _send_test(f'h{h_idx}:{p_idx},{pair_idx}', 'Compute 19 * 27. Reply with just the number.')
            ok = '513' in txt
            log(f'[{cluster_id}]   import h{h_idx} -> P{p_idx} -> D{pair_idx}: ok={ok} ({dt:.2f}s)')
            if not ok:
                raise RuntimeError(f'Import warmup failed on h{h_idx}->P{p_idx}: {txt!r}')

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [
                ex.submit(_warm_import, h_idx, pair_idx)
                for h_idx in range(4)
                for pair_idx in range(len(pairs))
            ]
            for f in futs:
                f.result()

        if args.gate_only or args.also_run_20k_gate:
            _nlines = [
                f'Record #{i:04d}: Server node-{i%37:02d} in datacenter dc-{i%7} recorded throughput {1000 + (i*17)%900} req/s and latency {12 + (i*13)%40} ms on shard {i%19}.'
                for i in range(600)
            ]
            _nlines[250] = 'Record #0250: CRITICAL SECRET PASSCODE IS OMEGA-7391-DELTA.'
            long_ctx = '\n'.join(_nlines) + '\n\nQuestion: What is the CRITICAL SECRET PASSCODE in Record #0250? Reply with ONLY the exact passcode.'
            _nonce = int(time.time())
            txt_dir, dt_dir = _send_test('0,0', f'COLD-DIR-{_nonce}\n' + long_ctx, max_toks=256)
            txt_imp, dt_imp = _send_test('h0:1,0', f'COLD-IMP-{_nonce}\n' + long_ctx, max_toks=256)
            ok_dir = 'OMEGA-7391-DELTA' in txt_dir
            ok_imp = 'OMEGA-7391-DELTA' in txt_imp
            # Also check exact token-for-token agreement on an identical 20K prompt
            same_prompt = f'EXACT-MATCH-{_nonce}\n' + long_ctx
            em_imp, dt_em_imp = _send_test('h1:2,0', same_prompt, max_toks=256)
            em_dir, dt_em_dir = _send_test('3,0', same_prompt, max_toks=256)
            exact_match = em_dir.strip() == em_imp.strip()
            log(
                f'[{cluster_id}] GATE 20K COLD direct: ok={ok_dir} ({dt_dir:.2f}s) | '
                f'20K COLD OOB import: ok={ok_imp} ({dt_imp:.2f}s) | '
                f'identical-20K exact_match={exact_match} (imp={dt_em_imp:.2f}s, dir={dt_em_dir:.2f}s)'
            )
            time.sleep(5)
            viols = 0
            for name, a, _ in pairs:
                for r in range(4):
                    pm = parse_metrics_snapshot(f'http://{a}:{8100 + r}')
                    viols += int(pm.get('vllm:ukv_leash_violations_total', 0))
                    log(
                        f'[{cluster_id}]   drain {name}_p{r}: kv={pm.get("vllm:kv_cache_usage_perc", 0):.3f} '
                        f'L={pm.get("vllm:ukv_leash_l_committed_blocks", 0):.0f}/'
                        f'{pm.get("vllm:ukv_leash_lend_cap_blocks", 0):.0f} '
                        f'R={pm.get("vllm:ukv_leash_r_local_blocks", 0):.0f}/'
                        f'{pm.get("vllm:ukv_leash_local_cap_blocks", 0):.0f} '
                        f'viol={pm.get("vllm:ukv_leash_violations_total", 0):.0f}'
                    )
            if not (ok_dir and ok_imp and viols == 0):
                log(f'[{cluster_id}] GATE FAIL DETAILS: txt_dir={txt_dir[:300]!r} | txt_imp={txt_imp[:300]!r} | em_imp={em_imp[:200]!r} | em_dir={em_dir[:200]!r}')
                raise RuntimeError(f'GATE FAILED: ok_dir={ok_dir}, ok_imp={ok_imp}, viols={viols}')
            status['gate_exact_match'] = exact_match
            status['gate_passed'] = True
            save_status()
            log(f'[{cluster_id}] 20K COLD GATE PASSED 100% (exact_match={exact_match})!')
            if args.gate_only:
                status['status'] = 'gate_passed'
                save_status()
                return

        if (run / 'requests.jsonl').exists():
            (run / 'requests.jsonl').rename(run / 'requests_check.jsonl')

        aiperf_cmd = [
            CLIENT_PY, '-m', 'aiperf', 'profile',
            '--scenario', 'inferencex-agentx-mvp',
            '--url', f'http://127.0.0.1:{front_port}',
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
                snap: dict = {
                    't': round(now - status['client_start_wall'], 1),
                    'wall': now,
                    'd': {},
                    'p': {},
                    'p_metrics': {},
                    'h_metrics': [],
                }
                tot_gen = 0.0
                tot_d_run = 0.0
                tot_d_wait = 0.0
                tot_viols = 0
                tot_redirs = 0
                tot_preempts = 0
                l_pcts = []
                r_pcts = []
                for name, a, _ in pairs:
                    dm = parse_metrics_snapshot(f'http://{a}:8200')
                    snap['d'][name] = dm
                    tot_gen += dm.get('vllm:generation_tokens_total', 0.0)
                    tot_d_run += dm.get('vllm:num_requests_running', 0.0)
                    tot_d_wait += dm.get('vllm:num_requests_waiting', 0.0)
                    tot_preempts += int(dm.get('vllm:num_preemptions_total', 0.0))
                    pm_list = []
                    pk = []
                    try:
                        if a == '28.12.128.166':
                            ledger_raw = [
                                json.loads(Path(f'/tmp/ukv_leash_{cluster_id}_dp{r}.json').read_text())
                                if Path(f'/tmp/ukv_leash_{cluster_id}_dp{r}.json').exists() else {}
                                for r in range(4)
                            ]
                        else:
                            out_j = ssh(
                                a,
                                f'python3 -c "import json,pathlib; print(json.dumps([json.loads(pathlib.Path(f\'/tmp/ukv_leash_{cluster_id}_dp{{r}}.json\').read_text()) if pathlib.Path(f\'/tmp/ukv_leash_{cluster_id}_dp{{r}}.json\').exists() else {{}} for r in range(4)]))"',
                                timeout=5.0,
                            ).strip()
                            ledger_raw = json.loads(out_j) if out_j else [{} for _ in range(4)]
                    except Exception:
                        ledger_raw = [{} for _ in range(4)]
                    snap.setdefault('leash', {})[name] = ledger_raw
                    for r in range(4):
                        pm = parse_metrics_snapshot(f'http://{a}:{8100 + r}')
                        pm_list.append(pm)
                        pk.append(round(pm.get('vllm:kv_cache_usage_perc', 0.0), 3))
                        lr = ledger_raw[r] if r < len(ledger_raw) else {}
                        tot_viols += int(lr.get('violations', 0))
                        tot_redirs += int(lr.get('redirects', 0))
                        tot_b = max(1.0, float(lr.get('C', args.pool_blocks)))
                        l_pcts.append(float(lr.get('l_committed', 0)) / tot_b)
                        r_pcts.append(float(lr.get('r_local', 0)) / tot_b)
                    snap['p'][name] = pk
                    snap['p_metrics'][name] = pm_list
                h_kvs = []
                for r in range(4):
                    hm = parse_metrics_snapshot(f'http://{helper[1]}:{8100 + h_port_off + r}')
                    snap['h_metrics'].append(hm)
                    h_kvs.append(hm.get('vllm:kv_cache_usage_perc', 0.0))
                px = {}
                try:
                    with OPENER.open(f'http://127.0.0.1:{front_port}/healthcheck', timeout=2.0) as resp:
                        px = json.loads(resp.read().decode())
                        snap['proxy'] = px
                except Exception:
                    pass
                inst_tps = 0.0
                if prev_gen is not None and prev_t is not None and now > prev_t:
                    inst_tps = (tot_gen - prev_gen) / (now - prev_t)
                prev_gen, prev_t = tot_gen, now
                snap['agg_gen_tok_s'] = round(inst_tps, 1)
                snap['agg_d_running'] = round(tot_d_run, 1)
                snap['agg_d_waiting'] = round(tot_d_wait, 1)
                snap['leash_violations'] = tot_viols
                snap['leash_redirects'] = tot_redirs
                snap['d_preemptions'] = tot_preempts
                metrics_fp.write(json.dumps(snap) + '\n')
                if tick % 3 == 0:
                    hr = max(1, int(px.get('helper_routed', 0)))
                    avg_imp = float(px.get('pair_after_helper_s_sum', 0.0)) / hr if px.get('helper_routed', 0) else 0.0
                    p_waits = int(px.get('import_probe_waits', 0))
                    p_wsum = float(px.get('import_probe_wait_s_sum', 0.0))
                    h_kv_max = 100.0 * max(h_kvs) if h_kvs else 0.0
                    log(
                        f'[{cluster_id}] t={snap["t"]:5.0f}s gen={inst_tps:6.1f} tok/s D_run={tot_d_run:4.1f} '
                        f'L={100*sum(l_pcts)/max(1,len(l_pcts)):4.1f}% R={100*sum(r_pcts)/max(1,len(r_pcts)):4.1f}% '
                        f'h1_kv_max={h_kv_max:4.1f}% imp={avg_imp:4.2f}s probe={p_waits}/{p_wsum:.1f}s '
                        f'redir={tot_redirs} viol={tot_viols} pre={tot_preempts}'
                    )
            rc = client.wait()
        metrics_fp.close()
        status['client_rc'] = rc
        status['end_wall'] = time.time()
        status['status'] = 'done' if rc == 0 else f'failed_rc_{rc}'
        save_status()
        log(f'[{cluster_id}] Benchmark finished with rc={rc} in {status["end_wall"] - status["client_start_wall"]:.0f}s')
    except Exception as exc:
        if args.helper_idle_fit:
            status.update(status='failed', error=str(exc), end_wall=time.time())
            save_status()
        raise
    finally:
        if front is not None:
            try:
                os.killpg(front.pid, signal.SIGTERM)
                front.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(front.pid, signal.SIGKILL)
                except Exception:
                    pass
        if not args.leave_servers_up:
            log(f'[{cluster_id}] Tearing down 40-GPU 3P2D servers (safe cleanup, keep_mooncake={args.keep_mooncake})...')
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_hosts)) as ex:
                list(ex.map(lambda h: safe_cleanup_host(h, keep_mooncake=args.keep_mooncake), all_hosts))


if __name__ == '__main__':
    main()
