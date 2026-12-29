#!/usr/bin/env python3
"""40-card GLM-5.1-FP8 3P2D LEASH real-hardware benchmark & gate runner.

Topology (6 nodes, 40 active H20-3e GPUs):
  - Pair g1 (28.12.25.175, 28.12.25.81):  4xDP Lender P (GPUs 0-3) + 1xTP4 D (GPUs 4-7)
  - Pair g2 (28.12.128.166, 28.12.131.87): 4xDP Lender P (GPUs 0-3) + 1xTP4 D (GPUs 4-7)
  - Free h1 (28.12.128.85, 28.12.27.86):   4xDP Standalone Free P (GPUs 0-3, no D, no lending)

Uses isolated code tree kc1_glm_p16_dp4_leash (0-token OOB RDMA import + LEASH ledger)
and safe GPU-only cleanup so driver processes on 28.12.128.166 are never disturbed.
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
RUN_ROOT = f'{AGX}/runs12n/leash_3p2d_glm51_20261205'
CLIENT_PY = f'{AGX}/aiperf-venv/bin/python'
VLLM_PY = '/dockerdata/ukv3m/venv_hk0118/bin/python'
TREE = (
    f'{AGX}/diag_smcut:'
    f'{AGX}/trees/kc1_glm_p16_dp4_leash:'
    f'{AGX}/trees/kc1_glm_p16_dp4_ext'
)
MODEL_PATH = (
    '/dockerdata/.cache/huggingface/hub/'
    'models--zai-org--GLM-5.1-FP8/snapshots/'
    'f396cf805182f4ca10fa675e1a99815b3ca384db'
)
DATASET_DIR = f'{AGX}/datasets/cc-traces-weka-062126-196k-clip-isl149k'
SERVED_MODEL = 'glm-5.1'
TOKENIZER = 'zai-org/GLM-5.1-FP8'
DEVS_8NIC = (
    'mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,'
    'mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8'
)
UCX_8NIC = ','.join(f'mlx5_bond_{i}:1' for i in range(1, 9))
DEFAULT_PAIRS = (
    ('g1', '28.12.25.175', '28.12.25.81'),
    ('g2', '28.12.128.166', '28.12.131.87'),
)
DEFAULT_HELPER = ('h1', '28.12.128.85', '28.12.27.86')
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


def safe_cleanup_host(host: str, keep_mooncake: bool = False) -> None:
    """Kill ONLY vLLM serve/worker, MPS, and optionally Mooncake — never kill aiperf/drivers."""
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
            log(f'shared mooncake_master READY on {master_host}:{SHARED_MASTER_PORT}')
            return
        time.sleep(1)
    raise RuntimeError(f'mooncake_master failed to start on {master_host}:{SHARED_MASTER_PORT}')


def _start_pool_owner(
    name: str, host: str, mc_dir: str, master_host: str, run_dir: str, pool_gb: int, log_name: str
) -> None:
    pool_port = 19552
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


def write_mooncake_configs(name: str, host_a: str, host_b: str, master_host: str, run_dir: str, pool_gb: int) -> None:
    mc_dir = ssh(
        host_a,
        f'{VLLM_PY} -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))"',
    ).strip()
    for h in (host_a, host_b):
        ssh(h, f'mkdir -p {run_dir}/pair_{name}/store')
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
        ssh(h, f"cat > /tmp/mooncake_dp4.json <<'EOF'\n{cfg}\nEOF")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(_start_pool_owner, name, host_a, mc_dir, master_host, run_dir, pool_gb, 'pool_a.log')
        f2 = ex.submit(_start_pool_owner, name, host_b, mc_dir, master_host, run_dir, pool_gb, 'pool_b.log')
        f1.result()
        f2.result()


def _common_env(all_hosts: list[str], ratio: float, pp_partition: str, persistent_ctas: int, nvls: bool) -> str:
    no_proxy = ','.join(['127.0.0.1', 'localhost'] + all_hosts)
    nvls_env = (
        f'UNIFIED_KV_NVLS_MULTICAST=1 UNIFIED_KV_NVLS_CTAS={persistent_ctas} '
        'UNIFIED_KV_NVLS_GATHER_GRACE_US=100 UNIFIED_KV_NVLS_LEADER_ONLY=1 '
        if nvls else 'UNIFIED_KV_NVLS_MULTICAST=0 UNIFIED_KV_NVLS_LEADER_ONLY=0 '
    )
    return (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_KV_CACHE_LAYOUT VLLM_PREFIX_CACHE_RETENTION_INTERVAL '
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
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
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
    name: str, host_a: str, host_b: str, all_hosts: list[str], run_dir: str, args: argparse.Namespace
) -> None:
    pdir = f'{run_dir}/pair_{name}'
    for h in (host_a, host_b):
        ssh(h, f'mkdir -p {pdir}')
    common = _common_env(all_hosts, args.ratio, args.pp_partition, args.persistent_ctas, nvls=True)
    mtp_cfg = json.dumps({'method': 'mtp', 'num_speculative_tokens': 1, 'draft_sample_method': 'probabilistic'}, separators=(',', ':'))
    d_comp = json.dumps({
        'cudagraph_mode': 'FULL_AND_PIECEWISE',
        'cudagraph_capture_sizes': list(range(1, 45)) + [48, 52, 56, 60, 64, 72, 80, 88, 96, 112, 128],
        'max_cudagraph_capture_size': 128,
    }, separators=(',', ':'))

    leash_env = (
        f'UNIFIED_KV_LEASH_LEND_FRAC={args.lend_frac} '
        f'UNIFIED_KV_LEASH_SLACK_FRAC={args.slack_frac} '
        f'UNIFIED_KV_LEASH_WS_PER_TOK={args.ws_per_tok} '
        f'UNIFIED_KV_LEASH_EAGER_RECLAIM=1 '
        f'UNIFIED_KV_LEASH_REDIRECT_ON_REJECT=1 '
        f'UNIFIED_KV_OOB_BG_POLL=0 '
    )
    extra_p_env = (
        'UNIFIED_KV_PRODUCER_SJF_RUNNING_AGING_TOK_S=0.0 '
        'UNIFIED_KV_PRODUCER_SJF_STARVE_AFTER_S=0.0 '
        'UNIFIED_KV_PRODUCER_SJF_MAX_KV_USAGE=0.0 '
        'UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512 '
        'UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD=1 '
        'UNIFIED_KV_MAX_ASYNC_LOADS_PER_STEP=2 '
    )
    extra_d_env = (
        'UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=1 UNIFIED_KV_PP_STACKED_BLOCK_TABLE_SHADOW=1 '
        'UNIFIED_KV_TOKEN_ROWS_MULTI_CTA=1 VLLM_BREAKABLE_CUDAGRAPH_COMPILE=1 '
        'UNIFIED_KV_DETECT_PUBLISH_MAP=1 UNIFIED_KV_MLA_SINGLE_PASS=1 '
        'UNIFIED_KV_MLA_OVERLAP_Q_ABSORB=1 UNIFIED_KV_FULL_STEP_GRAPH=1 '
        'UNIFIED_KV_DEFER_KV_CACHE_UPDATE=1 UNIFIED_KV_HOIST_TOKBUF_JOIN=1 '
        'UNIFIED_KV_TOPK_DPM_PDL=1 UNIFIED_KV_TOKBUF_FILL_PRIORITY=0 '
        'UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe UNIFIED_KV_DPM_DEAD_STORE_PRUNE=1 '
        'UNIFIED_KV_INDEXER_BATCH_SPLIT=1 '
        'UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1 '
        'UNIFIED_KV_MLA_BATCH_SPLIT=1 UNIFIED_KV_MLA_BATCH_SPLIT_MIN_TOKENS=10 '
        'UNIFIED_KV_MLA_BATCH_SPLIT_GROUP_SIZE=0 UNIFIED_KV_MLA_BATCH_SPLIT_P2P=1 '
        'UNIFIED_KV_MLA_BATCH_SPLIT_CTAS=32 UNIFIED_KV_MLA_BATCH_SPLIT_PDL=1 '
        'UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=1 '
        'UNIFIED_KV_NIXL_BG_BUILD_DESCS=1 UNIFIED_KV_NIXL_NONBLOCK_NOTIF_POLL=1 '
        'UNIFIED_KV_MAX_NEW_REQS_PER_DECODE_STEP=4 '
    )

    # 1. Launch 4 DP Lender Prefill replicas (GPUs 0..3, kv_role=kv_both on NixlConnector for 0-token OOB import!)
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
                    {'kv_connector': 'NixlConnector', 'kv_role': 'kv_both'},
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
                f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_dp4.json MC_MAX_MR_SIZE=1073741824 '
                f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS={args.persistent_ctas} '
                f'SMCUT_RESERVE={args.persistent_ctas} SMCUT_CUBLAS_FACTOR=-1 '
                f'VLLM_DP_MASTER_IP="{host_a}" VLLM_DP_MASTER_PORT=29560 '
                f'VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
                f'UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=1 UNIFIED_KV_STORE_EXPORT=1 '
                f'UNIFIED_KV_PRODUCER_C4A_PERMUTE=0 UNIFIED_KV_C4A_PERMUTE_KEYS=swap '
                f'UNIFIED_KV_CTRL_CHANNEL=1 UNIFIED_KV_CTRL_PORT={ctrl_port} UNIFIED_KV_CMD_PORT={cmd_port} '
                f'UNIFIED_KV_ASYNC_STEP_REPORT=1 VLLM_ENGINE_SCHEDULE_AHEAD=0 '
                f'VLLM_PP_EXTRA_INFLIGHT_BATCHES=0 UNIFIED_KV_DRAIN_BEFORE_SCHEDULE=0 '
                f'UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=4 UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE=1 '
                f'UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS=1024 UNIFIED_KV_LATE_RECV_POLL=1 '
                f'UNIFIED_KV_STORE_LOOKUP_PREFETCH=1 VLLM_MOONCAKE_LOAD_RECV_THREADS=4 '
                f'UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees '
                f'UNIFIED_KV_PRODUCER_SJF=1 UNIFIED_KV_PRODUCER_SJF_AGING_TOK_S=512.0 '
                f'VLLM_DP_PP_SYNC_BATCH_QUEUE=1 VLLM_PP_ASYNC_METADATA=1 VLLM_PP_MAX_PENDING_SENDS=2 '
                f'UNIFIED_KV_LEASH_STATS_FILE=/tmp/ukv_leash_dp{r}.json '
                f'SPARSE_ATTN_INDEXER_DECODE_GRAPH=0 {leash_env} {extra_p_env}; '
                f'export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp{r}/pipe '
                f'CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp{r}/log; '
                f'(setsid nohup numactl --cpunodebind=0 --preferred=0 {VLLM_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
                f'--served-model-name {SERVED_MODEL} --trust-remote-code --reasoning-parser glm45 '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len 202752 '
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
                f"--speculative-config '{mtp_cfg}' "
                f"--kv-transfer-config '{p_kv}' "
                f'> {pdir}/prefill_dp{r}_pp{node_rank}.log 2>&1 < /dev/null &)'
            )
            ssh(h, p_cmd)
        time.sleep(0.8)

    # 2. Launch 1xTP4 Decode engine (GPUs 4..7)
    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"num_threads":0,"enable_prog_thread":false}}'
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
            f'UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1 UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT=1 '
            f'UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=42 '
            f'UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=192 UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=7680 '
            f'UNIFIED_KV_STAGING_MAX_DECODE_ROWS=64 UNIFIED_KV_STAGING_PARTITIONS=12 '
            f'UNIFIED_KV_FULL_CUDAGRAPH_DECODE=1 UNIFIED_KV_MLA_GRAPH_FRONT=1 '
            f'UNIFIED_KV_TOKEN_FUSED_PUBLISH=1 UNIFIED_KV_NIXL_COALESCE_REGIONS=1 '
            f'VLLM_NIXL_ENABLE_PROG_THREAD=0 UNIFIED_KV_NIXL_BG_PULL_THREAD=1 '
            f'UNIFIED_KV_WARM_WHOLE_FRAME_GROUPS=0 UNIFIED_KV_WARM_FRAME_CHUNK=256 '
            f'UNIFIED_KV_WARM_READ_CHUNK=2048 UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES=2 '
            f'{extra_d_env}; '
            f'(setsid nohup numactl --cpunodebind=1 --preferred=1 {VLLM_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
            f'--served-model-name {SERVED_MODEL} --trust-remote-code --reasoning-parser glm45 '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len 202752 '
            f'--max-num-batched-tokens 2048 --enable-chunked-prefill '
            f'--no-enable-prefix-caching --gpu-memory-utilization {args.d_util} '
            f'--max-num-seqs 128 --watermark {args.d_watermark} --seed 42 --no-enable-log-requests '
            f'--host 0.0.0.0 {node_flags} '
            f'--pipeline-parallel-size 2 --tensor-parallel-size 4 '
            f'--distributed-executor-backend mp --nnodes 2 --node-rank {node_rank} '
            f'--master-addr {host_a} --master-port 29710 --device-ids 4,5,6,7 --moe-backend humming '
            f"--compilation-config '{d_comp}' --speculative-config '{mtp_cfg}' "
            f"--kv-transfer-config '{d_kv}' "
            f'> {pdir}/decode_pp{node_rank}.log 2>&1 < /dev/null &)'
        )
        ssh(h, d_cmd)
    log(f'[{name}] Launched 4xDP Lender P (lend_frac={args.lend_frac}) + 1xTP4 D on {host_a} + {host_b}')


def launch_standalone_free_p(
    name: str, host_a: str, host_b: str, all_hosts: list[str], run_dir: str, args: argparse.Namespace
) -> None:
    """Launch 1 standalone Free P (4xDP PP2xTP1+EP4 on GPUs 0-3, no D, no lending, standalone C4A permute)."""
    pdir = f'{run_dir}/pair_{name}'
    for h in (host_a, host_b):
        ssh(h, f'mkdir -p {pdir}')
    common = _common_env(all_hosts, args.ratio, args.pp_partition, persistent_ctas=0, nvls=False)
    mtp_cfg = json.dumps({'method': 'mtp', 'num_speculative_tokens': 1, 'draft_sample_method': 'probabilistic'}, separators=(',', ':'))
    extra_p_env = (
        'UNIFIED_KV_PRODUCER_SJF_RUNNING_AGING_TOK_S=0.0 '
        'UNIFIED_KV_PRODUCER_SJF_STARVE_AFTER_S=0.0 '
        'UNIFIED_KV_PRODUCER_SJF_MAX_KV_USAGE=0.0 '
        'UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512 '
        'UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD=1 '
        'UNIFIED_KV_MAX_ASYNC_LOADS_PER_STEP=2 '
        'UNIFIED_KV_LEASH_EAGER_RECLAIM=1 '
    )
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
            p_cmd = (
                f'{common}'
                f'unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; '
                f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
                f'VLLM_NIXL_SIDE_CHANNEL_PORT={side_port} '
                f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_dp4.json MC_MAX_MR_SIZE=1073741824 '
                f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS=0 SMCUT_RESERVE=0 '
                f'VLLM_DP_MASTER_IP="{host_a}" VLLM_DP_MASTER_PORT=29560 '
                f'VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
                f'UNIFIED_KV_ROLE=producer UNIFIED_KV_CONSERVE_POOL=0 '
                f'UNIFIED_KV_PEER_FETCH=0 UNIFIED_KV_PEER_FETCH_STRICT=0 '
                f'UNIFIED_KV_PRODUCER_APC=0 UNIFIED_KV_STORE_EXPORT=0 '
                f'UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=0 '
                f'UNIFIED_KV_PRODUCER_C4A_PERMUTE=0 UNIFIED_KV_STANDALONE_C4A_PERMUTE=0 '
                f'UNIFIED_KV_C4A_PERMUTE_KEYS=evict UNIFIED_KV_STORE_SYNC_FINAL_PUT=1 '
                f'UNIFIED_KV_CTRL_CHANNEL=1 UNIFIED_KV_CTRL_PORT={ctrl_port} UNIFIED_KV_CMD_PORT={cmd_port} '
                f'UNIFIED_KV_ASYNC_STEP_REPORT=1 VLLM_ENGINE_SCHEDULE_AHEAD=0 '
                f'VLLM_PP_EXTRA_INFLIGHT_BATCHES=0 UNIFIED_KV_DRAIN_BEFORE_SCHEDULE=0 '
                f'UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=4 UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE=1 '
                f'UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS=1024 UNIFIED_KV_LATE_RECV_POLL=1 '
                f'UNIFIED_KV_STORE_LOOKUP_PREFETCH=1 VLLM_MOONCAKE_LOAD_RECV_THREADS=4 '
                f'UNIFIED_KV_PRODUCER_SJF=1 UNIFIED_KV_PRODUCER_SJF_AGING_TOK_S=512.0 '
                f'VLLM_DP_PP_SYNC_BATCH_QUEUE=1 VLLM_PP_ASYNC_METADATA=1 VLLM_PP_MAX_PENDING_SENDS=2 '
                f'SPARSE_ATTN_INDEXER_DECODE_GRAPH=0 {extra_p_env}; '
                f'(setsid nohup numactl --cpunodebind=0 --preferred=0 {VLLM_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
                f'--served-model-name {SERVED_MODEL} --trust-remote-code --reasoning-parser glm45 '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len 202752 '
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
                f"--speculative-config '{mtp_cfg}' "
                f"--kv-transfer-config '{p_kv}' "
                f'> {pdir}/prefill_dp{r}_pp{node_rank}.log 2>&1 < /dev/null &)'
            )
            ssh(h, p_cmd)
        time.sleep(0.8)
    log(f'[{name}] Launched 4xDP Standalone Free P (0-token import source) on {host_a} + {host_b}')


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
    ap.add_argument('--run-root', default=RUN_ROOT)
    ap.add_argument('--dataset-dir', default=DATASET_DIR)
    ap.add_argument('--max-context-length', type=int, default=196000)
    ap.add_argument('--parallel', type=int, default=80)
    ap.add_argument('--duration', type=int, default=900)
    ap.add_argument('--grace', type=float, default=300.0)
    ap.add_argument('--ratio', type=float, default=0.12)
    ap.add_argument('--p-util', type=float, default=0.94)
    ap.add_argument('--d-util', type=float, default=0.93)
    ap.add_argument('--d-watermark', type=float, default=0.02)
    ap.add_argument('--p-chunk', type=int, default=2048)
    ap.add_argument('--pp-partition', default='40,38')
    ap.add_argument('--pool-gb', type=int, default=600)
    ap.add_argument('--lease-ttl', type=int, default=60000)
    ap.add_argument('--persistent-ctas', type=int, default=4)
    ap.add_argument('--front-port', type=int, default=8196)
    ap.add_argument('--lend-frac', type=float, default=0.80)
    ap.add_argument('--slack-frac', type=float, default=0.02)
    ap.add_argument('--ws-per-tok', type=float, default=0.5)
    ap.add_argument('--leash-policy', choices=('lwg', 'ftg'), default='ftg')
    ap.add_argument('--leash-theta', type=float, default=10.0)
    ap.add_argument('--gate-only', action='store_true')
    ap.add_argument('--reuse-servers', action='store_true')
    ap.add_argument('--leave-servers-up', action='store_true')
    ap.add_argument('--keep-mooncake', action='store_true')
    args = ap.parse_args()

    pairs = DEFAULT_PAIRS
    helper = DEFAULT_HELPER
    all_hosts = [h for _, a, b in (*pairs, helper) for h in (a, b)]
    master_host = pairs[0][1]

    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))

    run = Path(args.run_root) / args.tag
    run.mkdir(parents=True, exist_ok=True)
    status = {
        'tag': args.tag,
        'topology': '3p2d',
        'model': SERVED_MODEL,
        'parallel': args.parallel,
        'duration': args.duration,
        'grace': args.grace,
        'ratio': args.ratio,
        'lend_frac': args.lend_frac,
        'leash_policy': args.leash_policy,
        'leash_theta': args.leash_theta,
        'start_wall': time.time(),
        'status': 'starting',
    }
    def save_status() -> None:
        (run / 'status.json').write_text(json.dumps(status, indent=2))
    save_status()

    front = None
    client = None
    try:
        if not args.reuse_servers:
            log(f'Cleaning up all 6 hosts (safe GPU-only cleanup, keep_mooncake={args.keep_mooncake})...')
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_hosts)) as ex:
                list(ex.map(lambda h: safe_cleanup_host(h, keep_mooncake=args.keep_mooncake), all_hosts))
            log('Starting 4 isolated MPS daemons on lender pair hosts...')
            lender_hosts = [h for _, a, b in pairs for h in (a, b)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(lender_hosts)) as ex:
                list(ex.map(start_mps_host, lender_hosts))
            if not (args.keep_mooncake and port_open(master_host, SHARED_MASTER_PORT)):
                start_shared_master(master_host, str(run), args.lease_ttl)
                log(f'Starting 6x{args.pool_gb}GB RDMA MooncakeStore pools...')
                with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                    futs = [
                        ex.submit(write_mooncake_configs, name, a, b, master_host, str(run), args.pool_gb)
                        for name, a, b in (*pairs, helper)
                    ]
                    for f in futs:
                        f.result()
            log('Launching 2 Unified Lender Pairs + 1 Standalone Free P (40 GPUs)...')
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                futs = [
                    ex.submit(launch_lender_pair, name, a, b, all_hosts, str(run), args)
                    for name, a, b in pairs
                ]
                futs.append(
                    ex.submit(launch_standalone_free_p, helper[0], helper[1], helper[2], all_hosts, str(run), args)
                )
                for f in futs:
                    f.result()

        endpoints = []
        for name, a, _ in pairs:
            endpoints.append((f'{name}_d', f'http://{a}:8200/health'))
            for r in range(4):
                endpoints.append((f'{name}_p{r}', f'http://{a}:{8100 + r}/health'))
        for r in range(4):
            endpoints.append((f'{helper[0]}_free{r}', f'http://{helper[1]}:{8100 + r}/health'))

        log(f'Waiting for {len(endpoints)} endpoints to become healthy...')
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
        log(f'All {len(endpoints)} endpoints HEALTHY!')

        # Ensure no stale ukv_pair_proxy_leash.py is holding our front_port
        subprocess.run(
            f"ps -eo pid=,args= | awk '{{pid=$1; $1=\"\"; a=$0; if (a ~ /ukv_pair_proxy_leash[.]py/ && a ~ /--port {args.front_port}/) print pid}}' | xargs -r kill -9 2>/dev/null || true",
            shell=True,
        )
        time.sleep(1)
        # Launch LEASH front proxy
        p_hosts = [a for _, a, _ in pairs for _ in range(4)]
        p_ports = [str(8100 + r) for _ in pairs for r in range(4)]
        d_hosts = [a for _, a, _ in pairs]
        d_ports = ['8200' for _ in pairs]
        h_hosts = [helper[1] for _ in range(4)]
        h_ports = [str(8100 + r) for r in range(4)]
        front_cmd = [
            VLLM_PY, f'{SCRIPTS}/ukv_pair_proxy_leash.py',
            '--host', '0.0.0.0', '--port', str(args.front_port),
            '--prefiller-hosts', *p_hosts,
            '--prefiller-ports', *p_ports,
            '--decoder-hosts', *d_hosts,
            '--decoder-ports', *d_ports,
            '--helper-prefiller-hosts', *h_hosts,
            '--helper-prefiller-ports', *h_ports,
            '--helper-mode', 'import',
            '--prefillers-per-decoder', '4',
            '--pair-decode',
            '--leash-policy', args.leash_policy,
            '--leash-theta', str(args.leash_theta),
            '--leash-lend-frac', str(args.lend_frac),
            '--leash-slack-frac', str(args.slack_frac),
            '--leash-ws-per-tok', str(args.ws_per_tok),
            '--leash-step-budget', str(args.p_chunk),
            '--leash-cold-frac', str(round(1.0 - args.ratio, 4)),
            '--metrics-poll-interval', '0.5',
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

        # Pre-warm all 8 direct (P_lender -> D) AND sample (Free P -> Lender P -> D) 0-token OOB imports!
        def _send_test(route_hdr: str, prompt_text: str, max_toks: int = 128) -> tuple[str, float]:
            t0 = time.monotonic()
            out = json.loads(post(
                f'http://127.0.0.1:{args.front_port}/v1/chat/completions',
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

        if not args.reuse_servers:
            log('Pre-warming 8 direct Lender P -> D routes...')
            for pair_idx in range(len(pairs)):
                for r in range(4):
                    p_idx = pair_idx * 4 + r
                    txt, dt = _send_test(f'{p_idx},{pair_idx}', 'Compute 19 * 27. Reply with just the number.')
                    ok = '513' in txt
                    log(f'  direct P{p_idx} -> D{pair_idx}: ok={ok} ({dt:.2f}s)')
                    if not ok:
                        raise RuntimeError(f'Direct warmup failed on P{p_idx}: {txt!r}')

            log('Pre-warming & verifying 0-token OOB RDMA import routes (Free h0..h3 -> Lender P0..P7 -> D0..D1)...')
            for h_idx in range(4):
                for pair_idx in range(len(pairs)):
                    p_idx = pair_idx * 4 + h_idx
                    txt, dt = _send_test(f'h{h_idx}:{p_idx},{pair_idx}', 'Compute 19 * 27. Reply with just the number.')
                    ok = '513' in txt
                    log(f'  import h{h_idx} -> P{p_idx} -> D{pair_idx}: ok={ok} ({dt:.2f}s)')
                    if not ok:
                        raise RuntimeError(f'Import warmup failed on h{h_idx}->P{p_idx}: {txt!r}')
        else:
            log('Reusing warm 40-GPU 3P2D servers (skipping redundant pre-warm)!')

        if args.gate_only:
            # Verify long-context (20K tokens) COLD needle-in-a-haystack accuracy & OOB import!
            _nlines = [f'Record #{i:04d}: Server node-{i%37:02d} in datacenter dc-{i%7} recorded throughput {1000 + (i*17)%900} req/s and latency {12 + (i*13)%40} ms on shard {i%19}.' for i in range(600)]
            _nlines[250] = 'Record #0250: CRITICAL SECRET PASSCODE IS OMEGA-7391-DELTA.'
            long_ctx = '\n'.join(_nlines) + '\n\nQuestion: What is the CRITICAL SECRET PASSCODE in Record #0250? Reply with ONLY the exact passcode.'
            _nonce = int(time.time())
            txt_dir, dt_dir = _send_test('0,0', f'COLD-DIR-{_nonce}\n' + long_ctx, max_toks=64)
            txt_imp, dt_imp = _send_test('h0:1,0', f'COLD-IMP-{_nonce}\n' + long_ctx, max_toks=64)
            ok_dir = 'OMEGA-7391-DELTA' in txt_dir
            ok_imp = 'OMEGA-7391-DELTA' in txt_imp
            log(f'GATE 20K COLD direct: ok={ok_dir} ({dt_dir:.2f}s) {txt_dir[:60]!r} | 20K COLD OOB import: ok={ok_imp} ({dt_imp:.2f}s) {txt_imp[:60]!r}')
            time.sleep(5)
            viols = 0
            for name, a, _ in pairs:
                for r in range(4):
                    pm = parse_metrics_snapshot(f'http://{a}:{8100 + r}')
                    viols += int(pm.get('vllm:ukv_leash_violations_total', 0))
                    log(
                        f'  drain {name}_p{r}: kv={pm.get("vllm:kv_cache_usage_perc", 0):.3f} '
                        f'L={pm.get("vllm:ukv_leash_l_committed_blocks", 0):.0f}/'
                        f'{pm.get("vllm:ukv_leash_lend_cap_blocks", 0):.0f} '
                        f'R={pm.get("vllm:ukv_leash_r_local_blocks", 0):.0f}/'
                        f'{pm.get("vllm:ukv_leash_local_cap_blocks", 0):.0f} '
                        f'viol={pm.get("vllm:ukv_leash_violations_total", 0):.0f}'
                    )
            if not (ok_dir and ok_imp and viols == 0):
                raise RuntimeError(f'GATE FAILED: ok_dir={ok_dir}, ok_imp={ok_imp}, viols={viols}')
            status['status'] = 'gate_passed'
            save_status()
            log('STEP 2 GATE PASSED 100%!')
            return

        if (run / 'requests.jsonl').exists():
            (run / 'requests.jsonl').rename(run / 'requests_check.jsonl')

        # Launch AIPerf AgentX MVP benchmark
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
                l_pcts = []
                r_pcts = []
                for name, a, _ in pairs:
                    dm = parse_metrics_snapshot(f'http://{a}:8200')
                    snap['d'][name] = dm
                    tot_gen += dm.get('vllm:generation_tokens_total', 0.0)
                    tot_d_run += dm.get('vllm:num_requests_running', 0.0)
                    tot_d_wait += dm.get('vllm:num_requests_waiting', 0.0)
                    pm_list = []
                    pk = []
                    # Read exact EngineCore LEASH ledger snapshots via single ssh/local call
                    try:
                        if a == '28.12.128.166':
                            ledger_raw = [
                                json.loads(Path(f'/tmp/ukv_leash_dp{r}.json').read_text())
                                if Path(f'/tmp/ukv_leash_dp{r}.json').exists() else {}
                                for r in range(4)
                            ]
                        else:
                            out_j = ssh(
                                a,
                                'python3 -c "import json,pathlib; print(json.dumps([json.loads(pathlib.Path(f\'/tmp/ukv_leash_dp{r}.json\').read_text()) if pathlib.Path(f\'/tmp/ukv_leash_dp{r}.json\').exists() else {} for r in range(4)]))"',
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
                        tot_b = max(1.0, float(lr.get('C', 61500)))
                        l_pcts.append(float(lr.get('l_committed', 0)) / tot_b)
                        r_pcts.append(float(lr.get('r_local', 0)) / tot_b)
                    snap['p'][name] = pk
                    snap['p_metrics'][name] = pm_list
                for r in range(4):
                    snap['h_metrics'].append(parse_metrics_snapshot(f'http://{helper[1]}:{8100 + r}'))
                try:
                    with OPENER.open(f'http://127.0.0.1:{args.front_port}/healthcheck', timeout=2.0) as resp:
                        snap['proxy'] = json.loads(resp.read().decode())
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
                metrics_fp.write(json.dumps(snap) + '\n')
                if tick % 3 == 0:
                    log(
                        f'  t={snap["t"]:5.0f}s gen={inst_tps:6.1f} tok/s D_run={tot_d_run:4.1f} '
                        f'L_mean={100*sum(l_pcts)/max(1,len(l_pcts)):4.1f}% '
                        f'R_mean={100*sum(r_pcts)/max(1,len(r_pcts)):4.1f}% '
                        f'redir={tot_redirs} viol={tot_viols}'
                    )
            rc = client.wait()
        metrics_fp.close()
        status['client_rc'] = rc
        status['end_wall'] = time.time()
        status['status'] = 'done' if rc == 0 else f'failed_rc_{rc}'
        save_status()
        log(f'Benchmark finished with rc={rc} in {status["end_wall"] - status["client_start_wall"]:.0f}s')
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
            log(f'Tearing down 40-GPU 3P2D servers (safe cleanup, keep_mooncake={args.keep_mooncake})...')
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_hosts)) as ex:
                list(ex.map(lambda h: safe_cleanup_host(h, keep_mooncake=args.keep_mooncake), all_hosts))


if __name__ == '__main__':
    main()
