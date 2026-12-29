#!/usr/bin/env python3
"""Fixed-BS 1P1D Decode DP-Attention ITL & Throughput Curve Benchmark (DeepSeek-V3.2 & GLM-5.1).

Strictly mirrors the TP-attention fixed-BS curves (72,000-token unique cold prompts,
No-MTP, humming 0.1.18, fp8_ds_mla, D --watermark 0.05, ignore_eos=True, 5s stabilize
+ 20s clean measurement window), changing ONLY Decode attention from TP to DP (+EP):
  - ukv_dp4:      P = PP2x(DP4+EP4) GPUs 0..3 -> D = PP2x(DP4+EP4) GPUs 4..7 (r=0.20, u_d=0.90, 1:1 TMA CTA=4)
  - base3_dp4:    P = PP2x(DP4+EP4) GPUs 0..3 -> D = PP2x(DP4+EP4) GPUs 4..7 (UNIFIED_KV=0, u=0.90, nostore D)
  - hisparse_dp8: P = PP1x(DP8+EP8) host_a    -> D = PP1x(DP8+EP8) host_b    (u=0.93, HiSparse 64G/rank = 512G host)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

AGX = '/dockerdata/ukv3m/agentx_repro'
SCRIPTS3M = f'{AGX}/scripts3m'
SCRIPTS12N = f'{AGX}/scripts12n'
VLLM_PY = '/dockerdata/ukv3m/venv_hk0118/bin/python'
HS_PY = '/dockerdata/.vllm_hisparse/bin/python'
UKV_TREE = f'{AGX}/diag_smcut:{AGX}/trees/kc1_glm_p16_dp4:{AGX}/trees/kc1_glm_p16_dp4_ext'
BASE3_TREE = f'{AGX}/trees/kc1_glm_p16_dp4:{AGX}/trees/kc1_glm_p16_dp4_ext'
HS_TREE = f'{AGX}/trees/hisparse_pp_pull'
HSRT = '/dockerdata/hisparse_run'

MODELS = {
    'dsv32': {
        'path': '/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V3.2/snapshots/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6',
        'served': 'deepseek-v3.2',
        'max_len': 163840,
        'pp_partition': '31,30',
        'extra_flags': '--reasoning-parser deepseek_v3 --tokenizer-mode deepseek_v32',
    },
    'glm51': {
        'path': '/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db',
        'served': 'glm-5.1',
        'max_len': 202752,
        'pp_partition': '40,38',
        'extra_flags': '--reasoning-parser glm45',
    },
}

SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR',
    '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
COLORS = ['红色', '橙色', '黄色', '绿色', '青色', '蓝色', '紫色', '黑色', '白色', '灰色']
DEVS_8NIC = (
    'mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,'
    'mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8'
)
UCX_8NIC = (
    'mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,'
    'mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1'
)


def log(tag: str, msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} [{tag}] {msg}', flush=True)


def ssh(host: str, cmd: str, timeout: float = 180.0) -> str:
    res = subprocess.run(
        SSH + [f'root@{host}', cmd], capture_output=True, text=True, timeout=timeout
    )
    return res.stdout


def http_req(
    url: str,
    body: dict | None = None,
    headers: dict | None = None,
    timeout: float = 900.0,
) -> str:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={'Content-Type': 'application/json', **(headers or {})},
        method='POST' if body is not None else 'GET',
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def port_open(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=2).close()
        return True
    except OSError:
        return False


def wait_http_health(url: str, timeout_s: float = 2400.0, tag: str = '') -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            http_req(f'{url}/health', timeout=5.0)
            return
        except Exception:
            time.sleep(5)
    raise TimeoutError(f'[{tag}] Timed out waiting for {url}/health')


def cleanup_hosts(host_a: str, host_b: str) -> None:
    cmd = (
        '/tmp/killvllm.sh >/dev/null 2>&1 || true; '
        'ps -eo pid=,args= | awk -v me=$$ -v ha="' + host_a + '" -v hb="' + host_b + '" '
        '\'{pid=$1; $1=""; a=$0; '
        'if (pid != me && (a ~ /mooncake_client|mooncake_master|nvidia-cuda-mps|unified_kv_mps_worker/ '
        '|| ((a ~ /ukv_pair_proxy|mc_proxy/) && (index(a, ha) > 0 || index(a, hb) > 0)))) print pid}\' '
        '| xargs -r kill -9 2>/dev/null || true; '
        'rm -rf /tmp/ukv-mps /tmp/ukv-mps-dp* /tmp/ukv_nvls_* /dev/shm/ukv_* /dev/shm/hisparse_* 2>/dev/null || true'
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(lambda h: ssh(h, cmd, timeout=90), (host_a, host_b)))
    time.sleep(3)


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


def start_mooncake_store(
    host_a: str,
    host_b: str,
    py_bin: str,
    remote_log_dir: str,
    cfg_path: str,
    rpc_port: int = 50051,
    pool_gb: int = 384,
    tag: str = '',
    limit_client_mr: bool = True,
) -> None:
    mc_dir = ssh(
        host_a,
        f'{py_bin} -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))"',
    ).strip()
    if not mc_dir:
        raise RuntimeError(f'Cannot locate mooncake dir on {host_a} with {py_bin}')
    for h in (host_a, host_b):
        cfg = json.dumps({
            'mode': 'standalone-store',
            'metadata_server': 'P2PHANDSHAKE',
            'master_server_address': f'{host_a}:{rpc_port}',
            'local_hostname': h,
            'global_segment_size': 0,
            'local_buffer_size': '2GB',
            'protocol': 'rdma',
            'device_name': DEVS_8NIC,
            'enable_offload': False,
        }, indent=2)
        ssh(h, f"mkdir -p {remote_log_dir}/store && cat > {cfg_path} <<'EOF'\n{cfg}\nEOF")

    ssh(
        host_a,
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; '
        f'(setsid nohup {mc_dir}/mooncake_master --rpc_address {host_a} --rpc_port {rpc_port} '
        f'--default_kv_lease_ttl 60000 '
        f'> {remote_log_dir}/store/mc_master.log 2>&1 < /dev/null &); sleep 1',
    )
    for _ in range(60):
        if port_open(host_a, rpc_port):
            break
        time.sleep(1)
    else:
        raise RuntimeError(f'mooncake_master did not start on {host_a}:{rpc_port}')

    mr_env = 'export MC_MAX_MR_SIZE=1073741824; ' if limit_client_mr else 'unset MC_MAX_MR_SIZE; '
    ssh(
        host_a,
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; {mr_env}'
        f'(setsid nohup {mc_dir}/mooncake_client '
        f'--host {host_a} --port 50052 --master_server_address {host_a}:{rpc_port} '
        f'--metadata_server P2PHANDSHAKE --protocol rdma '
        f'--device_names {DEVS_8NIC} --global_segment_size "{pool_gb} GB" '
        f'> {remote_log_dir}/store/mc_client.log 2>&1 < /dev/null &); sleep 1',
    )
    for _ in range(600):
        if port_open(host_a, 50052):
            log(tag, f'MooncakeStore ({pool_gb}GB) READY on {host_a}:50052')
            time.sleep(3)
            return
        time.sleep(1)
    raise RuntimeError(f'mooncake_client did not start on {host_a}:50052')


def launch_ukv_dp4(
    host_a: str,
    host_b: str,
    remote_log_dir: str,
    tag: str,
    mcfg: dict,
    ratio: float = 0.20,
    p_util: float = 0.94,
    d_util: float = 0.90,
    persistent_ctas: int = 4,
    d_watermark: float = 0.05,
) -> tuple[list[str], list[str]]:
    """UKV with P = PP2x(DP4+EP4) on GPUs 0..3 and D = PP2x(DP4+EP4) on GPUs 4..7 (1:1 peer-fetch)."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(start_mps_host, (host_a, host_b)))
    start_mooncake_store(
        host_a, host_b, VLLM_PY, remote_log_dir, '/tmp/mooncake_dp4.json',
        rpc_port=50061, pool_gb=384, tag=tag, limit_client_mr=True,
    )

    p_reserved_sms = max(4, persistent_ctas)
    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_KV_CACHE_LAYOUT VLLM_PREFIX_CACHE_RETENTION_INTERVAL; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{UKV_TREE}"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        f'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 '
        f'VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 '
        f'VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'VLLM_PP_LAYER_PARTITION={mcfg["pp_partition"]} VLLM_PP_ASYNC_METADATA=1 '
        f'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 '
        f'NIXL_BACKEND=UCX UCX_NET_DEVICES=bond1 '
        f'UNIFIED_KV=1 UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16 UNIFIED_KV_RESIDENT_PAGE_RATIO={ratio} '
        f'UNIFIED_KV_WARM_POLICY=score_topk UNIFIED_KV_WARM_PAGE_BUDGET=0 UNIFIED_KV_REQUIRE_HANDOFF=1 '
        f'UNIFIED_KV_CONSERVE_POOL=1 UNIFIED_KV_PEER_FETCH=1 UNIFIED_KV_PEER_FETCH_ROW_ENGINE=auto '
        f'UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=1 '
        f'UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK=1 UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1 '
        f'UNIFIED_KV_STORE_SKIP_LOADED_PREFIX=1 UNIFIED_KV_FIT_CHUNKS_TO_KV=1 '
        f'UNIFIED_KV_PERSISTENT_CTAS={persistent_ctas} UNIFIED_KV_ROW_METADATA_MAX_BYTES=125829120 '
        f'UNIFIED_KV_NVLS_MULTICAST=0 '
        f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False; '
    )

    p_urls, d_urls = [], []
    # Launch 4 P DP replicas on GPUs 0..3
    for r in range(4):
        port = 8100 + r
        side_port = 5559 + r
        ctrl_port = 29650 + r * 4
        cmd_port = 29651 + r * 4
        lookup_port = 11 + r
        p_urls.append(f'http://{host_a}:{port}')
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
            p_cmd = (
                f'mkdir -p {remote_log_dir} && {common_env}'
                f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
                f'VLLM_NIXL_SIDE_CHANNEL_PORT={side_port} '
                f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_dp4.json MC_MAX_MR_SIZE=1073741824 '
                f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS={p_reserved_sms} '
                f'SMCUT_RESERVE={p_reserved_sms} SMCUT_CUBLAS_FACTOR=1 '
                f'VLLM_DP_MASTER_IP="{host_a}" VLLM_DP_MASTER_PORT=29560 '
                f'VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
                f'UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=1 UNIFIED_KV_STORE_EXPORT=1 '
                f'UNIFIED_KV_PRODUCER_C4A_PERMUTE=1 UNIFIED_KV_C4A_PERMUTE_KEYS=evict '
                f'UNIFIED_KV_CTRL_CHANNEL=1 UNIFIED_KV_CTRL_PORT={ctrl_port} UNIFIED_KV_CMD_PORT={cmd_port} '
                f'UNIFIED_KV_ASYNC_STEP_REPORT=1 VLLM_ENGINE_SCHEDULE_AHEAD=0 '
                f'VLLM_PP_EXTRA_INFLIGHT_BATCHES=0 '
                f'UNIFIED_KV_DRAIN_BEFORE_SCHEDULE=0 '
                f'UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=4 UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE=1 '
                f'UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS=1024 UNIFIED_KV_LATE_RECV_POLL=1 '
                f'UNIFIED_KV_STORE_LOOKUP_PREFETCH=1 VLLM_MOONCAKE_LOAD_RECV_THREADS=4 '
                f'UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees,swap_block_keys,evict_c4a_keys '
                f'UNIFIED_KV_PRODUCER_SJF=1 UNIFIED_KV_PRODUCER_SJF_AGING_TOK_S=4096.0 '
                f'VLLM_DP_PP_SYNC_BATCH_QUEUE=1 VLLM_PP_MAX_PENDING_SENDS=2 '
                f'SPARSE_ATTN_INDEXER_DECODE_GRAPH=0; '
                f'export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp{r}/pipe '
                f'CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp{r}/log; '
                f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{mcfg["path"]}" '
                f'--served-model-name {mcfg["served"]} --trust-remote-code {mcfg["extra_flags"]} '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len {mcfg["max_len"]} '
                f'--max-num-batched-tokens 4096 --enable-chunked-prefill '
                f'--enable-prefix-caching --gpu-memory-utilization {p_util} --max-num-seqs 128 '
                f'--enforce-eager --no-async-scheduling --seed 42 --no-enable-log-requests '
                f'--host 0.0.0.0 {node_flags} '
                f'--pipeline-parallel-size 2 --tensor-parallel-size 1 '
                f'--data-parallel-size 4 --data-parallel-size-local 1 --data-parallel-rank {r} '
                f'--data-parallel-address {host_a} --data-parallel-rpc-port 29550 '
                f'--enable-expert-parallel --moe-backend humming '
                f'--distributed-executor-backend mp '
                f'--nnodes 8 --node-rank {global_node_rank} '
                f'--master-addr {host_a} --master-port 29510 '
                f'--device-ids {r} '
                f'--kv-transfer-config \'{p_kv}\' '
                f'> {remote_log_dir}/prefill_dp{r}_pp{node_rank}.log 2>&1 < /dev/null &)'
            )
            ssh(h, p_cmd)
        time.sleep(0.5)

    # Launch 4 D DP replicas on GPUs 4..7 (PP2 x TP1 + EP4)
    cg_sizes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 24, 28, 32, 40, 48, 64]
    d_comp = json.dumps({
        'cudagraph_mode': 'FULL_AND_PIECEWISE',
        'cudagraph_capture_sizes': cg_sizes,
        'max_cudagraph_capture_size': 64,
    }, separators=(',', ':'))
    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"num_threads":0,"enable_prog_thread":false}}'
    for r in range(4):
        port = 8200 + r
        side_port = 5659 + r
        d_urls.append(f'http://{host_a}:{port}')
        for node_rank, h in ((0, host_a), (1, host_b)):
            global_node_rank = r * 2 + node_rank
            node_flags = f'--port {port}' if node_rank == 0 else '--headless'
            d_cmd = (
                f'mkdir -p {remote_log_dir} && {common_env}'
                f'unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; '
                f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
                f'VLLM_NIXL_SIDE_CHANNEL_PORT={side_port} '
                f'VLLM_DP_MASTER_IP="{host_a}" VLLM_DP_MASTER_PORT=29760 '
                f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS=1 SMCUT_RESERVE=0 '
                f'UNIFIED_KV_ROLE=consumer UNIFIED_KV_PAGE_PLACEMENT=worker '
                f'UNIFIED_KV_PRODUCER_APC=0 UNIFIED_KV_PREFIX_CACHE_RATIO=0 '
                f'UNIFIED_KV_CTRL_CHANNEL=0 UNIFIED_KV_CTRL_PORT=0 UNIFIED_KV_CMD_PORT=0 '
                f'UNIFIED_KV_POLL_NOTIFS_WHILE_BUSY=0 UNIFIED_KV_ASYNC_STEP_REPORT=0 VLLM_ENGINE_SCHEDULE_AHEAD=0 '
                f'VLLM_PP_EXTRA_INFLIGHT_BATCHES=0 VLLM_DP_PP_SYNC_BATCH_QUEUE=1 VLLM_PP_MAX_PENDING_SENDS=2 '
                f'VLLM_V1_PP_DECODE_CADENCE=1 VLLM_LAYOUT_GRAPH_MAX_LAYOUTS=24 '
                f'UNIFIED_KV_STAGING_ADDRESSING=token UNIFIED_KV_EVICTION_POLICY=hot '
                f'UNIFIED_KV_TOKEN_BUFFER_SLOTS=1024 '
                f'UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1 UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT=0 '
                f'UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=42 '
                f'UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=192 UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=7680 '
                f'UNIFIED_KV_STAGING_MAX_DECODE_ROWS=48 UNIFIED_KV_STAGING_PARTITIONS=12 '
                f'UNIFIED_KV_FULL_CUDAGRAPH_DECODE=1 UNIFIED_KV_MLA_GRAPH_FRONT=1 '
                f'UNIFIED_KV_TOKEN_FUSED_PUBLISH=1 UNIFIED_KV_NIXL_COALESCE_REGIONS=1 '
                f'VLLM_NIXL_ENABLE_PROG_THREAD=0 '
                f'UNIFIED_KV_NIXL_BG_PULL_THREAD=1 UNIFIED_KV_WARM_WHOLE_FRAME_GROUPS=0 '
                f'UNIFIED_KV_WARM_FRAME_CHUNK=256 UNIFIED_KV_WARM_READ_CHUNK=2048 '
                f'UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES=2 '
                f'UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=1 UNIFIED_KV_NIXL_BG_BUILD_DESCS=1 '
                f'UNIFIED_KV_MAX_NEW_REQS_PER_DECODE_STEP=2 UNIFIED_KV_NIXL_NONBLOCK_NOTIF_POLL=1 '
                f'UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=1 UNIFIED_KV_PP_STACKED_BLOCK_TABLE_SHADOW=1 '
                f'UNIFIED_KV_TOKEN_ROWS_MULTI_CTA=1; '
                f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{mcfg["path"]}" '
                f'--served-model-name {mcfg["served"]} --trust-remote-code {mcfg["extra_flags"]} '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len {mcfg["max_len"]} '
                f'--max-num-batched-tokens 2048 --enable-chunked-prefill '
                f'--no-enable-prefix-caching --gpu-memory-utilization {d_util} '
                f'--max-num-seqs 128 --watermark {d_watermark} --no-async-scheduling '
                f'--seed 42 --no-enable-log-requests --host 0.0.0.0 {node_flags} '
                f'--pipeline-parallel-size 2 --tensor-parallel-size 1 '
                f'--data-parallel-size 4 --data-parallel-size-local 1 --data-parallel-rank {r} '
                f'--data-parallel-address {host_a} --data-parallel-rpc-port 29750 '
                f'--enable-expert-parallel --moe-backend humming '
                f'--distributed-executor-backend mp '
                f'--nnodes 8 --node-rank {global_node_rank} '
                f'--master-addr {host_a} --master-port 29710 '
                f'--device-ids {4 + r} '
                f'--compilation-config \'{d_comp}\' '
                f'--kv-transfer-config \'{d_kv}\' '
                f'> {remote_log_dir}/decode_dp{r}_pp{node_rank}.log 2>&1 < /dev/null &)'
            )
            ssh(h, d_cmd)
        time.sleep(0.5)

    return p_urls, d_urls


def launch_base3_dp4(
    host_a: str,
    host_b: str,
    remote_log_dir: str,
    tag: str,
    mcfg: dict,
    u: float = 0.90,
) -> tuple[list[str], list[str]]:
    """Base3 (UNIFIED_KV=0) with P = PP2x(DP4+EP4) GPUs 0..3 and D = PP2x(DP4+EP4) GPUs 4..7."""
    start_mooncake_store(
        host_a, host_b, VLLM_PY, remote_log_dir, '/tmp/mooncake_12n.json',
        rpc_port=50051, pool_gb=384, tag=tag, limit_client_mr=True,
    )
    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_PREFIX_CACHE_RETENTION_INTERVAL '
        f'CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{BASE3_TREE}"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        f'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 '
        f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824 '
        f'VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax '
        f'VLLM_PP_LAYER_PARTITION={mcfg["pp_partition"]} VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 '
        f'UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 '
        f'VLLM_PP_MAX_PENDING_SENDS=2 VLLM_PP_EXTRA_INFLIGHT_BATCHES=0 '
        f'NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all '
        f'UCX_NET_DEVICES={UCX_8NIC}; '
    )
    p_kv = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":'
        '{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},'
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'
    )
    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
    d_comp = json.dumps({
        'cudagraph_mode': 'FULL_AND_PIECEWISE',
        'cudagraph_capture_sizes': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 24, 28, 32, 40, 48, 64],
        'max_cudagraph_capture_size': 64,
    }, separators=(',', ':'))

    p_urls, d_urls = [], []
    for r in range(4):
        p_port = 8100 + r
        p_side = 5559 + r
        p_urls.append(f'http://{host_a}:{p_port}')
        for node_rank, h in ((0, host_a), (1, host_b)):
            global_node_rank = r * 2 + node_rank
            node_flags = f'--port {p_port}' if node_rank == 0 else '--headless'
            p_cmd = (
                f'mkdir -p {remote_log_dir} && {common_env}'
                f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
                f'VLLM_NIXL_SIDE_CHANNEL_PORT={p_side} '
                f'VLLM_DP_MASTER_IP="{host_a}" VLLM_DP_MASTER_PORT=29560 '
                f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_DP_PP_SYNC_BATCH_QUEUE=1; '
                f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{mcfg["path"]}" '
                f'--served-model-name {mcfg["served"]} --trust-remote-code {mcfg["extra_flags"]} '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len {mcfg["max_len"]} --enable-chunked-prefill '
                f'--pipeline-parallel-size 2 --tensor-parallel-size 1 '
                f'--data-parallel-size 4 --data-parallel-size-local 1 --data-parallel-rank {r} '
                f'--data-parallel-address {host_a} --data-parallel-rpc-port 29550 '
                f'--enable-expert-parallel --moe-backend humming '
                f'--distributed-executor-backend mp --nnodes 8 --node-rank {global_node_rank} '
                f'--master-addr {host_a} --master-port 29510 --device-ids {r} {node_flags} '
                f'--max-num-batched-tokens 4096 --enable-prefix-caching --gpu-memory-utilization {u} '
                f'--max-num-seqs 128 --enforce-eager --no-async-scheduling --seed 42 --no-enable-log-requests '
                f'--host 0.0.0.0 --kv-transfer-config \'{p_kv}\' '
                f'> {remote_log_dir}/prefill_dp{r}_pp{node_rank}.log 2>&1 < /dev/null &)'
            )
            ssh(h, p_cmd)
        time.sleep(0.5)

    for r in range(4):
        d_port = 8200 + r
        d_side = 5659 + r
        d_urls.append(f'http://{host_a}:{d_port}')
        for node_rank, h in ((0, host_a), (1, host_b)):
            global_node_rank = r * 2 + node_rank
            node_flags = f'--port {d_port}' if node_rank == 0 else '--headless'
            d_cmd = (
                f'mkdir -p {remote_log_dir} && {common_env}'
                f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
                f'VLLM_NIXL_SIDE_CHANNEL_PORT={d_side} '
                f'VLLM_DP_MASTER_IP="{host_a}" VLLM_DP_MASTER_PORT=29760 '
                f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_DP_PP_SYNC_BATCH_QUEUE=1 VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1; '
                f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{mcfg["path"]}" '
                f'--served-model-name {mcfg["served"]} --trust-remote-code {mcfg["extra_flags"]} '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len {mcfg["max_len"]} --enable-chunked-prefill '
                f'--pipeline-parallel-size 2 --tensor-parallel-size 1 '
                f'--data-parallel-size 4 --data-parallel-size-local 1 --data-parallel-rank {r} '
                f'--data-parallel-address {host_a} --data-parallel-rpc-port 29750 '
                f'--enable-expert-parallel --moe-backend humming '
                f'--distributed-executor-backend mp --nnodes 8 --node-rank {global_node_rank} '
                f'--master-addr {host_a} --master-port 29710 --device-ids {4 + r} {node_flags} '
                f'--enable-prefix-caching --max-num-batched-tokens 2048 --max-num-seqs 256 '
                f'--gpu-memory-utilization {u} --watermark 0.05 --no-async-scheduling '
                f'--seed 42 --no-enable-log-requests --host 0.0.0.0 '
                f'--compilation-config \'{d_comp}\' '
                f'--kv-transfer-config \'{d_kv}\' '
                f'> {remote_log_dir}/decode_dp{r}_pp{node_rank}.log 2>&1 < /dev/null &)'
            )
            ssh(h, d_cmd)
        time.sleep(0.5)

    return p_urls, d_urls


def launch_hisparse_dp8(
    host_a: str,
    host_b: str,
    remote_log_dir: str,
    tag: str,
    mcfg: dict,
    d_util: float = 0.93,
    host_pool_gib_per_dp: int = 64,
    p_port: int = 8100,
    mtp: int = 0,
    enable_hisparse: bool = True,
) -> tuple[list[str], list[str]]:
    """HiSparse (or pure-HBM Base DP8 when enable_hisparse=False) with P/D = PP1x(DP8+EP8)."""
    spec_flag = (
        f'--speculative-config \'{{"method":"mtp","num_speculative_tokens":{mtp},"draft_sample_method":"probabilistic"}}\' '
        if mtp > 0
        else ''
    )
    start_mooncake_store(
        host_a, host_b, HS_PY, remote_log_dir, '/tmp/mooncake_12n.json',
        rpc_port=50051, pool_gb=650, tag=tag, limit_client_mr=False,
    )
    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT '
        f'VLLM_PREFIX_CACHE_RETENTION_INTERVAL VLLM_PORT; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{HS_TREE}"; '
        f'export LD_LIBRARY_PATH="{HSRT}/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"; '
        f'export PATH="{HSRT}/gccshim:$PATH"; '
        f'export DG_JIT_CACHE_DIR="{HSRT}/dg_cache" DG_CACHE_DIR="{HSRT}/dg_cache"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 '
        f'VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 '
        f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824 '
        f'VLLM_USE_V2_MODEL_RUNNER=1 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all '
        f'UCX_NET_DEVICES={UCX_8NIC}; '
    )
    p_kv = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":'
        '{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},'
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'
    )
    p_attn_cfg = '{"sparse_mla_prefill_workspace_factor":2}'
    p_cmd = (
        f'mkdir -p {remote_log_dir} && {common_env}'
        f'export VLLM_HOST_IP="{host_a}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
        f'VLLM_NIXL_SIDE_CHANNEL_PORT=5559 VLLM_KV_CACHE_LAYOUT=BLHNC '
        f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_DP_PP_SYNC_BATCH_QUEUE=1; '
        f'(setsid nohup {HS_PY} -m vllm.entrypoints.cli.main serve "{mcfg["path"]}" '
        f'--served-model-name {mcfg["served"]} --trust-remote-code {mcfg["extra_flags"]} '
        f'--kv-cache-dtype fp8_ds_mla --max-model-len {mcfg["max_len"]} --enable-chunked-prefill '
        f'{spec_flag}'
        f'--tensor-parallel-size 1 --data-parallel-size 8 --data-parallel-size-local 8 '
        f'--api-server-count 1 --enable-expert-parallel --no-async-scheduling '
        f'--seed 42 --no-enable-log-requests --host 0.0.0.0 --port {p_port} '
        f'--max-num-batched-tokens 4096 --enable-prefix-caching --gpu-memory-utilization 0.95 '
        f'--max-num-seqs 128 --enforce-eager --moe-backend humming '
        f'--attention-config \'{p_attn_cfg}\' '
        f'--kv-transfer-config \'{p_kv}\' '
        f'> {remote_log_dir}/prefill.log 2>&1 < /dev/null &)'
    )
    ssh(host_a, p_cmd)

    if enable_hisparse:
        d_kv = json.dumps({
            'kv_connector': 'MultiConnector',
            'kv_role': 'kv_consumer',
            'kv_connector_extra_config': {
                'connectors': [
                    {'kv_connector': 'NixlConnector', 'kv_role': 'kv_consumer'},
                    {
                        'kv_connector': 'HiSparseConnector',
                        'kv_role': 'kv_both',
                        'kv_connector_extra_config': {'host_pool_gib': host_pool_gib_per_dp},
                    },
                ],
            },
        }, separators=(',', ':'))
        d_layout_env = ''
        d_compact = 'timeout 30 sh -c "echo 1 > /proc/sys/vm/compact_memory" 2>/dev/null || true; '
    else:
        d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
        d_layout_env = 'VLLM_KV_CACHE_LAYOUT=BLHNC '
        d_compact = ''
    cg_sizes = (
        [2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 64, 96, 128]
        if mtp == 1
        else (
            [3, 6, 12, 18, 24, 36, 48, 64, 96, 128, 192]
            if mtp >= 2
            else [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 64]
        )
    )
    d_comp = json.dumps({
        'mode': 0,
        'cudagraph_mode': 'FULL_DECODE_ONLY',
        'cudagraph_capture_sizes': cg_sizes,
    }, separators=(',', ':'))
    d_cmd = (
        f'mkdir -p {remote_log_dir} && {d_compact}'
        f'{common_env}'
        f'export VLLM_HOST_IP="{host_b}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_b}" '
        f'VLLM_NIXL_SIDE_CHANNEL_PORT=5659 {d_layout_env}VLLM_HUMMING_MOE_GEMM_TYPE=indexed; '
        f'(setsid nohup {HS_PY} -m vllm.entrypoints.cli.main serve "{mcfg["path"]}" '
        f'--served-model-name {mcfg["served"]} --trust-remote-code {mcfg["extra_flags"]} '
        f'--kv-cache-dtype fp8_ds_mla --max-model-len {mcfg["max_len"]} --enable-chunked-prefill '
        f'{spec_flag}'
        f'--tensor-parallel-size 1 --data-parallel-size 8 --data-parallel-size-local 8 '
        f'--api-server-count 1 --enable-expert-parallel '
        f'--seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8200 '
        f'--enable-prefix-caching --max-num-batched-tokens 2048 --max-num-seqs 256 '
        f'--gpu-memory-utilization {d_util} --watermark 0.05 --moe-backend humming '
        f'--distributed-executor-backend mp --compilation-config \'{d_comp}\' '
        f'--kv-transfer-config \'{d_kv}\' '
        f'> {remote_log_dir}/decode.log 2>&1 < /dev/null &)'
    )
    ssh(host_b, d_cmd)
    return [f'http://{host_a}:{p_port}'], [f'http://{host_b}:8200']


def launch_hisparse_tp8(
    host_a: str,
    host_b: str,
    remote_log_dir: str,
    tag: str,
    mcfg: dict,
    d_util: float = 0.93,
    host_pool_gib: int = 256,
    p_port: int = 8100,
    mtp: int = 0,
) -> tuple[list[str], list[str]]:
    """HiSparse with P = PP2xTP4 (BLHNC) on host_a and D = PP1xTP8 on host_b (256G host)."""
    spec_flag = (
        f'--speculative-config \'{{"method":"mtp","num_speculative_tokens":{mtp},"draft_sample_method":"probabilistic"}}\' '
        if mtp > 0
        else ''
    )
    start_mooncake_store(
        host_a, host_b, HS_PY, remote_log_dir, '/tmp/mooncake_12n.json',
        rpc_port=50051, pool_gb=450, tag=tag, limit_client_mr=False,
    )
    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT '
        f'VLLM_PREFIX_CACHE_RETENTION_INTERVAL VLLM_PORT; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{HS_TREE}"; '
        f'export LD_LIBRARY_PATH="{HSRT}/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"; '
        f'export PATH="{HSRT}/gccshim:$PATH"; '
        f'export DG_JIT_CACHE_DIR="{HSRT}/dg_cache" DG_CACHE_DIR="{HSRT}/dg_cache"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 '
        f'VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 '
        f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824 '
        f'VLLM_USE_V2_MODEL_RUNNER=1 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_HUMMING_MOE_GEMM_TYPE=indexed '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all '
        f'UCX_NET_DEVICES={UCX_8NIC}; '
    )
    p_kv = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":'
        '{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},'
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'
    )
    p_cmd = (
        f'mkdir -p {remote_log_dir} && {common_env}'
        f'export VLLM_HOST_IP="{host_a}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
        f'VLLM_NIXL_SIDE_CHANNEL_PORT=5559 VLLM_PP_LAYER_PARTITION={mcfg["pp_partition"]} '
        f'VLLM_KV_CACHE_LAYOUT=BLHNC; '
        f'(setsid nohup {HS_PY} -m vllm.entrypoints.cli.main serve "{mcfg["path"]}" '
        f'--served-model-name {mcfg["served"]} --trust-remote-code {mcfg["extra_flags"]} '
        f'--kv-cache-dtype fp8_ds_mla --max-model-len {mcfg["max_len"]} --enable-chunked-prefill '
        f'{spec_flag}'
        f'--tensor-parallel-size 4 --pipeline-parallel-size 2 --distributed-executor-backend mp '
        f'--seed 42 --no-enable-log-requests --host 0.0.0.0 --port {p_port} '
        f'--max-num-batched-tokens 8192 --enable-prefix-caching --gpu-memory-utilization 0.90 '
        f'--max-num-seqs 128 --enforce-eager --moe-backend humming '
        f'--kv-transfer-config \'{p_kv}\' '
        f'> {remote_log_dir}/prefill.log 2>&1 < /dev/null &)'
    )
    ssh(host_a, p_cmd)

    d_kv = json.dumps({
        'kv_connector': 'MultiConnector',
        'kv_role': 'kv_consumer',
        'kv_connector_extra_config': {
            'connectors': [
                {'kv_connector': 'NixlConnector', 'kv_role': 'kv_consumer'},
                {
                    'kv_connector': 'HiSparseConnector',
                    'kv_role': 'kv_both',
                    'kv_connector_extra_config': {'host_pool_gib': host_pool_gib},
                },
            ],
        },
    }, separators=(',', ':'))
    cg_sizes = (
        [2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128]
        if mtp == 1
        else (
            [3, 12, 24, 48, 96, 192, 288, 384]
            if mtp >= 2
            else [1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40, 48, 64]
        )
    )
    d_comp = json.dumps({
        'mode': 0,
        'cudagraph_mode': 'FULL_DECODE_ONLY',
        'cudagraph_capture_sizes': cg_sizes,
    }, separators=(',', ':'))
    d_cmd = (
        f'mkdir -p {remote_log_dir} && timeout 30 sh -c "echo 1 > /proc/sys/vm/compact_memory" 2>/dev/null || true; '
        f'{common_env}'
        f'export VLLM_HOST_IP="{host_b}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_b}" '
        f'VLLM_NIXL_SIDE_CHANNEL_PORT=5659 VLLM_PORT=30000; '
        f'(setsid nohup {HS_PY} -m vllm.entrypoints.cli.main serve "{mcfg["path"]}" '
        f'--served-model-name {mcfg["served"]} --trust-remote-code {mcfg["extra_flags"]} '
        f'--kv-cache-dtype fp8_ds_mla --max-model-len {mcfg["max_len"]} --enable-chunked-prefill '
        f'{spec_flag}'
        f'--tensor-parallel-size 8 --seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8200 '
        f'--enable-prefix-caching --max-num-batched-tokens 2048 --max-num-seqs 256 '
        f'--gpu-memory-utilization {d_util} --watermark 0.05 --moe-backend humming '
        f'--distributed-executor-backend mp --compilation-config \'{d_comp}\' '
        f'--kv-transfer-config \'{d_kv}\' '
        f'> {remote_log_dir}/decode.log 2>&1 < /dev/null &)'
    )
    ssh(host_b, d_cmd)
    return [f'http://{host_a}:{p_port}'], [f'http://{host_b}:8200']


def launch_base3_dp8(
    host_a: str,
    host_b: str,
    remote_log_dir: str,
    tag: str,
    mcfg: dict,
    d_util: float = 0.90,
    p_port: int = 8100,
) -> tuple[list[str], list[str]]:
    """Base3 (UNIFIED_KV=0, PP1) with P = PP1x(DP8+EP8) on host_a and D = PP1x(DP8+EP8) on host_b."""
    start_mooncake_store(
        host_a, host_b, VLLM_PY, remote_log_dir, '/tmp/mooncake_12n.json',
        rpc_port=50051, pool_gb=650, tag=tag, limit_client_mr=False,
    )
    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_PREFIX_CACHE_RETENTION_INTERVAL '
        f'CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{BASE3_TREE}"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        f'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 '
        f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824 '
        f'VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax '
        f'VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
        f'VLLM_HUMMING_MOE_GEMM_TYPE=auto '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 '
        f'UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 '
        f'NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all '
        f'UCX_NET_DEVICES={UCX_8NIC}; '
    )
    p_kv = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":'
        '{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},'
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'
    )
    p_cmd = (
        f'mkdir -p {remote_log_dir} && {common_env}'
        f'export VLLM_HOST_IP="{host_a}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
        f'VLLM_NIXL_SIDE_CHANNEL_PORT=5559; '
        f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{mcfg["path"]}" '
        f'--served-model-name {mcfg["served"]} --trust-remote-code {mcfg["extra_flags"]} '
        f'--kv-cache-dtype fp8_ds_mla --max-model-len {mcfg["max_len"]} --enable-chunked-prefill '
        f'--tensor-parallel-size 1 --data-parallel-size 8 --data-parallel-size-local 8 '
        f'--api-server-count 1 --enable-expert-parallel --no-async-scheduling '
        f'--seed 42 --no-enable-log-requests --host 0.0.0.0 --port {p_port} '
        f'--max-num-batched-tokens 4096 --enable-prefix-caching --gpu-memory-utilization 0.94 '
        f'--max-num-seqs 128 --enforce-eager --moe-backend humming '
        f'--kv-transfer-config \'{p_kv}\' '
        f'> {remote_log_dir}/prefill.log 2>&1 < /dev/null &); sleep 1'
    )
    ssh(host_a, p_cmd)

    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
    cg_sizes = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 64]
    d_comp = json.dumps({
        'cudagraph_mode': 'FULL_AND_PIECEWISE',
        'cudagraph_capture_sizes': cg_sizes,
        'max_cudagraph_capture_size': 64,
    }, separators=(',', ':'))
    d_cmd = (
        f'mkdir -p {remote_log_dir} && {common_env}'
        f'export VLLM_HOST_IP="{host_b}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_b}" '
        f'VLLM_NIXL_SIDE_CHANNEL_PORT=5659; '
        f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{mcfg["path"]}" '
        f'--served-model-name {mcfg["served"]} --trust-remote-code {mcfg["extra_flags"]} '
        f'--kv-cache-dtype fp8_ds_mla --max-model-len {mcfg["max_len"]} --enable-chunked-prefill '
        f'--tensor-parallel-size 1 --data-parallel-size 8 --data-parallel-size-local 8 '
        f'--api-server-count 1 --enable-expert-parallel '
        f'--seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8200 '
        f'--enable-prefix-caching --max-num-batched-tokens 2048 --max-num-seqs 256 '
        f'--gpu-memory-utilization {d_util} --watermark 0.05 --moe-backend humming '
        f'--distributed-executor-backend mp --compilation-config \'{d_comp}\' '
        f'--kv-transfer-config \'{d_kv}\' '
        f'> {remote_log_dir}/decode.log 2>&1 < /dev/null &); sleep 1'
    )
    ssh(host_b, d_cmd)
    return [f'http://{host_a}:{p_port}'], [f'http://{host_b}:8200']


def parse_metrics_multi(urls: list[str]) -> dict:
    """Aggregate Prometheus metrics across 1..N URLs and across all engine='...' DP series."""
    out: dict = {
        'vllm:generation_tokens_total': 0.0,
        'vllm:num_requests_running': 0.0,
        'vllm:num_requests_waiting': 0.0,
        'vllm:num_preemptions_total': 0.0,
        'kv_samples': [],
    }
    for u in urls:
        text = http_req(f'{u}/metrics', timeout=30.0)
        for line in text.splitlines():
            if line.startswith('#') or not line.strip():
                continue
            for key in (
                'vllm:generation_tokens_total',
                'vllm:num_requests_running',
                'vllm:num_requests_waiting',
                'vllm:num_preemptions_total',
            ):
                if line.startswith(key + '{') or line.startswith(key + ' '):
                    try:
                        out[key] += float(line.split()[-1])
                    except ValueError:
                        pass
            if line.startswith('vllm:kv_cache_usage_perc{') or line.startswith('vllm:kv_cache_usage_perc '):
                try:
                    out['kv_samples'].append(float(line.split()[-1]))
                except ValueError:
                    pass
    kvs = out['kv_samples']
    out['kv_mean'] = sum(kvs) / len(kvs) if kvs else 0.0
    out['kv_max'] = max(kvs) if kvs else 0.0
    return out


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def build_base_body(rng: random.Random, length: int, p0_url: str, served_model: str) -> list[int]:
    lines = [
        f'通用背景数据记录{i}：编号{i}样本的标签属性为{rng.choice(COLORS)}，数值权重{(i * 17) % 97}。'
        for i in range(6000)
    ]
    toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {'model': served_model, 'messages': [{'role': 'user', 'content': '\n'.join(lines)}], 'add_generation_prompt': False},
    ))['tokens']
    while len(toks) < length:
        toks = toks + toks[4:]
    return toks[:length]


def build_unique_prompt(
    idx: int, rng: random.Random, base_body: list[int], total_len: int, p0_url: str, served_model: str
) -> list[int]:
    head_txt = (
        f'独立请求标识REQ-{idx:04d}-SEED-{rng.randint(100000, 999999)}：'
        + ' '.join(f'特征{k}={rng.choice(COLORS)}{(idx * 31 + k) % 100}' for k in range(24))
    )
    head_toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {'model': served_model, 'messages': [{'role': 'user', 'content': head_txt}], 'add_generation_prompt': False},
    ))['tokens']
    tail_txt = (
        f'\n针对独立编号REQ-{idx:04d}，请结合上述全部记录逐步展开极其详尽的深度推导、对比分析与长篇技术总结。'
    )
    tail_toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {'model': served_model, 'messages': [{'role': 'user', 'content': tail_txt}], 'add_generation_prompt': True},
    ))['tokens'][1:]
    body_need = max(0, total_len - len(head_toks) - len(tail_toks))
    return (head_toks + base_body[:body_need] + tail_toks)[:total_len]


def stream_req(
    proxy_url: str,
    served_model: str,
    tokens: list[int],
    max_tokens: int,
    temperature: float,
    route_header: str | None,
    on_first: threading.Event,
    stop_ev: threading.Event,
    ts_list: list[float],
    err_list: list[str],
) -> None:
    body = {
        'model': served_model,
        'prompt': tokens,
        'max_tokens': max_tokens,
        'temperature': temperature,
        'ignore_eos': True,
        'stream': True,
    }
    headers = {'Content-Type': 'application/json'}
    if route_header is not None:
        headers['X-PD-Route'] = route_header
    req = urllib.request.Request(
        f'{proxy_url}/v1/completions',
        data=json.dumps(body).encode(),
        headers=headers,
        method='POST',
    )
    try:
        with OPENER.open(req, timeout=1800.0) as resp:
            for raw in resp:
                if stop_ev.is_set():
                    break
                line = raw.decode(errors='ignore').strip()
                if not line.startswith('data: ') or line == 'data: [DONE]':
                    continue
                chunk = json.loads(line[6:])
                for choice in chunk.get('choices', []):
                    if choice.get('text'):
                        now = time.monotonic()
                        if not on_first.is_set():
                            on_first.set()
                        ts_list.append(now)
    except Exception as e:
        if not stop_ev.is_set():
            err_list.append(f'{type(e).__name__}: {e}')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['dsv32', 'glm51'])
    ap.add_argument('--mode', required=True, choices=['ukv_dp4', 'base3_dp4', 'base3_dp8', 'hisparse_dp8', 'base_dp8_nohs', 'hisparse_tp8'])
    ap.add_argument('--host-a', required=True)
    ap.add_argument('--host-b', required=True)
    ap.add_argument('--proxy-port', type=int, required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--run-root', required=True)
    ap.add_argument('--prompt-len', type=int, default=72000)
    ap.add_argument('--levels', required=True)
    ap.add_argument('--measure-s', type=float, default=20.0)
    ap.add_argument('--max-tokens', type=int, default=32768)
    ap.add_argument('--temperature', type=float, default=0.6)
    ap.add_argument('--ratio', type=float, default=0.20)
    ap.add_argument('--persistent-ctas', type=int, default=4)
    ap.add_argument('--hs-host-gib', type=int, default=64)
    ap.add_argument('--p-port', type=int, default=8100)
    ap.add_argument('--mtp', type=int, default=0)
    args = ap.parse_args()

    mcfg = MODELS[args.model]
    served = mcfg['served']
    run_dir = Path(args.run_root) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    remote_log_dir = f'/tmp/dp_decode_{args.tag}/logs'
    levels = [int(x) for x in args.levels.split(',') if x.strip()]

    log(args.tag, f'Cleaning {args.host_a} and {args.host_b}...')
    cleanup_hosts(args.host_a, args.host_b)
    for h in (args.host_a, args.host_b):
        ssh(h, f'rm -rf /tmp/dp_decode_{args.tag} && mkdir -p {remote_log_dir}')

    front = None
    front_log = None
    try:
        log(args.tag, f'Launching model={args.model} mode={args.mode} on {args.host_a} + {args.host_b}...')
        if args.mode == 'ukv_dp4':
            p_urls, d_urls = launch_ukv_dp4(
                args.host_a, args.host_b, remote_log_dir, args.tag, mcfg,
                ratio=args.ratio, persistent_ctas=args.persistent_ctas,
            )
            front_cmd = [
                VLLM_PY, f'{SCRIPTS3M}/ukv_pair_proxy_rs.py',
                '--host', '0.0.0.0', '--port', str(args.proxy_port),
                '--prefiller-hosts', args.host_a, args.host_a, args.host_a, args.host_a,
                '--prefiller-ports', '8100', '8101', '8102', '8103',
                '--decoder-hosts', args.host_a, args.host_a, args.host_a, args.host_a,
                '--decoder-ports', '8200', '8201', '8202', '8203',
                '--prefillers-per-decoder', '1',
                '--pair-decode', '--token-aware-least-loaded',
                '--decode-token-soft-cap', '30000000',
                '--dp-kv-token-soft-cap', '10000000',
                '--forward-prompt-token-ids',
            ]
        elif args.mode == 'base3_dp4':
            p_urls, d_urls = launch_base3_dp4(
                args.host_a, args.host_b, remote_log_dir, args.tag, mcfg,
            )
            front_cmd = [
                VLLM_PY, f'{SCRIPTS12N}/mc_proxy.py',
                '--port', str(args.proxy_port),
                '--prefiller-hosts', args.host_a, args.host_a, args.host_a, args.host_a,
                '--prefiller-ports', '8100', '8101', '8102', '8103',
                '--decoder-hosts', args.host_a, args.host_a, args.host_a, args.host_a,
                '--decoder-ports', '8200', '8201', '8202', '8203',
                '--prefiller-bootstrap-ports', '8998', '8999', '9000', '9001',
                '--prefill-routing', 'round_robin', '--decode-routing', 'least_loaded',
                '--pd-protocol', 'nixl',
            ]
        elif args.mode == 'base3_dp8':
            p_urls, d_urls = launch_base3_dp8(
                args.host_a, args.host_b, remote_log_dir, args.tag, mcfg,
                p_port=args.p_port,
            )
            front_cmd = [
                VLLM_PY, f'{SCRIPTS12N}/mc_proxy.py',
                '--port', str(args.proxy_port),
                '--prefiller-hosts', args.host_a, '--prefiller-ports', str(args.p_port),
                '--decoder-hosts', args.host_b, '--decoder-ports', '8200',
                '--prefiller-bootstrap-ports', '8998',
                '--prefill-routing', 'round_robin', '--decode-routing', 'least_loaded',
                '--pd-protocol', 'nixl',
            ]
        elif args.mode == 'hisparse_tp8':
            p_urls, d_urls = launch_hisparse_tp8(
                args.host_a, args.host_b, remote_log_dir, args.tag, mcfg,
                host_pool_gib=max(256, args.hs_host_gib),
                p_port=args.p_port, mtp=args.mtp,
            )
            front_cmd = [
                HS_PY, f'{SCRIPTS12N}/mc_proxy.py',
                '--port', str(args.proxy_port),
                '--prefiller-hosts', args.host_a, '--prefiller-ports', str(args.p_port),
                '--decoder-hosts', args.host_b, '--decoder-ports', '8200',
                '--prefiller-bootstrap-ports', '8998',
                '--prefill-routing', 'round_robin', '--decode-routing', 'least_loaded',
                '--pd-protocol', 'nixl',
            ]
        else:
            p_urls, d_urls = launch_hisparse_dp8(
                args.host_a, args.host_b, remote_log_dir, args.tag, mcfg,
                host_pool_gib_per_dp=args.hs_host_gib,
                p_port=args.p_port, mtp=args.mtp,
                enable_hisparse=(args.mode == 'hisparse_dp8'),
            )
            front_cmd = [
                HS_PY, f'{SCRIPTS12N}/mc_proxy.py',
                '--port', str(args.proxy_port),
                '--prefiller-hosts', args.host_a, '--prefiller-ports', str(args.p_port),
                '--decoder-hosts', args.host_b, '--decoder-ports', '8200',
                '--prefiller-bootstrap-ports', '8998',
                '--prefill-routing', 'round_robin', '--decode-routing', 'least_loaded',
                '--pd-protocol', 'nixl',
            ]

        all_urls = p_urls + d_urls
        log(args.tag, f'Waiting for {len(all_urls)} endpoints health...')
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_urls)) as pool:
            list(pool.map(lambda u: wait_http_health(u, 2400, args.tag), all_urls))
        log(args.tag, f'All {len(all_urls)} endpoints READY! Starting proxy on :{args.proxy_port}...')

        caps = {}
        for h in sorted(set([args.host_a, args.host_b])):
            caps[h] = ssh(
                h,
                f'grep -h -E "Available KV cache memory|GPU KV cache size|Model loading took|HiSparse HMA|HiSparse steady-state" {remote_log_dir}/*.log 2>/dev/null | head -n 40 || true',
            ).strip().splitlines()
        log(args.tag, f'Startup capacities: {caps}')

        env = dict(
            os.environ,
            HF_HUB_OFFLINE='1',
            no_proxy=f'127.0.0.1,localhost,{args.host_a},{args.host_b}',
            NO_PROXY=f'127.0.0.1,localhost,{args.host_a},{args.host_b}',
        )
        for k in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
            env.pop(k, None)
        front_log = (run_dir / 'proxy.log').open('w', buffering=1)
        front = subprocess.Popen(
            front_cmd, stdout=front_log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        for _ in range(60):
            if port_open('127.0.0.1', args.proxy_port):
                break
            time.sleep(1)
        else:
            raise RuntimeError(f'Proxy failed to bind :{args.proxy_port}')
        proxy_url = f'http://127.0.0.1:{args.proxy_port}'

        # Handshake & QA sanity check across all paired DP ranks
        n_pairs = len(d_urls)
        log(args.tag, f'Running {n_pairs}-way warmup QA handshake...')
        for r in range(n_pairs):
            hdr = {'X-PD-Route': f'{r},{r}'} if n_pairs > 1 else {}
            resp = json.loads(http_req(
                f'{proxy_url}/v1/chat/completions',
                {
                    'model': served,
                    'messages': [{'role': 'user', 'content': 'Compute 19 * 27. Reply with just the number.'}],
                    'max_tokens': 256,
                    'temperature': 0.0,
                    'stream': False,
                },
                hdr,
                timeout=300.0,
            ))
            msg = resp['choices'][0]['message']
            txt = (msg.get('content') or '') + (msg.get('reasoning') or '') + (msg.get('reasoning_content') or '')
            assert '513' in txt, f'QA failed on route {r}: {txt[:200]!r}'
            log(args.tag, f'  route {r} -> D{r} QA OK (513 verified)')

        # Tokenize unique 72K prompts
        rng = random.Random(20261126)
        max_bs = max(levels)
        log(args.tag, f'Tokenizing {max_bs} unique {args.prompt_len}-token prompts...')
        base_body = build_base_body(rng, args.prompt_len, p_urls[0], served)
        prompts = [
            build_unique_prompt(i, rng, base_body, args.prompt_len, p_urls[0], served)
            for i in range(max_bs)
        ]

        results = {
            'tag': args.tag,
            'model': args.model,
            'mode': args.mode,
            'host_a': args.host_a,
            'host_b': args.host_b,
            'prompt_len': args.prompt_len,
            'ignore_eos': True,
            'temperature': args.temperature,
            'capacities': caps,
            'levels': {},
        }

        warmed_cnt = 0
        n_p = len(p_urls)

        def _prewarm_one(item: tuple[int, list[int]]) -> None:
            idx, toks = item
            p_u = p_urls[idx % n_p]
            http_req(
                f'{p_u}/v1/completions',
                {'model': served, 'prompt': toks, 'max_tokens': 1, 'temperature': 0.0, 'stream': False},
                timeout=900.0,
            )

        for bs in levels:
            if bs > warmed_cnt:
                log(args.tag, f'  Pre-warming prompts[{warmed_cnt}:{bs}] into P MooncakeStore...')
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as wpool:
                    list(wpool.map(_prewarm_one, [(i, prompts[i]) for i in range(warmed_cnt, bs)]))
                warmed_cnt = bs
                log(args.tag, f'  Pre-warmed {warmed_cnt} prompts.')

            log(args.tag, f'=== Target bs={bs} (prompt_len={args.prompt_len}, ignore_eos=True) ===')
            evs = [threading.Event() for _ in range(bs)]
            stop_ev = threading.Event()
            all_ts: list[list[float]] = [[] for _ in range(bs)]
            errs: list[str] = []

            with concurrent.futures.ThreadPoolExecutor(max_workers=bs + 8) as pool:
                futs = []
                for i in range(bs):
                    r_hdr = f'{i % n_p},{i % len(d_urls)}' if len(d_urls) > 1 else None
                    futs.append(pool.submit(
                        stream_req, proxy_url, served, prompts[i], args.max_tokens,
                        args.temperature, r_hdr, evs[i], stop_ev, all_ts[i], errs,
                    ))

                stable_cap_s = 0.0
                last_run = -1
                capacity_capped = False
                wait_deadline = time.monotonic() + 1800.0
                while time.monotonic() < wait_deadline:
                    arrived = sum(e.is_set() for e in evs)
                    try:
                        dm = parse_metrics_multi(d_urls)
                        pm = parse_metrics_multi(p_urls)
                    except Exception:
                        time.sleep(2)
                        continue
                    d_run = int(round(dm['vllm:num_requests_running']))
                    d_wait = int(round(dm['vllm:num_requests_waiting']))
                    p_wait = int(round(pm['vllm:num_requests_waiting']))
                    d_kv_mean, d_kv_max = dm['kv_mean'], dm['kv_max']
                    p_kv_max = pm['kv_max']
                    if arrived >= bs and d_run >= bs and d_wait == 0:
                        log(args.tag, f'  [bs={bs}] Full batch active: d_run={d_run}, d_kv={d_kv_mean:.3f} (max={d_kv_max:.3f}), p_kv_max={p_kv_max:.3f}')
                        break
                    if d_run > 0 and (d_kv_max >= 0.80 or p_kv_max >= 0.94) and (
                        (d_wait > 0 and (d_run + d_wait) >= bs) or (p_wait > 0 and p_kv_max >= 0.94)
                    ):
                        if d_run == last_run:
                            stable_cap_s += 1.0
                        else:
                            stable_cap_s = 0.0
                            last_run = d_run
                        if stable_cap_s >= 25.0:
                            capacity_capped = True
                            log(
                                args.tag,
                                f'  [bs={bs}] Capacity cap reached: d_run={d_run}, d_wait={d_wait}, '
                                f'p_wait={p_wait}, arrived={arrived}, d_kv_mean={d_kv_mean:.3f}, '
                                f'd_kv_max={d_kv_max:.3f}, p_kv_max={p_kv_max:.3f}',
                            )
                            break
                    else:
                        stable_cap_s = 0.0
                        last_run = d_run
                    time.sleep(1.0)

                log(args.tag, f'  [bs={bs}] Stabilizing 5.0s before clean {args.measure_s}s ITL window...')
                time.sleep(5.0)

                m0 = parse_metrics_multi(d_urls)
                t0 = time.monotonic()
                time.sleep(args.measure_s)
                m1 = parse_metrics_multi(d_urls)
                t1 = time.monotonic()
                pm1 = parse_metrics_multi(p_urls)

                dt = max(1e-6, t1 - t0)
                gen = m1['vllm:generation_tokens_total'] - m0['vllm:generation_tokens_total']
                gen_tps = gen / dt
                d_run_avg = 0.5 * (m0['vllm:num_requests_running'] + m1['vllm:num_requests_running'])
                d_wait_avg = 0.5 * (m0['vllm:num_requests_waiting'] + m1['vllm:num_requests_waiting'])
                preempt = m1['vllm:num_preemptions_total'] - m0['vllm:num_preemptions_total']
                itl_mean_ms = (1000.0 * d_run_avg / gen_tps) if gen_tps > 0 else 0.0

                step_gaps = []
                for ts_list in all_ts:
                    in_win = [t for t in ts_list if t0 <= t <= t1]
                    for a, b_t in zip(in_win[:-1], in_win[1:]):
                        gap_ms = (b_t - a) * 1000.0
                        if gap_ms > 5.0:
                            step_gaps.append(gap_ms)

                stats = {
                    'd_running': round(d_run_avg, 2),
                    'd_waiting': round(d_wait_avg, 2),
                    'd_kv_usage': round(m1['kv_mean'], 4),
                    'd_kv_usage_max': round(m1['kv_max'], 4),
                    'd_kv_samples': [round(x, 4) for x in m1['kv_samples']],
                    'p_kv_usage_mean': round(pm1['kv_mean'], 4),
                    'p_kv_usage_max': round(pm1['kv_max'], 4),
                    'preemptions_in_win': int(round(preempt)),
                    'server_gen_tok_s': round(gen_tps, 1),
                    'itl_mean_ms': round(itl_mean_ms, 2),
                    'itl_p50_ms': round(percentile(step_gaps, 0.50), 2),
                    'itl_p90_ms': round(percentile(step_gaps, 0.90), 2),
                    'itl_p99_ms': round(percentile(step_gaps, 0.99), 2),
                    'window_s': round(dt, 2),
                    'target_bs': bs,
                    'capacity_capped': capacity_capped,
                    'client_errors': len(errs),
                }
                log(args.tag, f'  [bs={bs}] CLEAN METRICS: {stats}')

                stop_ev.set()
                for f in futs:
                    try:
                        f.result(timeout=60)
                    except Exception:
                        pass

                results['levels'][f'bs{bs}'] = stats
                (run_dir / 'summary.json').write_text(
                    json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8'
                )

            # Drain D before next bs
            for _ in range(120):
                try:
                    md = parse_metrics_multi(d_urls)
                    if md['vllm:num_requests_running'] == 0 and md['vllm:num_requests_waiting'] == 0:
                        break
                except Exception:
                    break
                time.sleep(0.5)

            if capacity_capped or stats['preemptions_in_win'] > 0:
                log(args.tag, f'Stopping sweep after bs={bs} (capacity_capped={capacity_capped}, preemptions={stats["preemptions_in_win"]})')
                break

        log(args.tag, f'ALL DONE! Summary written to {run_dir / "summary.json"}')
    finally:
        if front is not None:
            front.terminate()
        if front_log is not None:
            front_log.close()
        cleanup_hosts(args.host_a, args.host_b)


if __name__ == '__main__':
    main()
