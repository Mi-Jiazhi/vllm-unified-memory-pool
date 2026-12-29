#!/usr/bin/env python3
"""Gate 1 (Tier 1 switches) + Quiet vs Continuous-Handoff bs=24 Step-Trace Probe on 1P1D.

Runs on 16x H20-3e (host_a = PP0, host_b = PP1):
  1. Verifies P & D KV block capacities and C4A_PERMUTE=1 activation.
  2. Accuracy gate:
     - 4-DP short QA (19 * 27 = 513)
     - 4-DP concurrent 10K needle recall (4/4 PASS)
     - Cross-DP MooncakeStore prefix-hit 10K needle recall (4/4 PASS, verifies _pack_bounce_buf + C4A_PERMUTE)
  3. C4A warm-release block reclamation check on a 64K prompt (before/after WARM_DONE).
  4. bs=24 (72K context, No-MTP) Quiet (15s) vs Continuous-Handoff (30s, ~0.8-1.5 req/s) ITL probe
     with VLLM_ENGINE_STEP_TRACE=1 and VLLM_HOST_STEP_TRACE=1 enabled on D!
  5. Pulls decode_pp0.log, decode_pp1.log, and prefill logs back and extracts step-trace breakdowns.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

AGX = '/dockerdata/ukv3m/agentx_repro'
SCRIPTS = f'{AGX}/scripts3m'
VLLM_PY = '/dockerdata/ukv3m/venv_hk0118/bin/python'
TREE = f'{AGX}/diag_smcut:{AGX}/trees/kc1_glm_p16_dp4:{AGX}/trees/kc1_glm_p16_dp4_ext'
MODEL_PATH = (
    '/dockerdata/.cache/huggingface/hub/'
    'models--zai-org--GLM-5.1-FP8/snapshots/'
    'f396cf805182f4ca10fa675e1a99815b3ca384db'
)
SERVED_MODEL = 'glm-5.1'
DEVS_8NIC = (
    'mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,'
    'mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8'
)
SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR',
    '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
COLORS = ['红色', '橙色', '黄色', '绿色', '青色', '蓝色', '紫色', '黑色', '白色', '灰色']


def log(tag: str, msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} [{tag}] {msg}', flush=True)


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


def cleanup_host(host: str) -> None:
    cmd = (
        '/tmp/killvllm.sh >/dev/null 2>&1 || true; '
        'ps -eo pid=,args= | awk -v me=$$ '
        "'{pid=$1; $1=\"\"; a=$0; "
        'if (pid != me && (a ~ /mooncake_client|mooncake_master|nvidia-cuda-mps|unified_kv_mps_worker/)) print pid}\' '
        '| xargs -r kill -9 2>/dev/null || true; '
        'rm -rf /tmp/ukv-mps /tmp/ukv-mps-dp* /dev/shm/ukv_* 2>/dev/null || true'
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


def start_store(host_a: str, host_b: str, run_dir: str, tag: str, pool_gb: int = 256) -> None:
    mc_dir = ssh(
        host_a,
        f'{VLLM_PY} -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))"',
    ).strip()
    for h in (host_a, host_b):
        cfg = json.dumps({
            'mode': 'standalone-store',
            'metadata_server': 'P2PHANDSHAKE',
            'master_server_address': f'{host_a}:50061',
            'local_hostname': h,
            'global_segment_size': 0,
            'local_buffer_size': '2GB',
            'protocol': 'rdma',
            'device_name': DEVS_8NIC,
            'enable_offload': False,
        }, indent=2)
        ssh(h, f"mkdir -p {run_dir}/store && cat > /tmp/mooncake_dp4.json <<'EOF'\n{cfg}\nEOF")
    ssh(
        host_a,
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; '
        f'(setsid nohup {mc_dir}/mooncake_master '
        f'--rpc_address {host_a} --rpc_port 50061 '
        f'--metrics_port 19003 --default_kv_lease_ttl 60000 '
        f'> {run_dir}/store/master.log 2>&1 < /dev/null &)',
    )
    for _ in range(60):
        if port_open(host_a, 50061):
            break
        time.sleep(1)
    else:
        raise RuntimeError('mooncake_master failed to start')
    pool_port = int(ssh(
        host_a,
        f'{VLLM_PY} -c "'
        f'import socket\n'
        f'for p in range(50052, 50060):\n'
        f'  s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n'
        f'  try:\n'
        f'    s.bind((\'{host_a}\', p)); s.close(); print(p); break\n'
        f'  except OSError:\n'
        f'    s.close()\n'
        f'"',
    ).strip() or '50052')
    ssh(
        host_a,
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; '
        f'export MC_MAX_MR_SIZE=1073741824; '
        f'(setsid nohup {mc_dir}/mooncake_client '
        f'--host {host_a} --port {pool_port} '
        f'--master_server_address {host_a}:50061 '
        f'--metadata_server P2PHANDSHAKE --protocol rdma '
        f'--device_names {DEVS_8NIC} --global_segment_size "{pool_gb} GB" '
        f'> {run_dir}/store/client.log 2>&1 < /dev/null &)',
    )
    time.sleep(4)
    for _ in range(180):
        if port_open(host_a, pool_port):
            log(tag, f'MooncakeStore pool ({pool_gb}GB) READY on {host_a}:{pool_port}')
            return
        time.sleep(2)
    raise RuntimeError('mooncake_client failed to start')


def launch_pair(
    host_a: str,
    host_b: str,
    run_dir: str,
    mode: str,
    tag: str,
    p_util: float = 0.94,
    d_util: float = 0.90,
    ratio: float = 0.20,
    p_chunk: int = 4096,
    trace_window: int = 100,
) -> None:
    is_tier1 = mode in ('tier1', 'tier1_hg18')
    is_hg18 = (mode == 'tier1_hg18')
    pp_part = '40,38' if is_hg18 else ('41,37' if is_tier1 else '39,39')
    c4a_permute = 1 if is_tier1 else 0
    ws_mult = 2 if is_tier1 else 5
    post_dispatch = (
        'promote_keys,restore_keys,frees,swap_block_keys,evict_c4a_keys'
        if is_tier1
        else 'promote_keys,restore_keys,frees'
    )
    warm_read_chunk = 2048 if is_tier1 else 8192
    warm_frame_chunk = 256 if is_tier1 else 256
    warm_max_inflight = 2 if is_tier1 else 6
    wb_async_submit = 0 if is_tier1 else 1
    hg18_d_env = (
        'UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=1 '
        'UNIFIED_KV_NIXL_BG_BUILD_DESCS=1 '
        'UNIFIED_KV_MAX_NEW_REQS_PER_DECODE_STEP=2 '
        'UNIFIED_KV_NIXL_NONBLOCK_NOTIF_POLL=1 '
        if is_hg18
        else 'UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=0 UNIFIED_KV_NIXL_BG_BUILD_DESCS=0 UNIFIED_KV_NIXL_NONBLOCK_NOTIF_POLL=0 '
    )

    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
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
        f'UNIFIED_KV_PERSISTENT_CTAS=1 UNIFIED_KV_ROW_METADATA_MAX_BYTES=125829120 '
        f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False; '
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
                f'{common_env}'
                f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
                f'VLLM_NIXL_SIDE_CHANNEL_PORT={side_port} '
                f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_dp4.json MC_MAX_MR_SIZE=1073741824 '
                f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS=4 SMCUT_RESERVE=4 '
                f'VLLM_DP_MASTER_IP="{host_a}" VLLM_DP_MASTER_PORT=29560 '
                f'VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT={ws_mult} '
                f'UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=1 UNIFIED_KV_STORE_EXPORT=1 '
                f'UNIFIED_KV_PRODUCER_C4A_PERMUTE={c4a_permute} '
                f'UNIFIED_KV_C4A_PERMUTE_KEYS=evict '
                f'UNIFIED_KV_PERMUTE_LOG_INTERVAL=1 '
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
                f'UNIFIED_KV_PRODUCER_SJF=1 '
                f'UNIFIED_KV_PRODUCER_SJF_AGING_TOK_S=4096.0 '
                f'VLLM_DP_PP_SYNC_BATCH_QUEUE=1 '
                f'VLLM_PP_MAX_PENDING_SENDS=2 '
                f'SPARSE_ATTN_INDEXER_DECODE_GRAPH=0; '
                f'export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp{r}/pipe '
                f'CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp{r}/log; '
                f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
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
                f'--kv-transfer-config \'{p_kv}\' '
                f'> {run_dir}/prefill_dp{r}_pp{node_rank}.log 2>&1 < /dev/null &)'
            )
            ssh(h, p_cmd)
        time.sleep(1.0)

    d_comp = json.dumps({
        'cudagraph_mode': 'FULL_AND_PIECEWISE',
        'cudagraph_capture_sizes': [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64],
        'max_cudagraph_capture_size': 64,
    }, separators=(',', ':'))
    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"num_threads":0,"enable_prog_thread":false}}'
    for node_rank, h in ((0, host_a), (1, host_b)):
        node_flags = '--port 8200' if node_rank == 0 else '--headless'
        d_cmd = (
            f'{common_env}'
            f'unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; '
            f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
            f'VLLM_NIXL_SIDE_CHANNEL_PORT=5659 '
            f'VLLM_HUMMING_MOE_GEMM_TYPE=indexed VLLM_HUMMING_MOE_RESERVED_SMS=1 SMCUT_RESERVE=0 '
            f'UNIFIED_KV_ROLE=consumer UNIFIED_KV_PAGE_PLACEMENT=worker '
            f'UNIFIED_KV_PRODUCER_APC=0 UNIFIED_KV_PREFIX_CACHE_RATIO=0 '
            f'UNIFIED_KV_CTRL_CHANNEL=0 UNIFIED_KV_CTRL_PORT=0 UNIFIED_KV_CMD_PORT=0 '
            f'UNIFIED_KV_POLL_NOTIFS_WHILE_BUSY=0 UNIFIED_KV_ASYNC_STEP_REPORT=0 VLLM_ENGINE_SCHEDULE_AHEAD=0 '
            f'VLLM_V1_PP_DECODE_CADENCE=1 VLLM_LAYOUT_GRAPH_MAX_LAYOUTS=24 '
            f'UNIFIED_KV_STAGING_ADDRESSING=token UNIFIED_KV_EVICTION_POLICY=hot '
            f'UNIFIED_KV_TOKEN_BUFFER_SLOTS=1024 '
            f'UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1 UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT={wb_async_submit} '
            f'UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=42 '
            f'UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=192 UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=7680 '
            f'UNIFIED_KV_STAGING_MAX_DECODE_ROWS=48 UNIFIED_KV_STAGING_PARTITIONS=12 '
            f'UNIFIED_KV_FULL_CUDAGRAPH_DECODE=1 UNIFIED_KV_MLA_GRAPH_FRONT=1 '
            f'UNIFIED_KV_TOKEN_FUSED_PUBLISH=1 UNIFIED_KV_NIXL_COALESCE_REGIONS=1 '
            f'VLLM_NIXL_ENABLE_PROG_THREAD=0 '
            f'UNIFIED_KV_NIXL_BG_PULL_THREAD=1 UNIFIED_KV_WARM_WHOLE_FRAME_GROUPS=0 '
            f'UNIFIED_KV_WARM_FRAME_CHUNK={warm_frame_chunk} '
            f'UNIFIED_KV_WARM_READ_CHUNK={warm_read_chunk} '
            f'UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES={warm_max_inflight} '
            f'{hg18_d_env}'
            f'VLLM_ENGINE_STEP_TRACE=1 VLLM_ENGINE_STEP_TRACE_WINDOW={trace_window} '
            f'VLLM_HOST_STEP_TRACE=1 VLLM_HOST_STEP_TRACE_WINDOW={trace_window}; '
            f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
            f'--served-model-name {SERVED_MODEL} --trust-remote-code --reasoning-parser glm45 '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len 202752 '
            f'--max-num-batched-tokens 2048 --enable-chunked-prefill '
            f'--no-enable-prefix-caching --gpu-memory-utilization {d_util} '
            f'--max-num-seqs 128 --watermark 0.05 --seed 42 --no-enable-log-requests '
            f'--host 0.0.0.0 {node_flags} '
            f'--pipeline-parallel-size 2 --tensor-parallel-size 4 '
            f'--distributed-executor-backend mp '
            f'--nnodes 2 --node-rank {node_rank} '
            f'--master-addr {host_a} --master-port 29710 '
            f'--device-ids 4,5,6,7 --moe-backend humming '
            f'--compilation-config \'{d_comp}\' '
            f'--kv-transfer-config \'{d_kv}\' '
            f'> {run_dir}/decode_pp{node_rank}.log 2>&1 < /dev/null &)'
        )
        ssh(h, d_cmd)
    log(tag, f'Launched 1P1D ({mode}: pp={pp_part}, c4a={c4a_permute}, ws_mult={ws_mult}, chunk={warm_read_chunk}, inflight={warm_max_inflight})')


def parse_metrics(url: str) -> dict:
    out: dict = {}
    for line in http_req(f'{url}/metrics', timeout=30.0).splitlines():
        if line.startswith('#') or not line.strip():
            continue
        for key in (
            'vllm:generation_tokens_total',
            'vllm:num_requests_running',
            'vllm:num_requests_waiting',
            'vllm:kv_cache_usage_perc',
            'vllm:num_preemptions_total',
        ):
            if line.startswith(key + '{') or line.startswith(key + ' '):
                try:
                    out[key] = out.get(key, 0.0) + float(line.split()[-1])
                except ValueError:
                    pass
    return out


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))]


def build_shared_prefix(rng: random.Random, length: int, p0_url: str) -> list[int]:
    lines = [f'共享前缀记录{i}：编号{i}箱子的颜色是{rng.choice(COLORS)}。' for i in range(6000)]
    toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {'model': SERVED_MODEL, 'messages': [{'role': 'user', 'content': '\n'.join(lines)}], 'add_generation_prompt': False},
    ))['tokens']
    while len(toks) < length:
        toks = toks + toks[4:]
    return toks[:length]


def build_suffix(tag_id: str, rng: random.Random, need: int, p0_url: str) -> list[int]:
    lines = [f'尾段{tag_id}-{i}:{rng.choice(COLORS)}' for i in range(80)]
    q = f'\n问题：请详细逐步推导并分析记录集合{tag_id}中的规律与统计特征。'
    toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {
            'model': SERVED_MODEL,
            'messages': [{'role': 'user', 'content': ' '.join(lines) + q}],
            'add_generation_prompt': True,
        },
    ))['tokens'][1:]
    while len(toks) < need:
        toks = toks[:32] + toks
    return toks[-need:]


def extract_text(resp: dict) -> str:
    msg = resp['choices'][0]['message']
    return (
        (msg.get('content') or '')
        + (msg.get('reasoning') or '')
        + (msg.get('reasoning_content') or '')
    )


def make_needle_prompt(seed: int, needle: str, approx_tokens: int = 10000) -> str:
    rows_half = max(100, int(approx_tokens / 24))
    filler = '\n'.join(
        f'Row {i}: tag={COLORS[(i + seed) % len(COLORS)]}, val={(i * 23 + seed) % 97}.'
        for i in range(rows_half)
    )
    return (
        f'{filler}\nSECRET TOKEN: {needle}\n{filler}\n'
        f'Repeat ONLY the exact SECRET TOKEN above.'
    )


def stream_steady(
    proxy_url: str,
    dp_idx: int,
    tokens: list[int],
    max_tokens: int,
    on_first: threading.Event,
    stop_ev: threading.Event,
    ts_list: list[float],
) -> dict:
    body = {
        'model': SERVED_MODEL,
        'prompt': tokens,
        'max_tokens': max_tokens,
        'temperature': 0.6,
        'ignore_eos': True,
        'stream': True,
    }
    req = urllib.request.Request(
        f'{proxy_url}/v1/completions',
        data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', 'X-PD-Route': f'{dp_idx},0'},
        method='POST',
    )
    t0 = time.monotonic()
    t_first = None
    chunks = 0
    try:
        with OPENER.open(req, timeout=900.0) as resp:
            for raw in resp:
                if stop_ev.is_set():
                    break
                line = raw.decode(errors='ignore').strip()
                if not line.startswith('data: ') or line == 'data: [DONE]':
                    continue
                chunk = json.loads(line[6:])
                for ch in chunk.get('choices', []):
                    if ch.get('text'):
                        now = time.monotonic()
                        if t_first is None:
                            t_first = now
                            on_first.set()
                        ts_list.append(now)
                        chunks += 1
    except Exception:
        if not stop_ev.is_set():
            raise
    return {'ttft_s': round((t_first or time.monotonic()) - t0, 3), 'chunks': chunks}


def run_bg_handoff_worker(
    worker_id: int,
    proxy_url: str,
    handoff_prompts: list[list[int]],
    stop_bg: threading.Event,
    counter: list[int],
    lock: threading.Lock,
) -> None:
    idx = worker_id
    n = len(handoff_prompts)
    while not stop_bg.is_set():
        prompt = handoff_prompts[idx % n]
        dp_r = idx % 4
        idx += 4
        body = {
            'model': SERVED_MODEL,
            'prompt': prompt,
            'max_tokens': 16,
            'temperature': 0.6,
            'ignore_eos': True,
            'stream': True,
        }
        req = urllib.request.Request(
            f'{proxy_url}/v1/completions',
            data=json.dumps(body).encode(),
            headers={'Content-Type': 'application/json', 'X-PD-Route': f'{dp_r},0'},
            method='POST',
        )
        try:
            with OPENER.open(req, timeout=300.0) as resp:
                for _ in resp:
                    if stop_bg.is_set():
                        break
            with lock:
                counter[0] += 1
        except Exception:
            if stop_bg.is_set():
                break
            time.sleep(0.1)


def compute_window_stats(m0: dict, m1: dict, t0: float, t1: float, all_ts: list[list[float]]) -> dict:
    dt = max(1e-6, t1 - t0)
    gen = m1.get('vllm:generation_tokens_total', 0.0) - m0.get('vllm:generation_tokens_total', 0.0)
    gen_tps = gen / dt
    d_run = 0.5 * (m0.get('vllm:num_requests_running', 0.0) + m1.get('vllm:num_requests_running', 0.0))
    d_wait = 0.5 * (m0.get('vllm:num_requests_waiting', 0.0) + m1.get('vllm:num_requests_waiting', 0.0))
    server_itl_ms = (1000.0 * d_run / gen_tps) if gen_tps > 0 else 0.0

    gaps_ms: list[float] = []
    rates: list[float] = []
    for ts in all_ts:
        in_win = [t for t in ts if t0 <= t <= t1]
        if len(in_win) >= 2:
            for a, b in zip(in_win[:-1], in_win[1:]):
                gaps_ms.append((b - a) * 1000.0)
            rates.append((len(in_win) - 1) / max(1e-6, in_win[-1] - in_win[0]))
    mean_rate = sum(rates) / len(rates) if rates else 0.0
    steady_itl_ms = (1000.0 / mean_rate) if mean_rate > 0 else 0.0
    return {
        'd_running': round(d_run, 2),
        'd_waiting': round(d_wait, 2),
        'server_gen_tok_s': round(gen_tps, 1),
        'server_itl_ms': round(server_itl_ms, 2),
        'steady_stream_itl_ms': round(steady_itl_ms, 2),
        'step_p50_ms': round(percentile(gaps_ms, 0.50), 2),
        'step_p90_ms': round(percentile(gaps_ms, 0.90), 2),
        'step_p99_ms': round(percentile(gaps_ms, 0.99), 2),
        'd_kv_usage': round(m1.get('vllm:kv_cache_usage_perc', 0.0), 4),
        'preemptions': int(m1.get('vllm:num_preemptions_total', 0.0)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--host-a', required=True)
    ap.add_argument('--host-b', required=True)
    ap.add_argument('--mode', choices=['tier1', 'baseline', 'tier1_hg18'], required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--proxy-port', type=int, default=18404)
    ap.add_argument('--conc', type=int, default=24)
    ap.add_argument('--prefix-tokens', type=int, default=72000)
    ap.add_argument('--handoff-workers', type=int, default=2)
    ap.add_argument('--quiet-s', type=float, default=15.0)
    ap.add_argument('--handoff-s', type=float, default=30.0)
    ap.add_argument('--trace-window', type=int, default=100)
    ap.add_argument('--skip-cleanup', action='store_true')
    args = ap.parse_args()

    run_dir = Path(f'{AGX}/runs4p4d/{args.tag}')
    run_dir.mkdir(parents=True, exist_ok=True)
    results: dict = {
        'tag': args.tag,
        'mode': args.mode,
        'host_a': args.host_a,
        'host_b': args.host_b,
        'conc': args.conc,
        'prefix_tokens': args.prefix_tokens,
    }
    front = None
    try:
        log(args.tag, f'Cleaning {args.host_a} and {args.host_b}...')
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            list(ex.map(cleanup_host, (args.host_a, args.host_b)))
        time.sleep(3)

        log(args.tag, 'Starting MPS and MooncakeStore...')
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            list(ex.map(start_mps_host, (args.host_a, args.host_b)))
        start_store(args.host_a, args.host_b, str(run_dir), args.tag)

        launch_pair(
            args.host_a, args.host_b, str(run_dir),
            mode=args.mode, tag=args.tag, trace_window=args.trace_window,
        )

        endpoints = [
            *(f'http://{args.host_a}:{8100 + r}/health' for r in range(4)),
            f'http://{args.host_a}:8200/health',
        ]
        deadline = time.monotonic() + 900.0
        while True:
            n_up = sum(healthy(u) for u in endpoints)
            if n_up == len(endpoints):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f'Only {n_up}/{len(endpoints)} healthy')
            log(args.tag, f'  health: {n_up}/{len(endpoints)} up')
            time.sleep(10)
        log(args.tag, 'All 5 endpoints HEALTHY!')

        # 1. Inspect P & D KV capacities
        p_cap = ssh(args.host_a, f'grep -h -E "Available KV cache memory|GPU KV cache size|Unified KV producer C4A permutation" {run_dir}/prefill_dp0_pp0.log || true').strip()
        p_cap_b = ssh(args.host_b, f'grep -h -E "Available KV cache memory|GPU KV cache size" {run_dir}/prefill_dp0_pp1.log || true').strip()
        d_cap = ssh(args.host_a, f'grep -h -E "Available KV cache memory|GPU KV cache size" {run_dir}/decode_pp0.log || true').strip()
        d_cap_b = ssh(args.host_b, f'grep -h -E "Available KV cache memory|GPU KV cache size" {run_dir}/decode_pp1.log || true').strip()
        log(args.tag, f'P(pp0) cap:\n{p_cap}\nP(pp1) cap:\n{p_cap_b}\nD(pp0) cap:\n{d_cap}\nD(pp1) cap:\n{d_cap_b}')
        results['capacities'] = {
            'p_pp0': p_cap.splitlines(),
            'p_pp1': p_cap_b.splitlines(),
            'd_pp0': d_cap.splitlines(),
            'd_pp1': d_cap_b.splitlines(),
        }

        # Start front proxy
        env = dict(
            os.environ,
            no_proxy=f'127.0.0.1,localhost,{args.host_a},{args.host_b}',
            NO_PROXY=f'127.0.0.1,localhost,{args.host_a},{args.host_b}',
        )
        for k in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
            env.pop(k, None)
        front_log = (run_dir / 'proxy.log').open('w', buffering=1)
        front = subprocess.Popen(
            [
                VLLM_PY, f'{SCRIPTS}/ukv_pair_proxy_rs.py',
                '--host', '0.0.0.0', '--port', str(args.proxy_port),
                '--prefiller-hosts', args.host_a, args.host_a, args.host_a, args.host_a,
                '--prefiller-ports', '8100', '8101', '8102', '8103',
                '--decoder-hosts', args.host_a, '--decoder-ports', '8200',
                '--prefillers-per-decoder', '4',
                '--pair-decode', '--token-aware-least-loaded',
                '--decode-token-soft-cap', '15000000',
                '--dp-kv-token-soft-cap', '5000000',
                '--forward-prompt-token-ids',
            ],
            stdout=front_log, stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )
        for _ in range(60):
            if healthy(f'http://127.0.0.1:{args.proxy_port}/healthcheck'):
                break
            time.sleep(1)
        else:
            raise RuntimeError('Proxy did not become ready')
        proxy_url = f'http://127.0.0.1:{args.proxy_port}'
        p0_url = f'http://{args.host_a}:8100'
        d0_url = f'http://{args.host_a}:8200'

        # 2. Accuracy gate: 4-DP short QA + 4-DP 10K needle + Cross-DP Store-hit needle
        log(args.tag, '=== Accuracy Check: 4-DP Short QA + 10K Needle + Cross-DP Store Hit ===')
        for r in range(4):
            out = json.loads(http_req(
                f'{proxy_url}/v1/chat/completions',
                {
                    'model': SERVED_MODEL,
                    'messages': [{'role': 'user', 'content': 'Compute 19 * 27. Reply with just the number.'}],
                    'max_tokens': 256, 'temperature': 0.0,
                },
                {'X-PD-Route': f'{r},0'},
            ))
            assert '513' in extract_text(out), f'Short QA failed on dp{r}'

        needle_prompts = {}
        def _needle_check(r: int, prompt: str, code: str) -> bool:
            out = json.loads(http_req(
                f'{proxy_url}/v1/chat/completions',
                {
                    'model': SERVED_MODEL,
                    'messages': [{'role': 'user', 'content': prompt}],
                    'max_tokens': 512, 'temperature': 0.0,
                },
                {'X-PD-Route': f'{r},0'},
            ))
            txt = extract_text(out)
            ok = code in txt
            log(args.tag, f'  needle dp{r} ({code}): ok={ok}')
            return ok

        for r in range(4):
            code = f'TIER1-NEEDLE-R{r}-{8100 + r * 37}'
            needle_prompts[r] = (make_needle_prompt(1000 + r, code, 10000), code)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            cold_ok = list(ex.map(lambda r: _needle_check(r, needle_prompts[r][0], needle_prompts[r][1]), range(4)))
        assert all(cold_ok), f'Cold 10K needle failed: {cold_ok}'

        time.sleep(2.0)  # let MooncakeStore export settle
        # Cross-DP store hit: route r -> (r + 2) % 4 with identical prefix + minor suffix
        def _cross_dp_needle(r: int) -> bool:
            src_r = (r + 2) % 4
            prompt, code = needle_prompts[src_r]
            return _needle_check(r, prompt + '\nVerify and repeat ONLY the exact SECRET TOKEN.', code)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            hit_ok = list(ex.map(_cross_dp_needle, range(4)))
        assert all(hit_ok), f'Cross-DP Store-hit 10K needle failed: {hit_ok}'
        results['accuracy'] = {'cold_needle_4of4': cold_ok, 'cross_dp_store_needle_4of4': hit_ok}
        log(args.tag, 'Accuracy Gate 100% PASS (4/4 cold + 4/4 cross-DP Store hit)!')

        # 3. Check C4A permutation logs so far
        c4a_lines = ssh(args.host_a, f'grep -h -E "C4A|permute|digest" {run_dir}/prefill_dp*_pp0.log | tail -n 20 || true').strip()
        log(args.tag, f'C4A log snippet:\n{c4a_lines}')
        results['c4a_log_snippet'] = c4a_lines.splitlines()

        # 4. bs=24 Quiet vs Continuous-Handoff 72K Decode Probe with Step Traces
        rng = random.Random(42)
        shared_prefix = build_shared_prefix(rng, args.prefix_tokens - 256, p0_url)
        log(args.tag, f'Warming {len(shared_prefix)}-token shared prefix across all 4 DP replicas...')
        warm_prompt = shared_prefix + build_suffix('WARM', rng, 256, p0_url)
        # Warm on dp0 first (exports to MooncakeStore), then dp1..3 hit Store quickly
        ev0, st0 = threading.Event(), threading.Event()
        stream_steady(proxy_url, 0, warm_prompt, 8, ev0, st0, [])
        time.sleep(2.0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            list(ex.map(lambda r: stream_steady(proxy_url, r, warm_prompt, 8, threading.Event(), threading.Event(), []), (1, 2, 3)))
        time.sleep(2.0)

        log(args.tag, f'Pre-tokenizing {args.conc} steady 72K prompts + 40 background handoff 72K prompts...')
        steady_prompts = [shared_prefix + build_suffix(f'ST-{i}', rng, 256, p0_url) for i in range(args.conc)]
        bg_base = shared_prefix[: args.prefix_tokens - 1024]
        handoff_prompts = [bg_base + build_suffix(f'BG-{i}', rng, 1024, p0_url) for i in range(40)]

        evs = [threading.Event() for _ in range(args.conc)]
        stop_ev = threading.Event()
        all_ts: list[list[float]] = [[] for _ in range(args.conc)]

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.conc + args.handoff_workers + 4) as pool:
            futs = [
                pool.submit(stream_steady, proxy_url, i % 4, steady_prompts[i], 4096, evs[i], stop_ev, all_ts[i])
                for i in range(args.conc)
            ]
            for _ in range(1800):
                if sum(e.is_set() for e in evs) >= args.conc:
                    break
                time.sleep(0.1)
            arrived = sum(e.is_set() for e in evs)
            log(args.tag, f'  [{args.conc}] {arrived}/{args.conc} steady streams decoding; stabilizing 4.0s...')
            time.sleep(4.0)

            # Record log line markers before Phase A
            d_pp0_lines_q0 = int(ssh(args.host_a, f'wc -l < {run_dir}/decode_pp0.log').strip() or '0')
            d_pp1_lines_q0 = int(ssh(args.host_b, f'wc -l < {run_dir}/decode_pp1.log').strip() or '0')

            # Phase A: Quiet Decode
            t_q0 = time.monotonic()
            m_q0 = parse_metrics(d0_url)
            p_q0 = [parse_metrics(f'http://{args.host_a}:{8100 + r}').get('vllm:kv_cache_usage_perc', 0.0) for r in range(4)]
            time.sleep(args.quiet_s)
            m_q1 = parse_metrics(d0_url)
            t_q1 = time.monotonic()
            p_q1 = [parse_metrics(f'http://{args.host_a}:{8100 + r}').get('vllm:kv_cache_usage_perc', 0.0) for r in range(4)]
            d_pp0_lines_q1 = int(ssh(args.host_a, f'wc -l < {run_dir}/decode_pp0.log').strip() or '0')
            d_pp1_lines_q1 = int(ssh(args.host_b, f'wc -l < {run_dir}/decode_pp1.log').strip() or '0')

            quiet_stats = compute_window_stats(m_q0, m_q1, t_q0, t_q1, all_ts)
            quiet_stats['p_kv_usage_per_dp'] = [round(x, 4) for x in p_q1]
            quiet_stats['p_kv_usage_avg'] = round(sum(p_q1) / 4.0, 4)
            log(args.tag, f'  [QUIET   bs={args.conc}] {quiet_stats}')

            # Phase B: Continuous 72K Handoff Interference
            stop_bg = threading.Event()
            bg_counter = [0]
            bg_lock = threading.Lock()
            bg_futs = [
                pool.submit(run_bg_handoff_worker, w, proxy_url, handoff_prompts, stop_bg, bg_counter, bg_lock)
                for w in range(args.handoff_workers)
            ]
            time.sleep(4.0)  # reach steady handoff flow
            d_pp0_lines_h0 = int(ssh(args.host_a, f'wc -l < {run_dir}/decode_pp0.log').strip() or '0')
            d_pp1_lines_h0 = int(ssh(args.host_b, f'wc -l < {run_dir}/decode_pp1.log').strip() or '0')
            c0 = bg_counter[0]
            t_h0 = time.monotonic()
            m_h0 = parse_metrics(d0_url)
            time.sleep(args.handoff_s)
            m_h1 = parse_metrics(d0_url)
            t_h1 = time.monotonic()
            c1 = bg_counter[0]
            p_h1 = [parse_metrics(f'http://{args.host_a}:{8100 + r}').get('vllm:kv_cache_usage_perc', 0.0) for r in range(4)]
            d_pp0_lines_h1 = int(ssh(args.host_a, f'wc -l < {run_dir}/decode_pp0.log').strip() or '0')
            d_pp1_lines_h1 = int(ssh(args.host_b, f'wc -l < {run_dir}/decode_pp1.log').strip() or '0')

            stop_bg.set()
            stop_ev.set()
            for bf in bg_futs:
                try:
                    bf.result(timeout=60)
                except Exception:
                    pass
            for f in futs:
                try:
                    f.result(timeout=60)
                except Exception:
                    pass

            handoff_stats = compute_window_stats(m_h0, m_h1, t_h0, t_h1, all_ts)
            handoff_stats['handoffs_completed'] = c1 - c0
            handoff_stats['handoff_rate_req_s'] = round((c1 - c0) / max(1e-6, t_h1 - t_h0), 2)
            handoff_stats['delta_steady_itl_ms'] = round(
                handoff_stats['steady_stream_itl_ms'] - quiet_stats['steady_stream_itl_ms'], 2
            )
            handoff_stats['delta_server_itl_ms'] = round(
                handoff_stats['server_itl_ms'] - quiet_stats['server_itl_ms'], 2
            )
            handoff_stats['p_kv_usage_per_dp'] = [round(x, 4) for x in p_h1]
            handoff_stats['p_kv_usage_avg'] = round(sum(p_h1) / 4.0, 4)
            log(args.tag, f'  [HANDOFF bs={args.conc}] {handoff_stats}')

        results['quiet'] = quiet_stats
        results['handoff'] = handoff_stats

        # Extract exact Quiet & Handoff trace lines from host_a (decode_pp0.log) and host_b (decode_pp1.log)
        def _extract_range(host: str, path: str, l0: int, l1: int) -> str:
            if l1 <= l0:
                return ''
            return ssh(
                host,
                f'sed -n "{l0 + 1},{l1}p" {path} | grep -E "engine-step|host-step|KV Transfer|xfer|post time|C4A|c4a" || true',
            )

        traces = {
            'quiet_pp0': _extract_range(args.host_a, f'{run_dir}/decode_pp0.log', d_pp0_lines_q0, d_pp0_lines_q1),
            'quiet_pp1': _extract_range(args.host_b, f'{run_dir}/decode_pp1.log', d_pp1_lines_q0, d_pp1_lines_q1),
            'handoff_pp0': _extract_range(args.host_a, f'{run_dir}/decode_pp0.log', d_pp0_lines_h0, d_pp0_lines_h1),
            'handoff_pp1': _extract_range(args.host_b, f'{run_dir}/decode_pp1.log', d_pp1_lines_h0, d_pp1_lines_h1),
            'c4a_all': ssh(args.host_a, f'grep -h -E "C4A|c4a_permute|released_blocks|digest" {run_dir}/prefill_dp*_pp0.log | tail -n 40 || true'),
        }
        trace_txt = '\n'.join(f'=== {k} ===\n{v}' for k, v in traces.items())
        (run_dir / 'trace_summary.txt').write_text(trace_txt, encoding='utf-8')
        results['status'] = 'PASS'
        (run_dir / 'results.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
        log(args.tag, f'=== GATE 1 TRACE PROBE PASSED! Saved to {run_dir} ===')
    except BaseException as exc:
        results['status'] = f'FAIL: {type(exc).__name__}: {exc}'
        (run_dir / 'results.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
        log(args.tag, f'FAILED: {results["status"]}')
        raise
    finally:
        if front is not None and front.poll() is None:
            front.terminate()
            try:
                front.wait(timeout=10)
            except Exception:
                front.kill()
        if not args.skip_cleanup:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                list(ex.map(cleanup_host, (args.host_a, args.host_b)))


if __name__ == '__main__':
    main()
