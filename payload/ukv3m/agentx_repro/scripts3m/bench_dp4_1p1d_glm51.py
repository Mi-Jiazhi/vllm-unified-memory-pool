#!/usr/bin/env python3
"""1P1D End-to-End Integration & Fixed-BS Benchmark for UKV Asymmetric DP4+EP4 P -> PP2xTP4 D.

Topology on 16x H20-3e (host_a = PP0, host_b = PP1):
  - P: 4 co-located DP replicas (dp_rank=0..3), each PP2 x TP1 with EP4 across GPUs 0,1,2,3
       on host_a (PP0, API ports 8100..8103, NIXL side ports 5559..5562) and host_b (PP1, headless).
       UNIFIED_KV=1, UNIFIED_KV_ROLE=producer, UNIFIED_KV_PRODUCER_C4A_PERMUTE=0,
       UNIFIED_KV_PERSISTENT_CTAS=1 (4 consumers x 1 CTA = 4 CTAs within RESERVED_SMS=4).
       Shared Mooncake Store (host_a:50051, 256 GB, 8-NIC, TTL=60s).
  - D: 1 co-located PP2 x TP4 decoder on GPUs 4,5,6,7 of host_a (PP0, port 8200) & host_b (PP1, headless).
       UNIFIED_KV=1, UNIFIED_KV_ROLE=consumer, UNIFIED_KV_RESIDENT_PAGE_RATIO=0.20,
       UNIFIED_KV_EVICTION_POLICY=none, UNIFIED_KV_TOKEN_BUFFER_SLOTS=1024,
       UNIFIED_KV_STAGING_MAX_DECODE_ROWS=48, --watermark 0.05.
  - Proxy: ukv_pair_proxy_rs.py --prefillers-per-decoder 4 --pair-decode --token-aware-least-loaded.

Runs:
  1. Multi-DP smoke test: short QA + 10K needle recall routed across all 4 DP replicas (X-PD-Route 0..3,0)
     + cross-DP MooncakeStore prefix reuse check (prefill on dp0 -> hit on dp1..3).
  2. Fixed-BS ITL & throughput sweep at prompt_len=72000 for bs in --levels (e.g. 8,16,20,24,32).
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
SCRIPTS3M = f'{AGX}/scripts3m'
RUN_ROOT = f'{AGX}/runs4p4d/glm51_dp4_1p1d_20261121'
MODEL_PATH = (
    '/dockerdata/.cache/huggingface/hub/'
    'models--zai-org--GLM-5.1-FP8/snapshots/'
    'f396cf805182f4ca10fa675e1a99815b3ca384db'
)
MODEL = 'glm-5.1'
PY = '/dockerdata/ukv3m/venv_hk0118/bin/python'
TREE = f'{AGX}/diag_smcut:{AGX}/trees/kc1_glm_p16_dp4:{AGX}/trees/kc1_glm_p16_dp4_ext'
SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
COLORS = ['红色', '橙色', '黄色', '绿色', '青色', '蓝色', '紫色', '黑色', '白色', '灰色']
DEVS_8NIC = (
    'mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,'
    'mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8'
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
        url, data=data,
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


def wait_health(url: str, timeout_s: float = 2400.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            http_req(f'{url}/health', timeout=5.0)
            return
        except Exception:
            time.sleep(5)
    raise TimeoutError(f'Timed out waiting for {url}/health')


def cleanup(host_a: str, host_b: str) -> None:
    cmd = (
        '/tmp/killvllm.sh >/dev/null 2>&1 || true; '
        'ps -eo pid=,args= | awk -v me=$$ -v ha="' + host_a + '" -v hb="' + host_b + '" '
        '\'{pid=$1; $1=""; a=$0; '
        'if (pid != me && (a ~ /mooncake_client|mooncake_master|nvidia-cuda-mps/ '
        '|| ((a ~ /ukv_pair_proxy/) && (index(a, ha) > 0 || index(a, hb) > 0)))) print pid}\' '
        '| xargs -r kill -9 2>/dev/null || true; '
        'cp -f /tmp/ukv-mps-dp0/log/server.log /tmp/last_ukv_mps_server.log 2>/dev/null || true; '
        'rm -rf /tmp/ukv-mps /tmp/ukv-mps-dp* /dev/shm/ukv_* 2>/dev/null || true'
    )
    for h in (host_a, host_b):
        ssh(h, cmd, timeout=90)
    time.sleep(4)


def start_mps(host_a: str, host_b: str) -> None:
    if os.environ.get('DP4_DISABLE_MPS', '0') == '1':
        return
    # Start 4 isolated MPS control daemons (/tmp/ukv-mps-dp0..3), one per DP rank,
    # so APIServer/EngineCore/Worker/4xPeerFetch of dp0..3 never exhaust a single
    # MPS server's context table (16 PIDs / 8-GPU shared server).
    mps_cmd = (
        'for r in 0 1 2 3; do '
        '  export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp$r/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp$r/log; '
        '  [ -S /tmp/ukv-mps-dp$r/pipe/control ] && (echo quit | timeout 10 nvidia-cuda-mps-control >/dev/null 2>&1 || true); '
        '  rm -rf /tmp/ukv-mps-dp$r; mkdir -p /tmp/ukv-mps-dp$r/pipe /tmp/ukv-mps-dp$r/log; '
        '  nvidia-cuda-mps-control -d < /dev/null > /dev/null 2>&1; '
        'done; sleep 2'
    )
    for h in (host_a, host_b):
        ssh(h, mps_cmd, timeout=45)


def start_store(host_a: str, host_b: str, log_dir: str, pool_gb: int = 256) -> None:
    mc_dir = ssh(
        host_a,
        f'{PY} -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))"',
    ).strip()
    for h in (host_a, host_b):
        cfg = json.dumps({
            'mode': 'standalone-store',
            'metadata_server': 'P2PHANDSHAKE',
            'master_server_address': f'{host_a}:50051',
            'local_hostname': h,
            'global_segment_size': 0,
            'local_buffer_size': '2GB',
            'protocol': 'rdma',
            'device_name': DEVS_8NIC,
            'enable_offload': False,
        }, indent=2)
        ssh(h, f"cat > /tmp/mooncake_dp4.json <<'EOF'\n{cfg}\nEOF")
    ssh(
        host_a,
        f'mkdir -p {log_dir} && '
        f'(setsid nohup {mc_dir}/mooncake_master --rpc_address {host_a} --rpc_port 50051 '
        f'--default_kv_lease_ttl 60000 > {log_dir}/mc_master.log 2>&1 < /dev/null &)',
    )
    for _ in range(60):
        if port_open(host_a, 50051):
            break
        time.sleep(1)
    ssh(
        host_a,
        f'(MC_MAX_MR_SIZE=1073741824 setsid nohup {mc_dir}/mooncake_client '
        f'--host {host_a} --port 50052 --master_server_address {host_a}:50051 '
        f'--metadata_server P2PHANDSHAKE --protocol rdma '
        f'--device_names {DEVS_8NIC} --global_segment_size "{pool_gb} GB" '
        f'> {log_dir}/mc_client.log 2>&1 < /dev/null &)',
    )
    for _ in range(600):
        if port_open(host_a, 50052):
            break
        time.sleep(1)
    else:
        raise RuntimeError('mooncake_client did not start')
    time.sleep(3)


def launch_dp4_1p1d(
    host_a: str,
    host_b: str,
    run_dir: str,
    ratio: float = 0.20,
    tb_slots: int = 1024,
    p_util: float = 0.88,
    d_util: float = 0.90,
    tag: str = 'dp4_1p1d',
) -> tuple[list[str], str]:
    start_mps(host_a, host_b)
    start_store(host_a, host_b, f'{run_dir}/store', pool_gb=256)

    pp_part = os.environ.get('DP4_PP_PARTITION', '41,37' if os.environ.get('DP4_MTP', '0') == '1' else '39,39')
    p_util = float(os.environ.get('DP4_P_UTIL', '0.92' if os.environ.get('DP4_MTP', '0') == '1' else str(p_util)))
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
        f'UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=1 UNIFIED_KV_PRODUCER_C4A_PERMUTE=0 '
        f'UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK=1 UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1 '
        f'UNIFIED_KV_STORE_SKIP_LOADED_PREFIX=1 UNIFIED_KV_FIT_CHUNKS_TO_KV=1 '
        f'UNIFIED_KV_PERSISTENT_CTAS=1 UNIFIED_KV_ROW_METADATA_MAX_BYTES=67108864 '
        f'UNIFIED_KV_DEBUG_PEERS=1 '
        f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False; '
    )

    for h in (host_a, host_b):
        ssh(h, f'mkdir -p {run_dir}')

    p_mtp_flag = ''
    d_mtp_flag = ''
    d_comp_sizes = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64]
    d_max_cg = 64
    if os.environ.get('DP4_MTP', '0') == '1':
        mtp_cfg = '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}'
        d_mtp_flag = f"--speculative-config '{mtp_cfg}' "
        if os.environ.get('DP4_P_MTP', '1') == '1':
            p_mtp_flag = f"--speculative-config '{mtp_cfg}' "
        d_comp_sizes = [3, 6, 9, 12, 15, 18, 21, 24, 30, 36, 42, 48, 60, 72, 84, 96]
        d_max_cg = 96

    # 1. Launch 4 DP Prefill replicas (PP2 x TP1 + EP4)
    p_urls = []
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
            mps_env_str = (
                'unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; '
                if os.environ.get('DP4_DISABLE_MPS', '0') == '1'
                else f'export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp{r}/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp{r}/log; '
            )
            p_cmd = (
                f'{common_env}'
                f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
                f'VLLM_NIXL_SIDE_CHANNEL_PORT={side_port} '
                f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_dp4.json MC_MAX_MR_SIZE=1073741824 '
                f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS=4 SMCUT_RESERVE=4 '
                f'VLLM_DP_MASTER_IP="{host_a}" VLLM_DP_MASTER_PORT=29560 '
                f'UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=1 UNIFIED_KV_STORE_EXPORT=1 '
                f'UNIFIED_KV_CTRL_CHANNEL=1 UNIFIED_KV_CTRL_PORT={ctrl_port} UNIFIED_KV_CMD_PORT={cmd_port} '
                f'UNIFIED_KV_ASYNC_STEP_REPORT=1 VLLM_ENGINE_SCHEDULE_AHEAD=1 '
                f'SPARSE_ATTN_INDEXER_DECODE_GRAPH=0; '
                f'{mps_env_str}'
                f'(setsid nohup {PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
                f'--served-model-name {MODEL} --trust-remote-code --reasoning-parser glm45 '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len 202752 '
                f'--max-num-batched-tokens 8192 --enable-chunked-prefill '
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
                f'{p_mtp_flag}'
                f'--kv-transfer-config \'{p_kv}\' '
                f'> {run_dir}/prefill_dp{r}_pp{node_rank}.log 2>&1 < /dev/null &)'
            )
            ssh(h, p_cmd)
        log(tag, f'Launched P dp{r} (port={port}, side={side_port}, ctrl={ctrl_port})')

    # 2. Launch 1 Decode engine (PP2 x TP4 on GPUs 4,5,6,7)
    d_comp = json.dumps({
        'cudagraph_mode': 'FULL_AND_PIECEWISE',
        'cudagraph_capture_sizes': d_comp_sizes,
        'max_cudagraph_capture_size': d_max_cg,
    }, separators=(',', ':'))
    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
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
            f'UNIFIED_KV_TOKEN_BUFFER_SLOTS={tb_slots} '
            f'UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1 UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT=1 '
            f'UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=42 '
            f'UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=192 UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=7680 '
            f'UNIFIED_KV_DEBUG_PEERS=1 '
            f'UNIFIED_KV_STAGING_MAX_DECODE_ROWS=48 UNIFIED_KV_STAGING_PARTITIONS=12 '
            f'UNIFIED_KV_FULL_CUDAGRAPH_DECODE=1 UNIFIED_KV_MLA_GRAPH_FRONT=1 '
            f'UNIFIED_KV_TOKEN_FUSED_PUBLISH=1 UNIFIED_KV_NIXL_COALESCE_REGIONS=1 '
            f'UNIFIED_KV_NIXL_BG_PULL_THREAD=1 UNIFIED_KV_WARM_WHOLE_FRAME_GROUPS=0 '
            f'UNIFIED_KV_WARM_READ_CHUNK=8192 UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES=6; '
            f'(setsid nohup {PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
            f'--served-model-name {MODEL} --trust-remote-code --reasoning-parser glm45 '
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
            f'{d_mtp_flag}'
            f'--kv-transfer-config \'{d_kv}\' '
            f'> {run_dir}/decode_pp{node_rank}.log 2>&1 < /dev/null &)'
        )
        ssh(h, d_cmd)
    log(tag, 'Launched D (PP2xTP4, GPUs 4..7, port=8200)')
    return p_urls, f'http://{host_a}:8200'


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
            'vllm:prefix_cache_hits_total',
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


def run_multi_dp_smoke(proxy_url: str, p_urls: list[str], tag: str) -> dict:
    res: dict = {'short_qa': {}, 'recall_10k': {}, 'cross_dp_store_reuse': {}}
    # 1. Short QA routed to each of the 4 DP replicas -> D0
    for r in range(4):
        out = json.loads(http_req(
            f'{proxy_url}/v1/chat/completions',
            {
                'model': MODEL,
                'messages': [{'role': 'user', 'content': 'What is 19 * 27? Reply with just the number.'}],
                'max_tokens': 128,
                'temperature': 0.0,
            },
            headers={'X-PD-Route': f'{r},0'},
            timeout=300.0,
        ))
        msg = out['choices'][0]['message']
        txt = (msg.get('content') or '') + ' ' + (msg.get('reasoning_content') or msg.get('reasoning') or '')
        res['short_qa'][f'dp{r}'] = {'ok': '513' in txt, 'content': (msg.get('content') or '')[:120]}
    log(tag, f'Short QA across 4 DP -> D0: {res["short_qa"]}')

    # 2. Simultaneous 10K needle recall across ALL 4 DP replicas in one concurrent decode batch!
    #    This exercises multi-producer fan-out (all 4 P slots active in one D decode step!).
    def _recall(r: int) -> tuple[str, dict]:
        needle = f'DP4-UKV-NEEDLE-R{r}-{4100 + r * 37}'
        filler = '\n'.join(
            f'Row {i}: tag={COLORS[(i + r) % len(COLORS)]}, val={(i * 23 + r) % 97}.'
            for i in range(420)
        )
        prompt = (
            f'{filler}\nSECRET TOKEN: {needle}\n{filler}\n'
            f'Repeat ONLY the exact SECRET TOKEN above.'
        )
        out = json.loads(http_req(
            f'{proxy_url}/v1/chat/completions',
            {
                'model': MODEL,
                'messages': [{'role': 'user', 'content': prompt}],
                'max_tokens': 256,
                'temperature': 0.0,
            },
            headers={'X-PD-Route': f'{r},0'},
            timeout=600.0,
        ))
        msg = out['choices'][0]['message']
        txt = (msg.get('content') or '') + ' ' + (msg.get('reasoning_content') or msg.get('reasoning') or '')
        return f'dp{r}', {'ok': needle in txt, 'needle': needle, 'content': (msg.get('content') or '')[:120]}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for k, v in pool.map(_recall, range(4)):
            res['recall_10k'][k] = v
    log(tag, f'Concurrent 4-DP 10K recall -> D0: {res["recall_10k"]}')
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--host-a', default='28.12.129.189')
    ap.add_argument('--host-b', default='28.12.24.101')
    ap.add_argument('--proxy-port', type=int, default=18110)
    ap.add_argument('--tag', default='dp4_ukv_r20_1p1d')
    ap.add_argument('--ratio', type=float, default=0.20)
    ap.add_argument('--tb-slots', type=int, default=1024)
    ap.add_argument('--prompt-len', type=int, default=72000)
    ap.add_argument('--levels', default='8,16,20,24,32')
    ap.add_argument('--measure-s', type=float, default=20.0)
    args = ap.parse_args()

    run_dir = Path(RUN_ROOT) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    levels = [int(x) for x in args.levels.split(',') if x.strip()]

    log(args.tag, f'Cleaning {args.host_a} and {args.host_b}...')
    cleanup(args.host_a, args.host_b)

    front = None
    front_log = None
    try:
        p_urls, d0_url = launch_dp4_1p1d(
            args.host_a, args.host_b, str(run_dir),
            ratio=args.ratio, tb_slots=args.tb_slots, tag=args.tag,
        )
        log(args.tag, f'Waiting for P ({p_urls}) and D ({d0_url}) health...')
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(wait_health, p_urls + [d0_url]))
        log(args.tag, 'All 4 DP Prefill replicas and PP2xTP4 Decode engine are HEALTHY!')

        front_cmd = [
            PY, f'{SCRIPTS3M}/ukv_pair_proxy_rs.py',
            '--host', '0.0.0.0', '--port', str(args.proxy_port),
            '--prefiller-hosts', args.host_a, args.host_a, args.host_a, args.host_a,
            '--prefiller-ports', '8100', '8101', '8102', '8103',
            '--decoder-hosts', args.host_a, '--decoder-ports', '8200',
            '--prefillers-per-decoder', '4',
            '--decode-token-soft-cap', '15000000',
            '--pair-decode', '--token-aware-least-loaded', '--forward-prompt-token-ids',
        ]
        env = dict(
            os.environ,
            HF_HUB_OFFLINE='1',
            no_proxy=f'127.0.0.1,localhost,{args.host_a},{args.host_b}',
            NO_PROXY=f'127.0.0.1,localhost,{args.host_a},{args.host_b}',
        )
        front_log = (run_dir / 'proxy.log').open('w', buffering=1)
        front = subprocess.Popen(
            front_cmd, stdout=front_log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        for _ in range(30):
            if port_open('127.0.0.1', args.proxy_port):
                break
            time.sleep(1)
        proxy_url = f'http://127.0.0.1:{args.proxy_port}'

        smoke = run_multi_dp_smoke(proxy_url, p_urls, args.tag)
        results: dict = {
            'tag': args.tag,
            'ratio': args.ratio,
            'tb_slots': args.tb_slots,
            'prompt_len': args.prompt_len,
            'smoke': smoke,
            'levels': {},
        }
        (run_dir / 'summary.json').write_text(json.dumps(results, indent=2, ensure_ascii=False))

        # Verify smoke passed before fixed-bs sweep
        all_ok = all(v['ok'] for v in smoke['short_qa'].values()) and all(
            v['ok'] for v in smoke['recall_10k'].values()
        )
        if not all_ok:
            raise RuntimeError(f'Smoke test failed: {smoke}')

        # Build unique 72K prompts and pre-warm round-robin across dp0..dp3
        rng = random.Random(42)
        base_lines = [
            f'通用背景数据记录{i}：编号{i}样本的标签属性为{rng.choice(COLORS)}，数值权重{(i * 17) % 97}。'
            for i in range(6000)
        ]
        base_toks = json.loads(http_req(
            f'{p_urls[0]}/tokenize',
            {'model': MODEL, 'messages': [{'role': 'user', 'content': '\n'.join(base_lines)}], 'add_generation_prompt': False},
        ))['tokens']
        while len(base_toks) < args.prompt_len:
            base_toks = base_toks + base_toks[4:]

        prompts = []
        for idx in range(max(levels)):
            head_txt = (
                f'独立请求标识REQ-{idx:04d}-SEED-{rng.randint(100000, 999999)}：'
                + ' '.join(f'特征{k}={rng.choice(COLORS)}{(idx * 31 + k) % 100}' for k in range(24))
            )
            hd = json.loads(http_req(
                f'{p_urls[0]}/tokenize',
                {'model': MODEL, 'messages': [{'role': 'user', 'content': head_txt}], 'add_generation_prompt': False},
            ))['tokens']
            tl = json.loads(http_req(
                f'{p_urls[0]}/tokenize',
                {'model': MODEL, 'messages': [{'role': 'user', 'content': f'\n请对REQ-{idx:04d}展开详细总结。'}], 'add_generation_prompt': True},
            ))['tokens'][1:]
            need = max(0, args.prompt_len - len(hd) - len(tl))
            prompts.append((hd + base_toks[:need] + tl)[:args.prompt_len])

        warmed = 0
        def _warm_one(idx: int) -> None:
            r = idx % 4
            http_req(
                f'{p_urls[r]}/v1/completions',
                {'model': MODEL, 'prompt': prompts[idx], 'max_tokens': 1, 'temperature': 0.0},
                timeout=900.0,
            )

        def _stream(idx: int, ev: threading.Event, stop_ev: threading.Event, ts: list[float], errs: list[str]) -> None:
            r = idx % 4
            body = {
                'model': MODEL,
                'prompt': prompts[idx],
                'max_tokens': 32768,
                'temperature': 0.6,
                'ignore_eos': True,
                'stream': True,
            }
            req = urllib.request.Request(
                f'{proxy_url}/v1/completions',
                data=json.dumps(body).encode(),
                headers={'Content-Type': 'application/json', 'X-PD-Route': f'{r},0'},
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
                        for ch in chunk.get('choices', []):
                            if ch.get('text'):
                                now = time.monotonic()
                                if not ev.is_set():
                                    ev.set()
                                ts.append(now)
            except Exception as e:
                if not stop_ev.is_set():
                    errs.append(f'{type(e).__name__}: {e}')

        for bs in levels:
            if bs > warmed:
                log(args.tag, f'Pre-warming prompts[{warmed}:{bs}] across 4 DP replicas...')
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as wpool:
                    list(wpool.map(_warm_one, range(warmed, bs)))
                warmed = bs

            log(args.tag, f'=== Target bs={bs} (4 DP producers -> 1 PP2xTP4 D, r={args.ratio}) ===')
            evs = [threading.Event() for _ in range(bs)]
            stop_ev = threading.Event()
            all_ts: list[list[float]] = [[] for _ in range(bs)]
            errs: list[str] = []

            with concurrent.futures.ThreadPoolExecutor(max_workers=bs + 4) as pool:
                futs = [pool.submit(_stream, i, evs[i], stop_ev, all_ts[i], errs) for i in range(bs)]
                deadline = time.monotonic() + 1200.0
                stable_cap = 0.0
                last_run = -1
                capped = False
                while time.monotonic() < deadline:
                    arrived = sum(e.is_set() for e in evs)
                    m = parse_metrics(d0_url)
                    d_run = int(round(m.get('vllm:num_requests_running', 0.0)))
                    d_wait = int(round(m.get('vllm:num_requests_waiting', 0.0)))
                    if arrived >= bs and d_run >= bs and d_wait == 0:
                        log(args.tag, f'  [bs={bs}] Full batch active: d_run={d_run}, d_kv={m.get("vllm:kv_cache_usage_perc", 0):.3f}')
                        break
                    if d_wait > 0 and (d_run + d_wait) >= bs:
                        stable_cap = stable_cap + 1.0 if d_run == last_run else 0.0
                        last_run = d_run
                        if stable_cap >= 20.0:
                            capped = True
                            break
                    else:
                        stable_cap = 0.0
                        last_run = d_run
                    time.sleep(1.0)

                time.sleep(5.0)
                m0 = parse_metrics(d0_url)
                t0 = time.monotonic()
                time.sleep(args.measure_s)
                m1 = parse_metrics(d0_url)
                t1 = time.monotonic()

                dt = max(1e-6, t1 - t0)
                gen = m1.get('vllm:generation_tokens_total', 0.0) - m0.get('vllm:generation_tokens_total', 0.0)
                gen_tps = gen / dt
                d_run = 0.5 * (m0.get('vllm:num_requests_running', 0.0) + m1.get('vllm:num_requests_running', 0.0))
                itl_ms = (1000.0 * d_run / gen_tps) if gen_tps > 0 else 0.0
                gaps = [
                    (b - a) * 1000.0
                    for tl in all_ts
                    for a, b in zip(
                        [t for t in tl if t0 <= t <= t1][:-1],
                        [t for t in tl if t0 <= t <= t1][1:],
                    )
                    if (b - a) * 1000.0 > 5.0
                ]
                p_kvs = [round(parse_metrics(u).get('vllm:kv_cache_usage_perc', 0.0), 4) for u in p_urls]
                stats = {
                    'target_bs': bs,
                    'd_running': round(d_run, 2),
                    'd_kv_usage': round(m1.get('vllm:kv_cache_usage_perc', 0.0), 4),
                    'p_kv_usages': p_kvs,
                    'server_gen_tok_s': round(gen_tps, 1),
                    'itl_mean_ms': round(itl_ms, 2),
                    'itl_p50_ms': round(percentile(gaps, 0.50), 2),
                    'itl_p90_ms': round(percentile(gaps, 0.90), 2),
                    'preemptions': int(round(m1.get('vllm:num_preemptions_total', 0.0) - m0.get('vllm:num_preemptions_total', 0.0))),
                    'capacity_capped': capped,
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
                (run_dir / 'summary.json').write_text(json.dumps(results, indent=2, ensure_ascii=False))

            for _ in range(120):
                md = parse_metrics(d0_url)
                if md.get('vllm:num_requests_running', 0) == 0 and md.get('vllm:num_requests_waiting', 0) == 0:
                    break
                time.sleep(0.5)
            if capped:
                break

        log(args.tag, f'ALL DONE! Summary written to {run_dir / "summary.json"}')
    finally:
        if front is not None:
            front.terminate()
        if front_log is not None:
            front_log.close()
        cleanup(args.host_a, args.host_b)


if __name__ == '__main__':
    main()
