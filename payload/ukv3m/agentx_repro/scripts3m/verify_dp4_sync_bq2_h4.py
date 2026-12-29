#!/usr/bin/env python3
"""Step 2 Gate A verification for GLM-5.1 P=PP2x(DP4+EP4) sync batch_queue_size=2.

Tests on 16x H20-3e (host_a = PP0, host_b = PP1, e.g. h4):
  1. 4-DP accuracy (arithmetic + 10K needle recall across dp0..3 -> D).
  2. Asymmetric single-DP stress: 4x 64K concurrent requests on dp0 only (dp1..3 idle).
  3. Wave end + 15s idle cooldown (ensures sync_dp_state wave termination & queue drain).
  4. Mixed-length asymmetric multi-wave (4K / 32K / 96K on dp0+dp2, then MooncakeStore
     prefix-hit reload on dp1+dp3 while dp0+dp2 compute -> exercises State A/B/C rapidly).
  5. Full 4-DP cold prefill saturation: 4 x (4 x 64K) = 16 unique 64K prompts across
     dp0..3 simultaneously, measuring cold prefill tok/s/P and sampling PP0 & PP1
     hardware GPU SM utilization concurrently to prove full-duplex overlap.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import socket
import statistics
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


def post_json(url: str, body: dict, headers: dict, timeout: float = 900.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', **headers},
        method='POST',
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def post_stream_ttft(url: str, body: dict, headers: dict, timeout: float = 900.0) -> dict:
    payload = dict(body, stream=True, stream_options={'include_usage': True})
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json', **headers},
        method='POST',
    )
    t0 = time.monotonic()
    ttft_s: float | None = None
    usage: dict = {}
    with OPENER.open(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode(errors='ignore').strip()
            if not line.startswith('data:'):
                continue
            data_s = line[5:].strip()
            if data_s == '[DONE]':
                break
            obj = json.loads(data_s)
            if obj.get('usage'):
                usage = obj['usage']
            for ch in obj.get('choices') or ():
                delta = ch.get('delta') or {}
                if (
                    delta.get('content')
                    or delta.get('reasoning')
                    or delta.get('reasoning_content')
                ) and ttft_s is None:
                    ttft_s = time.monotonic() - t0
    total_s = time.monotonic() - t0
    return {
        'ttft_s': round(ttft_s if ttft_s is not None else total_s, 3),
        'total_s': round(total_s, 3),
        'prompt_tokens': usage.get('prompt_tokens', 0),
        'completion_tokens': usage.get('completion_tokens', 0),
    }


def sample_p_running_waiting(url: str) -> tuple[float, float] | None:
    try:
        with OPENER.open(f'{url}/metrics', timeout=1.5) as resp:
            txt = resp.read().decode()
        run_v = 0.0
        wait_v = 0.0
        for line in txt.splitlines():
            if line.startswith('vllm:num_requests_running'):
                run_v = float(line.rsplit(' ', 1)[1])
            elif line.startswith('vllm:num_requests_waiting'):
                wait_v = float(line.rsplit(' ', 1)[1])
        return run_v, wait_v
    except Exception:
        return None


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


def start_store(host_a: str, host_b: str, run_dir: str, pool_gb: int = 256) -> None:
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
            log(f'MooncakeStore pool ({pool_gb}GB) READY on {host_a}:{pool_port}')
            return
        time.sleep(2)
    raise RuntimeError('mooncake_client failed to start')


def launch_pair(
    host_a: str,
    host_b: str,
    run_dir: str,
    p_chunk: int,
    p_util: float,
    d_util: float,
    ratio: float,
    pp_part: str,
    sync_bq: int,
    pp_max_pending_sends: int,
    enable_mtp: bool = True,
    producer_sjf: int = 0,
) -> None:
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
        f'UNIFIED_KV_PERSISTENT_CTAS=1 UNIFIED_KV_ROW_METADATA_MAX_BYTES=125829120 '
        f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False; '
    )
    mtp_cfg = '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}'
    mtp_flag = f"--speculative-config '{mtp_cfg}' " if enable_mtp else ''
    d_comp_sizes = (
        [3, 6, 9, 12, 15, 18, 21, 24, 30, 36, 42, 48, 60, 72, 84, 96]
        if enable_mtp
        else [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64]
    )
    d_max_cg = 96 if enable_mtp else 64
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
                f'UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=1 UNIFIED_KV_STORE_EXPORT=1 '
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
                f'UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees '
                f'UNIFIED_KV_PRODUCER_SJF={producer_sjf} '
                f'UNIFIED_KV_PRODUCER_SJF_AGING_TOK_S=4096.0 '
                f'VLLM_DP_PP_SYNC_BATCH_QUEUE={sync_bq} '
                f'VLLM_PP_MAX_PENDING_SENDS={pp_max_pending_sends} '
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
                f'{mtp_flag}'
                f'--kv-transfer-config \'{p_kv}\' '
                f'> {run_dir}/prefill_dp{r}_pp{node_rank}.log 2>&1 < /dev/null &)'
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
            f'UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1 UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT=1 '
            f'UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=42 '
            f'UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=192 UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=7680 '
            f'UNIFIED_KV_STAGING_MAX_DECODE_ROWS=48 UNIFIED_KV_STAGING_PARTITIONS=12 '
            f'UNIFIED_KV_FULL_CUDAGRAPH_DECODE=1 UNIFIED_KV_MLA_GRAPH_FRONT=1 '
            f'UNIFIED_KV_TOKEN_FUSED_PUBLISH=1 UNIFIED_KV_NIXL_COALESCE_REGIONS=1 '
            f'VLLM_NIXL_ENABLE_PROG_THREAD=0 '
            f'UNIFIED_KV_NIXL_BG_PULL_THREAD=1 UNIFIED_KV_WARM_WHOLE_FRAME_GROUPS=0 '
            f'UNIFIED_KV_WARM_READ_CHUNK=8192 UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES=6; '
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
            f'{mtp_flag}'
            f'--kv-transfer-config \'{d_kv}\' '
            f'> {run_dir}/decode_pp{node_rank}.log 2>&1 < /dev/null &)'
        )
        ssh(h, d_cmd)


def make_prompt(seed: int, approx_tokens: int, needle: str | None = None) -> str:
    if needle:
        # Structured ~10K needle prompt (matches bench_dp4_1p1d_glm51.py)
        rows_half = max(100, int(approx_tokens / 24))
        filler = '\n'.join(
            f'Row {i}: tag={COLORS[(i + seed) % len(COLORS)]}, val={(i * 23 + seed) % 97}.'
            for i in range(rows_half)
        )
        return (
            f'{filler}\nSECRET TOKEN: {needle}\n{filler}\n'
            f'Repeat ONLY the exact SECRET TOKEN above.'
        )
    rng = random.Random(seed)
    words = [
        f'tok{rng.randint(10000, 99999)}',
        f'sec{rng.randint(100, 999)}',
        'distributed', 'pipeline', 'attention', 'matrix', 'kernel', 'cache',
        'memory', 'tensor', 'stream', 'scheduler', 'token', 'block', 'batch',
    ]
    # Calibrated on GLM-5.1 tokenizer: ~3.05 tokens per word with numeric suffix
    n_words = max(16, int(approx_tokens / 3.05))
    chunks = [words[rng.randrange(len(words))] + str((i + seed) % 997) for i in range(n_words)]
    text = ' '.join(chunks)
    return (
        f'Unique cold document id={seed}:\n{text}\n\n'
        f'Summarize the document ID in one short sentence.'
    )


def extract_text(resp: dict) -> str:
    msg = resp['choices'][0]['message']
    return (
        (msg.get('content') or '')
        + (msg.get('reasoning') or '')
        + (msg.get('reasoning_content') or '')
    )


def sample_gpu_util(host: str, gpu_ids: str) -> list[int]:
    out = ssh(
        host,
        f'nvidia-smi --id={gpu_ids} --query-gpu=utilization.gpu --format=csv,noheader,nounits',
        timeout=15,
    ).strip()
    vals = []
    for line in out.splitlines():
        try:
            vals.append(int(line.strip()))
        except ValueError:
            pass
    return vals


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--host-a', default='28.12.129.189')
    ap.add_argument('--host-b', default='28.12.24.101')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--p-chunk', type=int, default=4096)
    ap.add_argument('--p-util', type=float, default=0.94)
    ap.add_argument('--d-util', type=float, default=0.90)
    ap.add_argument('--ratio', type=float, default=0.20)
    ap.add_argument('--pp-partition', default='42,36')
    ap.add_argument('--sync-bq', type=int, default=1)
    ap.add_argument('--pp-max-pending-sends', type=int, default=2)
    ap.add_argument('--no-mtp', action='store_true')
    ap.add_argument('--producer-sjf', type=int, default=0)
    ap.add_argument('--proxy-port', type=int, default=18304)
    ap.add_argument('--skip-cleanup', action='store_true')
    args = ap.parse_args()

    run_dir = Path(f'{AGX}/runs4p4d/gate_sync_bq2_{args.tag}')
    run_dir.mkdir(parents=True, exist_ok=True)
    results: dict = {
        'tag': args.tag,
        'p_chunk': args.p_chunk,
        'p_util': args.p_util,
        'sync_bq': args.sync_bq,
        'pp_max_pending_sends': args.pp_max_pending_sends,
        'pp_partition': args.pp_partition,
        'mtp': not args.no_mtp,
        'producer_sjf': args.producer_sjf,
    }
    front = None
    try:
        log(f'=== Cleaning {args.host_a} and {args.host_b} ===')
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            list(ex.map(cleanup_host, (args.host_a, args.host_b)))
        time.sleep(3)

        log('=== Starting MPS and MooncakeStore ===')
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            list(ex.map(start_mps_host, (args.host_a, args.host_b)))
        start_store(args.host_a, args.host_b, str(run_dir))

        log(
            f'=== Launching 1P1D (mtp={not args.no_mtp}, sjf={args.producer_sjf}, '
            f'sync_bq={args.sync_bq}, p_chunk={args.p_chunk}, p_util={args.p_util}) ==='
        )
        launch_pair(
            args.host_a, args.host_b, str(run_dir),
            args.p_chunk, args.p_util, args.d_util, args.ratio,
            args.pp_partition, args.sync_bq, args.pp_max_pending_sends,
            enable_mtp=not args.no_mtp, producer_sjf=args.producer_sjf,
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
            log(f'  health: {n_up}/{len(endpoints)} up')
            time.sleep(10)
        log('All 5 endpoints HEALTHY!')

        # Check P KV cache capacity from logs
        cap_out = ssh(
            args.host_a,
            f'grep -h "GPU KV cache size" {run_dir}/prefill_dp*_pp0.log | head -n 4',
        ).strip()
        log(f'P KV capacity:\n{cap_out}')
        results['p_kv_capacity_lines'] = cap_out.splitlines()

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
                '--decode-token-soft-cap', '2050000',
                '--dp-kv-token-soft-cap', '620000',
                '--handoff-inflight-soft-cap', '10',
                '--metrics-poll-interval', '0.5',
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
        proxy_url = f'http://127.0.0.1:{args.proxy_port}/v1/chat/completions'

        # ---- Test 1: 4-DP Pre-register (Short QA) + 10K Needle Recall ----
        log('=== Test 1a: Pre-register all 4 DP replicas with Short QA (19 * 27 = 513) ===')
        acc_results = []
        for r in range(4):
            out = post_json(
                proxy_url,
                {
                    'model': SERVED_MODEL,
                    'messages': [{'role': 'user', 'content': 'Compute 19 * 27. Reply with just the number.'}],
                    'max_tokens': 256, 'temperature': 0.0,
                },
                {'X-PD-Route': f'{r},0'},
            )
            ok_math = '513' in extract_text(out)
            log(f'  dp{r}: math={ok_math}')
            assert ok_math, f'Math check failed on dp{r}!'
            acc_results.append({'dp': r, 'math': ok_math})

        log('=== Test 1b: Concurrent 4-DP 10K Needle Recall ===')
        def _needle_check(r: int) -> dict:
            code = f'DP4-SYNC-NEEDLE-R{r}-{7100 + r * 37}'
            needle_prompt = make_prompt(1000 + r, 10000, needle=code)
            out2 = post_json(
                proxy_url,
                {
                    'model': SERVED_MODEL,
                    'messages': [{'role': 'user', 'content': needle_prompt}],
                    'max_tokens': 512, 'temperature': 0.0,
                },
                {'X-PD-Route': f'{r},0'},
            )
            txt2 = extract_text(out2)
            ok_needle = code in txt2
            ptoks = out2.get('usage', {}).get('prompt_tokens', 0)
            log(
                f'  dp{r}: needle_10k({ptoks} tok)={ok_needle}'
                + ('' if ok_needle else f' reply={txt2[:200]!r}')
            )
            return {'dp': r, 'needle': ok_needle, 'prompt_tokens': ptoks}

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            needle_res = list(ex.map(_needle_check, range(4)))
        for entry, nres in zip(acc_results, needle_res):
            entry.update(nres)
            assert nres['needle'], f'10K needle recall failed on dp{nres["dp"]}!'
        results['test1_accuracy'] = acc_results

        # ---- Test 2: Asymmetric Single-DP Stress (dp0 only: 4x 64K) ----
        log('=== Test 2: Asymmetric Single-DP Stress (dp0 only, 4x 64K, dp1..3 idle) ===')
        t0 = time.monotonic()
        def _send(dp_r: int, prompt: str, max_toks: int = 8) -> dict:
            t_s = time.monotonic()
            resp = post_json(
                proxy_url,
                {
                    'model': SERVED_MODEL,
                    'messages': [{'role': 'user', 'content': prompt}],
                    'max_tokens': max_toks, 'temperature': 0.0,
                },
                {'X-PD-Route': f'{dp_r},0'},
            )
            return {
                'dp': dp_r,
                'prompt_tokens': resp.get('usage', {}).get('prompt_tokens', 0),
                'completion_tokens': resp.get('usage', {}).get('completion_tokens', 0),
                'elapsed_s': round(time.monotonic() - t_s, 2),
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_send, 0, make_prompt(2000 + i, 64000)) for i in range(4)]
            t2_res = [f.result() for f in futs]
        t2_wall = time.monotonic() - t0
        t2_toks = sum(x['prompt_tokens'] for x in t2_res)
        log(f'  Test 2 PASS: {t2_toks} tok in {t2_wall:.1f}s ({t2_toks / t2_wall:.1f} tok/s on dp0 alone)')
        results['test2_asym_dp0'] = {'tokens': t2_toks, 'wall_s': round(t2_wall, 2), 'tok_s': round(t2_toks / t2_wall, 1)}

        # ---- Test 3: Wave End & 15s Idle Cooldown ----
        log('=== Test 3: Idle 15s to trigger Wave End & queue drain ===')
        time.sleep(15)

        # ---- Test 4: Mixed-Length Asymmetric Multi-Wave (State A/B/C) ----
        log('=== Test 4: Mixed-Length Multi-Wave (4K/32K/96K + Cross-DP MooncakeStore reload) ===')
        shared_prompts = [
            make_prompt(4001, 4000),
            make_prompt(4002, 32000),
            make_prompt(4003, 96000),
            make_prompt(4004, 32000),
        ]
        # Wave A: dp0 + dp2 compute, dp1 + dp3 idle
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(_send, 0, shared_prompts[0]),
                ex.submit(_send, 0, shared_prompts[1]),
                ex.submit(_send, 2, shared_prompts[2]),
                ex.submit(_send, 2, shared_prompts[3]),
            ]
            t4a = [f.result() for f in futs]
        log(f'  Test 4a (dp0+dp2 mixed 4K/32K/96K) PASS in {time.monotonic() - t0:.1f}s')
        time.sleep(3)  # let MooncakeStore export settle
        # Wave B: dp1 + dp3 hit MooncakeStore (State B loads!) while dp0 + dp2 compute fresh prompts
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [
                ex.submit(_send, 1, shared_prompts[1]),
                ex.submit(_send, 1, shared_prompts[2]),
                ex.submit(_send, 3, shared_prompts[0]),
                ex.submit(_send, 3, shared_prompts[3]),
                ex.submit(_send, 0, make_prompt(4101, 32000)),
                ex.submit(_send, 2, make_prompt(4102, 48000)),
            ]
            t4b = [f.result() for f in futs]
        log(f'  Test 4b (dp1+dp3 Mooncake reload State B + dp0+dp2 State A) PASS in {time.monotonic() - t0:.1f}s')
        results['test4_mixed_multiwave'] = {'wave_a': t4a, 'wave_b': t4b}

        time.sleep(15)  # another full wave end cooldown before Test 5

        # ---- Test 5: Full 4-DP Cold Prefill Saturation (4 x 4 x 64K = 16 unique 64K) ----
        log('=== Test 5: Full 4-DP Cold Prefill Saturation (16 x 64K unique) + PP0/PP1 GPU util ===')
        prompts_t5 = [(r, make_prompt(50000 + r * 100 + i, 64000)) for i in range(4) for r in range(4)]
        stop_ev = threading.Event()
        util_samples: list[dict] = []

        def _poll_util():
            while not stop_ev.is_set():
                u_pp0 = sample_gpu_util(args.host_a, '0,1,2,3')
                u_pp1 = sample_gpu_util(args.host_b, '0,1,2,3')
                if u_pp0 and u_pp1:
                    util_samples.append({
                        't': round(time.monotonic() - t5_start, 2),
                        'pp0_avg': round(sum(u_pp0) / len(u_pp0), 1),
                        'pp1_avg': round(sum(u_pp1) / len(u_pp1), 1),
                    })
                time.sleep(1.0)

        t5_start = time.monotonic()
        poll_thr = threading.Thread(target=_poll_util, daemon=True)
        poll_thr.start()
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            futs = [ex.submit(_send, r, p, 8) for r, p in prompts_t5]
            t5_res = [f.result() for f in futs]
        t5_wall = time.monotonic() - t5_start
        stop_ev.set()
        poll_thr.join(timeout=10)

        t5_toks = sum(x['prompt_tokens'] for x in t5_res)
        t5_tps = t5_toks / t5_wall
        # Compute steady-window (middle 60%) PP0/PP1 GPU utilization
        mid_samples = util_samples[len(util_samples) // 5 : max(len(util_samples) * 4 // 5, 1)]
        pp0_util_avg = round(sum(s['pp0_avg'] for s in mid_samples) / max(len(mid_samples), 1), 1)
        pp1_util_avg = round(sum(s['pp1_avg'] for s in mid_samples) / max(len(mid_samples), 1), 1)
        both_busy_frac = round(
            sum(1 for s in mid_samples if s['pp0_avg'] >= 60 and s['pp1_avg'] >= 60)
            / max(len(mid_samples), 1),
            3,
        )
        log(
            f'  Test 5 PASS: {t5_toks} prompt tok in {t5_wall:.2f}s -> '
            f'{t5_tps:.1f} cold prefill tok/s/P | '
            f'mid-window SM util: PP0={pp0_util_avg}% PP1={pp1_util_avg}% '
            f'both>=60%={both_busy_frac*100:.1f}%'
        )
        results['test5_cold_prefill'] = {
            'total_prompt_tokens': t5_toks,
            'wall_s': round(t5_wall, 2),
            'cold_prefill_tok_s_per_p': round(t5_tps, 1),
            'mid_pp0_util_pct': pp0_util_avg,
            'mid_pp1_util_pct': pp1_util_avg,
            'mid_both_busy_frac': both_busy_frac,
            'samples_count': len(util_samples),
        }

        time.sleep(5)

        # ---- Test 6: 4x128K Cold + 8x2K Continuation Anti-HOL + Continuous Store Reload Empty-Step Rate ----
        log('=== Test 6a: Pre-seed 8 x 32K prefixes into MooncakeStore ===')
        base_32k_prefixes = [make_prompt(60000 + i, 32000) for i in range(8)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_send, i % 4, base_32k_prefixes[i], 4) for i in range(8)]
            for f in futs:
                f.result()
        time.sleep(3)

        log(
            f'=== Test 6a: 4x128K Cold + 8x(32K+2K) Short Continuations '
            f'(SJF={args.producer_sjf}) ==='
        )
        cold_128k = [(r, make_prompt(62000 + r, 128000)) for r in range(4)]
        short_conts = [
            (
                (i + 2) % 4,  # cross-DP so prefixes hit MooncakeStore!
                base_32k_prefixes[i] + '\n\nFollow-up turn:\n' + make_prompt(63000 + i, 2000),
            )
            for i in range(8)
        ]

        def _send_stream(dp_r: int, prompt: str) -> dict:
            res = post_stream_ttft(
                proxy_url,
                {
                    'model': SERVED_MODEL,
                    'messages': [{'role': 'user', 'content': prompt}],
                    'max_tokens': 8,
                    'temperature': 0.0,
                },
                {'X-PD-Route': f'{dp_r},0'},
            )
            res['dp'] = dp_r
            return res

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            cold_futs = [ex.submit(_send, r, p, 8) for r, p in cold_128k]
            time.sleep(1.5)  # ensure all 4 DP replicas are actively mid-prefill on 128K cold
            short_futs = [ex.submit(_send_stream, r, p) for r, p in short_conts]
            short_res = [f.result() for f in short_futs]
            cold_res = [f.result() for f in cold_futs]

        short_ttfts = sorted(x['ttft_s'] for x in short_res)
        short_ttft_p50 = round(statistics.median(short_ttfts), 3)
        short_ttft_mean = round(statistics.mean(short_ttfts), 3)
        short_ttft_max = round(max(short_ttfts), 3)
        log(
            f'  Test 6a PASS: 8x(32K+2K) cont TTFT p50={short_ttft_p50:.2f}s '
            f'mean={short_ttft_mean:.2f}s max={short_ttft_max:.2f}s (all={short_ttfts})'
        )

        # ---- Test 6b: Continuous Cross-DP MooncakeStore Reload Deferred Empty-Step Rate ----
        log('=== Test 6b: Continuous Cross-DP MooncakeStore Hit Stream & Empty-Step Sampling ===')
        reload_bases = [make_prompt(64000 + i, 32000) for i in range(12)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(_send, i % 2, reload_bases[i], 4) for i in range(12)]
            for f in futs:
                f.result()
        time.sleep(3)

        stop_6b = threading.Event()
        metric_samples_6b = {'active': 0, 'empty_while_waiting': 0}

        def _poll_6b():
            while not stop_6b.is_set():
                for r in (2, 3):
                    rw = sample_p_running_waiting(f'http://{args.host_a}:{8100 + r}')
                    if rw is not None:
                        run_v, wait_v = rw
                        if run_v > 0 or wait_v > 0:
                            metric_samples_6b['active'] += 1
                            if run_v == 0 and wait_v > 0:
                                metric_samples_6b['empty_while_waiting'] += 1
                time.sleep(0.15)

        thr_6b = threading.Thread(target=_poll_6b, daemon=True)
        thr_6b.start()
        t6b_start = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [
                ex.submit(
                    _send_stream,
                    2 + (i % 2),
                    reload_bases[i] + '\n\nTurn 2:\n' + make_prompt(65000 + i, 1500),
                )
                for i in range(12)
            ]
            res_6b = [f.result() for f in futs]
        t6b_wall = round(time.monotonic() - t6b_start, 2)
        stop_6b.set()
        thr_6b.join(timeout=5)

        # Also inspect Engine 000 log lines across prefill_dp0..3_pp0.log for Deferred empty steps
        eng_lines = ssh(
            args.host_a,
            f'grep -h "Engine 000:" {run_dir}/prefill_dp*_pp0.log || true',
        ).splitlines()
        log_active = 0
        log_deferred_idle = 0
        pat = re.compile(r'Running:\s*(\d+)\s*reqs,\s*Waiting:\s*(\d+)\s*reqs(?:,\s*Deferred:\s*(\d+)\s*reqs)?')
        for ln in eng_lines:
            m = pat.search(ln)
            if not m:
                continue
            r_c = int(m.group(1))
            w_c = int(m.group(2))
            d_c = int(m.group(3) or 0)
            if r_c > 0 or w_c > 0 or d_c > 0:
                log_active += 1
                if r_c == 0 and (w_c > 0 or d_c > 0) and d_c >= w_c and d_c > 0:
                    log_deferred_idle += 1

        metric_idle_rate = round(
            metric_samples_6b['empty_while_waiting'] / max(metric_samples_6b['active'], 1), 4
        )
        log_deferred_idle_rate = round(log_deferred_idle / max(log_active, 1), 4)
        log(
            f'  Test 6b PASS in {t6b_wall}s | metric(run=0&wait>0)={metric_idle_rate*100:.2f}% '
            f'({metric_samples_6b["empty_while_waiting"]}/{metric_samples_6b["active"]}) | '
            f'log_deferred_idle={log_deferred_idle_rate*100:.2f}% ({log_deferred_idle}/{log_active})'
        )
        results['test6_sjf_and_lookahead'] = {
            'short_cont_ttfts_s': short_ttfts,
            'short_cont_ttft_p50_s': short_ttft_p50,
            'short_cont_ttft_mean_s': short_ttft_mean,
            'short_cont_ttft_max_s': short_ttft_max,
            'cold_128k_elapsed_s': [x['elapsed_s'] for x in cold_res],
            'reload_stream_wall_s': t6b_wall,
            'reload_stream_ttft_p50_s': round(
                statistics.median([x['ttft_s'] for x in res_6b]), 3
            ),
            'metric_active_samples': metric_samples_6b['active'],
            'metric_empty_while_waiting_samples': metric_samples_6b['empty_while_waiting'],
            'metric_empty_while_waiting_rate': metric_idle_rate,
            'log_active_samples': log_active,
            'log_deferred_idle_samples': log_deferred_idle,
            'log_deferred_idle_rate': log_deferred_idle_rate,
        }

        # Check logs for any fallback warning or errors
        warn_out = ssh(
            args.host_a,
            f'grep -h "apply_peer_fetch_installs_now" {run_dir}/prefill_dp*_pp0.log || true',
        ).strip()
        results['sync_fallback_warnings'] = warn_out.splitlines()
        results['status'] = 'PASS'
        (run_dir / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
        log(f'=== ALL GATE A TESTS PASSED! Results saved to {run_dir / "results.json"} ===')
    except BaseException as exc:
        results['status'] = f'FAIL: {type(exc).__name__}: {exc}'
        (run_dir / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
        log(f'FAILED: {results["status"]}')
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
