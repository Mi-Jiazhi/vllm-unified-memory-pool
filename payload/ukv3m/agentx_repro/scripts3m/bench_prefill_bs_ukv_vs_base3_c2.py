#!/usr/bin/env python3
"""Per-batch-size Prefill latency & throughput benchmark: UKV (DP4+EP4) vs Base3 (PP2xTP4).

Measures on identical H20-3e 2-node (16-GPU) pairs with strictly unique prompts
(unique first ~128 tokens per request to eliminate prefix cache / MooncakeStore hits):
  1. Pure P-side cold prefill (D idle): direct to P endpoints (max_tokens=1, no handoff)
     across bs = 1, 4, 8, 16 -> batch_wall_s, TTFT mean/p50/p90, effective tok/s.
  2. End-to-end TTFT (P + NIXL handoff + D first token) via Front Proxy (max_tokens=1)
     across bs = 1, 4, 8, 16 -> decomposes NIXL warm-page handoff overhead.
  3. (UKV only) Concurrent prefill under loaded D (D running steady bs=24 decode)
     across bs = 1, 4, 8 -> quantifies bidirectional MPS / HBM / NVLink interference
     on both P prefill throughput and D decode ITL.
  4. P-side torch.profiler capture at bs=4, 72K (prefill_pp0 for Base3,
     prefill_dp0_pp0 for UKV) for kernel-level attribution.
  5. Optional short-context control (16K, bs=1,4,8) to separate fixed vs O(L) slope.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_fixed_bs_tier1_hg18_vs_base_c2 as b  # noqa: E402

RUN_ROOT = f'{b.AGX}/runs4p4d/glm51_prefill_bs_ukv_vs_base3_20261123'


def launch_base3_p_prof(
    host_a: str,
    host_b: str,
    remote_log_dir: str,
    remote_prof_dir: str,
    tag: str,
    p_chunk: int = 8192,
    pp_partition: str = '40,38',
    u: float = 0.90,
) -> tuple[list[str], str, list[str]]:
    b.start_mooncake_store(
        host_a, host_b, b.VLLM_PY, remote_log_dir, '/tmp/mooncake_12n.json',
        rpc_port=50051, pool_gb=256, tag=tag,
    )
    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_PREFIX_CACHE_RETENTION_INTERVAL; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{b.BASE3_TREE}"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        f'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 '
        f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824 '
        f'VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax '
        f'VLLM_PP_LAYER_PARTITION={pp_partition} VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
        f'VLLM_HUMMING_MOE_GEMM_TYPE=indexed '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 '
        f'UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 '
        f'NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all '
        f'UCX_NET_DEVICES={b.UCX_8NIC}; '
    )
    p_kv = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":'
        '{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},'
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'
    )
    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
    d_comp = json.dumps({
        'cudagraph_mode': 'FULL_AND_PIECEWISE',
        'cudagraph_capture_sizes': [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64],
        'max_cudagraph_capture_size': 64,
    }, separators=(',', ':'))
    p_prof_cfg = b.make_prof_cfg(remote_prof_dir, with_stack=False)

    for rank, h in ((0, host_a), (1, host_b)):
        p_node = '--port 8100' if rank == 0 else '--headless'
        d_node = '--port 8200' if rank == 0 else '--headless'
        p_cmd = (
            f'mkdir -p {remote_log_dir} {remote_prof_dir} && {common_env}'
            f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
            f'VLLM_NIXL_SIDE_CHANNEL_PORT=5559; '
            f'(setsid nohup {b.VLLM_PY} -m vllm.entrypoints.cli.main serve "{b.MODEL_PATH}" '
            f'--served-model-name {b.MODEL} --trust-remote-code --reasoning-parser glm45 '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len 202752 --enable-chunked-prefill '
            f'--tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 0,1,2,3 '
            f'--distributed-executor-backend mp --nnodes 2 --node-rank {rank} '
            f'--master-addr {host_a} --master-port 29500 {p_node} '
            f'--seed 42 --no-enable-log-requests --host 0.0.0.0 '
            f'--max-num-batched-tokens {p_chunk} --enable-prefix-caching --gpu-memory-utilization {u} '
            f'--max-num-seqs 128 --enforce-eager --moe-backend humming '
            f'--profiler-config \'{p_prof_cfg}\' '
            f'--kv-transfer-config \'{p_kv}\' '
            f'> {remote_log_dir}/prefill_pp{rank}.log 2>&1 < /dev/null &)'
        )
        d_cmd = (
            f'mkdir -p {remote_log_dir} {remote_prof_dir} && {common_env}'
            f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
            f'VLLM_NIXL_SIDE_CHANNEL_PORT=5659 '
            f'VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1; '
            f'(setsid nohup {b.VLLM_PY} -m vllm.entrypoints.cli.main serve "{b.MODEL_PATH}" '
            f'--served-model-name {b.MODEL} --trust-remote-code --reasoning-parser glm45 '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len 202752 --enable-chunked-prefill '
            f'--tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 4,5,6,7 '
            f'--distributed-executor-backend mp --nnodes 2 --node-rank {rank} '
            f'--master-addr {host_a} --master-port 29600 {d_node} '
            f'--seed 42 --no-enable-log-requests --host 0.0.0.0 '
            f'--enable-prefix-caching --max-num-batched-tokens 2048 --max-num-seqs 256 '
            f'--gpu-memory-utilization {u} --watermark 0.05 --moe-backend humming '
            f'--compilation-config \'{d_comp}\' '
            f'--kv-transfer-config \'{d_kv}\' '
            f'> {remote_log_dir}/decode_pp{rank}.log 2>&1 < /dev/null &)'
        )
        b.ssh(h, p_cmd)
        b.ssh(h, d_cmd)
    return [f'http://{host_a}:8100'], f'http://{host_a}:8200', [host_a, host_b]


def launch_ukv_p_prof(
    host_a: str,
    host_b: str,
    remote_log_dir: str,
    remote_prof_dir: str,
    tag: str,
    p_chunk: int = 4096,
    persistent_ctas: int = 2,
    pp_partition: str = '40,38',
    ratio: float = 0.20,
    p_util: float = 0.94,
    d_util: float = 0.90,
    extra_d_env: str = '',
    nvls: bool = False,
    smcut_reserve: int = -1,
    smcut_cublas_factor: int = 2,
    extra_p_env: str = '',
) -> tuple[list[str], str, list[str]]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(b.start_mps_host, (host_a, host_b)))
    b.start_mooncake_store(
        host_a, host_b, b.VLLM_PY, remote_log_dir, '/tmp/mooncake_dp4.json',
        rpc_port=50061, pool_gb=192, tag=tag,
    )
    if smcut_reserve >= 0:
        p_reserved_sms = smcut_reserve
    elif nvls:
        p_reserved_sms = max(4, persistent_ctas)
    else:
        p_reserved_sms = max(4, 4 * persistent_ctas)
    nvls_env = (
        f'UNIFIED_KV_NVLS_MULTICAST=1 UNIFIED_KV_NVLS_CTAS={persistent_ctas} '
        f'UNIFIED_KV_NVLS_GATHER_GRACE_US=100 '
        if nvls
        else 'UNIFIED_KV_NVLS_MULTICAST=0 '
    )
    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_KV_CACHE_LAYOUT VLLM_PREFIX_CACHE_RETENTION_INTERVAL; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{b.UKV_TREE}"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        f'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 '
        f'VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 '
        f'VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'VLLM_PP_LAYER_PARTITION={pp_partition} VLLM_PP_EXTRA_INFLIGHT_BATCHES=1 VLLM_PP_ASYNC_METADATA=1 '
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
    p_prof_cfg = b.make_prof_cfg(remote_prof_dir, with_stack=False)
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
        prof_flag = f"--profiler-config '{p_prof_cfg}' " if r == 0 else ''
        for node_rank, h in ((0, host_a), (1, host_b)):
            global_node_rank = r * 2 + node_rank
            node_flags = f'--port {port}' if node_rank == 0 else '--headless'
            p_cmd = (
                f'mkdir -p {remote_log_dir} {remote_prof_dir} && {common_env}'
                f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
                f'VLLM_NIXL_SIDE_CHANNEL_PORT={side_port} '
                f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_dp4.json MC_MAX_MR_SIZE=1073741824 '
                f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS={p_reserved_sms} SMCUT_RESERVE={p_reserved_sms} SMCUT_CUBLAS_FACTOR={smcut_cublas_factor} {extra_p_env} '
                f'VLLM_DP_MASTER_IP="{host_a}" VLLM_DP_MASTER_PORT=29560 '
                f'VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
                f'UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=1 UNIFIED_KV_STORE_EXPORT=1 '
                f'UNIFIED_KV_PRODUCER_C4A_PERMUTE=1 UNIFIED_KV_C4A_PERMUTE_KEYS=evict '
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
                f'UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees,swap_block_keys,evict_c4a_keys '
                f'UNIFIED_KV_PRODUCER_SJF=1 UNIFIED_KV_PRODUCER_SJF_AGING_TOK_S=4096.0 '
                f'VLLM_DP_PP_SYNC_BATCH_QUEUE=1 VLLM_PP_MAX_PENDING_SENDS=2 '
                f'SPARSE_ATTN_INDEXER_DECODE_GRAPH=0; '
                f'export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp{r}/pipe '
                f'CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp{r}/log; '
                f'(setsid nohup {b.VLLM_PY} -m vllm.entrypoints.cli.main serve "{b.MODEL_PATH}" '
                f'--served-model-name {b.MODEL} --trust-remote-code --reasoning-parser glm45 '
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
                f'{prof_flag}'
                f'--kv-transfer-config \'{p_kv}\' '
                f'> {remote_log_dir}/prefill_dp{r}_pp{node_rank}.log 2>&1 < /dev/null &)'
            )
            b.ssh(h, p_cmd)
        time.sleep(1.0)

    cg_sizes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 24, 28, 32, 48, 64]
    d_comp = json.dumps({
        'cudagraph_mode': 'FULL_AND_PIECEWISE',
        'cudagraph_capture_sizes': cg_sizes,
        'max_cudagraph_capture_size': 64,
    }, separators=(',', ':'))
    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"num_threads":0,"enable_prog_thread":false}}'
    for node_rank, h in ((0, host_a), (1, host_b)):
        node_flags = '--port 8200' if node_rank == 0 else '--headless'
        d_cmd = (
            f'mkdir -p {remote_log_dir} {remote_prof_dir} && {common_env}'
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
            f'UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1 UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT=0 '
            f'UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=42 '
            f'UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=192 UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=7680 '
            f'UNIFIED_KV_STAGING_MAX_DECODE_ROWS=48 UNIFIED_KV_STAGING_PARTITIONS=12 '
            f'UNIFIED_KV_FULL_CUDAGRAPH_DECODE=1 UNIFIED_KV_MLA_GRAPH_FRONT=1 '
            f'UNIFIED_KV_TOKEN_FUSED_PUBLISH=1 UNIFIED_KV_NIXL_COALESCE_REGIONS=1 '
            f'VLLM_NIXL_ENABLE_PROG_THREAD=0 '
            f'UNIFIED_KV_NIXL_BG_PULL_THREAD=1 UNIFIED_KV_WARM_WHOLE_FRAME_GROUPS=0 '
            f'UNIFIED_KV_WARM_FRAME_CHUNK=256 UNIFIED_KV_WARM_READ_CHUNK=2048 '
            f'UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES=2 UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=1 '
            f'UNIFIED_KV_NIXL_BG_BUILD_DESCS=1 UNIFIED_KV_MAX_NEW_REQS_PER_DECODE_STEP=2 '
            f'UNIFIED_KV_NIXL_NONBLOCK_NOTIF_POLL=1 '
            f'UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=1 UNIFIED_KV_PP_STACKED_BLOCK_TABLE_SHADOW=1 '
            f'UNIFIED_KV_TOKEN_ROWS_MULTI_CTA=1 VLLM_BREAKABLE_CUDAGRAPH_COMPILE=1 {extra_d_env}; '
            f'(setsid nohup {b.VLLM_PY} -m vllm.entrypoints.cli.main serve "{b.MODEL_PATH}" '
            f'--served-model-name {b.MODEL} --trust-remote-code --reasoning-parser glm45 '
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
            f'> {remote_log_dir}/decode_pp{node_rank}.log 2>&1 < /dev/null &)'
        )
        b.ssh(h, d_cmd)
    return p_urls, f'http://{host_a}:8200', [host_a, host_b]


def _one_prefill_req(
    url: str,
    tokens: list[int],
    route_header: str | None = None,
) -> tuple[float, str | None]:
    body = {
        'model': b.MODEL,
        'prompt': tokens,
        'max_tokens': 1,
        'temperature': 0.0,
        'ignore_eos': True,
        'stream': False,
    }
    headers = {'Content-Type': 'application/json'}
    if route_header is not None:
        headers['X-PD-Route'] = route_header
    t0 = time.monotonic()
    try:
        resp = json.loads(b.http_req(f'{url}/v1/completions', body, headers, timeout=1800.0))
        dt = time.monotonic() - t0
        if 'choices' not in resp or not resp['choices']:
            return dt, f'no choices: {str(resp)[:120]}'
        return dt, None
    except Exception as e:
        return time.monotonic() - t0, f'{type(e).__name__}: {e}'


def run_prefill_batch(
    *,
    urls: list[str],
    prompts: list[list[int]],
    prompt_len: int,
    use_proxy: bool,
    ukv_mode: bool,
    profile_p_url: str | None = None,
    profile_delay_s: float = 0.6,
    profile_dur_s: float = 2.0,
) -> dict:
    bs = len(prompts)
    latencies: list[float] = [0.0] * bs
    errors: list[str] = []

    def worker(i: int) -> None:
        if use_proxy:
            u = urls[0]
            rh = f'{i % 4},0' if ukv_mode else None
        else:
            u = urls[i % len(urls)]
            rh = None
        dt, err = _one_prefill_req(u, prompts[i], rh)
        latencies[i] = dt
        if err is not None:
            errors.append(f'req{i}: {err}')

    prof_err: str | None = None

    def profiler_thread() -> None:
        nonlocal prof_err
        try:
            time.sleep(profile_delay_s)
            b.http_post_empty(f'{profile_p_url}/start_profile')
            time.sleep(profile_dur_s)
            b.http_post_empty(f'{profile_p_url}/stop_profile')
        except Exception as e:
            prof_err = str(e)

    pt = None
    t_wall0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as pool:
        futs = [pool.submit(worker, i) for i in range(bs)]
        if profile_p_url is not None:
            pt = threading.Thread(target=profiler_thread, daemon=True)
            pt.start()
        for f in futs:
            f.result()
    batch_wall_s = time.monotonic() - t_wall0
    if pt is not None:
        pt.join(timeout=60)

    ok_lats = [x for x in latencies if x > 0]
    eff_tps = (bs * prompt_len) / max(1e-6, batch_wall_s)
    res = {
        'bs': bs,
        'prompt_len': prompt_len,
        'batch_wall_s': round(batch_wall_s, 3),
        'ttft_mean_s': round(sum(ok_lats) / max(1, len(ok_lats)), 3),
        'ttft_min_s': round(min(ok_lats), 3) if ok_lats else 0.0,
        'ttft_p50_s': round(b.percentile(ok_lats, 0.50), 3),
        'ttft_p90_s': round(b.percentile(ok_lats, 0.90), 3),
        'ttft_max_s': round(max(ok_lats), 3) if ok_lats else 0.0,
        'eff_prefill_tok_s': round(eff_tps, 1),
        'errors': errors,
    }
    if prof_err is not None:
        res['profile_error'] = prof_err
    return res


def drain_endpoints(urls: list[str]) -> None:
    for _ in range(120):
        busy = 0
        for u in urls:
            try:
                m = b.parse_metrics(u)
                busy += int(round(m.get('vllm:num_requests_running', 0.0)))
                busy += int(round(m.get('vllm:num_requests_waiting', 0.0)))
            except Exception:
                pass
        if busy == 0:
            return
        time.sleep(0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['base3_pp2', 'ukv_final'])
    ap.add_argument('--host-a', required=True)
    ap.add_argument('--host-b', required=True)
    ap.add_argument('--proxy-port', type=int, required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--prompt-len', type=int, default=72000)
    ap.add_argument('--short-prompt-len', type=int, default=16000)
    ap.add_argument('--levels', default='1,4,8,16')
    ap.add_argument('--short-levels', default='1,4,8')
    ap.add_argument('--d-loaded-levels', default='1,4,8')
    ap.add_argument('--d-bg-bs', type=int, default=24)
    ap.add_argument('--p-chunk', type=int, default=0)
    ap.add_argument('--persistent-ctas', type=int, default=2)
    ap.add_argument('--profile-bs', type=int, default=4)
    ap.add_argument('--extra-d-env', default='')
    ap.add_argument('--extra-p-env', default='')
    ap.add_argument('--nvls', action='store_true')
    ap.add_argument('--smcut-reserve', type=int, default=-1)
    ap.add_argument('--smcut-cublas-factor', type=int, default=2)
    ap.add_argument('--skip-handshake', action='store_true')
    ap.add_argument('--skip-e2e', action='store_true')
    ap.add_argument('--skip-profile', action='store_true')
    ap.add_argument('--run-root', default=RUN_ROOT)
    args = ap.parse_args()

    run_dir = Path(args.run_root) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    remote_log_dir = f'/tmp/c2_pbench_{args.tag}/logs'
    remote_prof_dir = f'/tmp/c2_pbench_{args.tag}/torch_profile'
    levels = [int(x) for x in args.levels.split(',') if x.strip()]
    short_levels = [int(x) for x in args.short_levels.split(',') if x.strip()]
    d_loaded_levels = [int(x) for x in args.d_loaded_levels.split(',') if x.strip()]
    p_chunk = args.p_chunk or (8192 if args.mode == 'base3_pp2' else 4096)

    b.log(args.tag, f'Cleaning {args.host_a} and {args.host_b}...')
    b.cleanup_hosts(args.host_a, args.host_b)
    for h in (args.host_a, args.host_b):
        b.ssh(h, f'rm -rf /tmp/c2_pbench_{args.tag} && mkdir -p {remote_log_dir} {remote_prof_dir}')

    front = None
    front_log = None
    try:
        if args.mode == 'base3_pp2':
            p_urls, d0_url, _ = launch_base3_p_prof(
                args.host_a, args.host_b, remote_log_dir, remote_prof_dir, args.tag,
                p_chunk=p_chunk,
            )
            front_cmd = [
                b.VLLM_PY, f'{b.SCRIPTS12N}/mc_proxy.py',
                '--port', str(args.proxy_port),
                '--prefiller-hosts', args.host_a, '--prefiller-ports', '8100',
                '--decoder-hosts', args.host_a, '--decoder-ports', '8200',
                '--prefiller-bootstrap-ports', '8998',
                '--prefill-routing', 'session', '--decode-routing', 'least_loaded',
                '--pd-protocol', 'nixl',
            ]
            ukv_mode = False
        else:
            p_urls, d0_url, _ = launch_ukv_p_prof(
                args.host_a, args.host_b, remote_log_dir, remote_prof_dir, args.tag,
                p_chunk=p_chunk, persistent_ctas=args.persistent_ctas,
                extra_d_env=args.extra_d_env,
                nvls=args.nvls, smcut_reserve=args.smcut_reserve,
                smcut_cublas_factor=args.smcut_cublas_factor,
                extra_p_env=args.extra_p_env,
            )
            front_cmd = [
                b.VLLM_PY, f'{b.SCRIPTS3M}/ukv_pair_proxy_rs.py',
                '--host', '0.0.0.0', '--port', str(args.proxy_port),
                '--prefiller-hosts', args.host_a, args.host_a, args.host_a, args.host_a,
                '--prefiller-ports', '8100', '8101', '8102', '8103',
                '--decoder-hosts', args.host_a, '--decoder-ports', '8200',
                '--prefillers-per-decoder', '4',
                '--pair-decode', '--token-aware-least-loaded',
                '--decode-token-soft-cap', '15000000',
                '--dp-kv-token-soft-cap', '5000000',
                '--forward-prompt-token-ids',
            ]
            ukv_mode = True

        b.log(args.tag, f'Waiting for P ({p_urls}) and D ({d0_url}) health...')
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(p_urls) + 1) as pool:
            list(pool.map(lambda u: b.wait_http_health(u, 2400, args.tag), p_urls + [d0_url]))
        b.log(args.tag, f'All endpoints READY! Starting proxy on :{args.proxy_port}...')

        env = dict(
            os.environ, HF_HUB_OFFLINE='1',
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
            if b.port_open('127.0.0.1', args.proxy_port):
                break
            time.sleep(1)
        proxy_url = f'http://127.0.0.1:{args.proxy_port}'

        # Warmup handshake
        if args.skip_handshake:
            b.log(args.tag, 'Skipping PD handshake (0-CTA P-only reference mode)')
        elif ukv_mode:
            b.log(args.tag, 'Running 4-DP short warmup handshake...')
            for r in range(len(p_urls)):
                resp = json.loads(b.http_req(
                    f'{proxy_url}/v1/chat/completions',
                    {
                        'model': b.MODEL,
                        'messages': [{'role': 'user', 'content': 'Compute 19 * 27. Reply with just the number.'}],
                        'max_tokens': 256, 'temperature': 0.0, 'stream': False,
                    },
                    {'X-PD-Route': f'{r},0'}, timeout=300.0,
                ))
                msg = resp['choices'][0]['message']
                txt = (msg.get('content') or '') + (msg.get('reasoning') or '') + (msg.get('reasoning_content') or '')
                assert '513' in txt, f'Warmup QA failed on dp{r}: {txt[:200]!r}'
        else:
            b.http_req(
                f'{proxy_url}/v1/chat/completions',
                {
                    'model': b.MODEL,
                    'messages': [{'role': 'user', 'content': 'Say OK.'}],
                    'max_tokens': 8, 'temperature': 0.0, 'stream': False,
                },
                timeout=300.0,
            )
        drain_endpoints(p_urls + [d0_url])

        rng = random.Random(20261123)
        base_body = b.build_base_body(rng, args.prompt_len + 512, p_urls[0])
        req_seq = 0

        def next_prompts(n: int, length: int) -> list[list[int]]:
            nonlocal req_seq
            out = []
            for _ in range(n):
                req_seq += 1
                out.append(b.build_unique_prompt(req_seq, rng, base_body, length, p_urls[0]))
            return out

        results: dict = {
            'tag': args.tag,
            'mode': args.mode,
            'host_a': args.host_a,
            'host_b': args.host_b,
            'p_chunk': p_chunk,
            'persistent_ctas': args.persistent_ctas if ukv_mode else 0,
            'prompt_len': args.prompt_len,
            'short_prompt_len': args.short_prompt_len,
            'cold_p_only_72k': {},
            'cold_e2e_72k': {},
            'cold_p_only_16k': {},
            'd_loaded_p_only_72k': {},
            'profile_run': {},
        }

        def save() -> None:
            (run_dir / 'summary.json').write_text(
                json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8'
            )

        # Warm P kernels once with 4x 4K unique prompts so JIT/DeepGEMM warmup is excluded.
        b.log(args.tag, 'Running P kernel warmup (bs=4, 4K unique)...')
        run_prefill_batch(
            urls=p_urls, prompts=next_prompts(4, 4096), prompt_len=4096,
            use_proxy=False, ukv_mode=ukv_mode,
        )
        drain_endpoints(p_urls + [d0_url])

        # 1. Pure P cold prefill @ 72K (bs = 1, 4, 8, 16)
        for bs in levels:
            b.log(args.tag, f'[Cold P-only 72K] Running bs={bs}...')
            prompts = next_prompts(bs, args.prompt_len)
            st = run_prefill_batch(
                urls=p_urls, prompts=prompts, prompt_len=args.prompt_len,
                use_proxy=False, ukv_mode=ukv_mode,
            )
            results['cold_p_only_72k'][f'bs{bs}'] = st
            b.log(args.tag, f'  [Cold P-only 72K bs={bs}] {st}')
            drain_endpoints(p_urls)
            save()

        # 2. End-to-end TTFT (P + NIXL handoff + D first token) @ 72K (bs = 1, 4, 8, 16)
        if not args.skip_e2e:
            for bs in levels:
                b.log(args.tag, f'[Cold E2E 72K] Running bs={bs}...')
                prompts = next_prompts(bs, args.prompt_len)
                st = run_prefill_batch(
                    urls=[proxy_url], prompts=prompts, prompt_len=args.prompt_len,
                    use_proxy=True, ukv_mode=ukv_mode,
                )
                p_ref = results['cold_p_only_72k'].get(f'bs{bs}', {})
                if p_ref:
                    st['handoff_wall_delta_s'] = round(st['batch_wall_s'] - p_ref['batch_wall_s'], 3)
                    st['handoff_ttft_mean_delta_s'] = round(st['ttft_mean_s'] - p_ref['ttft_mean_s'], 3)
                results['cold_e2e_72k'][f'bs{bs}'] = st
                b.log(args.tag, f'  [Cold E2E 72K bs={bs}] {st}')
                drain_endpoints(p_urls + [d0_url])
                save()

        # 3. Short-context control (16K, P-only)
        if args.short_prompt_len > 0:
            for bs in short_levels:
                b.log(args.tag, f'[Cold P-only {args.short_prompt_len//1000}K] Running bs={bs}...')
                prompts = next_prompts(bs, args.short_prompt_len)
                st = run_prefill_batch(
                    urls=p_urls, prompts=prompts, prompt_len=args.short_prompt_len,
                    use_proxy=False, ukv_mode=ukv_mode,
                )
                results['cold_p_only_16k'][f'bs{bs}'] = st
                b.log(args.tag, f'  [Cold P-only 16K bs={bs}] {st}')
                drain_endpoints(p_urls)
                save()

        # 4. P-side torch.profiler capture at bs=profile_bs, 72K
        if not args.skip_profile:
            b.log(args.tag, f'[P torch.profiler] Capturing on {p_urls[0]} at bs={args.profile_bs}, 72K...')
            prof_prompts = next_prompts(args.profile_bs, args.prompt_len)
            st_prof = run_prefill_batch(
                urls=p_urls, prompts=prof_prompts, prompt_len=args.prompt_len,
                use_proxy=False, ukv_mode=ukv_mode,
                profile_p_url=p_urls[0], profile_delay_s=0.8, profile_dur_s=2.5,
            )
            time.sleep(8.0)
            local_prof = run_dir / 'torch_profile' / args.host_a
            b.rsync_from(args.host_a, f'{remote_prof_dir}/', local_prof)
            n_prof = len(list(local_prof.glob('*.json*')))
            st_prof['torch_profile_dir'] = str(local_prof)
            st_prof['torch_profile_files'] = n_prof
            results['profile_run'] = st_prof
            b.log(args.tag, f'  [P torch.profiler] pulled {n_prof} trace file(s) -> {local_prof}')
            drain_endpoints(p_urls)
            save()

        # 5. (UKV only) Concurrent prefill under D loaded at bs=d_bg_bs (72K)
        if ukv_mode and d_loaded_levels:
            b.log(args.tag, f'[D-loaded Concurrent] Starting {args.d_bg_bs} steady 72K decode requests on D...')
            bg_prompts = next_prompts(args.d_bg_bs, args.prompt_len)
            bg_stop = threading.Event()
            bg_evs = [threading.Event() for _ in range(args.d_bg_bs)]
            bg_ts: list[list[float]] = [[] for _ in range(args.d_bg_bs)]
            bg_errs: list[str] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.d_bg_bs) as bg_pool:
                bg_futs = [
                    bg_pool.submit(
                        b.stream_req, proxy_url, bg_prompts[i], 32768, 0.6,
                        f'{i % 4},0', bg_evs[i], bg_stop, bg_ts[i], bg_errs,
                    )
                    for i in range(args.d_bg_bs)
                ]
                deadline = time.monotonic() + 900.0
                while time.monotonic() < deadline:
                    m = b.parse_metrics(d0_url)
                    d_run = int(round(m.get('vllm:num_requests_running', 0.0)))
                    d_wait = int(round(m.get('vllm:num_requests_waiting', 0.0)))
                    if sum(e.is_set() for e in bg_evs) >= args.d_bg_bs and d_run >= args.d_bg_bs and d_wait == 0:
                        b.log(args.tag, f'  D steady loaded: d_run={d_run}, d_kv={m.get("vllm:kv_cache_usage_perc", 0):.3f}')
                        break
                    time.sleep(1.0)
                time.sleep(5.0)
                # Measure clean baseline D ITL (15s) before concurrent P traffic
                m0 = b.parse_metrics(d0_url)
                t0 = time.monotonic()
                time.sleep(15.0)
                m1 = b.parse_metrics(d0_url)
                t1 = time.monotonic()
                p_kvs = [b.parse_metrics(u).get('vllm:kv_cache_usage_perc', 0.0) for u in p_urls]
                d_base = b.compute_stats(m0, m1, p_kvs, t0, t1, bg_ts)
                results['d_loaded_baseline_d_itl'] = d_base
                b.log(args.tag, f'  [D-loaded Baseline D ITL (P idle)] {d_base}')
                save()

                for bs in d_loaded_levels:
                    b.log(args.tag, f'[D-loaded Concurrent 72K] Injecting P bs={bs} while D runs bs={args.d_bg_bs}...')
                    p_prompts = next_prompts(bs, args.prompt_len)
                    dm0 = b.parse_metrics(d0_url)
                    dt0 = time.monotonic()
                    st = run_prefill_batch(
                        urls=p_urls, prompts=p_prompts, prompt_len=args.prompt_len,
                        use_proxy=False, ukv_mode=ukv_mode,
                    )
                    dm1 = b.parse_metrics(d0_url)
                    dt1 = time.monotonic()
                    p_kvs = [b.parse_metrics(u).get('vllm:kv_cache_usage_perc', 0.0) for u in p_urls]
                    d_during = b.compute_stats(dm0, dm1, p_kvs, dt0, dt1, bg_ts)
                    st['d_itl_during_prefill'] = d_during
                    cold_ref = results['cold_p_only_72k'].get(f'bs{bs}', {})
                    if cold_ref and cold_ref.get('batch_wall_s', 0) > 0:
                        st['p_wall_slowdown_pct'] = round(
                            100.0 * (st['batch_wall_s'] / cold_ref['batch_wall_s'] - 1.0), 2
                        )
                    if d_base.get('itl_mean_ms', 0) > 0:
                        st['d_itl_slowdown_pct'] = round(
                            100.0 * (d_during['itl_mean_ms'] / d_base['itl_mean_ms'] - 1.0), 2
                        )
                    results['d_loaded_p_only_72k'][f'bs{bs}'] = st
                    b.log(args.tag, f'  [D-loaded bs={bs}] P={st["batch_wall_s"]}s ({st["eff_prefill_tok_s"]} tok/s, {st.get("p_wall_slowdown_pct")}%), D_ITL={d_during["itl_mean_ms"]}ms ({st.get("d_itl_slowdown_pct")}%)')
                    drain_endpoints(p_urls)
                    save()

                bg_stop.set()
                for f in bg_futs:
                    try:
                        f.result(timeout=60)
                    except Exception:
                        pass

        b.log(args.tag, f'ALL DONE! Summary written to {run_dir / "summary.json"}')
    finally:
        for h in sorted(set([args.host_a, args.host_b])):
            try:
                b.rsync_from(h, f'{remote_log_dir}/', run_dir / 'logs' / h)
            except Exception:
                pass
        if front is not None:
            front.terminate()
        if front_log is not None:
            front_log.close()
        b.cleanup_hosts(args.host_a, args.host_b)


if __name__ == '__main__':
    main()
