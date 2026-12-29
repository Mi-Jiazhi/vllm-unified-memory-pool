#!/usr/bin/env python3
"""16/32/64-card Mistral-Large-4-1T-A52B-NVFP4 UKV AgentX benchmark (P = PP2x(DP4+EP4) -> D = PP2xTP4).

Adapts run_4p4d_glm51_dp4.py to Mistral-Large-4 NVFP4 (No-MTP, PP2=35,37, Humming W4A16):
  - Unsets VLLM_HUMMING_INPUT_QUANT_CONFIG (critical for NVFP4 routed experts)
  - Passes MISTRAL_FLAGS (--tokenizer-mode mistral --config-format mistral --load-format mistral --language-model-only)
  - Uses kc1_mistral4_p16_dp4{,_ext} tree + dense 1..40,48,64 D CUDA Graph buckets + VLLM_PP_TOKEN_RING_MODE=deferred
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, '/dockerdata/ukv3m/agentx_repro/scripts3m')
import run_4p4d_glm51_dp4 as glm_run  # noqa: E402

AGX = glm_run.AGX
MODEL_PATH = '/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4'
SERVED_MODEL = 'mistral-large-4'
TOKENIZER = 'mistralai/Mistral-Large-4-1T-A52B'
MISTRAL_FLAGS = (
    '--tokenizer-mode mistral --config-format mistral '
    '--load-format mistral --language-model-only'
)
MAX_MODEL_LEN = int(os.environ.get('MISTRAL_MAX_MODEL_LEN', '202752'))
CSA_PAGE_SIZE = int(os.environ.get('MISTRAL_CSA_PAGE_SIZE', '16'))
_DEFAULT_TREE = (
    f'{AGX}/diag_smcut:{AGX}/trees/kc1_mistral4_p16_dp4_786k:'
    f'{AGX}/trees/kc1_mistral4_p16_dp4_786k_ext'
    if MAX_MODEL_LEN > 262144
    else f'{AGX}/diag_smcut:{AGX}/trees/kc1_mistral4_p16_dp4:'
    f'{AGX}/trees/kc1_mistral4_p16_dp4_ext'
)
MISTRAL_TREE = os.environ.get('MISTRAL_TREE_OVERRIDE', _DEFAULT_TREE)

glm_run.TREE = MISTRAL_TREE
glm_run.MODEL_PATH = MODEL_PATH
glm_run.SERVED_MODEL = SERVED_MODEL
glm_run.TOKENIZER = TOKENIZER
if 'SHARED_MASTER_PORT' in os.environ:
    glm_run.SHARED_MASTER_PORT = int(os.environ['SHARED_MASTER_PORT'])


def launch_pair_mistral4(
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
    p_chunk: int = 2048,
    sync_bq: int = 1,
    pp_max_pending_sends: int = 2,
    producer_sjf: int = 1,
    producer_sjf_aging_tok_s: float = 512.0,
    c4a_permute: int = 1,
    ws_mult: int = 2,
    warm_read_chunk: int = 2048,
    warm_max_inflight: int = 2,
    hg18_decode_opts: int = 1,
    max_new_reqs_per_decode_step: int = 4,
    persistent_ctas: int = 4,
    extra_d_env: str = '',
    extra_p_env: str = '',
    nvls: bool = True,
    smcut_reserve: int = -1,
    smcut_cublas_factor: int = -1,
    d_watermark: float = 0.05,
    staging_max_decode_rows: int = 64,
    nvls_leader_only: bool = True,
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
        'VLLM_PP_TOKEN_RING_MODE=deferred '
    )
    no_proxy = ','.join(['127.0.0.1', 'localhost'] + all_hosts)
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_KV_CACHE_LAYOUT '
        f'VLLM_PREFIX_CACHE_RETENTION_INTERVAL VLLM_HUMMING_INPUT_QUANT_CONFIG; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{MISTRAL_TREE}"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        f'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 '
        f'VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 '
        f'VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax '
        f'VLLM_PP_LAYER_PARTITION={pp_part} VLLM_PP_EXTRA_INFLIGHT_BATCHES=1 VLLM_PP_ASYNC_METADATA=1 '
        f'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 '
        f'NIXL_BACKEND=UCX UCX_NET_DEVICES=bond1 '
        f'UNIFIED_KV=1 UNIFIED_KV_CSA_STORAGE_PAGE_SIZE={CSA_PAGE_SIZE} UNIFIED_KV_RESIDENT_PAGE_RATIO={ratio} '
        f'UNIFIED_KV_WARM_POLICY=score_topk UNIFIED_KV_WARM_PAGE_BUDGET=0 UNIFIED_KV_REQUIRE_HANDOFF=1 '
        f'UNIFIED_KV_CONSERVE_POOL=1 UNIFIED_KV_PEER_FETCH=1 UNIFIED_KV_PEER_FETCH_ROW_ENGINE=auto '
        f'UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=1 '
        f'UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK=1 UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1 '
        f'UNIFIED_KV_STORE_SKIP_LOADED_PREFIX=1 UNIFIED_KV_FIT_CHUNKS_TO_KV=1 '
        f'UNIFIED_KV_PERSISTENT_CTAS={persistent_ctas} UNIFIED_KV_ROW_METADATA_MAX_BYTES=125829120 '
        f'{nvls_env}'
        f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False; '
    )
    spec_method = os.environ.get('MISTRAL_SPEC_METHOD', 'dspark' if enable_mtp else 'none')
    use_dspark = enable_mtp or spec_method == 'dspark'
    spec_k = int(os.environ.get('MISTRAL_SPEC_K', str(mtp_k if enable_mtp else 3)))
    spec_flag = (
        f"--speculative-config '{json.dumps({'method': 'dspark', 'num_speculative_tokens': spec_k}, separators=(',', ':'))}' "
        if use_dspark
        else ''
    )
    p_spec_env = 'VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048 ' if use_dspark else ''
    if use_dspark:
        d_comp_sizes = [4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 80, 96, 128]
        d_max_cg = 128
        staging_max_decode_rows = max(staging_max_decode_rows, 128)
    else:
        d_comp_sizes = list(range(1, 41)) + [48, 64]
        d_max_cg = 64

    p_numa_prefix = 'numactl --cpunodebind=0 --preferred=0 ' if numa_pin else ''
    d_numa_prefix = 'numactl --cpunodebind=1 --preferred=1 ' if numa_pin else ''
    d_prof_flag = (
        f"--profiler-config '{json.dumps({'profiler': 'torch', 'torch_profiler_dir': d_profiler_dir, 'torch_profiler_with_stack': False, 'torch_profiler_use_gzip': True}, separators=(',', ':'))}' "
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
                glm_run.ssh(h, f'mkdir -p {p_profiler_dir}')
            r_p_prof = p_prof_flag if (p_profiler_dir and r == 0) else ''
            p_cmd = (
                f'mkdir -p {pdir} && {common_env}'
                f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
                f'VLLM_NIXL_SIDE_CHANNEL_PORT={side_port} '
                f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_dp4.json MC_MAX_MR_SIZE=1073741824 '
                f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS={p_reserved_sms} '
                f'SMCUT_RESERVE={p_reserved_sms} SMCUT_CUBLAS_FACTOR={cublas_factor} '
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
                f'SPARSE_ATTN_INDEXER_DECODE_GRAPH=0 {p_spec_env}{extra_p_env}; '
                f'export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp{r}/pipe '
                f'CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp{r}/log; '
                f'(setsid nohup {p_numa_prefix}{glm_run.VLLM_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
                f'--served-model-name {SERVED_MODEL} {MISTRAL_FLAGS} '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len {MAX_MODEL_LEN} '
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
                f'{spec_flag}'
                f'{r_p_prof}'
                f'--kv-transfer-config \'{p_kv}\' '
                f'> {pdir}/prefill_dp{r}_pp{node_rank}.log 2>&1 < /dev/null &)'
            )
            glm_run.ssh(h, p_cmd)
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
            glm_run.ssh(h, f'mkdir -p {d_profiler_dir}')
        d_cmd = (
            f'mkdir -p {pdir} && {common_env}'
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
            f'(setsid nohup {d_numa_prefix}{glm_run.VLLM_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
            f'--served-model-name {SERVED_MODEL} {MISTRAL_FLAGS} '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len {MAX_MODEL_LEN} '
            f'--max-num-batched-tokens 2048 --enable-chunked-prefill '
            f'--no-enable-prefix-caching --gpu-memory-utilization {d_util} '
            f'--max-num-seqs 128 --watermark {d_watermark} --seed 42 --no-enable-log-requests '
            f'--host 0.0.0.0 {node_flags} '
            f'--pipeline-parallel-size 2 --tensor-parallel-size 4 '
            f'--distributed-executor-backend mp '
            f'--nnodes 2 --node-rank {node_rank} '
            f'--master-addr {host_a} --master-port 29710 '
            f'--device-ids 4,5,6,7 --moe-backend humming '
            f'{spec_flag}'
            f'--compilation-config \'{d_comp}\' '
            f'{d_prof_flag}'
            f'--kv-transfer-config \'{d_kv}\' '
            f'> {pdir}/decode_pp{node_rank}.log 2>&1 < /dev/null &)'
        )
        glm_run.ssh(h, d_cmd)
    glm_run.log(f'[{name}] Launched Mistral-4 4xP (PP2xTP1+EP4) + 1xD (PP2xTP4) on {host_a} + {host_b}')


glm_run.launch_pair = launch_pair_mistral4

if __name__ == '__main__':
    glm_run.main()
