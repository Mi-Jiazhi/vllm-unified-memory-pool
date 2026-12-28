#!/usr/bin/env python3
"""Fixed-BS 1P1D Base3 PP2x(DP4+EP4) benchmark for Mistral-Large-4-1T-A52B-NVFP4."""
from __future__ import annotations

import json
import sys
import time

sys.path.insert(0, '/dockerdata/ukv3m/agentx_repro/scripts3m')
import bench_fixed_bs_dp_decode_1p1d as dp_bench  # noqa: E402

AGX = dp_bench.AGX
dp_bench.BASE3_TREE = (
    f'{AGX}/trees/kc1_mistral4_p16_dp4:{AGX}/trees/kc1_mistral4_p16_dp4_ext'
)

dp_bench.MODELS['mistral4'] = {
    'path': '/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4',
    'served': 'mistral-large-4',
    'max_len': 202752,
    'pp_partition': '35,37',
    'extra_flags': (
        '--tokenizer-mode mistral --config-format mistral '
        '--load-format mistral --language-model-only'
    ),
}


def launch_base3_dp4_mistral4(
    host_a: str,
    host_b: str,
    remote_log_dir: str,
    tag: str,
    mcfg: dict,
    u: float = 0.90,
) -> tuple[list[str], list[str]]:
    """Base3 (UNIFIED_KV=0) with P = PP2x(DP4+EP4) GPUs 0..3 and D = PP2x(DP4+EP4) GPUs 4..7."""
    dp_bench.start_mooncake_store(
        host_a,
        host_b,
        dp_bench.VLLM_PY,
        remote_log_dir,
        '/tmp/mooncake_12n.json',
        rpc_port=50051,
        pool_gb=256,
        tag=tag,
        limit_client_mr=True,
    )
    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_PREFIX_CACHE_RETENTION_INTERVAL '
        f'CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY VLLM_HUMMING_INPUT_QUANT_CONFIG; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{dp_bench.BASE3_TREE}"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        f'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 '
        f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824 '
        f'VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax '
        f'VLLM_PP_LAYER_PARTITION={mcfg["pp_partition"]} VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
        f'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 '
        f'UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 '
        f'VLLM_PP_MAX_PENDING_SENDS=2 VLLM_PP_EXTRA_INFLIGHT_BATCHES=0 '
        f'NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all '
        f'UCX_NET_DEVICES={dp_bench.UCX_8NIC}; '
    )
    p_kv = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":'
        '{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},'
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'
    )
    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
    d_comp = json.dumps(
        {
            'cudagraph_mode': 'FULL_AND_PIECEWISE',
            'cudagraph_capture_sizes': [
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                18, 20, 24, 28, 32, 40, 48, 64,
            ],
            'max_cudagraph_capture_size': 64,
        },
        separators=(',', ':'),
    )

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
                f'(setsid nohup {dp_bench.VLLM_PY} -m vllm.entrypoints.cli.main serve "{mcfg["path"]}" '
                f'--served-model-name {mcfg["served"]} {mcfg["extra_flags"]} '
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
            dp_bench.ssh(h, p_cmd)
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
                f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_DP_PP_SYNC_BATCH_QUEUE=1 '
                f'VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1; '
                f'(setsid nohup {dp_bench.VLLM_PY} -m vllm.entrypoints.cli.main serve "{mcfg["path"]}" '
                f'--served-model-name {mcfg["served"]} {mcfg["extra_flags"]} '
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
            dp_bench.ssh(h, d_cmd)
        time.sleep(0.5)

    return p_urls, d_urls


dp_bench.launch_base3_dp4 = launch_base3_dp4_mistral4

if __name__ == '__main__':
    # Patch argparse choices in dp_bench.main via sys.argv check
    import argparse
    _orig_add_argument = argparse.ArgumentParser.add_argument

    def _patched_add_argument(self, *args, **kwargs):
        if args and args[0] == '--model' and 'choices' in kwargs:
            kwargs['choices'] = [*kwargs['choices'], 'mistral4']
        return _orig_add_argument(self, *args, **kwargs)

    argparse.ArgumentParser.add_argument = _patched_add_argument
    dp_bench.main()
