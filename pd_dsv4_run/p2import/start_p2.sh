#!/usr/bin/env bash
# Start the standalone prefill node P2 of a 2P1D deployment
# (pd_dsv4_run/PLAN_p2_import_handoff.md): one host, PP2 x TP4 (stage 0 on
# GPU 0-3, stage 1 on GPU 4-7), a Unified KV producer with the paired P1's
# layer split, groups and page sizes, but no consumer: no conservation pool,
# no peer fetch, no MPS, no store. P1 pulls each finished request over NIXL.
# Model arguments match scripts3m/start_3m.sh's P so the KV layout is
# identical.
# Required env: MODEL_PATH, VLLM_PYTHON, AGX_ROOT, PAIR_A, PAIR_B, PAIR_C
#   (this host), UKV_TREE_NAME.
# Optional env: UKV_P2_PORT (8100), UKV_P2_SIDE_PORT (5558),
#   UKV_P2_LEASE_S (600: how long a finished request waits for P1's pull),
#   UKV_P2_UCX_NET_DEVICES (bond1), UKV_MAX_NUM_SEQS (128),
#   UKV_MAX_BATCHED_TOKENS (8192), UKV_P_GPU_MEM_UTIL (0.92),
#   UKV_MODEL_KIND (pro), UKV_DSV4_O_PROJ_FP8, UKV_P_DEEP_GEMM,
#   UKV_P_RETENTION_INTERVAL (4096), UKV_GC_DISABLE_FULL_COLLECTIONS (1),
#   UKV_P_EXTRA_ARGS, UKV_P2_EXTRA_ENV (VAR=VALUE words, applied last),
#   UKV_P2_STORE (1 = also MooncakeStoreConnector against the shared store).
set -euo pipefail

MODEL=${MODEL_PATH:?set MODEL_PATH}
PY=${VLLM_PYTHON:?set VLLM_PYTHON}
TREE=${AGX_ROOT:?set AGX_ROOT}/trees/${UKV_TREE_NAME:?set UKV_TREE_NAME}
export PYTHONPATH="$TREE:${TREE}_ext"
cd "$TREE"

for var in $(compgen -e | grep -E '^(UNIFIED_KV|UKV_INJECT)'); do unset "$var"; done
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0
export VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=${UKV_DSV4_O_PROJ_FP8:-0} VLLM_DEEP_GEMM_WARMUP=skip
export VLLM_GC_DISABLE_FULL_COLLECTIONS=${UKV_GC_DISABLE_FULL_COLLECTIONS:-1}
export VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=90
export VLLM_KV_CACHE_LAYOUT=HND VLLM_SERVER_DEV_MODE=1
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
# Same seed as P1: block hashes must agree.
export PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

export UNIFIED_KV=1 UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=1
export UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16
export UNIFIED_KV_WARM_POLICY=score_topk UNIFIED_KV_WARM_PAGE_BUDGET=0
export UNIFIED_KV_RESIDENT_PAGE_RATIO=0.4
# Nothing consumes P2's pages in place, so none of the conservation stack.
export UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 UNIFIED_KV_APC_RESTORE=0
export UNIFIED_KV_PRODUCER_C4A_PERMUTE=0 UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=0

MY_IP=$(ifconfig bond1 | awk '/inet /{print $2}')
export NIXL_BACKEND=UCX
export UCX_NET_DEVICES=${UKV_P2_UCX_NET_DEVICES:-bond1}
if [[ "$UCX_NET_DEVICES" == *mlx5* ]]; then
  export UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all
fi
export VLLM_HOST_IP="$MY_IP" NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 \
  NCCL_IB_GID_INDEX=3 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0 \
  VLLM_NIXL_SIDE_CHANNEL_HOST="$MY_IP" VLLM_NIXL_SIDE_CHANNEL_PORT="${UKV_P2_SIDE_PORT:-5558}"
NO_PROXY_HOSTS="127.0.0.1,localhost,${PAIR_A:?},${PAIR_B:?},${PAIR_C:?}"
export no_proxy="$NO_PROXY_HOSTS" NO_PROXY="$NO_PROXY_HOSTS"

P_ENV=("VLLM_PREFIX_CACHE_RETENTION_INTERVAL=${UKV_P_RETENTION_INTERVAL:-4096}")
P_LINEAR=()
if [[ "${UKV_P_DEEP_GEMM:-0}" == 1 ]]; then
  P_ENV+=(VLLM_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax)
  P_LINEAR=(--linear-backend deep_gemm)
fi
for kv in ${UKV_P2_EXTRA_ENV:-}; do export "$kv"; done
read -r -a P_EXTRA <<< "${UKV_P_EXTRA_ARGS:-}"

COMMON=(
  "$MODEL" --served-model-name dsv4-flash --trust-remote-code
  --max-model-len 262144 --max-num-batched-tokens "${UKV_MAX_BATCHED_TOKENS:-8192}"
  --enable-chunked-prefill --seed 42 --no-enable-log-requests
  --reasoning-parser deepseek_v4
  --tokenizer-mode deepseek_v4 --linear-backend triton
  --kv-cache-dtype fp8 --tensor-parallel-size 4 --enable-expert-parallel
  --max-num-seqs "${UKV_MAX_NUM_SEQS:-128}" --shutdown-timeout 120 --dynamic-sparse-token-budget 0
  --pipeline-parallel-size 2 --distributed-executor-backend mp
)
if [[ "${UKV_MODEL_KIND:-pro}" != pro ]]; then
  COMMON+=(--moe-backend triton --hf-overrides '{"expert_dtype":"fp8"}')
fi
NIXL_CONFIG='{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_connector_extra_config":{"kv_lease_duration":'"${UKV_P2_LEASE_S:-600}"'}}'
KV_CONFIG=$NIXL_CONFIG
if [[ "${UKV_P2_STORE:-0}" == 1 ]]; then
  # The shared store on A (run_case_p2i.py writes C's client config): load
  # prefixes like P1 and save every computed block. Nothing rewrites P2's
  # pages after the prefill, so plain per-step saves are safe here.
  export MOONCAKE_CONFIG_PATH=/tmp/mooncake_3m.json MC_MAX_MR_SIZE=1073741824
  KV_CONFIG='{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":['"$NIXL_CONFIG"',{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"lookup_rpc_port":11}}]}}'
fi

exec env "${P_ENV[@]}" "$PY" -m vllm.entrypoints.cli.main serve \
  "${COMMON[@]}" "${P_LINEAR[@]}" --port "${UKV_P2_PORT:-8100}" \
  --device-ids 0,1,2,3,4,5,6,7 \
  --gpu-memory-utilization "${UKV_P_GPU_MEM_UTIL:-0.92}" --enforce-eager --enable-prefix-caching \
  --kv-transfer-config "$KV_CONFIG" "${P_EXTRA[@]}"
