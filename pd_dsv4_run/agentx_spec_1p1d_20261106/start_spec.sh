#!/usr/bin/env bash
# One single-host TP8 P or D for the AgentX 1P1D speculative-decoding comparison
# (DSpark k=7 / DSpark k=3 / MTP / none, D with Humming W4A8 indexed GEMM).
# Engine settings follow stair_dspark_humming_20261106/start_stair.sh (cc1d020 +
# fixes, Model Runner V2 everywhere, P -> D over MooncakeConnector, D without
# prefix caching and with --max-num-batched-tokens 2048), plus a MooncakeStore
# tier behind P's prefix cache (as the formal AgentX runs) and the DeepSeek-V4
# reasoning parser.
# Usage: start_spec.sh prefill|decode
# Required env: MODEL_PATH, INST_PORT, GROUP_HOSTS (no_proxy);
#   P: INST_BOOTSTRAP_PORT.
# Knobs: SPEC_METHOD (none | dspark | mtp; P and D must agree, the draft layers
#   carry KV), SPEC_K, SPEC_DRAFT_SAMPLE (probabilistic), D_MOE_BACKEND
#   (humming | marlin), D_W4A8 (1), P_STORE (1: MultiConnector[MooncakeStore,
#   MooncakeConnector] on P, needs store_12n.sh's /tmp/mooncake_12n.json),
#   RETENTION (2048), D_GPU_MEM_UTIL (0.93), D_MAX_BATCHED_TOKENS (2048),
#   D_CG_SIZES, RUNNER_V2 (1; DSpark needs it), SPEC_EXTRA (more speculative
#   config members, e.g. ,"rejection_sample_method":"synthetic"), HF_OVERRIDES
#   (JSON), D_KV_CACHE_MEMORY (bytes), P_GPU_MEM_UTIL (0.90),
#   GC_FREEZE_INTERVAL (VLLM_ENGINE_GC_FREEZE_INTERVAL), D_PROFILER_DIR (torch
#   traces of 30 D iterations per POST /start_profile), D_SWAPAB_TABLE
#   (VLLM_FP8_SWAPAB_TABLE, fix ⑫), D_SHARED_BEFORE_ROUTED (1:
#   VLLM_SHARED_EXPERTS_BEFORE_ROUTED, fix ⑬).
set -euo pipefail

ROLE=${1:?usage: $0 prefill|decode}
PY=${MAIN_PYTHON:-/dockerdata/.vllm_main/bin/python}
TREE=${MAIN_TREE:-/dockerdata/vllm_main_ab}
[[ -f $TREE/vllm/__init__.py ]] || { echo "no vLLM tree at $TREE" >&2; exit 2; }
export PYTHONPATH="$TREE"
MODEL=${MODEL_PATH:?set MODEL_PATH}
RDMA_DEVS=mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8
MY_IP=$(ifconfig bond1 | awk '/inet /{print $2}')
NO_PROXY_HOSTS="127.0.0.1,localhost,${GROUP_HOSTS// /,}"

unset MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="$NO_PROXY_HOSTS" NO_PROXY="$NO_PROXY_HOSTS"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# 16384 left the DSpark P at 78% prefix hits (stair_dspark_humming_20261106).
export VLLM_PREFIX_CACHE_RETENTION_INTERVAL=${RETENTION:-2048} VLLM_ENGINE_READY_TIMEOUT_S=3600
export NCCL_SOCKET_IFNAME=bond1 NCCL_IB_GID_INDEX=3
export VLLM_SERVER_DEV_MODE=1
export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0
export PYTHONHASHSEED=0 VLLM_HOST_IP="$MY_IP"
export MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824
export VLLM_MOONCAKE_BOOTSTRAP_PORT="${INST_BOOTSTRAP_PORT:-8998}"
export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=10800
export VLLM_USE_V2_MODEL_RUNNER=${RUNNER_V2:-1}
[[ -n "${GC_FREEZE_INTERVAL:-}" ]] && export VLLM_ENGINE_GC_FREEZE_INTERVAL=$GC_FREEZE_INTERVAL

SPEC=()
case "${SPEC_METHOD:-none}" in
  none) ;;
  dspark|mtp)
    SPEC=(--speculative-config "{\"method\":\"$SPEC_METHOD\",\"num_speculative_tokens\":${SPEC_K:?set SPEC_K},\"draft_sample_method\":\"${SPEC_DRAFT_SAMPLE:-probabilistic}\"${SPEC_EXTRA:-}}")
    ;;
  *) echo "unknown SPEC_METHOD: $SPEC_METHOD" >&2; exit 2 ;;
esac

P2P_EXTRA="{\"mooncake_protocol\": \"rdma\", \"device_name\": \"$RDMA_DEVS\"}"
COMMON=(
  "$MODEL" --served-model-name dsv4-pro --trust-remote-code
  --reasoning-parser deepseek_v4 --kv-cache-dtype fp8_ds_mla
  --max-model-len 262144 --max-num-batched-tokens 8192 --enable-chunked-prefill
  --tensor-parallel-size 8 --enable-expert-parallel --seed 42 --no-enable-log-requests
  --host 0.0.0.0 --port "${INST_PORT:?set INST_PORT}" "${SPEC[@]}"
)
[[ -n "${HF_OVERRIDES:-}" ]] && COMMON+=(--hf-overrides "$HF_OVERRIDES")

if [[ "$ROLE" == prefill ]]; then
  if [[ "${P_STORE:-1}" == 1 ]]; then
    # Fix ⑨: with a drafter the store never hits unless it ignores EAGLE.
    [[ "${SPEC_METHOD:-none}" != none ]] && export VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1
    # Store first: mounting its segment holds the GIL, and P's bootstrap server
    # must only start after it (otherwise D's registrations time out).
    P_KV="{\"kv_connector\": \"MultiConnector\", \"kv_role\": \"kv_both\", \"kv_connector_extra_config\": {\"connectors\": [
      {\"kv_connector\": \"MooncakeStoreConnector\", \"kv_role\": \"kv_both\"},
      {\"kv_connector\": \"MooncakeConnector\", \"kv_role\": \"kv_producer\", \"kv_connector_extra_config\": $P2P_EXTRA}]}}"
  else
    P_KV="{\"kv_connector\": \"MooncakeConnector\", \"kv_role\": \"kv_producer\", \"kv_connector_extra_config\": $P2P_EXTRA}"
  fi
  exec env VLLM_PORT=20000 "$PY" -m vllm.entrypoints.cli.main serve "${COMMON[@]}" \
    --moe-backend marlin --enable-prefix-caching --gpu-memory-utilization "${P_GPU_MEM_UTIL:-0.90}" \
    --max-num-seqs 128 --enforce-eager --kv-transfer-config "$P_KV"
elif [[ "$ROLE" == decode ]]; then
  D_MOE=${D_MOE_BACKEND:-humming}
  if [[ $D_MOE == humming ]]; then
    # Indexed GEMM: the auto (grouped) choice costs 39% of D's KV and is slower
    # than Marlin (stair_dspark_humming_20261106).
    export VLLM_HUMMING_MOE_GEMM_TYPE=1
    [[ "${D_W4A8:-1}" == 1 ]] && export VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'
  fi
  # Fix ⑫: swap-AB FP8 GEMM for the (N, K, M) in this table.
  [[ -n "${D_SWAPAB_TABLE:-}" ]] && export VLLM_FP8_SWAPAB_TABLE=$D_SWAPAB_TABLE
  # Fix ⑬: shared experts joined before the routed expert kernels.
  [[ "${D_SHARED_BEFORE_ROUTED:-0}" == 1 ]] && export VLLM_SHARED_EXPERTS_BEFORE_ROUTED=1
  CG="${D_CG_SIZES:-[1,2,4,8,16,24,32,40,48,56,64,80,96,128,160,192,256,320,384,448,512]}"
  D_KV=()
  [[ -n "${D_KV_CACHE_MEMORY:-}" ]] && D_KV=(--kv-cache-memory-bytes "$D_KV_CACHE_MEMORY")
  [[ -n "${D_PROFILER_DIR:-}" ]] && D_KV+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$D_PROFILER_DIR\",\"torch_profiler_with_stack\":false,\"max_iterations\":30,\"ignore_frontend\":true}")
  P2P="{\"kv_connector\": \"MooncakeConnector\", \"kv_role\": \"kv_consumer\", \"kv_connector_extra_config\": $P2P_EXTRA}"
  exec env VLLM_PORT=30000 "$PY" -m vllm.entrypoints.cli.main serve "${COMMON[@]}" \
    --moe-backend "$D_MOE" \
    --max-num-batched-tokens "${D_MAX_BATCHED_TOKENS:-2048}" --no-enable-prefix-caching \
    --attention-config '{"backend":"FLASHMLA_SPARSE_DSV4"}' \
    --gpu-memory-utilization "${D_GPU_MEM_UTIL:-0.93}" "${D_KV[@]}" --max-num-seqs 256 \
    --distributed-executor-backend mp \
    --compilation-config "{\"mode\":0,\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":$CG}" \
    --kv-transfer-config "$P2P"
else
  echo "unknown role: $ROLE" >&2
  exit 2
fi
