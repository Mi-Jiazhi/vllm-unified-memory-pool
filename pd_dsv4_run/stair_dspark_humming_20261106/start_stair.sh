#!/usr/bin/env bash
# One single-host TP8 P or D for the decode staircase (Humming W4A8 / DSpark A/B).
# Same engine settings as scripts12n/start_main.sh (cc1d020 + fixes, cu129 venv),
# but: Model Runner V2 for every instance (DSpark requires it), P -> D over
# MooncakeConnector only (no MooncakeStore), and D without prefix caching so
# every request pulls its full context from P (as the L6 staircase).
# Usage: start_stair.sh prefill|decode
# Required env: MODEL_PATH, INST_PORT, GROUP_HOSTS (no_proxy);
#   P: INST_BOOTSTRAP_PORT.
# Knobs: STAIR_MOE_BACKEND (marlin | humming), STAIR_W4A8 (0 | 1: Humming FP8
#   per-token activations), STAIR_SPEC_K (0 = no speculative decoding, N = DSpark
#   with N draft tokens; P and D must agree, the draft layers carry KV),
#   STAIR_D_GPU_MEM_UTIL (0.93), STAIR_CG_SIZES (D cudagraph capture sizes),
#   STAIR_D_MAX_BATCHED_TOKENS (2048).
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
export VLLM_PREFIX_CACHE_RETENTION_INTERVAL=${STAIR_RETENTION:-16384} VLLM_ENGINE_READY_TIMEOUT_S=3600
export NCCL_SOCKET_IFNAME=bond1 NCCL_IB_GID_INDEX=3
export VLLM_SERVER_DEV_MODE=1
export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0
export PYTHONHASHSEED=0 VLLM_HOST_IP="$MY_IP"
export VLLM_MOONCAKE_BOOTSTRAP_PORT="${INST_BOOTSTRAP_PORT:-8998}"
export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=10800
export VLLM_USE_V2_MODEL_RUNNER=1

MOE=(--moe-backend "${STAIR_MOE_BACKEND:-marlin}")
if [[ "${STAIR_W4A8:-0}" == 1 ]]; then
  [[ "${STAIR_MOE_BACKEND:-}" == humming ]] || { echo "STAIR_W4A8=1 needs STAIR_MOE_BACKEND=humming" >&2; exit 2; }
  export VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'
fi
SPEC=()
if [[ "${STAIR_SPEC_K:-0}" != 0 ]]; then
  SPEC=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${STAIR_SPEC_K},\"draft_sample_method\":\"greedy\"}")
fi

P2P="{\"kv_connector\": \"MooncakeConnector\", \"kv_role\": \"ROLE\", \"kv_connector_extra_config\": {\"mooncake_protocol\": \"rdma\", \"device_name\": \"$RDMA_DEVS\"}}"
COMMON=(
  "$MODEL" --served-model-name dsv4-pro --trust-remote-code
  --kv-cache-dtype fp8_ds_mla
  --max-model-len 262144 --max-num-batched-tokens 8192 --enable-chunked-prefill
  --tensor-parallel-size 8 --enable-expert-parallel --seed 42 --no-enable-log-requests
  --host 0.0.0.0 --port "${INST_PORT:?set INST_PORT}" "${MOE[@]}" "${SPEC[@]}"
)

if [[ "$ROLE" == prefill ]]; then
  exec env VLLM_PORT=20000 "$PY" -m vllm.entrypoints.cli.main serve "${COMMON[@]}" \
    --enable-prefix-caching --gpu-memory-utilization 0.90 --max-num-seqs 128 --enforce-eager \
    --kv-transfer-config "${P2P/ROLE/kv_producer}"
elif [[ "$ROLE" == decode ]]; then
  CG="${STAIR_CG_SIZES:-[1,2,4,8,16,24,32,40,48,56,64,80,96,128,160,192,256,320,384,448,512]}"
  # D never prefills (its KV comes from P); a smaller token budget keeps the
  # profiling pass within memory for kernels with large per-token workspaces.
  exec env VLLM_PORT=30000 "$PY" -m vllm.entrypoints.cli.main serve "${COMMON[@]}" \
    --max-num-batched-tokens "${STAIR_D_MAX_BATCHED_TOKENS:-2048}" --no-enable-prefix-caching \
    --attention-config '{"backend":"FLASHMLA_SPARSE_DSV4"}' \
    --gpu-memory-utilization "${STAIR_D_GPU_MEM_UTIL:-0.93}" --max-num-seqs 256 \
    --distributed-executor-backend mp \
    --compilation-config "{\"mode\":0,\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":$CG}" \
    --kv-transfer-config "${P2P/ROLE/kv_consumer}"
else
  echo "unknown role: $ROLE" >&2
  exit 2
fi
