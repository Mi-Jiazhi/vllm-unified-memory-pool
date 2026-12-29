#!/usr/bin/env bash
# Start one role / host half of a two-host P/D deployment for the AgentX
# three-mode comparison (pd_dsv4_run/PLAN_agentx_pro_3modes_2node.md), derived
# from scripts/start_ukv_4p4d_2node.sh. Every engine loads the frozen headrb1
# tree.
# Usage: start_3m.sh prefill|prefill2|decode
# Required env: MODEL_PATH, VLLM_PYTHON, PAIR_A, PAIR_B, UKV_NODE_RANK (0 = A).
# Mode env:
#   UKV_ENABLE (default 1): 0 = native vLLM P/D (NIXL handoff, no conserve
#     pool, no peer fetch, no MPS).
#   UKV_LAYOUT (default pp): pp = each engine PP2 over both hosts, stage k of P
#     (GPU 0-3) and D (GPU 4-7) on host k; split = P whole on A, D whole on B,
#     each TP${UKV_TP} on GPU 0-7 (native only).
#   UKV_STORE (default 0): 1 = P runs MultiConnector[Nixl, MooncakeStore]
#     against the store on A:50051; with Unified KV the store saves finalized
#     prefixes only (save_on_finalize), natively every computed block.
# Optional env: AGX_ROOT (default /dockerdata/agentx_repro), UKV_TP / UKV_PP,
#   UKV_MAX_NUM_SEQS (128), UKV_MAX_BATCHED_TOKENS (8192), UKV_D_CAPTURE (128),
#   UKV_P_GPU_MEM_UTIL (0.92), UKV_DECODE_GPU_MEM_UTIL (0.90),
#   UKV_P_PORT / UKV_D_PORT (8100 / 8200), UKV_MODEL_KIND (pro),
#   UKV_DSV4_O_PROJ_FP8, UKV_P_DEEP_GEMM, UKV_D_DEEP_GEMM,
#   UKV_P_RETENTION_INTERVAL (4096), UKV_TOKEN_BUFFER_SLOTS,
#   UKV_APC_RESTORE_TIMEOUT_S, UKV_STORE_EXPORT_AT_HANDOFF,
#   UKV_STORE_EXPORT_TAIL_SEGMENTS (Unified KV only),
#   UKV_GC_DISABLE_FULL_COLLECTIONS (1 = no automatic oldest-generation GC
#   collections in either role; 0 = stock vLLM GC).
#   UKV_P_EXTRA_ARGS (space-separated CLI words appended to P's serve command on both hosts),
#   UKV_D_EXTRA_ARGS (the same for D, e.g. --moe-backend humming).
#   UKV_P_NO_EP=1: P shards MoE with TP (default EP), as UKV_D_NO_EP for D.
# Diagnostics: UKV_MPS (default 1; 0 = Unified KV without MPS), UKV_EXTRA_ENV
#   (space-separated VAR=VALUE words exported for both roles, applied last).
set -euo pipefail

ROLE=${1:?usage: $0 prefill|decode}
MODEL=${MODEL_PATH:?set MODEL_PATH}
PY=${VLLM_PYTHON:?set VLLM_PYTHON}
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
AGX_ROOT=${AGX_ROOT:-/dockerdata/agentx_repro}
UKV=${UKV_ENABLE:-1}
LAYOUT=${UKV_LAYOUT:-pp}
STORE=${UKV_STORE:-0}
NODE_RANK=${UKV_NODE_RANK:?set UKV_NODE_RANK}
if [[ "$LAYOUT" == split && "$UKV" == 1 ]]; then
  echo "UKV_LAYOUT=split needs UKV_ENABLE=0 (peer fetch is CUDA IPC, same host only)" >&2
  exit 2
fi

TREE=$AGX_ROOT/trees/${UKV_TREE_NAME:-headrb1}
export PYTHONPATH="$TREE:${TREE}_ext"
cd "$TREE"

for var in $(compgen -e | grep -E '^(UNIFIED_KV|UKV_INJECT)'); do unset "$var"; done
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
# TileLang JIT-compiles kernels for new shapes (Pro's hidden size); the pip
# nvcc it otherwise falls back to lacks the CCCL headers.
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0
export VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=${UKV_DSV4_O_PROJ_FP8:-0} VLLM_DEEP_GEMM_WARMUP=skip
export VLLM_GC_DISABLE_FULL_COLLECTIONS=${UKV_GC_DISABLE_FULL_COLLECTIONS:-1}
export VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=90
export VLLM_KV_CACHE_LAYOUT=HND VLLM_SERVER_DEV_MODE=1
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
# Same seed on every engine keeps block hashes (and store keys) comparable.
export PYTHONHASHSEED=0
export NIXL_BACKEND=UCX
if [[ "$LAYOUT" == split ]]; then
  # The handoff crosses hosts: RoCE on the eight bonded ports (GID 3, as NCCL).
  export UCX_NET_DEVICES=${UKV_UCX_NET_DEVICES:-mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1}
  export UCX_IB_GID_INDEX=3
else
  export UCX_NET_DEVICES=bond1
fi
export UNIFIED_KV=$UKV
if [[ "$UKV" == 1 ]]; then
  if [[ "${UKV_MODEL_KIND:-pro}" != glm51 ]]; then
    export UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16
  fi
  export UNIFIED_KV_WARM_POLICY=score_topk UNIFIED_KV_WARM_PAGE_BUDGET=0
  export UNIFIED_KV_RESIDENT_PAGE_RATIO=0.4 UNIFIED_KV_REQUIRE_HANDOFF=1
  export UNIFIED_KV_CONSERVE_POOL=1 UNIFIED_KV_PEER_FETCH=1
  if [[ "${UKV_MPS:-1}" == 1 ]]; then
    export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps/log
  fi
else
  export UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0
fi
# Peer fetch resolves the other side's GPU by UUID, so both roles see all GPUs
# and pin their compute with --device-ids.
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# shellcheck source=/dev/null
source "$SCRIPTS/env_pair.sh"
export "${NET_ENV[@]}"
export no_proxy="127.0.0.1,localhost,$A_IP,$B_IP" NO_PROXY="127.0.0.1,localhost,$A_IP,$B_IP"

P_KV_TRANSFER_CONFIG='{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
P_ENV=()
D_ENV=()
if [[ "$UKV" == 1 ]]; then
  if [[ -n "${UKV_TOKEN_BUFFER_SLOTS:-}" ]]; then
    D_ENV+=("UNIFIED_KV_TOKEN_BUFFER_SLOTS=$UKV_TOKEN_BUFFER_SLOTS")
  fi
  if [[ -n "${UKV_APC_RESTORE_TIMEOUT_S:-}" ]]; then
    export UNIFIED_KV_APC_RESTORE_TIMEOUT_S="$UKV_APC_RESTORE_TIMEOUT_S"
  fi
  if [[ -n "${UKV_STORE_EXPORT_AT_HANDOFF:-}" ]]; then
    P_ENV+=("UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=$UKV_STORE_EXPORT_AT_HANDOFF")
  fi
  if [[ -n "${UKV_STORE_EXPORT_TAIL_SEGMENTS:-}" ]]; then
    P_ENV+=("UNIFIED_KV_STORE_EXPORT_TAIL_SEGMENTS=$UKV_STORE_EXPORT_TAIL_SEGMENTS")
  fi
fi
if [[ "${UKV_MODEL_KIND:-pro}" == glm51 || "${UKV_P_RETENTION_INTERVAL:-}" == none ]]; then
  unset VLLM_PREFIX_CACHE_RETENTION_INTERVAL
else
  P_ENV+=("VLLM_PREFIX_CACHE_RETENTION_INTERVAL=${UKV_P_RETENTION_INTERVAL:-4096}")
fi
# The later --linear-backend overrides COMMON's triton.
P_LINEAR=()
D_LINEAR=()
if [[ "${UKV_P_DEEP_GEMM:-0}" == 1 ]]; then
  P_ENV+=(VLLM_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax)
  P_LINEAR=(--linear-backend deep_gemm)
fi
if [[ "${UKV_D_DEEP_GEMM:-0}" == 1 ]]; then
  D_ENV+=(VLLM_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax)
  D_LINEAR=(--linear-backend deep_gemm)
fi
if [[ "$STORE" == 1 ]]; then
  P_ENV+=("MOONCAKE_CONFIG_PATH=/tmp/mooncake_3m.json")
  if [[ "$UKV" == 1 ]]; then
    # P exports each finalized prefix (restore commit) to the store and loads
    # store hits; D extends restores with generated pages when the policy allows.
    export UNIFIED_KV_STORE_EXPORT=1
    STORE_EXTRA='{"save_on_finalize":true,"lookup_rpc_port":11}'
  else
    STORE_EXTRA='{"lookup_rpc_port":11}'
  fi
  P_KV_TRANSFER_CONFIG='{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_producer"},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":'"$STORE_EXTRA"'}]}}'
fi
for kv in ${UKV_EXTRA_ENV:-}; do export "$kv"; done
read -r -a P_EXTRA_ENV <<< "${UKV_P_EXTRA_ENV:-}"
P_ENV+=("${P_EXTRA_ENV[@]}")
# UKV_D_EXTRA_ENV: VAR=VALUE words for D only (e.g. the PP decode cadence).
read -r -a D_EXTRA_ENV <<< "${UKV_D_EXTRA_ENV:-}"
D_ENV+=("${D_EXTRA_ENV[@]}")
read -r -a P_EXTRA <<< "${UKV_P_EXTRA_ARGS:-}"
read -r -a D_EXTRA <<< "${UKV_D_EXTRA_ARGS:-}"
# UKV_D_WRAP: command words prepended to D's serve command on both hosts (e.g. nsys launch ...).
read -r -a D_WRAP <<< "${UKV_D_WRAP:-}"

numa_cmd() {
  if [[ "$LAYOUT" == pp ]] && command -v numactl >/dev/null 2>&1; then
    echo "numactl --cpunodebind=$1 --preferred=$1"
  fi
}

if [[ "${UKV_MODEL_KIND:-pro}" == glm51 ]]; then
  unset VLLM_KV_CACHE_LAYOUT
  export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=${VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER:-0}
  COMMON=(
    "$MODEL" --served-model-name "${UKV_SERVED_MODEL:-glm-5.1}" --trust-remote-code
    --max-model-len "${UKV_MAX_MODEL_LEN:-202752}" --max-num-batched-tokens "${UKV_MAX_BATCHED_TOKENS:-8192}"
    --enable-chunked-prefill --seed 42 --no-enable-log-requests
    --reasoning-parser glm45
    --kv-cache-dtype "${UKV_KV_DTYPE:-fp8_ds_mla}" --tensor-parallel-size "${UKV_TP:-4}" --enable-expert-parallel
    --max-num-seqs "${UKV_MAX_NUM_SEQS:-128}" --shutdown-timeout 120
  )
else
  COMMON=(
    "$MODEL" --served-model-name "${UKV_SERVED_MODEL:-dsv4-flash}" --trust-remote-code
    --max-model-len "${UKV_MAX_MODEL_LEN:-262144}" --max-num-batched-tokens "${UKV_MAX_BATCHED_TOKENS:-8192}"
    --enable-chunked-prefill --seed 42 --no-enable-log-requests
    --reasoning-parser deepseek_v4
    --tokenizer-mode deepseek_v4 --linear-backend triton
    --kv-cache-dtype fp8 --tensor-parallel-size "${UKV_TP:-4}" --enable-expert-parallel
    --max-num-seqs "${UKV_MAX_NUM_SEQS:-128}" --shutdown-timeout 120 --dynamic-sparse-token-budget 0
  )
  if [[ "${UKV_MODEL_KIND:-pro}" != pro ]]; then
    COMMON+=(--moe-backend triton --hf-overrides '{"expert_dtype":"fp8"}')
  fi
fi
if [[ "${UKV_PP:-1}" != 1 ]]; then
  COMMON+=(--pipeline-parallel-size "$UKV_PP" --distributed-executor-backend mp)
fi
P_PORT=${UKV_P_PORT:-8100}
P2_PORT=${UKV_P2_PORT:-8101}
P2_MASTER_PORT=${UKV_P2_MASTER_PORT:-29620}
D_PORT=${UKV_D_PORT:-8200}
if [[ "$LAYOUT" == split ]]; then
  # One whole engine per host: P on A, D on B, each with its API server.
  P_NODE=(--port "$P_PORT")
  P2_NODE=(--port "$P2_PORT")
  D_NODE=(--port "$D_PORT")
  P_GPUS=0,1,2,3,4,5,6,7
  P2_GPUS=0,1,2,3,4,5,6,7
  D_GPUS=0,1,2,3,4,5,6,7
else
  # Stage k of every engine runs on host k; non-zero ranks are headless.
  P_NODE=(--port "$P_PORT")
  P2_NODE=(--port "$P2_PORT")
  D_NODE=(--port "$D_PORT")
  if [[ "$NODE_RANK" != 0 ]]; then
    P_NODE=(--headless)
    P2_NODE=(--headless)
    D_NODE=(--headless)
  fi
  P_NODE+=(--nnodes 2 --node-rank "$NODE_RANK" --master-addr "$A_IP" --master-port "$P_MASTER_PORT")
  P2_NODE+=(--nnodes 2 --node-rank "$NODE_RANK" --master-addr "$A_IP" --master-port "$P2_MASTER_PORT")
  D_NODE+=(--nnodes 2 --node-rank "$NODE_RANK" --master-addr "$A_IP" --master-port "$D_MASTER_PORT")
  P_GPUS=0,1,2,3
  P2_GPUS=4,5,6,7
  D_GPUS=4,5,6,7
fi

if [[ "$ROLE" == prefill || "$ROLE" == prefill2 ]]; then
  # UKV_P_NO_EP=1: P shards MoE experts with TP instead of EP.
  if [[ "${UKV_P_NO_EP:-0}" == 1 ]]; then
    P_COMMON=()
    for arg in "${COMMON[@]}"; do [[ "$arg" == --enable-expert-parallel ]] || P_COMMON+=("$arg"); done
    COMMON=("${P_COMMON[@]}")
  fi
  if [[ "$UKV" == 1 ]]; then
    P_ENV+=(UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=1)
  fi
  ROLE_NODE=("${P_NODE[@]}")
  ROLE_GPUS="$P_GPUS"
  ROLE_NUMA="${NUMA_NODE_P:-0}"
  ROLE_SIDE_PORT=5559
  if [[ "$ROLE" == prefill2 ]]; then
    ROLE_NODE=("${P2_NODE[@]}")
    ROLE_GPUS="$P2_GPUS"
    ROLE_NUMA="${NUMA_NODE_D:-1}"
    ROLE_SIDE_PORT=5569
  fi
  if [[ -n "${UKV_P_UCX_NET_DEVICES:-}" ]]; then
    P_ENV+=("UCX_NET_DEVICES=$UKV_P_UCX_NET_DEVICES")
    if [[ "$UKV_P_UCX_NET_DEVICES" == *mlx5* ]]; then
      P_ENV+=(UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all)
    fi
  fi
  if [[ "${UKV_PURE_STORE_P:-0}" == 1 ]]; then
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    LOOKUP_PORT=11
    CTRL_P=29650
    CMD_P=29651
    if [[ "$ROLE" == prefill2 ]]; then
      LOOKUP_PORT=12
      CTRL_P=29660
      CMD_P=29661
    fi
    if [[ "${UKV_HELPER_IMPORT_SRC:-0}" == 1 ]]; then
      LEASE_S=${UKV_HELPER_LEASE_S:-600}
      NIXL_SUB="{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":{\"kv_lease_duration\":$LEASE_S}}"
      STORE_SUB="{\"kv_connector\":\"MooncakeStoreConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"lookup_rpc_port\":$LOOKUP_PORT}}"
      P_KV_TRANSFER_CONFIG="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":{\"connectors\":[$NIXL_SUB,$STORE_SUB]}}"
      P_ENV+=(
        UNIFIED_KV_STANDALONE_C4A_PERMUTE=1
        UNIFIED_KV_C4A_EXPORT_BEFORE_SWAP=1
        UNIFIED_KV_PRODUCER_C4A_PERMUTE=1
        UNIFIED_KV_C4A_PERMUTE_KEYS=evict
        UNIFIED_KV_PRODUCER_C4A_APC=1
      )
    else
      P_KV_TRANSFER_CONFIG="{\"kv_connector\":\"MooncakeStoreConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"lookup_rpc_port\":$LOOKUP_PORT}}"
    fi
    P_ENV+=(
      VLLM_DISABLE_LAYOUT_GRAPH=1
      UNIFIED_KV_CONSERVE_POOL=0
      UNIFIED_KV_PEER_FETCH=0
      UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=0
      UNIFIED_KV_APC_RESTORE=0
      UNIFIED_KV_STORE_EXPORT=0
      UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=0
      UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE=0
      UNIFIED_KV_STORE_SYNC_FINAL_PUT=1
      UNIFIED_KV_STORE_SAVE_PRE_DECODE_TAIL=1
      SMCUT_RESERVE=0
      SMCUT_MARLIN_RESERVE=0
      VLLM_HUMMING_MOE_RESERVED_SMS=0
      "UNIFIED_KV_CTRL_PORT=$CTRL_P"
      "UNIFIED_KV_CMD_PORT=$CMD_P"
    )
  fi
  # shellcheck disable=SC2046
  exec env VLLM_NIXL_SIDE_CHANNEL_PORT="$ROLE_SIDE_PORT" "${P_ENV[@]}" \
    $(numa_cmd "$ROLE_NUMA") \
    "$PY" -m vllm.entrypoints.cli.main serve \
      "${COMMON[@]}" "${P_LINEAR[@]}" "${ROLE_NODE[@]}" --device-ids "$ROLE_GPUS" \
      --gpu-memory-utilization "${UKV_P_GPU_MEM_UTIL:-0.92}" --enforce-eager --enable-prefix-caching \
      --kv-transfer-config "$P_KV_TRANSFER_CONFIG" "${P_EXTRA[@]}"
elif [[ "$ROLE" == decode ]]; then
  # UKV_D_NO_EP=1: D shards MoE experts with TP instead of EP.
  if [[ "${UKV_D_NO_EP:-0}" == 1 ]]; then
    D_COMMON=()
    for arg in "${COMMON[@]}"; do [[ "$arg" == --enable-expert-parallel ]] || D_COMMON+=("$arg"); done
    COMMON=("${D_COMMON[@]}")
  fi
  if [[ "$UKV" == 1 ]]; then
    D_ENV+=(UNIFIED_KV_ROLE=consumer UNIFIED_KV_PAGE_PLACEMENT=worker
      UNIFIED_KV_PRODUCER_APC=0 UNIFIED_KV_PREFIX_CACHE_RATIO=0)
  fi
  D_COMP_CFG=${UKV_D_COMPILATION_CONFIG:-"{\"max_cudagraph_capture_size\":${UKV_D_CAPTURE:-128},\"cudagraph_mode\":\"FULL_AND_PIECEWISE\"}"}
  # shellcheck disable=SC2046
  exec env VLLM_NIXL_SIDE_CHANNEL_PORT=5659 \
    VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS="${UKV_ESTIMATE_CUDAGRAPHS:-0}" "${D_ENV[@]}" \
    $(numa_cmd "${NUMA_NODE_D:-1}") \
    "${D_WRAP[@]}" "$PY" -m vllm.entrypoints.cli.main serve \
      "${COMMON[@]}" "${D_LINEAR[@]}" "${D_NODE[@]}" --device-ids "$D_GPUS" \
      --max-num-seqs "${UKV_D_MAX_NUM_SEQS:-${UKV_MAX_NUM_SEQS:-128}}" \
      --max-num-batched-tokens "${UKV_D_MAX_BATCHED_TOKENS:-${UKV_MAX_BATCHED_TOKENS:-8192}}" \
      --gpu-memory-utilization "${UKV_DECODE_GPU_MEM_UTIL:-0.90}" \
      --no-enable-prefix-caching \
      --compilation-config "$D_COMP_CFG" \
      --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' "${D_EXTRA[@]}"
else
  echo "unknown role: $ROLE" >&2
  exit 2
fi
