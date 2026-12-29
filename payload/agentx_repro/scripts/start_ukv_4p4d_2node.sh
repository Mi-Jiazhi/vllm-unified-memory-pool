#!/usr/bin/env bash
# Start one half of the 4P4D Unified KV (NIXL pull + peer fetch + conserve pool)
# deployment for the 256K AgentX test. Mirrors start_pd_4p4d.sh's common serving
# arguments; the engine flags and environment follow
# pd_dsv4_run/run_unified_kv_pd_longbench.sh.
# Required env: MODEL_PATH, VLLM_PYTHON, UKV_VARIANT (pre|post|head|headfix).
#   pre:  HEAD 7df816aa60 (before the producer prefix-cache fix) with the
#         matching 2026-10-08 peer-fetch extension.
#   post: the fix's final working tree (PC1 + restore; restore on by default)
#         with the 2026-10-17 peer-fetch extension.
#   head: c7664ddd04 (Mooncake store export M1 + M2) with the 2026-10-19
#         extensions.
#   headfix: head plus trees/headfix/bundle_fix.diff (bundle siblings resolve
#         a prefix hit to one block).
#   headring: headfix plus trees/headring/ring_fix.diff (producer-APC eviction
#         ring 2^23 entries; the 2^18 ring overflowed and cleared P's cache).
#   headsr: headring plus best-effort trailing checkpoint-tail exports.
#   headho: headsr plus trees/headho/handoff_export.diff (export the prompt at
#         the handoff, gated on the consumer's owner binding).
#   headck: headho plus trees/headck/checkpoint_step_write.diff (pin each
#         window / state checkpoint tail when computed and write it to the
#         store right away; off unless UKV_STORE_CHECKPOINT_STEP_WRITE=1).
#   headck2: headck plus trees/headck2/checkpoint_hit_readers.diff (with step
#         writes on, a block held only by checkpoint pins may serve a hit).
#   headck3: headck2 plus trees/headck3/hit_probe.diff (diagnostics only:
#         UKV_HIT_PROBE=1 -> P's UNIFIED_KV_HIT_PROBE).
#   headck4: headck3 plus trees/headck4/offer_dedup.diff (a resent archive
#         offer is answered without decoding its plan again).
#   headpp0..headpp4: pipeline-parallel work (trees/README.md); run PP with
#         UKV_PP / UKV_TP (default 1 / 4), the same on both roles.
#   headrb1: the local milestones rebased onto transfer_opt (trees/README.md).
#   UKV_MODEL_KIND=pro: DeepSeek V4 Pro (or its 31-layer half): FP4 experts
#         through the automatic MoE backend (Marlin on SM90), no
#         expert_dtype override.
# Optional env: NUMA_NODE_P / NUMA_NODE_D (default 0 / 1),
#               UKV_DECODE_GPU_MEM_UTIL (default 0.85),
#               UKV_P_GPU_MEM_UTIL (default 0.90),
#               UKV_D_STAGING_MAX_BYTES: D's UNIFIED_KV_STAGING_MAX_BYTES
#                 (engine default 512 MiB per staging partition, which covers
#                 53 decode rows of a C4A layer event; a step with more rows
#                 than that faults the peer fetch with 1002),
#               UKV_STORE (head*, default 0): 1 = P runs
#                 MultiConnector[Nixl, MooncakeStore(save_on_finalize)] against
#                 the store on :50051 and both roles export to it,
#               UKV_P_RETENTION_INTERVAL (head*): P's
#                 VLLM_PREFIX_CACHE_RETENTION_INTERVAL,
#               UKV_APC_RESTORE_TIMEOUT_S (head*): both roles'
#                 UNIFIED_KV_APC_RESTORE_TIMEOUT_S (engine default 10),
#               UKV_STORE_EXPORT_AT_HANDOFF / UKV_STORE_EXPORT_TAIL_SEGMENTS
#                 (head*): P's UNIFIED_KV_STORE_EXPORT_AT_HANDOFF /
#                 UNIFIED_KV_STORE_EXPORT_TAIL_SEGMENTS.
#               UKV_STORE_CHECKPOINT_STEP_WRITE (headck): P's
#                 UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE.
#               UKV_DSV4_O_PROJ_FP8=1: wo_a in FP8 through DeepGEMM fp8_einsum
#                 (Pro only; needs UKV_P_DEEP_GEMM=1 and UKV_D_DEEP_GEMM=1),
#               UKV_P_DEEP_GEMM / UKV_D_DEEP_GEMM=1: that role's dense FP8
#                 linears on DeepGEMM instead of Triton,
#               UKV_TOKEN_BUFFER_SLOTS: D's UNIFIED_KV_TOKEN_BUFFER_SLOTS.
# Two-node copy (pd_dsv4_run/PLAN_unified_kv_pp_2node.md §6.1): with
# UKV_NNODES=2 each engine spans A (stage 0, UKV_NODE_RANK=0) and B (stage 1,
# UKV_NODE_RANK=1, headless, no --port); UKV_MASTER_ADDR (default A) and
# UKV_P_MASTER_PORT / UKV_D_MASTER_PORT (default 29610 / 29710) set the
# process groups; the network env and the store config come from
# pd_dsv4_run/unified_kv_pp_2node/env_2node.sh.
set -euo pipefail

ROLE=${1:?usage: $0 prefill|decode}
MODEL=${MODEL_PATH:?set MODEL_PATH}
PY=${VLLM_PYTHON:?set VLLM_PYTHON}
VARIANT=${UKV_VARIANT:?set UKV_VARIANT=pre|post|head|headfix}
STORE=${UKV_STORE:-0}
SCRIPTS=$(cd "$(dirname "$0")" && pwd)

# Frozen copies (trees/README.md): the live repository keeps changing under
# other work, and every case must load the same code.
TREES=/dockerdata/agentx_repro/trees
if [[ "$STORE" == 1 && "$VARIANT" != head* ]]; then
  echo "UKV_STORE=1 needs UKV_VARIANT=head*" >&2
  exit 2
fi
case "$VARIANT" in
  pre | post | head | headfix | headring | headsr | headho | headck | headck2 | headck3 | headck4 | headpp0 | headpp1 | headpp2 | headpp3 | headpp4 | headrb1)
    TREE=$TREES/$VARIANT
    export PYTHONPATH="$TREE:$TREES/${VARIANT}_ext"
    ;;
  *)
    echo "unknown UKV_VARIANT: $VARIANT" >&2
    exit 2
    ;;
esac
cd "$TREE"

for var in $(compgen -e | grep -E '^(UNIFIED_KV|UKV_INJECT)'); do unset "$var"; done
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
# TileLang JIT-compiles kernels for new shapes (Pro's hidden size); the pip
# nvcc it otherwise falls back to lacks the CCCL headers.
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0
export VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=${UKV_DSV4_O_PROJ_FP8:-0} VLLM_DEEP_GEMM_WARMUP=skip
export VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=90
export NIXL_BACKEND=UCX UCX_NET_DEVICES=bond1
export VLLM_KV_CACHE_LAYOUT=HND VLLM_SERVER_DEV_MODE=1
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
export UNIFIED_KV=1 UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16
export UNIFIED_KV_WARM_POLICY=score_topk UNIFIED_KV_WARM_PAGE_BUDGET=0
export UNIFIED_KV_RESIDENT_PAGE_RATIO=0.4 UNIFIED_KV_REQUIRE_HANDOFF=1
export UNIFIED_KV_CONSERVE_POOL=1 UNIFIED_KV_PEER_FETCH=1
export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps/log
# Peer fetch resolves the other side's GPU by UUID, so both roles see all GPUs
# and pin their compute with --device-ids.
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
NNODES=${UKV_NNODES:-1}
NODE_RANK=${UKV_NODE_RANK:-0}
if [[ "$NNODES" != 1 ]]; then
  # shellcheck source=/dev/null
  source /dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_2node/env_2node.sh
  export "${NET_ENV[@]}"
  export no_proxy="127.0.0.1,localhost,$A_IP,$B_IP" NO_PROXY="127.0.0.1,localhost,$A_IP,$B_IP"
fi

P_KV_TRANSFER_CONFIG='{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
P_ENV=()
D_ENV=()
if [[ -n "${UKV_D_STAGING_MAX_BYTES:-}" ]]; then
  D_ENV+=("UNIFIED_KV_STAGING_MAX_BYTES=$UKV_D_STAGING_MAX_BYTES")
fi
if [[ -n "${UKV_TOKEN_BUFFER_SLOTS:-}" ]]; then
  D_ENV+=("UNIFIED_KV_TOKEN_BUFFER_SLOTS=$UKV_TOKEN_BUFFER_SLOTS")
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
if [[ "$VARIANT" == head* ]]; then
  # Same seed on every engine keeps block hashes (and store keys) comparable.
  export PYTHONHASHSEED=0
  if [[ -n "${UKV_P_RETENTION_INTERVAL:-}" ]]; then
    P_ENV+=("VLLM_PREFIX_CACHE_RETENTION_INTERVAL=$UKV_P_RETENTION_INTERVAL")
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
  if [[ -n "${UKV_HIT_PROBE:-}" ]]; then
    P_ENV+=("UNIFIED_KV_HIT_PROBE=$UKV_HIT_PROBE")
  fi
  if [[ -n "${UKV_STORE_CHECKPOINT_STEP_WRITE:-}" ]]; then
    P_ENV+=("UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE=$UKV_STORE_CHECKPOINT_STEP_WRITE")
  fi
fi
if [[ "$STORE" == 1 ]]; then
  # P exports each finalized prefix (restore commit) to the store and loads
  # store hits; D extends restores with generated pages when the policy allows.
  export UNIFIED_KV_STORE_EXPORT=1
  if [[ "$NNODES" != 1 ]]; then
    # Written on both hosts by store_master_2node.sh (each with its own address).
    P_ENV+=("MOONCAKE_CONFIG_PATH=/tmp/mooncake_2node.json")
  else
    P_ENV+=("MOONCAKE_CONFIG_PATH=$SCRIPTS/mooncake_rdma.json")
  fi
  P_KV_TRANSFER_CONFIG='{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_producer"},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"save_on_finalize":true,"lookup_rpc_port":11}}]}}'
fi

numa_cmd() {
  if command -v numactl >/dev/null 2>&1; then
    echo "numactl --cpunodebind=$1 --preferred=$1"
  fi
}

COMMON=(
  "$MODEL" --served-model-name dsv4-flash --trust-remote-code
  --max-model-len 262144 --max-num-batched-tokens 8192
  --enable-chunked-prefill --seed 42 --no-enable-log-requests
  --reasoning-parser deepseek_v4
  --tokenizer-mode deepseek_v4 --linear-backend triton
  --kv-cache-dtype fp8 --tensor-parallel-size "${UKV_TP:-4}" --enable-expert-parallel
  --max-num-seqs "${UKV_MAX_NUM_SEQS:-128}" --shutdown-timeout 120 --dynamic-sparse-token-budget 0
)
if [[ "${UKV_MODEL_KIND:-flash}" != pro ]]; then
  COMMON+=(--moe-backend triton --hf-overrides '{"expert_dtype":"fp8"}')
fi
if [[ "${UKV_PP:-1}" != 1 ]]; then
  COMMON+=(--pipeline-parallel-size "$UKV_PP" --distributed-executor-backend mp)
fi
# Stage k of every engine runs on host k; non-zero ranks are headless.
P_NODE=(--port 8100)
D_NODE=(--port 8200)
if [[ "$NNODES" != 1 ]]; then
  if [[ "$NODE_RANK" != 0 ]]; then
    P_NODE=(--headless)
    D_NODE=(--headless)
  fi
  MASTER=${UKV_MASTER_ADDR:-$A_IP}
  P_NODE+=(--nnodes "$NNODES" --node-rank "$NODE_RANK" --master-addr "$MASTER"
    --master-port "${UKV_P_MASTER_PORT:-$P_MASTER_PORT}")
  D_NODE+=(--nnodes "$NNODES" --node-rank "$NODE_RANK" --master-addr "$MASTER"
    --master-port "${UKV_D_MASTER_PORT:-$D_MASTER_PORT}")
fi

if [[ "$ROLE" == prefill ]]; then
  # shellcheck disable=SC2046
  exec env UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=1 \
    VLLM_NIXL_SIDE_CHANNEL_PORT=5559 "${P_ENV[@]}" \
    $(numa_cmd "${NUMA_NODE_P:-0}") \
    "$PY" -m vllm.entrypoints.cli.main serve \
      "${COMMON[@]}" "${P_LINEAR[@]}" "${P_NODE[@]}" --device-ids 0,1,2,3 \
      --gpu-memory-utilization "${UKV_P_GPU_MEM_UTIL:-0.90}" --enforce-eager --enable-prefix-caching \
      --kv-transfer-config "$P_KV_TRANSFER_CONFIG"
elif [[ "$ROLE" == decode ]]; then
  # shellcheck disable=SC2046
  exec env UNIFIED_KV_ROLE=consumer UNIFIED_KV_PAGE_PLACEMENT=worker \
    UNIFIED_KV_PRODUCER_APC=0 UNIFIED_KV_PREFIX_CACHE_RATIO=0 \
    VLLM_NIXL_SIDE_CHANNEL_PORT=5659 \
    VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 "${D_ENV[@]}" \
    $(numa_cmd "${NUMA_NODE_D:-1}") \
    "$PY" -m vllm.entrypoints.cli.main serve \
      "${COMMON[@]}" "${D_LINEAR[@]}" "${D_NODE[@]}" --device-ids 4,5,6,7 \
      --gpu-memory-utilization "${UKV_DECODE_GPU_MEM_UTIL:-0.85}" \
      --no-enable-prefix-caching \
      --compilation-config "{\"max_cudagraph_capture_size\":${UKV_D_CAPTURE:-128},\"cudagraph_mode\":\"FULL_AND_PIECEWISE\"}" \
      --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
else
  echo "unknown role: $ROLE" >&2
  exit 2
fi
