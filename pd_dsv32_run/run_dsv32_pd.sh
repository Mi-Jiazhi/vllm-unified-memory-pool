#!/usr/bin/env bash
# DeepSeek V3.2 P/D exact regression through NIXL Pull, with or without
# Unified KV (DSV32_PD_UNIFIED_KV=1|0).
#
# The full V3.2 checkpoint does not fit four H20s per role, so the routed
# experts live in pinned host memory and are read over UVA
# (--cpu-offload-gb/--cpu-offload-params are UVA-backend fields).
#
# DSV32_PD_BATCH_SIZES= (empty) skips the regression; combine with
# DSV32_PD_HOLD_SECONDS to keep the servers up and drive them by hand.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="localhost,127.0.0.1"
export NO_PROXY="localhost,127.0.0.1"

MODEL="${DSV32_PD_MODEL:-/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V3.2/snapshots/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6}"
export DSV32_PD_MODEL="$MODEL"
PY="${DSV32_PD_PYTHON:-$REPO_ROOT/.venv/bin/python}"
PY_CMD=(uv run --offline --no-project --python "$PY" "$PY")
P_PORT="${DSV32_PD_PREFILL_PORT:-8100}"
D_PORT="${DSV32_PD_DECODE_PORT:-8200}"
PROXY_PORT="${DSV32_PD_PROXY_PORT:-8192}"
P_LOG="${DSV32_PD_PREFILL_LOG:-/tmp/dsv32_pd_prefill.log}"
D_LOG="${DSV32_PD_DECODE_LOG:-/tmp/dsv32_pd_decode.log}"
PROXY_LOG="${DSV32_PD_PROXY_LOG:-/tmp/dsv32_pd_proxy.log}"
UKV="${DSV32_PD_UNIFIED_KV:-1}"

export HF_HOME="${HF_HOME:-/dockerdata/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_DEEP_GEMM=0
export VLLM_MOE_USE_DEEP_GEMM=0
export VLLM_DEEP_GEMM_WARMUP=skip
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS="${VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS:-90}"
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
export UCX_NET_DEVICES="${UCX_NET_DEVICES:-all}"
export VLLM_SERVER_DEV_MODE=1
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"

if [[ "$UKV" == "1" ]]; then
  export UNIFIED_KV=1
  export UNIFIED_KV_WARM_POLICY="${UNIFIED_KV_WARM_POLICY:-score_topk}"
  export UNIFIED_KV_WARM_PAGE_BUDGET="${UNIFIED_KV_WARM_PAGE_BUDGET:-0}"
  export UNIFIED_KV_RESIDENT_PAGE_RATIO="${UNIFIED_KV_RESIDENT_PAGE_RATIO:-0.4}"
  export UNIFIED_KV_REQUIRE_HANDOFF=1
  export UNIFIED_KV_CONSERVE_POOL="${UNIFIED_KV_CONSERVE_POOL:-0}"
  export UNIFIED_KV_PEER_FETCH="${UNIFIED_KV_PEER_FETCH:-1}"
else
  export UNIFIED_KV=0
  export UNIFIED_KV_PEER_FETCH=0
  export UNIFIED_KV_CONSERVE_POOL=0
fi

OFFLOAD_ARGS=(
  --cpu-offload-gb "${DSV32_PD_CPU_OFFLOAD_GB:-160}"
  --cpu-offload-params experts
  --offload-backend uva
)
# Pinning ~600 GiB per role: register host pages from several threads. The
# driver pins each multi-GiB expert tensor with an order-10 (4 MiB) kernel
# allocation, which fails on fragmented memory; compact first when allowed.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-pinned_use_cuda_host_register:True,pinned_num_register_threads:8}"
# PyTorch's pinned allocator rounds each tensor up to a power of two; skipping
# pin_memory() lets the UVA view allocate exact-size mapped memory instead.
if [[ "${DSV32_PD_DISABLE_PIN_MEMORY:-0}" == "1" ]]; then
  export VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1
fi
# DSV32_PD_DROP_CACHES=1 drops the previous launch's checkpoint page cache.
if [[ "${DSV32_PD_DROP_CACHES:-0}" == "1" && -w /proc/sys/vm/drop_caches ]]; then
  sync
  echo 3 > /proc/sys/vm/drop_caches || true
fi
if [[ "${DSV32_PD_COMPACT_MEMORY:-1}" == "1" && -w /proc/sys/vm/compact_memory ]]; then
  echo 1 > /proc/sys/vm/compact_memory || true
fi

COMMON_ARGS=(
  --trust-remote-code
  --tokenizer-mode deepseek_v32
  # FlashInfer's CUTLASS FP8 MoE ships no DeepGEMM cubins in this build.
  --moe-backend triton
  --kv-cache-dtype fp8
  --tensor-parallel-size 4
  --enable-expert-parallel
  --no-enable-prefix-caching
  --max-model-len "${DSV32_PD_MAX_MODEL_LEN:-16384}"
  --shutdown-timeout "${DSV32_PD_SHUTDOWN_TIMEOUT:-120}"
  "${OFFLOAD_ARGS[@]}"
)

P_PID=""
D_PID=""
PROXY_PID=""
# shellcheck disable=SC2329  # invoked by the trap below
cleanup() {
  set +e
  for pid in "$PROXY_PID" "$P_PID" "$D_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  for pid in "$P_PID" "$D_PID" "$PROXY_PID"; do
    if [[ -n "$pid" ]]; then
      wait "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT INT TERM

# Both roles see every GPU and pin compute via --device-ids: the peer-fetch
# fast path resolves the other side's GPU by UUID among visible devices.
ALL_GPUS="0,1,2,3,4,5,6,7"
MPS_PIPE_DIR="${DSV32_PD_MPS_PIPE_DIRECTORY:-/tmp/ukv-mps/pipe}"
MPS_LOG_DIR="${DSV32_PD_MPS_LOG_DIRECTORY:-/tmp/ukv-mps/log}"
MPS_ENV=()
if [[ "$UKV" == "1" && "${UNIFIED_KV_PEER_FETCH}" == "1" ]]; then
  if [[ ! -S "$MPS_PIPE_DIR/control" ]]; then
    echo "FATAL: start an MPS daemon at $MPS_PIPE_DIR before running this test" >&2
    exit 1
  fi
  MPS_ENV=(CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR" CUDA_MPS_LOG_DIRECTORY="$MPS_LOG_DIR")
fi

source "$REPO_ROOT/pd_dsv4_run/numa_bind.sh"
pd_numa_launch P_NUMA prefill "${DSV32_PD_PREFILL_NUMA_NODE:-}" \
  "${DSV32_PD_PREFILL_GPUS:-0,1,2,3}"
pd_numa_launch D_NUMA decode "${DSV32_PD_DECODE_NUMA_NODE:-}" \
  "${DSV32_PD_DECODE_GPUS:-4,5,6,7}"

# *_EXTRA_ARGS and DECODE_CC_DEFAULT split into several CLI arguments.
# shellcheck disable=SC2086
env CUDA_VISIBLE_DEVICES="$ALL_GPUS" \
  UNIFIED_KV_ROLE=producer \
  UNIFIED_KV_PRODUCER_APC=0 \
  VLLM_NIXL_SIDE_CHANNEL_PORT="${DSV32_PD_PREFILL_SIDE_PORT:-5559}" \
  "${MPS_ENV[@]}" \
  setsid "${P_NUMA[@]}" "${PY_CMD[@]}" -m vllm.entrypoints.cli.main serve "$MODEL" \
  --port "$P_PORT" "${COMMON_ARGS[@]}" \
  --gpu-memory-utilization "${DSV32_PD_PREFILL_GPU_MEM_UTIL:-0.9}" \
  --device-ids "${DSV32_PD_PREFILL_GPUS:-0,1,2,3}" \
  --enforce-eager \
  ${DSV32_PD_PREFILL_EXTRA_ARGS:-} \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}' \
  >"$P_LOG" 2>&1 &
P_PID=$!

# The V3.2 split decode runs host-side fetch/admission inside attention, which
# PIECEWISE capture keeps outside the graphs.
if [[ "$UKV" == "1" ]]; then
  export UNIFIED_KV_FULL_CUDAGRAPH_DECODE=0
  DECODE_CC_DEFAULT='--compilation-config {"cudagraph_capture_sizes":[1,2,4,8],"cudagraph_mode":"PIECEWISE"}'
else
  DECODE_CC_DEFAULT='--compilation-config {"cudagraph_capture_sizes":[1,2,4,8],"cudagraph_mode":"FULL_AND_PIECEWISE"}'
fi
# shellcheck disable=SC2086
env CUDA_VISIBLE_DEVICES="$ALL_GPUS" \
  UNIFIED_KV_ROLE=consumer \
  UNIFIED_KV_PAGE_PLACEMENT=worker \
  UNIFIED_KV_PRODUCER_APC=0 \
  UNIFIED_KV_PREFIX_CACHE_RATIO=0 \
  UNIFIED_KV_DEBUG_POISON_KV="${DSV32_PD_DECODE_POISON_KV:-0}" \
  VLLM_NIXL_SIDE_CHANNEL_PORT="${DSV32_PD_DECODE_SIDE_PORT:-5659}" \
  VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
  setsid "${D_NUMA[@]}" "${PY_CMD[@]}" -m vllm.entrypoints.cli.main serve "$MODEL" \
  --port "$D_PORT" "${COMMON_ARGS[@]}" \
  --gpu-memory-utilization "${DSV32_PD_DECODE_GPU_MEM_UTIL:-0.85}" \
  --device-ids "${DSV32_PD_DECODE_GPUS:-4,5,6,7}" \
  ${DSV32_PD_DECODE_EXTRA_ARGS:-$DECODE_CC_DEFAULT} \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' \
  >"$D_LOG" 2>&1 &
D_PID=$!

wait_server() {
  local port="$1"
  local deadline=$((SECONDS + ${DSV32_PD_STARTUP_TIMEOUT:-5400}))
  until curl --noproxy '*' -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; do
    if (( SECONDS >= deadline )); then
      echo "Timed out waiting for port ${port}" >&2
      return 1
    fi
    if ! kill -0 "$P_PID" 2>/dev/null || ! kill -0 "$D_PID" 2>/dev/null; then
      echo "P/D process exited before port ${port} became ready" >&2
      return 1
    fi
    sleep 5
  done
}
wait_server "$P_PORT"
wait_server "$D_PORT"
echo "=== P/D servers ready ==="

PROXY_ARGS=()
if [[ "$UKV" == "1" ]]; then
  PROXY_ARGS=(--require-unified-kv-handoff)
fi
setsid "${PY_CMD[@]}" tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
  --port "$PROXY_PORT" \
  --prefiller-hosts 127.0.0.1 --prefiller-ports "$P_PORT" \
  --decoder-hosts 127.0.0.1 --decoder-ports "$D_PORT" \
  "${PROXY_ARGS[@]}" \
  >"$PROXY_LOG" 2>&1 &
PROXY_PID=$!

until curl --noproxy '*' -fsS "http://127.0.0.1:${PROXY_PORT}/healthcheck" >/dev/null 2>&1; do
  if ! kill -0 "$PROXY_PID" 2>/dev/null; then
    echo "P/D proxy exited before becoming ready" >&2
    exit 1
  fi
  sleep 1
done
echo "=== P/D proxy ready on port ${PROXY_PORT} ==="

if [[ "$UKV" == "1" && "${UNIFIED_KV_PEER_FETCH}" == "1" ]]; then
  # Requests served through a half-negotiated session read the wrong pages;
  # warm up until every decode worker reports READY.
  warmup_deadline=$((SECONDS + ${DSV32_PD_PEER_FETCH_WARMUP_TIMEOUT:-600}))
  expected_ready="${DSV32_PD_PEER_FETCH_WARMUP_READY:-4}"
  echo "=== Peer-fetch warmup: negotiating until ${expected_ready} ranks READY ==="
  while true; do
    ready_count=$(grep "peer fetch READY" "$D_LOG" 2>/dev/null \
      | grep -oP "Worker_TP\d+" | sort -u | wc -l || true)
    ready_count=${ready_count:-0}
    if (( ready_count >= expected_ready )); then
      echo "Peer fetch READY on ${ready_count} rank(s); starting regression."
      break
    fi
    if (( SECONDS >= warmup_deadline )); then
      echo "FATAL: peer fetch negotiation did not converge " \
        "(${ready_count}/${expected_ready} READY)" >&2
      exit 1
    fi
    curl --noproxy '*' -fsS -X POST \
      "http://127.0.0.1:${PROXY_PORT}/v1/completions" \
      -H 'Content-Type: application/json' \
      -d "{\"model\": \"$MODEL\", \"prompt\": \"Unified KV peer fetch warmup.\", \"max_tokens\": 16, \"temperature\": 0}" \
      >/dev/null || true
    sleep 2
  done
fi

status=0
for bs in ${DSV32_PD_BATCH_SIZES-1}; do
  echo "=== P/D regression: batch_size=${bs} ==="
  DSV32_REGRESSION_BATCH_SIZE="$bs" \
  DSV32_PD_PROXY_URL="http://127.0.0.1:${PROXY_PORT}" \
  DSV32_PD_DECODE_URL="http://127.0.0.1:${D_PORT}" \
    "${PY_CMD[@]}" tests/models/deepseek_v32/run_unified_kv_pd_regression.py "$@" \
    || status=$?
done
if [[ -n "${DSV32_PD_HOLD_SECONDS:-}" ]]; then
  echo "=== holding servers for ${DSV32_PD_HOLD_SECONDS}s ==="
  sleep "$DSV32_PD_HOLD_SECONDS"
fi
exit "$status"
