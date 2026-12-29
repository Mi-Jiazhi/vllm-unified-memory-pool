#!/usr/bin/env bash
# P/D decode batch-size sweep for DeepSeek V3.2 / V4 / MiniMax M3, with or
# without Unified KV (PERF_UKV=1|0). Each batch size is driven to full decode
# concurrency, timed, and recorded with a bounded, stack-less torch profile.
#
# The checkpoints must fit four H20s per role without expert offload:
#   PERF_MODEL=dsv32  DeepSeek-V3.2 REAP-345B (FP8 block, 128 experts)
#   PERF_MODEL=dsv4   DeepSeek-V4-Pro cut to its leading layers
#                     (make_dsv4_partial.py); MXFP4 experts on Marlin (W4A16)
#   PERF_MODEL=m3     MiniMax-M3 FP8-dynamic (FP8 per-channel)
#
# PERF_DECODE_ENV (space-separated NAME=VALUE) applies kernel selection to the
# decode engine only (VLLM_TUNED_CONFIG_FOLDER, VLLM_USE_DEEP_GEMM, ...), so
# prefill, and with it TTFT, stays identical across configurations.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="localhost,127.0.0.1"
export NO_PROXY="localhost,127.0.0.1"

PERF_MODEL="${PERF_MODEL:?set PERF_MODEL=dsv32|m3}"
UKV="${PERF_UKV:?set PERF_UKV=0|1}"
OUT="${PERF_OUT:?set PERF_OUT}"
mkdir -p "$OUT"
PY="${PERF_PYTHON:-$REPO_ROOT/.venv/bin/python}"
PY_CMD=(uv run --offline --no-project --python "$PY" "$PY")
P_PORT="${PERF_PREFILL_PORT:-8100}"
D_PORT="${PERF_DECODE_PORT:-8200}"
PROXY_PORT="${PERF_PROXY_PORT:-8192}"
P_LOG="$OUT/prefill.log"
D_LOG="$OUT/decode.log"
PROXY_LOG="$OUT/proxy.log"
MAX_MODEL_LEN="${PERF_MAX_MODEL_LEN:-32768}"
CG_SIZES="${PERF_CG_SIZES:-[1,2,4,8,16,32,64,96,128]}"

export HF_HOME="${HF_HOME:-/dockerdata/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_USE_DEEP_GEMM="${VLLM_USE_DEEP_GEMM:-0}"
export VLLM_MOE_USE_DEEP_GEMM="${VLLM_MOE_USE_DEEP_GEMM:-0}"
export VLLM_DEEP_GEMM_WARMUP="${VLLM_DEEP_GEMM_WARMUP:-skip}"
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
  export UNIFIED_KV_CONSERVE_POOL="${UNIFIED_KV_CONSERVE_POOL:-1}"
  export UNIFIED_KV_PEER_FETCH="${UNIFIED_KV_PEER_FETCH:-1}"
else
  export UNIFIED_KV=0
  export UNIFIED_KV_PEER_FETCH=0
  export UNIFIED_KV_CONSERVE_POOL=0
fi

P_ROLE_ARGS=()
D_ROLE_ARGS=()
MOE_BACKEND="${PERF_MOE_BACKEND:-triton}"
case "$PERF_MODEL" in
  dsv4)
    MODEL="${PERF_MODEL_PATH:-/dockerdata/models/DeepSeek-V4-Pro-L31}"
    MODEL_ARGS=(
      --tokenizer-mode deepseek_v4
      --kv-cache-dtype fp8
      --dynamic-sparse-token-budget 0
    )
    export VLLM_KV_CACHE_LAYOUT=HND
    export VLLM_DSV4_USE_DEEP_GEMM_O_PROJ="${VLLM_DSV4_USE_DEEP_GEMM_O_PROJ:-0}"
    # SM90 has no FP4 tensor cores: Marlin dequantizes MXFP4 weights to BF16.
    MOE_BACKEND="${PERF_MOE_BACKEND:-marlin}"
    # Dense FP8 linears: Triton for prefill, DeepGEMM for decode (the
    # PERF_DECODE_ENV of the DSV4 scripts), identical across PERF_UKV.
    P_ROLE_ARGS=(--linear-backend triton)
    D_ROLE_ARGS=(--linear-backend "${PERF_DECODE_LINEAR_BACKEND:-deep_gemm}")
    if [[ "$UKV" == "1" ]]; then
      export UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16
    fi
    CG_MODE=FULL_AND_PIECEWISE
    ;;
  dsv32)
    MODEL="${PERF_MODEL_PATH:-/dockerdata/models/DeepSeek-V3.2-REAP-345B-A37B}"
    MODEL_ARGS=(
      --tokenizer-mode deepseek_v32
      --kv-cache-dtype fp8
    )
    if [[ "$UKV" == "1" && "${PERF_DSV32_FULL_DECODE:-1}" == "1" ]]; then
      # FULL decode graphs: the indexer records into them and only the MLA
      # attention (an unconditional break under split decode) stays eager.
      export UNIFIED_KV_FULL_CUDAGRAPH_DECODE=1
      CG_MODE=FULL_AND_PIECEWISE
    elif [[ "$UKV" == "1" ]]; then
      # The split decode runs host-side fetch/admission inside attention,
      # which PIECEWISE capture keeps outside the graphs.
      export UNIFIED_KV_FULL_CUDAGRAPH_DECODE=0
      CG_MODE=PIECEWISE
    else
      CG_MODE=FULL_AND_PIECEWISE
    fi
    ;;
  m3)
    MODEL="${PERF_MODEL_PATH:-$(ls -d "$HF_HOME"/hub/models--EmbeddedLLM--MiniMax-M3-FP8-dynamic/snapshots/* | head -1)}"
    MODEL_ARGS=(
      --language-model-only
      # The sparse layers only accept one 128-token sparse block per page.
      --block-size 128
      --kv-cache-dtype auto
      --attention-config '{"indexer_kv_dtype": "bf16"}'
    )
    export FLASHINFER_USE_CUDA_NORM="${FLASHINFER_USE_CUDA_NORM:-1}"
    if [[ "$UKV" == "1" ]]; then
      # A decode row selects at most 16 pages of 64 KiB.
      export UNIFIED_KV_STAGING_MAX_DECODE_ROWS="${UNIFIED_KV_STAGING_MAX_DECODE_ROWS:-32}"
      # The block-sparse GQA split decode never writes victims back.
      export UNIFIED_KV_CONSERVE_POOL=0
    fi
    # Sparse attention breaks out of FULL capture unconditionally.
    CG_MODE=FULL_AND_PIECEWISE
    ;;
  *)
    echo "unknown PERF_MODEL=$PERF_MODEL" >&2
    exit 1
    ;;
esac
CG_MODE="${PERF_CG_MODE:-$CG_MODE}"

COMMON_ARGS=(
  --trust-remote-code
  --moe-backend "$MOE_BACKEND"
  --tensor-parallel-size 4
  --enable-expert-parallel
  --no-enable-prefix-caching
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "${PERF_MAX_NUM_SEQS:-256}"
  --shutdown-timeout 60
  "${MODEL_ARGS[@]}"
)
# shellcheck disable=SC2206
COMMON_ARGS+=(${PERF_COMMON_EXTRA_ARGS:-})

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

ALL_GPUS="0,1,2,3,4,5,6,7"
MPS_PIPE_DIR="${PERF_MPS_PIPE_DIRECTORY:-/tmp/ukv-mps/pipe}"
MPS_LOG_DIR="${PERF_MPS_LOG_DIRECTORY:-/tmp/ukv-mps/log}"
MPS_ENV=()
# PERF_PREFILL_MPS=1 runs the prefill engine as an MPS client without Unified
# KV, isolating the cost of MPS itself from the peer-fetch copy engine.
if [[ "$UKV" == "1" && "${UNIFIED_KV_PEER_FETCH}" == "1" ]] \
  || [[ "${PERF_PREFILL_MPS:-0}" == "1" ]]; then
  # Start from a fresh daemon: a previous run's MPS server keeps ~80 MiB per
  # GPU and its state. (Process names are truncated to 15 chars: use -f.)
  if pgrep -f nvidia-cuda-mps-control >/dev/null; then
    echo quit | CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR" nvidia-cuda-mps-control || true
    sleep 3
  fi
  pkill -9 -f nvidia-cuda-mps-server || true
  mkdir -p "$MPS_PIPE_DIR" "$MPS_LOG_DIR"
  CUDA_VISIBLE_DEVICES="$ALL_GPUS" CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR" \
    CUDA_MPS_LOG_DIRECTORY="$MPS_LOG_DIR" nvidia-cuda-mps-control -d
  sleep 1
  MPS_ENV=(CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR" CUDA_MPS_LOG_DIRECTORY="$MPS_LOG_DIR")
fi

source "$REPO_ROOT/pd_dsv4_run/numa_bind.sh"
pd_numa_launch P_NUMA prefill "" "0,1,2,3"
pd_numa_launch D_NUMA decode "" "4,5,6,7"

TRACE_TMP="$OUT/trace_tmp"
mkdir -p "$TRACE_TMP"

# A driver that holds prefilled requests before decoding them needs a longer
# producer lease, e.g. via kv_connector_extra_config.kv_lease_duration.
P_KV_CONFIG='{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
P_KV_CONFIG="${PERF_PREFILL_KV_CONFIG:-$P_KV_CONFIG}"

# shellcheck disable=SC2086
env CUDA_VISIBLE_DEVICES="$ALL_GPUS" \
  UNIFIED_KV_ROLE=producer \
  UNIFIED_KV_PRODUCER_APC=0 \
  VLLM_NIXL_SIDE_CHANNEL_PORT=5559 \
  "${MPS_ENV[@]}" \
  setsid "${P_NUMA[@]}" "${PY_CMD[@]}" -m vllm.entrypoints.cli.main serve "$MODEL" \
  --port "$P_PORT" "${COMMON_ARGS[@]}" "${P_ROLE_ARGS[@]}" \
  --gpu-memory-utilization "${PERF_PREFILL_GPU_MEM_UTIL:-0.9}" \
  --device-ids 0,1,2,3 \
  --enforce-eager \
  --kv-transfer-config "$P_KV_CONFIG" \
  >"$P_LOG" 2>&1 &
P_PID=$!

# shellcheck disable=SC2086
env CUDA_VISIBLE_DEVICES="$ALL_GPUS" \
  ${PERF_DECODE_ENV:-} \
  UNIFIED_KV_ROLE=consumer \
  UNIFIED_KV_PAGE_PLACEMENT=worker \
  UNIFIED_KV_PRODUCER_APC=0 \
  UNIFIED_KV_PREFIX_CACHE_RATIO=0 \
  VLLM_NIXL_SIDE_CHANNEL_PORT=5659 \
  VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS="${PERF_ESTIMATE_CUDAGRAPHS:-0}" \
  setsid "${D_NUMA[@]}" "${PY_CMD[@]}" -m vllm.entrypoints.cli.main serve "$MODEL" \
  --port "$D_PORT" "${COMMON_ARGS[@]}" "${D_ROLE_ARGS[@]}" \
  --gpu-memory-utilization "${PERF_DECODE_GPU_MEM_UTIL:-0.85}" \
  --device-ids 4,5,6,7 \
  --compilation-config "{\"cudagraph_capture_sizes\":${CG_SIZES},\"cudagraph_mode\":\"${CG_MODE}\"}" \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' \
  --profiler-config.profiler torch \
  --profiler-config.torch_profiler_dir "$TRACE_TMP" \
  --profiler-config.torch_profiler_with_stack="${PERF_PROFILE_WITH_STACK:-false}" \
  --profiler-config.torch_profiler_dump_cuda_time_total=false \
  --profiler-config.max_iterations "${PERF_PROFILE_STEPS:-5}" \
  --profiler-config.warmup_iterations "${PERF_PROFILE_WARMUP:-0}" \
  --profiler-config.active_iterations "${PERF_PROFILE_STEPS:-5}" \
  --profiler-config.ignore_frontend=true \
  >"$D_LOG" 2>&1 &
D_PID=$!

wait_server() {
  local port="$1"
  local deadline=$((SECONDS + ${PERF_STARTUP_TIMEOUT:-3600}))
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
  warmup_deadline=$((SECONDS + 600))
  while true; do
    ready_count=$(grep "peer fetch READY" "$D_LOG" 2>/dev/null \
      | grep -oP "Worker_TP\d+" | sort -u | wc -l || true)
    if (( ${ready_count:-0} >= 4 )); then
      echo "Peer fetch READY on ${ready_count} rank(s)."
      break
    fi
    if (( SECONDS >= warmup_deadline )); then
      echo "FATAL: peer fetch negotiation did not converge (${ready_count}/4 READY)" >&2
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

if [[ -n "${PERF_HOLD_SECONDS:-}" ]]; then
  echo "=== holding servers for ${PERF_HOLD_SECONDS}s ==="
  sleep "$PERF_HOLD_SECONDS"
fi

# shellcheck disable=SC2086
"${PY_CMD[@]}" pd_perf_sweep/bs_sweep_driver.py \
  --model "$MODEL" \
  --proxy-url "http://127.0.0.1:${PROXY_PORT}" \
  --prefill-url "http://127.0.0.1:${P_PORT}" \
  --decode-url "http://127.0.0.1:${D_PORT}" \
  --out-dir "$OUT" \
  --trace-tmp "$TRACE_TMP" \
  --max-model-len "$MAX_MODEL_LEN" \
  --batch-sizes ${PERF_BATCH_SIZES:-4 8 16 32 48 64} \
  ${PERF_DRIVER_ARGS:-}
