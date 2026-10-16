#!/usr/bin/env bash
# Run the DeepSeek V4 Unified KV P/D exact regression through NIXL Pull.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="localhost,127.0.0.1"
export NO_PROXY="localhost,127.0.0.1"

MODEL="${UNIFIED_KV_PD_MODEL:-/dockerdata/.cache/huggingface/hub/models--sgl-project--DeepSeek-V4-Flash-FP8/snapshots/ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17}"
export UNIFIED_KV_PD_MODEL="$MODEL"
PY="${UNIFIED_KV_PD_PYTHON:-$REPO_ROOT/.venv/bin/python}"
PY_CMD=(uv run --offline --no-project --python "$PY" "$PY")
P_PORT="${UNIFIED_KV_PD_PREFILL_PORT:-8100}"
D_PORT="${UNIFIED_KV_PD_DECODE_PORT:-8200}"
PROXY_PORT="${UNIFIED_KV_PD_PROXY_PORT:-8192}"
PROFILE_DIR="${UNIFIED_KV_PD_DECODE_PROFILE_DIR:?set UNIFIED_KV_PD_DECODE_PROFILE_DIR}"
mkdir -p "$PROFILE_DIR"
PREFILL_LOG="${UNIFIED_KV_PD_PREFILL_LOG:-$PROFILE_DIR/prefill.log}"
DECODE_LOG="${UNIFIED_KV_PD_DECODE_LOG:-$PROFILE_DIR/decode.log}"
PROXY_LOG="${UNIFIED_KV_PD_PROXY_LOG:-$PROFILE_DIR/proxy.log}"
echo "Engine logs: prefill=$PREFILL_LOG decode=$DECODE_LOG proxy=$PROXY_LOG"

export HF_HOME="${HF_HOME:-/dockerdata/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_DEEP_GEMM=0
export VLLM_MOE_USE_DEEP_GEMM=0
export VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=0
export VLLM_DEEP_GEMM_WARMUP=skip
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
export UCX_NET_DEVICES="${UCX_NET_DEVICES:-all}"
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_SERVER_DEV_MODE=1
export UNIFIED_KV=1
export UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16
export UNIFIED_KV_WARM_POLICY=score_topk
export UNIFIED_KV_WARM_PAGE_BUDGET="${UNIFIED_KV_WARM_PAGE_BUDGET:-0}"
export UNIFIED_KV_RESIDENT_PAGE_RATIO="${UNIFIED_KV_RESIDENT_PAGE_RATIO:-0.4}"
export UNIFIED_KV_REQUIRE_HANDOFF=1
# Pool conservation (warm handoff ownership transfer + decode writeback).
# Default off; flip to 1 only with matching producer/consumer builds.
export UNIFIED_KV_CONSERVE_POOL="${UNIFIED_KV_CONSERVE_POOL:-0}"

COMMON_ARGS=(
  --trust-remote-code
  --tokenizer-mode deepseek_v4
  --moe-backend triton
  --linear-backend triton
  --kv-cache-dtype fp8
  --tensor-parallel-size 4
  --enable-expert-parallel
  --no-enable-prefix-caching
  --max-model-len ${UNIFIED_KV_PD_MAX_MODEL_LEN:-16384}
  --dynamic-sparse-token-budget 0
  # This checkpoint's config.json carries no expert_dtype; the default "fp4"
  # misroutes FP8 experts to the mxfp4 triton kernel (SWIGLUOAI-only), which
  # fails every worker with "Mxfp4 MoE backend 'TRITON' does not support
  # MoEActivation.SILU". Same override the longbench launcher carries.
  --hf-overrides '{"expert_dtype":"fp8"}'
)

P_PID=""
D_PID=""
PROXY_PID=""
cleanup() {
  set +e
  # Signal only this run's supervisors, before waiting for either engine.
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

# Both roles see every physical GPU (rather than disjoint CUDA_VISIBLE_DEVICES
# halves) and instead pin their own compute via --device-ids. The peer-fetch
# fast path resolves the other side's GPU by UUID (vllm/v1/unified_kv/peer_fetch.py),
# which only enumerates devices visible to the process, so full visibility on
# both sides is required for that lookup to ever succeed.
ALL_GPUS="0,1,2,3,4,5,6,7"

# The peer-fetch persistent engine only shares the prefill GPUs (instead of
# time-slicing against prefill kernels) when every client is a real MPS
# client. Setting CUDA_MPS_PIPE_DIRECTORY alone is not sufficient: without a
# listening control daemon, CUDA silently falls back to plain contexts.
# Require the daemon up front rather than degrading into blocking waits.
MPS_PIPE_DIR="${UNIFIED_KV_PD_MPS_PIPE_DIRECTORY:-/tmp/ukv-mps/pipe}"
MPS_LOG_DIR="${UNIFIED_KV_PD_MPS_LOG_DIRECTORY:-/tmp/ukv-mps/log}"
# MPS is shared infrastructure: do not kill other runs or restart their daemon.
if [[ "${UNIFIED_KV_PEER_FETCH:-1}" == "1" && ! -S "$MPS_PIPE_DIR/control" ]]; then
  echo "FATAL: start an MPS daemon at $MPS_PIPE_DIR before running this test" >&2
  exit 1
fi


source "$REPO_ROOT/pd_dsv4_run/numa_bind.sh"
pd_numa_launch P_NUMA prefill "${UNIFIED_KV_PD_PREFILL_NUMA_NODE:-}" \
  "${UNIFIED_KV_PD_PREFILL_GPUS:-0,1,2,3}"
pd_numa_launch D_NUMA decode "${UNIFIED_KV_PD_DECODE_NUMA_NODE:-}" \
  "${UNIFIED_KV_PD_DECODE_GPUS:-4,5,6,7}"

CUDA_VISIBLE_DEVICES="$ALL_GPUS" \
UNIFIED_KV_ROLE=producer \
UNIFIED_KV_PEER_FETCH="${UNIFIED_KV_PEER_FETCH:-1}" \
VLLM_NIXL_SIDE_CHANNEL_PORT="${UNIFIED_KV_PD_PREFILL_SIDE_PORT:-5559}" \
CUDA_MPS_PIPE_DIRECTORY="${UNIFIED_KV_PD_MPS_PIPE_DIRECTORY:-/tmp/ukv-mps/pipe}" \
CUDA_MPS_LOG_DIRECTORY="${UNIFIED_KV_PD_MPS_LOG_DIRECTORY:-/tmp/ukv-mps/log}" \
  "${P_NUMA[@]}" "${PY_CMD[@]}" -m vllm.entrypoints.cli.main serve "$MODEL" --port "$P_PORT" "${COMMON_ARGS[@]}" \
  --gpu-memory-utilization "${UNIFIED_KV_PD_PREFILL_GPU_MEM_UTIL:-0.9}" \
  --device-ids "${UNIFIED_KV_PD_PREFILL_GPUS:-0,1,2,3}" \
  --enforce-eager \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}' \
  >"$PREFILL_LOG" 2>&1 &
P_PID=$!

# Torch profiler on the decode role only, so the captured trace covers
# decode steps (CUDA graph replay + peer-fetch) and not prefill or the
# one-time CUDA graph capture at startup.
PROFILE_WAIT_ITERS="${UNIFIED_KV_PD_PROFILE_WAIT_ITERS:-6}"
PROFILE_WARMUP_ITERS="${UNIFIED_KV_PD_PROFILE_WARMUP_ITERS:-2}"
PROFILE_ACTIVE_ITERS="${UNIFIED_KV_PD_PROFILE_ACTIVE_ITERS:-4}"
if (( PROFILE_WAIT_ITERS + PROFILE_WARMUP_ITERS <= 0 || PROFILE_ACTIVE_ITERS <= 0 )); then
  echo "FATAL: profiling needs a bounded worker schedule with positive active steps" >&2
  exit 1
fi

# Decode-side DeepGEMM dense linears (default on; set UNIFIED_KV_PD_DECODE_DEEP_GEMM=0
# to fall back to Triton). Cuts the batch-independent dense FP8 GEMM from ~5 ms to
# ~1.4 ms per step at small decode batches. "relax" warmup keeps the JIT load out
# of CUDA graph capture; MoE and o_proj stay on Triton.
if [[ "${UNIFIED_KV_PD_DECODE_DEEP_GEMM:-1}" == "1" ]]; then
  D_DG_USE=1; D_DG_WARMUP=relax; D_LINEAR_BACKEND=deep_gemm
else
  D_DG_USE=0; D_DG_WARMUP=skip; D_LINEAR_BACKEND=triton
fi

CUDA_VISIBLE_DEVICES="$ALL_GPUS" \
VLLM_USE_DEEP_GEMM="$D_DG_USE" \
VLLM_DEEP_GEMM_WARMUP="$D_DG_WARMUP" \
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" \
UNIFIED_KV_ROLE=consumer \
UNIFIED_KV_PAGE_PLACEMENT=worker \
UNIFIED_KV_PEER_FETCH="${UNIFIED_KV_PEER_FETCH:-1}" \
VLLM_NIXL_SIDE_CHANNEL_PORT="${UNIFIED_KV_PD_DECODE_SIDE_PORT:-5659}" \
  "${D_NUMA[@]}" "${PY_CMD[@]}" -m vllm.entrypoints.cli.main serve "$MODEL" --port "$D_PORT" "${COMMON_ARGS[@]}" \
  --linear-backend "$D_LINEAR_BACKEND" \
  --gpu-memory-utilization "${UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL:-0.9}" \
  --compilation-config "${UNIFIED_KV_PD_DECODE_COMPILATION_CONFIG:-{\}}" \
  --device-ids "${UNIFIED_KV_PD_DECODE_GPUS:-4,5,6,7}" \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' \
  --profiler-config.profiler torch \
  --profiler-config.torch_profiler_dir "$PROFILE_DIR" \
  --profiler-config.torch_profiler_with_stack="${UNIFIED_KV_PD_PROFILE_WITH_STACK:-true}" \
  --profiler-config.wait_iterations "$PROFILE_WAIT_ITERS" \
  --profiler-config.warmup_iterations "$PROFILE_WARMUP_ITERS" \
  --profiler-config.active_iterations "$PROFILE_ACTIVE_ITERS" \
  --profiler-config.ignore_frontend="${UNIFIED_KV_PD_PROFILE_IGNORE_FRONTEND:-true}" \
  >"$DECODE_LOG" 2>&1 &
D_PID=$!

wait_server() {
  local port="$1"
  local deadline=$((SECONDS + ${UNIFIED_KV_PD_STARTUP_TIMEOUT:-1800}))
  until curl --noproxy '*' -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; do
    if (( SECONDS >= deadline )); then
      echo "Timed out waiting for port ${port}" >&2
      return 1
    fi
    if ! kill -0 "$P_PID" 2>/dev/null || ! kill -0 "$D_PID" 2>/dev/null; then
      echo "P/D process exited before port ${port} became ready" >&2
      return 1
    fi
    sleep 2
  done
}
wait_server "$P_PORT"
wait_server "$D_PORT"

"${PY_CMD[@]}" tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
  --port "$PROXY_PORT" \
  --prefiller-hosts 127.0.0.1 --prefiller-ports "$P_PORT" \
  --decoder-hosts 127.0.0.1 --decoder-ports "$D_PORT" \
  --require-unified-kv-handoff \
  >"$PROXY_LOG" 2>&1 &
PROXY_PID=$!

until curl --noproxy '*' -fsS "http://127.0.0.1:${PROXY_PORT}/healthcheck" >/dev/null 2>&1; do
  if ! kill -0 "$PROXY_PID" 2>/dev/null; then
    echo "P/D proxy exited before becoming ready" >&2
    exit 1
  fi
  sleep 1
done

# With peer fetch enabled, drive the §9 negotiation to READY before the
# measured workload. The negotiation is triggered by real P/D traffic (the
# consumer learns the producer address from request metadata) and needs both
# engines to step a few times; the producer's copy-engine build alone takes
# seconds. Without this, a short workload can finish before the fast path is
# armed, and every fetch then silently falls back to the NIXL host path.
if [[ "${UNIFIED_KV_PEER_FETCH:-1}" == "1" ]]; then
  warmup_deadline=$((SECONDS + ${UNIFIED_KV_PD_PEER_FETCH_WARMUP_TIMEOUT:-300}))
  expected_ready="${UNIFIED_KV_PD_PEER_FETCH_WARMUP_READY:-4}"
  echo "=== Peer-fetch warmup: negotiating until ${expected_ready} ranks READY ==="
  while true; do
    # A worker can report readiness more than once; count distinct workers.
    ready_count=$(grep "peer fetch READY" "$DECODE_LOG" 2>/dev/null \
      | grep -oP "Worker_TP\d+" | sort -u | wc -l || true)
    ready_count=${ready_count:-0}
    if (( ready_count >= expected_ready )); then
      echo "Peer fetch READY on ${ready_count} rank(s); starting workload."
      break
    fi
    if (( SECONDS >= warmup_deadline )); then
      echo "FATAL: peer fetch negotiation did not converge in time " \
        "(${ready_count}/${expected_ready} READY)" >&2
      exit 1
    fi
    curl --noproxy '*' -fsS --max-time "$((warmup_deadline - SECONDS + 1))" -X POST \
      "http://127.0.0.1:${PROXY_PORT}/v1/completions" \
      -H 'Content-Type: application/json' \
      -d "{\"model\": \"$MODEL\", \"prompt\": \"Unified KV peer fetch warmup.\", \"max_tokens\": 16, \"temperature\": 0}" \
      >/dev/null || true
    sleep 2
  done
fi

BATCH_SIZES="${UNIFIED_KV_PD_BATCH_SIZES:-1}"
status=0
# Optional delayed profiling window: UNIFIED_KV_PD_PROFILE_START_DELAY_SECS
# postpones /start_profile into the workload (default 0 = profile from the
# first request, the historical behavior). The admission burst — many
# handoffs racing the first writebacks — is the fragile phase for the
# CUPTI+MPS+peer-writeback combination; starting in steady-state decode
# avoids it. UNIFIED_KV_PD_PROFILE_DURATION_SECS stops the profiler after a
# fixed window (default 0 = stop when the workload ends).
#
# Recording itself remains bounded by the worker schedule: six wait steps,
# two warmup steps, then four recorded steps. The frontend stays disabled
# because it does not follow this iteration schedule.
PROFILE_START_DELAY="${UNIFIED_KV_PD_PROFILE_START_DELAY_SECS:-0}"
PROFILE_DURATION="${UNIFIED_KV_PD_PROFILE_DURATION_SECS:-0}"
PROFILE_TIMER_PID=""
if (( PROFILE_START_DELAY > 0 )); then
  (
    sleep "$PROFILE_START_DELAY"
    curl --noproxy '*' -fsS -X POST \
      "http://127.0.0.1:${D_PORT}/start_profile" >/dev/null 2>&1 || true
    if (( PROFILE_DURATION > 0 )); then
      sleep "$PROFILE_DURATION"
      curl --noproxy '*' -fsS -X POST \
        "http://127.0.0.1:${D_PORT}/stop_profile" >/dev/null 2>&1 || true
    fi
  ) &
  PROFILE_TIMER_PID=$!
fi
for bs in $BATCH_SIZES; do
  echo "=== P/D regression: batch_size=${bs} ==="
  DSV4_REGRESSION_BATCH_SIZE="$bs" \
  UNIFIED_KV_PD_PROXY_URL="http://127.0.0.1:${PROXY_PORT}" \
  UNIFIED_KV_PD_DECODE_URL="http://127.0.0.1:${D_PORT}" \
    "${PY_CMD[@]}" tests/models/deepseek_v4/run_unified_kv_longbench_v2_regression.py "$@" || status=$?
done
# A delayed profiling window may still be mid-flight when the workload ends;
# the EXIT trap must not kill the servers before it finishes and the worker
# traces export.
if [[ -n "$PROFILE_TIMER_PID" ]]; then
  wait "$PROFILE_TIMER_PID" || true
fi
curl --noproxy '*' -fsS -X POST "http://127.0.0.1:${D_PORT}/stop_profile" >/dev/null || true

# torch.profiler's tensorboard_trace_handler writes each worker trace on an
# *async* export thread. /stop_profile only signals end-of-recording; the
# gzipped files keep streaming for tens of seconds to minutes afterwards
# (~160 MB/trace at this workload). The EXIT trap kills the servers, so if we
# exit here immediately the export threads get torn down mid-stream and every
# worker .trace.json.gz is left truncated ("GZIP stream incomplete"). Wait for
# each trace's gzip stream to verify complete (gzip -t == 0) before letting the
# trap fire. A deadline guards against a missing/stuck file hanging forever.
wait_traces_written() {
  local dir="$1" timeout="${2:-600}"
  local deadline=$((SECONDS + timeout))
  local f
  echo "Waiting for torch profiler traces to finish exporting under ${dir} ..."
  while (( SECONDS < deadline )); do
    local all_ok=1 incomplete=0
    # Verify worker traces; frontend recording is disabled by default.
    while IFS= read -r f; do
      if gzip -t "$f" 2>/dev/null; then
        : # complete
      else
        all_ok=0; incomplete=$((incomplete + 1))
      fi
    done < <(find "$dir" -maxdepth 1 -name '*.trace.json.gz' -type f 2>/dev/null)
    if (( all_ok == 1 )) && (( incomplete == 0 )); then
      # Only declare done once at least one trace exists and all are complete.
      if find "$dir" -maxdepth 1 -name '*.trace.json.gz' -type f \
        -exec false {} + 2>/dev/null; then
        : # no trace files yet, keep waiting
      else
        echo "All traces verified complete."
        return 0
      fi
    fi
    sleep 5
  done
  echo "Timed out after ${timeout}s waiting for traces; some may be incomplete." >&2
  return 1
}
wait_traces_written "$PROFILE_DIR" "${UNIFIED_KV_PD_PROFILE_EXPORT_TIMEOUT:-600}" || true

# Give the export threads one final moment to close file descriptors cleanly.
sleep 3
exit "$status"
