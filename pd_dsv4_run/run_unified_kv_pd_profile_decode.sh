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
PY="$REPO_ROOT/.vllm/bin/python"
VLLM="$REPO_ROOT/.vllm/bin/vllm"
P_PORT="${UNIFIED_KV_PD_PREFILL_PORT:-8100}"
D_PORT="${UNIFIED_KV_PD_DECODE_PORT:-8200}"
PROXY_PORT="${UNIFIED_KV_PD_PROXY_PORT:-8192}"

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
)

P_PID=""
D_PID=""
PROXY_PID=""
cleanup() {
  set +e
  for pid in "$PROXY_PID" "$D_PID" "$P_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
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
# Start the daemon up front so the run fails loudly here rather than
# degrading into multi-ms wait_completion spins.
MPS_PIPE_DIR="${UNIFIED_KV_PD_MPS_PIPE_DIRECTORY:-/tmp/ukv-mps/pipe}"
MPS_LOG_DIR="${UNIFIED_KV_PD_MPS_LOG_DIRECTORY:-/tmp/ukv-mps/log}"
mkdir -p "$MPS_PIPE_DIR" "$MPS_LOG_DIR"
# Dead MPS clients leave their allocations in the server after force-killed
# runs (nvidia-smi shows the memory with no owning process). Reap leftovers
# from prior runs, wait for their memory to drain, and bounce the daemon if
# it is still holding dead clients' memory afterwards.
pkill -f "vllm serve" 2>/dev/null || true
pkill -f "toy_proxy_server" 2>/dev/null || true
for _ in $(seq 1 9); do
  max_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ "${max_used:-0}" -lt 5000 ] && break
  sleep 10
done
max_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
if [ "${max_used:-0}" -gt 5000 ] && ! pgrep -f "vllm serve" >/dev/null 2>&1; then
  echo "preflight: ${max_used} MiB held by dead MPS clients; bouncing daemon" >&2
  echo quit | CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR" CUDA_MPS_LOG_DIRECTORY="$MPS_LOG_DIR" \
    nvidia-cuda-mps-control >/dev/null 2>&1 || true
  sleep 3
  rm -f "$MPS_PIPE_DIR/control" "$MPS_PIPE_DIR/control_lock" 2>/dev/null || true
  CUDA_VISIBLE_DEVICES="$ALL_GPUS" \
  CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR" CUDA_MPS_LOG_DIRECTORY="$MPS_LOG_DIR" \
    nvidia-cuda-mps-control -d
  # The release is not instantaneous; wait for the stale contexts to go.
  for _ in $(seq 1 9); do
    max_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${max_used:-0}" -lt 5000 ] && break
    sleep 10
  done
fi

if [ ! -S "$MPS_PIPE_DIR/control" ] || ! pgrep -f nvidia-cuda-mps-control >/dev/null 2>&1; then
  # The daemon caps clients at the device set it was started with; the outer
  # regression wrapper exports CUDA_VISIBLE_DEVICES=0,1,2,3, so start it with
  # the full set explicitly or decode-side (>=4) devices become invisible.
  rm -f "$MPS_PIPE_DIR/control" "$MPS_PIPE_DIR/control_lock" 2>/dev/null || true
  CUDA_VISIBLE_DEVICES="$ALL_GPUS" \
  CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR" CUDA_MPS_LOG_DIRECTORY="$MPS_LOG_DIR" \
    nvidia-cuda-mps-control -d
  # -d returns before the daemon creates the socket; wait for it.
  for _ in $(seq 1 10); do
    [ -S "$MPS_PIPE_DIR/control" ] && break
    sleep 1
  done
fi
if [ ! -S "$MPS_PIPE_DIR/control" ] || ! pgrep -f nvidia-cuda-mps-control >/dev/null 2>&1; then
  echo "FATAL: MPS control daemon failed to start ($MPS_PIPE_DIR/control missing)" >&2
  exit 1
fi


CUDA_VISIBLE_DEVICES="$ALL_GPUS" \
UNIFIED_KV_ROLE=producer \
UNIFIED_KV_PEER_FETCH="${UNIFIED_KV_PEER_FETCH:-1}" \
VLLM_NIXL_SIDE_CHANNEL_PORT=5559 \
CUDA_MPS_PIPE_DIRECTORY="${UNIFIED_KV_PD_MPS_PIPE_DIRECTORY:-/tmp/ukv-mps/pipe}" \
CUDA_MPS_LOG_DIRECTORY="${UNIFIED_KV_PD_MPS_LOG_DIRECTORY:-/tmp/ukv-mps/log}" \
  "$VLLM" serve "$MODEL" --port "$P_PORT" "${COMMON_ARGS[@]}" \
  --gpu-memory-utilization "${UNIFIED_KV_PD_PREFILL_GPU_MEM_UTIL:-0.9}" \
  --device-ids "${UNIFIED_KV_PD_PREFILL_GPUS:-0,1,2,3}" \
  --enforce-eager \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}' \
  >"${UNIFIED_KV_PD_PREFILL_LOG:-/tmp/unified_kv_pd_prefill.log}" 2>&1 &
P_PID=$!

# Torch profiler on the decode role only, so the captured trace covers
# decode steps (CUDA graph replay + peer-fetch) and not prefill or the
# one-time CUDA graph capture at startup.
PROFILE_DIR="${UNIFIED_KV_PD_DECODE_PROFILE_DIR:?set UNIFIED_KV_PD_DECODE_PROFILE_DIR}"
mkdir -p "$PROFILE_DIR"

CUDA_VISIBLE_DEVICES="$ALL_GPUS" \
UNIFIED_KV_ROLE=consumer \
UNIFIED_KV_PAGE_PLACEMENT=worker \
UNIFIED_KV_PEER_FETCH="${UNIFIED_KV_PEER_FETCH:-1}" \
VLLM_NIXL_SIDE_CHANNEL_PORT=5659 \
  "$VLLM" serve "$MODEL" --port "$D_PORT" "${COMMON_ARGS[@]}" \
  --gpu-memory-utilization "${UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL:-0.9}" \
  --compilation-config "${UNIFIED_KV_PD_DECODE_COMPILATION_CONFIG:-{\}}" \
  --device-ids "${UNIFIED_KV_PD_DECODE_GPUS:-4,5,6,7}" \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' \
  --profiler-config.profiler torch \
  --profiler-config.torch_profiler_dir "$PROFILE_DIR" \
  --profiler-config.torch_profiler_with_stack=true \
  >"${UNIFIED_KV_PD_DECODE_LOG:-/tmp/unified_kv_pd_decode.log}" 2>&1 &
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

"$PY" tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
  --port "$PROXY_PORT" \
  --prefiller-hosts 127.0.0.1 --prefiller-ports "$P_PORT" \
  --decoder-hosts 127.0.0.1 --decoder-ports "$D_PORT" \
  --require-unified-kv-handoff \
  >"${UNIFIED_KV_PD_PROXY_LOG:-/tmp/unified_kv_pd_proxy.log}" 2>&1 &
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
if [[ "${UNIFIED_KV_PEER_FETCH:-0}" == "1" ]]; then
  DECODE_LOG="${UNIFIED_KV_PD_DECODE_LOG:-/tmp/unified_kv_pd_decode.log}"
  warmup_deadline=$((SECONDS + ${UNIFIED_KV_PD_PEER_FETCH_WARMUP_TIMEOUT:-300}))
  expected_ready="${UNIFIED_KV_PD_PEER_FETCH_WARMUP_READY:-4}"
  echo "=== Peer-fetch warmup: negotiating until ${expected_ready} ranks READY ==="
  while true; do
    ready_count=$(grep -c "peer fetch READY" "$DECODE_LOG" 2>/dev/null || true)
    ready_count=${ready_count:-0}
    if (( ready_count >= expected_ready )); then
      echo "Peer fetch READY on ${ready_count} rank(s); starting workload."
      break
    fi
    if (( SECONDS >= warmup_deadline )); then
      echo "WARNING: peer fetch negotiation did not converge in time " \
        "(${ready_count}/${expected_ready} READY); fetches will fall back " \
        "to the NIXL host path." >&2
      break
    fi
    curl --noproxy '*' -fsS -X POST \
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
# fixed window (default 0 = record until the workload ends).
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
    "$PY" tests/models/deepseek_v4/run_unified_kv_longbench_v2_regression.py "$@" || status=$?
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
    # We expect one .trace.json.gz per decode worker rank (rank0..rank3) plus
    # the async_llm frontend trace. Verify whichever already exist.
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
