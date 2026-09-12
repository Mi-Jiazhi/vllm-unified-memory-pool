#!/usr/bin/env bash
# TTFT/TPOT A/B benchmark: plain NIXL P/D (baseline) vs P/D + Unified KV.
#
#   UKV_MODE=baseline|unified bash pd_dsv4_run/bench_pd_ttft_tpot.sh
#
# Both modes use identical engine configs; only the Unified KV feature set
# differs. The proxy never passes --require-unified-kv-handoff here because
# that flag forces non-streaming, which would make TTFT unmeasurable.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODE="${UKV_MODE:?set UKV_MODE=baseline or unified}"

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

if [[ "$MODE" == "unified" ]]; then
  export UNIFIED_KV=1
  export UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16
  export UNIFIED_KV_WARM_POLICY=score_topk
  export UNIFIED_KV_WARM_PAGE_BUDGET="${UNIFIED_KV_WARM_PAGE_BUDGET:-32}"
  export UNIFIED_KV_REQUIRE_HANDOFF=1
else
  export UNIFIED_KV=0
fi

COMMON_ARGS=(
  --trust-remote-code
  --tokenizer-mode deepseek_v4
  --moe-backend triton
  --linear-backend triton
  --kv-cache-dtype fp8
  --tensor-parallel-size 4
  --enable-expert-parallel
  --no-enable-prefix-caching
  --max-model-len "${BENCH_MAX_MODEL_LEN:-16384}"
  --dynamic-sparse-token-budget 0
  # This checkpoint's config.json carries no expert_dtype; the default "fp4"
  # misroutes FP8 experts to the mxfp4 triton kernel (SWIGLUOAI-only).
  --hf-overrides '{"expert_dtype":"fp8"}'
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

ALL_GPUS="0,1,2,3,4,5,6,7"

MPS_PIPE_DIR="${UNIFIED_KV_PD_MPS_PIPE_DIRECTORY:-/tmp/ukv-mps/pipe}"
MPS_LOG_DIR="${UNIFIED_KV_PD_MPS_LOG_DIRECTORY:-/tmp/ukv-mps/log}"
mkdir -p "$MPS_PIPE_DIR" "$MPS_LOG_DIR"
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
  for _ in $(seq 1 9); do
    max_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${max_used:-0}" -lt 5000 ] && break
    sleep 10
  done
fi

if [ ! -S "$MPS_PIPE_DIR/control" ] || ! pgrep -f nvidia-cuda-mps-control >/dev/null 2>&1; then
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

P_ENV=(CUDA_VISIBLE_DEVICES="$ALL_GPUS" VLLM_NIXL_SIDE_CHANNEL_PORT=5559
  CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR" CUDA_MPS_LOG_DIRECTORY="$MPS_LOG_DIR")
D_ENV=(CUDA_VISIBLE_DEVICES="$ALL_GPUS" VLLM_NIXL_SIDE_CHANNEL_PORT=5659)
if [[ "$MODE" == "unified" ]]; then
  # Both sides need the flag: the consumer creates the negotiating session
  # (pull_worker.py gates PeerFetchNegotiator on peer_fetch_enabled) and the
  # producer hosts the copy engine for it. Missing it on the decode side
  # silently falls back to the host-mediated fetch path (TPOT ~30x worse).
  P_ENV+=(UNIFIED_KV_ROLE=producer UNIFIED_KV_PEER_FETCH="${UNIFIED_KV_PEER_FETCH:-1}")
  D_ENV+=(
    UNIFIED_KV_ROLE=consumer
    UNIFIED_KV_PAGE_PLACEMENT=worker
    UNIFIED_KV_PEER_FETCH="${UNIFIED_KV_PEER_FETCH:-1}"
  )
fi

env "${P_ENV[@]}" \
  "$VLLM" serve "$MODEL" --port "$P_PORT" "${COMMON_ARGS[@]}" \
  --gpu-memory-utilization "${UNIFIED_KV_PD_PREFILL_GPU_MEM_UTIL:-0.9}" \
  --device-ids "${UNIFIED_KV_PD_PREFILL_GPUS:-0,1,2,3}" \
  --enforce-eager \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}' \
  >"/tmp/bench_${MODE}_prefill.log" 2>&1 &
P_PID=$!

# Optional torch profiler on the decode role: set BENCH_PROFILE_DIR to record
# traces around the measured workload. Defaults as of 2026-08-29:
# with_stack=ON (the python stacks are what make decode hot-path analysis
# useful) and a bounded 8-step mid-flight window via BENCH_PROFILE_STEPS
# (steady-state decode only; keeps with_stack traces small). The bench
# driver's start/stop brackets the window, and the engine-side
# max-iterations cap is the authoritative stop — the driver's token counter
# lags under thinking-mode streaming and event-loop congestion.
# Override with BENCH_PROFILE_WITH_STACK=0 / BENCH_PROFILE_STEPS=<n> /
# BENCH_PROFILE_STEPS=0 to opt out.
PROFILE_ARGS=()
if [[ -n "${BENCH_PROFILE_DIR:-}" ]]; then
  mkdir -p "$BENCH_PROFILE_DIR"
  PROFILE_ARGS=(
    --profiler-config.profiler torch
    --profiler-config.torch_profiler_dir "$BENCH_PROFILE_DIR"
    --profiler-config.torch_profiler_with_stack="${BENCH_PROFILE_WITH_STACK:-true}"
    --profiler-config.max_iterations "${BENCH_PROFILE_STEPS:-8}"
    # The API-server front-end profiler does not track iterations and would
    # capture the whole run; we only want the decode workers' window.
    --profiler-config.ignore_frontend true
    --enable-layerwise-nvtx-tracing
  )
fi

# Optional Nsight Systems wrap of the decode role: BENCH_DECODE_NSYS=<prefix>
# records cuda+nvtx for the whole server tree (spawned workers included).
# BENCH_DECODE_NSYS_CAPTURE=1 defers collection to the first
# ukv/admission_process range (skips minutes of engine startup) and keeps
# recording until shutdown.
DECODE_LAUNCH=()
if [[ -n "${BENCH_DECODE_NSYS:-}" ]]; then
  NSYS_CAPTURE_ARGS=()
  if [[ "${BENCH_DECODE_NSYS_CAPTURE:-0}" == "1" ]]; then
    NSYS_CAPTURE_ARGS=(-c nvtx -p 'ukv/admission_process@*' --capture-range-end=none)
  fi
  DECODE_LAUNCH=(/opt/nvidia/nsight-systems-cli/2025.6.1/target-linux-x64/nsys
    profile --trace=cuda,nvtx "${NSYS_CAPTURE_ARGS[@]}" --force-overwrite=true
    -o "$BENCH_DECODE_NSYS")
fi

# Decode memory util defaults to 0.85, not 0.9: the default
# FULL_AND_PIECEWISE capture set (51 buckets, ~16 GiB of graphs) OOMs at 0.9
# during capture (verified 2026-08-23).
env "${D_ENV[@]}" \
  "${DECODE_LAUNCH[@]}" \
  "$VLLM" serve "$MODEL" --port "$D_PORT" "${COMMON_ARGS[@]}" \
  --gpu-memory-utilization "${UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL:-0.85}" \
  --device-ids "${UNIFIED_KV_PD_DECODE_GPUS:-4,5,6,7}" \
  ${UNIFIED_KV_PD_DECODE_EXTRA_ARGS:-} \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' \
  "${PROFILE_ARGS[@]}" \
  >"/tmp/bench_${MODE}_decode.log" 2>&1 &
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

# BENCH_REQUIRE_HANDOFF=1 makes the proxy reject any request whose prefill
# response lacks a usable Unified KV handoff. Without it a request that never
# got a handoff falls back to whole-frame P/D transfer, which the universal
# block layout cannot serve (the two sides pack a block differently).
PROXY_ARGS=()
if [[ "${BENCH_REQUIRE_HANDOFF:-0}" == "1" ]]; then
  PROXY_ARGS+=(--require-unified-kv-handoff)
fi

"$PY" tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
  --port "$PROXY_PORT" \
  --prefiller-hosts 127.0.0.1 --prefiller-ports "$P_PORT" \
  --decoder-hosts 127.0.0.1 --decoder-ports "$D_PORT" \
  "${PROXY_ARGS[@]}" \
  >"/tmp/bench_${MODE}_proxy.log" 2>&1 &
PROXY_PID=$!

until curl --noproxy '*' -fsS "http://127.0.0.1:${PROXY_PORT}/healthcheck" >/dev/null 2>&1; do
  if ! kill -0 "$PROXY_PID" 2>/dev/null; then
    echo "P/D proxy exited before becoming ready" >&2
    exit 1
  fi
  sleep 1
done

if [[ "$MODE" == "unified" && "${UNIFIED_KV_PEER_FETCH:-1}" == "1" ]]; then
  DECODE_LOG="/tmp/bench_${MODE}_decode.log"
  warmup_deadline=$((SECONDS + ${UNIFIED_KV_PD_PEER_FETCH_WARMUP_TIMEOUT:-300}))
  # Count distinct decode workers that reported READY, not log lines: a worker
  # logs READY once when its session is up and again only if it had to resend
  # REGISTER, so line counts (4..8 for TP=4) say nothing about readiness.
  expected_ready="${UNIFIED_KV_PD_PEER_FETCH_WARMUP_READY:-4}"
  echo "=== Peer-fetch warmup: negotiating until ${expected_ready} ranks READY ==="
  while true; do
    ready_count=$(grep "peer fetch READY" "$DECODE_LOG" 2>/dev/null \
      | grep -oP "Worker_TP\d+" | sort -u | wc -l || true)
    ready_count=${ready_count:-0}
    if (( ready_count >= expected_ready )); then
      echo "Peer fetch READY on ${ready_count} rank(s); starting workload."
      break
    fi
    if (( SECONDS >= warmup_deadline )); then
      echo "WARNING: peer fetch negotiation did not converge in time " \
        "(${ready_count}/${expected_ready} READY)" >&2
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

echo "=== TTFT/TPOT bench: mode=${MODE} bs=${BENCH_NUM_REQUESTS:-16} max_tokens=${BENCH_MAX_TOKENS:-128} ==="
# BENCH_PROFILE_STEPS: let the driver bracket the profiling window around
# steady-state decode (start once every request has its first token, stop
# after N further tokens on the slowest request). Idle/prefill steps are
# never recorded, which keeps with_stack traces small. Defaults to 8 when
# profiling; BENCH_PROFILE_STEPS=0 restores the legacy whole-bench bracketing.
PROFILE_TRIGGER_ARGS=()
_profile_steps="${BENCH_PROFILE_STEPS:-8}"
if [[ -n "${BENCH_PROFILE_DIR:-}" && "${_profile_steps}" != "0" ]]; then
  PROFILE_TRIGGER_ARGS=(
    --profile-steps "${_profile_steps}"
    --decode-profile-url "http://127.0.0.1:${D_PORT}"
  )
elif [[ -n "${BENCH_PROFILE_DIR:-}" ]]; then
  curl --noproxy '*' -fsS -X POST "http://127.0.0.1:${D_PORT}/start_profile" >/dev/null
fi

OUTPUT_ARGS=()
if [[ -n "${BENCH_OUTPUT_FILE:-}" ]]; then
  OUTPUT_ARGS=(--output-file "$BENCH_OUTPUT_FILE")
fi

# BENCH_THINK=1: enable DeepSeek V4 thinking mode on every bench request.
THINK_ARGS=()
if [[ "${BENCH_THINK:-0}" == "1" ]]; then
  THINK_ARGS=(--thinking)
fi

# One bench invocation per operating point against the same server session.
# BENCH_PLAN is a space-separated list of "prompt_tokens:max_tokens:bs" triples,
# which lets a single engine startup cover several prompt lengths and generation
# lengths (both are per-request properties, not engine config). A bare
# space-separated BENCH_NUM_REQUESTS keeps the legacy behaviour.
PLAN="${BENCH_PLAN:-}"
if [[ -z "$PLAN" ]]; then
  for bs in ${BENCH_NUM_REQUESTS:-16}; do
    PLAN+=" ${BENCH_PROMPT_TOKENS:-0}:${BENCH_MAX_TOKENS:-128}:${bs}"
  done
fi

status=0
for spec in $PLAN; do
  IFS=: read -r ptok mtok bs <<<"$spec"
  echo "=== TTFT/TPOT bench: mode=${MODE} prompt_tokens=${ptok} max_tokens=${mtok} bs=${bs} ==="
  "$PY" pd_dsv4_run/bench_pd_ttft_tpot.py \
    --proxy-url "http://127.0.0.1:${PROXY_PORT}" \
    --decode-url "http://127.0.0.1:${D_PORT}" \
    --prefill-url "http://127.0.0.1:${P_PORT}" \
    --model "$MODEL" \
    --num-requests "$bs" \
    --max-tokens "$mtok" \
    --prompt-tokens "$ptok" \
    --label "${MODE}_p${ptok}_m${mtok}_bs${bs}" \
    "${OUTPUT_ARGS[@]}" \
    "${THINK_ARGS[@]}" \
    "${PROFILE_TRIGGER_ARGS[@]}" || status=$?
done

if [[ -n "${BENCH_PROFILE_DIR:-}" && -z "${BENCH_PROFILE_STEPS:-}" ]]; then
  curl --noproxy '*' -fsS -X POST "http://127.0.0.1:${D_PORT}/stop_profile" >/dev/null || true
fi
if [[ -n "${BENCH_PROFILE_DIR:-}" ]]; then
  # Trace export runs on async threads after /stop_profile; the EXIT trap
  # kills the servers, so verify each trace's gzip stream completes first.
  deadline=$((SECONDS + ${BENCH_PROFILE_EXPORT_TIMEOUT:-600}))
  echo "Waiting for torch profiler traces to finish exporting ..."
  while (( SECONDS < deadline )); do
    all_ok=1
    while IFS= read -r f; do
      gzip -t "$f" 2>/dev/null || all_ok=0
    done < <(find "$BENCH_PROFILE_DIR" -maxdepth 1 -name '*.trace.json.gz' -type f 2>/dev/null)
    if (( all_ok == 1 )) && find "$BENCH_PROFILE_DIR" -maxdepth 1 -name '*.trace.json.gz' -type f -print -quit 2>/dev/null | grep -q .; then
      echo "All traces verified complete."
      break
    fi
    sleep 5
  done
  sleep 3
fi
exit "$status"
