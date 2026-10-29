#!/usr/bin/env bash
# TTFT/TPOT A/B benchmark: plain NIXL P/D (baseline) vs P/D + Unified KV.
#
#   UKV_MODE=baseline|unified bash pd_dsv4_run/bench_pd_ttft_tpot.sh
#
# Both modes use identical engine configs; only the Unified KV feature set
# differs. BENCH_REQUIRE_HANDOFF optionally verifies the prefill handoff;
# the proxy preserves the client's streaming choice for decode.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODE="${UKV_MODE:?set UKV_MODE=baseline or unified}"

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
LOG_DIR="${BENCH_LOG_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/bench_${MODE}.XXXXXX")}"
mkdir -p "$LOG_DIR"
PREFILL_LOG="${UNIFIED_KV_PD_PREFILL_LOG:-$LOG_DIR/prefill.log}"
DECODE_LOG="${UNIFIED_KV_PD_DECODE_LOG:-$LOG_DIR/decode.log}"
PROXY_LOG="${UNIFIED_KV_PD_PROXY_LOG:-$LOG_DIR/proxy.log}"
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
# P/D requires this: the handoff carries the producer's request id and the
# consumer rejects a mismatch against its own (vllm/v1/unified_kv/handoff.py:64),
# so both engines must derive the same internal id from the same external one.
# Verified 2026-09-27: with randomization on, decode dies with
# "Unified KV handoff request id mismatch: 'cmpl-<uuid>-0-<hex1>' != '...-<hex2>'".
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION="${VLLM_DISABLE_REQUEST_ID_RANDOMIZATION:-1}"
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

ALL_GPUS="0,1,2,3,4,5,6,7"

MPS_PIPE_DIR="${UNIFIED_KV_PD_MPS_PIPE_DIRECTORY:-/tmp/ukv-mps/pipe}"
MPS_LOG_DIR="${UNIFIED_KV_PD_MPS_LOG_DIRECTORY:-/tmp/ukv-mps/log}"
# MPS is shared infrastructure: do not kill other runs or restart their daemon.
if [[ ! -S "$MPS_PIPE_DIR/control" ]]; then
  echo "FATAL: start an MPS daemon at $MPS_PIPE_DIR before running this test" >&2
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

P_ENV=(CUDA_VISIBLE_DEVICES="$ALL_GPUS"
  VLLM_NIXL_SIDE_CHANNEL_PORT="${UNIFIED_KV_PD_PREFILL_SIDE_PORT:-5559}"
  CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR" CUDA_MPS_LOG_DIRECTORY="$MPS_LOG_DIR")
D_ENV=(CUDA_VISIBLE_DEVICES="$ALL_GPUS"
  VLLM_USE_DEEP_GEMM="$D_DG_USE" VLLM_DEEP_GEMM_WARMUP="$D_DG_WARMUP"
  CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
  VLLM_NIXL_SIDE_CHANNEL_PORT="${UNIFIED_KV_PD_DECODE_SIDE_PORT:-5659}")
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

# UNIFIED_KV_PD_PREFILL_PREFIX_CACHING=1 turns on the producer prefix cache
# (and, in unified mode, producer APC with its conservation restore).
P_PREFIX_ARGS=()
if [[ "${UNIFIED_KV_PD_PREFILL_PREFIX_CACHING:-0}" == "1" ]]; then
  P_PREFIX_ARGS=(--enable-prefix-caching)
  if [[ "$MODE" == "unified" ]]; then
    P_ENV+=(UNIFIED_KV_PRODUCER_APC="${UNIFIED_KV_PRODUCER_APC:-1}")
  fi
fi

source "$REPO_ROOT/pd_dsv4_run/numa_bind.sh"
pd_numa_launch P_NUMA prefill "${UNIFIED_KV_PD_PREFILL_NUMA_NODE:-}" \
  "${UNIFIED_KV_PD_PREFILL_GPUS:-0,1,2,3}"
pd_numa_launch D_NUMA decode "${UNIFIED_KV_PD_DECODE_NUMA_NODE:-}" \
  "${UNIFIED_KV_PD_DECODE_GPUS:-4,5,6,7}"

env "${P_ENV[@]}" \
  "${P_NUMA[@]}" \
  "${PY_CMD[@]}" -m vllm.entrypoints.cli.main serve "$MODEL" --port "$P_PORT" "${COMMON_ARGS[@]}" \
  --gpu-memory-utilization "${UNIFIED_KV_PD_PREFILL_GPU_MEM_UTIL:-0.9}" \
  --device-ids "${UNIFIED_KV_PD_PREFILL_GPUS:-0,1,2,3}" \
  --enforce-eager \
  "${P_PREFIX_ARGS[@]}" \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}' \
  >"$PREFILL_LOG" 2>&1 &
P_PID=$!

# The worker schedule records four steps after six wait and two warmup steps.
# Client chunk counts only trigger/close the window; they are not GPU steps.
PROFILE_WAIT_ITERS="${BENCH_PROFILE_WAIT_ITERS:-${UNIFIED_KV_PD_PROFILE_WAIT_ITERS:-6}}"
PROFILE_WARMUP_ITERS="${BENCH_PROFILE_WARMUP_ITERS:-${UNIFIED_KV_PD_PROFILE_WARMUP_ITERS:-2}}"
PROFILE_ACTIVE_ITERS="${BENCH_PROFILE_ACTIVE_ITERS:-${UNIFIED_KV_PD_PROFILE_ACTIVE_ITERS:-${BENCH_PROFILE_STEPS:-4}}}"
# A zero trigger setting starts earlier; it never enables unbounded recording.
if [[ "$PROFILE_ACTIVE_ITERS" == "0" && -z "${BENCH_PROFILE_ACTIVE_ITERS:-}${UNIFIED_KV_PD_PROFILE_ACTIVE_ITERS:-}" ]]; then
  PROFILE_ACTIVE_ITERS=4
fi
PROFILE_ARGS=()
if [[ -n "${BENCH_PROFILE_DIR:-}" ]]; then
  if (( PROFILE_WAIT_ITERS + PROFILE_WARMUP_ITERS <= 0 || PROFILE_ACTIVE_ITERS <= 0 )); then
    echo "FATAL: profiling needs a bounded worker schedule with positive active steps" >&2
    exit 1
  fi
  mkdir -p "$BENCH_PROFILE_DIR"
  PROFILE_ARGS=(
    --profiler-config.profiler torch
    --profiler-config.torch_profiler_dir "$BENCH_PROFILE_DIR"
    --profiler-config.torch_profiler_with_stack="${BENCH_PROFILE_WITH_STACK:-${UNIFIED_KV_PD_PROFILE_WITH_STACK:-true}}"
    --profiler-config.wait_iterations "$PROFILE_WAIT_ITERS"
    --profiler-config.warmup_iterations "$PROFILE_WARMUP_ITERS"
    --profiler-config.active_iterations "$PROFILE_ACTIVE_ITERS"
    --profiler-config.ignore_frontend="${BENCH_PROFILE_IGNORE_FRONTEND:-${UNIFIED_KV_PD_PROFILE_IGNORE_FRONTEND:-true}}"
  )
fi

# Optional Nsight Systems wrap of the decode role: BENCH_DECODE_NSYS=<prefix>
# records cuda+nvtx for the whole server tree (spawned workers included).
# BENCH_DECODE_NSYS_CAPTURE=1 defers collection to the first
# ukv/admission_process range. "api" uses the decode server's CUDA profiler
# start/stop endpoints and finishes collection when the workload ends.
DECODE_LAUNCH=()
CUDA_PROFILE_ARGS=()
if [[ -n "${BENCH_DECODE_NSYS:-}" ]]; then
  NSYS_CAPTURE_ARGS=()
  NSYS_EVENT_ARGS=()
  NSYS_TRACE="cuda,nvtx"
  if [[ "${BENCH_DECODE_NSYS_CAPTURE:-0}" == "1" ]]; then
    NSYS_CAPTURE_ARGS=(-c nvtx -p 'ukv/admission_process@*' --capture-range-end=none)
  elif [[ "${BENCH_DECODE_NSYS_CAPTURE:-0}" == "api" ]]; then
    NSYS_CAPTURE_ARGS=(-c cudaProfilerApi --capture-range-end=stop-shutdown)
    CUDA_PROFILE_ARGS=(--profiler-config.profiler cuda)
  fi
  # "graph" keeps per-node graph kernels without cuda-sw/event tracing, which
  # is intrusive enough to push the writeback worker past its 30s timeout.
  if [[ "${BENCH_DECODE_NSYS_EVENT_TRACE:-0}" == "1" ]]; then
    NSYS_TRACE="cuda-sw,nvtx"
    NSYS_EVENT_ARGS=(--cuda-event-trace=true
      --cuda-graph-trace="${BENCH_DECODE_NSYS_GRAPH_TRACE:-node}"
      --cuda-trace-scope=process-tree --sample=none --cpuctxsw=none)
  elif [[ "${BENCH_DECODE_NSYS_EVENT_TRACE:-0}" == "graph" ]]; then
    NSYS_EVENT_ARGS=(--cuda-graph-trace="${BENCH_DECODE_NSYS_GRAPH_TRACE:-node}"
      --cuda-trace-scope=process-tree --sample=none --cpuctxsw=none)
  fi
  DECODE_LAUNCH=(/opt/nvidia/nsight-systems-cli/2025.6.1/target-linux-x64/nsys
    profile --trace="$NSYS_TRACE" "${NSYS_EVENT_ARGS[@]}"
    "${NSYS_CAPTURE_ARGS[@]}" --force-overwrite=true
    -o "$BENCH_DECODE_NSYS")
fi
DECODE_LAUNCH=("${D_NUMA[@]}" "${DECODE_LAUNCH[@]}")

# Decode memory util defaults to 0.85, not 0.9: the default
# FULL_AND_PIECEWISE capture set (51 buckets, ~16 GiB of graphs) OOMs at 0.9
# during capture (verified 2026-08-23).
env "${D_ENV[@]}" \
  "${DECODE_LAUNCH[@]}" \
  "${PY_CMD[@]}" -m vllm.entrypoints.cli.main serve "$MODEL" --port "$D_PORT" "${COMMON_ARGS[@]}" \
  --linear-backend "$D_LINEAR_BACKEND" \
  --gpu-memory-utilization "${UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL:-0.85}" \
  --device-ids "${UNIFIED_KV_PD_DECODE_GPUS:-4,5,6,7}" \
  ${UNIFIED_KV_PD_DECODE_EXTRA_ARGS:-} \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' \
  "${CUDA_PROFILE_ARGS[@]}" \
  "${PROFILE_ARGS[@]}" \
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

# BENCH_REQUIRE_HANDOFF=1 makes the proxy reject any request whose prefill
# response lacks a usable Unified KV handoff. Without it a request that never
# got a handoff falls back to whole-frame P/D transfer, which the universal
# block layout cannot serve (the two sides pack a block differently).
PROXY_ARGS=()
if [[ "${BENCH_REQUIRE_HANDOFF:-0}" == "1" ]]; then
  PROXY_ARGS+=(--require-unified-kv-handoff)
fi

"${PY_CMD[@]}" tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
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

if [[ "$MODE" == "unified" && "${UNIFIED_KV_PEER_FETCH:-1}" == "1" ]]; then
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

if [[ "${BENCH_DECODE_NSYS_CAPTURE:-0}" == "api" ]]; then
  curl --noproxy '*' -fsS -X POST "http://127.0.0.1:${D_PORT}/start_profile" >/dev/null
fi

echo "=== TTFT/TPOT bench: mode=${MODE} bs=${BENCH_NUM_REQUESTS:-16} max_tokens=${BENCH_MAX_TOKENS:-128} ==="
# Wait until every live request has streamed content, then allow enough
# further chunks for the entire worker schedule. BENCH_PROFILE_STEPS overrides
# the recorded steps (default four); wait and warmup are added for the client
# trigger. Zero starts before the workload but still records only four steps.
PROFILE_TRIGGER_ARGS=()
_profile_steps="$((PROFILE_WAIT_ITERS + PROFILE_WARMUP_ITERS + PROFILE_ACTIVE_ITERS))"
if [[ "${BENCH_PROFILE_STEPS:-4}" == "0" ]]; then
  _profile_steps=0
fi
if [[ -n "${BENCH_PROFILE_DIR:-}" && "${_profile_steps}" != "0" ]]; then
  PROFILE_TRIGGER_ARGS=(
    --profile-steps "${_profile_steps}"
    --decode-profile-url "http://127.0.0.1:${D_PORT}"
  )
elif [[ -n "${BENCH_PROFILE_DIR:-}" ]]; then
  curl --noproxy '*' -fsS -X POST "http://127.0.0.1:${D_PORT}/start_profile" >/dev/null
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

read -ra PLAN_SPECS <<<"$PLAN"
status=0
for spec in "${PLAN_SPECS[@]}"; do
  IFS=: read -r ptok mtok bs <<<"$spec"
  label="${MODE}_p${ptok}_m${mtok}_bs${bs}"
  OUTPUT_ARGS=()
  if [[ -n "${BENCH_OUTPUT_FILE:-}" ]]; then
    out_file="$BENCH_OUTPUT_FILE"
    # One file per operating point; otherwise later points overwrite earlier ones.
    if (( ${#PLAN_SPECS[@]} > 1 )); then
      out_file="${out_file%.json}.${label}.json"
    fi
    OUTPUT_ARGS=(--output-file "$out_file")
  fi
  echo "=== TTFT/TPOT bench: mode=${MODE} prompt_tokens=${ptok} max_tokens=${mtok} bs=${bs} ==="
  "${PY_CMD[@]}" pd_dsv4_run/bench_pd_ttft_tpot.py \
    --proxy-url "http://127.0.0.1:${PROXY_PORT}" \
    --decode-url "http://127.0.0.1:${D_PORT}" \
    --prefill-url "http://127.0.0.1:${P_PORT}" \
    --model "$MODEL" \
    --num-requests "$bs" \
    --max-tokens "$mtok" \
    --prompt-tokens "$ptok" \
    --label "$label" \
    "${OUTPUT_ARGS[@]}" \
    "${THINK_ARGS[@]}" \
    "${PROFILE_TRIGGER_ARGS[@]}" || status=$?
done

if [[ "${BENCH_DECODE_NSYS_CAPTURE:-0}" == "api" ]]; then
  curl --noproxy '*' -fsS -X POST "http://127.0.0.1:${D_PORT}/stop_profile" >/dev/null
fi

if [[ -n "${BENCH_PROFILE_DIR:-}" && "${_profile_steps}" == "0" ]]; then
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
