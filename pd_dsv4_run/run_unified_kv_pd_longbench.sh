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

export HF_HOME="${HF_HOME:-/dockerdata/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_DEEP_GEMM=0
export VLLM_MOE_USE_DEEP_GEMM=0
export VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=0
export VLLM_DEEP_GEMM_WARMUP=skip
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS="${VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS:-90}"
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
# Default on (writeback enabled); flip to 0 only to disable explicitly.
export UNIFIED_KV_CONSERVE_POOL="${UNIFIED_KV_CONSERVE_POOL:-1}"
export UNIFIED_KV_PEER_FETCH="${UNIFIED_KV_PEER_FETCH:-1}"

COMMON_ARGS=(
  --trust-remote-code
  --tokenizer-mode deepseek_v4
  --moe-backend triton
  --linear-backend triton
  --kv-cache-dtype fp8
  --tensor-parallel-size 4
  --enable-expert-parallel
  --gpu-memory-utilization 0.9
  --no-enable-prefix-caching
  --max-model-len "${UNIFIED_KV_PD_MAX_MODEL_LEN:-16384}"
  --shutdown-timeout "${UNIFIED_KV_PD_SHUTDOWN_TIMEOUT:-120}"
  --dynamic-sparse-token-budget 0
  # This checkpoint's config.json carries no expert_dtype; the default "fp4"
  # misroutes FP8 experts to the mxfp4 triton kernel (SWIGLUOAI-only).
  --hf-overrides '{"expert_dtype":"fp8"}'
)

# UNIFIED_KV_PD_PREFILL_PREFIX_CACHING=1 turns on the producer prefix cache.
# Under pool conservation the producer then also re-homes the prompt pages
# that decode writebacks displaced (UNIFIED_KV_APC_RESTORE defaults on), so
# a repeated prompt hits all of its full pages.
P_PREFIX_ARGS=()
P_PRODUCER_APC=0
if [[ "${UNIFIED_KV_PD_PREFILL_PREFIX_CACHING:-0}" == "1" ]]; then
  P_PREFIX_ARGS=(--enable-prefix-caching)
  P_PRODUCER_APC=1
fi

# UNIFIED_KV_PD_PREFILL_KV_TRANSFER_CONFIG replaces the producer connector, e.g.
# a MultiConnector pairing NixlConnector with MooncakeStoreConnector.
P_KV_TRANSFER_CONFIG='{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
if [[ -n "${UNIFIED_KV_PD_PREFILL_KV_TRANSFER_CONFIG:-}" ]]; then
  P_KV_TRANSFER_CONFIG="$UNIFIED_KV_PD_PREFILL_KV_TRANSFER_CONFIG"
fi

P_PID=""
D_PID=""
PROXY_PID=""
cleanup() {
  set +e
  # Signal the API supervisors, not their CUDA worker/process groups. Stop
  # the producer copy engines before waiting for consumer memory retirement.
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
UNIFIED_KV_PRODUCER_APC="${UNIFIED_KV_PRODUCER_APC:-$P_PRODUCER_APC}" \
VLLM_NIXL_SIDE_CHANNEL_PORT="${UNIFIED_KV_PD_PREFILL_SIDE_PORT:-5559}" \
CUDA_MPS_PIPE_DIRECTORY="${UNIFIED_KV_PD_MPS_PIPE_DIRECTORY:-/tmp/ukv-mps/pipe}" \
CUDA_MPS_LOG_DIRECTORY="${UNIFIED_KV_PD_MPS_LOG_DIRECTORY:-/tmp/ukv-mps/log}" \
  setsid "${P_NUMA[@]}" "${PY_CMD[@]}" -m vllm.entrypoints.cli.main serve "$MODEL" --port "$P_PORT" "${COMMON_ARGS[@]}" \
  --device-ids "${UNIFIED_KV_PD_PREFILL_GPUS:-0,1,2,3}" \
  --enforce-eager \
  "${P_PREFIX_ARGS[@]}" \
  ${UNIFIED_KV_PD_PREFILL_EXTRA_ARGS:-} \
  --kv-transfer-config "$P_KV_TRANSFER_CONFIG" \
  >"${UNIFIED_KV_PD_PREFILL_LOG:-/tmp/unified_kv_pd_prefill.log}" 2>&1 &
P_PID=$!

# Decode keeps the default FULL_AND_PIECEWISE capture: the FULL decode pass is
# what gives capture-time dummy runs real attention metadata, which the fused
# single-graph split path (local + in-graph wait + remote in one CUDA graph)
# requires — pinning PIECEWISE-only silently degrades it to the split
# two-graph fallback. Decode runs DeepGEMM dense linears with
# VLLM_DEEP_GEMM_WARMUP=relax, so the JIT load stays out of graph capture and
# the old PIECEWISE pin is not needed.
# The 51-bucket FULL graph set needs ~16 GiB, so the decode memory-utilization
# default is 0.85 (0.9 OOMs during capture, verified 2026-08-23).
# Decode-side DeepGEMM dense linears (default on; set UNIFIED_KV_PD_DECODE_DEEP_GEMM=0
# to fall back to Triton). Cuts the batch-independent dense FP8 GEMM from ~5 ms to
# ~1.4 ms per step at small decode batches. "relax" warmup keeps the JIT load out
# of CUDA graph capture; MoE and o_proj stay on Triton.
if [[ "${UNIFIED_KV_PD_DECODE_DEEP_GEMM:-1}" == "1" ]]; then
  D_DG_USE=1; D_DG_WARMUP=relax; D_LINEAR_BACKEND=deep_gemm
else
  D_DG_USE=0; D_DG_WARMUP=skip; D_LINEAR_BACKEND=triton
fi

DECODE_CC_DEFAULT='--compilation-config {"max_cudagraph_capture_size":512,"cudagraph_mode":"FULL_AND_PIECEWISE"}'
CUDA_VISIBLE_DEVICES="$ALL_GPUS" \
VLLM_USE_DEEP_GEMM="$D_DG_USE" \
VLLM_DEEP_GEMM_WARMUP="$D_DG_WARMUP" \
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" \
UNIFIED_KV_ROLE=consumer \
UNIFIED_KV_PAGE_PLACEMENT=worker \
UNIFIED_KV_PRODUCER_APC=0 \
UNIFIED_KV_PREFIX_CACHE_RATIO=0 \
UNIFIED_KV_PEER_FETCH="${UNIFIED_KV_PEER_FETCH:-1}" \
VLLM_NIXL_SIDE_CHANNEL_PORT="${UNIFIED_KV_PD_DECODE_SIDE_PORT:-5659}" \
VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
  setsid "${D_NUMA[@]}" "${PY_CMD[@]}" -m vllm.entrypoints.cli.main serve "$MODEL" --port "$D_PORT" "${COMMON_ARGS[@]}" \
  --linear-backend "$D_LINEAR_BACKEND" \
  --gpu-memory-utilization "${UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL:-0.85}" \
  --device-ids "${UNIFIED_KV_PD_DECODE_GPUS:-4,5,6,7}" \
  ${UNIFIED_KV_PD_DECODE_EXTRA_ARGS:-$DECODE_CC_DEFAULT} \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' \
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

setsid "${PY_CMD[@]}" tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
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

if [[ "${UNIFIED_KV_PEER_FETCH:-1}" == "1" ]]; then
  # The peer-fetch session negotiates while requests flow; a bare bs=1
  # regression finishes before the producer can answer the registration.
  # Send warmup traffic until every decode rank reports READY, mirroring
  # bench_pd_ttft_tpot.sh. Count distinct decode workers, not log lines: a
  # worker logs READY once when its session is up and again only if it had to
  # resend REGISTER, so line counts (4..8 for TP=4) say nothing about
  # readiness. Starting before every worker is up produced garbage outputs in
  # the 2026-09 runs (requests served through half-negotiated sessions read
  # the wrong pages).
  DECODE_LOG="${UNIFIED_KV_PD_DECODE_LOG:-/tmp/unified_kv_pd_decode.log}"
  warmup_deadline=$((SECONDS + ${UNIFIED_KV_PD_PEER_FETCH_WARMUP_TIMEOUT:-300}))
  expected_ready="${UNIFIED_KV_PD_PEER_FETCH_WARMUP_READY:-4}"
  echo "=== Peer-fetch warmup: negotiating until ${expected_ready} ranks READY ==="
  while true; do
    ready_count=$(grep "peer fetch READY" "$DECODE_LOG" 2>/dev/null \
      | grep -oP "Worker_TP\d+" | sort -u | wc -l || true)
    ready_count=${ready_count:-0}
    if (( ready_count >= expected_ready )); then
      echo "Peer fetch READY on ${ready_count} rank(s); starting regression."
      break
    fi
    if (( SECONDS >= warmup_deadline )); then
      echo "FATAL: peer fetch negotiation did not converge in time " \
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

BATCH_SIZES="${UNIFIED_KV_PD_BATCH_SIZES:-1}"
# UNIFIED_KV_PD_THROUGHPUT=1 swaps the exact-match regression for the
# streaming decode-throughput bench (thinking mode, steady-window tok/s).
if [[ "${UNIFIED_KV_PD_THROUGHPUT:-0}" == "1" ]]; then
  DRIVER="$REPO_ROOT/pd_dsv4_run/decode_throughput_bench.py"
else
  DRIVER="${UNIFIED_KV_PD_DRIVER:-$REPO_ROOT/tests/models/deepseek_v4/run_unified_kv_longbench_v2_regression.py}"
fi
status=0
for bs in $BATCH_SIZES; do
  echo "=== P/D regression: batch_size=${bs} ==="
  DSV4_REGRESSION_BATCH_SIZE="$bs" \
  UNIFIED_KV_PD_PROXY_URL="http://127.0.0.1:${PROXY_PORT}" \
  UNIFIED_KV_PD_DECODE_URL="http://127.0.0.1:${D_PORT}" \
    UNIFIED_KV_PD_PREFILL_URL="http://127.0.0.1:${P_PORT}" \
    "${PY_CMD[@]}" "$DRIVER" "$@" || status=$?
done
exit "$status"
