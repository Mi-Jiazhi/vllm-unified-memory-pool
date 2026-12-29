#!/usr/bin/env bash
# TTFT/TPOT vs decode concurrency sweep, baseline P/D vs P/D + Unified KV,
# pushed until the decode engine's KV pool cannot admit more running requests.
#
# Decode-side concurrency is bounded by two independent terms:
#
#   arrival-limited:  decode_duration / prefill_time_per_request
#   capacity-limited: kv_cache_tokens / (prompt_tokens + generated_tokens)
#
# The decode engine here holds 163,287 KV tokens, so with the untruncated
# ~12k-token LongBench contexts the capacity term is ~13 requests: a batch-size
# sweep above that only lengthens the prefill queue and TTFT, while running
# concurrency (and therefore TPOT) stays pinned. Phase A records that plateau;
# Phase B truncates the prompt to ~2k tokens and lengthens generation so the
# capacity term lands inside the swept batch sizes and both TTFT and TPOT
# actually respond to load.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT="${OUT:-pd_dsv4_run/sweep_cap_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
echo "output dir: $OUT"

# Long prompts (arrival- and capacity-starved) then short prompts pushed to the
# capacity wall. Both phases share one engine session per mode: prompt length
# and generation length are per-request properties.
PLAN_A="${PLAN_A:-0:512:32 0:512:48 0:512:64}"
PLAN_B="${PLAN_B:-2048:1024:16 2048:1024:32 2048:1024:48 2048:1024:64 2048:1024:80 2048:1024:96}"

export NIXL_BACKEND="${NIXL_BACKEND:-UCX}"
export UCX_NET_DEVICES="${UCX_NET_DEVICES:-bond1}"
export VLLM_CUDART_SO_PATH="${VLLM_CUDART_SO_PATH:-$REPO_ROOT/.vllm/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13}"
export UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL="${UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL:-0.85}"

run_mode() {
  local mode="$1"
  local dir="$OUT/$mode"
  mkdir -p "$dir"
  echo "=== mode=$mode plan: $PLAN_A $PLAN_B ==="
  local rc=0
  UKV_MODE="$mode" \
  BENCH_PLAN="$PLAN_A $PLAN_B" \
    bash pd_dsv4_run/bench_pd_ttft_tpot.sh > "$dir/bench.log" 2>&1 || rc=$?
  cp "/tmp/bench_${mode}_decode.log" "$dir/decode.log" 2>/dev/null || true
  cp "/tmp/bench_${mode}_prefill.log" "$dir/prefill.log" 2>/dev/null || true
  echo "mode=$mode exit=$rc"
  grep -aE "GPU KV cache size|Maximum concurrency|Available KV cache memory" \
    "$dir/decode.log" 2>/dev/null | tail -3 || true
  # A crashed or killed engine leaves its MPS client contexts behind, and the
  # next mode's workers then fail init with cudaErrorDevicesUnavailable. Bounce
  # the daemon between modes instead of hoping a sleep is long enough.
  pkill -9 -f "VLLM::EngineCore" 2>/dev/null || true
  pkill -9 -f "VLLM::Worker" 2>/dev/null || true
  sleep 10
  local pipe_dir="${UNIFIED_KV_PD_MPS_PIPE_DIRECTORY:-/tmp/ukv-mps/pipe}"
  local log_dir="${UNIFIED_KV_PD_MPS_LOG_DIRECTORY:-/tmp/ukv-mps/log}"
  (echo quit | timeout 10 env CUDA_MPS_PIPE_DIRECTORY="$pipe_dir" \
    CUDA_MPS_LOG_DIRECTORY="$log_dir" nvidia-cuda-mps-control >/dev/null 2>&1) || true
  sleep 3
  pkill -f nvidia-cuda-mps-control 2>/dev/null || true
  sleep 2
  rm -f "$pipe_dir/control" "$pipe_dir/control_lock" \
    "$pipe_dir/control_privileged" 2>/dev/null || true
  sleep 45  # ports 8100/8200 are not released instantly either
}

for mode in ${MODES:-baseline unified}; do
  run_mode "$mode" || true
done

echo
bash pd_dsv4_run/summarize_sweep.sh "$OUT" | tee "$OUT/summary.txt"
