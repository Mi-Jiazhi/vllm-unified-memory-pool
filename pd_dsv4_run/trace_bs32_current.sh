#!/usr/bin/env bash
# 8-step bounded decode trace of the CURRENT tree at bs=32, with python stacks.
#
# Also records the admission phase lines, so the trace and the phase
# attribution come from the same run and can be read against each other.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT="${OUT:-pd_dsv4_run/trace_bs32_current_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT/trace"
echo "$OUT" > /tmp/ukv_trace_out
echo "output dir: $OUT"

UKV_MODE=unified \
BENCH_NUM_REQUESTS="${BENCH_NUM_REQUESTS:-32}" \
BENCH_MAX_TOKENS="${BENCH_MAX_TOKENS:-128}" \
BENCH_PROFILE_DIR="$REPO_ROOT/$OUT/trace" \
BENCH_PROFILE_STEPS=8 \
BENCH_OUTPUT_FILE="$REPO_ROOT/$OUT/tpot.json" \
UNIFIED_KV_ADMISSION_TRACE=1 \
UNIFIED_KV_REPLAY_TIMING=1 \
  bash pd_dsv4_run/bench_pd_ttft_tpot.sh

cp /tmp/bench_unified_decode.log "$OUT/decode.log" 2>/dev/null || true

echo "=== trace files ==="
ls -la "$OUT/trace/"
echo "=== admission phases ==="
grep -E "ukv-admission process" "$OUT/decode.log" | tail -3 || true
echo "=== replay GIL split ==="
grep -E "ukv-replay batch" "$OUT/decode.log" | tail -2 || true
