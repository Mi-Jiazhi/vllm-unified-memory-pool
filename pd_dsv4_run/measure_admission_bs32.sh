#!/usr/bin/env bash
# Per-phase admission cost at bs=32 (UNIFIED_KV_ADMISSION_TRACE=1).
#
# The worker prints one aggregate line per 100 tasks to stderr, split into
# d2h / plan / wait / enqueue / commit / gil_replay, plus a d2h sub-breakdown
# (allocs / copies / sync / group_cpu). That attribution decides which phase
# is worth parallelizing before any code is written.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT="${OUT:-pd_dsv4_run/measure_admission_bs32_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
echo "$OUT" > /tmp/ukv_measure_out
echo "output dir: $OUT"

UKV_MODE=unified \
BENCH_NUM_REQUESTS="${BENCH_NUM_REQUESTS:-32}" \
BENCH_MAX_TOKENS="${BENCH_MAX_TOKENS:-128}" \
BENCH_OUTPUT_FILE="$REPO_ROOT/$OUT/tpot.json" \
UNIFIED_KV_ADMISSION_TRACE=1 \
UNIFIED_KV_ADMISSION_DRAIN_TIMING=1 \
  bash pd_dsv4_run/bench_pd_ttft_tpot.sh

# The bench script hardcodes its server log paths.
cp /tmp/bench_unified_decode.log "$OUT/decode.log" 2>/dev/null || true
cp /tmp/bench_unified_prefill.log "$OUT/prefill.log" 2>/dev/null || true

echo "=== admission phase lines ==="
grep -E "ukv-admission (process|d2h sub)" "$OUT/decode.log" | tail -20 || true
echo "=== drain timing ==="
grep -E "ukv-admission drain" "$OUT/decode.log" | tail -10 || true
