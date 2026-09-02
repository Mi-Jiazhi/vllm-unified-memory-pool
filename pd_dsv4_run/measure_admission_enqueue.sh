#!/usr/bin/env bash
# Per-phase admission cost at bs=32, plus a captured task for offline replay.
#
# Two outputs:
#  1. The phase attribution lines (UNIFIED_KV_ADMISSION_TRACE=1), including the
#     "enqueue sub" split of the copy enqueue / patch build / host patch / GPU
#     patch, which the aggregate "enqueue=" number used to hide.
#  2. One recorded submit() input set per rank (UNIFIED_KV_ADMISSION_RECORD),
#     replayable via tests/v1/unified_kv/admission_replay.py --task <file>
#     without standing up the two P/D engines again.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT="${OUT:-pd_dsv4_run/measure_admission_enqueue_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT/tasks"
echo "$OUT" > /tmp/ukv_measure_out
echo "output dir: $OUT"

UKV_MODE=unified \
BENCH_NUM_REQUESTS="${BENCH_NUM_REQUESTS:-32}" \
BENCH_MAX_TOKENS="${BENCH_MAX_TOKENS:-128}" \
BENCH_OUTPUT_FILE="$REPO_ROOT/$OUT/tpot.json" \
UNIFIED_KV_ADMISSION_TRACE=1 \
UNIFIED_KV_ADMISSION_DRAIN_TIMING=1 \
UNIFIED_KV_ADMISSION_RECORD="$REPO_ROOT/$OUT/tasks/task" \
  bash pd_dsv4_run/bench_pd_ttft_tpot.sh

# The bench script hardcodes its server log paths.
cp /tmp/bench_unified_decode.log "$OUT/decode.log" 2>/dev/null || true
cp /tmp/bench_unified_prefill.log "$OUT/prefill.log" 2>/dev/null || true

echo "=== recorded tasks ==="
ls -la "$OUT/tasks/" || true
echo "=== enqueue sub-phase (the new split) ==="
grep -E "ukv-admission enqueue sub" "$OUT/decode.log" | tail -8 || true
echo "=== aggregate phase lines ==="
grep -E "ukv-admission process" "$OUT/decode.log" | tail -8 || true
echo "=== d2h sub ==="
grep -E "ukv-admission d2h sub" "$OUT/decode.log" | tail -8 || true
echo "=== drain timing ==="
grep -E "ukv-admission drain" "$OUT/decode.log" | tail -8 || true
