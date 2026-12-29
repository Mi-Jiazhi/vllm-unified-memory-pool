#!/usr/bin/env bash
# bs=32 decode profile for the fetch-landed admission ordering change.
#
# Records a bounded 8-step steady-state decode window with python stacks on
# the decode workers, plus TTFT/TPOT. Output lands under a timestamped
# directory whose path is echoed (and written to /tmp/ukv_bs32_out).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT="${OUT:-pd_dsv4_run/bench_bs32_fetchlanded_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT/trace"
echo "$OUT" > /tmp/ukv_bs32_out
echo "output dir: $OUT"

UKV_MODE=unified \
BENCH_NUM_REQUESTS="${BENCH_NUM_REQUESTS:-32}" \
BENCH_MAX_TOKENS="${BENCH_MAX_TOKENS:-128}" \
BENCH_PROFILE_DIR="$REPO_ROOT/$OUT/trace" \
BENCH_PROFILE_STEPS=8 \
BENCH_OUTPUT_FILE="$REPO_ROOT/$OUT/tpot.json" \
  bash pd_dsv4_run/bench_pd_ttft_tpot.sh
