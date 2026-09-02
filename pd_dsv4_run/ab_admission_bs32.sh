#!/usr/bin/env bash
# A/B the admission changes on steady-state decode throughput at bs=32.
#
# Why not TTFT/TPOT from bench_pd_ttft_tpot.sh: that bench's TPOT is a
# per-request per-token average over the request's whole life, so it moves with
# how many requests happen to be running concurrently (mean_running was 2.4-2.9
# across runs whose wall time differed by 2%). Steady-window tok/s holds
# concurrency fixed and measures the generation rate directly, which is what an
# admission-thread change can actually move.
#
# MODE=A runs with the change under test; MODE=B sets the kill switch given in
# KILL_SWITCH. Both hit the same server session per invocation, so compare two
# invocations rather than trusting one.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT="${OUT:-pd_dsv4_run/ab_admission_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
echo "$OUT" > /tmp/ukv_ab_out
echo "output dir: $OUT"

UNIFIED_KV_PD_THROUGHPUT=1 \
UNIFIED_KV_PD_BATCH_SIZES="${UNIFIED_KV_PD_BATCH_SIZES:-32}" \
UNIFIED_KV_PD_DECODE_LOG="$REPO_ROOT/$OUT/decode.log" \
UNIFIED_KV_PD_PREFILL_LOG="$REPO_ROOT/$OUT/prefill.log" \
UNIFIED_KV_PD_PROXY_LOG="$REPO_ROOT/$OUT/proxy.log" \
UNIFIED_KV_ADMISSION_TRACE=1 \
 UNIFIED_KV_ADMISSION_DRAIN_TIMING=1 \
 UNIFIED_KV_REPLAY_TIMING=1 \
  bash pd_dsv4_run/run_unified_kv_pd_longbench.sh 2>&1 | tee "$OUT/bench.log"

echo "=== admission phases ==="
grep -E "ukv-admission process" "$OUT/decode.log" | tail -3 || true
echo "=== drain wait (primary metric: mean over thousands of steps, so it does"
echo "    not move with the prompt-length sampling that makes tok/s noisy) ==="
grep -E "ukv-admission drain" "$OUT/decode.log" | tail -4 || true
echo "=== main-thread replay cost ==="
grep -E "ukv-replay main-thread" "$OUT/decode.log" | tail -3 || true
echo "=== replay GIL split ==="
grep -E "ukv-replay batch" "$OUT/decode.log" | tail -3 || true
echo "=== steady throughput ==="
grep -E "decode_steady_tps|max_running|decode_window" "$OUT/bench.log" | tail -6 || true
