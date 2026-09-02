#!/usr/bin/env bash
# Park versus spin for the grouping's completion wait.
#
# UNIFIED_KV_ADMISSION_SYNC_MODE=spin drops cudaEventBlockingSync from the two
# events the grouping waits on, so cudaEventSynchronize busy-polls instead of
# parking the thread on a driver semaphore.
#
# Why now: the trace showed cudaEventSynchronize returning a median 54us (p90
# 117us) AFTER the last copy had landed on the device -- that is scheduler
# wakeup latency, not device time. Parking was the right call when the wait
# covered a 128KB D2H, but the device grouping cut it to ~15KB of CSR (4.9us of
# device time), so the spin window a core would burn is now tiny while the
# wakeup is not.
#
# The cost of spinning does NOT show up in the worker's own phases -- it shows
# up as main-thread slowdown, because the spin burns a core and contends for
# memory bandwidth and driver locks. So this A/B has to be judged on the drain
# (a main-thread quantity), and `d2h` alone would flatter the spin arm. Both are
# reported below for exactly that reason.
#
# Judgement: `kind=layer` drain trimmed_mean, FULL-WINDOW mean, PER RANK.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT="${OUT:-pd_dsv4_run/ab_syncmode_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
echo "output dir: $OUT"

md5sum .vllm/lib/python3.12/site-packages/unified_kv_lru.cpython-312-x86_64-linux-gnu.so \
  | tee "$OUT/binary.txt"

run_arm() {
  local name="$1"
  local mode="$2"
  local dir="$OUT/$name"
  mkdir -p "$dir/trace"
  echo "=== $name (SYNC_MODE=$mode) ==="
  local rc=0
  UKV_MODE=unified \
  BENCH_NUM_REQUESTS="${BENCH_NUM_REQUESTS:-32}" \
  BENCH_MAX_TOKENS="${BENCH_MAX_TOKENS:-128}" \
  BENCH_OUTPUT_FILE="$REPO_ROOT/$dir/tpot.json" \
  BENCH_PROFILE_DIR="$REPO_ROOT/$dir/trace" \
  BENCH_PROFILE_STEPS=8 \
  BENCH_PROFILE_WITH_STACK=1 \
  UNIFIED_KV_ADMISSION_TRACE=1 \
  UNIFIED_KV_ADMISSION_DRAIN_TIMING=1 \
  UNIFIED_KV_ADMISSION_SYNC_MODE="$mode" \
    bash pd_dsv4_run/bench_pd_ttft_tpot.sh > "$dir/bench.log" 2>&1 || rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "ARM $name FAILED (exit $rc); tail of $dir/bench.log:"
    tail -25 "$dir/bench.log" || true
    return "$rc"
  fi
  cp /tmp/bench_unified_decode.log "$dir/decode.log" 2>/dev/null || true
  sleep 60  # port 8100 is not released instantly
}

run_arm r1_park park || true
run_arm r1_spin spin || true
run_arm r2_park park || true
run_arm r2_spin spin || true

echo
echo "=== drain (kind=layer trimmed_mean, full-window mean, per rank) ==="
echo "    this is the main-thread view, i.e. where a spin's cost would appear"
for arm in r1_park r1_spin r2_park r2_spin; do
  .vllm/bin/python - "$OUT/$arm/decode.log" "$arm" <<'PY'
import re, sys, statistics
from collections import defaultdict
path, arm = sys.argv[1], sys.argv[2]
per_rank = defaultdict(list)
pat = re.compile(r"pid=(\d+)\).*kind=layer .*trimmed_mean=([\d.]+)us")
try:
    for line in open(path, errors="ignore"):
        m = pat.search(line)
        if m:
            per_rank[m.group(1)].append(float(m.group(2)))
except FileNotFoundError:
    print(f"{arm:8s} MISSING"); raise SystemExit
if not per_rank:
    print(f"{arm:8s} no drain lines"); raise SystemExit
means = {k: statistics.mean(v) for k, v in sorted(per_rank.items())}
detail = " ".join(f"{v:.1f}" for v in means.values())
print(f"{arm:8s} layer_tm={statistics.mean(means.values()):7.1f}us  "
      f"per_rank=[{detail}]  windows>={min(len(v) for v in per_rank.values())}")
PY
done

echo
echo "=== worker phases (d2h should drop in the spin arm; that alone is NOT the verdict) ==="
for arm in r1_park r1_spin r2_park r2_spin; do
  .vllm/bin/python - "$OUT/$arm/decode.log" "$arm" <<'PY'
import re, sys, statistics
path, arm = sys.argv[1], sys.argv[2]
rows = []
pat = re.compile(r"process: n=\d+ total_p50=([\d.]+).*d2h=([\d.]+) rows=([\d.]+) "
                 r"widen=([\d.]+) plan=([\d.]+) wait=(-?[\d.]+) enqueue=([\d.]+) "
                 r"commit=([\d.]+)")
try:
    for line in open(path, errors="ignore"):
        m = pat.search(line)
        if m and float(m.group(1)) < 5:
            rows.append([float(m.group(i)) for i in range(1, 9)])
except FileNotFoundError:
    print(f"{arm:8s} MISSING"); raise SystemExit
if not rows:
    print(f"{arm:8s} no phase lines"); raise SystemExit
rows = rows[len(rows)//3:]
names = ["total", "d2h", "rows", "widen", "plan", "wait", "enq", "commit"]
means = [statistics.mean(r[i] for r in rows)*1000 for i in range(8)]
print(f"{arm:8s} n={len(rows):3d}  " +
      "  ".join(f"{n}={v:.1f}" for n, v in zip(names, means)))
PY
done

echo
echo "=== traces ==="
for arm in r1_park r1_spin r2_park r2_spin; do
  echo "$arm: $(ls "$OUT/$arm/trace" 2>/dev/null | wc -l) file(s)"
done
