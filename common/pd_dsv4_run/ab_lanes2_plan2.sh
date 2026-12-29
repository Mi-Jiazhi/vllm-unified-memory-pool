#!/usr/bin/env bash
# Two lanes over the two shipped staging partitions, plus a 2-thread plan pool.
#
# Cleaner than the 3-lane round: that one moved PARTITIONS 2 -> 3 together with
# WORKERS 1 -> 3, so lane count and arena partition count were confounded. Here
# both arms keep the shipped PARTITIONS=2 and only the lane count changes, so a
# difference is attributable to lanes alone.
#
# Baseline (all default ON as of 2026-09-02, no env needed): async H2D, device
# page grouping, parallel emit kernel, early inputs-ready edge.
#
# Under test, together:
#   UNIFIED_KV_ADMISSION_WORKERS=2      one lane per staging partition
#   UNIFIED_KV_ADMISSION_PLAN_THREADS=2 the per-request plan loop on 2 threads
#
# Two threads rather than four on purpose: at 4 the plan wall clock halved but
# ns_plan (summed CPU across pool slots) inflated 1.95x and rows/commit/wait all
# rose 30-130%, i.e. the pool was competing with the admission and main threads
# for L3 and memory bandwidth rather than helping. 2 threads is the least
# oversubscribed point that still has any parallelism.
#
# What to read, in order:
#  1. per-lane `n=` must be ~total/2, else PARTITIONS truncated the lanes.
#  2. `ns_plan` in the `plan sub` line is SUMMED CPU, not wall time. If it
#     inflates while the plan phase drops, the threads are contending, and any
#     wall-clock win is bought rather than earned.
#  3. drain trimmed_mean, full-window mean, per rank. Phase improvements have
#     repeatedly failed to convert here because `sync` reabsorbs them.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT="${OUT:-pd_dsv4_run/ab_lanes2_plan2_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
echo "output dir: $OUT"

{
  md5sum .vllm/lib/python3.12/site-packages/unified_kv_lru.cpython-312-x86_64-linux-gnu.so
  md5sum .vllm/lib/python3.12/site-packages/unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so
} | tee "$OUT/binaries.txt"

run_arm() {
  local name="$1"
  local lanes="$2"
  local plan_threads="$3"
  local dir="$OUT/$name"
  mkdir -p "$dir/trace"
  echo "=== $name (WORKERS=$lanes PARTITIONS=2 PLAN_THREADS=$plan_threads) ==="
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
  UNIFIED_KV_ADMISSION_WORKERS="$lanes" \
  UNIFIED_KV_STAGING_PARTITIONS=2 \
  UNIFIED_KV_ADMISSION_PLAN_THREADS="$plan_threads" \
    bash pd_dsv4_run/bench_pd_ttft_tpot.sh > "$dir/bench.log" 2>&1 || rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "ARM $name FAILED (exit $rc); tail of $dir/bench.log:"
    tail -25 "$dir/bench.log" || true
    return "$rc"
  fi
  cp /tmp/bench_unified_decode.log "$dir/decode.log" 2>/dev/null || true
  sleep 60  # port 8100 is not released instantly
}

run_arm r1_base 1 1 || true
run_arm r1_new  2 2 || true
run_arm r2_base 1 1 || true
run_arm r2_new  2 2 || true

echo
echo "=== drain (kind=layer trimmed_mean, full-window mean, per rank) ==="
for arm in r1_base r1_new r2_base r2_new; do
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
echo "=== phases, lane split, and plan-pool CPU total ==="
for arm in r1_base r1_new r2_base r2_new; do
  .vllm/bin/python - "$OUT/$arm/decode.log" "$arm" <<'PY'
import re, sys, statistics
path, arm = sys.argv[1], sys.argv[2]
rows, lanes_seen, ns, ns_plan = [], set(), [], []
pat = re.compile(r"process: n=(\d+) total_p50=([\d.]+).*d2h=([\d.]+) rows=([\d.]+) "
                 r"widen=([\d.]+) plan=([\d.]+) wait=(-?[\d.]+) enqueue=([\d.]+) "
                 r"commit=([\d.]+).*early=(\d+)/(\d+) lanes=(\d+)")
sub = re.compile(r"plan sub: n=\d+ lock=([\d.]+)ms sync_row=([\d.]+)ms "
                 r"touch=([\d.]+)ms plan=([\d.]+)ms")
try:
    for line in open(path, errors="ignore"):
        m = pat.search(line)
        if m and float(m.group(2)) < 5:
            rows.append([float(m.group(i)) for i in range(2, 10)])
            lanes_seen.add(int(m.group(12)))
            ns.append((int(m.group(1)), int(m.group(10)), int(m.group(11))))
        s = sub.search(line)
        if s:
            ns_plan.append(tuple(float(s.group(i))*1000 for i in range(1, 5)))
except FileNotFoundError:
    print(f"{arm:8s} MISSING"); raise SystemExit
if not rows:
    print(f"{arm:8s} no phase lines"); raise SystemExit
rows = rows[len(rows)//3:]
names = ["total", "d2h", "rows", "widen", "plan", "wait", "enq", "commit"]
means = [statistics.mean(r[i] for r in rows)*1000 for i in range(8)]
print(f"{arm:8s} " + "  ".join(f"{n}={v:.1f}" for n, v in zip(names, means)))
line = (f"         lanes={sorted(lanes_seen)}  max_n={max(x[0] for x in ns)}  "
        f"early={ns[-1][1]}/{ns[-1][2]}")
if ns_plan:
    p = ns_plan[len(ns_plan)//3:]
    line += (f"  |  plan_sub: sync_row={statistics.mean(x[1] for x in p):.1f} "
             f"touch={statistics.mean(x[2] for x in p):.1f} "
             f"ns_plan={statistics.mean(x[3] for x in p):.1f}us (summed CPU)")
print(line)
PY
done

echo
echo "Reminders: per-lane max_n should be ~total/lanes; ns_plan inflating means"
echo "the plan pool is contending, not helping."
echo "=== traces ==="
for arm in r1_base r1_new r2_base r2_new; do
  echo "$arm: $(ls "$OUT/$arm/trace" 2>/dev/null | wc -l) file(s)"
done
