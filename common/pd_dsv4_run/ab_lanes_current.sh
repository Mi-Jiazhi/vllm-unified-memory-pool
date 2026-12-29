#!/usr/bin/env bash
# One admission lane per staging partition, on top of the 2026-09-02 defaults.
#
# Baseline for this run (all now default ON, no env needed):
#   - async H2D for the index uploads      (enqueue 143 -> 104us)
#   - device-side page grouping (Tier 2)   (host grouping 80us -> 4.9us on GPU)
#   - parallel emit kernel                 (98.4 -> 3.5us per launch)
#   - EARLY_INPUTS_READY                   (edge recorded after detect, not
#                                           behind the 4 publish kernels)
#
# Under test: UNIFIED_KV_ADMISSION_WORKERS=N with UNIFIED_KV_STAGING_PARTITIONS=N.
# BOTH must be set. Partitions default to 2 (staging_registry.py:430), so
# setting WORKERS alone leaves `partition % lanes` producing only {0,1} and lane
# 2 idles -- an earlier round measured "no effect" that way. Verify from the
# per-lane `n=` in the phase line: with 3 lanes each should report ~total/3.
#
# Why lanes are the one thing that has ever converted: every host-side saving so
# far was reabsorbed by `sync` (the worker reaches its GPU wait earlier and waits
# longer). Lanes do not shorten the host path at all -- they overlap one lane's
# GPU wait with another lane's work, which is the only way to use time that is
# pure idle. The signature of it WORKING is per-task latency going UP while the
# CPU phases go DOWN; if plan/commit go UP instead, lanes are contending.
#
# Judgement: `kind=layer` drain trimmed_mean, FULL-WINDOW mean, PER RANK.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

LANES="${LANES:-3}"
OUT="${OUT:-pd_dsv4_run/ab_lanes_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
echo "output dir: $OUT   lanes=$LANES"

{
  md5sum .vllm/lib/python3.12/site-packages/unified_kv_lru.cpython-312-x86_64-linux-gnu.so
  md5sum .vllm/lib/python3.12/site-packages/unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so
} | tee "$OUT/binaries.txt"

run_arm() {
  local name="$1"
  local lanes="$2"
  local partitions="$3"
  local dir="$OUT/$name"
  mkdir -p "$dir/trace"
  echo "=== $name (WORKERS=$lanes PARTITIONS=$partitions) ==="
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
  UNIFIED_KV_STAGING_PARTITIONS="$partitions" \
    bash pd_dsv4_run/bench_pd_ttft_tpot.sh > "$dir/bench.log" 2>&1 || rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "ARM $name FAILED (exit $rc); tail of $dir/bench.log:"
    tail -25 "$dir/bench.log" || true
    return "$rc"
  fi
  cp /tmp/bench_unified_decode.log "$dir/decode.log" 2>/dev/null || true
  sleep 60  # port 8100 is not released instantly
}

# base keeps the shipped partition count (2) with a single lane; lanes matches
# lanes to partitions. Alternated so machine drift cannot look like an effect.
run_arm r1_base 1 2          || true
run_arm r1_lanes "$LANES" "$LANES" || true
run_arm r2_base 1 2          || true
run_arm r2_lanes "$LANES" "$LANES" || true

echo
echo "=== drain (kind=layer trimmed_mean, full-window mean, per rank) ==="
for arm in r1_base r1_lanes r2_base r2_lanes; do
  .vllm/bin/python - "$OUT/$arm/decode.log" "$arm" <<'PY'
import re, sys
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
    print(f"{arm:9s} MISSING"); raise SystemExit
if not per_rank:
    print(f"{arm:9s} no drain lines"); raise SystemExit
means = {k: sum(v)/len(v) for k, v in sorted(per_rank.items())}
overall = sum(means.values())/len(means)
detail = " ".join(f"{v:.1f}" for v in means.values())
print(f"{arm:9s} layer_tm={overall:7.1f}us  per_rank=[{detail}]  "
      f"windows>={min(len(v) for v in per_rank.values())}")
PY
done

echo
echo "=== phases + lane sanity (per-lane n should be ~total/lanes) ==="
for arm in r1_base r1_lanes r2_base r2_lanes; do
  .vllm/bin/python - "$OUT/$arm/decode.log" "$arm" <<'PY'
import re, sys, statistics
path, arm = sys.argv[1], sys.argv[2]
rows, lanes_seen, ns = [], set(), []
pat = re.compile(r"process: n=(\d+) total_p50=([\d.]+).*d2h=([\d.]+) rows=([\d.]+) "
                 r"widen=([\d.]+) plan=([\d.]+) wait=(-?[\d.]+) enqueue=([\d.]+) "
                 r"commit=([\d.]+).*early=(\d+)/(\d+) lanes=(\d+)")
try:
    for line in open(path, errors="ignore"):
        m = pat.search(line)
        if m and float(m.group(2)) < 5:
            rows.append([float(m.group(i)) for i in range(2, 10)])
            lanes_seen.add(int(m.group(12)))
            ns.append((int(m.group(1)), int(m.group(10)), int(m.group(11))))
except FileNotFoundError:
    print(f"{arm:9s} MISSING"); raise SystemExit
if not rows:
    print(f"{arm:9s} no phase lines"); raise SystemExit
rows = rows[len(rows)//3:]
names = ["total", "d2h", "rows", "widen", "plan", "wait", "enq", "commit"]
means = [statistics.mean(r[i] for r in rows)*1000 for i in range(8)]
print(f"{arm:9s} " + "  ".join(f"{n}={v:.1f}" for n, v in zip(names, means)))
claimed, total = ns[-1][1], ns[-1][2]
print(f"          lanes={sorted(lanes_seen)}  max n per window={max(x[0] for x in ns)}  "
      f"early_claimed={claimed}/{total}")
PY
done

echo
echo "NOTE: early_claimed must be > 0, or EARLY_INPUTS_READY never took effect."
echo "=== traces ==="
for arm in r1_base r1_lanes r2_base r2_lanes; do
  echo "$arm: $(ls "$OUT/$arm/trace" 2>/dev/null | wc -l) file(s)"
done
