#!/usr/bin/env bash
# Does parallelising admit_plan survive end-to-end at bs=32?
#
# The replay harness (no model, so no GPU lag) measures plan 290.8 -> 114.4us
# with 4 threads, arms fully separated. That is a real 2.5x on host CPU. The
# open question is whether it converts, because the phase that follows plan is
# `sync` -- waiting for the GPU -- and two earlier host-side savings (109us and
# 42us) were entirely reabsorbed there, ending up as a 57% WORSE drain.
#
# This also records a decode trace per arm so the timeline can be read against
# the phase numbers (the trace is the only view that shows whether the worker
# simply arrives at its wait earlier).
#
# NOTE on the trace vs the judgement: with_stack profiling inflates the drain
# (~25-30ms) and the export stalls the run, so these absolute drain numbers are
# NOT comparable to a non-profiled run. Both arms carry the identical
# instrumentation, so the DIFFERENCE between them remains meaningful -- that is
# the "compare at equal instrumentation" rule. The 8-step window is also tiny
# next to the run, so most drain windows are unprofiled anyway.
#
# Judgement: `kind=layer` drain trimmed_mean, FULL-WINDOW mean, PER RANK.
# Secondary, and the reason `plan sub` is grepped below: ns_plan accumulates
# CPU time across pool slots, so it is a work total, not wall time. If threads
# are contending rather than helping, that total INFLATES even while the
# wall-clock plan phase drops -- the signature that separates a real speedup
# from a false one.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT="${OUT:-pd_dsv4_run/ab_plan_threads_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
echo "output dir: $OUT"

# One binary for both arms; the thread count is read from the environment.
md5sum .vllm/lib/python3.12/site-packages/unified_kv_lru.cpython-312-x86_64-linux-gnu.so \
  | tee "$OUT/binary.txt"

run_arm() {
  local name="$1"
  local threads="$2"
  local dir="$OUT/$name"
  mkdir -p "$dir/trace"
  echo "=== $name (PLAN_THREADS=$threads) ==="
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
  UNIFIED_KV_ADMISSION_PLAN_THREADS="$threads" \
    bash pd_dsv4_run/bench_pd_ttft_tpot.sh > "$dir/bench.log" 2>&1 || rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "ARM $name FAILED (exit $rc); tail of $dir/bench.log:"
    tail -20 "$dir/bench.log" || true
    return "$rc"
  fi
  cp /tmp/bench_unified_decode.log "$dir/decode.log" 2>/dev/null || true
  sleep 60  # port 8100 is not released instantly
}

# Alternate, so machine drift cannot masquerade as an effect.
run_arm r1_t1 1 || true
run_arm r1_t4 4 || true
run_arm r2_t1 1 || true
run_arm r2_t4 4 || true

echo
echo "=== drain (kind=layer trimmed_mean, full-window mean, per rank) ==="
for arm in r1_t1 r1_t4 r2_t1 r2_t4; do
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
    print(f"{arm:7s} MISSING"); raise SystemExit
if not per_rank:
    print(f"{arm:7s} no drain lines"); raise SystemExit
means = {k: sum(v)/len(v) for k, v in sorted(per_rank.items())}
overall = sum(means.values())/len(means)
detail = " ".join(f"{v:.1f}" for v in means.values())
n = min(len(v) for v in per_rank.values())
print(f"{arm:7s} layer_tm={overall:7.1f}us  per_rank=[{detail}]  windows>={n}")
PY
done

echo
echo "=== phases (last window per arm) ==="
for arm in r1_t1 r1_t4 r2_t1 r2_t4; do
  echo "--- $arm"
  grep -hE "ukv-admission process" "$OUT/$arm/decode.log" 2>/dev/null | tail -1 || true
  # ns_plan is summed CPU across slots: inflation here means contention.
  grep -hE "ukv-admission plan sub" "$OUT/$arm/decode.log" 2>/dev/null | tail -1 || true
done

echo
echo "=== traces ==="
for arm in r1_t1 r1_t4 r2_t1 r2_t4; do
  echo "$arm: $(ls "$OUT/$arm/trace" 2>/dev/null | wc -l) file(s)"
done
