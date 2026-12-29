#!/usr/bin/env bash
# Tier 2 + async upload, end to end at bs=32, with decode traces on both arms.
#
# Changes under test (both default ON, each with its own kill switch):
#   UNIFIED_KV_ADMISSION_GPU_GROUPING  the per-request page grouping runs on the
#       GPU and the worker copies back two CSRs, instead of pulling the full
#       [tokens, topk] page tensors and rebuilding the bitmap on the host
#       (removes group_set 41us + group_emit 50us, adds 5 kernel launches).
#   UNIFIED_KV_ADMISSION_ASYNC_UPLOAD  the enqueue path's index uploads stage
#       through persistent pinned buffers, removing 2 implicit
#       cudaStreamSynchronize per task (~18us).
#
# Why e2e is the only place this can be judged: the replay harness has an idle
# GPU and an otherwise idle machine, so it cannot reproduce either the GPU lag
# that absorbs host savings or the contention that punishes extra launches. It
# measured the GPU grouping as +64us on d2h; in production the 5 launches
# overlap with real work while the 91us of host CPU is genuinely gone. Opposite
# biases, so only the real workload settles it.
#
# Judgement: `kind=layer` drain trimmed_mean, FULL-WINDOW mean, PER RANK.
# Both arms carry identical with_stack profiling, so the absolute drain is
# inflated (~25-30ms) but the DIFFERENCE stays meaningful.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT="${OUT:-pd_dsv4_run/ab_tier2_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
echo "output dir: $OUT"

{
  md5sum .vllm/lib/python3.12/site-packages/unified_kv_lru.cpython-312-x86_64-linux-gnu.so
  md5sum .vllm/lib/python3.12/site-packages/unified_kv_peer_fetch.cpython-312-x86_64-linux-gnu.so
} | tee "$OUT/binaries.txt"

run_arm() {
  local name="$1"
  local grouping="$2"
  local async_upload="$3"
  local dir="$OUT/$name"
  mkdir -p "$dir/trace"
  echo "=== $name (GPU_GROUPING=$grouping ASYNC_UPLOAD=$async_upload) ==="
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
  UNIFIED_KV_ADMISSION_GPU_GROUPING="$grouping" \
  UNIFIED_KV_ADMISSION_ASYNC_UPLOAD="$async_upload" \
    bash pd_dsv4_run/bench_pd_ttft_tpot.sh > "$dir/bench.log" 2>&1 || rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "ARM $name FAILED (exit $rc); tail of $dir/bench.log:"
    tail -25 "$dir/bench.log" || true
    return "$rc"
  fi
  cp /tmp/bench_unified_decode.log "$dir/decode.log" 2>/dev/null || true
  sleep 60  # port 8100 is not released instantly
}

# base = both changes off (the 2026-09-01 baseline), new = both on. Alternated
# so machine drift cannot masquerade as an effect.
run_arm r1_base 0 0 || true
run_arm r1_new  1 1 || true
run_arm r2_base 0 0 || true
run_arm r2_new  1 1 || true

echo
echo "=== drain (kind=layer trimmed_mean, full-window mean, per rank) ==="
for arm in r1_base r1_new r2_base r2_new; do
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
    print(f"{arm:8s} MISSING"); raise SystemExit
if not per_rank:
    print(f"{arm:8s} no drain lines"); raise SystemExit
means = {k: sum(v)/len(v) for k, v in sorted(per_rank.items())}
overall = sum(means.values())/len(means)
detail = " ".join(f"{v:.1f}" for v in means.values())
print(f"{arm:8s} layer_tm={overall:7.1f}us  per_rank=[{detail}]  "
      f"windows>={min(len(v) for v in per_rank.values())}")
PY
done

echo
echo "=== steady-state phases (mean over the last 2/3 of windows) ==="
for arm in r1_base r1_new r2_base r2_new; do
  .vllm/bin/python - "$OUT/$arm/decode.log" "$arm" <<'PY'
import re, sys
path, arm = sys.argv[1], sys.argv[2]
rows = []
pat = re.compile(r"process: n=\d+ total_p50=([\d.]+).*d2h=([\d.]+) rows=([\d.]+) "
                 r"widen=([\d.]+) plan=([\d.]+) wait=(-?[\d.]+) enqueue=([\d.]+) "
                 r"commit=([\d.]+)")
try:
    for line in open(path, errors="ignore"):
        m = pat.search(line)
        if m and float(m.group(1)) < 5:  # drop warmup outliers
            rows.append([float(m.group(i)) for i in range(1, 9)])
except FileNotFoundError:
    print(f"{arm:8s} MISSING"); raise SystemExit
if not rows:
    print(f"{arm:8s} no phase lines"); raise SystemExit
rows = rows[len(rows)//3:]
names = ["total", "d2h", "rows", "widen", "plan", "wait", "enq", "commit"]
means = [sum(r[i] for r in rows)/len(rows)*1000 for i in range(8)]
body = "  ".join(f"{n}={v:.1f}" for n, v in zip(names, means))
print(f"{arm:8s} n={len(rows):3d}  {body}")
PY
  # group_set/group_emit are printed only by the HOST grouping, so their absence
  # is the positive proof that the device path was taken.
  if grep -q "d2h sub" "$OUT/$arm/decode.log" 2>/dev/null; then
    echo "         host grouping active (d2h sub present): $(grep -c 'd2h sub' "$OUT/$arm/decode.log") lines"
  else
    echo "         device grouping active (no d2h sub lines)"
  fi
done

echo
echo "=== traces ==="
for arm in r1_base r1_new r2_base r2_new; do
  echo "$arm: $(ls "$OUT/$arm/trace" 2>/dev/null | wc -l) file(s)"
done
