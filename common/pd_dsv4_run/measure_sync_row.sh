#!/usr/bin/env bash
# What does sync_row actually cost in production, and why?
#
# The replay harness said the snapshot fast path hits 100% of the time, but that
# harness drives ONE layer, so it cannot show whether layers interfere. Two
# competing readings of the 82us/layer:
#   a) the fast path hits, and the cost is the comparison itself (~750 int64
#      compares per request per layer) -- then the fix is a cheaper staleness
#      check, or hoisting the sync out of the per-layer path;
#   b) the fast path misses in production because something dirties the row
#      between layers -- then the 82us is a real rebuild and the fix is
#      different entirely.
#
# Reads two lines added on 2026-09-02:
#   `sync_row fast path`  hit% plus which condition failed (no_snapshot /
#                         row_changed / geometry)
#   `plan_locked ... miss= resident_miss=`  how often a miss page is already
#                         resident, which is the one branch coupling the miss
#                         set to the victim ordering
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT="${OUT:-pd_dsv4_run/measure_sync_row_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
echo "output dir: $OUT"
md5sum .vllm/lib/python3.12/site-packages/unified_kv_lru.cpython-312-x86_64-linux-gnu.so \
  | tee "$OUT/binary.txt"

UKV_MODE=unified \
BENCH_NUM_REQUESTS="${BENCH_NUM_REQUESTS:-32}" \
BENCH_MAX_TOKENS="${BENCH_MAX_TOKENS:-128}" \
BENCH_OUTPUT_FILE="$REPO_ROOT/$OUT/tpot.json" \
UNIFIED_KV_ADMISSION_TRACE=1 \
UNIFIED_KV_ADMISSION_DRAIN_TIMING=1 \
  bash pd_dsv4_run/bench_pd_ttft_tpot.sh > "$OUT/bench.log" 2>&1

cp /tmp/bench_unified_decode.log "$OUT/decode.log" 2>/dev/null || true

echo
echo "=== sync_row fast path (steady state) ==="
grep -hE "sync_row fast path" "$OUT/decode.log" | tail -8 || echo "(none)"

echo
echo "=== plan internals: miss vs resident_miss ==="
grep -hE "plan_locked" "$OUT/decode.log" | tail -4 || echo "(none)"

echo
echo "=== plan sub (sync_row / touch / plan_state split) ==="
grep -hE "plan sub" "$OUT/decode.log" | tail -4 || echo "(none)"

echo
echo "=== aggregate ==="
grep -hE "ukv-admission process" "$OUT/decode.log" | tail -2 || echo "(none)"

echo
echo "=== aggregated fast-path verdict ==="
.vllm/bin/python - "$OUT/decode.log" <<'PY'
import re, sys
hits = no_snap = row_diff = geom = 0
for line in open(sys.argv[1], errors="ignore"):
    m = re.search(r"sync_row fast path: n=(\d+) hit=([\d.]+)% \| no_snapshot=(\d+) "
                  r"row_changed=(\d+) geometry=(\d+)", line)
    if m:
        n = int(m.group(1))
        ns, rc, g = int(m.group(3)), int(m.group(4)), int(m.group(5))
        hits += n - ns - rc - g
        no_snap += ns; row_diff += rc; geom += g
total = hits + no_snap + row_diff + geom
if not total:
    print("no fast-path lines -- is UNIFIED_KV_ADMISSION_TRACE set?")
else:
    print(f"calls={total}  hit={100*hits/total:.1f}%  "
          f"no_snapshot={100*no_snap/total:.1f}%  "
          f"row_changed={100*row_diff/total:.1f}%  "
          f"geometry={100*geom/total:.1f}%")
    if hits/total > 0.9:
        print("=> reading (a): the fast path works; the 82us is the CHECK, not a")
        print("   rebuild. Layers do not dirty each other's rows.")
    else:
        print("=> reading (b): the fast path misses; the 82us is real rebuild work.")
        print("   Whatever dirties the row has to be found before optimizing.")
PY
