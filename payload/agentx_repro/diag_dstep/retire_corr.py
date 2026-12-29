#!/usr/bin/env python3
"""Diagnostics only (m3opt 11-04). Usage: retire_corr.py RUN_DIR T0 T1 X0 X1  (t2_long_ctx.py: RUN_DIR)

RUN_DIR holds a/ (A-host dstep) and b/ (B-host dstep), as made by t3_report.sh;
T0 T1 X0 X1 come from RUN_DIR/window."""

import bisect
import glob
import json
import statistics
import sys

run, t0, t1, x0, x1 = sys.argv[1], *map(float, sys.argv[2:6])


def load(path):
    rows = []
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if t0 <= r["t"] <= t1 and not x0 <= r["t"] <= x1:
            rows.append(r)
    return rows


loop = [r for r in load(max(glob.glob(f"{run}/a/loop_*.jsonl"), key=lambda p: sum(1 for _ in open(p))))
        if r.get("tok")]
times = [r["t"] for r in loop]
joins = [loop[i]["t"] for i in range(1, len(loop)) if loop[i]["run"] > loop[i - 1]["run"]]
w0 = [r for r in load(sorted(glob.glob(f"{run}/a/rpc_*.jsonl"))[0]) if r.get("m") == "execute_model"]


def since_join(t):
    i = bisect.bisect_right(joins, t) - 1
    return t - joins[i] if i >= 0 else float("inf")


def steps_since_join(t):
    j = since_join(t)
    if j == float("inf"):
        return 10**9
    return bisect.bisect_right(times, t) - bisect.bisect_right(times, t - j)


def retire(r):
    return r["seg"].get("retire.inputs", [0])[0]


longs = [r for r in w0 if retire(r) >= 0.12]
normal = [r for r in w0 if retire(r) < 0.12]
print(f"admissions (run count increments) in window: {len(joins)}; steps {len(loop)}")
print(f"long retire (>=120 ms) calls: {len(longs)}")
for label, rows in (("long", longs), ("all", w0)):
    s = sorted(steps_since_join(r["t"]) for r in rows)
    print(f"  {label}: steps since last admission p25/p50/p75 = {s[len(s)//4]}/{s[len(s)//2]}/{s[3*len(s)//4]}")
for k in (1, 3, 5, 10, 20, 50):
    a = sum(steps_since_join(r["t"]) <= k for r in longs) / max(len(longs), 1)
    b = sum(steps_since_join(r["t"]) <= k for r in w0) / len(w0)
    print(f"  within {k:2d} steps of an admission: long {a:5.1%}  vs all steps {b:5.1%}")
# Batch size at long retires vs overall.
def batch_at(t):
    i = max(0, bisect.bisect_right(times, t) - 1)
    return loop[i]["nreq"]
print("  batch at long retire mean", round(statistics.fmean(batch_at(r["t"]) for r in longs), 1),
      "overall", round(statistics.fmean(r["nreq"] for r in loop), 1))
# Clustering: gaps between consecutive long retires.
lt = sorted(r["t"] for r in longs)
gaps = [b - a for a, b in zip(lt, lt[1:])]
if gaps:
    gs = sorted(gaps)
    print("  gap between long retires s p25/p50/p75:", round(gs[len(gs)//4], 2), round(gs[len(gs)//2], 2),
          round(gs[3*len(gs)//4], 2))
