#!/usr/bin/env python3
"""Diagnostics only (m3opt 11-04). Usage: t2_long_ctx.py RUN_DIR T0 T1 X0 X1  (t2_long_ctx.py: RUN_DIR)

RUN_DIR holds a/ (A-host dstep) and b/ (B-host dstep), as made by t3_report.sh;
T0 T1 X0 X1 come from RUN_DIR/window."""

import bisect
import glob
import json
import sys

run = sys.argv[1]


def load(path, method=None):
    rows = []
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if method is None or r.get("m") == method:
            rows.append(r)
    return rows


a = load(sorted(glob.glob(f"{run}/a/rpc_*.jsonl"))[0], "execute_model")
b = load(sorted(glob.glob(f"{run}/b/rpc_*.jsonl"))[0], "execute_model")
loop = [r for r in load(max(glob.glob(f"{run}/a/loop_*.jsonl"), key=lambda p: sum(1 for _ in open(p))))
        if r.get("tok")]
lt = [r["t"] for r in loop]
bt = [r["t"] for r in b]
longs = [r for r in a if r.get("call_s", 0) >= 0.07 and r.get("tok")]
print(f"long stage-0 calls (>=70 ms): {len(longs)}")
for r in longs[:12]:
    t = r["t"]
    i = bisect.bisect_left(lt, t)
    near = loop[max(0, i - 3): i + 1]
    sched = [(round(x["t"] - t, 3), round(x["seg"].get("sched", [0])[0] * 1e3), x["nreq"], x["run"])
             for x in near]
    j = bisect.bisect_left(bt, t - 0.3)
    overl = [x for x in b[j:j + 12] if x["t"] <= t + r["call_s"] and x["t"] + x["call_s"] >= t]
    bdesc = [(round(x["t"] - t, 3), round(x["call_s"] * 1e3), x.get("gpu_ms"),
              sorted(((k, round(v[0] * 1e3)) for k, v in x["seg"].items() if v[0] > 0.005),
                     key=lambda kv: -kv[1])[:3]) for x in overl]
    segs = sorted(((k, round(v[0] * 1e3)) for k, v in r["seg"].items() if v[0] > 0.005), key=lambda kv: -kv[1])[:4]
    print(f"- t={t:.3f} call={r['call_s'] * 1e3:.0f}ms idle={r.get('idle_s', 0) * 1e3:.0f}ms "
          f"gpu={r.get('gpu_ms')} segs={segs}")
    print(f"    sched (dt, sched_ms, nreq, run): {sched}")
    print(f"    stage1 overlapping (dt, call_ms, gpu_ms, segs): {bdesc}")
