#!/usr/bin/env python3
"""Diagnostics only (m3opt 11-04). Usage: retire_long.py RUN_DIR T0 T1 X0 X1  (t2_long_ctx.py: RUN_DIR)

RUN_DIR holds a/ (A-host dstep) and b/ (B-host dstep), as made by t3_report.sh;
T0 T1 X0 X1 come from RUN_DIR/window."""

import collections
import glob
import json
import os
import sys

run, t0, t1, x0, x1 = sys.argv[1], *map(float, sys.argv[2:6])
for side in ("a", "b"):
    path = sorted(glob.glob(os.path.join(run, side, "rpc_*.jsonl")))[0]
    rows = []
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("m") == "execute_model" and t0 <= r["t"] <= t1 and not x0 <= r["t"] <= x1:
            rows.append(r)
    long_rows = [r for r in rows if r.get("call_s", 0) >= 0.12]
    print(f"== stage {side}: execute_model {len(rows)}, long {len(long_rows)}")
    seg_long = collections.Counter()
    for r in long_rows:
        for k, (v, _) in r["seg"].items():
            seg_long[k] += v
    print("   mean seg ms in long calls:",
          {k: round(v / max(len(long_rows), 1) * 1e3, 1) for k, v in seg_long.most_common(8)})
    leaves = collections.Counter()
    chains = collections.Counter()
    for r in long_rows:
        for count, stack in r.get("stacks", ()):
            frames = [f for f in stack.split(";") if "vllm/" in f]
            if not frames:
                continue
            leaves[frames[-1]] += count
            chains[" > ".join(f.split("/")[-1] for f in frames[-5:])] += count
    total = sum(leaves.values()) or 1
    print("   innermost vllm frames:")
    for f, c in leaves.most_common(8):
        print(f"     {c / total:5.1%}  {f}")
    print("   chains (last 5 vllm frames):")
    for f, c in chains.most_common(6):
        print(f"     {c / total:5.1%}  {f}")
    # Distribution of long-call duration and retire.inputs share.
    durs = sorted(r["call_s"] for r in long_rows)
    if durs:
        print("   long call ms p50/p90/max:", round(durs[len(durs) // 2] * 1e3),
              round(durs[int(len(durs) * 0.9)] * 1e3), round(durs[-1] * 1e3))
    ri = sorted(r["seg"].get("retire.inputs", [0])[0] for r in long_rows)
    if ri:
        print("   retire.inputs in long calls ms p50/p90/max:", round(ri[len(ri) // 2] * 1e3),
              round(ri[int(len(ri) * 0.9)] * 1e3), round(ri[-1] * 1e3))
