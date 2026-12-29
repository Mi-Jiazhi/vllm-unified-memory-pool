#!/usr/bin/env python3
"""Diagnostics only (m3opt 11-04). Usage: cross_stage.py RUN_DIR T0 T1 X0 X1  (t2_long_ctx.py: RUN_DIR)

RUN_DIR holds a/ (A-host dstep) and b/ (B-host dstep), as made by t3_report.sh;
T0 T1 X0 X1 come from RUN_DIR/window."""

import bisect
import collections
import glob
import json
import sys

run, t0, t1, x0, x1 = sys.argv[1], *map(float, sys.argv[2:6])


def load(path):
    rows = []
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("m") == "execute_model" and t0 <= r["t"] <= t1 and not x0 <= r["t"] <= x1:
            rows.append(r)
    return rows


a = load(sorted(glob.glob(f"{run}/a/rpc_*.jsonl"))[0])
b = load(sorted(glob.glob(f"{run}/b/rpc_*.jsonl"))[0])
b_start = [r["t"] for r in b]


def tag(r):
    stacks = r.get("stacks") or []
    if not stacks:
        return "no-sample"
    top = max(stacks, key=lambda x: x[0])[1]
    for key, label in (("retire", "own retire"), ("recv_object", "wait stage0 (recv)"),
                       ("irecv", "wait stage0 (recv)"), ("prepare_unified_kv_archives", "archives"),
                       ("_post_warm", "warm post"), ("get_finished", "get_finished"),
                       ("broadcast", "broadcast")):
        if key in top:
            return label
    return top.split(";")[-1][-50:]


longs = [r for r in a if r["seg"].get("retire.inputs", [0])[0] >= 0.12]
summary = collections.Counter()
b_long = collections.Counter()
for r in longs:
    # rpc "t" is the call start; the call spans call_s.
    s, e = r["t"], r["t"] + r["call_s"]
    i = max(0, bisect.bisect_left(b_start, s - 2) - 1)
    overl = []
    while i < len(b) and b[i]["t"] <= e:
        rb = b[i]
        if rb["t"] + rb["call_s"] >= s:
            overl.append(rb)
        i += 1
    if not overl:
        summary["no overlap"] += 1
        continue
    longest = max(overl, key=lambda x: x["call_s"])
    summary[f"stage1 longest overlapping call {'>=120ms' if longest['call_s'] >= 0.12 else '<120ms'}"] += 1
    if longest["call_s"] >= 0.12:
        b_long[tag(longest)] += 1
print(f"stage-0 long retires: {len(longs)}")
for k, v in summary.most_common():
    print(f"  {k}: {v}")
print("  stage-1 long call kind:", dict(b_long.most_common()))
