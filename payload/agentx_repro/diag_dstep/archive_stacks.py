#!/usr/bin/env python3
"""Diagnostics only: where model-thread host segments spend their time.

Usage: archive_stacks.py RUN_DIR [T0 T1 X0 X1]

RUN_DIR holds a/ and b/ dstep rpc files (see t3_report.sh); the window
defaults to RUN_DIR/window. Per stage: for conn.prepare_unified_kv_archives,
conn.get_finished, conn.start_load_kv and the warm READ posts, the per-call
distribution (calls, ms/step, p50/p99/max, calls >= 20 ms and their total),
then for the archive segments the sampled stacks of calls >= 20 ms, grouped by
the three frames under the segment's function.
"""

import collections
import glob
import json
import os
import sys

SEGMENTS = ("conn.prepare_unified_kv_archives", "conn.get_finished", "conn.start_load_kv",
            "warm.first_post", "warm.piece_post")
STACK_KEYS = {"conn.prepare_unified_kv_archives": "prepare_unified_kv_archives",
              "conn.get_finished": "get_finished"}


def main() -> None:
    run = sys.argv[1]
    if len(sys.argv) > 5:
        t0, t1, x0, x1 = map(float, sys.argv[2:6])
    else:
        t0, t1, x0, x1 = map(float, open(os.path.join(run, "window")).read().split())
    for side in ("a", "b"):
        path = sorted(glob.glob(os.path.join(run, side, "rpc_*.jsonl")))[0]
        values = collections.defaultdict(list)
        stacks = {seg: collections.Counter() for seg in STACK_KEYS}
        steps = 0
        for line in open(path):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("m") != "execute_model" or not t0 <= rec["t"] <= t1 or x0 <= rec["t"] <= x1:
                continue
            steps += 1
            for seg in SEGMENTS:
                v = rec["seg"].get(seg, [0, 0])[0]
                if v > 0:
                    values[seg].append(v * 1e3)
            for seg, key in STACK_KEYS.items():
                if rec["seg"].get(seg, [0])[0] < 0.02:
                    continue
                for count, stack in rec.get("stacks", ()):
                    if key not in stack:
                        continue
                    frames = stack.split(";")
                    i = max(k for k, f in enumerate(frames) if key in f)
                    tail = [f.split("/")[-1] for f in frames[i + 1:]
                            if not f.split("/")[-1].startswith(("threading.py", "_contextlib.py"))]
                    stacks[seg][" > ".join(tail[:3]) or "(self)"] += count
        print(f"== stage {side}: steps {steps}")
        for seg, v in values.items():
            v.sort()
            big = [x for x in v if x >= 20]
            print(f"  {seg:36s} calls {len(v):6d}  ms/step {sum(v) / steps:6.3f}  p50 {v[len(v) // 2]:6.2f}"
                  f"  p99 {v[int(.99 * len(v))]:7.1f}  max {v[-1]:7.1f}  >=20ms {len(big):4d}"
                  f" (sum {sum(big) / 1e3:.1f} s)")
        for seg, counter in stacks.items():
            total = sum(counter.values()) or 1
            print(f"  stacks of {seg} calls >= 20 ms ({total} samples)")
            for k, c in counter.most_common(7):
                print(f"    {c / total:5.1%}  {k[:170]}")


if __name__ == "__main__":
    main()
