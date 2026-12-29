#!/usr/bin/env python3
"""Usage: final_chunks.py NAME=RUN_DIR [...]: size of P's final prefill chunk per
handed-off request (why_req), and request outcomes."""

import glob
import json
import sys
from collections import Counter

for arg in sys.argv[1:]:
    name, root = arg.split("=", 1)
    last, status = [], Counter()
    for path in glob.glob(f"{root}/diag/why_req_*.jsonl"):
        for line in open(path):
            r = json.loads(line)
            status[r.get("status")] += 1
            chunks = r.get("chunks") or []
            if len(chunks) > 1:
                last.append(chunks[-1][1])
    small = {k: sum(1 for x in last if x <= k) for k in (1, 2, 4, 64)}
    print(f"{name}: requests {sum(status.values())} {dict(status)}; multi-chunk {len(last)}; "
          f"final chunk ==1: {small[1]} ==2: {small[2] - small[1]} <=4: {small[4]} <=64: {small[64]}")
