"""Median per-request TPOT of each round directory, and the mean per arm.

usage: tpot_summary.py ROUND_DIR...
A round's arm is the directory-name suffix after the last '-' (e.g.
r2-spin3 -> spin3, r3-nofull1 -> nofull1). TPOTs are read from runner.log,
which bench_pd_ttft_tpot.py prints one JSON record per request into.
"""

import collections
import re
import statistics
import sys
from pathlib import Path

arms = collections.defaultdict(list)
for d in map(Path, sys.argv[1:]):
    v = [float(x) for x in re.findall(r'"tpot_s": ([0-9.]+)', (d / "runner.log").read_text())]
    if not v:
        print(f"{d.name}: no TPOT records")
        continue
    m = statistics.median(v) * 1e3
    arm = d.name.rsplit("-", 1)[-1]
    arms[arm].append(m)
    print(f"{d.name}: n={len(v)} TPOT median={m:.2f}ms")
for arm, ms in arms.items():
    print(f"arm {arm}: rounds={[round(x, 2) for x in ms]} mean={statistics.mean(ms):.2f}ms")
