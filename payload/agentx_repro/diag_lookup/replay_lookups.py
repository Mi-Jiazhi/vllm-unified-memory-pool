"""Store lookups in a recorded P run (diag_why why_step / why_rq), and what
arrival-time prefetch would leave on the scheduler thread.

Usage: replay_lookups.py DIAG_DIR [RPC_S]
Every visit of a request before its admission runs one synchronous store
lookup (get_num_new_matched_tokens). Reports lookups per request, schedule()
time by lookups in the step (and the per-lookup slope), and how many first
visits came within RPC_S (default 0.2 s) of arrival, i.e. would still wait on
a prefetched lookup.
"""

import glob
import json
import os
import statistics
import sys
from collections import defaultdict

diag = sys.argv[1]
rpc_s = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2


def rows(pattern):
    for path in glob.glob(os.path.join(diag, pattern)):
        with open(path) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


arrive = {r["i"]: r["t"] for r in rows("why_rq_*.jsonl")}
steps = sorted(rows("why_step_*.jsonl"), key=lambda s: s["t0"])
admit = {}
for s in steps:
    for a in s.get("alloc", ()):
        if a["st"] in ("WAITING", "PREEMPTED") and a["res"] == "ok" and a["ctok"] == 0:
            admit.setdefault(a["i"], s["sid"])

visits = defaultdict(list)
per_step = []
for s in steps:
    n = 0
    for i in s.get("visited", ()):
        if i in admit and s["sid"] <= admit[i]:
            visits[i].append(s)
            n += 1
    per_step.append((n, s["t1"] - s["t0"]))

counts = [len(v) for v in visits.values()]
counts.sort()
print(f"steps={len(steps)} requests_admitted={len(admit)} with_visits={len(visits)}")
print(f"lookups per admitted request: mean={statistics.mean(counts):.2f} "
      f"p50={counts[len(counts) // 2]} p90={counts[int(len(counts) * 0.9)]} "
      f"max={counts[-1]}  total={sum(counts)}")

by_n = defaultdict(list)
for n, dur in per_step:
    by_n[min(n, 4)].append(dur)
for n in sorted(by_n):
    d = by_n[n]
    print(f"  steps with {n}{'+' if n == 4 else ''} lookups: n={len(d)} "
          f"schedule() mean={1e3 * statistics.mean(d):.0f}ms "
          f"p50={1e3 * sorted(d)[len(d) // 2]:.0f}ms")
xs = [n for n, _ in per_step]
ys = [d for _, d in per_step]
mx, my = statistics.mean(xs), statistics.mean(ys)
slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
print(f"schedule() per extra lookup (least squares): {1e3 * slope:.0f}ms; "
      f"implied scheduler time in lookups: {slope * sum(counts):.0f}s "
      f"of {sum(ys):.0f}s in schedule()")

for cost in sorted({rpc_s, slope}):
    early, left = 0, 0.0
    for i, v in visits.items():
        if i in arrive:
            gap = v[0]["t0"] - arrive[i]
            if gap < cost:
                early += 1
                left += cost - gap
    print(f"lookup {cost:.2f}s: now {cost * sum(counts):.0f}s on the scheduler; "
          f"with prefetch {left:.0f}s ({early}/{len(visits)} first visits within "
          f"{cost:.2f}s of arrival wait for the rest; no repeats)")
