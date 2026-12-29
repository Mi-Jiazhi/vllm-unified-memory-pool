"""Inter-step window on one rank: GPU idle between steps and the host events in it.

Usage: interstep.py TRACE.json.gz [--top N]
"""

import collections
import gzip
import json
import re
import sys

STEP = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
path = sys.argv[1]
top = int(sys.argv[3]) if len(sys.argv) > 3 else 25
ev = [e for e in json.load(gzip.open(path))["traceEvents"] if e.get("ph") == "X"]
gsteps = sorted(
    (e["ts"], e["ts"] + e["dur"])
    for e in ev
    if e.get("cat") == "gpu_user_annotation" and STEP.fullmatch(e.get("name", ""))
)
csteps = sorted(
    (e["ts"], e["ts"] + e["dur"], e["tid"])
    for e in ev
    if e.get("cat") == "user_annotation" and STEP.fullmatch(e.get("name", ""))
)
main = collections.Counter(t for *_, t in csteps).most_common(1)[0][0]
kern = sorted(
    (e["ts"], e["ts"] + e["dur"], e["name"])
    for e in ev
    if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
)
# GPU: for each step, last kernel end before next step's first kernel.
idle = []
for (s0, e0), (s1, e1) in zip(gsteps, gsteps[1:]):
    inside = [k for k in kern if e0 - 1 <= k[1] and k[0] <= s1 + 1]
    idle.append(s1 - e0)
n = len(idle)
print(f"steps {len(gsteps)}  gpu gap between step annotations: "
      f"mean {sum(idle)/n/1e3:.3f} ms  max {max(idle)/1e3:.3f} ms")
# CPU: time between consecutive execute_context annotations on the main thread,
# and the host events (user annotations, cpu ops, runtime calls) inside it.
cs = [c for c in csteps if c[2] == main]
gap_cpu = [(b[0] - a[1]) for a, b in zip(cs, cs[1:])]
print(f"cpu: step annotation mean {sum(c[1]-c[0] for c in cs)/len(cs)/1e3:.3f} ms, "
      f"between steps mean {sum(gap_cpu)/len(gap_cpu)/1e3:.3f} ms")
agg = collections.Counter()
cnt = collections.Counter()
for a, b in zip(cs, cs[1:]):
    lo, hi = a[1], b[0]
    for e in ev:
        if e["tid"] != main or e.get("cat") not in ("user_annotation", "cpu_op", "cuda_runtime"):
            continue
        if lo <= e["ts"] and e["ts"] + e["dur"] <= hi:
            agg[(e["cat"], e["name"][:70])] += e["dur"]
            cnt[(e["cat"], e["name"][:70])] += 1
m = len(cs) - 1
for (cat, name), d in agg.most_common(top):
    print(f"  {d/m/1e3:7.3f} ms x{cnt[(cat, name)]/m:6.1f}  {cat:15s} {name}")
# Same breakdown inside the step annotation, user annotations only.
agg2 = collections.Counter()
cnt2 = collections.Counter()
for a in cs:
    for e in ev:
        if e["tid"] == main and e.get("cat") == "user_annotation" and a[0] < e["ts"] and e["ts"] + e["dur"] <= a[1]:
            agg2[e["name"][:70]] += e["dur"]
            cnt2[e["name"][:70]] += 1
print("inside step, user annotations:")
for name, d in agg2.most_common(top):
    print(f"  {d/len(cs)/1e3:7.3f} ms x{cnt2[name]/len(cs):6.1f}  {name}")
