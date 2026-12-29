"""Per-step cost of schedule() and update_from_output() by the work done in
the step (L5-style diag: census step_*, diag_why why_step/why_out/why_req).

Usage: step_cost.py RUN_DIR
Least-squares fits (no intercept forced) over the AIPerf window:
  schedule()            ~ async admissions + compute admissions + promotions
                          of loaded requests + running allocations + failures
  update_from_output()  ~ finished (handed-off) requests + loads learned
                          + scheduled requests
"""

import bisect
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1]
diag = os.path.join(run, "diag")
case = glob.glob(os.path.join(run, "p64", "*"))[0]
starts = sorted(
    json.loads(line)["metadata"]["request_start_ns"] / 1e9
    for line in open(os.path.join(case, "perf_out/aiperf/profile_export.jsonl"))
    if '"profiling"' in line
)
w0, w1 = starts[0], starts[-1]


def rows(pattern):
    for path in glob.glob(os.path.join(diag, pattern)):
        for line in open(path):
            if line.strip():
                yield json.loads(line)


census = sorted((r for r in rows("step_*.jsonl")), key=lambda r: r["t"])
ct = [r["t"] for r in census]
steps = sorted(rows("why_step_*.jsonl"), key=lambda s: s["t0"])
outs = {o["sid"]: o for o in rows("why_out_*.jsonl") if o.get("sid") is not None}
fins = sorted(r["fin"] for r in rows("why_req_*.jsonl") if r.get("fin"))

X_s, y_s, X_u, y_u, diag_over = [], [], [], [], []
for s in steps:
    if not (w0 <= s["t0"] <= w1) or s["tok"] == 0:
        continue
    j = bisect.bisect_left(ct, s["t0"] - 0.002)
    if j >= len(census) or abs(census[j]["t"] - s["t0"]) > 0.05:
        continue
    c = census[j]
    a = s.get("alloc", ())
    adm_async = sum(1 for x in a if x["res"] == "ok" and x["async"] and x["ctok"] == 0)
    adm_comp = sum(1 for x in a if x["res"] == "ok" and not x["async"] and x["ctok"] == 0
                   and x["st"] in ("WAITING", "PREEMPTED"))
    promote = sum(1 for x in a if x["res"] == "ok" and x["ctok"] > 0
                  and x["st"] in ("WAITING", "PREEMPTED"))
    running = sum(1 for x in a if x["st"] == "RUNNING")
    fail = sum(1 for x in a if x["res"] != "ok")
    X_s.append([1, adm_async, adm_comp, promote, running, fail])
    y_s.append(c["sched_s"])
    diag_over.append((s["t1"] - s["t0"]) - c["sched_s"])
    o = outs.get(s["sid"])
    if o is not None:
        n_fin = bisect.bisect_right(fins, o["t_end"]) - bisect.bisect_left(fins, o["t"])
        X_u.append([1, n_fin, len(o.get("learned", ())), c["nreq"]])
        y_u.append(c["upd_s"])


def fit(name, X, y, labels):
    X, y = np.array(X, float), np.array(y, float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"== {name}: steps={len(y)} total={y.sum():.0f}s mean={y.mean():.3f}s R2={r2:.2f}")
    for lab, k, col in zip(labels, coef, X.T):
        share = (k * col).sum()
        print(f"   {lab:28s} {k * 1e3:8.1f} ms each  x{col.sum():6.0f}  = {share:6.0f}s")


fit("schedule()", X_s, y_s,
    ["per step", "async load admission", "compute admission",
     "promotion of loaded request", "running-request allocation", "failed allocation"])
fit("update_from_output()", X_u, y_u,
    ["per step", "finished (handoff) request", "load learned", "scheduled request"])
d = np.array(diag_over)
print(f"== diag_why overhead inside schedule(): mean {d.mean() * 1e3:.1f} ms, "
      f"total {d.sum():.0f}s over {len(d)} steps")
