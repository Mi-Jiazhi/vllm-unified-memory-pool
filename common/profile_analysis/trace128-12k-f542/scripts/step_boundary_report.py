"""Per-step step-boundary breakdown of one vLLM decode torch-profiler trace.

Usage: step_boundary_report.py TRACE.json.gz [TRACE.json.gz ...]

For every ProfilerStep on the model thread prints the step length, when the
model forward was launched, the deferred-writeback retire before the block
table commit, native staging waits before and inside the forward, and the
GPU busy/idle time inside the step window.
"""

import gzip
import json
import statistics
import sys


def _union_busy(kernels, start, end):
    busy, cursor = 0.0, start
    for kernel in kernels:
        a, b = max(kernel["ts"], start), min(kernel["ts"] + kernel["dur"], end)
        if b <= a:
            continue
        if b > cursor:
            busy += b - max(a, cursor)
            cursor = b
    return busy


def report(path):
    with gzip.open(path) as source:
        trace = json.load(source)
    events = [e for e in trace["traceEvents"] if e.get("ph") == "X"]
    steps = [e for e in events if e["name"].startswith("ProfilerStep#")]
    model_tid = max(
        {e["tid"] for e in steps},
        key=lambda t: sum(s["dur"] for s in steps if s["tid"] == t),
    )
    steps = sorted((s for s in steps if s["tid"] == model_tid), key=lambda e: e["ts"])
    main = [
        e for e in events if e["tid"] == model_tid and e.get("cat") == "python_function"
    ]
    gpu_cats = ("kernel", "gpu_memcpy", "gpu_memset")
    gpu = sorted((e for e in events if e.get("cat") in gpu_cats), key=lambda e: e["ts"])

    def inside(name, t0, t1):
        return [e for e in main if name in e["name"] and t0 <= e["ts"] <= t1]

    print(path)
    print(
        "step         len_ms  fwd_at  retire_commit  waits_pre_fwd(n/ms)"
        "  waits_in_fwd(n/ms/max)  gpu_busy  gpu_idle"
    )
    rows = []
    for step in steps:
        t0, t1 = step["ts"], step["ts"] + step["dur"]
        forward = inside(": _model_forward", t0, t1)
        fwd_at = forward[0]["ts"] if forward else t1
        retire = sum(
            e["dur"] for e in inside(": _retire_writebacks_before_commit", t0, t1)
        )
        waits = inside("method wait_staging_both_readers_done", t0, t1)
        pre = [w for w in waits if w["ts"] < fwd_at]
        fwd = [w for w in waits if w["ts"] >= fwd_at]
        busy = _union_busy(gpu, t0, t1)
        row = (
            step["dur"] / 1e3,
            (fwd_at - t0) / 1e3,
            retire / 1e3,
            len(pre),
            sum(w["dur"] for w in pre) / 1e3,
            len(fwd),
            sum(w["dur"] for w in fwd) / 1e3,
            max((w["dur"] for w in fwd), default=0) / 1e3,
            busy / 1e3,
            (step["dur"] - busy) / 1e3,
        )
        rows.append(row)
        print(
            f"{step['name']:<12} {row[0]:6.2f}  {row[1]:6.2f}  {row[2]:13.2f}"
            f"  {row[3]:3d}/{row[4]:6.2f}"
            f"          {row[5]:3d}/{row[6]:6.2f}/{row[7]:5.2f}"
            f"        {row[8]:6.2f}  {row[9]:6.2f}"
        )
    if rows:
        print(
            "median       "
            + "  ".join(f"{statistics.median(col):.2f}" for col in zip(*rows))
        )


if __name__ == "__main__":
    for trace in sys.argv[1:]:
        report(trace)
