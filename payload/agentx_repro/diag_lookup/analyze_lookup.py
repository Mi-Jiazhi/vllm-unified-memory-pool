"""Store lookup costs on P from diag_lookup (lk_*) and diag_why (why_step).

Usage: analyze_lookup.py NAME=DIAG_DIR [NAME=DIAG_DIR ...]
Per run: rank-0 lookup time (srv), lookup round trip (rpc, what a synchronous
lookup blocks the scheduler for), time the scheduler spent in
get_num_new_matched_tokens (q), deferrals, whether the first visit found the
result ready and how long after arrival it came, and schedule() time of steps
that admitted a store load (why_step).
"""

import glob
import json
import os
import statistics
import sys
from collections import defaultdict


def load(diag, pattern):
    rows = []
    for path in glob.glob(os.path.join(diag, pattern)):
        with open(path) as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    return rows


def fmt(values, scale=1.0, unit="s"):
    if not values:
        return "-"
    v = sorted(x * scale for x in values)
    return (f"n={len(v)} mean={statistics.mean(v):.3f}{unit} "
            f"p50={v[len(v) // 2]:.3f}{unit} max={v[-1]:.3f}{unit}")


def report(name, diag):
    print(f"== {name}  ({diag})")
    srv = load(diag, "lk_srv_*.jsonl")
    rpc = load(diag, "lk_rpc_*.jsonl")
    q = load(diag, "lk_q_*.jsonl")
    arr = {r["rid"]: r["t"] for r in load(diag, "lk_arr_*.jsonl")}
    if srv or rpc or q:
        print(f"  rank-0 lookup (srv)        {fmt([r['s'] for r in srv])}")
        hits = [r for r in srv if r["hit"] > 0]
        print(f"    with a store hit         {fmt([r['s'] for r in hits])}  "
              f"tokens p50={sorted(r['tok'] for r in hits)[len(hits) // 2] if hits else '-'}")
        fb = load(diag, "lk_fb_*.jsonl")
        shadow = [r for r in srv if "ref" in r]
        print(f"  fell back to every block   {len(fb)}/{len(srv)}")
        if shadow:
            bad = [r for r in shadow if r["ref"] != r["hit"]]
            print(f"  shadow check (ref = all)   {len(shadow) - len(bad)}/{len(shadow)} equal"
                  f"{'  MISMATCH ' + str(bad[:5]) if bad else ''}")
        print(f"  lookup round trip (rpc)    {fmt([r['s'] for r in rpc])}")
        print(f"  in get_num_new_matched     {fmt([r['s'] for r in q], 1e3, 'ms')}  "
              f"total={sum(r['s'] for r in q):.3f}s deferred={sum(r['res'] is None for r in q)}")
        by_rid = defaultdict(list)
        for r in q:
            by_rid[r["rid"]].append(r)
        first = [sorted(v, key=lambda r: r["t"])[0] for v in by_rid.values()]
        ready = [r for r in first if r["res"] is not None]
        print(f"  first visit ready          {len(ready)}/{len(first)}  "
              f"(prefetched {sum(bool(r['kept']) for r in first)})")
        waits = [r["t"] - arr[r["rid"]] for r in first if r["rid"] in arr]
        print(f"  arrival -> first visit     {fmt(waits)}")
        calls = [len(v) for v in by_rid.values()]
        print(f"  lookup calls per request   mean={statistics.mean(calls):.2f} "
              f"max={max(calls)}  rpc/request={len(rpc) / max(1, len(by_rid)):.2f}")
    steps = load(diag, "why_step_*.jsonl")
    admit = [s["t1"] - s["t0"] for s in steps
             if any(a.get("async") and a.get("res") == "ok" for a in s.get("alloc", ()))]
    other = [s["t1"] - s["t0"] for s in steps
             if s.get("tok", 0) > 0
             and not any(a.get("async") for a in s.get("alloc", ()))]
    print(f"  schedule() admitting loads {fmt(admit, 1e3, 'ms')}")
    print(f"  schedule() other compute   {fmt(other, 1e3, 'ms')}")


for arg in sys.argv[1:]:
    name, diag = arg.split("=", 1)
    report(name, diag)
