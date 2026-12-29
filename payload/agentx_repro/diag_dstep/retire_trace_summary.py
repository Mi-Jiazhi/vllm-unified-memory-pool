#!/usr/bin/env python3
"""Diagnostics only: summarize "ukv-retire slow:" lines (UNIFIED_KV_RETIRE_TRACE_MS).

Usage: retire_trace_summary.py DECODE_LOG [DECODE_LOG ...]

Waited / since-arm quantiles, which C4A group and partition the slow retires
hit, the native phases already reached when the threshold expired (only
"armed" means the admission plan was not even ready, i.e. the GPU had not yet
reached that layer), and how far inputs_retired trails plan_ready. Waits of
30 s are post-crash hangs and are listed separately.
"""

import ast
import collections
import re
import sys

PATTERN = re.compile(r"ukv-retire slow: waited=([\d.]+)ms since_arm=([-\d.]+)ms partition=(\d+) "
                     r"group=(-?\d+) parked=(\d+) at_entry=(\[.*?\]) reached_ms=(\{.*\})")


def q(values, p):
    return values[min(len(values) - 1, int(p * len(values)))] if values else None


def main() -> None:
    rows = []
    for path in sys.argv[1:]:
        for line in open(path, errors="replace"):
            m = PATTERN.search(line)
            if m:
                w, sa, p, g, pk, ae, rm = m.groups()
                rows.append({"w": float(w), "sa": float(sa), "p": int(p), "g": int(g), "pk": int(pk),
                             "ae": tuple(ast.literal_eval(ae)), "rm": ast.literal_eval(rm)})
    hangs = [r for r in rows if r["w"] >= 29000]
    rows = [r for r in rows if r["w"] < 29000]
    print(f"slow retires {len(rows)} (+{len(hangs)} waits of ~30 s)")
    w = sorted(r["w"] for r in rows)
    sa = sorted(r["sa"] for r in rows)
    print("waited ms p50/p90/p99/max", q(w, .5), q(w, .9), q(w, .99), w[-1] if w else None)
    print("since_arm ms p10/p50/p90", q(sa, .1), q(sa, .5), q(sa, .9))
    print("group", collections.Counter(r["g"] for r in rows).most_common(6))
    print("partition", collections.Counter(r["p"] for r in rows).most_common(8))
    print("parked", collections.Counter(r["pk"] for r in rows).most_common(4))
    print("at_entry", collections.Counter(r["ae"] for r in rows).most_common(5))
    lag = sorted(r["rm"]["inputs_retired"] - r["rm"]["plan_ready"] for r in rows
                 if "plan_ready" in r["rm"] and "inputs_retired" in r["rm"])
    print("inputs_retired - plan_ready ms p50/p90/max", q(lag, .5), q(lag, .9), lag[-1] if lag else None)


if __name__ == "__main__":
    main()
