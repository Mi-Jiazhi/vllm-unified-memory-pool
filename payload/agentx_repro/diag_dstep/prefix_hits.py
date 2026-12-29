#!/usr/bin/env python3
"""Diagnostics only: producer prefix-cache hits over a window, from metrics.jsonl.

Usage: prefix_hits.py METRICS_JSONL T0 T1 [NAME]

Differences the producer's vllm:prefix_cache_{queries,hits}_total (its own GPU
prefix cache) and vllm:external_prefix_cache_{queries,hits}_total (the
Mooncake store) between the first scrape at/after T0 and the last at/before
T1 (wall seconds, as in t3_report.sh's window file).
"""

import json
import sys

KEYS = ("prefix_cache_queries_total", "prefix_cache_hits_total",
        "external_prefix_cache_queries_total", "external_prefix_cache_hits_total")


def counters(row):
    out = dict.fromkeys(KEYS, 0.0)
    for key, value in row.get("prefill", {}).items():
        name = key.split("{", 1)[0].removeprefix("vllm:")
        if name in out:
            out[name] += value
    return out


def main():
    path, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    name = sys.argv[4] if len(sys.argv) > 4 else path
    first = last = None
    for line in open(path):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if t0 <= row.get("wall", 0) <= t1:
            first = first or row
            last = row
    if first is None:
        print(f"{name}: no scrapes in window")
        return
    a, b = counters(first), counters(last)
    d = {k: b[k] - a[k] for k in KEYS}
    local = d["prefix_cache_hits_total"] / max(d["prefix_cache_queries_total"], 1)
    ext = d["external_prefix_cache_hits_total"] / max(d["external_prefix_cache_queries_total"], 1)
    print(f"{name}: span {last['wall'] - first['wall']:.0f}s  P GPU prefix: "
          f"{d['prefix_cache_hits_total'] / 1e6:.2f}M / {d['prefix_cache_queries_total'] / 1e6:.2f}M tok "
          f"({local:.1%})  store: {d['external_prefix_cache_hits_total'] / 1e6:.2f}M / "
          f"{d['external_prefix_cache_queries_total'] / 1e6:.2f}M tok ({ext:.1%})")


if __name__ == "__main__":
    main()
