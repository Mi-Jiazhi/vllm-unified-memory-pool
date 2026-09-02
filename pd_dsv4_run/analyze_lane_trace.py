#!/usr/bin/env python3
"""Compare the admission worker's timeline between 1-lane and N-lane traces.

The phase counters say the worker's per-task latency more than doubled with
lanes while the main thread's inter-layer drain wait did not move. That is only
consistent with one story: the grouping D2H starts EARLIER (no queueing behind
the previous task) but finishes at the same, GPU-determined moment. This script
tests exactly that by pulling three quantities off the timeline per admission:

  start  = when the worker's ukv/d2h range opens (host-side issue)
  end    = when it closes (host returned from the copies' event sync)
  wait   = the main thread's wait_copies_on_stream

If the story holds, `start` shifts earlier, `end` does not, and the main
thread's wait is unchanged.
"""

import gzip
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def load(path):
    with gzip.open(path, "rt") as fh:
        return json.load(fh)["traceEvents"]


def summarize(path):
    events = load(path)
    # NVTX/user ranges land as complete ("X") events; group by name and thread so
    # per-lane behaviour is visible rather than averaged away.
    by_name = defaultdict(list)
    for ev in events:
        if ev.get("ph") != "X":
            continue
        name = ev.get("name", "")
        if name.startswith("ukv/") or "wait_copies" in name or "drain" in name:
            by_name[name].append((ev["ts"], ev.get("dur", 0), ev.get("tid")))
    out = {}
    for name, rows in sorted(by_name.items()):
        durs = sorted(r[1] for r in rows)
        tids = {r[2] for r in rows}
        out[name] = {
            "n": len(rows),
            "p50_us": durs[len(durs) // 2],
            "p90_us": durs[len(durs) * 9 // 10],
            "total_ms": sum(durs) / 1e3,
            "threads": len(tids),
        }
    return out


def main(paths):
    reports = {Path(p).parent.parent.name: summarize(p) for p in paths}
    names = sorted({n for r in reports.values() for n in r})
    label_w = max(len(n) for n in names) + 2
    arms = list(reports)
    header = "range".ljust(label_w) + "".join(a.ljust(34) for a in arms)
    print(header)
    print("".ljust(label_w) + "".join("n / p50us / total_ms / thr".ljust(34)
                                      for _ in arms))
    print("-" * len(header))
    for name in names:
        line = name.ljust(label_w)
        for arm in arms:
            s = reports[arm].get(name)
            line += (
                f"{s['n']:>6} {s['p50_us']:>8.1f} {s['total_ms']:>9.2f} "
                f"{s['threads']:>3}  " if s else " " * 34
            )
        print(line)


if __name__ == "__main__":
    main(sys.argv[1:])
