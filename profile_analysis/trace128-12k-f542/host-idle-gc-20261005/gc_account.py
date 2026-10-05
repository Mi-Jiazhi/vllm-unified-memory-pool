"""Full-GC pauses and RSS of the decode-side processes, per round.

usage: gc_account.py ROUND_DIR...
Reads the "ukv-gc-stats" lines the gc_ab_hook prints into decode.log and keeps
only events inside the serving window (first to last engine log line with
Running > 0). "effective stall" subtracts 6 ms per pause, the host's typical
lead over the GPU, so it approximates the GPU time each pause cost.
"""

import ast
import collections
import re
import sys
import time


def serving_window(log):
    ts = []
    for line in open(log, errors="replace"):
        if "loggers.py" in line and "Running:" in line:
            m = re.search(r"INFO (\d\d-\d\d \d\d:\d\d:\d\d) .*Running: (\d+) reqs", line)
            if m and int(m[2]) > 0:
                ts.append(time.mktime(time.strptime("2026-" + m[1], "%Y-%m-%d %H:%M:%S")))
    return (min(ts) - 10, max(ts)) if ts else (0, 0)


for d in sys.argv[1:]:
    log = d.rstrip("/") + "/decode.log"
    a, b = serving_window(log)
    ev = collections.defaultdict(list)
    rss = collections.defaultdict(list)
    for line in open(log, errors="replace"):
        i = line.find("ukv-gc-stats ")
        if i < 0:
            continue
        m = re.search(r"pid=(\d+) comm=(\S+) wall=([\d.]+) rss_mb=(\d+) "
                      r"collections=(\[[^\]]*\]) gen2_events=(\[.*\])", line[i:])
        if not m:
            continue
        key = (m[2], m[1])
        w = float(m[3])
        if a <= w <= b + 30:
            rss[key].append((w, int(m[4])))
        try:
            ev[key] += [x for x in ast.literal_eval(m[6]) if a <= x[0] <= b]
        except (ValueError, SyntaxError):
            pass
    span = b - a
    print(f"== {d.rstrip('/').split('/')[-1]} serving window {span:.0f}s")
    tot = eng = 0.0
    for key in sorted(rss):
        if not key[0].startswith(("VLLM::Worker", "VLLM::EngineCor")):
            continue
        e = [ms for _, ms, _ in ev[key]]
        r = rss[key]
        eff = sum(max(ms - 6, 0) for ms in e)
        if key[0].startswith("VLLM::Worker"):
            tot += eff
        else:
            eng += eff
        print(f"  {key[0]:16s} rss {r[0][1]}->{r[-1][1]}MB (max {max(x[1] for x in r)})  "
              f"gen2 n={len(e)} sum={sum(e)/1e3:.2f}s "
              f"p50={sorted(e)[len(e)//2] if e else 0:.0f}ms max={max(e) if e else 0:.0f}ms")
    if span > 0:
        print(f"  effective stall (pause-6ms): 4 workers {tot/1e3:.1f}s = "
              f"{tot/1e3/span*100:.1f}% of serving wall; EngineCore {eng/1e3:.1f}s = "
              f"{eng/1e3/span*100:.1f}%")
