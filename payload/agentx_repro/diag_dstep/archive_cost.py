#!/usr/bin/env python3
"""Diagnostics only (m3opt 11-04): what request-end unified KV restores cost D.

Usage: archive_cost.py RUN_DIR [PREFILL_LOG DECODE_LOG]

RUN_DIR holds a/ and b/ dstep rpc files and ``window`` (see t3_report.sh).
With the A-host prefill.log / decode.log of the same run, also prints the
restore sizes and stage times the producer logs (``UKV archive ... committed``)
and how long D holds a finished request (freeze -> committed).

Per stage, over the window:
  * connector-hook cost (start_load_kv minus warm.first_post, plus
    get_finished) by time since the latest freeze, in 1 s bins: the decode
    side resends its multi-MB restore OFFER every 100 ms, at most 64 times,
    so the cost plateaus for ~6.4 s after a freeze;
  * archive-related model-thread time: prepare_unified_kv_archives plus the
    hook time above a quiet baseline (steps >= 12 s after any freeze);
  * step interval vs hook time, to show the hooks sit on the critical path.
"""

import bisect
import collections
import datetime
import glob
import json
import re
import statistics
import sys

PREP = "conn.prepare_unified_kv_archives"
_LOG = re.compile(
    r"UKV archive id=(\S+) kind=(\S+) request=\S+ status=(\S+) tokens=(\d+) "
    r"held_blocks=\d+ duration=([\d.]+) write_bytes=(\d+) local_copy_bytes=(\d+) "
    r".*?stages_ms=(\S+)"
)


def _ts(line):
    mo, d, hh, mm, ss = map(int, re.search(r"(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)", line).groups())
    tz = datetime.timezone(datetime.timedelta(hours=8))
    return datetime.datetime(2026, mo, d, hh, mm, ss, tzinfo=tz).timestamp()


def _archives(path):
    rows = []
    for line in open(path, errors="replace"):
        m = _LOG.search(line) if "UKV archive" in line else None
        if m is None:
            continue
        aid, kind, status, tok, dur, wb, lcb, stages = m.groups()
        stages = {} if stages == "-" else {
            k: float(v) for k, v in (s.split(":") for s in stages.split(","))}
        rows.append(dict(t=_ts(line), id=aid, kind=kind, status=status, tokens=int(tok),
                         dur=float(dur), wb=int(wb), lcb=int(lcb), stages=stages))
    return rows


def _q(values):
    v = sorted(values)
    if not v:
        return "-"
    pick = lambda p: v[min(len(v) - 1, int(p / 100 * len(v)))]  # noqa: E731
    return (f"p50 {pick(50):.3g}  p90 {pick(90):.3g}  p99 {pick(99):.3g}  "
            f"max {v[-1]:.3g}  mean {sum(v) / len(v):.3g}")


def producer_view(prefill_log, decode_log, t0, t1):
    rows = [r for r in _archives(prefill_log) if r["status"] == "committed" and t0 <= r["t"] <= t1]
    held = {r["id"]: r["dur"] for r in _archives(decode_log) if r["status"] == "committed"}
    print(f"== restores committed in window: {len(rows)} (kinds {sorted({r['kind'] for r in rows})})")
    print(f"  prompt tokens        {_q([r['tokens'] for r in rows])}")
    print(f"  D->P write MB (8 rk) {_q([r['wb'] / 1e6 for r in rows])}; nonzero "
          f"{sum(r['wb'] > 0 for r in rows)}, total {sum(r['wb'] for r in rows) / 1e9:.1f} GB")
    print(f"  P local copy MB      {_q([r['lcb'] / 1e6 for r in rows])}")
    for stage in ("prepare", "accept", "write", "sender"):
        print(f"  P stage {stage:8s} s   {_q([r['stages'][stage] / 1e3 for r in rows if stage in r['stages']])}")
    print(f"  D hold s             {_q([held[r['id']] for r in rows if r['id'] in held])}")


def _load(path):
    rows = []
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("m") == "execute_model":
            rows.append(r)
    return rows


def _hooks(r):
    s = r["seg"]
    return 1e3 * (s.get("conn.start_load_kv", [0])[0] - s.get("warm.first_post", [0])[0]
                  + s.get("conn.get_finished", [0])[0])


def stage_view(run, side, t0, t1, x0, x1):
    rows = _load(sorted(glob.glob(f"{run}/{side}/rpc_*.jsonl"))[0])
    freezes = [r["t"] for r in rows if r["seg"].get(PREP, [0])[0] > 0.002]

    def since(r):
        i = bisect.bisect_right(freezes, r["t"]) - 1
        return r["t"] - freezes[i] if i >= 0 else 1e9

    pairs = [(r, nx) for r, nx in zip(rows, rows[1:])
             if t0 <= r["t"] <= t1 and not x0 <= r["t"] <= x1]
    win = [r for r, _ in pairs]
    n = len(win)
    quiet = [_hooks(r) for r in win if since(r) >= 12]
    base = sum(quiet) / max(len(quiet), 1)
    bins = collections.defaultdict(lambda: [0, 0.0, 0])
    for r in win:
        b = bins[min(int(since(r)), 12)]
        h = _hooks(r)
        b[0] += 1
        b[1] += h
        b[2] += h >= 1
    print(f"== stage {side}: steps {n}, freezes {sum(t0 <= f <= t1 for f in freezes)}, "
          f"quiet hook baseline {base:.2f} ms/step")
    print("   since freeze  steps  hooks ms/step  frac>=1ms")
    for k in sorted(bins):
        c, s, big = bins[k]
        print(f"   {k:2d}{'+' if k == 12 else ' '}s        {c:6d}   {s / c:6.2f}      {big / c:5.2f}")
    excess = sum(_hooks(r) - base for r in win)
    resend = sum(_hooks(r) - base for r in win if 0.5 <= since(r) < 7)
    prep = 1e3 * sum(r["seg"].get(PREP, [0])[0] for r in win)
    print(f"   prepare {prep / 1e3:.1f} s ({prep / n:.2f} ms/step); hook excess {excess / 1e3:.1f} s "
          f"({excess / n:.2f}), of which 0.5-7 s after a freeze {resend / 1e3:.1f} s ({resend / n:.2f}); "
          f"archive total {(prep + excess) / n:.2f} ms/step")
    edges = (0, 0.5, 1, 2, 5, 10, 20, 1e9)
    by = collections.defaultdict(list)
    for r, nx in pairs:
        if r["seg"].get(PREP, [0])[0] > 1e-4:
            continue
        h = _hooks(r)
        by[next(i for i in range(len(edges) - 1) if edges[i] <= h < edges[i + 1])].append(
            (1e3 * (nx["t"] - r["t"]), h))
    print("   hook bucket ms    steps  interval med  hooks mean")
    for k in sorted(by):
        v = by[k]
        print(f"   [{edges[k]:>4},{edges[k + 1]:>5})  {len(v):7d}    {statistics.median(x[0] for x in v):6.1f}"
              f"      {statistics.fmean(x[1] for x in v):6.2f}")
    return (prep + excess) / n


def main():
    run = sys.argv[1]
    t0, t1, x0, x1 = map(float, open(f"{run}/window").read().split())
    if len(sys.argv) > 3:
        producer_view(sys.argv[2], sys.argv[3], t0, t1)
    total = sum(stage_view(run, side, t0, t1, x0, x1) for side in ("a", "b"))
    print(f"== archive-related model-thread time, both stages: {total:.2f} ms/step")


if __name__ == "__main__":
    main()
