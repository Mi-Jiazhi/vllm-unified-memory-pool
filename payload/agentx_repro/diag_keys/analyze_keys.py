"""Summarize diag_keys records inside the formal window of one or more runs.

    analyze_keys.py [--tails] NAME=RUN_DIR [NAME=RUN_DIR ...]

Window = first..last profiling request start (as diag_prof/census_win.py);
per-step figures divide by the token steps of diag_why's step records.

--tails splits each call's wall time (all calls, and those at or above the
kind's p90) into: overlap with a garbage collection of the EngineCore process,
other on-CPU time of the calling thread, and off-CPU time; off-CPU time goes
to "blocked" (GIL wait, I/O) when the call had only voluntary context
switches, "preempted" with only involuntary ones, split by count with both.
Kinds: the diag_keys calls plus schedule() / update_from_output() / post-
dispatch work from diag_why (records written with cpu / vcs / ics only).
"""

import bisect
import glob
import json
import re
import sys
from collections import Counter


def load(run, kind):
    out = []
    for d in ("diag", "diag_b"):
        for f in glob.glob(f"{run}/{d}/keys_{kind}_*.jsonl"):
            out.extend(json.loads(line) for line in open(f) if line.strip())
    return out


def window(run):
    case = glob.glob(run + "/p64/*")[0]
    starts = sorted(
        json.loads(line)["metadata"]["request_start_ns"] / 1e9
        for line in open(case + "/perf_out/aiperf/profile_export.jsonl")
        if '"profiling"' in line
    )
    return starts[0], starts[-1]


def _jsonl(pattern):
    return [
        json.loads(line)
        for f in glob.glob(pattern)
        for line in open(f)
        if line.strip()
    ]


def _calls(run, w0, w1):
    """kind -> [(start, seconds, cpu, vcs, ics)] for records with cpu."""
    out = {}
    for kind in ("ev", "agg", "pin", "perm", "rst"):
        out[kind] = [
            (r["t"], r["s"], r["cpu"], r["vcs"], r["ics"])
            for r in load(run, kind)
            if "cpu" in r and w0 <= r["t"] <= w1
        ]
    for kind, label, start, end in (
        ("step", "schedule()", "t0", "t1"),
        ("out", "update_from_output()", "t", "t_end"),
        ("pdw", "post_dispatch", "t0", "t1"),
    ):
        out[label] = [
            (r[start], r[end] - r[start], r["cpu"], r["vcs"], r["ics"])
            for r in _jsonl(f"{run}/diag/why_{kind}_*.jsonl")
            if "cpu" in r and w0 <= r[start] <= w1
        ]
    return out


def _engine_gc(run):
    """GC records of the processes that wrote diag_keys call records."""
    pids = {
        re.search(r"_(\d+)\.jsonl$", f).group(1)
        for kind in ("ev", "agg", "pin", "perm", "rst")
        for f in glob.glob(f"{run}/diag/keys_{kind}_*.jsonl")
    }
    records = []
    for f in glob.glob(f"{run}/diag/keys_gc_*.jsonl"):
        if re.search(r"_(\d+)\.jsonl$", f).group(1) in pids:
            records.extend(_jsonl(f))
    return sorted(records, key=lambda r: r["t"])


def _gc_overlap(gc, starts, t0, t1):
    i = max(0, bisect.bisect_right(starts, t0) - 1)
    total = 0.0
    while i < len(gc) and gc[i]["t"] < t1:
        a, b = gc[i]["t"], gc[i]["t"] + gc[i]["s"]
        total += max(0.0, min(b, t1) - max(a, t0))
        i += 1
    return total


def _split(calls, gc, starts):
    parts = Counter()
    for t0, s, cpu, vcs, ics in calls:
        in_gc = min(s, _gc_overlap(gc, starts, t0, t0 + s))
        on_cpu = max(0.0, min(cpu, s - in_gc))
        off = max(0.0, s - in_gc - on_cpu)
        parts["wall"] += s
        parts["gc"] += in_gc
        parts["cpu"] += on_cpu
        if vcs + ics:
            parts["blocked"] += off * vcs / (vcs + ics)
            parts["preempted"] += off * ics / (vcs + ics)
        else:
            parts["off_unswitched"] += off
        parts["vcs"] += vcs
        parts["ics"] += ics
    return parts


def tails(name, run, w0, w1, n_steps):
    gc = [r for r in _engine_gc(run) if w0 - 5 <= r["t"] <= w1]
    starts = [r["t"] for r in gc]
    print("   tails (wall = gc + cpu + blocked + preempted + off_unswitched, s):")
    for kind, calls in _calls(run, w0, w1).items():
        if not calls:
            continue
        p90 = sorted(c[1] for c in calls)[int(0.9 * (len(calls) - 1))]
        for label, subset in (("all", calls), (">=p90", [c for c in calls if c[1] >= p90])):
            p = _split(subset, gc, starts)
            wall = p["wall"] or 1e-9
            print(
                f"     {kind:22s} {label:5s} n={len(subset):6d} wall={p['wall']:8.1f}"
                f" gc={p['gc']:7.1f}({p['gc'] / wall:4.0%}) cpu={p['cpu']:8.1f}({p['cpu'] / wall:4.0%})"
                f" blocked={p['blocked']:7.1f}({p['blocked'] / wall:4.0%})"
                f" preempted={p['preempted']:6.1f}({p['preempted'] / wall:4.0%})"
                f" off_unsw={p['off_unswitched']:5.1f} vcs/call={p['vcs'] / len(subset):.1f}"
                f" ics/call={p['ics'] / len(subset):.1f}"
            )
    by_gen = {}
    for r in gc:
        if w0 <= r["t"] <= w1:
            entry = by_gen.setdefault(r["gen"], [0, 0.0, 0.0])
            entry[0] += 1
            entry[1] += r["s"]
            entry[2] = max(entry[2], r["s"])
    for gen, (count, total, longest) in sorted(by_gen.items()):
        print(
            f"   gc gen{gen}: n={count} total={total:.1f}s max={1e3 * longest:.0f}ms"
            f" per_token_step={1e3 * total / n_steps:.1f}ms"
            + (" (gen0 only if >=1ms)" if gen == 0 else "")
        )


def main():
    args = sys.argv[1:]
    with_tails = "--tails" in args
    for arg in [a for a in args if a != "--tails"]:
        name, run = arg.split("=", 1)
        w0, w1 = window(run)
        steps = [
            json.loads(line)
            for f in glob.glob(run + "/diag/step_*.jsonl")
            for line in open(f)
            if line.strip()
        ]
        n_steps = sum(1 for s in steps if w0 <= s["t"] <= w1 and s["tok"] > 0) or 1
        print(f"== {name}: window {w1 - w0:.0f}s, {n_steps} token steps")
        for kind in ("ev", "agg", "pin", "perm", "rst"):
            rec = [r for r in load(run, kind) if w0 <= r["t"] <= w1]
            if not rec:
                print(f"  {kind:4s} none")
                continue
            spent = sum(r["s"] for r in rec)
            line = (
                f"  {kind:4s} calls={len(rec):6d} total={spent:7.1f}s "
                f"mean={1e3 * spent / len(rec):7.2f}ms per_step={1e3 * spent / n_steps:6.1f}ms"
            )
            if kind == "ev":
                slots = sum(r["slots"] for r in rec)
                line += f" slots/call={slots / len(rec):.0f} ns/slot={1e9 * spent / max(slots, 1):.0f}"
                counted = [r for r in rec if "blocks" in r]
                if counted:
                    blocks = sum(r["blocks"] for r in counted)
                    keyless = sum(r["keyless"] for r in counted)
                    removed = sum(r["removed"] for r in counted)
                    ret = sum(r["ret"] for r in counted)
                    hist = Counter()
                    for r in counted:
                        for k, v in r["hist"].items():
                            hist[int(k)] += v
                    cslots = sum(r["slots"] for r in counted)
                    multi = sum(k * v for k, v in hist.items() if k > 1)
                    line += (
                        f"\n       blocks/call={blocks / len(counted):.0f} keyless_blocks={keyless / max(blocks, 1):.0%}"
                        f" slots_on_multi_slot_blocks={multi / max(cslots, 1):.0%}"
                        f" removed_keys/call={removed / len(counted):.0f} ret/call={ret / len(counted):.0f}"
                        f"\n       slots-per-block hist: "
                        + " ".join(f"{k}:{v}" for k, v in sorted(hist.items()))
                    )
            elif kind == "agg":
                line += f" sides_mean={sum(r['a'] + r['b'] for r in rec) / len(rec):.0f}"
            elif kind == "pin":
                line += f" pins/call={sum(r['pins'] for r in rec) / len(rec):.0f} reloc/call={sum(r['reloc'] for r in rec) / len(rec):.1f}"
            elif kind == "perm":
                line += f" slots/call={sum(r['slots'] for r in rec) / len(rec):.0f}"
            elif kind == "rst":
                line += f" keys/call={sum(r['keys'] for r in rec) / len(rec):.0f}"
            spent_sorted = sorted(r["s"] for r in rec)
            line += (
                f" p50/p90/max={1e3 * spent_sorted[len(rec) // 2]:.0f}/"
                f"{1e3 * spent_sorted[int(0.9 * (len(rec) - 1))]:.0f}/"
                f"{1e3 * spent_sorted[-1]:.0f}ms"
            )
            print(line)
        if with_tails:
            tails(name, run, w0, w1, n_steps)


if __name__ == "__main__":
    main()
