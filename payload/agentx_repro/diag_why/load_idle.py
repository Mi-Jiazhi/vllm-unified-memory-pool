#!/usr/bin/env python3
"""Stage-0 idle while store loads are in flight, split by load phase
(PLAN_p_sync_and_load_idle_20261105 §3.2).

Usage: load_idle.py NAME=RUN_DIR [NAME=RUN_DIR ...]

Over the AIPerf profiling window (as cmp_samestep.py):
[A] per async-loaded request admitted in the window, admission to stage 0
    starting its first compute, split into phases; worker-side boundaries are
    the latest of the eight workers (the scheduler needs all of them).
[B] cmp_samestep.py [3]'s idle with empty steps, recomputed; then the whole
    stage-0 exec gap is classified by the latest schedule() record before each
    instant (the closing step's schedule() and dispatch count with the last
    empty step), and each 10 ms of "loading" is charged to the phase of the
    in-flight load closest to its first compute.
[C] per phase, the idle that would go if the phase took no time.
"""

import bisect
import glob
import json
import os
import statistics as st
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_probe import _jsonl  # noqa: E402

PHASES = (
    ("dispatch", "admit -> last worker enq"),
    ("read_queue", "last enq -> last read start"),
    ("read", "last read start -> last read end"),
    ("report", "last read end -> last reported"),
    ("to_sched", "last reported -> scheduler learned"),
    ("promote", "learned -> promoted"),
    ("schedule", "promoted -> end of the schedule() that first ran it"),
    ("execute", "that schedule() end -> stage-0 execute start"),
)
NAMES = [p[0] for p in PHASES]
SAMPLE_S = 0.01


def q(xs, p):
    xs = sorted(xs)
    return xs[int(p * (len(xs) - 1))] if xs else float("nan")


def fmt(xs, d=2):
    if not xs:
        return "n=0"
    return (f"mean {st.mean(xs):.{d}f} p50 {q(xs, .5):.{d}f} p90 {q(xs, .9):.{d}f} "
            f"sum {sum(xs):.0f}")


def classify(rec):
    keys = set(rec.get("counts") or {})
    if any("alloc_fail" in k for k in keys):
        return "alloc_fail"
    if "loading" in keys:
        return "loading"
    if not keys and rec.get("n_run", 0) == 0:
        return "empty"
    return "other"


def state_group(rec):
    keys = set(rec.get("counts") or {})
    if keys & {"new_not_reached", "new_visited_unscheduled"}:
        return "with new requests unscheduled"
    if "load_done_unpromoted" in keys:
        return "with load_done_unpromoted"
    if keys - {"loading"}:
        return "with loaded requests unscheduled"
    return "loading only"


def window(root):
    case = glob.glob(f"{root}/p64/*")[0]
    prof = sorted(
        json.loads(l)["metadata"]["request_start_ns"] / 1e9
        for l in open(f"{case}/perf_out/aiperf/profile_export.jsonl")
        if '"profiling"' in l
    )
    return prof[0], prof[-1] + 150


def worker_loads(root):
    """Per request id, every worker's load record. A load reported by the
    waiting late poll can be popped before the read wrapper stamps "end"; its
    read ended just before the report, so "end" falls back to "reported"."""
    by_rid = defaultdict(list)
    for host in ("diag", "diag_b"):
        for p in glob.glob(f"{root}/{host}/why_load_*.jsonl"):
            pid = os.path.basename(p).rsplit("_", 1)[1].split(".")[0]
            for r in _jsonl(p):
                if all(k in r for k in ("enq", "start", "reported")):
                    by_rid[r["rid"]].append(dict(r, worker=(host, pid), end=r.get("end", r["reported"]),
                                                 no_end="end" not in r))
    return by_rid


def lifecycles(root, steps, ex, ex_t):
    """Per async-loaded request: raw and monotone phase boundaries."""
    step_t0 = {s["t0"]: s for s in steps}
    loads = worker_loads(root)
    out, skipped = [], Counter()
    for r in _jsonl(f"{root}/diag/why_req_*.jsonl"):
        if not r.get("admit"):
            continue
        adm = r["admit"][0]
        if not r.get("first_sched"):
            skipped["no first compute"] += 1
            continue
        first = {}
        for ld in loads.get(r["rid"], ()):
            w = ld["worker"]
            if ld["reported"] >= adm and (w not in first or ld["enq"] < first[w]["enq"]):
                first[w] = ld
        if len(first) != 8:
            skipped[f"{len(first)} worker loads"] += 1
            continue
        if r.get("learned") is None or r.get("promoted") is None:
            skipped["no learned/promoted"] += 1
            continue
        s = step_t0.get(r["first_sched"][0])
        if s is None:
            skipped["first step not traced"] += 1
            continue
        k = bisect.bisect_left(ex_t, s["t0"] - 0.05)
        while k < len(ex) and ex[k]["tok"] != s["tok"]:
            k += 1
        if k == len(ex):
            skipped["no stage-0 exec match"] += 1
            continue
        ws = list(first.values())
        enq0 = max(w["enq"] for w in ws if w["pp_rank"] == 0)
        enq1 = max(w["enq"] for w in ws if w["pp_rank"] == 1)
        raw = [adm, max(enq0, enq1), max(w["start"] for w in ws),
               max(w["end"] for w in ws), max(w["reported"] for w in ws),
               r["learned"], r["promoted"], s["t1"], ex[k]["t"]]
        b, neg = [raw[0]], []
        for x in raw[1:]:
            neg.append(max(0.0, b[-1] - x))
            b.append(max(b[-1], x))
        last_rep = max(ws, key=lambda w: w["reported"])
        out.append({
            "i": r["i"], "b": b, "neg": neg, "enq0": enq0, "enq1": enq1,
            "late": bool(last_rep.get("late")), "first_t0": s["t0"],
            "no_end": sum(w["no_end"] for w in ws),
        })
    return out, skipped


def phase_at(life, t):
    """Phase index (0..7) of a load at t; None if not in flight."""
    b = life["b"]
    if not (b[0] <= t < b[8]):
        return None
    return bisect.bisect_right(b, t) - 1


def charge(cands, t):
    best, lead, n = None, None, 0
    for life in cands:
        k = phase_at(life, t)
        if k is None:
            continue
        n += 1
        key = (k, -life["b"][k])
        if best is None or key > best:
            best, lead = key, life
    return (NAMES[best[0]] if best else "none"), n, lead


class Intervals:
    """Sorted [t0, t1) intervals with a label; label of the one covering t."""

    def __init__(self, rows):
        self.rows = sorted(rows)
        self.t0 = [r[0] for r in self.rows]
        self.reach = []
        hi = float("-inf")
        for r in self.rows:
            hi = max(hi, r[1])
            self.reach.append(hi)

    def at(self, t):
        k = bisect.bisect_right(self.t0, t) - 1
        while k >= 0 and self.reach[k] > t:
            if self.rows[k][1] > t:
                return self.rows[k][2]
            k -= 1
        return None


def analyze(name, root):
    T0, T1 = window(root)
    steps = sorted(_jsonl(f"{root}/diag/why_step_*.jsonl"), key=lambda r: r["sid"])
    by_sid = {s["sid"]: s for s in steps}
    step_t0s = sorted(s["t0"] for s in steps)
    step_by_t0 = {s["t0"]: s for s in steps}
    ex_raw = _jsonl(sorted(glob.glob(f"{root}/diag/exec_*.jsonl"))[0])
    ex = sorted((r for r in ex_raw if r["tok"] > 0), key=lambda r: r["t"])
    ex_t = [r["t"] for r in ex]
    ex_b = sorted((r for r in _jsonl((sorted(glob.glob(f"{root}/diag_b/exec_*.jsonl")) or [""])[0])
                   if r["tok"] > 0), key=lambda r: r["t"])
    ex_bt = [r["t"] for r in ex_b]
    b_busy = Intervals([(r["t"], r["t"] + r["cpu_s"] + (r.get("samp_s") or 0), True) for r in ex_b])
    outs = _jsonl(f"{root}/diag/why_out_*.jsonl")
    main = Intervals([(s["t0"], s["t1"], "schedule()") for s in steps]
                     + [(o["t"], o["t_end"], "update_from_output()") for o in outs]
                     + [(p["t0"], p["t1"], "post-dispatch work")
                        for p in _jsonl(f"{root}/diag/why_pdw_*.jsonl")])
    lives, skipped = lifecycles(root, steps, ex, ex_t)
    print(f"\n######## {name}: {root}")
    print(f"window {T1 - T0:.0f} s; async-loaded requests with full lifecycle {len(lives)} "
          f"(worker records without 'end' {sum(x['no_end'] for x in lives)}); "
          f"skipped {dict(skipped)}")

    # [A]
    mine = [x for x in lives if T0 <= x["b"][0] <= T1]
    print(f"\n[A] per load admitted in window (n={len(mine)}), seconds")
    for k, (ph, lab) in enumerate(PHASES):
        print(f"  {ph:10s} {fmt([x['b'][k + 1] - x['b'][k] for x in mine])}   ({lab})")
    print(f"  {'total':10s} {fmt([x['b'][8] - x['b'][0] for x in mine])}   "
          f"(admit -> stage-0 first compute)")
    rq = {r["i"]: r for r in _jsonl(f"{root}/diag/why_rq_*.jsonl")}
    arr = [x["b"][0] - rq[x["i"]]["t"] for x in mine if x["i"] in rq]
    print(f"  background arrive -> admit {fmt(arr)}")
    negs = [max(x["neg"]) for x in mine]
    bad = Counter(NAMES[x["neg"].index(max(x["neg"]))] for x in mine if max(x["neg"]) >= 0.05)
    print(f"  boundary order: max clamp per request {fmt(negs, 3)}; >= 50 ms: "
          f"{sum(n >= 0.05 for n in negs)} {dict(bad)}")
    kinds = defaultdict(list)
    issue = defaultdict(list)
    for x in mine:
        j = bisect.bisect_right(step_t0s, x["b"][0]) - 1
        s = step_by_t0.get(step_t0s[j]) if j >= 0 else None
        kinds["token step" if s and s["tok"] > 0 else "empty step"].append(x)
        if s and s["tok"] > 0:
            for stage, rows, ts, enq in ((0, ex, ex_t, x["enq0"]), (1, ex_b, ex_bt, x["enq1"])):
                k = bisect.bisect_left(ts, s["t0"] - 0.05)
                while k < len(rows) and rows[k]["tok"] != s["tok"]:
                    k += 1
                if k < len(rows):
                    issue[f"admit -> stage-{stage} exec start"].append(rows[k]["t"] - x["b"][0])
                    issue[f"stage-{stage} enq - its exec start"].append(enq - rows[k]["t"])
    for kind, xs in sorted(kinds.items()):
        print(f"  admitted in a {kind} (n={len(xs)}): dispatch "
              f"{fmt([x['b'][1] - x['b'][0] for x in xs])}; to stage 0 "
              f"{fmt([max(0.0, x['enq0'] - x['b'][0]) for x in xs])}; to stage 1 "
              f"{fmt([max(0.0, x['enq1'] - x['b'][0]) for x in xs])}")
    print("  token-step admissions, the admission step on each stage (loads issue in get_finished(), "
          "after the forward):")
    for k, v in issue.items():
        print(f"    {k:28s} {fmt(v)}")
    print(f"  last enq on stage 1: {sum(x['enq1'] >= x['enq0'] for x in mine)}/{len(mine)}; "
          f"last report by the late poll: {sum(x['late'] for x in mine)}/{len(mine)}")

    # [B]
    tok_steps = [s for s in steps if s["tok"] > 0]
    pairs = list(zip(tok_steps, ex_raw))
    gap_cls = defaultdict(float)
    full = defaultdict(lambda: defaultdict(float))
    slice_only = defaultdict(float)
    by_group = defaultdict(lambda: defaultdict(float))
    by_main = defaultdict(lambda: defaultdict(float))
    disp_sub = Counter()
    nflight = Counter()
    seg_rows = []
    close = {"sched": 0.0, "dispatch": 0.0}
    lives_b0 = sorted(lives, key=lambda x: x["b"][0])
    starts = [x["b"][0] for x in lives_b0]
    first_t0 = Counter(x["first_t0"] for x in lives)
    new_first = Counter(r["first_sched"][0] for r in _jsonl(f"{root}/diag/why_req_*.jsonl")
                        if r.get("first_sched") and not r.get("admit"))
    loading_spans = []
    for i in range(1, len(pairs)):
        (sp, ep), (sc, ec) = pairs[i - 1], pairs[i]
        if not (T0 <= ec["t"] <= T1):
            continue
        lo_gap, hi_gap = ep["t"] + ep["cpu_s"] + (ep.get("samp_s") or 0), ec["t"]
        gap = max(0.0, hi_gap - lo_gap)
        if sc["sid"] == sp["sid"] + 1 and not sc.get("quiet"):
            continue
        empties = [by_sid[k] for k in range(sp["sid"] + 1, sc["sid"]) if k in by_sid]
        if not empties:
            gap_cls["no_record"] += gap
            continue
        seq = empties + [sc]
        shares = Counter()
        for a_, b_ in zip(seq, seq[1:]):
            shares[classify(a_)] += max(0.0, b_["t0"] - a_["t0"])
        tot_s = sum(shares.values()) or 1.0
        for k, v in shares.items():
            gap_cls[k] += gap * v / tot_s
        spans = [(lo_gap, empties[0]["t0"], sp, False)]
        spans += [(a_["t0"], b_["t0"], a_, True) for a_, b_ in zip(seq, seq[1:])]
        spans.append((sc["t0"], hi_gap, empties[-1], False))
        j = bisect.bisect_right(starts, hi_gap)
        cands = [x for x in lives_b0[:j] if x["b"][8] > lo_gap]
        seg_load = 0.0
        for lo, hi, rec, is_slice in spans:
            lo, hi = max(lo, lo_gap), min(hi, hi_gap)
            if hi <= lo:
                continue
            cls = classify(rec)
            if is_slice:
                slice_only[cls] += hi - lo
            n = max(1, round((hi - lo) / SAMPLE_S))
            w = (hi - lo) / n
            for m in range(n):
                t = lo + (m + 0.5) * w
                ph, nf, lead = charge(cands, t)
                full[cls][ph] += w
                if cls == "loading":
                    by_group[state_group(rec)][ph] += w
                    by_main[ph][main.at(t) or "waiting"] += w
                    nflight[min(nf, 4)] += w
                    if ph == "dispatch":
                        disp_sub[(lead["enq0"] <= t, bool(b_busy.at(t)))] += w
            if cls == "loading":
                seg_load += hi - lo
                loading_spans.append((lo, hi))
        if seg_load > 0:
            if classify(empties[-1]) == "loading":
                lo = max(sc["t0"], lo_gap)
                mid = min(max(sc["t1"], lo), hi_gap)
                close["sched"] += max(0.0, mid - lo)
                close["dispatch"] += max(0.0, hi_gap - mid)
            if first_t0.get(sc["t0"]):
                end = "first compute of a loaded request"
            elif new_first.get(sc["t0"]):
                end = "new request without load"
            else:
                end = "other"
            dts = [b_["t0"] - a_["t0"] for a_, b_ in zip(empties, empties[1:])]
            seg_rows.append({"load": seg_load, "end": end, "n_empty": len(empties),
                             "quiet": sum(e.get("quiet", 0) for e in empties), "dts": dts})

    print("\n[B] stage-0 idle with empty steps (as cmp_samestep.py [3])")
    print("  by queue state: " + ", ".join(
        f"{k} {v:.0f} s" for k, v in sorted(gap_cls.items(), key=lambda kv: -kv[1])))
    ref = gap_cls.get("loading", 0.0)
    d_load = sum(full["loading"].values())
    print(f"  loading: [3] {ref:.0f} s; whole exec gap by latest schedule() {d_load:.0f} s "
          f"({(d_load - ref) / max(ref, 1e-9):+.0%}); empty-step slices only "
          f"{slice_only['loading']:.0f} s; closing step's schedule() {close['sched']:.0f} s, "
          f"its dispatch to stage-0 start {close['dispatch']:.0f} s")
    scale = ref / d_load if d_load else 0.0
    print("  loading by phase of the most advanced in-flight load (s / scaled to [3] s / share):")
    for ph in NAMES + ["none"]:
        v = full["loading"].get(ph, 0.0)
        if v or ph != "none":
            print(f"    {ph:10s} {v:6.1f} {v * scale:6.1f} {v / max(d_load, 1e-9):5.0%}")
    labs = ("schedule()", "update_from_output()", "post-dispatch work", "waiting")
    print("  loading by phase and engine-core main thread state (s; waiting = for worker outputs "
          "or the batch queue):")
    print(f"    {'':10s} " + " ".join(f"{lab[:20]:>20s}" for lab in labs))
    for ph in NAMES + ["none"]:
        d = by_main.get(ph)
        if d and sum(d.values()) >= 0.5:
            print(f"    {ph:10s} " + " ".join(f"{d.get(lab, 0.0):20.1f}" for lab in labs))
    tot_main = {lab: sum(d.get(lab, 0.0) for d in by_main.values()) for lab in labs}
    print(f"    {'all':10s} " + " ".join(f"{tot_main[lab]:20.1f}" for lab in labs))
    print("  dispatch by (stage-0 enq done, stage 1 computing): " + ", ".join(
        f"({'done' if a else 'pending'}, {'B busy' if b else 'B idle'}) {v:.1f} s"
        for (a, b), v in sorted(disp_sub.items(), key=lambda kv: -kv[1])))
    print("  by co-existing queue state (priority: new > load_done_unpromoted > loaded > "
          "loading only; alloc_fail states make a slice alloc_fail, not loading):")
    for g, d in sorted(by_group.items(), key=lambda kv: -sum(kv[1].values())):
        top = ", ".join(f"{ph} {v:.0f}" for ph, v in sorted(d.items(), key=lambda kv: -kv[1])
                        if v >= 0.5)
        print(f"    {g:34s} {sum(d.values()):6.1f} s  [{top}]")
    print("  in-flight loads during loading idle (time-weighted): " + ", ".join(
        f"{'4+' if k == 4 else k}: {v / max(d_load, 1e-9):.0%}" for k, v in sorted(nflight.items())))
    for cls in ("alloc_fail", "other", "empty"):
        d = full.get(cls)
        if d:
            inflight = sum(v for ph, v in d.items() if ph != "none")
            top = ", ".join(f"{ph} {v:.0f}" for ph, v in sorted(d.items(), key=lambda kv: -kv[1])
                            if ph != "none" and v >= 0.5)
            print(f"  {cls}: {sum(d.values()):.0f} s of exec gap, with a load in flight "
                  f"{inflight:.0f} s [{top}]")
    ends = defaultdict(lambda: [0, 0.0])
    for r in seg_rows:
        ends[r["end"]][0] += 1
        ends[r["end"]][1] += r["load"]
    print(f"  idle segments with loading: {len(seg_rows)}; ended by: " + ", ".join(
        f"{k} {n} ({v:.0f} s)" for k, (n, v) in sorted(ends.items(), key=lambda kv: -kv[1][1])))
    print(f"    empty-step records per segment {fmt([r['n_empty'] for r in seg_rows], 1)}; "
          f"quiet steps per segment {fmt([r['quiet'] for r in seg_rows], 0)}")
    print(f"    spacing of empty-step records {fmt([d for r in seg_rows for d in r['dts']])}")
    for host in ("diag", "diag_b"):
        late = [r for r in _jsonl(f"{root}/{host}/why_late_*.jsonl") if T0 <= r["t0"] <= T1]
        if not late:
            continue
        r0 = min(r["tp_rank"] for r in late)
        late = [r for r in late if r["tp_rank"] == r0]
        inside = sum(max(0.0, min(hi, r["t1"]) - max(lo, r["t0"]))
                     for r in late for lo, hi in loading_spans)
        print(f"  {host}: empty-step late-poll waits inside loading idle (one rank) {inside:.1f} s "
              f"of {sum(r['t1'] - r['t0'] for r in late):.1f} s")

    print("\n[C] loading idle recoverable if a phase took no time (upper bound, scaled to [3]; "
          "additive)")
    for ph in sorted(NAMES, key=lambda p: -full["loading"].get(p, 0.0)):
        v = full["loading"].get(ph, 0.0) * scale
        if v >= 0.5:
            print(f"  {ph:10s} {v:6.1f} s")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        name, root = arg.split("=", 1)
        analyze(name, root)
