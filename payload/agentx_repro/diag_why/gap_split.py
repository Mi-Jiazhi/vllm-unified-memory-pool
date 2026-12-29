"""Split stage-0 idle between back-to-back token steps by what the engine main
thread was doing during it (L4 and other runs given as NAME=RUN_DIR)."""

import bisect
import glob
import json
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, "/dockerdata/ukv3m/agentx_repro/diag_why")
from analyze_probe import _jsonl  # noqa: E402


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


for arg in sys.argv[1:]:
    name, root = arg.split("=", 1)
    case = glob.glob(f"{root}/p64/*")[0]
    prof = sorted(
        json.loads(l)["metadata"]["request_start_ns"] / 1e9
        for l in open(f"{case}/perf_out/aiperf/profile_export.jsonl")
        if '"profiling"' in l
    )
    T0, T1 = prof[0], prof[-1] + 150
    steps = sorted(_jsonl(f"{root}/diag/why_step_*.jsonl"), key=lambda r: r["sid"])
    outs = sorted(_jsonl(f"{root}/diag/why_out_*.jsonl"), key=lambda o: o["t"])
    out_t = [o["t"] for o in outs]
    # Post-dispatch work (UNIFIED_KV_POST_DISPATCH) runs before the main thread
    # blocks on the older step's output.
    pdws = sorted(_jsonl(f"{root}/diag/why_pdw_*.jsonl"), key=lambda p: p["t0"])
    pdw_t = [p["t0"] for p in pdws]

    def pdw_overlap(t0, t1):
        k = max(0, bisect.bisect_right(pdw_t, t0) - 1)
        total = 0.0
        while k < len(pdws) and pdws[k]["t0"] < t1:
            total += overlap(t0, t1, pdws[k]["t0"], pdws[k]["t1"])
            k += 1
        return total

    tok = [s for s in steps if s["tok"] > 0]
    ex = _jsonl(sorted(glob.glob(f"{root}/diag/exec_*.jsonl"))[0])
    pairs = list(zip(tok, ex))
    parts = defaultdict(float)
    sched_d, upd_d, gaps = [], [], []
    for i in range(1, len(pairs)):
        (sp, ep), (sc, ec) = pairs[i - 1], pairs[i]
        if not (T0 <= ec["t"] <= T1) or sc["sid"] != sp["sid"] + 1 or sc.get("quiet"):
            continue
        a_end = ep["t"] + ep["cpu_s"] + (ep.get("samp_s") or 0)
        a_start = ec["t"]
        if a_start <= a_end:
            continue
        gaps.append(a_start - a_end)
        s0, s1 = sc["t0"], sc["t1"]
        sched_d.append(s1 - s0)
        j = bisect.bisect_right(out_t, s0) - 1
        u0, u1 = (outs[j]["t"], outs[j].get("t_end", outs[j]["t"])) if j >= 0 else (s0, s0)
        upd_d.append(u1 - u0)
        post = pdw_overlap(a_end, min(a_start, u0))
        parts["main thread: post-dispatch work"] += post
        parts["main thread: waiting for the older step's output"] += (
            overlap(a_end, a_start, -1e18, u0) - post
        )
        parts["main thread: update_from_output"] += overlap(a_end, a_start, u0, u1)
        parts["main thread: between update and schedule"] += overlap(a_end, a_start, u1, s0)
        parts["main thread: schedule() of the next step"] += overlap(a_end, a_start, s0, s1)
        parts["dispatch: schedule end -> worker starts the step"] += overlap(a_end, a_start, s1, 1e18)
    total = sum(gaps)
    print(f"== {name}: back-to-back gaps {len(gaps)}, {total:.0f} s, mean {st.mean(gaps):.2f} s "
          f"p50 {st.median(gaps):.2f} s")
    for k, v in sorted(parts.items(), key=lambda kv: -kv[1]):
        print(f"   {v:6.0f} s ({v / total:4.0%})  {k}")
    print(f"   schedule() per step mean {st.mean(sched_d):.3f} s p50 {st.median(sched_d):.3f}; "
          f"update_from_output mean {st.mean(upd_d):.3f} s p50 {st.median(upd_d):.3f}")
