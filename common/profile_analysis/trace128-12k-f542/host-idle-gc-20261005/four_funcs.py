"""Break down four host-side pre-forward functions in a vLLM decode trace.

For each ProfilerStep on the model thread:
  - inclusive time of each target frame
  - python frame count inside it (probe cost ~1us/frame)
  - CUDA runtime calls inside it (count, total dur, sync calls)
  - self-time top-N leaf frames inside it
  - GPU idle intervals in the step and which target was on the host at that time
"""

import collections
import gzip
import json
import sys

TARGETS = [
    "gpu_model_runner.py(1402): _update_states",
    "gpu_model_runner.py(2189): _prepare_inputs",
    "gpu_model_runner.py(2604): _build_attention_metadata",
    "worker_placement.py(616): prepare_unified_kv_writeback_step",
]
SYNC_NAMES = ("Synchronize", "cudaStreamWaitEvent", "cudaEventQuery")


def load(path):
    with gzip.open(path) as f:
        return json.load(f)["traceEvents"]


def self_times(evs):
    """evs: python_function events of one tid sorted by ts. Returns {name: self}."""
    out = collections.Counter()
    cnt = collections.Counter()
    stack = []
    for e in evs:
        s, d = e["ts"], e["dur"]
        while stack and stack[-1][0] <= s:
            end, name, child, dur = stack.pop()
            out[name] += dur - child
        if stack:
            stack[-1][2] += d
        stack.append([s + d, e["name"], 0.0, d])
        cnt[e["name"]] += 1
    while stack:
        end, name, child, dur = stack.pop()
        out[name] += dur - child
    return out, cnt


def main(path, topn=12):
    ev = [e for e in load(path) if e.get("ph") == "X"]
    steps = [e for e in ev if e["name"].startswith("ProfilerStep#")]
    tid = max({e["tid"] for e in steps},
              key=lambda t: sum(s["dur"] for s in steps if s["tid"] == t))
    steps = sorted((s for s in steps if s["tid"] == tid), key=lambda e: e["ts"])
    main_py = sorted((e for e in ev if e["tid"] == tid and e.get("cat") == "python_function"),
                     key=lambda e: (e["ts"], -e["dur"]))
    main_rt = sorted((e for e in ev if e["tid"] == tid and e.get("cat") == "cuda_runtime"),
                     key=lambda e: e["ts"])
    main_drv = [e for e in ev if e["tid"] == tid and e.get("cat") == "cuda_driver"]
    gpu = sorted((e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")),
                 key=lambda e: e["ts"])

    def within(lst, a, b):
        return [e for e in lst if a <= e["ts"] and e["ts"] + e["dur"] <= b]

    agg = {t: collections.defaultdict(float) for t in TARGETS}
    agg_self = {t: collections.Counter() for t in TARGETS}
    agg_rt = {t: collections.Counter() for t in TARGETS}
    agg_rtn = {t: collections.Counter() for t in TARGETS}
    gpu_idle_by = collections.Counter()
    nsteps = len(steps)
    for st in steps:
        t0, t1 = st["ts"], st["ts"] + st["dur"]
        print(f"\n== {st['name']} len={st['dur']/1e3:.2f}ms")
        spans = {}
        for t in TARGETS:
            inst = [e for e in main_py if t in e["name"] and t0 <= e["ts"] <= t1]
            # keep outermost instances only
            inst.sort(key=lambda e: e["ts"])
            outer, last_end = [], -1
            for e in inst:
                if e["ts"] >= last_end:
                    outer.append(e)
                    last_end = e["ts"] + e["dur"]
            spans[t] = [(e["ts"], e["ts"] + e["dur"]) for e in outer]
            incl = sum(b - a for a, b in spans[t])
            frames = rt = 0
            rtdur = 0.0
            for a, b in spans[t]:
                inner = within(main_py, a, b)
                frames += len(inner)
                so, _ = self_times(inner)
                agg_self[t].update(so)
                r = within(main_rt, a, b)
                rt += len(r)
                for x in r:
                    agg_rt[t][x["name"]] += x["dur"]
                    agg_rtn[t][x["name"]] += 1
                    rtdur += x["dur"]
            agg[t]["incl"] += incl
            agg[t]["frames"] += frames
            agg[t]["rt"] += rt
            agg[t]["rtdur"] += rtdur
            rel = [(a - t0) / 1e3 for a, _ in spans[t]]
            print(f"  {t.split(': ')[1]:<40} n={len(spans[t])} at={','.join(f'{r:.1f}' for r in rel)}ms "
                  f"incl={incl/1e3:6.2f}ms frames={frames:6d} cuda_rt={rt:4d} ({rtdur/1e3:.2f}ms)")
        # GPU idle intervals within step
        busy_iv = []
        for g in gpu:
            a, b = max(g["ts"], t0), min(g["ts"] + g["dur"], t1)
            if b > a:
                busy_iv.append((a, b))
        busy_iv.sort()
        merged = []
        for a, b in busy_iv:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        gaps, cur = [], t0
        for a, b in merged:
            if a > cur:
                gaps.append((cur, a))
            cur = max(cur, b)
        if cur < t1:
            gaps.append((cur, t1))
        tot = sum(b - a for a, b in gaps)
        print(f"  gpu idle total={tot/1e3:.2f}ms; gaps>=100us:")
        for a, b in gaps:
            # attribute each gap's overlap to targets
            for t in TARGETS:
                for sa, sb in spans[t]:
                    ov = min(b, sb) - max(a, sa)
                    if ov > 0:
                        gpu_idle_by[t] += ov
            if b - a < 100:
                continue
            # which main-thread frames are active at the middle of the gap (deepest 4)
            mid = (a + b) / 2
            act = [e for e in main_py if e["ts"] <= mid <= e["ts"] + e["dur"]]
            act.sort(key=lambda e: e["ts"])
            names = [e["name"].split("/")[-1][:60] for e in act[-4:]]
            print(f"    +{(a-t0)/1e3:6.2f}ms dur={(b-a)/1e3:5.2f}ms  host: {' > '.join(names)}")

    print(f"\n==== per-step averages over {nsteps} steps ====")
    for t in TARGETS:
        a = agg[t]
        print(f"\n{t}\n  incl={a['incl']/nsteps/1e3:.2f}ms frames={a['frames']/nsteps:.0f} "
              f"(probe ~{a['frames']/nsteps/1e3:.2f}ms) cuda_rt={a['rt']/nsteps:.0f} "
              f"({a['rtdur']/nsteps/1e3:.2f}ms)  gpu_idle_overlap={gpu_idle_by[t]/nsteps/1e3:.2f}ms")
        print("  cuda runtime:")
        for n, d in agg_rt[t].most_common(6):
            print(f"    {n:<40} n={agg_rtn[t][n]/nsteps:6.1f}/step  {d/nsteps/1e3:6.3f}ms/step")
        print("  top self-time frames:")
        for n, d in agg_self[t].most_common(topn):
            print(f"    {d/nsteps/1e3:6.3f}ms  {n[-110:]}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12)
