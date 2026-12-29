import glob, json, sys
for arg in sys.argv[1:]:
    name, run = arg.split("=", 1)
    case = glob.glob(run + "/p64/*")[0]
    st = sorted(json.loads(l)["metadata"]["request_start_ns"] / 1e9 for l in open(case + "/perf_out/aiperf/profile_export.jsonl") if '"profiling"' in l)
    w0, w1 = st[0], st[-1]
    steps = [json.loads(l) for f in glob.glob(run + "/diag/step_*.jsonl") for l in open(f) if l.strip()]
    tok = [s for s in steps if w0 <= s["t"] <= w1 and s["tok"] > 0]
    why = bool(glob.glob(run + "/diag/why_step_*.jsonl"))
    sched = sum(s["sched_s"] for s in tok); upd = sum(s.get("upd_s") or 0 for s in tok)
    print(f"{name:6s} diag_why={'on ' if why else 'off'} token steps={len(tok):4d}  schedule() mean {1e3*sched/len(tok):5.0f} ms (sum {sched:4.0f}s)  update_from_output() mean {1e3*upd/len(tok):5.0f} ms (sum {upd:4.0f}s)")
