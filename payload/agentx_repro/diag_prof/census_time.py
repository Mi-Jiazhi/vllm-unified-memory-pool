import glob, json, sys, datetime
run = sys.argv[1]
case = glob.glob(run + "/p64/*")[0]
st = sorted(json.loads(l)["metadata"]["request_start_ns"] / 1e9 for l in open(case + "/perf_out/aiperf/profile_export.jsonl") if '"profiling"' in l)
w0 = st[0]
steps = sorted((json.loads(l) for f in glob.glob(run + "/diag/step_*.jsonl") for l in open(f) if l.strip()), key=lambda s: s["t"])
tok = [s for s in steps if s["tok"] > 0]
t_start = tok[0]["t"]
print(f"window starts at +{(w0 - t_start)/60:.1f} min after the first token step")
b = {}
for s in tok:
    k = int((s["t"] - t_start) // 300)
    b.setdefault(k, []).append(s)
for k in sorted(b):
    v = b[k]
    print(f"  +{5*k:3d}-{5*k+5:3d} min  steps {len(v):3d}  schedule() {1e3*sum(x['sched_s'] for x in v)/len(v):5.0f} ms  update_from_output() {1e3*sum((x.get('upd_s') or 0) for x in v)/len(v):5.0f} ms  waiting {sum(x['wait'] for x in v)/len(v):4.1f} running {sum(x['run'] for x in v)/len(v):4.1f}")
