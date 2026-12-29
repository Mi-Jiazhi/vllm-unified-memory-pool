import glob, json, sys, collections, re
run, t0, t1, raw = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
steps = [json.loads(l) for f in glob.glob(run + "/diag/step_*.jsonl") for l in open(f) if l.strip()]
win = [s for s in steps if t0 <= s["t"] <= t1]
tok = [s for s in win if s["tok"] > 0]
print(f"census steps in sampling window: {len(win)} (with tokens {len(tok)}); "
      f"sched_s sum {sum(s['sched_s'] for s in win):.1f}s mean {sum(s['sched_s'] for s in tok)/len(tok)*1e3:.0f}ms; "
      f"upd_s sum {sum(s.get('upd_s',0) or 0 for s in win):.1f}s mean {sum(s.get('upd_s',0) or 0 for s in tok)/len(tok)*1e3:.0f}ms")
paths = collections.Counter()
for line in open(raw, errors="replace"):
    stack, _, n = line.rstrip("\n").rpartition(" ")
    if "MainThread" not in stack.split(";")[0] or "aggregate (" not in stack or "warm_metadata" not in stack:
        continue
    frames = [re.sub(r" \(.*?([^/]+\.py):\d+\)", r" [\1]", f) for f in stack.split(";")]
    i = next(k for k, f in enumerate(frames) if f.startswith("aggregate [warm_metadata"))
    paths[" <- ".join(reversed(frames[max(0, i - 5):i + 1]))] += int(n)
for p, n in paths.most_common(3):
    print(f"{n:6d}  {p}")
