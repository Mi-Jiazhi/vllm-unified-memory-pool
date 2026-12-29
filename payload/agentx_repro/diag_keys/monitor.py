"""Last-N-minutes view of a running AgentX diag dir: call timings, steps, GC."""

import collections
import glob
import json
import sys
import time

run = sys.argv[1]
minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0


def load(kind):
    return [
        json.loads(line)
        for f in glob.glob(f"{run}/diag/{kind}_*.jsonl")
        for line in open(f)
        if line.strip()
    ]


now = time.time()
since = now - 60 * minutes
for kind in ("keys_ev", "keys_perm", "keys_pin", "keys_rst"):
    recs = [r for r in load(kind) if r["t"] > since]
    if not recs:
        continue
    spent = sorted(r["s"] for r in recs)
    total = sum(spent)
    cpu = sum(r.get("cpu", 0.0) for r in recs)
    print(
        f"{kind:9s} n={len(recs):5d} mean={1e3 * total / len(recs):6.1f}ms "
        f"p50={1e3 * spent[len(spent) // 2]:6.1f} p90={1e3 * spent[int(0.9 * (len(spent) - 1))]:6.1f} "
        f"max={1e3 * spent[-1]:6.1f} cpu/wall={cpu / max(total, 1e-9):.2f}"
    )
steps = [r for r in load("why_step") if r["t0"] > since and r["tok"] > 0]
outs = [r for r in load("why_out") if r["t"] > since and r.get("tok", 0) > 0]
pdws = [r for r in load("why_pdw") if r["t0"] > since]
n = max(len(steps), 1)
print(
    f"token steps={len(steps)} schedule mean={sum(r['t1'] - r['t0'] for r in steps) / n:.3f}s "
    f"update mean={sum(r['t_end'] - r['t'] for r in outs) / max(len(outs), 1):.3f}s "
    f"pdw n={len(pdws)} total={sum(r['t1'] - r['t0'] for r in pdws):.1f}s "
    f"per token step={sum(r['t1'] - r['t0'] for r in pdws) / n:.3f}s"
)
gc = [r for r in load("keys_gc") if r["t"] > since]
by_gen = collections.defaultdict(list)
for r in gc:
    by_gen[r["gen"]].append(r["s"])
for gen, spent in sorted(by_gen.items()):
    print(f"gc gen{gen}: n={len(spent)} total={sum(spent):.2f}s max={1e3 * max(spent):.0f}ms")
