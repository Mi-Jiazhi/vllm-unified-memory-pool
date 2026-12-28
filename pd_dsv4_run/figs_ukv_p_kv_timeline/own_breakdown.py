"""What prefill's own KV on P is made of, from the census and the request timeline.

Per census sample (exact): blocks held by loading / loaded / running requests and the
ownerless rest (pins). Per request (ukvreq): prompt, prefix hit (local + ext) and computed
tokens. The persistent KV of t tokens is one C4A bundle block per 64 tokens plus one
full-region block (C128A main + C4 indexer K) per 256 tokens, so a state's held blocks
split into "prefix hit", "computed so far" and the transient rest (SWA, compressor
state, in-flight chunk reservations).

Usage: own_breakdown.py RUN [A B]
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fit import intervals, load  # noqa: E402

TOTAL = 70_677
BLOCK_BYTES = 299_520
REGION_BYTES = {"c4a": 146_880, "full": 157_248}
STATES = ("loading", "loaded", "running")


def persistent(tokens):
    tokens = np.asarray(tokens, float)
    return np.ceil(tokens / 64), np.ceil(tokens / 256)


def main():
    run = Path(sys.argv[1])
    a = float(sys.argv[2]) if len(sys.argv) > 2 else 300
    b = float(sys.argv[3]) if len(sys.argv) > 3 else 1800
    reqs, census, _, steps = load(run)
    t0 = json.load(open(run / "summary.json"))["window"]["profiling_start"]
    census = [c for c in census if a <= c["t"] - t0 < b]
    times = np.array([c["t"] for c in census])

    held = {s: np.array([sum(c["held"].get(s, {}).values()) for c in census], float)
            for s in STATES + ("waiting", "fin_warm", "fin_cold")}
    nreq = {s: np.array([c["requests"].get(s, 0) for c in census], float) for s in held}
    free = np.array([sum(c["free"].values()) for c in census], float)
    pins = TOTAL - free - sum(held.values())

    # Requests in each state at each census time.
    ivs = [(s, x, y, r) for r in reqs for s, x, y in intervals(r) if s in STATES]
    agg = {s: {k: np.zeros(len(times)) for k in
               ("n", "prompt", "hit", "computed", "c4a_hit", "full_hit", "c4a_all", "full_all",
                "c4a_done", "full_done")} for s in STATES}
    for s, x, y, r in ivs:
        m = (times >= x) & (times < y)
        if not m.any():
            continue
        hit = r.get("local", 0) + r.get("ext", 0)
        p = r["prompt"]
        c4h, fh = persistent(hit)
        c4p, fp = persistent(p)
        g = agg[s]
        g["n"][m] += 1
        g["prompt"][m] += p
        g["hit"][m] += hit
        g["computed"][m] += r.get("computed", 0)
        g["c4a_hit"][m] += c4h
        g["full_hit"][m] += fh
        g["c4a_all"][m] += c4p
        g["full_all"][m] += fp
        if s == "running":
            # Computed-so-far, linear in time between first and last compute step.
            fc, lc = r.get("first_compute"), r.get("last_compute")
            span = max((lc or fc) - fc, 1e-9) if fc else 1e-9
            frac = np.clip((times[m] - fc) / span, 0, 1) if fc and lc and lc > fc else 1.0
            done = hit + frac * r.get("computed", 0)
            c4d, fd = persistent(done)
            g["c4a_done"][m] += c4d
            g["full_done"][m] += fd

    out = {"run": run.name, "census_n": len(census), "states": {}}
    for s in STATES:
        g = agg[s]
        h = held[s]
        out["states"][s] = {
            "held_mean": float(h.mean()),
            "held_pct": float(100 * h.mean() / TOTAL),
            "census_reqs_mean": float(nreq[s].mean()),
            "trace_reqs_mean": float(g["n"].mean()),
            "prompt_per_req": float(g["prompt"].sum() / max(g["n"].sum(), 1)),
            "hit_per_req": float(g["hit"].sum() / max(g["n"].sum(), 1)),
            "computed_per_req": float(g["computed"].sum() / max(g["n"].sum(), 1)),
            "model_hit_c4a": float(g["c4a_hit"].mean()),
            "model_hit_full": float(g["full_hit"].mean()),
            "model_prompt_c4a": float(g["c4a_all"].mean()),
            "model_prompt_full": float(g["full_all"].mean()),
            "model_done_c4a": float(g["c4a_done"].mean()),
            "model_done_full": float(g["full_done"].mean()),
        }
    out["pins_mean"] = float(pins.mean())
    out["waiting_mean"] = float(held["waiting"].mean())
    out["free_mean"] = float(free.mean())
    out["own_mean"] = float(sum(held[s].mean() for s in STATES) + held["waiting"].mean()
                            + pins.mean())

    # Little's law per state: mean count, mean duration, completion rate.
    win = [r for r in reqs if "finished" in r and a <= r["finished"] - t0 < b]
    dur = {"loading": [], "loaded": [], "running": []}
    for r in win:
        for s, x, y in intervals(r):
            if s in dur:
                dur[s].append(y - x)
    out["finished_per_s"] = len(win) / (b - a)
    out["duration_mean_s"] = {s: float(np.mean(v)) if v else 0.0 for s, v in dur.items()}
    out["frac_with_load"] = float(np.mean(["load_admit" in r for r in win]))
    out["prompt_mean"] = float(np.mean([r["prompt"] for r in win]))
    out["hit_mean"] = float(np.mean([r.get("local", 0) + r.get("ext", 0) for r in win]))
    out["computed_mean"] = float(np.mean([r.get("computed", 0) for r in win]))

    steps = [s for s in steps if a <= s["t"] - t0 < b]
    out["step_tokens_mean"] = float(np.mean([s["tokens"] for s in steps])) if steps else 0.0
    out["bytes_efficiency"] = {k: v / BLOCK_BYTES for k, v in REGION_BYTES.items()}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
