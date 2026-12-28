"""Fit per-state block cost (blocks per prompt token + per request) from KV census samples
against request state intervals reconstructed from ukvreq traces. Usage: fit.py RUN [RUN...]"""
import json, sys
import numpy as np
from pathlib import Path

STATES = ("loading", "loaded", "running", "fin_warm", "fin_cold")

def intervals(r):
    """(state, start, end) for one ukvreq record."""
    out = []
    end_all = r.get("freed")
    if "load_admit" in r and "load_done" in r:
        out.append(("loading", r["load_admit"], r["load_done"]))
        if "first_compute" in r:
            out.append(("loaded", r["load_done"], r["first_compute"]))
    start_run = r.get("first_compute") or r.get("compute_admit")
    if start_run is not None and "finished" in r:
        out.append(("running", start_run, r["finished"]))
    if "finished" in r and "warm_release" in r:
        out.append(("fin_warm", r["finished"], r["warm_release"]))
        if end_all:
            out.append(("fin_cold", r["warm_release"], end_all))
    elif "finished" in r and end_all:
        out.append(("fin_warm", r["finished"], end_all))
    return out

def load(run):
    reqs, census, sched, steps = [], [], [], []
    for log in sorted(Path(run).glob("pair_*/p*/*/prefill.log")):
        for line in open(log, errors="replace"):
            for tag, dst in (("ukvreq", reqs), ("ukvkv", census), ("ukvsched", sched), ("ukvstep", steps)):
                i = line.find(f"] {tag} ")
                if i >= 0:
                    dst.append(json.loads(line[i + len(tag) + 3:]))
                    break
    return reqs, census, sched, steps

def features(reqs, times):
    """X[t, state] = (sum prompt tokens, count) of requests in state at time t."""
    ivs = [(s, a, b, r["prompt"]) for r in reqs for s, a, b in intervals(r)]
    X = np.zeros((len(times), len(STATES), 2))
    for s, a, b, p in ivs:
        k = STATES.index(s)
        for j, t in enumerate(times):
            if a <= t < b:
                X[j, k, 0] += p
                X[j, k, 1] += 1
    return X

if __name__ == "__main__":
    rows, ys = [], []
    for run in sys.argv[1:]:
        reqs, census, _, _ = load(run)
        t0 = json.load(open(Path(run) / "summary.json"))["window"]["profiling_start"]
        census = [c for c in census if 300 <= c["t"] - t0 < 1800]
        times = [c["t"] for c in census]
        X = features(reqs, times)
        for j, c in enumerate(census):
            rows.append(X[j]); ys.append([sum(c["held"].get(s, {}).values()) for s in STATES])
    X = np.array(rows); Y = np.array(ys)
    coef = {}
    for k, s in enumerate(STATES):
        A = X[:, k, :]
        sol, *_ = np.linalg.lstsq(A, Y[:, k], rcond=None)
        pred = A @ sol
        r2 = 1 - ((Y[:, k] - pred) ** 2).sum() / ((Y[:, k] - Y[:, k].mean()) ** 2).sum()
        coef[s] = sol.tolist()
        print(f"{s:9s} blocks = {sol[0]*1000:6.2f}/1K prompt tok + {sol[1]:7.1f}/req   R2={r2:.3f}  mean held {Y[:,k].mean():7.0f}  mean err {np.abs(Y[:,k]-pred).mean():6.0f}")
    json.dump(coef, open(Path(__file__).with_name("coef.json"), "w"))
    print("samples", len(Y))
