"""Token buffer with neighbour prefetch, on top of hot-score page residency.

usage: nb_prefetch_sim.py TRACE.npz [SWAPS_PER_STEP=4]
Same model as buf_policy_sim.py. After each step the buffer also receives the
neighbours (within +-W, W in {1, 2}, or +1 only) of every missed token. Only
neighbours inside a page that was fetched this step (a missed page) are taken,
so prefetch adds no fetch traffic, only buffer slots. A prefetched token that
has not been selected yet ranks below every selected token (LRU: timestamp
s - 0.5; LRFU: score 0.5 instead of 1), so it only occupies spare capacity.
"""
import math
import sys

import numpy as np

import lru_replay
from lru_replay import warm_set

PAGE = lru_replay.PAGE = 16
d = np.load(sys.argv[1])
topk = d["topk"]; prompt = d["prompt_len"]
KSWAP = int(sys.argv[2]) if len(sys.argv) > 2 else 4
R, S, L, K = topk.shape
DECAY = 0.7


def run(policy, cap, offsets, lowest=False):
    miss = sel = pf_hits = 0
    for r in range(R):
        pp = math.ceil(math.ceil(int(prompt[r]) / 4) / PAGE)
        B = max(1, math.ceil(pp * 0.4))
        for l in range(L):
            res = warm_set(topk[r, 0, l], pp, B)
            score = np.zeros(pp)
            buf = {}          # token -> (value, step) ; value = lru stamp or lrfu score
            prefetched = set()
            for s in range(S):
                tk = topk[r, s, l]; tk = tk[tk >= 0]
                pages = tk // PAGE
                in_pool = np.array([p >= pp or p in res for p in pages.tolist()])
                missed = tk[~in_pool].tolist()
                for t in missed:
                    if t in buf:
                        if t in prefetched:
                            pf_hits += 1
                    else:
                        miss += 1
                sel += len(tk)

                def val(t):
                    v, st = buf[t]
                    return v * DECAY ** (s - st) if policy == "lrfu" else v
                for t in missed:
                    prefetched.discard(t)
                    if policy == "lru":
                        buf[t] = (s, s)
                    else:
                        buf[t] = (val(t) + 1.0 if t in buf else 1.0, s)
                miss_pages = {t // PAGE for t in missed}
                sel_set = set(tk.tolist())
                for t in missed:
                    for o in offsets:
                        n = t + o
                        if n < 0 or n // PAGE not in miss_pages or n in buf or n in sel_set:
                            continue
                        if lowest:
                            buf[n] = (s - 1e6, s) if policy == "lru" else (1e-9, s)
                        else:
                            buf[n] = (s - 0.5, s) if policy == "lru" else (0.5, s)
                        prefetched.add(n)
                if len(buf) > cap:
                    keep = sorted(buf, key=val)[len(buf) - cap:]
                    buf = {t: buf[t] for t in keep}
                    prefetched &= set(buf)
                cnt = np.bincount(pages[pages < pp], minlength=pp)
                score = 0.7 * score + cnt
                inn = sorted((p for p in range(pp) if p not in res), key=lambda p: -score[p])
                out = sorted(res, key=lambda p: score[p])
                for a, b in zip(inn[:KSWAP], out[:KSWAP]):
                    if score[a] <= score[b]:
                        break
                    res.discard(b); res.add(a)
                buf = {t: v for t, v in buf.items() if t // PAGE not in res}
                prefetched &= set(buf)
    return miss / sel, pf_hits / sel


if __name__ == "__main__" and len(sys.argv) > 3 and sys.argv[3] == "lowest":
    print("trace", sys.argv[1], "prefetch strictly lowest priority")
    for policy in ("lru", "lrfu"):
        for cap in (128, 256, 512):
            cells = [f"{run(policy, cap, offs, lowest=True)[0]:.4f}" for _, offs in
                     [("none", ()), ("+-1", (-1, 1)), ("+-2", (-2, -1, 1, 2))]]
            print(f"  {policy:4s} C={cap:3d}  none {cells[0]}  +-1 {cells[1]}  +-2 {cells[2]}")
    sys.exit(0)
print("trace", sys.argv[1], f"page swaps/step {KSWAP}")
variants = [("none", ()), ("+1", (1,)), ("+-1", (-1, 1)), ("+-2", (-2, -1, 1, 2))]
for policy in ("lru", "lrfu"):
    print(f"buffer policy {policy}: miss rate (share of selections hit via a prefetched token)")
    print(f"{'C':>5} " + " ".join(f"{name:>17}" for name, _ in variants))
    for cap in (64, 128, 256, 512):
        cells = []
        for name, offs in variants:
            m, h = run(policy, cap, offs)
            cells.append(f"{m:.4f} ({h:.3f})")
        print(f"{cap:>5} " + " ".join(f"{c:>17}" for c in cells))
m, h = run("lru", 10**6, ())
m2, h2 = run("lru", 10**6, (-2, -1, 1, 2))
print(f"unlimited buffer: no prefetch {m:.4f}; +-2 prefetch {m2:.4f}")
