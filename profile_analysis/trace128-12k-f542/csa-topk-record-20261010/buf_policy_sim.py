"""Token-buffer replacement policies on top of hot-score page residency.

usage: buf_policy_sim.py TRACE.npz [SWAPS_PER_STEP=4]
Page side as in tokbuf_sim.py (ratio-0.4 pool, hot score, k swaps per step).
Buffer side: after each step, this step's missed tokens are inserted and the
buffer is trimmed to C tokens by evicting the lowest-ranked entries:
  lru     : oldest last selection
  lfu     : fewest selections so far (history kept for every token), ties LRU
  lrfu-x  : exponentially decayed selection count, score = sum x^(now - t)
  opt     : farthest next selection (clairvoyant bound, uses the future trace)
Tokens whose page has become resident leave the buffer.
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
INF = 10**9


def run(policy, cap, decay=0.7):
    miss = sel = 0
    for r in range(R):
        pp = math.ceil(math.ceil(int(prompt[r]) / 4) / PAGE)
        B = max(1, math.ceil(pp * 0.4))
        for l in range(L):
            rows = [topk[r, s, l][topk[r, s, l] >= 0] for s in range(S)]
            uses = {}
            for s, tk in enumerate(rows):
                for t in tk.tolist():
                    uses.setdefault(t, []).append(s)
            res = warm_set(topk[r, 0, l], pp, B)
            score = np.zeros(pp)
            buf = set()
            last, freq, dec = {}, {}, {}
            for s, tk in enumerate(rows):
                pages = tk // PAGE
                in_pool = np.array([p >= pp or p in res for p in pages.tolist()])
                missed = tk[~in_pool].tolist()
                miss += sum(1 for t in missed if t not in buf); sel += len(tk)
                for t in tk.tolist():
                    last[t] = s
                    freq[t] = freq.get(t, 0) + 1
                    dec[t] = dec.get(t, (0.0, s))[0] * decay ** (s - dec.get(t, (0.0, s))[1]) + 1.0, s
                buf.update(missed)
                if len(buf) > cap:
                    if policy == "lru":
                        key = lambda t: last[t]
                    elif policy == "lfu":
                        key = lambda t: (freq[t], last[t])
                    elif policy == "lrfu":
                        key = lambda t: dec[t][0] * decay ** (s - dec[t][1])
                    elif policy == "opt":
                        def key(t):
                            nxt = next((u for u in uses[t] if u > s), INF)
                            return -nxt
                    buf = set(sorted(buf, key=key)[len(buf) - cap:])
                cnt = np.bincount(pages[pages < pp], minlength=pp)
                score = 0.7 * score + cnt
                inn = sorted((p for p in range(pp) if p not in res), key=lambda p: -score[p])
                out = sorted(res, key=lambda p: score[p])
                for a, b in zip(inn[:KSWAP], out[:KSWAP]):
                    if score[a] <= score[b]:
                        break
                    res.discard(b); res.add(a)
                buf = {t for t in buf if t // PAGE not in res}
    return miss / sel


print("trace", sys.argv[1], f"page swaps/step {KSWAP}")
pols = [("lru", None), ("lfu", None), ("lrfu-0.5", 0.5), ("lrfu-0.7", 0.7),
        ("lrfu-0.9", 0.9), ("opt", None)]
print(f"{'C':>5} " + " ".join(f"{p:>9}" for p, _ in pols))
for cap in (64, 128, 256):
    vals = [run(p.split("-")[0], cap, dc if dc else 0.7) for p, dc in pols]
    print(f"{cap:>5} " + " ".join(f"{v:9.4f}" for v in vals))
