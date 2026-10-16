"""Hot-score page residency plus a token-granular miss buffer.

usage: tokbuf_sim.py TRACE.npz [SWAPS_PER_STEP=4]
Per request/layer: pool = ceil(0.4 * prompt_pages) pages of 16 compressed
tokens, initialised from the score_topk warm set; after each step up to 4
coldest resident pages are swapped for hotter non-resident ones (decayed
token-count score, selected pages may be evicted). Selected tokens that miss
the pool are fetched anyway; the token buffer keeps them for later steps:
  last  : exactly the previous step's miss tokens (size varies per step)
  lru-C : LRU over individual tokens, capacity C tokens
A token hits if its page is resident or the token is in the buffer; buffer
content is decided before this step's insertions, as page swaps are.
Memory assumes 584 B per compressed token per layer (one 16-token page is
9344 B), 21 CSA layers, 128 requests per decode GPU.
"""
import math
import sys
from collections import OrderedDict

import numpy as np

import lru_replay
from lru_replay import warm_set

PAGE = lru_replay.PAGE = 16
TOKEN_BYTES = 584
d = np.load(sys.argv[1])
topk = d["topk"]; prompt = d["prompt_len"]
KSWAP = int(sys.argv[2]) if len(sys.argv) > 2 else 4
R, S, L, K = topk.shape


def run(buf_mode=None, cap=0, k=None, decay=0.7, extra_tokens=0):
    k = KSWAP if k is None else k
    miss = sel = 0
    occ = []
    for r in range(R):
        pp = math.ceil(math.ceil(int(prompt[r]) / 4) / PAGE)
        B = max(1, min(pp, math.ceil(pp * 0.4) + extra_tokens // PAGE))
        for l in range(L):
            res = warm_set(topk[r, 0, l], pp, B)
            score = np.zeros(pp)
            last = set()
            lru = OrderedDict()
            for s in range(S):
                tk = topk[r, s, l]; tk = tk[tk >= 0]
                pages = tk // PAGE
                in_pool = np.array([p >= pp or p in res for p in pages.tolist()])
                missed = tk[~in_pool]
                if buf_mode == "last":
                    hit = np.array([t in last for t in missed.tolist()], bool)
                elif buf_mode == "lru":
                    hit = np.array([t in lru for t in missed.tolist()], bool)
                else:
                    hit = np.zeros(len(missed), bool)
                miss += int((~hit).sum()); sel += len(tk)
                # Buffer update with this step's fetched/used miss tokens.
                if buf_mode == "last":
                    last = set(missed.tolist())
                    occ.append(len(last))
                elif buf_mode == "lru":
                    for t in missed.tolist():
                        lru[t] = None
                        lru.move_to_end(t)
                    while len(lru) > cap:
                        lru.popitem(last=False)
                    occ.append(len(lru))
                cnt = np.bincount(pages[pages < pp], minlength=pp)
                score = decay * score + cnt
                inn = sorted((p for p in range(pp) if p not in res), key=lambda p: -score[p])
                out = sorted(res, key=lambda p: score[p])
                for a, b in zip(inn[:k], out[:k]):
                    if score[a] <= score[b]:
                        break
                    res.discard(b); res.add(a)
                if buf_mode:
                    # Tokens whose page was just swapped in no longer need a slot.
                    if buf_mode == "last":
                        last = {t for t in last if t // PAGE not in res}
                    else:
                        for t in [t for t in lru if t // PAGE in res]:
                            del lru[t]
    occ = np.array(occ) if occ else np.zeros(1)
    return miss / sel, occ


def mem(tokens):
    per_req = tokens * TOKEN_BYTES * 21
    return per_req / 2**20, per_req * 128 / 2**30


print("trace", sys.argv[1], f"swaps/step {KSWAP}")
pool_mb, pool_gb = mem(0.4 * 2800)
print(f"reference: page pool at ratio 0.4 ~ {0.4 * 2800:.0f} tokens/req-layer = "
      f"{pool_mb:.1f} MiB/request = {pool_gb:.2f} GiB per GPU at 128 requests")
m, _ = run()
print(f"hot-k only                                   miss {m:.4f}")
m, occ = run("last")
mb, gb = mem(occ.max())
print(f"hot-k + last-step miss tokens                miss {m:.4f}  buffer tokens mean {occ.mean():.0f} "
      f"p99 {np.percentile(occ, 99):.0f} max {occ.max()}  -> sized for max: {mb:.2f} MiB/req, {gb:.2f} GiB/GPU")
for cap in (64, 128, 256, 512):
    m, occ = run("lru", cap)
    mb, gb = mem(cap)
    m2, _ = run(extra_tokens=cap)
    print(f"hot-k + token LRU buffer C={cap:3d}             miss {m:.4f}  ({mb:.2f} MiB/req, {gb:.2f} GiB/GPU)"
          f" | same bytes added to the page pool instead: miss {m2:.4f}")
