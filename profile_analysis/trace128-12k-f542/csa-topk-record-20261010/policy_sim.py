"""Compare residency policies on a recorded top-k trace (token miss rate).

usage: policy_sim.py TRACE.npz [PAGE_SIZE=16]
Budgets are byte-equivalent across page sizes: the pool is ratio x prompt
tokens, the protected sink is the first 160 compressed tokens, and swap /
retain limits are stated in 16-token pages and scaled to the page size.
All policies start from the same score_topk warm set (see lru_replay.py) with
pool = ceil(ratio * prompt_pages) pages per request/layer; decode-owned pages
are always local; a step's misses are decided before that step's swaps.
  lru        : current worker LRU (selected pages can never be victims)
  hot-k      : per-page decayed token-count score; after each step swap up to k
               coldest residents (selected or not) for hotter non-residents
  retain     : lru plus a staging cache that keeps last step's fetched pages
  oracle     : best pool re-chosen every step (bound, ignores swap limits)
"""
import math
import sys

import numpy as np

from lru_replay import Ns, warm_set
import lru_replay

PAGE = lru_replay.PAGE = int(sys.argv[2]) if len(sys.argv) > 2 else 16
SCALE = 16 // PAGE if PAGE <= 16 else 1
SCALE_DOWN = PAGE // 16 if PAGE > 16 else 1
SINK = 160 // PAGE


def pages16(n):
    """n pages of 16 tokens expressed in pages of PAGE tokens (at least 1)."""
    return max(1, n * SCALE // SCALE_DOWN)
d = np.load(sys.argv[1])
topk = d["topk"]; prompt = d["prompt_len"]; seq = d["seq_len"]
R, S, L, K = topk.shape


def run(policy, ratio=0.4, k=8, decay=0.7, retain_max=None):
    miss = sel = 0
    for r in range(R):
        pp = math.ceil(math.ceil(int(prompt[r]) / 4) / PAGE)
        B = max(1, min(pp, math.ceil(pp * ratio)))
        for l in range(L):
            res = warm_set(topk[r, 0, l], pp, B)
            ns = Ns(pp, res, int(seq[r, 0]), SINK)
            score = np.zeros(pp)
            retained = set()
            for s in range(S):
                tk = topk[r, s, l]; tk = tk[tk >= 0]
                pages = tk // PAGE
                cnt = np.bincount(pages[pages < pp], minlength=pp)
                if policy == "oracle":
                    m = cnt.sum() - np.sort(cnt)[::-1][:B].sum()
                else:
                    resident = ns.res if policy != "hot" else res
                    ok = np.zeros(pp, bool); ok[list(resident)] = True
                    if policy == "retain":
                        ok[list(retained)] = True
                    m = int(cnt[~ok].sum())
                miss += m; sel += len(tk)
                uniq = sorted(set(pages.tolist()))
                access = int(seq[r, s])
                if policy in ("lru", "retain"):
                    missp = [p for p in uniq if not ns.resident(p)]
                    ns.touch(uniq, access)
                    for v, i in ns.plan(missp, uniq, access)[: pages16(4)]:
                        ns.commit(v, i, access)
                    if policy == "retain":
                        new = [p for p in missp if p < pp and p not in ns.res]
                        if retain_max is not None:
                            new = sorted(new, key=lambda p: -cnt[p])[: pages16(retain_max)]
                        retained = set(new)
                elif policy == "hot":
                    score = decay * score + cnt
                    inn = sorted((p for p in range(pp) if p not in res), key=lambda p: -score[p])
                    out = sorted(res, key=lambda p: score[p])
                    kk = pages16(k)
                    for a, b in zip(inn[:kk], out[:kk]):
                        if score[a] <= score[b]:
                            break
                        res.discard(b); res.add(a)
    return miss / sel


print("trace", sys.argv[1], "page", PAGE, "tokens")
print(f"  lru (<=4 16-token swaps/step, current) {run('lru'):.4f}")
for k in (4, 8, 16, 32):
    print(f"  hot score, <= {k:2d} 16-tok swaps/req-step {run('hot', k=k):.4f}")
print(f"  lru + retain last step's fetched pages  {run('retain'):.4f}")
print(f"  lru + retain hottest 16 fetched pages   {run('retain', retain_max=16):.4f}")
for ratio in (0.5, 0.6):
    print(f"  lru, ratio {ratio}                         {run('lru', ratio=ratio):.4f}")
    print(f"  hot-8, ratio {ratio}                       {run('hot', ratio=ratio):.4f}")
print(f"  oracle (bound)                          {run('oracle'):.4f}")
