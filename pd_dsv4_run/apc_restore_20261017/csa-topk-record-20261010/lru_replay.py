"""Stand-alone replay of the worker block-level LRU on a recorded top-k trace.

usage: lru_replay.py TRACE.npz [options]

Model (mirrors vllm/v1/unified_kv/worker_lru.py WorkerKVLRU, the reference of
the C++ implementation):
  * a request/layer namespace holds a set of resident logical pages; a page is
    ``page_size`` compressed tokens and is loaded or evicted as a whole;
  * pages at or beyond the prompt page count are decode-owned and always local;
  * a selected token misses iff its page is not resident (decided before this
    step's replacements, so a swap only helps later steps);
  * per step and layer: touch resident selected pages, then for each missed
    prompt page (ascending) pick the least-recently-used victim among resident
    prompt pages that are not selected, not protected (first ``sink`` pages and
    the last prompt page), ordered by (last_access, frequency, page);
  * the layer's replacements are accepted in batch-row order until ``cap``
    entries are used (one descriptor per layer and step); refused ones stay
    transient and only affect nothing else;
  * the initial resident set is the score_topk warm set (reciprocal-rank page
    scores of one top-k list, padded with the newest pages) of size
    ceil(ratio * prompt_pages).
When the trace carries the real remote mask the replay is scored against it.
"""
import argparse
import math
from collections import defaultdict

import numpy as np


def warm_set(first_topk, pages, budget):
    scores = defaultdict(float)
    for rank, tok in enumerate(first_topk):
        if tok >= 0 and tok // PAGE < pages:
            scores[tok // PAGE] += 1.0 / (rank + 1)
    chosen = sorted(scores, key=lambda p: (scores[p], -p), reverse=True)[:budget]
    chosen = list(chosen)
    for p in range(pages - 1, -1, -1):
        if len(chosen) >= budget:
            break
        if p not in chosen:
            chosen.append(p)
    return set(chosen)


class Ns:
    __slots__ = ("pp", "res", "last", "freq", "protected")

    def __init__(self, pp, resident, access, sink):
        self.pp = pp
        self.res = set(resident)
        self.last = {p: access for p in resident}
        self.freq = {p: 0 for p in resident}
        self.protected = set(range(min(sink, pp)))
        if pp > 0:
            self.protected.add(pp - 1)

    def resident(self, p):
        return p >= self.pp or p in self.res

    def plan(self, miss_pages, selected, access, pinned=()):
        # Victims: resident prompt pages that are not selected/protected/pinned.
        sel = set(selected)
        cand = sorted(
            (p for p in self.res if p not in sel and p not in self.protected
             and p not in pinned),
            key=lambda p: (self.last.get(p, 0), self.freq.get(p, 0), p),
        )
        i, remaps = 0, []
        for p in miss_pages:
            if p in pinned or p < 0 or p >= self.pp or p in self.protected:
                continue
            if i >= len(cand):
                continue
            remaps.append((cand[i], p))
            i += 1
        return remaps

    def touch(self, pages, access):
        for p in pages:
            if p in self.res:
                self.last[p] = access
                self.freq[p] = self.freq.get(p, 0) + 1

    def commit(self, victim, incoming, access):
        self.res.discard(victim)
        self.last.pop(victim, None)
        self.freq.pop(victim, None)
        self.res.add(incoming)
        self.last[incoming] = access
        self.freq[incoming] = self.freq.get(incoming, 0) + 1


def main():
    global PAGE
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--ratio", type=float, default=0.4)
    ap.add_argument("--sink", type=int, default=10)
    ap.add_argument("--cap", type=int, default=32, help="entries per layer-step; 0 = unlimited")
    ap.add_argument("--no-swap", action="store_true", help="static warm set, no replacement")
    ap.add_argument("--init", choices=["score_topk", "truth"], default="score_topk",
                    help="truth: seed resident pages from the step-0 remote mask")
    ap.add_argument("--pin-steps", type=int, default=0,
                    help="treat initial warm pages as pinned for the first N steps")
    ap.add_argument("--first", type=int, default=0, help="only the first N requests (0 = all)")
    args = ap.parse_args()
    PAGE = args.page_size

    d = np.load(args.trace)
    topk = d["topk"]; layers = d["layer_ids"]; prompt = d["prompt_len"]; seq = d["seq_len"]
    ratio_c = int(d["compress_ratio"])
    has_truth = "remote" in d.files
    remote = d["remote"] if has_truth else None
    row = d["row"] if "row" in d.files else np.tile(np.arange(topk.shape[0])[:, None], (1, topk.shape[1]))
    R, S, L, K = topk.shape
    if args.first:
        R = args.first
    pp = [math.ceil(math.ceil(int(prompt[r]) / ratio_c) / PAGE) for r in range(R)]
    budget = [max(1, min(p, math.ceil(p * args.ratio))) for p in pp]

    nsd = {}
    for l in range(L):
        for r in range(R):
            first = topk[r, 0, l]
            if args.init == "truth" and has_truth:
                valid = first >= 0
                pages0 = first[valid] // PAGE
                rem0 = remote[r, 0, l][valid]
                known_res = {int(p) for p in set(pages0[~rem0].tolist()) if p < pp[r]}
                known_non = {int(p) for p in set(pages0[rem0].tolist())}
                ws = set(known_res)
                rest = [p for p in warm_set(first, pp[r], budget[r]) if p not in known_non and p not in ws]
                for p in rest:
                    if len(ws) >= budget[r]:
                        break
                    ws.add(p)
                for p in range(pp[r] - 1, -1, -1):
                    if len(ws) >= budget[r]:
                        break
                    if p not in known_non:
                        ws.add(p)
            else:
                ws = warm_set(first, pp[r], budget[r])
            nsd[(l, r)] = Ns(pp[r], ws, int(seq[r, 0]), args.sink)
    warm0 = {k: set(v.res) for k, v in nsd.items()}

    tok_sel = np.zeros((S, L)); tok_miss = np.zeros((S, L))
    pg_sel = np.zeros((S, L)); pg_miss = np.zeros((S, L))
    t_miss = np.zeros((S, L))
    o_miss = np.zeros((S, L))
    tp = fp = fn = tn = 0
    per_req = np.zeros((R, 4))
    swaps = np.zeros((S, L)); plans = np.zeros((S, L))
    for s in range(S):
        order = sorted(range(R), key=lambda r: (row[r, s], r))
        for l in range(L):
            used = 0
            for r in order:
                ns = nsd[(l, r)]
                toks = topk[r, s, l]; valid = toks >= 0
                tk = toks[valid]; pages = tk // PAGE
                uniq = sorted(set(pages.tolist()))
                access = int(seq[r, s])
                miss_pages = [p for p in uniq if not ns.resident(p)]
                miss_set = set(miss_pages)
                is_miss = np.array([int(p) in miss_set for p in pages.tolist()])
                tok_sel[s, l] += len(tk); tok_miss[s, l] += is_miss.sum()
                pg_sel[s, l] += len(uniq); pg_miss[s, l] += len(miss_pages)
                if has_truth:
                    tr = remote[r, s, l][valid]
                    t_miss[s, l] += tr.sum()
                    tp += int((is_miss & tr).sum()); fp += int((is_miss & ~tr).sum())
                    fn += int((~is_miss & tr).sum()); tn += int((~is_miss & ~tr).sum())
                    per_req[r] += (is_miss.sum(), tr.sum(), (is_miss == tr).sum(), len(tk))
                cnt = np.bincount(pages[pages < ns.pp], minlength=ns.pp)
                o_miss[s, l] += cnt.sum() - np.sort(cnt)[::-1][: budget[r]].sum()
                ns.touch(uniq, access)
                if args.no_swap:
                    continue
                pinned = warm0[(l, r)] if s < args.pin_steps else ()
                remaps = ns.plan(miss_pages, uniq, access, pinned)
                plans[s, l] += len(remaps)
                for victim, incoming in remaps:
                    if args.cap and used >= args.cap:
                        break
                    ns.commit(victim, incoming, access)
                    used += 1
                    swaps[s, l] += 1

    def rate(a, b):
        return a.sum() / b.sum()

    print(f"requests {R}, steps {S}, layers {L}, page {PAGE}, ratio {args.ratio}, "
          f"cap {args.cap}, init {args.init}, no_swap {args.no_swap}")
    print(f"replay token miss {rate(tok_miss, tok_sel):.4f}   page miss {rate(pg_miss, pg_sel):.4f}")
    print(f"oracle token miss (best {args.ratio:.0%} pool re-chosen every step, "
          f"ignores swap limits) {rate(o_miss, tok_sel):.4f}")
    if has_truth:
        print(f"truth  token miss {rate(t_miss, tok_sel):.4f}")
        n = tp + fp + fn + tn
        print(f"token-level agreement {(tp + tn) / n:.4f}  (miss precision {tp / max(tp + fp, 1):.3f}, "
              f"recall {tp / max(tp + fn, 1):.3f})")
        print("per-step token miss (replay | truth):")
        for lo in range(0, S, 10):
            sl = slice(lo, lo + 10)
            print(f"  steps {lo:2d}-{lo + 9:2d}  {rate(tok_miss[sl], tok_sel[sl]):.4f} | {rate(t_miss[sl], tok_sel[sl]):.4f}")
    if has_truth and R > 1:
        bs = d["batch_size"]
        print("per request: active batch at its step 0 | replay miss | truth miss | agreement")
        for r in range(R):
            print(f"  req {r:2d}  bs {int(bs[r, 0]):2d}  {per_req[r, 0] / per_req[r, 3]:.4f}  "
                  f"{per_req[r, 1] / per_req[r, 3]:.4f}  {per_req[r, 2] / per_req[r, 3]:.4f}")
    print(f"accepted swaps per layer-step {swaps.mean():.1f}, planned {plans.mean():.1f}")
    print("per-layer token miss (replay" + (" | truth" if has_truth else "") + "):")
    for i in range(0, L, 1):
        a = tok_miss[:, i].sum() / tok_sel[:, i].sum()
        b = f" | {t_miss[:, i].sum() / tok_sel[:, i].sum():.4f}" if has_truth else ""
        print(f"  layer {layers[i]:2d}  {a:.4f}{b}")


if __name__ == "__main__":
    main()
