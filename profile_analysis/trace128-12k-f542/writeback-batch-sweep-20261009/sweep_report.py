"""Miss rate per writeback batch size, full real batch, by generated tokens.

usage: sweep_report2.py LABEL=RUN_DIR ...   (per-request recorder output)
generated tokens = seq_len - prompt_len, so runs whose windows land at
different decode progress are compared at equal progress.
"""
import glob, json, re, sys
import numpy as np

GEN_EDGES = [0, 250, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4500]


def load(run, rank=4):
    L = {}
    for p in glob.glob(f"{run}/miss-rate/rank{rank}/*.json"):
        d = json.load(open(p))
        L[int(re.search(r"layers\.(\d+)\.", d["layer"]).group(1))] = d
    ks = sorted(L)
    d0 = L[ks[0]]
    c = np.stack([np.array(L[k]["counts"]) for k in ks], 1)  # S,L,4,R
    pl = np.array(d0["prompt_lens"])
    R = len(pl)
    seq = np.zeros((c.shape[0], R), dtype=np.int64)
    for s, row in enumerate(d0["seq_lens"]):
        seq[s, : min(len(row), R)] = row[:R]
    c = c[..., :R]
    return c, seq, pl, np.array(d0["batch"])


def main():
    runs = dict(a.split("=", 1) for a in sys.argv[1:])
    data = {k: load(v) for k, v in runs.items()}
    print("== overall (whole window)")
    print(f"{'N':>6} {'steps':>5} {'real_bs':>9} {'gen_mean':>8} {'tok_miss':>9} {'page_miss':>9}")
    prep = {}
    for k, (c, seq, pl, b) in data.items():
        live = seq > 0
        gen = seq - pl[None, :]
        sel = c[:, :, 0].sum(1); mis = c[:, :, 1].sum(1)
        psel = c[:, :, 2].sum(1); pmis = c[:, :, 3].sum(1)
        prep[k] = (gen, live, sel, mis, psel, pmis)
        print(f"{k:>6} {c.shape[0]:>5} {b.min():>4}-{b.max():<4} {gen[live].mean():8.0f} "
              f"{mis[live].sum() / sel[live].sum():9.4f} {pmis[live].sum() / psel[live].sum():9.4f}")
    for name, (ni, di) in (("token", (3, 2)), ("page", (5, 4))):
        print(f"\n== {name} miss rate by generated tokens; cell = rate (request-steps)")
        print(f"{'generated':>12} " + " ".join(f"{k:>16}" for k in data))
        for a, b in zip(GEN_EDGES[:-1], GEN_EDGES[1:]):
            cells, ok = [], False
            for k in data:
                gen, live, *rest = prep[k]
                m = live & (gen >= a) & (gen < b)
                n = int(m.sum())
                if n < 200:
                    cells.append(f"{'-':>16}")
                else:
                    ok = True
                    cells.append(f"{rest[ni - 2][m].sum() / rest[di - 2][m].sum():8.4f} ({n:5d})")
            if ok:
                print(f"{a:>5}-{b:<6} " + " ".join(cells))


if __name__ == "__main__":
    main()
