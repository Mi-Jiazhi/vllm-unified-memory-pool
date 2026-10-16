"""Locality figures for trace_b20.npz (see assemble.py for the array layout).

usage: plot_topk_locality.py trace_b20.npz OUT_DIR
Every statistic is compared with a null model: 512 indices drawn uniformly
without replacement from the request's compressed length.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAGE = 16
d = np.load(sys.argv[1]); out = sys.argv[2]
t = d["topk"]; layers = d["layer_ids"]; seq = d["seq_len"]
R, S, L, K = t.shape
T = seq // int(d["compress_ratio"])
rng = np.random.default_rng(0)
REQ, STEP, LAY = 0, 25, 10          # showcase request / step / layer index
Tm = int(T.mean())


def sets(a):
    return set(a.tolist())


def jac(a, b):
    a, b = sets(a), sets(b)
    return len(a & b) / len(a | b)


def pjac(a, b):
    return jac(a // PAGE, b // PAGE)


def page_counts(idx, n_pages):
    return np.bincount(idx // PAGE, minlength=n_pages)


# ---- Fig 1: spatial ---------------------------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(17, 8))
a = ax[0, 0]
for k, l in enumerate((0, 10, 20)):
    a.vlines(t[REQ, STEP, l], k, k + 0.8, lw=0.5)
a.set_yticks([0.4, 1.4, 2.4]); a.set_yticklabels([f"layer {layers[l]}" for l in (0, 10, 20)])
a.set_xlim(0, T[REQ, STEP]); a.set_xlabel("compressed-token index")
a.set_title(f"(a) one step's 512 selected indices (req {REQ}, step {STEP})")

a = ax[0, 1]
npg = int(T.max()) // PAGE + 1
pos = (t / T[:, :, None, None]).ravel()
h, e = np.histogram(pos, bins=100, range=(0, 1))
a.bar(e[:-1], h / h.sum() * 100, width=0.01, align="edge")
a.axhline(1.0, color="r", ls="--", label="uniform")
a.set_xlabel("relative position idx / length"); a.set_ylabel("% of selections per 1% bin")
a.set_title("(b) where selections fall (all requests, steps, layers)"); a.legend()

a = ax[0, 2]
dist = (T[:, :, None, None] - 1 - t).ravel()
xs = np.sort(dist); a.plot(xs, np.arange(len(xs)) / len(xs), label="observed")
u = np.sort(rng.integers(0, Tm, size=len(xs)))
a.plot(u, np.arange(len(u)) / len(u), "r--", label="uniform")
a.set_xscale("log"); a.set_xlabel("distance to sequence end (compressed tokens)")
a.set_ylabel("CDF"); a.set_title("(c) recency: distance from the newest token"); a.legend()

a = ax[1, 0]
nb = []
for r in range(R):
    for s in range(0, S, 5):
        for l in range(L):
            x = np.sort(t[r, s, l]); nb.append(np.mean(np.diff(x) == 1))
a.hist(nb, bins=40, alpha=.8, label=f"observed (mean {np.mean(nb):.2f})")
a.axvline(K / Tm, color="r", ls="--", label=f"uniform ({K / Tm:.2f})")
a.set_xlabel("fraction of selections whose right neighbour is also selected")
a.set_title("(d) adjacency / run structure"); a.legend()

a = ax[1, 1]
occ = []
for r in range(R):
    for s in range(0, S, 5):
        for l in range(L):
            c = np.bincount(t[r, s, l] // PAGE); occ.append(c[c > 0])
occ = np.concatenate(occ)
ro = []
for _ in range(300):
    c = np.bincount(rng.choice(Tm, K, replace=False) // PAGE); ro.append(c[c > 0])
ro = np.concatenate(ro)
b = np.arange(1, PAGE + 2)
a.hist(occ, bins=b, density=True, alpha=.7, label="observed")
a.hist(ro, bins=b, density=True, alpha=.5, label="uniform", color="r")
a.set_xlabel(f"selected tokens per touched page (page = {PAGE} tokens)")
a.set_title("(e) page occupancy"); a.legend()

a = ax[1, 2]
dp = np.array([[[len(np.unique(t[r, s, l] // PAGE)) for l in range(L)] for s in range(0, S, 5)] for r in range(R)]).ravel()
rp = [len(np.unique(rng.choice(Tm, K, replace=False) // PAGE)) for _ in range(300)]
a.hist(dp, bins=40, density=True, alpha=.7, label=f"observed (mean {dp.mean():.0f})")
a.hist(rp, bins=20, density=True, alpha=.6, color="r", label=f"uniform (mean {np.mean(rp):.0f})")
a.set_xlabel(f"distinct pages touched per step-layer (of ~{Tm // PAGE})")
a.set_title("(f) page footprint of one top-k"); a.legend()
fig.tight_layout(); fig.savefig(f"{out}/fig1_spatial.png", dpi=110); plt.close(fig)

# ---- Fig 2: adjacent steps ------------------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(17, 8))
npg = int(T[REQ].max()) // PAGE + 1
for k, l in enumerate((0, 10, 20)):
    m = np.stack([page_counts(t[REQ, s, l], npg) for s in range(S)])
    im = ax[0, k].imshow(m, aspect="auto", cmap="viridis", vmin=0, vmax=PAGE, origin="lower",
                         extent=[0, npg * PAGE, 0, S])
    ax[0, k].set_title(f"(a) step x position, layer {layers[l]}")
    ax[0, k].set_xlabel("compressed-token index"); ax[0, k].set_ylabel("decode step")
fig.colorbar(im, ax=ax[0, :], fraction=.02, label=f"selected tokens per {PAGE}-token page")
lags = list(range(1, S))
obs, pobs = [], []
for lag in lags:
    v, pv = [], []
    for r in range(0, R, 3):
        for s in range(0, S - lag, 6):
            for l in range(0, L, 4):
                v.append(jac(t[r, s, l], t[r, s + lag, l])); pv.append(pjac(t[r, s, l], t[r, s + lag, l]))
    obs.append(np.mean(v)); pobs.append(np.mean(pv))
base = np.mean([jac(rng.choice(Tm, K, replace=False), rng.choice(Tm, K, replace=False)) for _ in range(200)])
pbase = np.mean([pjac(rng.choice(Tm, K, replace=False), rng.choice(Tm, K, replace=False)) for _ in range(200)])
a = ax[1, 0]
a.plot(lags, obs, label="token Jaccard"); a.plot(lags, pobs, label="page Jaccard")
a.axhline(base, color="C0", ls="--", lw=.8); a.axhline(pbase, color="C1", ls="--", lw=.8)
a.set_xlabel("step lag"); a.set_ylabel("Jaccard"); a.set_ylim(0, 1)
a.set_title("(b) similarity vs step lag (dashed = uniform)"); a.legend()
a = ax[1, 1]
js = np.array([[np.mean([jac(t[r, s, l], t[r, s + 1, l]) for r in range(R) for s in range(0, S - 1, 4)])] for l in range(L)]).ravel()
a.bar(range(L), js); a.axhline(base, color="r", ls="--")
a.set_xticks(range(L)); a.set_xticklabels(layers, fontsize=7); a.set_xlabel("layer"); a.set_ylabel("adjacent-step token Jaccard")
a.set_title("(c) adjacent-step similarity per layer")
a = ax[1, 2]
cnt = np.zeros(int(T[REQ].max()) + 8)
for s in range(S):
    cnt[t[REQ, s, 10]] += 1
a.hist(cnt[cnt > 0] / S, bins=25)
a.set_xlabel("fraction of the 50 steps in which an index is selected")
a.set_ylabel("# indices"); a.set_title(f"(d) persistence of single indices (req {REQ}, layer {layers[10]})")
fig.savefig(f"{out}/fig2_temporal_steps.png", dpi=110); plt.close(fig)

# ---- Fig 3: adjacent layers -----------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
m = np.stack([page_counts(t[REQ, STEP, l], npg) for l in range(L)])
im = ax[0].imshow(m, aspect="auto", cmap="viridis", vmin=0, vmax=PAGE, origin="lower",
                  extent=[0, npg * PAGE, 0, L])
ax[0].set_yticks(np.arange(L) + .5); ax[0].set_yticklabels(layers, fontsize=7)
ax[0].set_xlabel("compressed-token index"); ax[0].set_ylabel("layer")
ax[0].set_title(f"(a) layer x position (req {REQ}, step {STEP})"); fig.colorbar(im, ax=ax[0], fraction=.04)
M = np.zeros((L, L)); N = 0
for r in range(0, R, 2):
    for s in range(0, S, 5):
        for i in range(L):
            for j in range(i, L):
                M[i, j] += jac(t[r, s, i], t[r, s, j])
        N += 1
M /= N; M = M + M.T - np.diag(np.diag(M))
im = ax[1].imshow(M, vmin=0, vmax=1, cmap="magma"); fig.colorbar(im, ax=ax[1], fraction=.04)
ax[1].set_xticks(range(L)); ax[1].set_xticklabels(layers, fontsize=6); ax[1].set_yticks(range(L)); ax[1].set_yticklabels(layers, fontsize=6)
ax[1].set_title(f"(b) layer-pair token Jaccard (uniform = {base:.2f})")
a = ax[2]
a.plot(range(1, L), [np.mean([M[i, i + k] for i in range(L - k)]) for k in range(1, L)], marker="o")
a.axhline(base, color="r", ls="--"); a.set_xlabel("layer distance (in CSA layers)"); a.set_ylabel("mean Jaccard"); a.set_ylim(0, 1)
a.set_title("(c) similarity vs layer distance")
fig.tight_layout(); fig.savefig(f"{out}/fig3_layers.png", dpi=110); plt.close(fig)
print("token jaccard: adjacent step %.3f, adjacent layer %.3f, random %.3f" % (obs[0], M[np.arange(L - 1), np.arange(1, L)].mean(), base))
