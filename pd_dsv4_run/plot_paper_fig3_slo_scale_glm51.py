#!/usr/bin/env python3
"""
Paper Figure 3 — GLM-5.1 (149K) Scaled-SLO Goodput Sensitivity (1x4 Horizontal Strip).
Full [0, 1800)s online evaluation, pure Opt v2 WS-1A for UnifiedKV, matching Figure 1
systems, palette, markers, and ACM SOSP / Aegaeon typography.
  basic = 25 ms ITL / 15 s TTFT
  Panels: (a) 0.75x, (b) 1.0x (basic), (c) 1.25x, (d) 1.5x basic
  Systems (4 lines):
    - UnifiedKV (PP2xTP4)
    - vLLM (PP2xTP4)
    - vLLM (DP8xEP8)
    - HiSparse (DP8xEP8)
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 13.0,
    "axes.labelsize": 13.5,
    "xtick.labelsize": 10.6,
    "ytick.labelsize": 12.2,
    "legend.fontsize": 13.0,
    "axes.linewidth": 1.1,
    "axes.edgecolor": "#000000",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
raw = json.loads((OUT_DIR / "data_5x3_scaled_basic_full1800.json").read_text())["glm51"]

STYLES = {
    "ukv":    dict(label="UnifiedKV (PP2×TP4)", color="#1f77b4", marker="o", lw=1.75, ms=4.6, ls="-", zorder=6),
    "nonukv": dict(label="vLLM (PP2×TP4)",      color="#d62728", marker="s", lw=1.65, ms=4.2, ls="-", zorder=5),
    "base":   dict(label="vLLM (DP8×EP8)",      color="#ff7f0e", marker="o", lw=1.70, ms=4.4, ls="-", zorder=4),
    "hs":     dict(label="HiSparse (DP8×EP8)",  color="#2ca02c", marker="o", lw=1.70, ms=4.4, ls="-", zorder=3),
}

TIERS = [
    ("0.75x", r"$\mathbf{(a)}$ 0.75$\times$ (18.75ms/11.25s)"),
    ("1.0x",  r"$\mathbf{(b)}$ 1.0$\times$ (25ms/15s)"),
    ("1.25x", r"$\mathbf{(c)}$ 1.25$\times$ (31.25ms/18.75s)"),
    ("1.5x",  r"$\mathbf{(d)}$ 1.5$\times$ (37.5ms/22.5s)"),
]

par_x = np.array(raw["pars"], dtype=float)
x_span = par_x[-1] - par_x[0]
x_lo = par_x[0] - x_span * 0.08
x_hi = par_x[-1] + x_span * 0.08
ylim = (0, 860)
yticks = [0, 200, 400, 600, 800]

fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.70), dpi=300, sharey=True)

for idx, (ax, (tier_key, subcap)) in enumerate(zip(axes, TIERS)):
    for skey in ("ukv", "base", "hs", "nonukv"):
        st = STYLES[skey]
        ys = np.array(raw["data"][tier_key][skey], dtype=float)
        ax.plot(
            par_x, ys,
            color=st["color"], marker=st["marker"], linestyle=st["ls"],
            linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"],
        )
        bi = int(np.argmax(ys))
        px, py = par_x[bi], ys[bi]
        if py > ylim[1] * 0.02:
            ax.plot([x_lo, px], [py, py], color=st["color"], linestyle="--", linewidth=0.75, alpha=0.55, zorder=1)
            ax.plot([px, px], [0, py], color=st["color"], linestyle="--", linewidth=0.75, alpha=0.55, zorder=1)

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(*ylim)
    ax.set_xticks(par_x)
    ax.set_yticks(yticks)
    ax.tick_params(axis="y", labelleft=(idx == 0))

    if idx == 0:
        ax.set_ylabel("Goodput (tok/s)", labelpad=4)

    ax.set_xlabel("Concurrency", labelpad=3)
    ax.text(
        0.5, -0.40, subcap,
        transform=ax.transAxes, ha="center", va="top", fontsize=11.6,
    )

handles = [
    Line2D([0], [0], color=STYLES[k]["color"], marker=STYLES[k]["marker"],
           linestyle=STYLES[k]["ls"], linewidth=STYLES[k]["lw"],
           markersize=STYLES[k]["ms"], label=STYLES[k]["label"])
    for k in ("ukv", "nonukv", "base", "hs")
]
fig.legend(
    handles=handles, loc="upper center", ncol=4, frameon=False,
    bbox_to_anchor=(0.515, 1.045), columnspacing=1.4, handlelength=1.9, handletextpad=0.45,
)

fig.subplots_adjust(left=0.072, right=0.994, top=0.845, bottom=0.29, wspace=0.12)

png_path = OUT_DIR / "fig_paper_fig3_slo_scale_glm51.png"
pdf_path = OUT_DIR / "fig_paper_fig3_slo_scale_glm51.pdf"
plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
print("Saved:", png_path)
print("Saved:", pdf_path)
