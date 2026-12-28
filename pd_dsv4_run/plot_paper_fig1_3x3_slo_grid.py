#!/usr/bin/env python3
"""
Paper 3x3 Goodput Grid — Minimalist ACM SOSP / Aegaeon Style.
  Rows: SLO = 20ms/15s, 25ms/15s, 30ms/15s  (Full [0, 1800)s online trace)
  Cols: DeepSeek-V3.2 (135K), GLM-5.1 (149K), Mistral-Large-4 (512K)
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
    "font.size": 10.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.fontsize": 10.8,
    "axes.linewidth": 1.05,
    "axes.edgecolor": "#000000",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
raw = json.loads((OUT_DIR / "data_3x3_slo_grid_full1800.json").read_text())

STYLES = {
    "ukv":  dict(label="UKV",       color="#1f77b4", marker="o", lw=1.45, ms=4.3, zorder=5),
    "base": dict(label="vLLM Base", color="#ff7f0e", marker="o", lw=1.45, ms=4.3, zorder=4),
    "hs":   dict(label="HiSparse",  color="#2ca02c", marker="o", lw=1.45, ms=4.3, zorder=3),
}

ROW_SPECS = [
    ("20ms_15s", "20 ms / 15 s"),
    ("25ms_15s", "25 ms / 15 s"),
    ("30ms_15s", "30 ms / 15 s"),
]

COL_SPECS = [
    ("dsv32",    "DeepSeek-V3.2 (135K)",   (0, 1060), [0, 300, 600, 900]),
    ("glm51",    "GLM-5.1 (149K)",         (0, 750),  [0, 200, 400, 600]),
    ("mistral4", "Mistral-Large-4 (512K)", (0, 215),  [0, 50, 100, 150, 200]),
]

SUB_LETTERS = ["a", "b", "c", "d", "e", "f", "g", "h", "i"]

fig, axes = plt.subplots(3, 3, figsize=(11.4, 7.35), dpi=300)

for r_idx, (tier_key, slo_lbl) in enumerate(ROW_SPECS):
    for c_idx, (mkey, model_lbl, ylim, yticks) in enumerate(COL_SPECS):
        ax = axes[r_idx, c_idx]
        par_x = np.array(raw[mkey]["pars"], dtype=float)
        x_span = par_x[-1] - par_x[0]
        x_lo = par_x[0] - x_span * 0.08
        x_hi = par_x[-1] + x_span * 0.08

        for skey in ("ukv", "base", "hs"):
            st = STYLES[skey]
            ys = np.array(raw[mkey]["data"][tier_key][skey], dtype=float)
            ax.plot(
                par_x, ys,
                color=st["color"], marker=st["marker"],
                linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"],
            )
            bi = int(np.argmax(ys))
            px, py = par_x[bi], ys[bi]
            ax.plot([x_lo, px], [py, py], color=st["color"], linestyle="--", linewidth=0.8, alpha=0.58, zorder=1)
            ax.plot([px, px], [0, py], color=st["color"], linestyle="--", linewidth=0.8, alpha=0.58, zorder=1)

        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(*ylim)
        ax.set_xticks(par_x)
        ax.set_yticks(yticks)

        if r_idx == 0:
            ax.set_title(model_lbl, fontsize=11.2, fontweight="bold", pad=7)

        if c_idx == 0:
            ax.set_ylabel(f"Goodput (tok/s)\n[{slo_lbl}]", labelpad=5, fontsize=10.0)

        if r_idx == 2:
            ax.set_xlabel("Concurrency", labelpad=3)

        letter = SUB_LETTERS[r_idx * 3 + c_idx]
        sub_y = -0.35 if r_idx == 2 else -0.22
        short_model = ["DS-V3.2", "GLM-5.1", "Mistral-4"][c_idx]
        ax.text(
            0.5, sub_y,
            rf"$\mathbf{{({letter})}}$ {short_model}, {slo_lbl}",
            transform=ax.transAxes, ha="center", va="top", fontsize=10.2,
        )

handles = [
    Line2D([0], [0], color=STYLES[k]["color"], marker=STYLES[k]["marker"],
           linewidth=STYLES[k]["lw"], markersize=STYLES[k]["ms"], label=STYLES[k]["label"])
    for k in ("ukv", "base", "hs")
]
fig.legend(
    handles=handles, loc="upper center", ncol=3, frameon=False,
    bbox_to_anchor=(0.52, 0.995), columnspacing=2.6, handlelength=2.2, handletextpad=0.6,
)

fig.subplots_adjust(left=0.085, right=0.99, top=0.905, bottom=0.095, wspace=0.19, hspace=0.38)

png_path = OUT_DIR / "fig_paper_fig1_3x3_slo_grid.png"
pdf_path = OUT_DIR / "fig_paper_fig1_3x3_slo_grid.pdf"
plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
print("Saved:", png_path)
print("Saved:", pdf_path)
