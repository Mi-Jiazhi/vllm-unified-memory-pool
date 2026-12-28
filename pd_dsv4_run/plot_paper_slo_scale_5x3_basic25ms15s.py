#!/usr/bin/env python3
"""
Paper 5x3 Scaled-SLO Goodput Grid — Minimalist ACM SOSP / Aegaeon Style.
  basic = 25 ms ITL / 15 s TTFT (Full [0, 1800)s online evaluation; all 3 models use Opt v1 for UKV)
  Rows: 0.5x, 0.75x, 1.0x (basic), 1.25x, 1.5x basic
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
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 11.0,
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
raw = json.loads((OUT_DIR / "data_5x3_scaled_basic_full1800.json").read_text())

STYLES = {
    "ukv":  dict(label="UKV",       color="#1f77b4", marker="o", lw=1.45, ms=4.2, zorder=5),
    "base": dict(label="vLLM Base", color="#ff7f0e", marker="o", lw=1.45, ms=4.2, zorder=4),
    "hs":   dict(label="HiSparse",  color="#2ca02c", marker="o", lw=1.45, ms=4.2, zorder=3),
}

ROW_SPECS = [
    ("0.5x",  r"0.5$\times$ basic",  "12.5 ms / 7.5 s"),
    ("0.75x", r"0.75$\times$ basic", "18.75 ms / 11.25 s"),
    ("1.0x",  r"1.0$\times$ basic",  "25 ms / 15 s"),
    ("1.25x", r"1.25$\times$ basic", "31.25 ms / 18.75 s"),
    ("1.5x",  r"1.5$\times$ basic",  "37.5 ms / 22.5 s"),
]

COL_SPECS = [
    ("dsv32",    "DeepSeek-V3.2 (135K)",   (0, 1200), [0, 300, 600, 900, 1200]),
    ("glm51",    "GLM-5.1 (149K)",         (0, 860),  [0, 200, 400, 600, 800]),
    ("mistral4", "Mistral-Large-4 (512K)", (0, 410),  [0, 100, 200, 300, 400]),
]

SUB_LETTERS = list("abcdefghijklmno")

fig, axes = plt.subplots(5, 3, figsize=(11.4, 11.8), dpi=300)

for r_idx, (tier_key, scale_tex, slo_detail) in enumerate(ROW_SPECS):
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
            if py > ylim[1] * 0.02:
                ax.plot([x_lo, px], [py, py], color=st["color"], linestyle="--", linewidth=0.8, alpha=0.58, zorder=1)
                ax.plot([px, px], [0, py], color=st["color"], linestyle="--", linewidth=0.8, alpha=0.58, zorder=1)

        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(*ylim)
        ax.set_xticks(par_x)
        ax.set_yticks(yticks)

        if r_idx == 0:
            ax.set_title(model_lbl, fontsize=11.4, fontweight="bold", pad=8)

        if c_idx == 0:
            ax.set_ylabel(f"Goodput (tok/s)\n[{scale_tex}]", labelpad=5, fontsize=9.8)

        if r_idx == 4:
            ax.set_xlabel("Concurrency", labelpad=3)

        letter = SUB_LETTERS[r_idx * 3 + c_idx]
        sub_y = -0.36 if r_idx == 4 else -0.22
        short_model = ["DS-V3.2", "GLM-5.1", "Mistral-4"][c_idx]
        ax.text(
            0.5, sub_y,
            rf"$\mathbf{{({letter})}}$ {short_model}, {scale_tex} ({slo_detail})",
            transform=ax.transAxes, ha="center", va="top", fontsize=9.6,
        )

handles = [
    Line2D([0], [0], color=STYLES[k]["color"], marker=STYLES[k]["marker"],
           linewidth=STYLES[k]["lw"], markersize=STYLES[k]["ms"], label=STYLES[k]["label"])
    for k in ("ukv", "base", "hs")
]
fig.legend(
    handles=handles, loc="upper center", ncol=3, frameon=False,
    bbox_to_anchor=(0.52, 0.992), columnspacing=2.6, handlelength=2.2, handletextpad=0.6,
)

fig.subplots_adjust(left=0.088, right=0.99, top=0.935, bottom=0.06, wspace=0.19, hspace=0.41)

png_path = OUT_DIR / "fig_paper_slo_scale_5x3_basic25ms15s.png"
pdf_path = OUT_DIR / "fig_paper_slo_scale_5x3_basic25ms15s.pdf"
plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
print("Saved:", png_path)
print("Saved:", pdf_path)
