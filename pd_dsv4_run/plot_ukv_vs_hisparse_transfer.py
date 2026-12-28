#!/usr/bin/env python3
"""Generate clean 2-panel academic figure sized for a single LaTeX column (~3.33 in)
so rendered PDF fonts match 9-10pt caption/body text (~8.5pt final).

Outputs:
  - pd_dsv4_run/fig_ukv_vs_hisparse_transfer_20261204.pdf
  - pd_dsv4_run/fig_ukv_vs_hisparse_transfer_20261204.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 13.0,
        "axes.labelsize": 13.5,
        "axes.labelweight": "normal",
        "xtick.labelsize": 11.4,
        "ytick.labelsize": 12.2,
        "legend.fontsize": 11.8,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.linewidth": 1.1,
        "axes.grid": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

JSON_PATH = Path("/tmp/paper_nvls_ablation_20261204.json")
HOTWB_JSON_PATH = Path("/tmp/hotwb_vs_hisparse_p40.json")
SYNCMAX_JSON_PATH = Path("/tmp/ukv_syncmax_vs_hisparse_p40.json")
OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
OUT_PNG = OUT_DIR / "fig_ukv_vs_hisparse_transfer_20261204.png"
OUT_PDF = OUT_DIR / "fig_ukv_vs_hisparse_transfer_20261204.pdf"

UKV_KEY = "Step 1+2 (256t 3stg + Push Ring + 1fence)"

# Clean academic Blue (UnifiedKV) + Warm Orange (HiSparse) palette
C_UKV = "#1f77b4"
C_UKV_GEMM = "#6baed6"
C_UKV_DARK = "#124e78"
C_HS = "#d95f02"
C_HS_DARK = "#993404"


def main() -> None:
    with JSON_PATH.open("r") as f:
        ukv = json.load(f)[UKV_KEY]
    with HOTWB_JSON_PATH.open("r") as f:
        hotwb = json.load(f)["hotwb"]
    with SYNCMAX_JSON_PATH.open("r") as f:
        syncmax = json.load(f)

    # Designed at ~5.07 in tight PDF width -> scales 3.335/5.07 = 0.658x into a single column,
    # matching Fig. 11 (6.30/9.57 = 0.658x) for exact 1:1 rendered PDF typography!
    fig, axes = plt.subplots(
        1, 2, figsize=(5.12, 2.95), gridspec_kw={"width_ratios": [0.96, 1.14]}
    )
    fig.subplots_adjust(left=0.125, right=0.985, top=0.79, bottom=0.33, wspace=0.40)

    # =========================================================================
    # Panel (a): Interconnect Latency Scaling (0 - 2.0 MiB)
    # =========================================================================
    ax = axes[0]

    hw_vd = float(hotwb["vd_mib"])            # 1.17 MiB
    vd_18 = 4.0 * ukv["4P_436KiB"]["kib"] / 1024.0  # 1.81 MiB

    lg4 = ukv["loggp_4P_ptot_p50"]
    x_grid = np.linspace(0.0, 2.02, 120)
    y_ukv_fit = lg4["alpha_us"] + (x_grid * 1024.0 * 1024.0) / (lg4["bw_4x_gbs"] * 1e3)

    hs_alpha = 7.64
    hs_bw_gbs = 41.3
    y_hs_fit = hs_alpha + (x_grid * 1024.0 * 1024.0) / (hs_bw_gbs * 1e3)
    y_pcie_floor = (x_grid * 1024.0 * 1024.0) / (50.0 * 1e3)

    hs_smax_us = 1835.0 / 78.0  # 23.52 us/L
    hs_smax_vd = (hs_smax_us - hs_alpha) * (hs_bw_gbs * 1e3) / (1024.0 * 1024.0)  # 0.63 MiB
    ukv_smax_us = float(syncmax["hotwb"]["quiet"]["sync_max_us"])  # 13.36 us/L

    ax.fill_between(x_grid, y_pcie_floor, y_hs_fit, color=C_HS, alpha=0.09, zorder=1)
    ax.plot(x_grid, y_hs_fit, color=C_HS, linestyle="--", linewidth=2.0, zorder=3)
    ax.plot(x_grid, y_ukv_fit, color=C_UKV, linestyle="-", linewidth=2.1, zorder=4)

    ax.plot([0.0, hs_smax_vd], [hs_smax_us, hs_smax_us], color=C_HS, ls="--", lw=0.9, alpha=0.55, zorder=2)
    ax.plot([hs_smax_vd, hs_smax_vd], [0.0, hs_smax_us], color=C_HS, ls="--", lw=0.9, alpha=0.55, zorder=2)
    ax.plot([0.0, hw_vd], [ukv_smax_us, ukv_smax_us], color=C_UKV, ls="--", lw=0.9, alpha=0.55, zorder=2)
    ax.plot([hw_vd, hw_vd], [0.0, ukv_smax_us], color=C_UKV, ls="--", lw=0.9, alpha=0.55, zorder=2)

    ax.scatter(
        [hs_smax_vd], [hs_smax_us], marker="*", s=155,
        color=C_HS, edgecolors="#111111", linewidths=0.6, zorder=8,
    )
    ax.scatter(
        [hw_vd], [ukv_smax_us], marker="*", s=160,
        color=C_UKV, edgecolors="#111111", linewidths=0.6, zorder=8,
    )

    ax.annotate(
        f"HiSparse\n({hs_smax_us:.1f} µs)",
        xy=(hs_smax_vd, hs_smax_us + 2.0),
        xytext=(0.06, 40.5),
        ha="left",
        va="bottom",
        fontsize=11.5,
        linespacing=0.95,
        color=C_HS_DARK,
        arrowprops=dict(arrowstyle="->", color=C_HS_DARK, lw=1.0),
        zorder=8,
    )
    ax.text(
        hw_vd + 0.06,
        0.2,
        f"UnifiedKV\n({ukv_smax_us:.1f} µs)",
        ha="left",
        va="bottom",
        fontsize=10.4,
        linespacing=0.88,
        color=C_UKV_DARK,
        zorder=8,
    )

    hs_at_hw = hs_alpha + (hw_vd * 1024.0 * 1024.0) / (hs_bw_gbs * 1e3)
    ax.annotate(
        "", xy=(hw_vd, ukv_smax_us + 2.2), xytext=(hw_vd, hs_at_hw - 1.2),
        arrowprops=dict(arrowstyle="<->", color="#444444", lw=1.0), zorder=5,
    )
    ax.text(
        hw_vd + 0.05, (ukv_smax_us + hs_at_hw) / 2.0, "2.8×",
        fontsize=11.8, fontweight="bold", color=C_UKV_DARK, va="center", ha="left", zorder=6,
    )

    hs_at_18 = hs_alpha + (vd_18 * 1024.0 * 1024.0) / (hs_bw_gbs * 1e3)
    ukv_at_18 = ukv["4P_436KiB"]["ptot"]["p50"]
    ax.annotate(
        "", xy=(vd_18, ukv_at_18 + 1.5), xytext=(vd_18, hs_at_18 - 1.4),
        arrowprops=dict(arrowstyle="<->", color="#444444", lw=1.0), zorder=5,
    )
    ax.text(
        vd_18 - 0.05, (ukv_at_18 + hs_at_18) / 2.0, "4.0×",
        fontsize=11.8, fontweight="bold", color=C_UKV_DARK, va="center", ha="right", zorder=6,
    )

    ax.set_xlabel("Payload / Layer (MiB)")
    ax.set_ylabel("Latency / Layer (µs)")
    ax.set_xlim(0.0, 2.04)
    ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax.set_ylim(0.0, 62.5)
    ax.set_yticks([0, 20, 40, 60])
    ax.text(
        0.5, -0.46, r"$\mathbf{(a)}$ Latency Scaling",
        transform=ax.transAxes, ha="center", va="top", fontsize=12.4,
    )

    # =========================================================================
    # Panel (b): 78-Layer KV Transfer Time (concurrency=40)
    # =========================================================================
    ax = axes[1]
    hs_syncmax_78 = 1.835
    ukv_smax_q = float(syncmax["hotwb"]["quiet"]["sync_max_78l_ms"])  # 1.042 ms
    ukv_smax_g = float(syncmax["hotwb"]["gemm"]["sync_max_78l_ms"])   # 1.205 ms

    bar_labels = [
        "HiSparse\nDP8",
        "UnifiedKV\nQuiet",
        "UnifiedKV\nw/ Interf.",
    ]
    bar_vals = [hs_syncmax_78, ukv_smax_q, ukv_smax_g]
    bar_colors = [C_HS, C_UKV, C_UKV_GEMM]
    bx = np.arange(len(bar_labels))

    ax.axhline(hs_syncmax_78, color=C_HS, linestyle="--", linewidth=1.0, alpha=0.6, zorder=2)

    for i in range(len(bar_labels)):
        ax.bar(
            bx[i], bar_vals[i], width=0.50,
            color=bar_colors[i], edgecolor="#222222", linewidth=0.9, zorder=3,
        )
        txt_c = [C_HS_DARK, C_UKV_DARK, C_UKV_DARK][i]
        ax.text(
            bx[i], bar_vals[i] + 0.055, f"{bar_vals[i]:.2f}",
            ha="center", va="bottom", fontsize=11.6, fontweight="bold", color=txt_c,
        )

    ax.text(1.0, 1.54, "−43%", ha="center", va="center", fontsize=11.4, color=C_UKV_DARK)
    ax.text(2.0, 1.69, "−34%", ha="center", va="center", fontsize=11.4, color=C_UKV_DARK)

    ax.set_xticks(bx)
    ax.set_xticklabels(bar_labels, fontsize=8.8)
    ax.set_ylabel("Transfer Time (ms/step)")
    ax.set_xlim(-0.62, 2.62)
    ax.set_ylim(0.0, 2.38)
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax.text(
        0.5, -0.46, r"$\mathbf{(b)}$ 78L Time (conc.=40)",
        transform=ax.transAxes, ha="center", va="top", fontsize=12.4,
    )

    legend_handles = [
        Line2D([0], [0], color=C_UKV, ls="-", lw=2.1),
        Line2D([0], [0], color=C_HS, ls="--", lw=2.0),
        Line2D([0], [0], color="none", marker="*", ms=10.0, mfc="#444444", mec="#111111"),
    ]
    legend_labels = [
        "UnifiedKV (326 GB/s)",
        "HiSparse (41.3 GB/s)",
        "Operating Point (conc.=40)",
    ]
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.02),
        ncol=2,
        frameon=False,
        fontsize=11.8,
        columnspacing=0.95,
        handlelength=1.4,
        handletextpad=0.35,
        labelspacing=0.25,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"Saved:\n  {OUT_PDF}\n  {OUT_PNG}")


if __name__ == "__main__":
    main()
