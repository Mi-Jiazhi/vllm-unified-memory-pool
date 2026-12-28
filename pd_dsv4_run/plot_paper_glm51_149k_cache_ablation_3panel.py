#!/usr/bin/env python3
"""
Paper Evaluation Figure — GLM-5.1-FP8 (149K, 78L) Cache Policy, Token Buffer & Resident Ratio Ablation.
Sized for a single LaTeX column (~3.33 in) so all rendered fonts match 9-10pt paper body/caption text.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

RUN_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_cache_ablation_20261204")
OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")


def main() -> None:
    ukv = {d["arm"]: d for d in json.loads((RUN_ROOT / "deep_analysis_11arms.json").read_text())}
    hs = json.loads((RUN_ROOT / "hisparse_summaries.json").read_text())

    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 13.0,
            "axes.labelsize": 13.5,
            "xtick.labelsize": 11.2,
            "ytick.labelsize": 12.2,
            "legend.fontsize": 12.0,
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
            "hatch.linewidth": 0.8,
        }
    )

    c_ukv = "#1f77b4"
    c_hs = "#2ca02c"
    c_fetch = "#ff7f0e"
    c_awb = "#d62728"
    c_tier1 = "#666666"

    # Designed at ~5.07 in tight PDF width -> scales 3.335/5.07 = 0.658x into a single column,
    # matching Fig. 11 (6.30/9.57 = 0.658x) for exact 1:1 rendered PDF typography!
    fig = plt.figure(figsize=(5.05, 5.45), dpi=300)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.0], hspace=0.92, wspace=0.82)

    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    # =========================================================================
    # Row 1: Panel (a) — Cache Policy Ablation & HiSparse Comparison
    # =========================================================================
    ax = ax_a
    ax.grid(axis="y", color="#e0e0e0", linestyle="--", linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)

    p1_items = [
        ("Static\n(Discard)",    ukv["A0_static_r12_tb0"]["e2e_miss_pct"],    ukv["A0_static_r12_tb0"]["fetch_mb_per_req_step"],    ukv["A0_static_r12_tb0"]["wb_mb_per_req_step"]),
        ("Page\nLRU",            ukv["A1_lru_r12_tb0"]["e2e_miss_pct"],       ukv["A1_lru_r12_tb0"]["fetch_mb_per_req_step"],       ukv["A1_lru_r12_tb0"]["wb_mb_per_req_step"]),
        ("Hot Page\n(K=4)",      ukv["A2_hot_r12_tb0"]["e2e_miss_pct"],       ukv["A2_hot_r12_tb0"]["fetch_mb_per_req_step"],       ukv["A2_hot_r12_tb0"]["wb_mb_per_req_step"]),
        ("Static+\nTokBuf",      ukv["A9_static_r12_tb1024"]["e2e_miss_pct"], ukv["A9_static_r12_tb1024"]["fetch_mb_per_req_step"], ukv["A9_static_r12_tb1024"]["wb_mb_per_req_step"]),
        ("Hot+\nTokBuf",         ukv["A5_hot_r12_tb1024"]["e2e_miss_pct"],    ukv["A5_hot_r12_tb1024"]["fetch_mb_per_req_step"],    ukv["A5_hot_r12_tb1024"]["wb_mb_per_req_step"]),
        ("HiSparse\n(4K)†",      hs["H1_hisparse_4k"]["e2e_miss_pct"],        hs["H1_hisparse_4k"]["fetch_mb_per_req_step"],        0.0),
    ]

    x = np.arange(len(p1_items))
    bw = 0.35
    labels = [it[0] for it in p1_items]
    e2e = [it[1] for it in p1_items]
    fetch_mb = [it[2] for it in p1_items]
    wb_mb = [it[3] for it in p1_items]

    ax.axvspan(4.55, 5.65, color="#f5f7f5", alpha=0.9, zorder=0)
    ax.axvline(4.55, color="#888888", linestyle=":", linewidth=0.95, zorder=2)

    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.set_yscale("log")
    ax2.set_ylim(1.0, 3200.0)
    ax2.set_yticks([1, 10, 100, 1000])
    ax2.set_yticklabels(["1", "10", "100", "1000"])
    ax2.minorticks_off()
    ax2.set_ylabel("Fetch / WB (MB, log)", labelpad=3, color="#111111")

    for i, (ev, f, wb) in enumerate(zip(e2e, fetch_mb, wb_mb)):
        xl, xr = x[i] - bw / 2.0, x[i] + bw / 2.0
        col_e2e = c_ukv if i < 5 else c_hs
        ax.bar(xl, ev, width=bw, color=col_e2e, alpha=0.92, edgecolor="#111111", lw=0.7, zorder=3)
        dx_l = -0.06 if i in (1, 2, 3, 4) else 0.0
        ax.text(
            xl + dx_l, ev + 1.1, f"{ev:.1f}%", ha="center", va="bottom",
            fontsize=10.2, fontweight="normal", color="#111111", zorder=6,
        )

        ax2.bar(xr, f, width=bw, color=c_fetch, alpha=0.92, edgecolor="#111111", lw=0.7, zorder=3)
        if wb > 0:
            ax2.bar(xr, wb, bottom=f, width=bw, color=c_awb, alpha=0.38, edgecolor="none", zorder=3)
            ax2.bar(xr, wb, bottom=f, width=bw, facecolor="none", edgecolor=c_awb, lw=0.95, hatch="////", zorder=4)
            ax2.bar(xr, wb, bottom=f, width=bw, facecolor="none", edgecolor="#111111", lw=0.7, zorder=5)

        tot = f + wb
        if wb > 0:
            lbl = f"{f:.1f}\n+{wb:.1f}"
        else:
            lbl = f"{f:.1f}" if i < 5 else f"{f:.2f}"
        dx = 0.08 if i in (0, 3) else (0.05 if i in (2, 4) else 0.0)
        ymult = 1.48 if i == 3 else (1.36 if i in (2, 4) else 1.26)
        ax2.text(
            xr + dx, tot * ymult, lbl, ha="center", va="bottom",
            fontsize=9.6, fontweight="normal", color="#222222",
            linespacing=0.95, zorder=6,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.6)
    ax.set_xlim(-0.55, 5.65)
    ax.set_ylim(0, 42)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_ylabel("E2E Miss (%)", labelpad=3)

    leg_a = ax.legend(
        handles=[
            Patch(facecolor=c_ukv, edgecolor="#111111", lw=0.7, alpha=0.92, label="UnifiedKV Miss"),
            Patch(facecolor=c_hs, edgecolor="#111111", lw=0.7, alpha=0.92, label="HiSparse Miss"),
            Patch(facecolor=c_fetch, edgecolor="#111111", lw=0.7, alpha=0.92, label="Fetch (MB)"),
            Patch(facecolor="#f5c6c6", edgecolor=c_awb, lw=0.95, hatch="////", label="Async WB"),
        ],
        loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=False,
        fontsize=11.6, handlelength=1.15, columnspacing=1.1, borderpad=0.05, labelspacing=0.25,
    )
    cap_a = ax.text(0.5, -0.39, r"$\mathbf{(a)}$ Cache Policy Ablation & HiSparse",
                    transform=ax.transAxes, ha="center", va="top", fontsize=12.2)

    # =========================================================================
    # Row 2, Left: Panel (b) — Token Buffer Size Sweep
    # =========================================================================
    ax = ax_b
    ax.grid(axis="y", color="#e0e0e0", linestyle="--", linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)

    p2_arms = ["A2_hot_r12_tb0", "A3_hot_r12_tb256", "A4_hot_r12_tb512", "A5_hot_r12_tb1024"]
    tb_sizes = [0, 256, 512, 1024]
    x2 = np.arange(len(tb_sizes))
    e2e2 = [ukv[a]["e2e_miss_pct"] for a in p2_arms]
    tbh2 = [ukv[a]["tb_hit_pct"] for a in p2_arms]

    ax2b = ax.twinx()
    ax2b.grid(False)
    for i, tv in enumerate(tbh2):
        if tv > 0:
            ax2b.bar(x2[i], tv, width=0.72, color=c_fetch, alpha=0.35, edgecolor="none", zorder=2)
            ax2b.bar(x2[i], tv, width=0.72, facecolor="none", edgecolor="#111111", lw=0.7, zorder=3)
            ax2b.text(x2[i], tv * 0.44, f"{tv:.1f}%", ha="center", va="center",
                      fontsize=8.6, fontweight="bold", color="#8c4200", zorder=5)

    ax.plot(x2, e2e2, "s-", color=c_ukv, lw=2.0, ms=6.0, markeredgecolor="#111111", markeredgewidth=0.65, zorder=6)
    for i, ev in enumerate(e2e2):
        dx = 0.16 if i == 0 else (-0.06 if i == 3 else 0.0)
        ax.text(x2[i] + dx, ev + 0.85, f"{ev:.1f}%", ha="center", va="bottom",
                fontsize=10.0, fontweight="bold", color=c_ukv, zorder=7)

    ax.set_zorder(ax2b.get_zorder() + 1)
    ax.patch.set_visible(False)

    ax.set_xticks(x2)
    ax.set_xticklabels([str(s) for s in tb_sizes], fontsize=11.4)
    ax.set_xlim(-0.50, 3.50)
    ax.set_xlabel("TokBuf Slots", labelpad=3)
    ax.set_ylim(0, 16.8)
    ax.set_yticks([0, 5, 10, 15])
    ax.set_ylabel("E2E Miss (%)", labelpad=3)

    ax2b.set_ylim(0, 98)
    ax2b.set_yticks([0, 30, 60, 90])
    ax2b.set_ylabel("TokBuf Hit (%)", labelpad=3)

    leg_b = ax.legend(
        handles=[
            Line2D([0], [0], color=c_ukv, lw=2.0, marker="s", ms=5.8, markeredgecolor="#111111", markeredgewidth=0.65, label="E2E Miss"),
            Patch(facecolor=c_fetch, alpha=0.42, edgecolor="#111111", lw=0.7, label="TokBuf Hit"),
        ],
        loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=1, frameon=False,
        fontsize=11.4, handlelength=1.1, columnspacing=0.65, borderpad=0.05, labelspacing=0.2,
    )
    cap_b = ax.text(0.5, -0.38, r"$\mathbf{(b)}$ Token Buffer Sweep",
                    transform=ax.transAxes, ha="center", va="top", fontsize=12.2)

    # =========================================================================
    # Row 2, Right: Panel (c) — Resident Ratio Sweep (12% / 20% / 30% / 40%)
    # =========================================================================
    ax = ax_c
    ax.grid(axis="y", color="#e0e0e0", linestyle="--", linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)

    p3_arms = ["A5_hot_r12_tb1024", "A6_hot_r20_tb1024", "A7_hot_r30_tb1024", "A8_hot_r40_tb1024"]
    ratios = [12, 20, 30, 40]
    x3 = np.arange(len(ratios))
    warm3 = [ukv[a]["warm_miss_pct"] for a in p3_arms]
    e2e3 = [ukv[a]["e2e_miss_pct"] for a in p3_arms]
    max_bs3 = [ukv[a]["max_bs_est_d_hbm"] for a in p3_arms]

    ax.axvspan(-0.32, 0.32, color="#edf4fb", alpha=0.9, zorder=0)

    ax.plot(x3, warm3, "o--", color=c_tier1, lw=1.6, ms=5.2, zorder=4)
    ax.plot(x3, e2e3, "s-", color=c_ukv, lw=2.0, ms=5.8, markeredgecolor="#111111", markeredgewidth=0.65, zorder=5)
    for i, ev in enumerate(e2e3):
        dy = 0.55 if i == 3 else 0.85
        dx = -0.14 if i == 3 else (0.08 if i == 0 else 0.0)
        ax.text(x3[i] + dx, ev + dy, f"{ev:.1f}%", ha="center", va="bottom",
                fontsize=9.8, fontweight="bold", color=c_ukv, zorder=6)

    ax3b = ax.twinx()
    ax3b.grid(False)
    ax3b.plot(x3, max_bs3, "D-", color=c_awb, lw=1.9, ms=5.4, markeredgecolor="#111111", markeredgewidth=0.65, zorder=5)
    for i, mb in enumerate(max_bs3):
        ax3b.text(x3[i], mb + 1.5, f"{mb:.1f}", ha="center", va="bottom",
                  fontsize=10.4, fontweight="bold", color="#a81d1d", zorder=6)

    ax.set_xticks(x3)
    ax.set_xticklabels([f"{r}%" for r in ratios], fontsize=11.4)
    ax.set_xlim(-0.48, 3.48)
    ax.set_xlabel("Resident Ratio", labelpad=3)
    ax.set_ylim(0, 21.0)
    ax.set_yticks([0, 6, 12, 18])
    ax.set_ylabel("Miss Rate (%)", labelpad=3)

    ax3b.set_ylim(0, 32)
    ax3b.set_yticks([0, 10, 20, 30])
    ax3b.set_ylabel("Max Conc. (reqs)", labelpad=3)

    leg_c = ax.legend(
        handles=[
            Line2D([0], [0], color=c_ukv, lw=2.0, marker="s", ms=5.2, markeredgecolor="#111111", markeredgewidth=0.65, label="E2E"),
            Line2D([0], [0], color=c_tier1, lw=1.6, ls="--", marker="o", ms=4.8, label="Tier-1"),
            Line2D([0], [0], color=c_awb, lw=1.9, marker="D", ms=5.0, markeredgecolor="#111111", markeredgewidth=0.65, label="Max Conc."),
        ],
        loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=False,
        fontsize=11.2, handlelength=1.0, columnspacing=0.6, borderpad=0.05, labelspacing=0.2,
    )
    cap_c = ax.text(0.5, -0.38, r"$\mathbf{(c)}$ Resident Ratio Sweep",
                    transform=ax.transAxes, ha="center", va="top", fontsize=12.2)

    out_png = OUT_DIR / "fig_glm51_149k_cache_ablation_20261204.png"
    out_pdf = OUT_DIR / "fig_glm51_149k_cache_ablation_20261204.pdf"
    extras = (leg_a, leg_b, leg_c, cap_a, cap_b, cap_c)
    plt.savefig(out_png, dpi=300, bbox_inches="tight", bbox_extra_artists=extras, pad_inches=0.06)
    plt.savefig(out_pdf, bbox_inches="tight", bbox_extra_artists=extras, pad_inches=0.06)
    plt.close(fig)
    print("Saved:", out_png)
    print("Saved:", out_pdf)


if __name__ == "__main__":
    main()
