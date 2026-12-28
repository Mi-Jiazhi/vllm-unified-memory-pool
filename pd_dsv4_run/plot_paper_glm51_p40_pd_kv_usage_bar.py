#!/usr/bin/env python3
"""
Paper Bar Chart — GLM-5.1 (149K, P40) P/D KV Cache Utilization across 4 Configurations.
Minimalist ACM SOSP / Aegaeon Style, matching Figure 1 & Figure 2:
  - Classic STIXGeneral serif typography, 4-sided black box, pure white background
  - Same 4-system color palette as Figure 1:
      UnifiedKV (PP2xTP4) blue, vLLM (PP2xTP4) red, vLLM (DP8xEP8) orange, HiSparse (DP8xEP8) green
  - Two panels: (a) Prefill Pool KV Usage (%) and (b) Decode Pool KV Usage (%)
  - For each system:
      - Solid bar:   Time-averaged Mean KV usage
      - Hatched bar: Pool-Average Peak (max over time of mean across ranks)
      - Diamond:     Busiest-Rank Peak (max over time of busiest single rank)
  - Reads directly from Full [0, 1800)s run artifacts (zero hardcoded numbers).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
GLM_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51")

SYSTEMS = [
    dict(
        key="ukv",
        label="UnifiedKV\n(PP2×TP4)",
        color="#1f77b4",
        cdir=GLM_ROOT / "ukv_tp4/p40_r12_popt_c2k_minl512_sticky_opt_v2_bsmla",
    ),
    dict(
        key="nonukv",
        label="vLLM\n(PP2×TP4)",
        color="#d62728",
        cdir=GLM_ROOT / "nonukv_pp2dp4_pp2tp4/p40_nonukv_pp2dp4_pp2tp4",
    ),
    dict(
        key="base",
        label="vLLM\n(DP8×EP8)",
        color="#ff7f0e",
        cdir=GLM_ROOT / "base_dp8/p40/base_dp8_p40",
    ),
    dict(
        key="hs",
        label="HiSparse*\n(DP8×EP8)",
        color="#2ca02c",
        cdir=GLM_ROOT / "hisparse_dp8/p40/hisparse_dp8_p40",
    ),
]


def load_p40_stats(cdir: Path) -> dict:
    sf = json.loads((cdir / "summary_full.json").read_text())[0]
    sw = sf["send_window"]
    pm = sw["prefill"]["kv_usage_mean"]
    dm = sw["decode"]["kv_usage_mean"]
    dr = sw["decode"]["kv_usage_busiest_rank"]

    if "kv_usage_busiest_rank" in sw["prefill"]:
        pr_max = sw["prefill"]["kv_usage_busiest_rank"]["max"] * 100.0
    else:
        w = sf["profiling_window"]
        start, end = float(w["start"]), float(w["sent_end"])
        tl = [
            json.loads(line)
            for line in (cdir / "metrics_timeline.jsonl").read_text().splitlines()
            if line.strip()
        ]
        rows = [r for r in tl if start <= r.get("wall", 0.0) < end]
        pr_max = max(
            max(
                item.get("vllm:kv_cache_usage_perc", 0.0) * 100.0
                for grp in (r.get("p_metrics") or {}).values()
                if isinstance(grp, list)
                for item in grp
            )
            for r in rows
        )

    return {
        "p_mean": round(pm["mean"] * 100.0, 2),
        "p_p95": round(pm["p95"] * 100.0, 2),
        "p_avg_max": round(pm["max"] * 100.0, 2),
        "p_rank_max": round(pr_max, 2),
        "d_mean": round(dm["mean"] * 100.0, 2),
        "d_p95": round(dm["p95"] * 100.0, 2),
        "d_avg_max": round(dm["max"] * 100.0, 2),
        "d_rank_max": round(dr["max"] * 100.0, 2),
    }


def main() -> None:
    stats = {}
    for s in SYSTEMS:
        stats[s["key"]] = load_p40_stats(s["cdir"])
    (OUT_DIR / "data_glm51_p40_pd_kv_usage.json").write_text(json.dumps(stats, indent=2))

    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 10.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 10.0,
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
            "hatch.linewidth": 0.8,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.25), dpi=300, sharey=True)
    xs = np.arange(len(SYSTEMS))
    bw = 0.34

    panel_specs = [
        (
            axes[0],
            "p_mean",
            "p_avg_max",
            "p_rank_max",
            r"$\mathbf{(a)}$ Prefill Pool KV Usage (GLM-5.1, P40)",
        ),
        (
            axes[1],
            "d_mean",
            "d_avg_max",
            "d_rank_max",
            r"$\mathbf{(b)}$ Decode Pool KV Usage (GLM-5.1, P40)",
        ),
    ]

    for idx, (ax, k_mean, k_amax, k_rmax, subcap) in enumerate(panel_specs):
        ax.grid(axis="y", color="#dcdcdc", linestyle="--", linewidth=0.65, zorder=0)
        ax.set_axisbelow(True)

        for i, s in enumerate(SYSTEMS):
            st = stats[s["key"]]
            c = s["color"]
            v_mean = st[k_mean]
            v_amax = st[k_amax]
            v_rmax = st[k_rmax]

            x_l = xs[i] - bw / 2.0
            x_r = xs[i] + bw / 2.0

            # Mean bar (solid fill)
            ax.bar(
                x_l,
                v_mean,
                width=bw,
                color=c,
                edgecolor="#111111",
                linewidth=0.7,
                alpha=0.90,
                zorder=3,
            )
            # Pool-Avg Peak bar (white + colored hatch & edge)
            ax.bar(
                x_r,
                v_amax,
                width=bw,
                color="white",
                edgecolor=c,
                linewidth=1.1,
                hatch="////",
                zorder=3,
            )
            # Overlay thin black border on hatched bar for crispness
            ax.bar(
                x_r,
                v_amax,
                width=bw,
                facecolor="none",
                edgecolor="#111111",
                linewidth=0.65,
                zorder=4,
            )

            # Busiest-Rank Peak marker + vertical stem from Pool-Avg Peak
            if v_rmax > v_amax + 0.3:
                ax.plot(
                    [x_r, x_r],
                    [v_amax, v_rmax],
                    color="#333333",
                    linewidth=0.9,
                    linestyle=":",
                    zorder=4,
                )
            ax.scatter(
                [x_r],
                [v_rmax],
                marker="D",
                s=28,
                facecolor=c,
                edgecolor="#111111",
                linewidths=0.75,
                zorder=6,
            )

            # Value labels (avoid overlap when v_rmax is very close to v_amax, e.g. 97.2% vs 98.2%)
            ax.text(
                x_l,
                v_mean + 1.8,
                f"{v_mean:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.1,
                color="#111111",
                zorder=7,
            )
            if v_rmax - v_amax < 8.5:
                # Place Pool-Avg Peak inside top of hatched bar with white pill, Rank Peak above diamond
                ax.text(
                    x_r,
                    v_amax - 6.8,
                    f"{v_amax:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=7.7,
                    color="#111111",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.88),
                    zorder=7,
                )
                ax.text(
                    x_r,
                    v_rmax + 2.6,
                    f"{v_rmax:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.1,
                    fontweight="bold",
                    color="#111111",
                    zorder=7,
                )
            else:
                ax.text(
                    x_r,
                    v_amax + 1.8,
                    f"{v_amax:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    color="#222222",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.82),
                    zorder=7,
                )
                ax.text(
                    x_r,
                    v_rmax + 2.6,
                    f"{v_rmax:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.1,
                    fontweight="bold",
                    color="#111111",
                    zorder=7,
                )

        ax.set_xticks(xs)
        ax.set_xticklabels([s["label"] for s in SYSTEMS])
        ax.set_xlim(-0.55, len(SYSTEMS) - 0.45)
        ax.set_ylim(0, 114)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        if idx == 0:
            ax.set_ylabel("KV Cache Utilization (%)", labelpad=4)
        ax.text(
            0.5,
            -0.27,
            subcap,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=10.5,
        )

    handles = [
        Patch(facecolor="#666666", edgecolor="#111111", linewidth=0.7, alpha=0.90, label="Mean"),
        Patch(facecolor="white", edgecolor="#444444", linewidth=1.0, hatch="////", label="Pool-Avg Peak"),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor="#666666",
            markeredgecolor="#111111",
            markersize=5.6,
            label="Busiest-Rank Peak",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.525, 1.035),
        columnspacing=2.2,
        handlelength=1.9,
        handletextpad=0.55,
    )

    fig.text(
        0.525,
        -0.025,
        "*HiSparse DP8 reports GPU HBM KV usage only (excludes 64 GiB/rank host-DRAM pool). Window: Full [0, 1800)s.",
        ha="center",
        va="top",
        fontsize=8.3,
        color="#444444",
        style="italic",
    )

    fig.subplots_adjust(left=0.075, right=0.992, top=0.87, bottom=0.22, wspace=0.10)

    png_path = OUT_DIR / "fig_paper_glm51_p40_pd_kv_usage_bar.png"
    pdf_path = OUT_DIR / "fig_paper_glm51_p40_pd_kv_usage_bar.pdf"
    plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved:", png_path)
    print("Saved:", pdf_path)


if __name__ == "__main__":
    main()
