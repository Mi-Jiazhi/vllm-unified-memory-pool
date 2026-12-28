#!/usr/bin/env python3
"""
Preview Figure: Mistral-Large-4-1T-A52B-NVFP4 Offline Fixed-BS Pure Decode (72K, No-MTP, 8xH20-3e).
Minimalist ACM SOSP / Aegaeon Style:
  (a) Pure Decode Pareto Frontier (Throughput vs. Median ITL)
  (b) Decode Latency Scaling vs. Batch Size (Median ITL vs. BS)

Uses existing completed offline fixed-BS benchmark summaries on disk.
"""
import json
from pathlib import Path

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
    "legend.fontsize": 9.6,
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
R4 = Path("/dockerdata/ukv3m/agentx_repro/runs4p4d/mistral4_nvfp4_ukv_1p1d_20261125")
M4R = OUT_DIR / "mistral4_nvfp4_runs"


def load_levels(path: Path, exclude_capped: bool = True):
    d = json.loads(path.read_text())
    pts = []
    for k, v in d["levels"].items():
        if not isinstance(v, dict):
            continue
        if exclude_capped and (v.get("capacity_capped") or (v.get("d_waiting") or 0) > 0.5):
            continue
        bs = int(v.get("target_bs") or k.replace("bs", ""))
        itl = v.get("itl_p50_ms") or v.get("itl_mean_ms") or v.get("itl_ms")
        gen = v.get("server_gen_tok_s") or v.get("gen_tok_s")
        if itl is not None and gen is not None:
            pts.append((bs, float(itl), float(gen)))
    pts.sort(key=lambda t: t[0])
    return pts


SERIES = [
    ("ukv_final",  "UnifiedKV (PP2×TP4, BSI)",  R4 / "M2_ukv_nvls_v4_bsi_ipcw_deferred/summary.json", dict(color="#1f77b4", marker="o", lw=1.65, ms=4.8, ls="-",  zorder=7)),
    ("ukv_dense",  "UnifiedKV (PP2×TP4, no-BSI)", R4 / "M2_ukv_nvls_v4_cta4_curve/summary.json",      dict(color="#6baed6", marker="o", lw=1.20, ms=3.4, ls="--", zorder=5)),
    ("nonukv_pp2", "vLLM (PP2×TP4)",            R4 / "M1_base3_pp2_curve/summary.json",               dict(color="#d62728", marker="s", lw=1.45, ms=4.0, ls="-",  zorder=6)),
    ("base_dp8",   "vLLM (DP8×EP8)",            M4R / "M4_nvfp4_72k_base3_dp8/summary.json",          dict(color="#ff7f0e", marker="o", lw=1.50, ms=4.2, ls="-",  zorder=4)),
    ("hs_tp8",     "HiSparse (PP1×TP8)",        M4R / "M4_nvfp4_72k_hisparse_pp1_tp8/summary.json",   dict(color="#2ca02c", marker="^", lw=1.45, ms=4.3, ls="-",  zorder=3)),
    ("base_tp8",   "vLLM (PP1×TP8)",            M4R / "M4_nvfp4_72k_base3_pp1_tp8/summary.json",      dict(color="#9467bd", marker="D", lw=1.35, ms=3.8, ls="-",  zorder=3)),
]


def main():
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.4, 3.15), dpi=300)

    # Subtle 50 ms reference line (20 tok/s/user)
    ax0.axvline(50.0, color="#999999", linestyle="--", linewidth=0.85, alpha=0.8, zorder=1)
    ax1.axhline(50.0, color="#999999", linestyle="--", linewidth=0.85, alpha=0.8, zorder=1)

    xlim0 = (12.0, 92.0)
    for key, label, path, st in SERIES:
        pts = load_levels(path)
        bss = [t[0] for t in pts]
        itls = [t[1] for t in pts]
        gens = [t[2] for t in pts]

        ax0.plot(itls, gens, **st)
        ax1.plot(bss, itls, **st)

        # Horizontal peak line in (a) for main curves
        if key in ("ukv_final", "nonukv_pp2", "base_dp8", "hs_tp8", "base_tp8"):
            ax0.plot([xlim0[0], itls[-1]], [gens[-1], gens[-1]],
                     color=st["color"], linestyle="--", linewidth=0.72, alpha=0.45, zorder=1)

    ax0.set_xlim(*xlim0)
    ax0.set_ylim(0, 1180)
    ax0.set_xticks([20, 35, 50, 65, 80])
    ax0.set_yticks([0, 250, 500, 750, 1000])
    ax0.set_xlabel("Median ITL (ms)", labelpad=3)
    ax0.set_ylabel("Decode Throughput (tok/s)", labelpad=4)
    ax0.text(0.5, -0.29, r"$\mathbf{(a)}$ Pure Decode Pareto Frontier (72K, No-MTP)",
             transform=ax0.transAxes, ha="center", va="top", fontsize=10.4)

    ax1.set_xlim(0, 74)
    ax1.set_ylim(10, 92)
    ax1.set_xticks([0, 16, 32, 48, 64])
    ax1.set_yticks([20, 40, 60, 80])
    ax1.set_xlabel("Decode Batch Size (bs)", labelpad=3)
    ax1.set_ylabel("Median ITL (ms)", labelpad=4)
    ax1.text(0.5, -0.29, r"$\mathbf{(b)}$ ITL Scaling & KV Capacity Ceiling (72K)",
             transform=ax1.transAxes, ha="center", va="top", fontsize=10.4)

    handles = [
        Line2D([0], [0], color=st["color"], marker=st["marker"], linestyle=st["ls"],
               linewidth=st["lw"], markersize=st["ms"], label=label)
        for _, label, _, st in SERIES
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=3, frameon=False,
        bbox_to_anchor=(0.52, 1.075), columnspacing=1.5, handlelength=2.1, handletextpad=0.5,
    )

    fig.subplots_adjust(left=0.085, right=0.99, top=0.83, bottom=0.23, wspace=0.22)

    png_path = OUT_DIR / "fig_preview_mistral4_72k_offline_decode.png"
    pdf_path = OUT_DIR / "fig_preview_mistral4_72k_offline_decode.pdf"
    plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved:", png_path)


if __name__ == "__main__":
    main()
