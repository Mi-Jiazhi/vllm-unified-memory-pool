#!/usr/bin/env python3
"""
Paper Supplementary / Analysis Figure — Mean TTFT vs. Concurrency across all 3 models.
Minimalist ACM SOSP / Aegaeon Style, matching Figure 1:
  (a) DeepSeek-V3.2 (135K):   P = 32..96 step 8 (9 points, pure Opt v2 WS-1A, 15s SLO guide)
  (b) GLM-5.1 (149K):         P = 8..64  step 8 (8 points, pure Opt v2 WS-1A, 15s SLO guide)
  (c) Mistral-Large-4 (512K): P = 4..32  step 4 (8 points, Opt v1, 30s SLO guide)
  Window: Full 30-min online evaluation [0, 1800)s.
  Systems (4 lines, exact match to Figure 1):
    - UnifiedKV (PP2xTP4)
    - vLLM (PP2xTP4)
    - vLLM (DP8xEP8)
    - HiSparse (DP8xEP8)

Outputs:
  - pd_dsv4_run/fig_paper_ttft_mean_3models.png (300 DPI)
  - pd_dsv4_run/fig_paper_ttft_mean_3models.pdf (Type-42 vector)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 10.2,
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
DSV_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32")
GLM_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51")
M4_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4")

STYLES = {
    "ukv":    dict(label="UnifiedKV (PP2×TP4)", color="#1f77b4", marker="o", lw=1.50, ms=4.3, ls="-", zorder=6),
    "nonukv": dict(label="vLLM (PP2×TP4)",      color="#d62728", marker="s", lw=1.40, ms=3.9, ls="-", zorder=5),
    "base":   dict(label="vLLM (DP8×EP8)",      color="#ff7f0e", marker="o", lw=1.45, ms=4.1, ls="-", zorder=4),
    "hs":     dict(label="HiSparse (DP8×EP8)",  color="#2ca02c", marker="o", lw=1.45, ms=4.1, ls="-", zorder=3),
}


def _read_ttft_mean(case_dir: Path) -> float:
    r = json.loads((case_dir / "summary_full.json").read_text())[0]
    assert r["status"] == "completed", f"Incomplete: {case_dir}"
    return r["ttft_ms"]["mean"] / 1000.0


def load_std(root: Path, pars):
    return {
        "ukv":    [_read_ttft_mean(root / f"ukv_tp4/p{p}_r12_popt_c2k_minl512_sticky_opt_v2_bsmla") for p in pars],
        "nonukv": [_read_ttft_mean(root / f"nonukv_pp2dp4_pp2tp4/p{p}_nonukv_pp2dp4_pp2tp4") for p in pars],
        "base":   [_read_ttft_mean(root / f"base_dp8/p{p}/base_dp8_p{p}") for p in pars],
        "hs":     [_read_ttft_mean(root / f"hisparse_dp8/p{p}/hisparse_dp8_p{p}") for p in pars],
    }


def load_m4(pars):
    mis = json.loads((M4_ROOT / "sweep_3sys_p4_to_p32_dspark3_isl512k.json").read_text())["full_0_1800"]
    return {
        "ukv":    [_read_ttft_mean(M4_ROOT / f"ukv_tp4/p{p}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v1") for p in pars],
        "nonukv": [_read_ttft_mean(M4_ROOT / f"nonukv_pp2dp4_pp2tp4/p{p}_nonukv_pp2dp4_pp2tp4") for p in pars],
        "base":   [mis["base_dp8"][str(p)]["ttft_ms"]["mean"] / 1000.0 for p in pars],
        "hs":     [mis["hisparse_dp8"][str(p)]["ttft_ms"]["mean"] / 1000.0 for p in pars],
    }


def main() -> None:
    panels = [
        dict(
            subcap=r"$\mathbf{(a)}$ DeepSeek-V3.2 (135K, 15s SLO)",
            pars=[32, 40, 48, 56, 64, 72, 80, 88, 96],
            slo_s=15.0,
            ylim=(7.0, 1400.0),
            yticks=[10, 15, 30, 100, 300, 1000],
            series=load_std(DSV_ROOT, [32, 40, 48, 56, 64, 72, 80, 88, 96]),
        ),
        dict(
            subcap=r"$\mathbf{(b)}$ GLM-5.1 (149K, 15s SLO)",
            pars=[8, 16, 24, 32, 40, 48, 56, 64],
            slo_s=15.0,
            ylim=(4.2, 800.0),
            yticks=[5, 15, 50, 150, 500],
            series=load_std(GLM_ROOT, [8, 16, 24, 32, 40, 48, 56, 64]),
        ),
        dict(
            subcap=r"$\mathbf{(c)}$ Mistral-Large-4 (512K, 30s SLO)",
            pars=[4, 8, 12, 16, 20, 24, 28, 32],
            slo_s=30.0,
            ylim=(10.0, 1600.0),
            yticks=[10, 30, 100, 300, 1000],
            series=load_m4([4, 8, 12, 16, 20, 24, 28, 32]),
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 2.85), dpi=300)

    for idx, (ax, pinfo) in enumerate(zip(axes, panels)):
        par_x = np.array(pinfo["pars"], dtype=float)
        x_span = par_x[-1] - par_x[0]
        x_lo = par_x[0] - x_span * 0.075
        x_hi = par_x[-1] + x_span * 0.075

        ax.axhline(pinfo["slo_s"], color="#999999", linestyle="--", linewidth=0.85, alpha=0.85, zorder=1)

        for skey in ("ukv", "nonukv", "base", "hs"):
            st = STYLES[skey]
            ys = np.array(pinfo["series"][skey], dtype=float)
            ax.plot(
                par_x, ys,
                color=st["color"], marker=st["marker"], linestyle=st["ls"],
                linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"],
            )

        ax.set_yscale("log")
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(*pinfo["ylim"])
        ax.set_xticks(par_x)
        ax.set_yticks(pinfo["yticks"])
        ax.set_yticklabels([str(y) for y in pinfo["yticks"]])
        ax.minorticks_off()

        if idx == 0:
            ax.set_ylabel("Mean TTFT (s)", labelpad=4)

        ax.set_xlabel("Concurrency", labelpad=3)
        ax.text(
            0.5, -0.34, pinfo["subcap"], transform=ax.transAxes,
            ha="center", va="top", fontsize=10.6,
        )

    handles = [
        Line2D(
            [0], [0], color=STYLES[k]["color"], marker=STYLES[k]["marker"],
            linestyle=STYLES[k]["ls"], linewidth=STYLES[k]["lw"],
            markersize=STYLES[k]["ms"], label=STYLES[k]["label"],
        )
        for k in ("ukv", "nonukv", "base", "hs")
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.525, 1.045), columnspacing=1.8, handlelength=2.1, handletextpad=0.55,
    )

    fig.subplots_adjust(left=0.062, right=0.992, top=0.87, bottom=0.25, wspace=0.19)

    png_path = OUT_DIR / "fig_paper_ttft_mean_3models.png"
    pdf_path = OUT_DIR / "fig_paper_ttft_mean_3models.pdf"
    plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved:", png_path)
    print("Saved:", pdf_path)


if __name__ == "__main__":
    main()
