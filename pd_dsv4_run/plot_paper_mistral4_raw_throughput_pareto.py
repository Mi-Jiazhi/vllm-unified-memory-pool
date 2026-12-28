#!/usr/bin/env python3
"""
Paper Figure — Mistral-Large-4 (1T-A52B, NVFP4, 512K, DSpark k=3, 32xH20-3e 2P2D):
Raw Output Throughput vs. Per-User Decode Speed (1000 / Median ITL) Pareto Frontier.

Minimalist ACM SOSP / Aegaeon Style, matching Paper Figures 1 & 2:
  - Classic STIXGeneral serif typography, Type-42 vector PDF, 4-sided black box
  - Frameless single-row top legend matching Fig 2 palette:
      UnifiedKV (PP2xTP4) [Opt v3, Wave B v3 Cluster-4 DPM] : #1f77b4 (blue, circle)
      vLLM (PP2xTP4)      [pure HBM TP4]                    : #d62728 (red, square)
      vLLM (DP8xEP8)      [pure HBM DP8]                    : #ff7f0e (orange, triangle)
      HiSparse (DP8xEP8)  [HBM + 64 GiB/rank Host Pool]     : #2ca02c (green, diamond)
  - Solid lines connect clean Pareto-optimal (maximize speed, maximize throughput)
    operating points; dominated / post-collapse overload points are shown as faint
    hollow markers for full transparency.

Outputs:
  - pd_dsv4_run/fig_paper_mistral4_raw_pareto_full.{png,pdf}   (single-panel Full [0,1800)s)
  - pd_dsv4_run/fig_paper_mistral4_raw_pareto_2panel.{png,pdf} (2-panel Full + Steady)
"""
from __future__ import annotations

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
    "axes.labelsize": 10.8,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.8,
    "axes.linewidth": 1.05,
    "axes.edgecolor": "#000000",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
M4_ROOT = Path(
    "/dockerdata/ukv3m/agentx_repro/runs12n/"
    "agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4"
)
SWEEP_JSON = M4_ROOT / "sweep_3sys_p4_to_p32_dspark3_isl512k_opt_v1.json"

PARS = [4, 8, 12, 16, 20, 24, 28, 32]

STYLES = {
    "ukv":    dict(label="UnifiedKV (PP2×TP4)", color="#1f77b4", marker="o", lw=1.95, ms=5.4, zorder=6),
    "nonukv": dict(label="vLLM (PP2×TP4)",      color="#d62728", marker="s", lw=1.50, ms=4.5, zorder=5),
    "base":   dict(label="vLLM (DP8×EP8)",      color="#ff7f0e", marker="^", lw=1.50, ms=4.9, zorder=4),
    "hs":     dict(label="HiSparse (DP8×EP8)",  color="#2ca02c", marker="D", lw=1.50, ms=4.3, zorder=3),
}


def pareto_max_xy(pts: list[tuple[int, float, float]]):
    """Split (par, speed, tps) into clean Pareto frontier and dominated/collapsed points.

    Points at higher concurrency whose throughput collapses below the P=4 baseline
    are classified as overload/collapsed points (rendered hollow) so HBM OOM collapse
    does not create an artificial high-speed low-throughput tail on the solid frontier.
    """
    p4_tps = next((y for p, _, y in pts if p == 4), 0.0)
    cand, dom = [], []
    for pt in pts:
        if pt[0] > 4 and pt[2] < p4_tps:
            dom.append(pt)
        else:
            cand.append(pt)

    pareto = []
    for i, (p, x, y) in enumerate(cand):
        is_dom = any(
            (x2 >= x and y2 >= y) and (x2 > x or y2 > y)
            for j, (_, x2, y2) in enumerate(cand) if i != j
        )
        (dom if is_dom else pareto).append((p, x, y))
    pareto.sort(key=lambda t: t[1])
    return pareto, dom


def load_window(win_key: str) -> dict[str, list[tuple[int, float, float]]]:
    sweep = json.loads(SWEEP_JSON.read_text())[win_key]
    fn = "summary_full.json" if win_key == "full_0_1800" else "summary_steady900.json"

    out: dict[str, list[tuple[int, float, float]]] = {k: [] for k in ("ukv", "nonukv", "base", "hs")}
    for p in PARS:
        # UnifiedKV Opt v3 (Cluster-4 DPM, P=4, 8, 16, 32)
        ru = sweep.get("ukv_tp4_opt_v3", {}).get(str(p))
        # vLLM PP2xTP4 (nonUKV)
        f_non = M4_ROOT / f"nonukv_pp2dp4_pp2tp4/p{p}_nonukv_pp2dp4_pp2tp4/{fn}"
        rn = json.loads(f_non.read_text())[0] if f_non.exists() else None
        rb = sweep["base_dp8"].get(str(p))
        rh = sweep["hisparse_dp8"].get(str(p))

        for skey, r in (("ukv", ru), ("nonukv", rn), ("base", rb), ("hs", rh)):
            if not r:
                continue
            itl = (r.get("itl_ms") or {}).get("p50")
            sw = r.get("send_window") or {}
            gen = (sw.get("decode") or {}).get("server_gen_tok_s")
            if gen is None:
                gen = sw.get("output_tok_s_est")
            if itl is not None and itl > 0 and gen is not None:
                out[skey].append((p, 1000.0 / float(itl), float(gen)))
    return out


def draw_pareto_panel(
    ax: plt.Axes,
    series: dict[str, list[tuple[int, float, float]]],
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    xticks: list[int],
    yticks: list[int],
    annotate_mode: str,
) -> None:
    ax.grid(True, linestyle=":", linewidth=0.65, color="#d8dde6", alpha=0.9, zorder=0)

    # 20 ms ITL (50 tok/s/user) reference guide (label placed in open lower space)
    ax.axvline(50.0, color="#8c8c8c", linestyle="--", linewidth=0.9, alpha=0.85, zorder=1)
    ax.text(
        50.7, ylim[0] + 12.0, "20 ms ITL",
        fontsize=8.6, color="#555555", ha="left", va="bottom",
    )

    peak_map: dict[str, tuple[float, float]] = {}
    for skey in ("hs", "base", "nonukv", "ukv"):
        st = STYLES[skey]
        pareto, dom = pareto_max_xy(series[skey])
        px = [t[1] for t in pareto]
        py = [t[2] for t in pareto]
        if px:
            ax.plot(
                px, py,
                color=st["color"], marker=st["marker"],
                linewidth=st["lw"], markersize=st["ms"],
                markeredgecolor="white", markeredgewidth=0.45,
                zorder=st["zorder"],
            )
            # Peak throughput point (leftmost point on descending Pareto frontier)
            peak_pt = max(pareto, key=lambda t: t[2])
            peak_map[skey] = (peak_pt[1], peak_pt[2])
            ax.plot(
                [xlim[0], peak_pt[1]], [peak_pt[2], peak_pt[2]],
                color=st["color"], linestyle="--", linewidth=0.75, alpha=0.42, zorder=1,
            )

        if dom:
            dx = [t[1] for t in dom]
            dy = [t[2] for t in dom]
            ax.scatter(
                dx, dy, s=22, marker=st["marker"],
                facecolors="white", edgecolors=st["color"],
                linewidths=0.95, alpha=0.55, zorder=2,
            )

        # Clean concurrency annotations on UnifiedKV points
        if skey == "ukv":
            for p, x0, y0 in pareto:
                if annotate_mode == "full":
                    offsets = {
                        32: (0.8, 10.0, "left", "bottom"),
                        16: (1.5, 9.0, "left", "bottom"),
                        8:  (-1.8, -11.0, "right", "top"),
                        4:  (0.4, 12.0, "center", "bottom"),
                    }
                else:
                    offsets = {
                        32: (1.5, 10.0, "left", "bottom"),
                        16: (1.6, 10.0, "left", "bottom"),
                        8:  (-1.8, -11.0, "right", "top"),
                        4:  (0.4, 12.0, "center", "bottom"),
                    }
                dx, dy, ha, va = offsets.get(p, (1.5, 8.0, "left", "bottom"))
                ax.text(
                    x0 + dx, y0 + dy, f"P{p}",
                    fontsize=8.6, fontweight="bold", color=st["color"],
                    ha=ha, va=va, zorder=7,
                )

    # Concise gain callout arrow (Full: 1.71x peak throughput; Steady: +11.5 tok/s/u at peak)
    if annotate_mode == "full" and "ukv" in peak_map and "nonukv" in peak_map:
        ux, uy = peak_map["ukv"]
        by = max(peak_map["nonukv"][1], peak_map["hs"][1], peak_map["base"][1])
        ax.annotate(
            "", xy=(45.2, uy), xytext=(45.2, by),
            arrowprops=dict(arrowstyle="<->", color="#1f77b4", lw=1.05, shrinkA=1, shrinkB=1),
            zorder=7,
        )
        ax.text(
            44.5, 0.5 * (uy + by), f"{uy / by:.2f}×\npeak",
            fontsize=8.6, fontweight="bold", color="#1f77b4",
            ha="right", va="center", linespacing=0.95, zorder=7,
        )
    elif annotate_mode == "steady" and "ukv" in peak_map and "hs" in peak_map:
        ux, uy = peak_map["ukv"]
        hx, hy = peak_map["hs"]
        ay = uy + 20.0
        ax.plot([hx, hx], [hy + 5.0, ay + 4.0], color="#8c8c8c", linestyle=":", linewidth=0.8, zorder=1)
        ax.plot([ux, ux], [uy + 5.0, ay + 4.0], color="#8c8c8c", linestyle=":", linewidth=0.8, zorder=1)
        ax.annotate(
            "", xy=(ux, ay), xytext=(hx, ay),
            arrowprops=dict(arrowstyle="<->", color="#1f77b4", lw=1.05, shrinkA=1, shrinkB=1),
            zorder=7,
        )
        ax.text(
            0.5 * (ux + hx), ay + 8.0, f"+{ux - hx:.1f} tok/s/u",
            fontsize=8.4, fontweight="bold", color="#1f77b4",
            ha="center", va="bottom", zorder=7,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xlabel("Per-User Decode Speed (tok/s/user)", labelpad=4)


def make_legend_handles() -> list[Line2D]:
    return [
        Line2D(
            [0], [0],
            color=STYLES[k]["color"], marker=STYLES[k]["marker"],
            linewidth=STYLES[k]["lw"], markersize=STYLES[k]["ms"],
            markeredgecolor="white", markeredgewidth=0.4,
            label=STYLES[k]["label"],
        )
        for k in ("ukv", "nonukv", "base", "hs")
    ]


def main() -> None:
    full_s = load_window("full_0_1800")
    steady_s = load_window("steady_900_1800")

    # 1) Single-panel camera-ready paper figure (Full [0, 1800)s)
    fig, ax = plt.subplots(figsize=(5.5, 3.65), dpi=300)
    draw_pareto_panel(
        ax, full_s,
        xlim=(38.0, 92.5),
        ylim=(0.0, 520.0),
        xticks=[40, 50, 60, 70, 80, 90],
        yticks=[0, 100, 200, 300, 400, 500],
        annotate_mode="full",
    )
    ax.set_ylabel("Raw Output Throughput (tok/s)", labelpad=5)

    handles = make_legend_handles()
    fig.legend(
        handles=handles, loc="upper center", ncol=2, frameon=False,
        bbox_to_anchor=(0.54, 1.02), columnspacing=1.6, handlelength=2.0, handletextpad=0.5,
    )
    fig.subplots_adjust(left=0.13, right=0.985, top=0.83, bottom=0.145)

    p_png = OUT_DIR / "fig_paper_mistral4_raw_pareto_full.png"
    p_pdf = OUT_DIR / "fig_paper_mistral4_raw_pareto_full.pdf"
    plt.savefig(p_png, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.savefig(p_pdf, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved:", p_png)
    print("Saved:", p_pdf)

    # 2) Two-panel companion paper figure ((a) Full [0,1800)s + (b) Steady [900,1800)s)
    fig2, axes = plt.subplots(1, 2, figsize=(9.6, 3.55), dpi=300)
    draw_pareto_panel(
        axes[0], full_s,
        xlim=(38.0, 92.5),
        ylim=(0.0, 520.0),
        xticks=[40, 50, 60, 70, 80, 90],
        yticks=[0, 100, 200, 300, 400, 500],
        annotate_mode="full",
    )
    axes[0].set_ylabel("Raw Output Throughput (tok/s)", labelpad=5)
    axes[0].text(
        0.5, -0.25, r"$\mathbf{(a)}$ Full Window $[0, 1800)\,\mathrm{s}$",
        transform=axes[0].transAxes, ha="center", va="top", fontsize=10.5,
    )

    draw_pareto_panel(
        axes[1], steady_s,
        xlim=(38.0, 92.5),
        ylim=(0.0, 520.0),
        xticks=[40, 50, 60, 70, 80, 90],
        yticks=[0, 100, 200, 300, 400, 500],
        annotate_mode="steady",
    )
    axes[1].text(
        0.5, -0.25, r"$\mathbf{(b)}$ Steady Window $[900, 1800)\,\mathrm{s}$",
        transform=axes[1].transAxes, ha="center", va="top", fontsize=10.5,
    )

    fig2.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.53, 1.02), columnspacing=1.8, handlelength=2.1, handletextpad=0.55,
    )
    fig2.subplots_adjust(left=0.075, right=0.99, top=0.87, bottom=0.22, wspace=0.14)

    p2_png = OUT_DIR / "fig_paper_mistral4_raw_pareto_2panel.png"
    p2_pdf = OUT_DIR / "fig_paper_mistral4_raw_pareto_2panel.pdf"
    plt.savefig(p2_png, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.savefig(p2_pdf, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig2)
    print("Saved:", p2_png)
    print("Saved:", p2_pdf)


if __name__ == "__main__":
    main()
