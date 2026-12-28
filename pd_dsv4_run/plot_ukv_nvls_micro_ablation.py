#!/usr/bin/env python3
"""Generate publication-quality 3-panel micro-ablation figure for UKV NVLS (CTA=4).

Reads `/tmp/paper_nvls_ablation_20261204.json` and emits:
  - pd_dsv4_run/fig_ukv_nvls_micro_ablation_20261204.pdf (vector for LaTeX)
  - pd_dsv4_run/fig_ukv_nvls_micro_ablation_20261204.png (300 DPI preview)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Publication typography & clean vector PDF embedding (Type 42 TrueType)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

JSON_PATH = Path("/tmp/paper_nvls_ablation_20261204.json")
OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
OUT_PNG = OUT_DIR / "fig_ukv_nvls_micro_ablation_20261204.png"
OUT_PDF = OUT_DIR / "fig_ukv_nvls_micro_ablation_20261204.pdf"

KEYS = [
    "Baseline (512t 2stg + Pull Snap + 2fence)",
    "Step 1   (256t 3stg + Pull Snap + 1fence)",
    "Step 1+2 (256t 3stg + Push Ring + 1fence)",
]
SHORT_NAMES = [
    "Baseline (512t 2-stg + Pull + 2-fence)",
    "+Step 1 (256t 3-stg 0-spill + 1-fence)",
    "+Step 1+2 (+ P-Local Push Ring)",
]

# Colorblind-safe Okabe-Ito-inspired palette
COLORS = ["#6C757D", "#0072B2", "#009E73"]
LIGHT_COLORS = ["#CED4DA", "#A6CEE3", "#A7E0C9"]
MARKERS = ["o", "s", "^"]
HATCHES = ["///", "...", ""]


def main() -> None:
    with JSON_PATH.open("r") as f:
        data = json.load(f)

    fig, axes = plt.subplots(
        1, 3, figsize=(13.6, 4.15), gridspec_kw={"width_ratios": [1.18, 1.08, 1.12]}
    )
    fig.subplots_adjust(left=0.055, right=0.955, top=0.80, bottom=0.17, wspace=0.30)

    # =========================================================================
    # Panel (a): Decode-Observed Per-Layer Latency (DPM + Exposed Wait, P50/P99)
    # =========================================================================
    ax = axes[0]
    scen_keys = ["4P_436KiB", "4P_436KiB_with_GEMM", "4P_2.6MiB"]
    scen_labels = [
        "463 KiB/P\n(Quiet Mean)",
        "463 KiB/P\n(+Prefill GEMM)",
        "2.63 MiB/P\n(Heavy Tail)",
    ]
    x = np.arange(len(scen_keys))
    w = 0.25

    for m_idx, k in enumerate(KEYS):
        offsets = x + (m_idx - 1) * (w + 0.02)
        dpm_vals = []
        wait_vals = []
        tot_p50 = []
        p99_err = []
        for sk in scen_keys:
            entry = data[k][sk]
            if "d_dpm" in entry:
                dpm = entry["d_dpm"]["p50"]
            else:
                dpm = entry["d_e2e"]["p50"] - entry["d_wait"]["p50"]
            wait = entry["d_wait"]["p50"]
            e2e_50 = entry["d_e2e"]["p50"]
            e2e_99 = entry["d_e2e"]["p99"]
            dpm_vals.append(dpm)
            wait_vals.append(wait)
            tot_p50.append(e2e_50)
            p99_err.append(max(0.0, e2e_99 - e2e_50))

        # Lower stack: DPM kernel (neutral light tint)
        ax.bar(
            offsets,
            dpm_vals,
            width=w,
            color=LIGHT_COLORS[m_idx],
            edgecolor=COLORS[m_idx],
            linewidth=0.9,
            zorder=3,
        )
        # Upper stack: Exposed Decode stall (D-wait)
        bars = ax.bar(
            offsets,
            wait_vals,
            bottom=dpm_vals,
            width=w,
            color=COLORS[m_idx],
            edgecolor="#222222",
            linewidth=0.7,
            hatch=HATCHES[m_idx] if m_idx == 0 else None,
            label=SHORT_NAMES[m_idx],
            zorder=3,
        )
        # Upper P99 whisker
        ax.errorbar(
            offsets,
            tot_p50,
            yerr=[np.zeros(len(tot_p50)), p99_err],
            fmt="none",
            ecolor="#222222",
            elinewidth=1.0,
            capsize=2.6,
            capthick=0.9,
            zorder=4,
        )
        # Direct value labels on top of P99 cap
        for xi, t50, err, wt in zip(offsets, tot_p50, p99_err, wait_vals):
            ax.text(
                xi,
                t50 + err + 1.3,
                f"{t50:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if m_idx == 2 else "normal",
                color=COLORS[m_idx] if m_idx > 0 else "#444444",
            )
            # Annotate exposed wait inside upper bar when tall enough
            if wt >= 8.5:
                ax.text(
                    xi,
                    (t50 - wt / 2.0),
                    f"{wt:.1f}",
                    ha="center",
                    va="center",
                    fontsize=7.0,
                    color="white",
                    fontweight="bold",
                )

    # Callout badges cleanly positioned above each group with zero bar overlap
    callouts = [
        (0.10, 51.5, "Wait −59%\n(16.9→6.9 µs)"),
        (1.04, 53.5, "Wait −54%\n(+0.00% GEMM)"),
        (2.14, 74.5, "E2E −21.5 µs\n(1.35×)"),
    ]
    for cx, cy, ctxt in callouts:
        ax.text(
            cx,
            cy,
            ctxt,
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#006B4E",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="#E8F8F2",
                edgecolor="#009E73",
                linewidth=0.7,
            ),
            zorder=5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(scen_labels)
    ax.set_ylabel("Decode Per-Layer Latency (µs)")
    ax.set_ylim(0, 108)
    ax.set_title("(a) Decode Round-Trip: DPM + Exposed Wait")
    ax.text(
        0.02,
        0.97,
        "Light = DPM (~25 µs) | Solid = Exposed Wait (D-wait)\nBars = P50, Whiskers = P99 (n=500 rounds)",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.2,
        color="#444444",
    )

    # =========================================================================
    # Panel (b): LogGP Scaling (P-tot P50 vs. Payload Size, 4P->4D & 1P->4D)
    # =========================================================================
    ax = axes[1]
    p4_shapes = ["4P_128KiB", "4P_436KiB", "4P_1MiB", "4P_2.6MiB"]
    x_grid = np.linspace(0.0, 2.85, 100)  # MiB

    for m_idx, k in enumerate(KEYS):
        xs_mib = np.array([data[k][s]["kib"] / 1024.0 for s in p4_shapes])
        ys_p50 = np.array([data[k][s]["ptot"]["p50"] for s in p4_shapes])
        ys_p99 = np.array([data[k][s]["ptot"]["p99"] for s in p4_shapes])

        # Exact fitted LogGP line (4P->4D)
        lg4 = data[k]["loggp_4P_ptot_p50"]
        y_fit = lg4["alpha_us"] + (x_grid * 1024.0 * 1024.0) / (lg4["bw_1x_gbs"] * 1e3)
        ls = "--" if m_idx == 0 else ("-." if m_idx == 1 else "-")
        ax.plot(x_grid, y_fit, color=COLORS[m_idx], linestyle=ls, linewidth=1.6, zorder=3)
        ax.errorbar(
            xs_mib,
            ys_p50,
            yerr=[np.zeros_like(ys_p50), np.maximum(0.0, ys_p99 - ys_p50)],
            fmt=MARKERS[m_idx],
            color=COLORS[m_idx],
            markersize=5.6,
            markeredgecolor="#222222",
            markeredgewidth=0.6,
            elinewidth=0.9,
            capsize=2.2,
            zorder=4,
        )

    # Also plot Step 1+2 1P->4D points & fitted line (no 4P incast)
    k_opt = KEYS[2]
    xs_1p = np.array([data[k_opt]["1P_436KiB"]["kib"] / 1024.0, data[k_opt]["1P_2.6MiB"]["kib"] / 1024.0])
    ys_1p = np.array([data[k_opt]["1P_436KiB"]["ptot"]["p50"], data[k_opt]["1P_2.6MiB"]["ptot"]["p50"]])
    lg1 = data[k_opt]["loggp_1P_ptot_p50"]
    y_fit_1p = lg1["alpha_us"] + (x_grid * 1024.0 * 1024.0) / (lg1["bw_1x_gbs"] * 1e3)
    ax.plot(
        x_grid,
        y_fit_1p,
        color="#009E73",
        linestyle=":",
        linewidth=1.5,
        alpha=0.95,
        zorder=2,
    )
    ax.scatter(
        xs_1p,
        ys_1p,
        marker="^",
        s=42,
        facecolors="white",
        edgecolors="#009E73",
        linewidths=1.3,
        zorder=5,
        label="Step 1+2 (1P→4D, no incast)",
    )

    # Direct LogGP equation labels positioned cleanly in whitespace
    ax.annotate(
        "Baseline (4P): 10.4 + B / 58.0 GB/s",
        xy=(2.25, 50.8),
        xytext=(0.76, 63.0),
        fontsize=7.3,
        color="#495057",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#777777", lw=0.75),
    )
    ax.annotate(
        "+Step 1 (4P): 6.7 + B / 74.4 GB/s",
        xy=(2.18, 37.3),
        xytext=(0.76, 51.8),
        fontsize=7.3,
        color="#005B8F",
        fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85),
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=0.75),
    )
    ax.annotate(
        "+Step 1+2 (4P): 7.3 + B / 81.5 GB/s",
        xy=(2.10, 34.2),
        xytext=(0.95, 22.8),
        fontsize=7.3,
        color="#007A59",
        fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color="#009E73", lw=0.8),
    )
    ax.annotate(
        "+Step 1+2 (1P, hollow △):\n6.2 + B / 102.2 GB/s (4× 408.7)",
        xy=(2.69, 33.9),
        xytext=(0.98, 5.5),
        fontsize=7.2,
        color="#006B4E",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F8F2", edgecolor="#009E73", lw=0.65),
        arrowprops=dict(arrowstyle="->", color="#009E73", lw=0.8),
    )

    # Vertical reference for online GLM-5.1 P=40 mean payload
    ax.axvline(463.3 / 1024.0, color="#999999", linestyle=":", linewidth=0.9, zorder=1)
    ax.text(
        463.3 / 1024.0 - 0.04,
        46.0,
        "Online\nmean\n463 KiB",
        fontsize=6.9,
        color="#666666",
        va="top",
        ha="right",
    )

    ax.set_xlabel("Per-Producer Payload per Layer (MiB)")
    ax.set_ylabel("Producer Transfer Time P-tot (µs)")
    ax.set_xlim(0.0, 2.90)
    ax.set_ylim(0.0, 70.0)
    ax.set_title("(b) LogGP Scaling (1.51 rows/pg, CTA=4)")

    # =========================================================================
    # Panel (c): Marginal & Effective Bandwidth vs. H20 Hardware Roofline
    # =========================================================================
    ax = axes[2]
    bw_groups = [
        "4P→4D\n463 KiB\n(Effective)",
        "4P→4D\nMarginal\n(Incast)",
        "1P→4D\nMarginal\n(No Incast)",
    ]
    gx = np.arange(len(bw_groups))
    bw_w = 0.25

    for m_idx, k in enumerate(KEYS):
        offsets = gx + (m_idx - 1) * (bw_w + 0.02)
        vals_1x = [
            data[k]["4P_436KiB"]["bw_1x_gbs"],
            data[k]["loggp_4P_ptot_p50"]["bw_1x_gbs"],
            data[k]["loggp_1P_ptot_p50"]["bw_1x_gbs"],
        ]
        ax.bar(
            offsets,
            vals_1x,
            width=bw_w,
            color=COLORS[m_idx],
            edgecolor="#222222",
            linewidth=0.7,
            hatch=HATCHES[m_idx] if m_idx == 0 else None,
            zorder=3,
        )
        for xi, v in zip(offsets, vals_1x):
            ax.text(
                xi,
                v + 2.2,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if m_idx == 2 else "normal",
                color=COLORS[m_idx] if m_idx > 0 else "#444444",
            )

    # Hardware rooflines measured in Step 0 on the same 8xH20-3e node
    ax.axhline(95.8, color="#D55E00", linestyle="--", linewidth=1.2, zorder=2)
    ax.text(
        -0.44,
        98.5,
        "4P→4D Incast RX Ceiling\n95.8 GB/s/P (383 GB/s/D)",
        fontsize=7.0,
        color="#B84B00",
        fontweight="bold",
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="square,pad=0.10", facecolor="white", edgecolor="none", alpha=0.82),
    )
    ax.axhline(146.6, color="#7A3E9D", linestyle=":", linewidth=1.2, zorder=2)
    ax.text(
        -0.44,
        149.0,
        "1P 4-CTA Sparse Kernel Ceiling: 146.6 GB/s",
        fontsize=7.2,
        color="#5E2D79",
        fontweight="bold",
        va="bottom",
        ha="left",
    )

    # Highlight 85% saturation & +72% jump with zero overlap
    ax.annotate(
        "85% of\nRX wall",
        xy=(1 + bw_w + 0.02, 84.5),
        xytext=(1.18, 121.0),
        fontsize=7.2,
        color="#006B4E",
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#009E73", lw=0.8),
    )
    ax.annotate(
        "+72% vs Base\n(409 GB/s 4×)",
        xy=(2 + bw_w + 0.02, 108.0),
        xytext=(2.05, 124.5),
        fontsize=7.1,
        color="#006B4E",
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#E8F8F2", edgecolor="#009E73", lw=0.6),
        arrowprops=dict(arrowstyle="->", color="#009E73", lw=0.8),
    )

    ax.set_xticks(gx)
    ax.set_xticklabels(bw_groups)
    ax.set_ylabel("Per-P Source Bandwidth 1× (GB/s)")
    ax.set_ylim(0, 165)
    ax.set_title("(c) Source & 4× Multicast BW vs. Roofline")

    # Secondary right y-axis: 4x NVLS hardware multicast aggregate bandwidth
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.set_ylim(0, 165 * 4)
    ax2.set_ylabel("4-TP NVLS Multicast Equiv. 4× (GB/s)", color="#333333")
    ax2.tick_params(axis="y", labelsize=8.5)
    ax2.grid(False)

    # Shared figure-level legend at top
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.985),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        columnspacing=1.6,
        handletextpad=0.6,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"Saved:\n  {OUT_PDF}\n  {OUT_PNG}")


if __name__ == "__main__":
    main()
