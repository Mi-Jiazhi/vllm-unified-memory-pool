#!/usr/bin/env python3
"""Generate publication-quality Fig. 5 for GLM-5.1-FP8 (Symmetric 8-GPU DP8 P & D):
Interconnect requirements for prefill-prefix loading and decode-time KV retrieval.

Both panels evaluate an 8xH20-3e node under 8-GPU DP8 (non-replicated KV):
  - Panel (a): 8-GPU DP8 prefix loading over 8-NIC RDMA (256K..1.5M aggregate
    prefix tokens = 8 x 32K..192K, 16.1..96.6 GB total) vs. 1 DP8 8K prefill step.
  - Panel (b): 8-GPU DP8 decode KV retrieval across node-aggregate batch sizes
    bs = 64..512 (8..64 req/GPU, MTP k=1, topk=2048, 10% logical miss w/ 1.19x
    MTP dedup), reporting LogGP marginal bandwidth (per-GPU & 8-GPU aggregate)
    harmonized with Evaluation Fig. 12 (fig_ukv_vs_hisparse_transfer_20261204.pdf).

Reads raw hardware measurements from:
  pd_dsv4_run/data_fig5_glm51_interconnect.json

Outputs:
  pd_dsv4_run/fig_glm51_asymmetric_offloading_motivation.pdf
  pd_dsv4_run/fig_glm51_asymmetric_offloading_motivation.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11.0,
        "axes.labelsize": 11.5,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.2,
        "legend.fontsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
DATA_PATH = OUT_DIR / "data_fig5_glm51_interconnect.json"
OUT_PDF = OUT_DIR / "fig_glm51_asymmetric_offloading_motivation.pdf"
OUT_PNG = OUT_DIR / "fig_glm51_asymmetric_offloading_motivation.png"

C_GREEN = "#009E73"
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_SLATE = "#334155"
C_SHADE_OK = "#10B981"
C_SHADE_BAD = "#EF4444"


def main() -> None:
    data = json.loads(DATA_PATH.read_text())

    # Panel (a): 8-GPU x 8-NIC DP8 GLM-5.1 aggregate prefix loading (256K..1.5M)
    pa_loc = data["panel_a"]["full_78l_local_rdma"]["points"]
    pa_rem = data["panel_a"]["full_78l_remote_rdma"]["points"]
    ctx_ks = [32, 64, 96, 128, 160, 192]
    agg_labels = ["256K", "512K", "768K", "1M", "1.25M", "1.5M"]
    x_a = np.arange(len(ctx_ks))

    y_loc = [pa_loc[str(k)]["max_s"] for k in ctx_ks]
    y_rem = [pa_rem[str(k)]["max_s"] for k in ctx_ks]
    avg_loc_agg = float(np.mean([pa_loc[str(k)]["agg_bw_gbs"] for k in ctx_ks]))
    avg_rem_agg = float(np.mean([pa_rem[str(k)]["agg_bw_gbs"] for k in ctx_ks]))
    prefill_step_s = float(data["panel_a"]["prefill_step_8k_dp8_bs1_s"])  # 3.311 s

    # Panel (b): 8-GPU DP8 Decode KV retrieval (node-aggregate bs = 16..96)
    pb = data["panel_b_dp8_96"]
    bss = [16, 32, 48, 64, 80, 96]
    y_attn = [pb["flashmla_dp8"][str(b)]["local_90_p50_us"] for b in bss]
    y_pcie = [pb["pcie_8gpu_dp8"][str(b)]["gather_sync_p50_us"] for b in bss]
    y_nvl = [pb["nvlink_8gpu_dp8"][str(b)]["gather_sync_p50_us"] for b in bss]

    bw_pcie_agg = float(pb["loggp_fits"]["pcie_8gpu_dp8"]["bw_agg_8gpu_gbs"])
    bw_nvl_agg = float(pb["loggp_fits"]["nvlink_8gpu_dp8"]["bw_agg_8gpu_gbs"])
    speedup_96 = y_pcie[-1] / y_nvl[-1]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.8, 3.05))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.95, bottom=0.28, wspace=0.31)

    # ==================================================================
    # Panel (a): Prefill Prefix Offloading (8-GPU DP8, Once / Req)
    # ==================================================================
    ax_a.grid(axis="y", linestyle=":", linewidth=0.6, color="#CBD5E1", alpha=0.85, zorder=0)

    y_rdma_upper = np.maximum(y_loc, y_rem)
    ax_a.fill_between(
        x_a,
        y_rdma_upper,
        prefill_step_s,
        color=C_SHADE_OK,
        alpha=0.11,
        zorder=1,
    )

    ax_a.axhline(
        prefill_step_s,
        color=C_GREEN,
        linestyle="-.",
        linewidth=1.9,
        label=f"1 Prefill Step (8K tok): {prefill_step_s:.2f} s",
        zorder=3,
    )
    ax_a.plot(
        x_a,
        y_loc,
        color=C_BLUE,
        marker="o",
        markersize=4.8,
        linewidth=2.0,
        label="8-NIC Local RDMA",
        zorder=4,
    )
    ax_a.plot(
        x_a,
        y_rem,
        color=C_ORANGE,
        marker="s",
        markersize=4.5,
        linewidth=1.8,
        linestyle="--",
        label="8-NIC Remote RDMA",
        zorder=5,
    )

    ax_a.text(
        x_a[-1] + 0.06,
        y_rem[-1] + 0.18,
        f"{y_rem[-1]:.2f} s",
        color=C_ORANGE,
        fontsize=9.6,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    ax_a.text(
        x_a[-1] + 0.06,
        y_loc[-1] - 0.18,
        f"{y_loc[-1]:.2f} s",
        color=C_BLUE,
        fontsize=9.6,
        fontweight="bold",
        ha="right",
        va="top",
    )
    ax_a.text(
        2.35,
        1.98,
        f"Fits within 1 prefill step\n({prefill_step_s/max(y_loc[-1], y_rem[-1]):.1f}× headroom at 1.5M)",
        color="#047857",
        fontsize=9.0,
        ha="center",
        va="center",
        style="italic",
    )

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(agg_labels)
    ax_a.set_xlim(-0.35, len(ctx_ks) - 0.65)
    ax_a.set_ylim(0.0, 4.95)
    ax_a.set_yticks([0.0, 1.0, 2.0, 3.0, 4.0])
    ax_a.set_xlabel("Prefix Context Length")
    ax_a.set_ylabel("Latency (s)")
    ax_a.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 1.00),
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        framealpha=0.95,
        borderpad=0.28,
        labelspacing=0.22,
        handlelength=1.5,
        handletextpad=0.45,
    )
    ax_a.text(
        0.5,
        -0.31,
        "(a) Prefill Prefix Offloading (Once / Req)",
        transform=ax_a.transAxes,
        ha="center",
        va="top",
        fontsize=10.6,
        fontweight="bold",
    )

    # ==================================================================
    # Panel (b): Decode KV Offloading (8-GPU DP8, Per-Step / Layer)
    # ==================================================================
    ax_b.grid(axis="y", linestyle=":", linewidth=0.6, color="#CBD5E1", alpha=0.85, zorder=0)

    # Shade violation region where PCIe > Local Attention (bs >= 128)
    ax_b.fill_between(
        bss,
        y_attn,
        y_pcie,
        where=np.array(y_pcie) >= np.array(y_attn),
        interpolate=True,
        color=C_SHADE_BAD,
        alpha=0.13,
        zorder=1,
    )

    ax_b.plot(
        bss,
        y_pcie,
        color=C_ORANGE,
        marker="^",
        markersize=5.2,
        linewidth=2.0,
        label="PCIe",
        zorder=4,
    )
    ax_b.plot(
        bss,
        y_attn,
        color=C_SLATE,
        marker="D",
        markersize=4.2,
        linewidth=1.8,
        linestyle="--",
        label="Local Attention (FlashMLA)",
        zorder=3,
    )
    ax_b.plot(
        bss,
        y_nvl,
        color=C_BLUE,
        marker="o",
        markersize=4.8,
        linewidth=2.0,
        label="NVLink P2P",
        zorder=5,
    )

    # Endpoint annotations at bs=96
    ax_b.text(
        98.5,
        y_pcie[-1] + 4.5,
        f"{y_pcie[-1]:.1f} µs",
        color=C_ORANGE,
        fontsize=9.6,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    ax_b.text(
        94.8,
        y_attn[-1] + 2.5,
        f"{y_attn[-1]:.1f} µs",
        color=C_SLATE,
        fontsize=9.2,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    ax_b.text(
        93.8,
        y_nvl[-1] + 3.8,
        f"{y_nvl[-1]:.1f} µs",
        color=C_BLUE,
        fontsize=9.6,
        fontweight="bold",
        ha="right",
        va="bottom",
    )

    # Vertical speedup callout arrow at bs=96
    ax_b.annotate(
        "",
        xy=(96, y_nvl[-1] + 2.8),
        xytext=(96, y_pcie[-1] - 3.2),
        arrowprops=dict(arrowstyle="<->", color=C_BLUE, lw=1.2, shrinkA=0, shrinkB=0),
        zorder=6,
    )
    ax_b.text(
        93.5,
        49.5,
        f"{speedup_96:.2f}×\nfaster",
        color=C_BLUE,
        fontsize=8.8,
        fontweight="bold",
        linespacing=0.95,
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.8),
        zorder=7,
    )

    ax_b.set_xticks(bss)
    ax_b.set_xlim(10, 102)
    ax_b.set_ylim(0, 172)
    ax_b.set_yticks([0, 25, 50, 75, 100, 125, 150])
    ax_b.set_xlabel("Decode Batch Size (bs)")
    ax_b.set_ylabel("Per-Layer Latency (µs)")
    ax_b.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 1.00),
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        framealpha=0.95,
        borderpad=0.28,
        labelspacing=0.22,
        handlelength=1.5,
        handletextpad=0.45,
    )
    ax_b.text(
        0.5,
        -0.31,
        "(b) Decode KV Offloading (Per-Step / Layer)",
        transform=ax_b.transAxes,
        ha="center",
        va="top",
        fontsize=10.6,
        fontweight="bold",
    )

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"Saved:\n  {OUT_PDF}\n  {OUT_PNG}")


if __name__ == "__main__":
    main()
