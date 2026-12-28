#!/usr/bin/env python3
"""
Paper Figure 2 — Flagship Model Deep-Dive: Mistral-Large-4 (1T-A52B, NVFP4, 512K).
Minimalist ACM SOSP / Aegaeon Style, matching Figure 1:
  (a) Steady-State Online Throughput vs. Median ITL (Pareto frontier, [900, 1800)s, 4 systems)
  (b) Median TTFT Scaling (Median TTFT vs. Concurrency, full [0, 1800)s, log-scale, 4 systems)
  (c) NVLS 1:4 Multicast Data-Plane Latency by Payload Size (3.77M live rounds @ P12)

Outputs:
  - pd_dsv4_run/fig_paper_fig2_mistral4_deepdive.png (300 DPI)
  - pd_dsv4_run/fig_paper_fig2_mistral4_deepdive.pdf (Type-42 vector)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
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
M4_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4")
NVLS_JSON = OUT_DIR / "fig_mistral4_p12_nvls_handoff_breakdown_20261202.json"

PARS = [4, 8, 12, 16, 20, 24, 28, 32]

STYLES = {
    "ukv":    dict(label="UnifiedKV (PP2×TP4)", color="#1f77b4", marker="o", lw=1.50, ms=4.3, ls="-", zorder=6),
    "nonukv": dict(label="vLLM (PP2×TP4)",      color="#d62728", marker="s", lw=1.40, ms=3.9, ls="-", zorder=5),
    "base":   dict(label="vLLM (DP8×EP8)",      color="#ff7f0e", marker="o", lw=1.45, ms=4.1, ls="-", zorder=4),
    "hs":     dict(label="HiSparse (DP8×EP8)",  color="#2ca02c", marker="o", lw=1.45, ms=4.1, ls="-", zorder=3),
}


def pareto_split(pts):
    """Return (non-dominated sorted by x, dominated) for minimize x, maximize y."""
    pareto, dom = [], []
    for i, (x, y) in enumerate(pts):
        is_dom = any(
            (x2 <= x and y2 >= y) and (x2 < x or y2 > y)
            for j, (x2, y2) in enumerate(pts) if i != j
        )
        (dom if is_dom else pareto).append((x, y))
    pareto.sort(key=lambda t: t[0])
    return pareto, dom


def load_m4_series():
    sweep = json.loads((M4_ROOT / "sweep_3sys_p4_to_p32_dspark3_isl512k.json").read_text())
    mis_full = sweep["full_0_1800"]
    mis_steady = sweep["steady_900_1800"]

    rows_full = {k: [] for k in ("ukv", "nonukv", "base", "hs")}
    rows_steady = {k: [] for k in ("ukv", "nonukv", "base", "hs")}
    for p in PARS:
        # Full [0, 1800)s
        ru_f = json.loads((M4_ROOT / f"ukv_tp4/p{p}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v2_opta/summary_full.json").read_text())[0]
        rn_f = json.loads((M4_ROOT / f"nonukv_pp2dp4_pp2tp4/p{p}_nonukv_pp2dp4_pp2tp4/summary_full.json").read_text())[0]
        rb_f = mis_full["base_dp8"][str(p)]
        rh_f = mis_full["hisparse_dp8"][str(p)]
        for k, r in (("ukv", ru_f), ("nonukv", rn_f), ("base", rb_f), ("hs", rh_f)):
            rows_full[k].append({
                "par": p,
                "itl_p50": r["itl_ms"]["p50"],
                "ttft_mean_s": r["ttft_ms"]["mean"] / 1000.0,
                "ttft_p50_s": r["ttft_ms"]["p50"] / 1000.0,
                "ttft_p90_s": r["ttft_ms"]["p90"] / 1000.0,
                "srv_gen": r["send_window"]["decode"]["server_gen_tok_s"],
            })

        # Steady [900, 1800)s
        ru_s = json.loads((M4_ROOT / f"ukv_tp4/p{p}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v2_opta/summary_steady900.json").read_text())[0]
        rn_s = json.loads((M4_ROOT / f"nonukv_pp2dp4_pp2tp4/p{p}_nonukv_pp2dp4_pp2tp4/summary_steady900.json").read_text())[0]
        rb_s = mis_steady["base_dp8"][str(p)]
        rh_s = mis_steady["hisparse_dp8"][str(p)]
        for k, r in (("ukv", ru_s), ("nonukv", rn_s), ("base", rb_s), ("hs", rh_s)):
            itl50 = (r.get("itl_ms") or {}).get("p50")
            gen = (r.get("send_window", {}).get("decode") or {}).get("server_gen_tok_s")
            if itl50 is not None and itl50 > 0 and gen is not None:
                rows_steady[k].append({
                    "par": p,
                    "itl_p50": float(itl50),
                    "srv_gen": float(gen),
                })
    return rows_full, rows_steady


def main() -> None:
    rows, rows_steady = load_m4_series()
    nv = json.loads(NVLS_JSON.read_text())

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 2.9), dpi=300)

    # ------------------------------------------------------------------
    # (a) Steady-State Online Throughput vs. Median ITL (clean Pareto frontier)
    # ------------------------------------------------------------------
    ax0 = axes[0]
    ax0.axvline(20.0, color="#999999", linestyle="--", linewidth=0.85, alpha=0.8, zorder=1)

    xlim0 = (9.4, 23.8)
    for skey in ("ukv", "nonukv", "base", "hs"):
        st = STYLES[skey]
        pts = [(r["itl_p50"], r["srv_gen"]) for r in rows_steady[skey]]
        pareto, _ = pareto_split(pts)
        px = [t[0] for t in pareto]
        py = [t[1] for t in pareto]
        ax0.plot(
            px, py,
            color=st["color"], marker=st["marker"], linestyle=st["ls"],
            linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"],
        )
        if py:
            top_x, top_y = px[-1], py[-1]
            ax0.plot([xlim0[0], top_x], [top_y, top_y],
                     color=st["color"], linestyle="--", linewidth=0.75, alpha=0.50, zorder=1)

    ax0.set_xlim(*xlim0)
    ax0.set_ylim(20, 460)
    ax0.set_xticks([12, 15, 18, 21])
    ax0.set_yticks([100, 200, 300, 400])
    ax0.set_xlabel("Median ITL (ms)", labelpad=3)
    ax0.set_ylabel("Throughput (tok/s)", labelpad=4)
    ax0.text(0.5, -0.34, r"$\mathbf{(a)}$ Steady-State Throughput vs. ITL", transform=ax0.transAxes,
             ha="center", va="top", fontsize=10.4)

    # ------------------------------------------------------------------
    # (b) Median TTFT Scaling (Median TTFT p50 vs. Concurrency, log-scale)
    # ------------------------------------------------------------------
    ax1 = axes[1]
    par_x = np.array(PARS, dtype=float)
    ax1.axhline(30.0, color="#999999", linestyle="--", linewidth=0.85, alpha=0.85, zorder=1)

    for skey in ("ukv", "nonukv", "base", "hs"):
        st = STYLES[skey]
        ys = np.array([r["ttft_p50_s"] for r in rows[skey]], dtype=float)
        ax1.plot(
            par_x, ys,
            color=st["color"], marker=st["marker"], linestyle=st["ls"],
            linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"],
        )

    ax1.set_yscale("log")
    ax1.set_xlim(2.0, 34.0)
    ax1.set_ylim(6.0, 2200.0)
    ax1.set_xticks(PARS)
    ax1.set_yticks([10, 30, 100, 300, 1000])
    ax1.set_yticklabels(["10", "30", "100", "300", "1000"])
    ax1.minorticks_off()
    ax1.set_xlabel("Concurrency", labelpad=3)
    ax1.set_ylabel("Median TTFT (s)", labelpad=4)
    ax1.text(0.5, -0.34, r"$\mathbf{(b)}$ Median TTFT Scaling (30s SLO)", transform=ax1.transAxes,
             ha="center", va="top", fontsize=10.6)

    # ------------------------------------------------------------------
    # (c) NVLS 1:4 Multicast Data-Plane Latency by Payload Size
    # ------------------------------------------------------------------
    ax2 = axes[2]
    bins = ["<64 KiB", "64-128 KiB", "128-256 KiB", "256-512 KiB", "512-1024 KiB", ">=1024 KiB"]
    short_labels = ["<64", "64–128", "128–256", "256–512", "512–1K", "≥1K"]
    x_pos = np.arange(len(bins), dtype=float)

    copy_p50 = np.array([nv["stratified_by_payload"][b]["clean"]["copy_us"]["p50"] for b in bins])
    tot_p50 = np.array([nv["stratified_by_payload"][b]["clean"]["tot_us"]["p50"] for b in bins])
    tot_p90 = np.array([nv["stratified_by_payload"][b]["clean"]["tot_us"]["p90"] for b in bins])
    ctrl_p50 = np.maximum(tot_p50 - copy_p50, 0.0)

    bar_w = 0.52
    ax2.bar(
        x_pos, copy_p50, width=bar_w,
        color="#1f77b4", edgecolor="#000000", linewidth=0.6, zorder=3,
        label="NVLS Copy (p50)",
    )
    ax2.bar(
        x_pos, ctrl_p50, width=bar_w, bottom=copy_p50,
        color="#a6cee3", edgecolor="#000000", linewidth=0.6, zorder=3,
        label="Sync / Snap (p50)",
    )
    ax2.plot(
        x_pos, tot_p90, color="#111111", marker="D", markersize=3.5,
        linewidth=1.15, linestyle="-", zorder=5, label="Total Round (p90)",
    )

    # Subtle overall median reference line (21.6 us across 3.77M live rounds)
    overall_p50 = nv["overall"]["all"]["tot_us"]["p50"]
    ax2.axhline(
        overall_p50, color="#1f77b4", linestyle="--", linewidth=0.85, alpha=0.75, zorder=2,
        label=f"Overall p50 ({overall_p50:.1f} µs)",
    )

    ax2.set_xlim(-0.55, len(bins) - 0.45)
    ax2.set_ylim(0, 68)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(short_labels, fontsize=7.8)
    ax2.set_yticks([0, 20, 40, 60])
    ax2.set_xlabel("Remote KV Payload (KiB)", labelpad=3)
    ax2.set_ylabel("NVLS Latency (µs)", labelpad=4)
    ax2.legend(
        loc="upper left", frameon=False, fontsize=7.9,
        handlelength=1.45, handletextpad=0.45, borderaxespad=0.25, labelspacing=0.20,
    )
    ax2.text(0.5, -0.34, r"$\mathbf{(c)}$ NVLS 1:4 Fetch (3.77M Rounds)", transform=ax2.transAxes,
             ha="center", va="top", fontsize=10.6)

    # Shared top legend for panels (a)-(b)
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
        bbox_to_anchor=(0.515, 1.045), columnspacing=1.8, handlelength=2.1, handletextpad=0.55,
    )

    fig.subplots_adjust(left=0.062, right=0.992, top=0.87, bottom=0.26, wspace=0.25)

    png_path = OUT_DIR / "fig_paper_fig2_mistral4_deepdive.png"
    pdf_path = OUT_DIR / "fig_paper_fig2_mistral4_deepdive.pdf"
    plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved:", png_path)
    print("Saved:", pdf_path)


if __name__ == "__main__":
    main()
