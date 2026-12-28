#!/usr/bin/env python3
"""
Paper Main Figure 1 (OSDI / SOSP / NSDI End-to-End Evaluation):
  Row 1: DeepSeek-V3.2 (61L, 160K, ISL~135K) — Primary Interactive SLO: ITL <= 20ms, TTFT <= 15s
  Row 2: GLM-5.1-FP8   (78L, 196K, ISL~149K) — Primary Interactive SLO: ITL <= 25ms, TTFT <= 15s
  Cols:  (Left) SLO Attainment (%) vs Concurrency  [Aegaeon / DistServe style]
         (Mid)  SLO Goodput (tok/s) vs Concurrency [JITServe style]
         (Right) Pure Decode Frontier: Throughput vs Mean ITL (TTFT-independent)
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# --- Publication-grade rcParams (SPEC §5) ---
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.fontsize": 10.5,
    "axes.linewidth": 0.9,
    "axes.edgecolor": "#334155",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")

C_UKV  = "#007F5F"  # Deep emerald teal
C_BASE = "#475569"  # Slate blue-gray
C_HS   = "#D97706"  # Warm amber-orange
C_SLO  = "#DC2626"  # Crimson reference line
C_FILL = "#D1FAE5"  # Soft mint shading

STYLES = {
    "Base DP8":       dict(label="vLLM Base (DP8 + EP8)", color=C_BASE, ls="-",  marker="s", lw=2.0, ms=6.0, zorder=3),
    "HiSparse DP8":   dict(label="HiSparse (DP8 + EP8)",  color=C_HS,   ls="--", marker="^", lw=2.0, ms=6.2, zorder=3),
    "UKV TP4 Opt v1": dict(label="UKV (Ours, TP4 + NVLS)",color=C_UKV,  ls="-",  marker="o", lw=2.6, ms=6.8, zorder=5),
}

# Load datasets (steady [900, 1800)s)
DSV_COMP = json.loads(Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32/combined_20vs25_comparison_dsv32.json").read_text())["steady900"]
DSV_META = json.loads(Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32/combined_5sla_metrics_p32_p48_p64_p80_p96_opt_v1.json").read_text())["steady900"]

GLM_COMP = json.loads(Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51/combined_20vs25_comparison_glm51.json").read_text())["steady900"]
GLM_META = json.loads(Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51/combined_5sla_metrics_p32_to_p64_opt_v1.json").read_text())["steady900"]

def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, color="#cbd5e1", alpha=0.65)

def build_series(comp_rows, meta_rows, pars, tier_key):
    out = {}
    for sys_name in ("Base DP8", "HiSparse DP8", "UKV TP4 Opt v1"):
        atts, gps, srvs, itls = [], [], [], []
        for p in pars:
            pl = f"P{p}"
            cr = next(r for r in comp_rows if r["sys"] == sys_name and r["par"] == pl)
            mr = next(r for r in meta_rows if r["sys"] == sys_name and r["par"] == pl)
            atts.append(cr["sla"][tier_key]["att"])
            gps.append(cr["sla"][tier_key]["gp"])
            srvs.append(mr["srv_gen"])
            itls.append(mr["itl_mean"])
        out[sys_name] = dict(att=atts, gp=gps, srv=srvs, itl=itls)
    return out

models = [
    dict(
        row_label="DeepSeek-V3.2 (61L)\nISL ≈ 135K · SLO: 20 ms / 15 s",
        pars=[32, 48, 64, 80, 96],
        tier="20ms_15s",
        itl_slo=20.0,
        slo_str="20 ms ITL ∧ 15 s TTFT",
        data=build_series(DSV_COMP, DSV_META, [32, 48, 64, 80, 96], "20ms_15s"),
        panel_tags=("(a)", "(b)", "(c)"),
        itl_xlim=(12.4, 25.9),
        srv_ylim=(380, 1420),
        pure_note="Pure Decode @ ITL ≤ 20 ms:\nUKV P64 = 1,045 tok/s (19.0 ms)\nvs Base P64 = 929 tok/s (20.0 ms)",
        pure_xy=(18.99, 1044.6),
        pure_xytext=(12.75, 1145),
        hbm_note=None,
    ),
    dict(
        row_label="GLM-5.1-FP8 (78L)\nISL ≈ 149K · SLO: 25 ms / 15 s",
        pars=[32, 40, 48, 56, 64],
        tier="25ms_15s",
        itl_slo=25.0,
        slo_str="25 ms ITL ∧ 15 s TTFT",
        data=build_series(GLM_COMP, GLM_META, [32, 40, 48, 56, 64], "25ms_15s"),
        panel_tags=("(d)", "(e)", "(f)"),
        itl_xlim=(16.8, 26.7),
        srv_ylim=(510, 1055),
        pure_note="Breaks Base HBM Wall (~710 tok/s)\n& Beats HiSparse by 2.5–4.2 ms:\nUKV P64 = 898 tok/s @ 22.5 ms",
        pure_xy=(22.46, 897.7),
        pure_xytext=(17.05, 922),
        hbm_note=("Base HBM Wall\n(D_kv=99.6%)", (19.61, 710.8), (20.05, 668)),
    ),
]

fig, axes = plt.subplots(2, 3, figsize=(16.2, 8.6), dpi=300)

for r_idx, m in enumerate(models):
    pars = m["pars"]
    par_x = np.array(pars)
    par_lbls = [f"P{p}" for p in pars]
    x_span = par_x[-1] - par_x[0]
    x_lo, x_hi = par_x[0] - x_span * 0.08, par_x[-1] + x_span * 0.09
    d = m["data"]

    # ==========================================================================
    # Col 0: SLO Attainment (%) vs Concurrency  [Aegaeon / DistServe style]
    # ==========================================================================
    ax = axes[r_idx, 0]
    despine(ax)
    ax.axhspan(90.0, 105.0, color=C_FILL, alpha=0.45, zorder=0)
    ax.axhline(90.0, color=C_SLO, linestyle=":", linewidth=1.6, zorder=2)

    for sys_name in ("Base DP8", "HiSparse DP8", "UKV TP4 Opt v1"):
        st = STYLES[sys_name]
        ax.plot(par_x, d[sys_name]["att"], color=st["color"], linestyle=st["ls"],
                marker=st["marker"], linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"])

    # Annotate UKV attainment values cleanly
    u_att = d["UKV TP4 Opt v1"]["att"]
    b_att = d["Base DP8"]["att"]
    for i in range(len(pars)):
        dy = 3.2 if i < 2 else (4.0 if r_idx == 1 else 4.2)
        if r_idx == 0 and i == 0:
            dy = 3.0
        ax.text(par_x[i], u_att[i] + dy, f"{u_att[i]:.0f}%", ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color=C_UKV)

    # Highlight 90% target line label
    ax.text(x_hi - x_span * 0.02, 91.8, "90% SLO Target", ha="right", va="bottom",
            fontsize=8.2, fontweight="bold", color=C_SLO)

    # Callout gap at peak goodput point (P64 for DSV3.2, P48 for GLM5.1)
    hl_i = 2  # P64 for DSV, P48 for GLM
    gap_pp = u_att[hl_i] - b_att[hl_i]
    ax.annotate(
        "", xy=(par_x[hl_i], u_att[hl_i] - 2.0), xytext=(par_x[hl_i], b_att[hl_i] + 2.0),
        arrowprops=dict(arrowstyle="<->", color=C_UKV, lw=1.4),
    )
    if r_idx == 0:
        ax.text(par_x[hl_i] - x_span * 0.035, (u_att[hl_i] + b_att[hl_i]) / 2.0 - 4.0,
                f"+{gap_pp:.0f} pp\nvs Base", ha="right", va="center",
                fontsize=8.1, fontweight="bold", color="#065f46",
                bbox=dict(boxstyle="round,pad=0.18", fc="#ecfdf5", ec="#6ee7b7", lw=0.8))
    else:
        ax.text(par_x[hl_i] + x_span * 0.035, (u_att[hl_i] + b_att[hl_i]) / 2.0 - 2.0,
                f"+{gap_pp:.0f} pp\nvs Base", ha="left", va="center",
                fontsize=8.1, fontweight="bold", color="#065f46",
                bbox=dict(boxstyle="round,pad=0.18", fc="#ecfdf5", ec="#6ee7b7", lw=0.8))

    ax.set_xlim(x_lo, x_hi)
    ax.set_xticks(par_x)
    ax.set_xticklabels(par_lbls)
    ax.set_ylim(0, 107)
    ax.set_ylabel("SLO Attainment (%)", fontweight="bold")
    if r_idx == 0:
        ax.set_title(f"{m['panel_tags'][0]} SLO Attainment ({m['slo_str']})", pad=8)
    else:
        ax.set_title(f"{m['panel_tags'][0]} SLO Attainment ({m['slo_str']})", pad=8)
        ax.set_xlabel("Concurrency (Parallel Sessions)", fontweight="bold")

    # Left-side row descriptor
    ax.text(-0.23, 0.5, m["row_label"], transform=ax.transAxes, rotation=90,
            ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.32", fc="#f1f5f9", ec="#cbd5e1", lw=0.9))

    # ==========================================================================
    # Col 1: SLO-Constrained Goodput (tok/s) vs Concurrency [JITServe style]
    # ==========================================================================
    ax = axes[r_idx, 1]
    despine(ax)
    for sys_name in ("Base DP8", "HiSparse DP8", "UKV TP4 Opt v1"):
        st = STYLES[sys_name]
        ax.plot(par_x, d[sys_name]["gp"], color=st["color"], linestyle=st["ls"],
                marker=st["marker"], linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"])

    y_u = d["UKV TP4 Opt v1"]["gp"]
    y_b = d["Base DP8"]["gp"]
    y_h = d["HiSparse DP8"]["gp"]
    ymax = max(max(y_u), max(y_b), max(y_h))

    u_bi = int(np.argmax(y_u))
    b_bi = int(np.argmax(y_b))
    h_bi = int(np.argmax(y_h))
    u_pk, b_pk, h_pk = y_u[u_bi], y_b[b_bi], y_h[h_bi]
    gb = (u_pk - b_pk) / b_pk * 100.0
    gh = (u_pk - h_pk) / h_pk * 100.0

    ax.scatter([par_x[u_bi]], [u_pk], s=125, color=C_UKV, edgecolor="#064e3b", lw=1.3, zorder=6)
    ax.scatter([par_x[b_bi]], [b_pk], s=85, color=C_BASE, edgecolor="#1e293b", lw=1.0, marker="s", zorder=5)

    # Top-centered peak gain callout box (never overlaps curves)
    ax.text(
        0.50, 0.965,
        f"Peak {par_lbls[u_bi]}: {u_pk:.0f} tok/s  (+{gb:.1f}% vs Base · +{gh:.0f}% vs HiSp)",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=8.3, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#34d399", lw=0.9),
    )

    for i in range(len(pars)):
        ax.text(par_x[i], y_u[i] + ymax * 0.032, f"{y_u[i]:.0f}", ha="center", va="bottom",
                fontsize=8.1, fontweight="bold", color=C_UKV)

    # Base peak annotation cleanly below Base peak
    ax.text(par_x[b_bi], b_pk - ymax * (0.095 if r_idx == 0 else 0.065), f"Base Peak: {b_pk:.0f}",
            ha="center" if b_bi > 0 else "left", va="top",
            fontsize=7.8, fontweight="bold", color=C_BASE,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))

    ax.set_xlim(x_lo, x_hi)
    ax.set_xticks(par_x)
    ax.set_xticklabels(par_lbls)
    ax.set_ylim(0, ymax * 1.27)
    ax.set_ylabel("Goodput (tok/s)", fontweight="bold")
    ax.set_title(f"{m['panel_tags'][1]} Effective Goodput ({m['slo_str']})", pad=8)
    if r_idx == 1:
        ax.set_xlabel("Concurrency (Parallel Sessions)", fontweight="bold")

    # ==========================================================================
    # Col 2: Pure Decode Frontier — Server Throughput vs Mean ITL (No TTFT)
    # ==========================================================================
    ax = axes[r_idx, 2]
    despine(ax)
    ax.axvspan(m["itl_xlim"][0], m["itl_slo"], color=C_FILL, alpha=0.38, zorder=0)
    ax.axvline(m["itl_slo"], color=C_SLO, linestyle=":", linewidth=1.7, zorder=2)

    for sys_name in ("Base DP8", "HiSparse DP8", "UKV TP4 Opt v1"):
        st = STYLES[sys_name]
        xs = d[sys_name]["itl"]
        ys = d[sys_name]["srv"]
        ax.plot(xs, ys, color=st["color"], linestyle=st["ls"],
                marker=st["marker"], linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"])

        for i, p_lbl in enumerate(par_lbls):
            if sys_name == "UKV TP4 Opt v1":
                if r_idx == 0:
                    offs = {0: (-0.22, 26, "right"), 1: (-0.25, 25, "right"), 2: (0.0, -56, "center"),
                            3: (0.05, -54, "left"), 4: (0.20, 22, "left")}
                else:
                    offs = {0: (-0.15, 20, "right"), 1: (-0.16, 20, "right"), 2: (-0.15, 22, "right"),
                            3: (0.16, -34, "left"), 4: (0.18, 16, "left")}
                dx, dy, ha = offs[i]
                ax.text(xs[i] + dx, ys[i] + dy, p_lbl, fontsize=7.9, fontweight="bold", color=C_UKV, ha=ha)
            elif sys_name == "Base DP8":
                if r_idx == 0 and i in (0, 2, 4):
                    offs = {0: (0.22, -18, "left"), 2: (0.22, -40, "left"), 4: (-0.28, 22, "right")}
                    dx, dy, ha = offs[i]
                    ax.text(xs[i] + dx, ys[i] + dy, p_lbl, fontsize=7.6, color=C_BASE, ha=ha)
                elif r_idx == 1 and i in (0,):
                    offs = {0: (0.18, -22, "left"), 4: (-0.18, 12, "right")}
                    dx, dy, ha = offs[i]
                    ax.text(xs[i] + dx, ys[i] + dy, p_lbl, fontsize=7.6, color=C_BASE, ha=ha)
            elif sys_name == "HiSparse DP8" and i in (0, 2, 4):
                ax.text(xs[i] + 0.22, ys[i] - 32, p_lbl, fontsize=7.5, color="#b45309", ha="left")

    # Annotation box for UKV frontier advantage
    ax.annotate(
        m["pure_note"],
        xy=m["pure_xy"], xytext=m["pure_xytext"],
        arrowprops=dict(arrowstyle="->", color=C_UKV, lw=1.4),
        fontsize=7.8, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.22", fc="#ecfdf5", ec="#6ee7b7", lw=0.85),
    )

    if m["hbm_note"] is not None:
        txt, xy, xyt = m["hbm_note"]
        ax.annotate(
            txt, xy=xy, xytext=xyt,
            arrowprops=dict(arrowstyle="->", color=C_BASE, lw=1.2),
            fontsize=7.5, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.18", fc="#f1f5f9", ec="#94a3b8", lw=0.8),
        )

    # SLA line label + "Better" direction indicator
    ax.text(m["itl_slo"] + 0.15, m["srv_ylim"][0] + (m["srv_ylim"][1] - m["srv_ylim"][0]) * 0.04,
            f"ITL = {int(m['itl_slo'])} ms", ha="left", va="bottom",
            fontsize=8.2, fontweight="bold", color=C_SLO)

    ax.set_xlim(*m["itl_xlim"])
    ax.set_ylim(*m["srv_ylim"])
    ax.set_ylabel("Server Throughput (tok/s)", fontweight="bold")
    ax.set_title(f"{m['panel_tags'][2]} Pure Decode Frontier (TTFT-Free)", pad=8)
    if r_idx == 1:
        ax.set_xlabel("Mean Decode ITL (ms, lower is better)", fontweight="bold")

# --- Shared Top Single-Row Legend ---
handles = [
    Line2D([0], [0], color=STYLES[k]["color"], linestyle=STYLES[k]["ls"],
           marker=STYLES[k]["marker"], linewidth=STYLES[k]["lw"], markersize=STYLES[k]["ms"],
           label=STYLES[k]["label"])
    for k in ("Base DP8", "HiSparse DP8", "UKV TP4 Opt v1")
] + [
    Line2D([0], [0], color=C_SLO, linestyle=":", linewidth=1.7, label="SLO Target (90% Att. / ITL Limit)")
]

fig.legend(
    handles=handles, loc="upper center", ncol=4, frameon=True,
    facecolor="#f8fafc", edgecolor="#cbd5e1", bbox_to_anchor=(0.535, 0.985),
    columnspacing=1.8, handlelength=2.4,
)

fig.subplots_adjust(left=0.095, right=0.985, top=0.905, bottom=0.075, wspace=0.23, hspace=0.28)

png_path = OUT_DIR / "fig_paper_fig1_e2e_dsv32_glm51.png"
pdf_path = OUT_DIR / "fig_paper_fig1_e2e_dsv32_glm51.pdf"
plt.savefig(png_path, dpi=300, bbox_inches="tight")
plt.savefig(pdf_path, bbox_inches="tight")
plt.close(fig)
print("Saved:", png_path)
print("Saved:", pdf_path)
