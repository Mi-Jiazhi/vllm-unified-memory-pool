#!/usr/bin/env python3
"""Generate 8-point (P=4, 8, 12, 16, 20, 24, 28, 32) concurrency sweep figures,
Pareto frontier dashboard, and Markdown + standalone HTML reports for:
32-card (2P2D) Mistral-Large-4-1T-A52B-NVFP4 + DSpark (k=3) AgentX ISL~512K.

Compares V2 Base DP8, V2 HiSparse DP8, V1-UKV TP4 (SJF-Fix baseline, dashed),
V1-UKV TP4 (Opt v1, solid), V1-UKV TP4 (Opt v3 · Cluster-4 DPM + Early-DPM +
post_moe, P=4/8/16/32), and P=32 (Opt v1 · LA=4) ablation.
"""

import base64
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
FIG_DIR = REPO_DIR / "figures_mistral4_ukv_dspark3_isl512k_20261130"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SWEEP_JSON = Path(
    "/dockerdata/ukv3m/agentx_repro/runs12n/"
    "agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4/"
    "sweep_3sys_p4_to_p32_dspark3_isl512k_opt_v1.json"
)
UKV_RUN_DIR = Path(
    "/dockerdata/ukv3m/agentx_repro/runs12n/"
    "agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4/ukv_tp4"
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.85,
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfdff",
    }
)

SYS_ORDER = ["base_dp8", "hisparse_dp8", "ukv_tp4", "ukv_tp4_opt_v1", "ukv_tp4_opt_v3"]
SYS_LABEL = {
    "base_dp8": "V2 Base DP8 (HBM Only)",
    "hisparse_dp8": "V2 HiSparse DP8 (HBM+64G Host)",
    "ukv_tp4": "V1-UKV TP4 (SJF-Fix, pre-Opt v1)",
    "ukv_tp4_opt_v1": "V1-UKV TP4 (Opt v1 · 13-file fix)",
    "ukv_tp4_opt_v3": "V1-UKV TP4 (Opt v3 · Cluster-4 DPM)",
}
SYS_SHORT = {
    "base_dp8": "V2 Base DP8",
    "hisparse_dp8": "V2 HiSparse DP8",
    "ukv_tp4": "V1-UKV TP4 (SJF-Fix)",
    "ukv_tp4_opt_v1": "V1-UKV TP4 (Opt v1)",
    "ukv_tp4_opt_v3": "V1-UKV TP4 (Opt v3)",
}
SYS_COLOR = {
    "base_dp8": "#64748b",
    "hisparse_dp8": "#f59e0b",
    "ukv_tp4": "#34d399",
    "ukv_tp4_opt_v1": "#047857",
    "ukv_tp4_opt_v3": "#e11d48",
}
SYS_MARKER = {
    "base_dp8": "s",
    "hisparse_dp8": "^",
    "ukv_tp4": "o",
    "ukv_tp4_opt_v1": "o",
    "ukv_tp4_opt_v3": "D",
}
SYS_LS = {
    "base_dp8": "-",
    "hisparse_dp8": "-",
    "ukv_tp4": "--",
    "ukv_tp4_opt_v1": "-",
    "ukv_tp4_opt_v3": "-",
}
SYS_LW = {
    "base_dp8": 2.0,
    "hisparse_dp8": 2.1,
    "ukv_tp4": 1.65,
    "ukv_tp4_opt_v1": 2.2,
    "ukv_tp4_opt_v3": 2.8,
}
SYS_MS = {
    "base_dp8": 6.0,
    "hisparse_dp8": 6.2,
    "ukv_tp4": 5.2,
    "ukv_tp4_opt_v1": 6.4,
    "ukv_tp4_opt_v3": 7.2,
}
SYS_ALPHA = {
    "base_dp8": 0.9,
    "hisparse_dp8": 0.92,
    "ukv_tp4": 0.72,
    "ukv_tp4_opt_v1": 0.88,
    "ukv_tp4_opt_v3": 1.0,
}
PS = ["4", "8", "12", "16", "20", "24", "28", "32"]
P_INT = [4, 8, 12, 16, 20, 24, 28, 32]
PS_V3 = ["4", "8", "16", "32"]


def sys_ps(win_data: dict, sk: str) -> list[str]:
    return [p for p in PS if p in win_data.get(sk, {})]


def compute_opt_v1_diag(win_data: dict) -> list[dict]:
    """Compute steady-window P-side diagnostics (q/in, true L1+L3, P_leg, FSG, spin)."""
    rows = []
    cases = [
        (f"P={p}", UKV_RUN_DIR / f"p{p}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v1", win_data["ukv_tp4_opt_v1"][p])
        for p in PS
    ]
    cases.append(
        (
            "P=32 (LA=4)",
            UKV_RUN_DIR / "p32_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v1_la4",
            win_data["ukv_tp4_opt_v1_la4"]["32"],
        )
    )
    for p in PS_V3:
        if p in win_data.get("ukv_tp4_opt_v3", {}):
            cases.append(
                (
                    f"P={p} (Opt v3)",
                    UKV_RUN_DIR / f"p{p}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v3",
                    win_data["ukv_tp4_opt_v3"][p],
                )
            )
    for lbl, rdir, s in cases:
        pw = s["profiling_window"]
        t0, t1 = pw["start"], pw["sent_end"]
        pt = s["send_window"]["prefill"]["prefill_tokens"]
        real_in = s["input_tokens"]["mean"] * s["profile_requests"]
        plegs = []
        hf_path = rdir / "handoff.jsonl"
        if hf_path.exists():
            with hf_path.open() as f:
                for line in f:
                    rec = json.loads(line)
                    if t0 <= rec.get("t_recv", 0) <= t1:
                        plegs.append(rec["p_leg_s"])
        plegs.sort()
        reasons = s.get("routing", {}).get("reasons") or {}
        ov = sum(v for k, v in reasons.items() if "overflow" in k)
        tot_r = sum(reasons.values())
        fsg = "N/A"
        dp0 = rdir / "pair_t1" / "decode_pp0.log"
        if dp0.exists():
            for line in dp0.open():
                if "ukv-fsg-stats:" in line:
                    fsg = line.split("hit_rate=")[1].split()[0]
        tl1 = 100.0 * pt["local_hits"] / real_in if real_in > 0 else 0.0
        tl3 = 100.0 * pt["store_hits"] / real_in if real_in > 0 else 0.0
        rows.append(
            {
                "label": lbl,
                "fsg": fsg,
                "p_kv_mean": s["send_window"]["prefill"]["kv_usage_mean"]["mean"] * 100.0,
                "p_kv_p95": s["send_window"]["prefill"]["kv_usage_mean"]["p95"] * 100.0,
                "ov": ov,
                "tot_r": tot_r,
                "ov_pct": 100.0 * ov / max(1, tot_r),
                "q_in": pt["queries"] / real_in if real_in > 0 else 0.0,
                "naive_l1": pt.get("local_hits_ratio", 0.0) * 100.0,
                "naive_l3": pt.get("store_hits_ratio", 0.0) * 100.0,
                "true_l1": tl1,
                "true_l3": tl3,
                "true_sum": tl1 + tl3,
                "pleg_p50": plegs[len(plegs) // 2] if plegs else 0.0,
                "pleg_p90": plegs[int(len(plegs) * 0.9)] if plegs else 0.0,
                "pleg_max": plegs[-1] if plegs else 0.0,
            }
        )
    return rows


def plot_6panel_sweep(win_data: dict, title_tag: str, out_png: Path):
    fig, axes = plt.subplots(2, 3, figsize=(19.0, 11.2), dpi=220)
    fig.suptitle(
        f"Mistral-Large-4-1T-A52B-NVFP4 + DSpark (k=3) | 32×H20-3e (2P2D) | "
        f"8-Point Concurrency Sweep P=4..32 (Opt v3 Cluster-4 vs. Opt v1 vs. SJF-Fix) — {title_tag}",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )

    la4 = win_data["ukv_tp4_opt_v1_la4"]["32"]

    # --- (a) Raw Output Throughput vs P ---
    ax = axes[0, 0]
    for sk in SYS_ORDER:
        ps_k = sys_ps(win_data, sk)
        px_k = [int(p) for p in ps_k]
        vals = [win_data[sk][p]["send_window"]["output_tok_s_est"] for p in ps_k]
        ax.plot(
            px_k,
            vals,
            color=SYS_COLOR[sk],
            marker=SYS_MARKER[sk],
            ls=SYS_LS[sk],
            lw=SYS_LW[sk],
            ms=SYS_MS[sk],
            alpha=SYS_ALPHA[sk],
            label=SYS_LABEL[sk],
        )
        if sk == "ukv_tp4_opt_v3":
            for px, v in zip(px_k, vals):
                ax.text(px, v + 13, f"v3:{v:.0f}", ha="center", fontsize=7.5, fontweight="bold", color="#be123c")
        elif sk == "ukv_tp4_opt_v1":
            for px, v in zip(px_k, vals):
                if px in (12, 20, 24, 28):
                    ax.text(px, v + 12, f"{v:.0f}", ha="center", fontsize=7.2, fontweight="bold", color="#065f46")
        elif sk == "hisparse_dp8":
            for px, v in zip(px_k, vals):
                if px in (4, 16, 24, 32):
                    dy = -22
                    ax.text(px, v + dy, f"{v:.0f}", ha="center", fontsize=6.8, fontweight="bold", color="#b45309")
    v_la4 = la4["send_window"]["output_tok_s_est"]
    ax.scatter([32], [v_la4], marker="*", s=140, color="#0d9488", edgecolor="#064e3b", zorder=6, label="V1-UKV Opt v1 (P=32 LA=4)")
    ax.text(31.2, v_la4 - 16, f"LA4:{v_la4:.0f}", ha="right", fontsize=6.8, fontweight="bold", color="#0f766e")
    ax.set_xticks(P_INT)
    ax.set_xticklabels([f"P={p}" for p in PS], fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Raw Window Gen Throughput (tok/s)")
    ax.set_ylim(0, max(520, ax.get_ylim()[1] * 1.14))
    ax.set_title("(a) Raw Window Output Throughput vs. Concurrency")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.94)

    # Helper for SLA Goodput curves
    def sla_curve_panel(ax, tier_key: str, panel_title: str, ymax_floor: float):
        for sk in SYS_ORDER:
            ps_k = sys_ps(win_data, sk)
            px_k = [int(p) for p in ps_k]
            vals = [win_data[sk][p]["joint_sla"][tier_key]["joint_goodput_tok_s"] or 0.0 for p in ps_k]
            atts = [win_data[sk][p]["joint_sla"][tier_key]["joint_attainment_pct"] for p in ps_k]
            ax.plot(
                px_k,
                vals,
                color=SYS_COLOR[sk],
                marker=SYS_MARKER[sk],
                ls=SYS_LS[sk],
                lw=SYS_LW[sk],
                ms=SYS_MS[sk],
                alpha=SYS_ALPHA[sk],
                label=SYS_LABEL[sk],
            )
            for px, v, a in zip(px_k, vals, atts):
                if sk == "ukv_tp4_opt_v3":
                    att_s = f"{a:.1f}%" if a < 10.0 else f"{a:.0f}%"
                    ax.text(
                        px,
                        v + (ymax_floor * 0.032),
                        f"{v:.0f}\n({att_s})",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        fontweight="bold",
                        color="#be123c",
                        linespacing=0.92,
                    )
                elif sk == "ukv_tp4_opt_v1" and px in (12, 20, 24, 28):
                    att_s = f"{a:.1f}%" if a < 10.0 else f"{a:.0f}%"
                    ax.text(
                        px,
                        v + (ymax_floor * 0.025),
                        f"{v:.0f}\n({att_s})",
                        ha="center",
                        va="bottom",
                        fontsize=6.4,
                        fontweight="bold",
                        color="#065f46",
                        linespacing=0.92,
                    )
                elif sk == "hisparse_dp8" and px in (8, 16, 24, 32):
                    att_s = f"{a:.1f}%" if a < 10.0 else f"{a:.0f}%"
                    ax.text(
                        px,
                        max(3, v - (ymax_floor * 0.072)),
                        f"{v:.0f} ({att_s})",
                        ha="center",
                        va="top",
                        fontsize=6.2,
                        color="#b45309",
                    )
        v_la4 = la4["joint_sla"][tier_key]["joint_goodput_tok_s"] or 0.0
        ax.scatter([32], [v_la4], marker="*", s=135, color="#0d9488", edgecolor="#064e3b", zorder=6)
        ax.text(31.2, v_la4 - ymax_floor * 0.038, f"LA4:{v_la4:.0f}", ha="right", fontsize=6.5, fontweight="bold", color="#0f766e")
        ax.set_xticks(P_INT)
        ax.set_xticklabels([f"P={p}" for p in PS], fontsize=8.3, fontweight="bold")
        ax.set_ylabel("Joint SLA Goodput (tok/s)")
        ax.set_ylim(0, max(ymax_floor, ax.get_ylim()[1] * 1.18))
        ax.set_title(panel_title)
        ax.grid(True)

    sla_curve_panel(axes[0, 1], "standard_25ms_15s", "(b) Standard (ITL ≤ 25ms ∧ TTFT ≤ 15s) Goodput & Att%", 375)
    sla_curve_panel(axes[0, 2], "relaxed_28p6ms_30s", "(c) Relaxed (ITL ≤ 28.6ms ∧ TTFT ≤ 30s) Goodput & Att%", 445)
    sla_curve_panel(axes[1, 0], "longctx_28p6ms_60s", "(d) LongCtx (ITL ≤ 28.6ms ∧ TTFT ≤ 60s) Goodput & Att%", 470)

    # --- (e) Per-Request ITL P50 & P90 ---
    ax = axes[1, 1]
    for sk in SYS_ORDER:
        ps_k = sys_ps(win_data, sk)
        px_k = [int(p) for p in ps_k]
        p50 = [win_data[sk][p]["itl_ms"]["p50"] for p in ps_k]
        p90 = [win_data[sk][p]["itl_ms"]["p90"] for p in ps_k]
        ax.plot(
            px_k,
            p50,
            color=SYS_COLOR[sk],
            marker=SYS_MARKER[sk],
            ls=SYS_LS[sk],
            lw=SYS_LW[sk],
            ms=SYS_MS[sk] - 0.5,
            alpha=SYS_ALPHA[sk],
            label=f"{SYS_SHORT[sk]} P50",
        )
        if sk != "ukv_tp4":
            ax.plot(
                px_k,
                p90,
                color=SYS_COLOR[sk],
                marker=SYS_MARKER[sk],
                lw=1.15,
                ls=":",
                ms=3.8,
                alpha=0.65,
                label=f"{SYS_SHORT[sk]} P90",
            )
        if sk == "ukv_tp4_opt_v3":
            for px, v50 in zip(px_k, p50):
                ax.text(px, v50 - 1.75, f"{v50:.1f}", ha="center", fontsize=7.2, fontweight="bold", color="#be123c")
    ax.axhline(20.0, color="#10b981", ls=":", lw=1.1, alpha=0.8)
    ax.text(4.3, 20.4, "20ms (50 t/s)", fontsize=7.2, color="#047857")
    ax.axhline(25.0, color="#d97706", ls=":", lw=1.1, alpha=0.8)
    ax.text(4.3, 25.4, "25ms (40 t/s)", fontsize=7.2, color="#b45309")
    ax.axhline(28.6, color="#dc2626", ls=":", lw=1.1, alpha=0.8)
    ax.text(4.3, 29.0, "28.6ms (35 t/s)", fontsize=7.2, color="#b91c1c")
    ax.set_xticks(P_INT)
    ax.set_xticklabels([f"P={p}" for p in PS], fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Per-Request ITL (ms)")
    ax.set_ylim(9.5, min(80, max(35, ax.get_ylim()[1] * 1.12)))
    ax.set_title("(e) Per-Request ITL P50 (solid/dashed) & P90 (dotted)")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.2, ncol=2, framealpha=0.92)

    # --- (f) Per-Request TTFT P50 & P90 (Log Scale) ---
    ax = axes[1, 2]
    for sk in SYS_ORDER:
        ps_k = sys_ps(win_data, sk)
        px_k = [int(p) for p in ps_k]
        p50 = [win_data[sk][p]["ttft_ms"]["p50"] / 1000.0 for p in ps_k]
        p90 = [win_data[sk][p]["ttft_ms"]["p90"] / 1000.0 for p in ps_k]
        ax.plot(
            px_k,
            p50,
            color=SYS_COLOR[sk],
            marker=SYS_MARKER[sk],
            ls=SYS_LS[sk],
            lw=SYS_LW[sk],
            ms=SYS_MS[sk] - 0.5,
            alpha=SYS_ALPHA[sk],
            label=f"{SYS_SHORT[sk]} P50",
        )
        if sk != "ukv_tp4":
            ax.plot(
                px_k,
                p90,
                color=SYS_COLOR[sk],
                marker=SYS_MARKER[sk],
                lw=1.25,
                ls=":",
                ms=4.0,
                alpha=0.72,
                label=f"{SYS_SHORT[sk]} P90",
            )
        if sk == "ukv_tp4_opt_v3":
            for px, v50 in zip(px_k, p50):
                ax.text(px, v50 * 0.78, f"{v50:.1f}s", ha="center", fontsize=6.9, fontweight="bold", color="#be123c")
    t50_la4 = la4["ttft_ms"]["p50"] / 1000.0
    ax.scatter([32], [t50_la4], marker="*", s=135, color="#0d9488", edgecolor="#064e3b", zorder=6)
    ax.text(31.2, t50_la4 * 0.78, f"LA4:{t50_la4:.1f}s", ha="right", fontsize=6.6, fontweight="bold", color="#0f766e")
    ax.axhline(15.0, color="#dc2626", ls=":", lw=1.1, alpha=0.8)
    ax.text(4.3, 15.8, "15s TTFT SLO", fontsize=7.2, color="#b91c1c")
    ax.axhline(30.0, color="#2563eb", ls=":", lw=1.1, alpha=0.8)
    ax.text(4.3, 31.8, "30s TTFT SLO", fontsize=7.2, color="#1d4ed8")
    ax.set_yscale("log")
    ax.set_xticks(P_INT)
    ax.set_xticklabels([f"P={p}" for p in PS], fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Per-Request TTFT (s, log scale)")
    ax.set_ylim(6.5, 2200)
    ax.set_title("(f) Per-Request TTFT P50 (solid/dashed) & P90 (dotted, Log)")
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="upper left", fontsize=6.5, ncol=2, framealpha=0.92)

    plt.tight_layout(rect=[0, 0.01, 1, 0.962])
    plt.savefig(out_png, dpi=220)
    plt.close(fig)
    print("Saved:", out_png)


def plot_pareto_dashboard(data: dict, out_png: Path):
    """4-panel Pareto Frontier: Goodput / Throughput vs Per-User Speed & TTFT P90."""
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.8), dpi=220)
    fig.suptitle(
        "Mistral-Large-4-1T-A52B-NVFP4 + DSpark (k=3) | 32×H20-3e (2P2D) | "
        "Pareto Frontier Across P=4..32 (Opt v3 Cluster-4 vs. Opt v1 vs. SJF-Fix)",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )

    fl = data["full_0_1800"]
    st = data["steady_900_1800"]

    def pareto_speed_panel(ax, win_d: dict, y_fn, ylabel: str, title: str, annotate_att_key: str | None = None):
        for sk in SYS_ORDER:
            ps_k = sys_ps(win_d, sk)
            xs = [1000.0 / win_d[sk][p]["itl_ms"]["p50"] for p in ps_k]
            ys = [y_fn(win_d[sk][p]) for p in ps_k]
            ax.plot(
                xs,
                ys,
                color=SYS_COLOR[sk],
                marker=SYS_MARKER[sk],
                ls=SYS_LS[sk],
                lw=SYS_LW[sk],
                ms=SYS_MS[sk],
                alpha=SYS_ALPHA[sk],
                label=SYS_LABEL[sk],
            )
            for p, x0, y0 in zip(ps_k, xs, ys):
                if sk == "ukv_tp4_opt_v3":
                    if annotate_att_key:
                        att = win_d[sk][p]["joint_sla"][annotate_att_key]["joint_attainment_pct"]
                        lbl = f"v3 P{p}\n({att:.0f}%)"
                    else:
                        lbl = f"v3 P{p}"
                    if p == "32":
                        ax.text(x0 + 0.6, y0 - 8, lbl, fontsize=6.9, fontweight="bold", color="#be123c", va="top", linespacing=0.9)
                    elif p == "16":
                        ax.text(x0 + 1.1, y0 + 4, lbl, fontsize=6.9, fontweight="bold", color="#be123c", linespacing=0.9)
                    else:
                        ax.text(x0 + 0.6, y0 + 6, lbl, fontsize=6.9, fontweight="bold", color="#be123c", linespacing=0.9)
                elif sk == "ukv_tp4_opt_v1" and p in ("12", "20", "24", "28"):
                    if annotate_att_key:
                        att = win_d[sk][p]["joint_sla"][annotate_att_key]["joint_attainment_pct"]
                        lbl = f"P{p}\n({att:.0f}%)"
                    else:
                        lbl = f"P{p}"
                    dx = -0.8 if p == "12" else 0.5
                    ha = "right" if p == "12" else "left"
                    ax.text(x0 + dx, y0 + 6, lbl, fontsize=6.4, fontweight="bold", color="#065f46", ha=ha, linespacing=0.9)
                elif sk in ("hisparse_dp8", "base_dp8") and p in ("4", "12", "16", "32"):
                    ax.text(x0 - 0.7, y0 - 7, f"P{p}", fontsize=6.3, color=SYS_COLOR[sk], ha="right", va="top")
        ax.set_xlabel("Per-User Decode Speed — 1000 / ITL P50 (tok/s/user, Higher is Better →)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
        ax.set_title(title)
        ax.grid(True)
        ax.legend(loc="best", fontsize=7.2, framealpha=0.93)

    pareto_speed_panel(
        axes[0, 0],
        fl,
        lambda v: v["joint_sla"]["standard_25ms_15s"]["joint_goodput_tok_s"] or 0.0,
        "Standard (25ms ∧ 15s) Goodput (tok/s)",
        "(a) Full [0,1800)s Pareto: Standard (25ms∧15s) Goodput vs. Per-User Speed",
        annotate_att_key="standard_25ms_15s",
    )
    pareto_speed_panel(
        axes[0, 1],
        st,
        lambda v: v["joint_sla"]["standard_25ms_15s"]["joint_goodput_tok_s"] or 0.0,
        "Steady Standard (25ms ∧ 15s) Goodput (tok/s)",
        "(b) Steady [900,1800)s Pareto: Standard (25ms∧15s) Goodput vs. Per-User Speed",
        annotate_att_key="standard_25ms_15s",
    )

    # (c) Full Raw Gen vs TTFT P90 (Log X, Left = Better!)
    ax = axes[1, 0]
    for sk in SYS_ORDER:
        ps_k = sys_ps(fl, sk)
        xs = [fl[sk][p]["ttft_ms"]["p90"] / 1000.0 for p in ps_k]
        ys = [fl[sk][p]["send_window"]["output_tok_s_est"] for p in ps_k]
        ax.plot(
            xs,
            ys,
            color=SYS_COLOR[sk],
            marker=SYS_MARKER[sk],
            ls=SYS_LS[sk],
            lw=SYS_LW[sk],
            ms=SYS_MS[sk],
            alpha=SYS_ALPHA[sk],
            label=SYS_LABEL[sk],
        )
        for p, x0, y0 in zip(ps_k, xs, ys):
            if sk == "ukv_tp4_opt_v3":
                ax.text(x0 * 1.05, y0 + 8, f"v3 P{p}", fontsize=7.0, fontweight="bold", color="#be123c")
            elif sk == "ukv_tp4_opt_v1" and p in ("12", "20", "24", "28"):
                ax.text(x0 * 1.05, y0 + 6, f"P{p}", fontsize=6.6, fontweight="bold", color="#065f46")
            elif sk in ("hisparse_dp8", "base_dp8") and p in ("8", "16", "28", "32"):
                ax.text(x0 * 1.04, y0 - 12, f"P{p}", fontsize=6.4, color=SYS_COLOR[sk])
    ax.set_xscale("log")
    ax.set_xlabel("Full-Window TTFT P90 (s, log scale — Lower / Left is Better ←)")
    ax.set_ylabel("Full-Window Raw Gen Throughput (tok/s)")
    ax.set_title("(c) Full [0,1800)s Pareto: Raw Throughput vs. Tail TTFT P90")
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.93)

    # (d) Steady Strict (20ms∧10s) Goodput vs Per-User Decode Speed
    pareto_speed_panel(
        axes[1, 1],
        st,
        lambda v: v["joint_sla"]["strict_20ms_10s"]["joint_goodput_tok_s"] or 0.0,
        "Steady Strict (20ms ∧ 10s) Goodput (tok/s)",
        "(d) Steady [900,1800)s Pareto: Strict (20ms∧10s) Goodput vs. Per-User Speed",
        annotate_att_key="strict_20ms_10s",
    )

    plt.tight_layout(rect=[0, 0.01, 1, 0.962])
    plt.savefig(out_png, dpi=220)
    plt.close(fig)
    print("Saved:", out_png)


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_reports(data: dict, diag_rows: list[dict], f_full: Path, f_steady: Path, f_pareto: Path):
    def fmt_row(p_lbl: str, sk: str, v: dict, html_mode: bool, custom_name: str | None = None):
        sw = v["send_window"]
        js = v["joint_sla"]
        s20 = js["strict_20ms_10s"]
        s25 = js["standard_25ms_15s"]
        srx = js["relaxed_28p6ms_30s"]
        slc = js["longctx_28p6ms_60s"]
        s50 = js["longctx_50ms_120s"]
        sd = sw.get("decode", {}).get("spec_decode", {}) or v.get("spec_decode", {})
        al = sd.get("accept_len", 0.0) or 0.0
        name = custom_name or SYS_SHORT[sk]
        is_v3 = sk == "ukv_tp4_opt_v3"
        is_hi = is_v3 or sk == "ukv_tp4_opt_v1" or (custom_name is not None and "LA=4" in custom_name)
        if html_mode:
            cls = ' class="v3-row"' if is_v3 else (' class="ukv-row"' if sk == "ukv_tp4_opt_v1" else (' class="la4-row"' if is_hi else ""))
            return (
                f"<tr{cls}><td><strong>{p_lbl}</strong></td><td>{name}</td>"
                f"<td>{v['profile_requests']} / {v['error_records']}</td>"
                f"<td><strong>{sw['output_tok_s_est']:.1f}</strong></td>"
                f"<td>{v['ttft_ms']['p50']/1000:.1f} / {v['ttft_ms']['p90']/1000:.1f}</td>"
                f"<td>{v['itl_ms']['p50']:.1f} / {v['itl_ms']['p90']:.1f}</td>"
                f"<td>{s20['joint_goodput_tok_s']:.1f} <span class='sub'>({s20['joint_attainment_pct']:.1f}%)</span></td>"
                f"<td>{s25['joint_goodput_tok_s']:.1f} <span class='sub'>({s25['joint_attainment_pct']:.1f}%)</span></td>"
                f"<td>{srx['joint_goodput_tok_s']:.1f} <span class='sub'>({srx['joint_attainment_pct']:.1f}%)</span></td>"
                f"<td>{slc['joint_goodput_tok_s']:.1f} <span class='sub'>({slc['joint_attainment_pct']:.1f}%)</span></td>"
                f"<td>{s50['joint_goodput_tok_s']:.1f} <span class='sub'>({s50['joint_attainment_pct']:.1f}%)</span></td>"
                f"<td>{al:.2f}</td></tr>"
            )
        b = "**" if is_hi else ""
        return (
            f"| `{p_lbl}` | {b}{name}{b} | {v['profile_requests']} / {v['error_records']} "
            f"| {b}{sw['output_tok_s_est']:.1f}{b} "
            f"| {b}{v['ttft_ms']['p50']/1000:.1f}{b} / {v['ttft_ms']['p90']/1000:.1f} "
            f"| {b if is_v3 else ''}{v['itl_ms']['p50']:.1f} / {v['itl_ms']['p90']:.1f}{b if is_v3 else ''} "
            f"| {b}{s20['joint_goodput_tok_s']:.1f}{b} (`{s20['joint_attainment_pct']:.1f}%`) "
            f"| {b}{s25['joint_goodput_tok_s']:.1f}{b} (`{s25['joint_attainment_pct']:.1f}%`) "
            f"| {b}{srx['joint_goodput_tok_s']:.1f}{b} (`{srx['joint_attainment_pct']:.1f}%`) "
            f"| {b}{slc['joint_goodput_tok_s']:.1f}{b} (`{slc['joint_attainment_pct']:.1f}%`) "
            f"| {b}{s50['joint_goodput_tok_s']:.1f}{b} (`{s50['joint_attainment_pct']:.1f}%`) "
            f"| {al:.2f} |"
        )

    def rows_for(win: str, html_mode: bool):
        out = []
        for p in PS:
            if p in data[win].get("ukv_tp4_opt_v3", {}):
                out.append(fmt_row(f"P={p}", "ukv_tp4_opt_v3", data[win]["ukv_tp4_opt_v3"][p], html_mode))
            for sk in ["ukv_tp4_opt_v1", "ukv_tp4", "hisparse_dp8", "base_dp8"]:
                out.append(fmt_row(f"P={p}", sk, data[win][sk][p], html_mode))
            if p == "32":
                out.append(
                    fmt_row(
                        "P=32*",
                        "ukv_tp4_opt_v1_la4",
                        data[win]["ukv_tp4_opt_v1_la4"]["32"],
                        html_mode,
                        custom_name="V1-UKV TP4 (Opt v1 · LA=4)",
                    )
                )
        return "\n".join(out)

    def diag_rows_md():
        lines = []
        for r in diag_rows:
            lines.append(
                f"| `{r['label']}` | `{r['fsg']}` | `{r['p_kv_mean']:.1f}% / {r['p_kv_p95']:.1f}%` "
                f"| `{r['ov']}/{r['tot_r']} ({r['ov_pct']:.1f}%)` | `{r['q_in']:.2f}×` "
                f"| `{r['naive_l1']:.1f}% / {r['naive_l3']:.1f}%` "
                f"| **`{r['true_l1']:.1f}% / {r['true_l3']:.1f}% ({r['true_sum']:.1f}%)`** "
                f"| `{r['pleg_p50']:.1f} / {r['pleg_p90']:.1f} / {r['pleg_max']:.1f}` |"
            )
        return "\n".join(lines)

    def diag_rows_html():
        lines = []
        for r in diag_rows:
            cls = ' class="v3-row"' if "Opt v3" in r["label"] else (' class="la4-row"' if "LA=4" in r["label"] else "")
            lines.append(
                f"<tr{cls}><td><strong>{r['label']}</strong></td><td>{r['fsg']}</td>"
                f"<td>{r['p_kv_mean']:.1f}% / {r['p_kv_p95']:.1f}%</td>"
                f"<td>{r['ov']}/{r['tot_r']} ({r['ov_pct']:.1f}%)</td>"
                f"<td><strong>{r['q_in']:.2f}×</strong></td>"
                f"<td>{r['naive_l1']:.1f}% / {r['naive_l3']:.1f}%</td>"
                f"<td><strong>{r['true_l1']:.1f}% / {r['true_l3']:.1f}% ({r['true_sum']:.1f}%)</strong></td>"
                f"<td>{r['pleg_p50']:.1f} / {r['pleg_p90']:.1f} / {r['pleg_max']:.1f}</td></tr>"
            )
        return "\n".join(lines)

    tot_opt_reqs = sum(data["full_0_1800"]["ukv_tp4_opt_v1"][p]["profile_requests"] for p in PS)
    tot_sjf_reqs = sum(data["full_0_1800"]["ukv_tp4"][p]["profile_requests"] for p in PS)
    tot_v3_reqs = sum(data["full_0_1800"]["ukv_tp4_opt_v3"][p]["profile_requests"] for p in PS_V3)

    md = f"""# Mistral-Large-4-1T-A52B-NVFP4 + DSpark (k=3) · 三系统 32 卡 `2P2D` 全量 8 档并发扫描与 `UKV Opt v1 / Opt v3` 验收报告（`P = 4, 8, 12, 16, 20, 24, 28, 32`）

- **更新日期**：2026-12-04（合入 `UKV Opt v3` 零原子 SM90 Cluster-4 DPM 核优化 + `Early-DPM Shared+Native Hoist` + 安全 `post_moe` 填表 `P=4/8/16/32` 满血 `FSG=100.0%` 复测；保留 `Opt v1` 8 点全扫 + `P=32 LA=4` 消融与高并发根因剖析）
- **实验规模**：4 × 32 卡 H20-3e 完成 **37 组完整 30 分钟（`1800s + 600s`）AgentX `ISL~512K` 压测**
  - **V1-UKV TP4 (Opt v3)**：`Opt v1` 全量能力 + **Wave B v3 零 DSMEM 原子 SM90 Thread Block Cluster-4 DPM 核**（`unified_kv_peer_fetch.so` MD5 `076866e3c41c7f899c67d6cfa8adf08f`，L2-Cold 单核 `52.8–58.2 → 19.2–25.3 µs`，72L 暴露 UKV 税减半至 `2.32 ms`）+ `Early-DPM Shared+Native Hoist`（`UNIFIED_KV_EARLY_DPM_SHARED_IDX=1 UNIFIED_KV_EARLY_DPM_NATIVE_IDX=1`）+ 安全 `UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe`（零 MoE HBM 带宽争抢）+ `UNIFIED_KV_DPM_ACTIVE_PAGES_BUCKET=16384`（`r=0.12`, `tb_slots=1024`）；已实测 `P=4, 8, 16, 32` 四档核心并发（均 `FSG=100.0%`）
  - **V1-UKV TP4 (Opt v1)**：`CSA=16 + Safe NVLS + FSG next_n=4 + DSpark FULL CG + Opt v1 (A1 EngineCore 逐层批处理 + A2 Worker GIL 消除 + B1/B2 SJF 预留与 L3 预取门控 + StickyProtect + MinL512)`
  - **V1-UKV TP4 (SJF-Fix)**：移植前基线（仅含 `SJF 活锁修复`，不含 `Opt v1` 13 文件改动）
  - **V2 HiSparse DP8**：`HBM + 64 GiB/rank Host Pool`
  - **V2 Base DP8**：纯 HBM
- **复现与分析脚本**：
  - `Opt v3` 32 卡 `2P2D` 压测脚本：`/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/run_mistral4_2p2d_ukv_tp4_dspark3_opt_v3_point.sh`（`Opt v1` 对照脚本：`run_mistral4_2p2d_ukv_tp4_dspark3_opt_v1_point.sh`）
  - 核级微基准与 46-case Bitwise 校验：`/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k/tests/v1/unified_kv/bench_dpm_kernel_micro.py`
  - 图表与报告生成脚本：`pd_dsv4_run/generate_mistral4_dspark3_sweep_p4_to_p32_report.py`
- **独立 HTML 报告**：`pd_dsv4_run/REPORT_mistral4_nvfp4_dspark3_3sys_p4_to_p32_isl512k_20261201.html`
- **完整合并 JSON**：`/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4/sweep_3sys_p4_to_p32_dspark3_isl512k_opt_v1.json`

> **部署一致性核查与修复注记**：早期 `Opt v1` 验证中曾捕获 Cluster 2 / Cluster 4 旧版 `unified_kv_peer_fetch.so`（`Nov 29`，导致 `FSG=0.0%`），随后对齐至 `Nov 30 (6919324e)` 完成 `P=4..28`（`FSG=100.0%`）而旧 `Opt v1 P=32` 仍保留同步前数据（`FSG=0.0%`）。本次 **`Opt v3`（`076866e3`，SM90 Cluster-4 DPM）已完成全节点 MD5 强校验并覆盖 `P=4, 8, 16, 32` 全部四档 `FSG=100.0%`**，彻底补齐了此前 `P=32` 的 `FSG=0.0%` 缺口（`P=32` 稳态 ITL 由 `21.8/29.6 ms` 骤降至 **`18.1/24.2 ms`**、Raw Gen 跃升至 **`429.6 / 462.0 tok/s`**）。

---

## 一、核心结论（`Opt v3` 在 `Opt v1` 基础上进一步推高全并发 Pareto 前沿）

1. **`Standard (ITL ≤ 25ms ∧ TTFT ≤ 15s)` 全 8 档双窗 16/16 全胜，`Opt v3` 在 `P=8/16/32` 全面刷新新高**：
   - **全窗口 `[0, 1800)s`**：`V1-UKV TP4 (Opt v3)` 将 **`P=8`** 从 `221.0 → 237.8 tok/s (90.8%)`、**`P=16`** 从 `300.0 → 314.6 tok/s (83.3%)`、**`P=32`** 从 `93.5 → 148.2 tok/s (41.2%, +58.5%)`；结合 `Opt v1` 在 **`P=12`** 的 `318.8 tok/s (88.1%)`，较旧版 `SJF-Fix` 峰值（`188.4 t/s`）高 **`+69.2%`**，较 `V2 Base DP8` 峰值（`140.6 t/s`, P12）高 **`2.27×`**，较 `V2 HiSparse DP8` 峰值（`137.3 t/s`, P16）高 **`2.32×`**。
   - **稳态窗口 `[900, 1800)s`**：`Opt v3` 将 **`P=4`** 推至 **`107.3 tok/s (91.5%)`**、**`P=8`** 推至 **`228.3 tok/s (92.4%, +18.5% vs Opt v1)`**、**`P=16`** 推至 **`266.9 tok/s (87.1%)`**、**`P=32`** 推至 **`188.3 tok/s (53.5%, +64.9% vs Opt v1)`**（叠加 `Opt v1 P=12` 峰值 `285.7 t/s`，超 `HiSparse` 峰值 `186.3 t/s` 达 **`+53.4%`**、超 `Base DP8` 峰值 `149.1 t/s` 达 **`+91.6%`**）。
2. **`Strict (ITL ≤ 20ms ∧ TTFT ≤ 10s)` 与低并发 ITL 双线破壁，`P=16` 创历史新高、`P=4` 追平反超纯 HBM**：
   - `Opt v3` 通过 Wave B v3 SM90 Cluster-4 DPM 核将 72 层暴露 UKV 数据面税从 `4.64 → 2.32 ms/step` 减半，使全并发档位 ITL 整体下探 **`1.1–4.1 ms`**：
     - **`P=4`**：稳态 ITL `P50 / P90` 压至 **`11.5 / 12.9 ms`**（均值 `11.46 ms`，**首次正面反超纯 HBM `vLLM PP2×TP4` 的 `11.54 / 11.71 ms`**，同时完成请求数高 `+68%`、Strict Goodput 达 `3.9×`）；
     - **`P=8`**：稳态 ITL `P50 / P90` 由 `14.3 / 17.0 → 13.3 / 15.8 ms`，Strict `20ms∧10s` Goodput 飙升至 **`142.4 tok/s (64.9%)`**（较 `Opt v1` `+42.7%`）；
     - **`P=16`**：稳态 ITL `P50 / P90` 由 `16.4 / 19.8 → 15.0 / 18.6 ms`，Strict `20ms∧10s` Goodput 在全窗冲至 **`188.0 tok/s (49.3%)`**、稳态冲至 **`166.5 tok/s (51.1%)`**（**刷新全 8 档全局峰值**，分别超 `Opt v1` 原峰值 `158.1 / 159.8` 达 `+18.9% / +4.2%`，达 `Base DP8` 峰值 `62.1` 的 **`2.68×`**、`HiSparse` 峰值 `57.0` 的 **`2.92×`**）。
3. **高并发 `P=32 (FSG=100.0%)` 全面解封，Raw Gen 与长上下文 SLA 全部刷新全局纪录**：
   - `Opt v3` 在 **`P=32`** 下完成 **`490 / 490`** 请求（`0` 错误、`0` 抢占，较 `Opt v1` 多 `+78` 条），全窗 `Raw Gen` 冲至 **`462.0 tok/s`**（稳态 **`429.6 tok/s`**，**双窗刷新全场最高并正面反超 `HiSparse DP8` 稳态 `418.4 tok/s`**）；
   - 长上下文 SLA 同步创全表峰值：全窗 `28.6ms∧30s` 在 `P=16` 达 **`386.4 tok/s (95.1%)`**（稳态 `P=32` 达 **`355.4 tok/s (80.0%)`**）；`28.6ms∧60s` 在 `P=32` 达全窗 **`400.5 tok/s (81.6%)`** / 稳态 **`405.8 tok/s (86.9%)`**；`50ms∧120s` 在 `P=32` 达全窗 **`436.7 tok/s (94.5%)`** / 稳态 **`422.5 tok/s (95.9%)`**。
   - `Opt v1` 8 档（`{tot_opt_reqs:,}` 条）与 `Opt v3` 4 档（`{tot_v3_reqs:,}` 条）全程 **`0` 错误、`0` 抢占**，DSpark `accept_len` 稳定在 `2.51–2.66`。
4. **`P=32` `LOOKAHEAD_STEPS=4` 消融与高并发 P 端重查根因定位**：
   - 在 `Opt v1` 基线上将 `LOOKAHEAD_STEPS` 由 `8 → 4` 将稳态 `Raw Gen` 由 `372.5 → 408.2 tok/s`（`+9.6%`）、稳态 `25ms∧15s` 由 `114.2 → 184.4 tok/s`（`+61.5%`）、稳态 `TTFT P50` 由 `18.5s → 15.2s`；而在 `Opt v3`（`LA=8, FSG=100%`）上仅靠 D 端 Cluster-4 DPM 加速与满血 FSG，即已将 `P=32` 稳态进一步推至 `Raw Gen 429.6 tok/s`、`TTFT P50 14.2s`、`25ms∧15s 188.3 tok/s`（`P_leg p50/p90/max = 12.0/43.0/559.7s`）。
   - 日志剖析证实：`P=24..32` 的 `q/in = 2.62×–9.28×`（`Opt v3 P=32` 为 `4.81×`）并非缓存失效（真实缓存命中率 `(L1+L3)/real_in` 始终高达 **`97.1%–98.5%`**），而是 **`1.47M`-token KV 池容量比（`1.87×`）约束下的 `allocate_slots()` 前置检查缺失自旋**（详见第五节）。

---

## 二、Pareto 前沿总览（Goodput / Throughput vs. Per-User Speed & TTFT P90）

![3-System Pareto Frontier P=4..32](figures_mistral4_ukv_dspark3_isl512k_20261130/fig9_3sys_pareto_p4_to_p32.png)

---

## 三、全窗口 `[0, 1800)s` 8 档并发扫描曲线与完整明细表

![Full Window 8-Point Sweep P=4..32](figures_mistral4_ukv_dspark3_isl512k_20261130/fig7_3sys_sweep_p4_to_p32_full1800.png)

| P | System | Reqs / Err | Raw Gen (`t/s`) | TTFT P50/P90 (`s`) | ITL P50/P90 (`ms`) | `20ms∧10s` | `25ms∧15s` | `28.6ms∧30s` | `28.6ms∧60s` | `50ms∧120s` | `accept_len` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{rows_for("full_0_1800", False)}

---

## 四、稳态窗口 `[900, 1800)s` 8 档并发扫描曲线与完整明细表

![Steady Window 8-Point Sweep P=4..32](figures_mistral4_ukv_dspark3_isl512k_20261130/fig8_3sys_sweep_p4_to_p32_steady900.png)

| P | System | Reqs / Err | Raw Gen (`t/s`) | TTFT P50/P90 (`s`) | ITL P50/P90 (`ms`) | `20ms∧10s` | `25ms∧15s` | `28.6ms∧30s` | `28.6ms∧60s` | `50ms∧120s` | `accept_len` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{rows_for("steady_900_1800", False)}

---

## 五、高并发（`P=24..32`）`q/in` 膨胀、`P_leg max` 与 `LA=4` 消融专项根因剖析

### 5.1 全 8 档（`Opt v1`）+ `P=32 (LA=4)` + `Opt v3`（`P=4/8/16/32`）P 端稳态诊断总表

| 并发档位 | `FSG` 命中率 | `P_kv` 均 / `p95` | `overflow`（全窗） | `q / in` | 表观 `L1 / L3`（`/q`） | **真实 `L1 / L3`（`/real_in`）** | `P_leg` `p50 / p90 / max` (`s`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{diag_rows_md()}

### 5.2 三大核心发现（日志级定量铁证）

1. **表观 `L1/L3` 暴跌是 `q/in` 自旋放大造成的统计稀释，真实缓存命中率始终高达 `97.0%–98.5%`**：
   - 在 `P=28`、`P=32 (LA=8)`、`P=32 (LA=4)` 与 `P=32 (Opt v3)` 中，按真实输入 Token（`real_in`）计算的 `(local_hits + store_hits) / real_in` 分别高达 **`97.1%`**（`65.7% + 31.4%`）、**`98.5%`**（`48.0% + 50.5%`）、**`98.2%`**（`52.8% + 45.4%`）与 **`97.3%`**（`61.2% + 36.1%`），并未发生缓存雪崩。
   - 之所以表观命中率看似跌至 `11.4%/12.0%`（`LA=8`）、`5.7%/4.9%`（`LA=4`）或 `12.7%/7.5%`（`Opt v3`），是因为 `vllm:prefix_cache_queries_total` 在 `scheduler.py` 第 1563 行 `get_computed_blocks()` 内（`allocate_slots()` **之前**）无条件递增，而 `vllm:external_prefix_cache_hits_total` 在第 1894 行 `allocate_slots()` **成功后**才记账；每次块分配失败都会白白计入一次 `~600K` tokens 的空查询。

2. **`q/in = 2.62×–9.28×` 的直接根因：Mistral-4 超长上下文容量比（`1.87×`）触发 `allocate_slots() == None` 高频空转自旋**：
   - 与 `DS-V3.2`（`135K`，单 P-rank 可并存 8–10 条请求）不同，Mistral-4 单 P-rank GPU KV 池总容量为 **`1,467,633` tokens**（仅 **`1.87×`** `786K` 最大上下文）。只要池内存在 **1 条** 正在 Prefill、正在执行 `WAITING_FOR_REMOTE_KVS` 异步 L3 加载、或等待 Handoff 释放的 `~600K` 请求，`P_kv` 即达 `55%–75%`，剩余空闲块（`~400K–650K` tokens）物理上不足以容纳下一条 `600K–695K` L3 命中请求。
   - 对 `metrics_timeline.jsonl` 做条件归因证实：
     - **`P=28`**：**`64.4%`** 的全部查询发生在 `wait > 0 ∧ P_kv ≥ 55%` 窗口（`run > 0`: `40.0%`，`run == 0`: `24.4%`）；
     - **`P=32 (LA=8)`**：**`74.1%`** 的全部查询发生在 `wait > 0 ∧ P_kv ≥ 55%` 窗口（`run > 0`: `38.4%`，`run == 0`: `35.7%`）；其中单个重负载 rank `P2` 产生 `178.4M` 查询（`q/in = 10.32×`），触发 `194` 次 `Mooncake lookup_exists`（累计 `15.8 s`）；
     - **`P=32 (LA=4)`**：将 `LOOKAHEAD_STEPS` 减半确实把 `run > 0`（`prefetch_only`）路径的查询占比从 **`38.4%` 骤降至 `7.7%`**（并释放 P_kv 压力使稳态 `Raw Gen` 提升 `+9.6%`、`25ms∧15s` 跃升 `+61.5%`），但同时使 **`run == 0 ∧ wait > 0 ∧ P_kv ≥ 55%`（正常 `token_budget > 0` 路径在 DP-PP 空步同步节拍下的自旋）占比从 `35.7%` 升至 `66.2%`**，导致总 `q/in` 反而升至 `9.28×`！
   - 更关键的是，当队头 L3 命中请求因容量不足返回 `new_blocks is None` 时，`scheduler.py` 第 1877 行直接执行 **`ukv_stop = "kv_alloc_load"; break`**，不仅在下个 EngineCore 步立即重试（烧 CPU 走 63 层块哈希 + Mooncake 查询），还**队头阻塞**了队列后方仅需 `~2K` 增量块的本地 L1 命中请求。

3. **`P_leg max = 780.7 s`（`P=28`）与 `1,024.2 s`（`P=32 Opt v1`）/`559.7 s`（`P=32 Opt v3`）的真相：数据集内生 665K 上下文压缩冷启动回合 + SJF 让行**：
   - 追踪 `P=32` 最慢稳态请求 `a7022139`（`P3`，`ctx = 665,749`，`P_leg = 1,024.2 s`）及其所属会话 `f3ddc5e6` 证实：该会话前序回合为 `msgs = 1..15`（`109K→348K` 字符），而 `a7022139` 为 AgentX trace 中的**上下文压缩重置回合**（`msgs = 2`，`2.48M` 字符 = `665,749` tokens），前缀在 Token 0 即与前序完全分叉，属 0% 前缀复用的内生冷 Prefill（`P=28` 最慢请求同为该 trace 的 `ctx = 665,748` 回合）。
   - 在 `P=8` 零排队 Warmup 下，单 DP-rank（`TP1 PP2`，2×H20-3e）独享算力完成一次 `669K` 纯冷 Prefill 物理耗时即达 **`592.2 s`**（`~1,130 tok/s`）。在 `P=32` 高并发下，`a7022139` 共完成 161 次 4K-token Mooncake step-checkpoint，同时经 SJF 主动让行约 20 条短粘滞命中请求（使其保持 `10–20 s` TTFT），最终在 `Opt v1` 下以 `1,024 s` 完成、而在 `Opt v3` 下因 D 端加速释放 KV 压力加快已压低至 `559.7 s`。

### 5.3 后续演进方向与已完成项（针对超长上下文 `1.87×` 容量比与 D 端数据面）
1. **在 `get_computed_blocks()` 之前增加 `O(1)` 空闲块门控**：对 `num_computed_tokens == 0` 的等待请求，直接用 `sjf_keys[req_id]` 中已知的 `req_alloc` 计算所需块数；若 `free_blocks < req_alloc_blocks`（且 `rem_est` / 预取未表明为纯小增量 L1 命中），直接 `continue` 跳过而不调用 `get_computed_blocks()` 与 `Mooncake lookup_exists`，同时将 `q/in` 彻底压回 `~1.0×` 并消除队头容量阻塞（允许后方小增量 L1 命中请求插队准入）。
2. **`kv_alloc_load` 失败改为 `continue`（跳过至 `step_skipped_waiting`）而非 `break`**：解除大 L3 异步加载请求在 `P_kv = 55%–80%` 时对后续小增量 L1 请求的 HoL 阻塞。
3. **【已完成 · `Opt v3`】`P=32` (`FSG=100%`) 与 SM90 Cluster-4 DPM 核升级**：`Opt v3`（MD5 `076866e3` + `Early-DPM Hoist` + `post_moe` + `Bkt16K`）已于 `2026-12-04` 完成 `P=4 / 8 / 16 / 32` 满血 `FSG=100.0%` 实测，将 `P=32` 稳态 ITL 由 `21.8 / 29.6 ms` 压至 **`18.1 / 24.2 ms`**、稳态 `Raw Gen` 推至 **`429.6 tok/s`**、稳态 `25ms∧15s` 推至 **`188.3 tok/s`**；如需补齐中间档位（`P=12 / 20 / 24 / 28`）可直接复用 `run_mistral4_2p2d_ukv_tp4_dspark3_opt_v3_point.sh`。
"""
    out_md = REPO_DIR / "REPORT_mistral4_nvfp4_dspark3_3sys_p4_to_p32_isl512k_20261201.md"
    out_md.write_text(md, encoding="utf-8")
    print("Saved:", out_md)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Mistral-Large-4 NVFP4 + DSpark (k=3) 三系统 P=4..32 8 档并发扫描与 UKV Opt v1 / Opt v3 报告</title>
<style>
  :root {{ --bg:#f8fafc; --card:#fff; --ink:#0f172a; --muted:#475569; --border:#e2e8f0; --primary:#047857; --soft:#ecfdf5; --v3:#fff1f2; --la4:#f0fdfa; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"PingFang SC",sans-serif; line-height:1.6; }}
  .wrap {{ max-width:1420px; margin:0 auto; padding:26px 22px 60px; }}
  header.hero {{ background:linear-gradient(135deg,#064e3b 0%,#0f172a 100%); color:#fff; border-radius:16px; padding:28px 34px; margin-bottom:22px; }}
  header.hero h1 {{ margin:0 0 8px; font-size:23px; }}
  header.hero .meta {{ color:#cbd5e1; font-size:13.2px; display:flex; flex-wrap:wrap; gap:16px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:14px; margin-bottom:22px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px 18px; }}
  .kpi .lbl {{ font-size:11.8px; color:var(--muted); font-weight:700; text-transform:uppercase; }}
  .kpi .val {{ font-size:25px; font-weight:800; color:var(--primary); margin:4px 0 2px; }}
  .kpi .desc {{ font-size:12.2px; color:var(--muted); }}
  section.card {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:22px 26px; margin-bottom:20px; }}
  h2 {{ margin:0 0 12px; font-size:18.5px; padding-bottom:8px; border-bottom:2px solid var(--border); }}
  h3 {{ margin:16px 0 8px; font-size:15.5px; color:#0f172a; }}
  .callout {{ background:#f0fdf4; border-left:4px solid #059669; padding:12px 16px; border-radius:8px; margin:12px 0; font-size:13.2px; }}
  .warn {{ background:#fffbeb; border-left:4px solid #d97706; padding:12px 16px; border-radius:8px; margin:12px 0; font-size:13.0px; }}
  table {{ width:100%; border-collapse:collapse; font-size:11.8px; margin-top:12px; }}
  th,td {{ border:1px solid var(--border); padding:6px 7px; text-align:center; }}
  th {{ background:#f1f5f9; font-weight:700; }}
  td:nth-child(2), th:nth-child(2) {{ text-align:left; }}
  .v3-row td {{ background:var(--v3) !important; color:#9f1239; font-weight:700; }}
  .ukv-row td {{ background:var(--soft) !important; color:#065f46; font-weight:600; }}
  .la4-row td {{ background:var(--la4) !important; color:#0f766e; font-weight:600; }}
  .sub {{ color:var(--muted); font-size:10.5px; font-weight:400; }}
  .fig-box {{ margin:14px 0; text-align:center; }}
  .fig-box img {{ width:100%; max-width:1340px; border-radius:10px; border:1px solid var(--border); }}
  ul {{ margin:8px 0; padding-left:20px; font-size:13.4px; }}
  li {{ margin-bottom:6px; }}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <h1>Mistral-Large-4-1T-A52B-NVFP4 + DSpark (k=3) · 三系统 32 卡 2P2D 全量 8 档并发扫描与 UKV Opt v1 / Opt v3 验收报告</h1>
    <div class="meta">
      <span>更新日期：2026-12-04</span>
      <span>37 组完整 30 分钟实测（AgentX ISL~512K）</span>
      <span>Opt v3 (Cluster-4 DPM + Early-DPM + post_moe) vs Opt v1 vs SJF-Fix vs HiSparse DP8 vs Base DP8</span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">P=4 稳态 ITL (Opt v3)</div><div class="val">11.46 / 11.47 ms</div><div class="desc">mean / P50 · 首次正面反超纯 HBM vLLM PP2×TP4 (11.54 / 11.71 ms)</div></div>
    <div class="kpi"><div class="lbl">Strict 20ms∧10s 全局峰值 (Opt v3 P=16)</div><div class="val">188.0 / 166.5 tok/s</div><div class="desc">全窗 49.3% · 稳态 51.1% · 2.92× HiSparse · 2.68× Base DP8</div></div>
    <div class="kpi"><div class="lbl">峰值输出吞吐 (Opt v3 P=32 FSG=100%)</div><div class="val">462.0 / 429.6 tok/s</div><div class="desc">全窗 / 稳态双创全场新高 · 490 请求 0 错误 0 抢占 · ITL P50=18.1 ms</div></div>
    <div class="kpi"><div class="lbl">Standard 25ms∧15s 全局峰值</div><div class="val">318.8 / 285.7 tok/s</div><div class="desc">P=16 Opt v3 达 314.6 / 266.9 t/s · P=32 Opt v3 稳态 188.3 t/s (+64.9%)</div></div>
  </div>

  <div class="warn">
    <strong>部署一致性核查注记</strong>：<code>Opt v3</code>（<code>unified_kv_peer_fetch.so</code> MD5 <code>076866e3</code>，SM90 Cluster-4 DPM + Early-DPM Hoist + <code>post_moe</code> + <code>Bkt16K</code>）已完成全节点 MD5 强校验并覆盖 <code>P=4, 8, 16, 32</code> 全部四档 <code>FSG=100.0%</code>，彻底补齐此前旧 <code>Opt v1 P=32</code> 的 <code>FSG=0.0%</code> 缺口。
  </div>

  <section class="card">
    <h2>1. Pareto 前沿总览（Opt v3 Cluster-4 菱形红线 vs. Opt v1 实线 vs. SJF-Fix 虚线）</h2>
    <div class="fig-box"><img src="data:image/png;base64,{b64(f_pareto)}" alt="Pareto Frontier P=4..32" /></div>
  </section>

  <section class="card">
    <h2>2. 全窗口 [0, 1800)s 8 档并发扫描（P = 4..32 + Opt v3 + P=32 LA=4）</h2>
    <div class="fig-box"><img src="data:image/png;base64,{b64(f_full)}" alt="Full Window 8-Point Sweep" /></div>
    <table>
      <thead><tr>
        <th>P</th><th>System</th><th>Reqs/Err</th><th>Raw Gen (t/s)</th><th>TTFT P50/P90 (s)</th><th>ITL P50/P90 (ms)</th>
        <th>20ms∧10s</th><th>25ms∧15s</th><th>28.6ms∧30s</th><th>28.6ms∧60s</th><th>50ms∧120s</th><th>Accept</th>
      </tr></thead>
      <tbody>{rows_for("full_0_1800", True)}</tbody>
    </table>
  </section>

  <section class="card">
    <h2>3. 稳态窗口 [900, 1800)s 8 档并发扫描（P = 4..32 + Opt v3 + P=32 LA=4）</h2>
    <div class="fig-box"><img src="data:image/png;base64,{b64(f_steady)}" alt="Steady Window 8-Point Sweep" /></div>
    <table>
      <thead><tr>
        <th>P</th><th>System</th><th>Reqs/Err</th><th>Raw Gen (t/s)</th><th>TTFT P50/P90 (s)</th><th>ITL P50/P90 (ms)</th>
        <th>20ms∧10s</th><th>25ms∧15s</th><th>28.6ms∧30s</th><th>28.6ms∧60s</th><th>50ms∧120s</th><th>Accept</th>
      </tr></thead>
      <tbody>{rows_for("steady_900_1800", True)}</tbody>
    </table>
  </section>

  <section class="card">
    <h2>4. 高并发（P=24..32）q/in 膨胀、P_leg max 与 LA=4 / Opt v3 诊断剖析</h2>
    <table>
      <thead><tr>
        <th>并发档位</th><th>FSG 命中率</th><th>P_kv 均 / p95</th><th>overflow (全窗)</th>
        <th>q / in</th><th>表观 L1 / L3 (/q)</th><th>真实 L1 / L3 (/real_in)</th><th>P_leg p50 / p90 / max (s)</th>
      </tr></thead>
      <tbody>{diag_rows_html()}</tbody>
    </table>
    <div class="callout">
      <strong>核心诊断结论</strong>：
      <ul>
        <li><strong>表观命中率稀释 vs 97.0%–98.5% 真实命中</strong>：<code>P=28 / P=32 (LA=8) / P=32 (LA=4) / P=32 (Opt v3)</code> 真实 <code>(L1+L3)/real_in</code> 分别为 <strong>97.1% / 98.5% / 98.2% / 97.3%</strong>；<code>prefix_cache_queries_total</code> 在 <code>allocate_slots()</code> 之前记账，导致每次块分配失败均叠加一次 ~600K 空查询。</li>
        <li><strong><code>1.47M</code> KV 池容量比（1.87×）引发空转自旋</strong>：<code>64.4%–74.1%</code> 的查询集中在 <code>wait&gt;0 ∧ P_kv≥55%</code> 窗口；<code>Opt v3</code> 在满血 <code>FSG=100.0%</code> 与 Cluster-4 DPM 下将 <code>P=32</code> 稳态 ITL 由 <code>21.8/29.6 ms</code> 压至 <strong>18.1/24.2 ms</strong>、<code>P_leg p50/p90/max</code> 压至 <strong>12.0/43.0/559.7s</strong>、稳态 <code>Raw Gen</code> 推至 <strong>429.6 tok/s</strong>。</li>
        <li><strong><code>P_leg max = 780–1,024s</code> 为内生 665K 上下文压缩冷启动回合</strong>：会话 <code>f3ddc5e6</code> 的 2-message 压缩回合（<code>665,749</code> tokens）与前序 0% 重叠，单 DP-rank 纯冷 Prefill 物理基线即 <code>592s</code>。</li>
      </ul>
    </div>
  </section>
</div>
</body>
</html>
"""
    out_html = REPO_DIR / "REPORT_mistral4_nvfp4_dspark3_3sys_p4_to_p32_isl512k_20261201.html"
    out_html.write_text(html, encoding="utf-8")
    print("Saved:", out_html, f"({out_html.stat().st_size / 1024:.1f} KB)")


def main():
    data = json.loads(SWEEP_JSON.read_text())
    f_full = FIG_DIR / "fig7_3sys_sweep_p4_to_p32_full1800.png"
    f_steady = FIG_DIR / "fig8_3sys_sweep_p4_to_p32_steady900.png"
    f_pareto = FIG_DIR / "fig9_3sys_pareto_p4_to_p32.png"
    plot_6panel_sweep(data["full_0_1800"], "Full Window [0, 1800)s", f_full)
    plot_6panel_sweep(data["steady_900_1800"], "Steady Window [900, 1800)s", f_steady)
    plot_pareto_dashboard(data, f_pareto)
    diag_rows = compute_opt_v1_diag(data["steady_900_1800"])
    build_reports(data, diag_rows, f_full, f_steady, f_pareto)


if __name__ == "__main__":
    main()
