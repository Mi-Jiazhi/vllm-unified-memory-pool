#!/usr/bin/env python3
"""Generate publication-quality figures and standalone HTML report for:
Mistral-Large-4-1T-A52B-NVFP4 UKV TP4 + DSpark (k=3) + SJF-Fix AgentX ISL~512K (2P2D, 32xH20-3e).
"""

import base64
import json
import shutil
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Paths
REPO_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
FIG_DIR = REPO_DIR / "figures_mistral4_ukv_dspark3_isl512k_20261130"
FIG_DIR.mkdir(parents=True, exist_ok=True)

RUN_ROOT = Path(
    "/dockerdata/ukv3m/agentx_repro/runs12n/"
    "agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4"
)
COMP_JSON = RUN_ROOT / "comparison_4line_dspark3_isl512k_sjffix.json"
G4_DIR = RUN_ROOT / "ukv_tp4/p32_r12_popt_c2k_minl_csa16_safenvls_dspark3_sjffix"

# Global matplotlib styling
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.85,
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfdff",
    }
)

COLORS = {
    "base_dp8": "#64748b",
    "base_dp8_ukv_v1": "#94a3b8",
    "hisparse_dp8": "#f59e0b",
    "ukv_tp4": "#059669",
    "accent_blue": "#2563eb",
    "accent_red": "#dc2626",
    "accent_purple": "#7c3aed",
}


def copy_base_overview_figs():
    """Copy the verified 4-line SJF-Fix overview PNGs into the report figure directory."""
    shutil.copy2(
        RUN_ROOT / "comparison_4line_dspark3_isl512k_sjffix_steady900.png",
        FIG_DIR / "fig1_4line_steady900_overview.png",
    )
    shutil.copy2(
        RUN_ROOT / "comparison_4line_dspark3_isl512k_sjffix_full.png",
        FIG_DIR / "fig2_4line_full1800_overview.png",
    )


def make_fig3_runtime_and_sla_heatmap(comp: dict):
    """4-panel Gate 4 v2 (SJF-Fix) runtime telemetry, handoff anatomy & full-window SLA heatmap."""
    sf = json.loads((G4_DIR / "summary_full.json").read_text())
    w0 = sf["profiling_window"]["profiling_start"]
    w_end = sf["profiling_window"]["requests_end"]

    # 1. Load metrics_timeline.jsonl
    rows = [json.loads(line) for line in (G4_DIR / "metrics_timeline.jsonl").open()]
    t_rel, d_run, d_wait, d_kv, gen_tps = [], [], [], [], []
    al_t, al_t1, al_t2 = [], [], []
    prev = {}

    for r in rows:
        wall = r["wall"]
        if wall < w0 or wall > w_end:
            continue
        rel_min = (wall - w0) / 60.0
        t_rel.append(rel_min)
        d_run.append(r["agg_d_running"])
        d_wait.append(r["agg_d_waiting"])
        kv_t1 = r["d"]["t1"].get("vllm:kv_cache_usage_perc", 0.0) * 100.0
        kv_t2 = r["d"]["t2"].get("vllm:kv_cache_usage_perc", 0.0) * 100.0
        d_kv.append(0.5 * (kv_t1 + kv_t2))
        gen_tps.append(r["agg_gen_tok_s"])

        cur_vals = {}
        for k in ("t1", "t2"):
            dm = r["d"][k]
            dr = dm.get("vllm:spec_decode_num_drafts_total", 0.0)
            ac = dm.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
            if k in prev and dr > prev[k][0] + 40:
                cur_vals[k] = 1.0 + (ac - prev[k][1]) / (dr - prev[k][0])
            else:
                cur_vals[k] = np.nan
            prev[k] = (dr, ac)
        al_t.append(rel_min)
        al_t1.append(cur_vals["t1"])
        al_t2.append(cur_vals["t2"])

    # 2. Load handoff.jsonl (profiling requests = index >= 43)
    ho = [json.loads(line) for i, line in enumerate((G4_DIR / "handoff.jsonl").open()) if i >= 43]
    p_legs = np.array([x["p_leg_s"] for x in ho])
    gaps = np.array([x["d_handoff_gap_s"] for x in ho])

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=220)
    fig.suptitle(
        "V1-UKV TP4 + DSpark (k=3) + SJF-Fix | Gate 4 v2 Telemetry, Handoff Anatomy & 14-Tier SLA Matrix (32xH20-3e, 2P2D, P=32)",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )

    # --- Panel (a): Decode Concurrency, Output Tok/s & KV Utilization ---
    ax = axes[0, 0]
    ax.axvspan(15.0, 30.0, color="#ecfdf5", alpha=0.85, label="Steady Window [900, 1800)s")
    ax.plot(t_rel, d_run, color=COLORS["ukv_tp4"], lw=1.7, label="Decode Running Sum (mean 6.23)")
    ax.plot(t_rel, d_wait, color=COLORS["accent_red"], lw=1.4, ls="--", label="Decode Waiting Sum (mean 0.26)")
    ax.set_xlabel("Profiling Elapsed Time (min)")
    ax.set_ylabel("Concurrent Requests on Decode", color="#0f172a")
    ax.set_xlim(0, 36)
    ax.set_ylim(-0.5, 16.5)
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.plot(t_rel, gen_tps, color=COLORS["accent_blue"], lw=1.2, alpha=0.72, label="2D Output Throughput (peak 722 t/s)")
    ax2.set_ylabel("Aggregate Output Throughput (tok/s)", color=COLORS["accent_blue"])
    ax2.set_ylim(0, 820)
    ax2.spines["top"].set_visible(False)

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.8, framealpha=0.92)
    ax.set_title("(a) Gate 4 v2 Decode Concurrency & Live Output Throughput (0 Preemptions)")
    ax.text(
        0.02,
        0.79,
        "Full [0,30]m (408 reqs, 0 cancelled):\n"
        "D_run=6.23, D_wait=0.26, D_kv=32.3%\n"
        "Win Gen=373.4 t/s (+37.3% vs HiSparse)",
        transform=ax.transAxes,
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#10b981", alpha=0.94),
    )

    # --- Panel (b): DSpark accept_len Stability Over Time ---
    ax = axes[0, 1]
    ax.axvspan(15.0, 30.0, color="#ecfdf5", alpha=0.85)
    t_arr = np.array(al_t)
    t1_arr = np.array(al_t1)
    t2_arr = np.array(al_t2)
    m1 = ~np.isnan(t1_arr)
    m2 = ~np.isnan(t2_arr)
    ax.plot(t_arr[m1], t1_arr[m1], color="#059669", lw=1.25, alpha=0.85, marker="o", ms=2.0, label="Pair t1 (D0) instantaneous")
    ax.plot(t_arr[m2], t2_arr[m2], color="#2563eb", lw=1.25, alpha=0.75, marker="s", ms=1.8, label="Pair t2 (D1) instantaneous")
    ax.axhline(2.616, color="#f59e0b", lw=1.6, ls="--", label="V2 HiSparse Reference (2.616)")
    ax.axhline(2.475, color="#0f172a", lw=1.3, ls=":", label="UKV TP4 SJF-Fix Full Aggregate (2.475)")
    ax.set_title("(b) Instantaneous DSpark (k=3) Accept Length Over 30+ Min (8/8 P Active)")
    ax.set_xlabel("Profiling Elapsed Time (min)")
    ax.set_ylabel("Tokens / Verify Step (1 + accepted / drafts)")
    ax.set_xlim(0, 36)
    ax.set_ylim(1.0, 3.7)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    ax.text(
        0.02,
        0.90,
        "408/408 requests completed, 0 errors, 0 stuck credits | Full accept_len = 2.475",
        transform=ax.transAxes,
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
    )

    # --- Panel (c): TTFT Decomposition (Prefill Leg vs P->D Handoff Gap) ---
    ax = axes[1, 0]
    pcts = [10, 25, 50, 75, 90, 95]
    p_vals = np.percentile(p_legs, pcts)
    g_vals = np.percentile(gaps, pcts)
    x = np.arange(len(pcts))
    w = 0.56
    ax.bar(x, p_vals, width=w, color="#0ea5e9", edgecolor="#0369a1", lw=0.7, label="Prefill Leg (Queue + Compute + L3 Load)")
    ax.bar(x, g_vals, width=w, bottom=p_vals, color="#10b981", edgecolor="#047857", lw=0.7, label="UKV P->D Handoff Gap (NIXL + IPC)")

    for i, (pv, gv) in enumerate(zip(p_vals, g_vals)):
        tot = pv + gv
        ax.text(i, tot + 2.5, f"{tot:.1f}s\n(gap {gv:.2f}s)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f172a")

    ax.set_xticks(x)
    ax.set_xticklabels([f"P{p}" for p in pcts])
    ax.set_ylabel("Latency (seconds)")
    ax.set_ylim(0, max(p_vals + g_vals) * 1.18)
    ax.set_title("(c) Gate 4 v2 TTFT Decomposition (n=408): P90 Dropped 119.9s → 95.9s")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=8.2, framealpha=0.92)
    ax.text(
        0.02,
        0.67,
        f"Median p_leg = {statistics.median(p_legs):.2f}s (94.2%)\n"
        f"Median gap   = {statistics.median(gaps):.2f}s (5.8%)\n"
        f"P90 p_leg    = {np.percentile(p_legs, 90):.2f}s | P90 gap = {np.percentile(gaps, 90):.2f}s",
        transform=ax.transAxes,
        fontsize=8.1,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#94a3b8", alpha=0.95),
    )

    # --- Panel (d): Full-Window [0, 1800)s Joint SLA Goodput & Attainment Heatmap ---
    ax = axes[1, 1]
    full = comp["full_0_1800"]
    tier_order = [
        ("strict_20ms_10s", "Strict 20ms ∧ 10s"),
        ("standard_25ms_15s", "Std 25ms ∧ 15s"),
        ("inferencex_28p6ms_15s", "InfX 28.6ms ∧ 15s"),
        ("relaxed_28p6ms_30s", "Relx 28.6ms ∧ 30s"),
        ("longctx_28p6ms_60s", "LC 28.6ms ∧ 60s"),
        ("longctx_33p3ms_30s", "LC 33.3ms ∧ 30s"),
        ("longctx_33p3ms_60s", "LC 33.3ms ∧ 60s"),
        ("longctx_40ms_60s", "LC 40ms ∧ 60s"),
        ("longctx_45ms_60s", "LC 45ms ∧ 60s"),
        ("longctx_50ms_120s", "LC 50ms ∧ 120s"),
    ]
    sys_order = [
        ("base_dp8", "V2 Base\nDP8"),
        ("base_dp8_ukv_v1", "V1-UKV Base\n(Pre-CG)"),
        ("hisparse_dp8", "V2 HiSparse\nDP8"),
        ("ukv_tp4", "V1-UKV TP4\n(SJF-Fix)"),
    ]
    mat = np.zeros((len(tier_order), len(sys_order)))
    annot = [["" for _ in sys_order] for _ in tier_order]
    for r_idx, (tk, _) in enumerate(tier_order):
        for c_idx, (sk, _) in enumerate(sys_order):
            tv = full[sk]["joint_sla"][tk]
            pct = tv["joint_attainment_pct"]
            gp = tv["joint_goodput_tok_s"]
            mat[r_idx, c_idx] = pct
            annot[r_idx][c_idx] = f"{pct:.1f}%\n({gp:.0f} t/s)" if gp is not None else f"{pct:.1f}%\n(N/A)"

    im = ax.imshow(mat, cmap="YlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(sys_order)))
    ax.set_xticklabels([x[1] for x in sys_order], fontsize=8.5, fontweight="bold")
    ax.set_yticks(range(len(tier_order)))
    ax.set_yticklabels([x[1] for x in tier_order], fontsize=8.2)
    for r_idx in range(len(tier_order)):
        for c_idx in range(len(sys_order)):
            val = mat[r_idx, c_idx]
            txt_color = "white" if val >= 68 else "#0f172a"
            ax.text(
                c_idx,
                r_idx,
                annot[r_idx][c_idx],
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold" if c_idx == 3 else "normal",
                color=txt_color,
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
    cbar.set_label("Joint SLA Attainment (%)", fontsize=8.5)
    ax.set_title("(d) Full-Window [0, 1800)s Joint SLA Attainment & Goodput (UKV #1 on LC)")

    plt.tight_layout(rect=[0, 0.01, 1, 0.965])
    out = FIG_DIR / "fig3_ukv_dspark_runtime_and_sla_heatmap.png"
    plt.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved:", out)


def make_fig4_engineering_gates_and_profiler():
    """4-panel Gate 0-4 alignment, SJF-Fix before/after breakthrough, FSG 99.96%, Profiler."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=220)
    fig.suptitle(
        "Mistral-Large-4 NVFP4 UKV + DSpark (k=3) | Gate 0–4 Verification & Root-Cause Fixes Impact",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )

    # --- Panel (a): Producer SJF Livelock Fix Before vs After vs HiSparse DP8 ---
    ax = axes[0, 0]
    metrics = [
        "Full [0,1800)s\nRaw Gen (t/s)",
        "Steady [900,1800)s\nRaw Gen (t/s)",
        "Full Completed\nRequests",
        "Full LongCtx\n28.6ms∧60s (t/s)",
        "Full LongCtx\n50ms∧120s (t/s)",
    ]
    v_before = [235.9, 214.1, 249, 164.8, 205.7]
    v_hisparse = [272.0, 418.4, 274, 202.3, 220.3]
    v_after = [373.4, 339.4, 408, 273.4, 335.4]
    a_before = [None, None, None, 68.7, 90.4]
    a_hisparse = [None, None, None, 77.0, 86.5]
    a_after = [None, None, None, 75.5, 92.2]

    x = np.arange(len(metrics))
    w = 0.26
    b1 = ax.bar(x - w, v_before, width=w, color="#94a3b8", edgecolor="#475569", lw=0.7, label="UKV TP4 Before SJF-Fix (4/8 P hung, 17 stuck)")
    b2 = ax.bar(x, v_hisparse, width=w, color="#f59e0b", edgecolor="#b45309", lw=0.7, label="V2 HiSparse DP8 (HBM + 64G Host)")
    b3 = ax.bar(x + w, v_after, width=w, color="#059669", edgecolor="#064e3b", lw=0.8, label="UKV TP4 After SJF-Fix (8/8 P active, 0 stuck)")

    for bars_g, atts_g, col in (
        (b1, a_before, "#475569"),
        (b2, a_hisparse, "#92400e"),
        (b3, a_after, "#065f46"),
    ):
        for b, att in zip(bars_g, atts_g):
            v = b.get_height()
            lbl = f"{v:.0f}\n({att:.0f}%)" if att is not None else f"{v:.0f}"
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 5,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.0 if att is not None else 7.6,
                fontweight="bold",
                color=col,
                linespacing=0.95,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=7.8)
    ax.set_ylabel("Throughput (tok/s) / Completed Requests")
    ax.set_ylim(0, 485)
    ax.set_title("(a) Impact of Producer SJF Livelock Fix: +58.3% Full Gen & +37.3% vs HiSparse")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.94)

    # --- Panel (b): Gate 4 v2 Monolithic FullStepUKVGraph (next_n=4) Hit Rate ---
    ax = axes[0, 1]
    stages = ["pair_t1\nDecode PP0", "pair_t1\nDecode PP1", "pair_t2\nDecode PP0", "pair_t2\nDecode PP1"]
    hits = [342424, 342428, 337696, 337704]
    totals = [342552, 342556, 337824, 337832]
    rates = [h / t * 100.0 for h, t in zip(hits, totals)]
    misses = [t - h for h, t in zip(hits, totals)]
    x = np.arange(len(stages))
    bars = ax.bar(x, rates, width=0.52, color="#059669", edgecolor="#064e3b", lw=0.8)
    for b, r, h, m in zip(bars, rates, hits, misses):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            r + 0.03,
            f"{r:.2f}%\n({h:,} / {m} eager)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#065f46",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=8.8)
    ax.set_ylabel("Monolithic Graph Hit Rate (%)")
    ax.set_ylim(98.5, 100.38)
    ax.axhline(99.0, color="#94a3b8", ls="--", lw=1.0, label="Target Threshold (99.0%)")
    ax.set_title("(b) Gate 4 v2 FullStepUKVGraph (next_n=4): 1.36M Steps @ 99.96% Hit")
    ax.grid(True, axis="y")
    ax.legend(loc="lower right", fontsize=8.2)

    # --- Panel (c): Gate 0->4 accept_len alignment & IPC bug fix ---
    ax = axes[1, 0]
    labels = [
        "V2 Ref\n(PP1×TP8)",
        "Gate 0\n(PP1×TP8)",
        "Gate 1\n(PP2×TP4)",
        "Gate 2\n(DP8 Parity)",
        "Gate 3\nIPC Bug\n(Before)",
        "Gate 3\nIPC Fixed\n(1P1D)",
        "Gate 3\n512K NIAH\n(3/3 PASS)",
        "Gate 4 v2\n2P2D AgentX\n(408 reqs)",
    ]
    vals = [2.747, 2.713, 2.727, 2.280, 1.000, 2.865, 3.017, 2.475]
    bar_colors = ["#64748b", "#0ea5e9", "#0284c7", "#6366f1", "#dc2626", "#10b981", "#059669", "#047857"]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, width=0.62, color=bar_colors, edgecolor="#1e293b", lw=0.7)
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + 0.06,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color="#dc2626" if v == 1.0 else "#0f172a",
        )
    ax.annotate(
        "IPC scratch-slot race\n(FP8->BF16 NaN)\nFixed in pull_worker.py",
        xy=(4.0, 1.22),
        xytext=(3.28, 1.82),
        fontsize=7.5,
        fontweight="bold",
        color="#991b1b",
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fef2f2", edgecolor="#fca5a5"),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Mean Accept Length (tokens / step)")
    ax.set_ylim(0, 3.65)
    ax.set_title("(c) Gate 0–4 v2 DSpark (k=3) Accept-Length Alignment & IPC Bug Fix")
    ax.grid(True, axis="y")

    # --- Panel (d): Gate 3 Decode torch.profiler Kernel Breakdown ---
    ax = axes[1, 1]
    cats = ["Target MoE + Linear\n+ SparseMLA + UKV", "NCCL PP2\nSendRecv", "DSpark 3-Layer\nTritonMLA Attn"]
    pp0_pct = [95.75, 4.25, 0.00]
    pp1_pct = [92.18, 7.31, 0.51]
    y = np.arange(len(cats))
    h = 0.34
    b0 = ax.barh(y + h / 2, pp0_pct, height=h, color="#0ea5e9", edgecolor="#0369a1", label="Decode PP0 (Layers 0–34)")
    b1 = ax.barh(y - h / 2, pp1_pct, height=h, color="#059669", edgecolor="#065f46", label="Decode PP1 (Layers 35–71 + DSpark)")
    for bars_grp in (b0, b1):
        for b in bars_grp:
            w_val = b.get_width()
            ax.text(w_val + 1.0, b.get_y() + b.get_height() / 2, f"{w_val:.2f}%", va="center", fontsize=8.2, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(cats, fontsize=8.6)
    ax.set_xlabel("Share of Decode GPU Active Kernel Time (%)")
    ax.set_xlim(0, 110)
    ax.invert_yaxis()
    ax.set_title("(d) Gate 3 1P1D Decode torch.profiler Overhead Breakdown")
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=8.2)
    ax.annotate(
        "DSpark _fwd_grouped_kernel_stage1:\n66.6 us / layer (0.51% total GPU time)\nCaptured in dedicated FULL CUDA Graph",
        xy=(2.0, 1.85),
        xytext=(30.0, 1.85),
        fontsize=8.0,
        va="center",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#ecfdf5", edgecolor="#6ee7b7"),
    )

    plt.tight_layout(rect=[0, 0.01, 1, 0.965])
    out = FIG_DIR / "fig4_engineering_gates_and_profiler.png"
    plt.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved:", out)


def b64_img(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_html_report(comp: dict):
    """Build a self-contained single-file HTML visual report with embedded PNGs."""
    st = comp["steady_900_1800"]
    fl = comp["full_0_1800"]
    u_st, h_st = st["ukv_tp4"], st["hisparse_dp8"]
    u_fl, h_fl = fl["ukv_tp4"], fl["hisparse_dp8"]

    tier_labels = [
        ("strict_20ms_10s", "Strict (20ms ∧ 10s)"),
        ("standard_25ms_15s", "Standard (25ms ∧ 15s)"),
        ("inferencex_28p6ms_15s", "InferenceX (28.6ms ∧ 15s)"),
        ("relaxed_28p6ms_30s", "Relaxed (28.6ms ∧ 30s)"),
        ("longctx_28p6ms_60s", "LongCtx (28.6ms ∧ 60s)"),
        ("longctx_33p3ms_15s", "LongCtx (33.3ms ∧ 15s)"),
        ("longctx_33p3ms_30s", "LongCtx (33.3ms ∧ 30s)"),
        ("longctx_33p3ms_60s", "LongCtx (33.3ms ∧ 60s)"),
        ("longctx_35ms_30s", "LongCtx (35ms ∧ 30s)"),
        ("longctx_35ms_60s", "LongCtx (35ms ∧ 60s)"),
        ("longctx_40ms_30s", "LongCtx (40ms ∧ 30s)"),
        ("longctx_40ms_60s", "LongCtx (40ms ∧ 60s)"),
        ("longctx_45ms_60s", "LongCtx-22t/s (45ms ∧ 60s)"),
        ("longctx_50ms_120s", "LongCtx (50ms ∧ 120s)"),
    ]

    def make_tier_rows(win_dict):
        rows_html = []
        for tk, tlabel in tier_labels:
            cells = []
            for sk in ("base_dp8", "base_dp8_ukv_v1", "hisparse_dp8", "ukv_tp4"):
                tv = win_dict[sk]["joint_sla"][tk]
                gp = f"{tv['joint_goodput_tok_s']:.1f}" if tv["joint_goodput_tok_s"] is not None else "—"
                cls = ' class="highlight-col"' if sk == "ukv_tp4" else ""
                cells.append(f"<td{cls}>{tv['joint_attainment_pct']:.1f}% <span class='sub'>({gp} t/s)</span></td>")
            rows_html.append(f"<tr><td><strong>{tlabel}</strong></td>{''.join(cells)}</tr>")
        return "".join(rows_html)

    f1 = b64_img(FIG_DIR / "fig1_4line_steady900_overview.png")
    f2 = b64_img(FIG_DIR / "fig2_4line_full1800_overview.png")
    f3 = b64_img(FIG_DIR / "fig3_ukv_dspark_runtime_and_sla_heatmap.png")
    f4 = b64_img(FIG_DIR / "fig4_engineering_gates_and_profiler.png")

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Mistral-Large-4-1T-A52B-NVFP4 UKV TP4 + DSpark (k=3) + SJF-Fix 验收与四线性能对比报告</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569;
    --border: #e2e8f0; --primary: #059669; --primary-soft: #ecfdf5;
    --blue: #2563eb; --amber: #d97706;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0; background: var(--bg); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Noto Sans CJK SC", sans-serif;
    line-height: 1.65;
  }}
  .wrap {{ max-width: 1280px; margin: 0 auto; padding: 28px 24px 64px; }}
  header.hero {{
    background: linear-gradient(135deg, #064e3b 0%, #0f172a 100%);
    color: #fff; border-radius: 16px; padding: 32px 36px; margin-bottom: 24px;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.14);
  }}
  header.hero h1 {{ margin: 0 0 8px; font-size: 25px; font-weight: 700; }}
  header.hero .meta {{ color: #cbd5e1; font-size: 13.5px; display: flex; flex-wrap: wrap; gap: 16px; margin-top: 10px; }}
  .badge {{
    display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: rgba(16, 185, 129, 0.22); color: #6ee7b7; border: 1px solid rgba(110, 231, 183, 0.4);
  }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 24px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; box-shadow: 0 1px 4px rgba(15,23,42,0.04); }}
  .kpi .lbl {{ font-size: 12px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }}
  .kpi .val {{ font-size: 27px; font-weight: 800; color: var(--primary); margin: 4px 0 2px; }}
  .kpi .val.blue {{ color: var(--blue); }}
  .kpi .val.amber {{ color: var(--amber); }}
  .kpi .desc {{ font-size: 12.4px; color: var(--muted); }}
  section.card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 24px 28px; margin-bottom: 22px; box-shadow: 0 1px 5px rgba(15,23,42,0.04); }}
  h2 {{ margin: 0 0 14px; font-size: 19px; color: #0f172a; padding-bottom: 8px; border-bottom: 2px solid #e2e8f0; }}
  h3 {{ margin: 18px 0 8px; font-size: 15.5px; color: #1e293b; }}
  p, li {{ font-size: 14.2px; color: #1e293b; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0 6px; font-size: 13px; }}
  th, td {{ border: 1px solid var(--border); padding: 8px 10px; text-align: center; }}
  th {{ background: #f1f5f9; font-weight: 700; color: #0f172a; }}
  td:first-child, th:first-child {{ text-align: left; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .highlight-col {{ background: var(--primary-soft) !important; font-weight: 600; color: #065f46; }}
  .sub {{ color: var(--muted); font-size: 11.6px; font-weight: 400; }}
  .fig-box {{ margin: 16px 0; text-align: center; }}
  .fig-box img {{ width: 100%; max-width: 1200px; border-radius: 10px; border: 1px solid var(--border); }}
  .fig-cap {{ font-size: 12.8px; color: var(--muted); margin-top: 6px; }}
  .callout {{ background: #f0fdf4; border-left: 4px solid #10b981; padding: 12px 16px; border-radius: 6px; margin: 12px 0; }}
  .callout.blue {{ background: #eff6ff; border-left-color: #2563eb; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12.8px; font-family: "JetBrains Mono", Menlo, Consolas, monospace; }}
  .pill-pass {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: #dcfce7; color: #166534; font-weight: 700; font-size: 11.5px; }}
  footer {{ text-align: center; color: var(--muted); font-size: 12.5px; margin-top: 28px; }}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <span class="badge">GATE 0–4 v2 ALL PASSED · 408/408 REQS · 0 CANCELLED · 0 ERRORS · 32×H20-3e (2P2D)</span>
    <h1>Mistral-Large-4-1T-A52B-NVFP4 · UKV TP4 + DSpark (k=3) + SJF-Fix 移植验收与四线性能对比报告</h1>
    <div class="meta">
      <span>日期：2026-11-30</span>
      <span>配置：786K (49,152 页, CSA=16, FSG next_n=4)</span>
      <span>负载：AgentX ISL~512K (P=32, 1800s+600s)</span>
      <span>SJF 活锁修复后全窗吞吐：373.4 tok/s (+37.3% vs HiSparse)</span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="lbl">全窗输出吞吐（全场第一）</div>
      <div class="val">373.4 tok/s</div>
      <div class="desc">较 HiSparse DP8 (272.0) <strong>+37.3%</strong> · 较 Base DP8 (168.7) <strong>+121.3%</strong></div>
    </div>
    <div class="kpi">
      <div class="lbl">全窗完成请求数（全场第一）</div>
      <div class="val">408 reqs</div>
      <div class="desc">0 错误 / 0 取消 / 0 抢占 · 较 HiSparse (274) <strong>+48.9%</strong></div>
    </div>
    <div class="kpi">
      <div class="lbl">稳态 ITL P50 / P90（全场最快）</div>
      <div class="val">{u_st['itl_ms']['p50']:.2f} / {u_st['itl_ms']['p90']:.2f} ms</div>
      <div class="desc">60.3 tok/s/user · ITL≤20ms 达标 <strong>85.2%</strong>（HiSparse 27.4% 的 3.11×）</div>
    </div>
    <div class="kpi">
      <div class="lbl">全窗 TTFT P90（零雪崩）</div>
      <div class="val blue">{u_fl['ttft_ms']['p90']/1000:.1f} s</div>
      <div class="desc">较 HiSparse (666.6s) 低 <strong>6.95×</strong> · 稳态 Mean 37.1s 全场最低</div>
    </div>
    <div class="kpi">
      <div class="lbl">单体全步图命中率 (next_n=4)</div>
      <div class="val amber">99.96%</div>
      <div class="desc">4 个 Decode 阶段共 1,360,252 / 1,360,764 步命中 · Gap P50 = 1.55 s</div>
    </div>
  </div>

  <section class="card">
    <h2>1. 宏观原理与仓库映射（Architecture &amp; Key Fixes）</h2>
    <p><strong>核心机制</strong>：原生 <code>DSpark (k=3)</code> 通过“多层隐状态滑窗上下文注入 → 非因果 3-token 块单次前向 → 轻量 3 步循环马尔可夫偏置头”在单步内产出高接受率草稿。与 UnifiedKV 融合时，我们在目标侧将 <code>FullStepUKVGraph</code> 扩展至 <code>next_n=4</code>（49,152 页 SM90 核，99.96% 命中），在草稿侧捕获独立请求级 FULL CUDA Graph（占比仅 0.51%），在 NIXL 交接侧对 3 层草稿启用 <code>"window"</code> 裁剪（~4 MB/req，中位交接 1.55 s）。</p>
    <div class="callout blue">
      <strong>两大生产级并发/调度根因缺陷定位与彻底修复</strong>：
      <ol style="margin:6px 0 0 18px;">
        <li><strong>WP-O2b CUDA IPC 多桶槽位复用竞态（<code>pull_worker.py</code>）</strong>：修复 <code>_try_ipc_warm_pull()</code> 同批 3 个字节桶复用同一 scratch 槽位导致 CSA FP8 覆盖 DSpark BF16 引发 softmax NaN 的问题，接受长度从 <code>1.000</code> 恢复至 <code>2.48–3.02</code>。</li>
        <li><strong>Producer SJF 双资源优先级反转活锁（<code>scheduler.py</code>）</strong>：修复 <code>_prepare_producer_sjf()</code> 将未分配 GPU 显存的 L3 命中请求计入 <code>promoted_need</code> 使 <code>reserve == token_budget</code> 饿死 <code>self.running</code>、导致 4/8 Prefill 节点卡死并劫持 17/32 并发通道的问题，并增加 <code>_sjf_last_step_stalled</code> 1 步无条件回退不变量。修复后 8/8 Prefill 全活、取消请求 <code>17 → 0</code>、全窗请求数 <code>249 → 408</code>（<strong>+63.9%</strong>）、全窗吞吐 <code>235.9 → 373.4 tok/s</code>（<strong>+58.3%</strong>）、稳态吞吐 <code>214.1 → 339.4 tok/s</code>（<strong>+58.6%</strong>）。</li>
      </ol>
    </div>
  </section>

  <section class="card">
    <h2>2. 四线对比全景可视化（Steady [900, 1800)s &amp; Full [0, 1800)s）</h2>
    <div class="fig-box">
      <img src="data:image/png;base64,{f2}" alt="Full Window 4-Line Overview (SJF-Fix)" />
      <div class="fig-cap">图 1：全窗口 [0, 1800)s 四线综合对比 —— V1-UKV TP4 (SJF-Fix) 在 Raw Gen (373.4 t/s, +37.3%)、Relaxed/LongCtx 全档位 Goodput (+23%~+52%)、ITL CDF 及 TTFT 尾延迟 (P90 95.9s vs 666.6s) 全面领先 V2 HiSparse DP8。</div>
    </div>
    <div class="fig-box">
      <img src="data:image/png;base64,{f1}" alt="Steady Window 4-Line Overview (SJF-Fix)" />
      <div class="fig-cap">图 2：稳态窗口 [900, 1800)s 四线综合对比 —— V1-UKV TP4 完成最多请求（203 vs 186）、最低 TTFT Mean（37.1s vs 45.0s）、最快 ITL（P50 16.6ms vs 22.9ms，ITL≤20ms 85.2% vs 27.4%），Strict 20ms∧10s Goodput 达 14.8 t/s（全场第一）。</div>
    </div>
  </section>

  <section class="card">
    <h2>3. 核心指标与全部 14 档 Joint SLA 对比表</h2>
    <table>
      <thead>
        <tr>
          <th>核心指标（32 卡 2P2D, P=32, ISL~512K）</th>
          <th>V2 Base DP8 (集群 3)</th>
          <th>V1-UKV Base DP8 (Pre-CG)</th>
          <th>V2 HiSparse DP8 (集群 2)</th>
          <th class="highlight-col">V1-UKV TP4 (SJF-Fix)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td><strong>全窗完成请求 / 取消 / 错误</strong></td><td>149 / 2 / 0</td><td>257 / — / 0</td><td>274 / 0 / 0</td><td class="highlight-col"><strong>408 / 0 / 0 (+48.9%)</strong></td></tr>
        <tr><td><strong>全窗 Raw Window Gen / AIPerf (tok/s)</strong></td><td>168.7 / 139.3</td><td>— / 288.0</td><td>272.0 / 228.4</td><td class="highlight-col"><strong>373.4 / 298.0 (+37.3%)</strong></td></tr>
        <tr><td><strong>全窗 TTFT Mean / P50 / P90 / P95 (s)</strong></td><td>322.0 / 45.5 / 1165.0 / 1226.2</td><td>90.2 / 26.9 / 311.8 / 468.9</td><td>144.0 / 23.6 / 666.6 / 1047.2</td><td class="highlight-col"><strong>66.4</strong> / 26.5 / <strong>95.9 / 158.2</strong></td></tr>
        <tr><td><strong>全窗 ITL P50 / P90 (ms) · E2E Mean (s)</strong></td><td>18.1 / 25.7 · 381.5s</td><td>26.8 / 57.8 · 143.5s</td><td>21.3 / 27.0 · 182.2s</td><td class="highlight-col"><strong>17.0 / 23.1 · 95.1s</strong></td></tr>
        <tr><td><strong>稳态 [900,1800)s 请求数 / OSL Mean</strong></td><td>83 / 1,952</td><td>257 / 1,992 (全窗)</td><td>186 / 1,973</td><td class="highlight-col"><strong>203 (+9.1%)</strong> / 1,451</td></tr>
        <tr><td><strong>稳态 Raw Window Gen (tok/s)</strong></td><td>253.7</td><td>—</td><td><strong>418.4</strong> (OSL 高 36%)</td><td class="highlight-col">339.4 (vs 修复前 +58.6%)</td></tr>
        <tr><td><strong>稳态 TTFT Mean / P50 / P90 (s)</strong></td><td>82.7 / 29.2 / 147.4</td><td>90.2 / 26.9 / 311.8</td><td>45.0 / <strong>18.7 / 49.5</strong></td><td class="highlight-col"><strong>37.1</strong> / 22.1 / 54.8</td></tr>
        <tr><td><strong>稳态 ITL P50 / P90 (ms) · ≤20ms / ≤25ms</strong></td><td>18.7 / 73.5 · 65.1% / 88.0%</td><td>26.8 / 57.8 · 2.0% / 25.3%</td><td>22.9 / 27.7 · 27.4% / 69.4%</td><td class="highlight-col"><strong>16.6 / 22.3 · 85.2% / 95.6%</strong></td></tr>
        <tr><td><strong>全窗 / 稳态 Standard (25ms ∧ 15s) Goodput</strong></td><td>26.9 / 30.0 t/s</td><td>— (9.3%)</td><td><strong>53.5 / 78.3 t/s</strong></td><td class="highlight-col"><strong>35.1 / 51.6 t/s</strong> (60 / 42 pass)</td></tr>
        <tr><td><strong>Warmup 耗时 (35 reqs) · DSpark accept_len</strong></td><td>3,483 s · 2.627</td><td>4,322 s · 2.377</td><td>3,122 s · 2.599</td><td class="highlight-col"><strong>2,797 s</strong> · 2.475</td></tr>
      </tbody>
    </table>

    <h3>全窗口 [0, 1800)s · 14 档 Joint SLA 达标率与 Goodput 明细</h3>
    <table>
      <thead>
        <tr>
          <th>SLA 档位 (ITL ∧ TTFT)</th>
          <th>V2 Base DP8</th>
          <th>V1-UKV Base DP8 (Pre-CG)</th>
          <th>V2 HiSparse DP8</th>
          <th class="highlight-col">V1-UKV TP4 (SJF-Fix)</th>
        </tr>
      </thead>
      <tbody>{make_tier_rows(fl)}</tbody>
    </table>

    <h3>稳态窗口 [900, 1800)s · 14 档 Joint SLA 达标率与 Goodput 明细</h3>
    <table>
      <thead>
        <tr>
          <th>SLA 档位 (ITL ∧ TTFT)</th>
          <th>V2 Base DP8</th>
          <th>V1-UKV Base DP8 (Pre-CG)</th>
          <th>V2 HiSparse DP8</th>
          <th class="highlight-col">V1-UKV TP4 (SJF-Fix)</th>
        </tr>
      </thead>
      <tbody>{make_tier_rows(st)}</tbody>
    </table>
  </section>

  <section class="card">
    <h2>4. 运行时遥测剖析与 SJF-Fix 前后收益对比</h2>
    <div class="fig-box">
      <img src="data:image/png;base64,{f3}" alt="Gate 4 v2 Runtime Telemetry and SLA Matrix" />
      <div class="fig-cap">图 3：Gate 4 v2 (SJF-Fix) 30 分钟实时吞吐（峰值 722 tok/s）、accept_len 稳定性、408 请求 TTFT 拆解（Gap P50=1.55s）与全窗 14 档 SLA 矩阵。</div>
    </div>
    <div class="fig-box">
      <img src="data:image/png;base64,{f4}" alt="Gate 0-4 v2 Verification and SJF-Fix Impact" />
      <div class="fig-cap">图 4：SJF 活锁修复前后及对比 HiSparse 的全维度跃升、136 万步 FullStepUKVGraph 99.96% 命中率、Gate 0–4 accept_len 对齐与 Gate 3 Profiler 算子占比。</div>
    </div>
    <div class="callout">
      <strong>稳态窗口 [900, 1800)s 的细微差异解释（为何请求数更多 203 vs 186，而窗口 tok/s 为 339 vs 418？）</strong>：
      由于 <code>V1-UKV TP4 (SJF-Fix)</code> 在前 15 分钟零拥塞地推进了 <code>205</code> 条请求（同期 <code>HiSparse</code> 因前 15 分钟 550s–1987s TTFT 积压仅完成 <code>88</code> 条），到第 15 分钟时我方已推进至 32 条 AgentX 轨迹的后半程——该区间单轮平均输出长度 <code>OSL = 1,451</code> 较 <code>HiSparse</code> 仍处前半程的 <code>OSL = 1,973</code> 短 <code>26.5%</code>（<code>203 × 1451 / 900 = 327.3</code> vs <code>186 × 1973 / 900 = 407.7</code>），且更快完成单轮使多轮客户端 think time 占比略升（<code>client_inflight</code> 17.1 vs 21.8）。在同起点完整 30 分钟全窗口对比中，<code>V1-UKV TP4 (SJF-Fix)</code> 以 <strong>408 请求 (+48.9%)、373.4 tok/s (+37.3%)、66.4s 平均 TTFT (-53.9%)、17.0ms ITL (-20.5%)</strong> 全面胜出。
    </div>
  </section>

  <footer>
    Generated from verified Gate 0–4 v2 (SJF-Fix) artifacts &amp; comparison_4line_dspark3_isl512k_sjffix.json · 2026-11-30
  </footer>
</div>
</body>
</html>
"""
    out_html = REPO_DIR / "REPORT_mistral4_nvfp4_ukv_dspark3_isl512k_20261130.html"
    out_html.write_text(html, encoding="utf-8")
    print("Saved:", out_html, f"({out_html.stat().st_size / 1024:.1f} KB)")


def main():
    comp = json.loads(COMP_JSON.read_text())
    copy_base_overview_figs()
    make_fig3_runtime_and_sla_heatmap(comp)
    make_fig4_engineering_gates_and_profiler()
    build_html_report(comp)


if __name__ == "__main__":
    main()
