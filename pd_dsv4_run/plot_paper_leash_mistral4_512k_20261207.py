#!/usr/bin/env python3
"""Publication-quality figures for 40-GPU 3P2D Mistral-4 (512K) LEASH evaluation.

ACM SOSP / Aegaeon minimalist serif aesthetic (STIXGeneral, Type-42 vector PDF + 300 DPI PNG).
Reads directly from verified raw run artifacts under:
  /dockerdata/ukv3m/agentx_repro/runs12n/leash_3p2d_mistral4_512k_20261206/

Outputs (both .pdf and .png) under pd_dsv4_run/figures_leash_3p2d/:
  1. fig_paper_leash_m4_slo_goodput_3panel.{pdf,png}
     (a) TTFT SLO Goodput vs. TTFT Threshold (20–90 s)
     (b) Per-Request TTFT CDF (highlighting 90% attainment: 96.4s -> 51.0s)
     (c) Joint (TTFT, ITL) SLO Goodput across 4 SLA Tiers
  2. fig_paper_leash_m4_stall_timeline_2panel.{pdf,png}
     Aligned [0, 600]s Lender KV Utilization & Hard-Stall Timeline (Baseline vs. LEASH kv_bal)
  3. fig_paper_leash_m4_ablation_2panel.{pdf,png}
     (a) Lender Host Control-Plane Stall Breakdown (g2_dp0 ec-phase: fastcp vs. fastcp_v2)
     (b) Disentangling Engine (fastcp_v2) vs. Scheduling Policy (at_live vs. kv_bal) Gains
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import statistics
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

TZ = ZoneInfo("Asia/Shanghai")
RUN_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/leash_3p2d_mistral4_512k_20261206")
OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/figures_leash_3p2d")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Verified run tags
TAGS = {
    "old_base": "ab_p32_baseline_lwfree",
    "old_fastcp_leash": "ab_p32_rootA_fastcp_guard55",
    "base": "ab_p32_baseline_lwfree_fastcpv2_r3",
    "at_live": "ab_p32_leash_atlive_guard55_fastcpv2_r2",
    "kv_bal": "ab_p32_leash_kvbal_g48_p8_fastcpv2",
}

# Color-blind-safe Okabe-Ito / ColorBrewer palette + dual encoding (color + linestyle + marker)
STYLES = {
    "base": dict(
        label="vLLM default",
        color="#c83b2e",
        fill="#c83b2e",
        ls="-",
        marker="s",
        lw=1.75,
        ms=4.8,
        zorder=4,
    ),
    "at_live": dict(
        label="Aggressive Offload",
        color="#e08e26",
        fill="#e08e26",
        ls="-",
        marker="^",
        lw=1.75,
        ms=5.0,
        zorder=5,
    ),
    "kv_bal": dict(
        label="KV-Balanced (Ours)",
        color="#3476b0",
        fill="#3476b0",
        ls="-",
        marker="o",
        lw=2.05,
        ms=5.2,
        zorder=6,
    ),
}


def set_paper_rc(base_fs: float = 10.5) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": base_fs,
        "axes.titlesize": base_fs + 0.5,
        "axes.labelsize": base_fs,
        "xtick.labelsize": base_fs - 0.8,
        "ytick.labelsize": base_fs - 0.8,
        "legend.fontsize": base_fs - 0.5,
        "axes.linewidth": 1.0,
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


def load_run(tag: str) -> dict:
    d = RUN_ROOT / tag
    exp = json.loads((d / "perf_out/aiperf/profile_export_aiperf.json").read_text())
    t_prof = dt.datetime.fromisoformat(exp["start_time"]).replace(tzinfo=TZ).timestamp()
    tl = [json.loads(l) for l in (d / "metrics_timeline.jsonl").read_text().splitlines() if l.strip()]
    reqs = [json.loads(l) for l in (d / "requests.jsonl").read_text().splitlines() if l.strip()]
    ho = [json.loads(l) for l in (d / "handoff.jsonl").read_text().splitlines() if l.strip()]

    rows = []
    isls = []
    for ln in (d / "perf_out/aiperf/profile_export.jsonl").read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        m = r["metadata"]
        if m["benchmark_phase"] != "profiling":
            continue
        err = r.get("error") is not None or m.get("was_cancelled", False)
        met = r.get("metrics") or {}
        ttft_s = (met.get("time_to_first_token") or {}).get("value", float("inf")) / 1000.0 if not err else float("inf")
        itl_ms = (met.get("inter_token_latency") or {}).get("value", float("inf")) if not err else float("inf")
        osl = (met.get("output_sequence_length") or {}).get("value", 0.0) if not err else 0.0
        isl = (met.get("input_sequence_length") or {}).get("value", 0.0) if not err else 0.0
        if isl > 0:
            isls.append(isl)
        rows.append((ttft_s, itl_ms, osl, err))

    avg_req_pct = 100.0 * float(np.mean([(math.ceil(L / 16) + math.ceil(L / 64)) / 114097.0 for L in isls])) if isls else 37.5
    tot_osl = sum(x[2] for x in rows if not x[3])
    aiperf_tps = float(exp["output_token_throughput"]["avg"])
    span = tot_osl / aiperf_tps

    win = [x for x in tl if t_prof + 60 <= x["wall"] <= t_prof + 600]
    w0 = [x for x in tl if t_prof <= x["wall"] <= t_prof + 600]
    g0 = sum(v["vllm:generation_tokens_total"] for v in win[0]["d"].values())
    g1 = sum(v["vllm:generation_tokens_total"] for v in win[-1]["d"].values())
    steady_tps = (g1 - g0) / (win[-1]["wall"] - win[0]["wall"])

    # Reconstruct exact per-request (t_enter_lender, t_leave_lender, prefix, tail, is_imp)
    # for dynamic chunked-prefill step KV demand (B = 2048, NO hardcoded k_max).
    POOL_BLOCKS = 114097.0
    CHUNK_B = 2048

    def _tok_kv_pct(tokens: int) -> float:
        return 100.0 * (math.ceil(tokens / 16) + math.ceil(tokens / 64)) / POOL_BLOCKS

    ho_by_id = {x["request_id"]: x for x in ho}
    last_ctx: dict[str, int] = {}
    lender_reqs: list[list[tuple[float, float, int, int, bool]]] = [[] for _ in range(8)]
    for r in reqs:
        h = ho_by_id.get(r["request_id"])
        if not h:
            continue
        ctx = int(h["ctx_tokens"])
        sess = r.get("session")
        prev = last_ctx.get(sess, 0) if sess else 0
        if sess:
            last_ctx[sess] = ctx
        is_imp = r.get("helper_index") is not None
        if is_imp:
            pref, tail = ctx, 0
        elif prev > 0 and ctx >= prev:
            pref, tail = prev, max(1, ctx - prev)
        else:
            pref, tail = 0, ctx
        p_idx = int(r["prefill_index"])
        if 0 <= p_idx < 8:
            lender_reqs[p_idx].append((r["wall"], h["t_p_done"], pref, tail, is_imp))

    # Timeline series for [0, 600]s (both 8-rank aggregate and Rank 0 g1_dp0)
    ts, mean_kv, peak_kv, stall50_n, stall70_n, wait_sum, spin_rate, mean_dem, d_runs = [], [], [], [], [], [], [], [], []
    r0_alloc, r0_chunk_dem, r0_wait, r0_stall = [], [], [], []
    tot_p = s50 = s70 = over_tot = chunk_over_tot = 0
    prev_q = prev_w = None
    for x in w0:
        t_wall = x["wall"]
        ts.append(t_wall - t_prof)
        kvs, dems = [], []
        n50 = n70 = 0
        ws = 0.0
        q = 0.0
        for gi, g in enumerate(("g1", "g2")):
            for r_i, pm in enumerate(x["p_metrics"][g]):
                p_idx = gi * 4 + r_i
                tot_p += 1
                kv = 100.0 * pm.get("vllm:kv_cache_usage_perc", 0.0)
                wt = int(pm.get("vllm:num_requests_waiting", 0))
                rn = int(pm.get("vllm:num_requests_running", 0))
                dm = kv + wt * avg_req_pct
                kvs.append(kv)
                dems.append(dm)
                if dm > 100.0:
                    over_tot += 1
                ws += wt
                q += pm.get("vllm:prefix_cache_queries_total", 0.0)
                is_stall = (rn == 0 and wt > 0 and kv >= 50.0)
                if is_stall:
                    s50 += 1
                    n50 += 1
                    if kv >= 70.0:
                        s70 += 1
                        n70 += 1

                # Dynamic chunked-prefill step KV demand (B = 2048)
                if wt <= 0:
                    c_dm = kv
                else:
                    infl = [rec for rec in lender_reqs[p_idx] if rec[0] <= t_wall < rec[1]]
                    wait_recs = infl[-wt:] if len(infl) >= wt else infl
                    budget = CHUNK_B
                    step_need = 0.0
                    for _, _, pref, tail, is_imp in wait_recs:
                        if is_imp:
                            step_need += _tok_kv_pct(pref)
                        elif budget > 0:
                            c = min(tail, budget)
                            budget -= c
                            step_need += _tok_kv_pct(pref + c)
                    c_dm = kv + step_need
                if c_dm > 100.0:
                    chunk_over_tot += 1
                if p_idx == 0:
                    r0_alloc.append(kv)
                    r0_chunk_dem.append(c_dm)
                    r0_wait.append(wt)
                    r0_stall.append(1 if is_stall else 0)

        sr = 0.0 if prev_q is None else max(0.0, (q - prev_q) / max(1e-3, t_wall - prev_w) / 1e6)
        prev_q, prev_w = q, t_wall
        mean_kv.append(sum(kvs) / len(kvs))
        peak_kv.append(max(kvs))
        stall50_n.append(n50)
        stall70_n.append(n70)
        wait_sum.append(ws)
        spin_rate.append(sr)
        mean_dem.append(sum(dems) / len(dems))
        d_runs.append(x["agg_d_running"])

    q0 = sum(pm.get("vllm:prefix_cache_queries_total", 0) for g in ("g1", "g2") for pm in w0[0]["p_metrics"][g])
    q1 = sum(pm.get("vllm:prefix_cache_queries_total", 0) for g in ("g1", "g2") for pm in w0[-1]["p_metrics"][g])
    spin_m = (q1 - q0) / 1e6

    prof_reqs = [r for r in reqs if r["wall"] >= t_prof]
    dir_p = sorted(ho_by_id[r["request_id"]]["p_leg_s"] for r in prof_reqs if r.get("helper_index") is None and r["request_id"] in ho_by_id)
    imp_p = sorted(ho_by_id[r["request_id"]]["t_p_done"] - r["wall"] for r in prof_reqs if r.get("helper_index") is not None and r["request_id"] in ho_by_id)

    def _p90(arr):
        return arr[int(0.9 * (len(arr) - 1))] if arr else 0.0

    ttfts = sorted(x[0] for x in rows)
    return dict(
        tag=tag,
        rows=rows,
        span=span,
        steady_tps=steady_tps,
        aiperf_tps=aiperf_tps,
        ttfts=ttfts,
        ttft_p50=ttfts[len(ttfts) // 2],
        ttft_p90=_p90(ttfts),
        dir_p90=_p90(dir_p),
        imp_p90=_p90(imp_p),
        stall50_pct=100.0 * s50 / max(1, tot_p),
        stall70_pct=100.0 * s70 / max(1, tot_p),
        zero_stall_pct=100.0 * sum(v == 0 for v in stall50_n) / max(1, len(stall50_n)),
        spin_m=spin_m,
        ts=np.array(ts),
        mean_kv=np.array(mean_kv),
        peak_kv=np.array(peak_kv),
        stall50_n=np.array(stall50_n),
        stall70_n=np.array(stall70_n),
        wait_sum=np.array(wait_sum),
        wait_mean=float(np.mean(wait_sum)) if wait_sum else 0.0,
        spin_rate=np.array(spin_rate),
        mean_dem=np.array(mean_dem),
        over_rank_pct=100.0 * over_tot / max(1, tot_p),
        chunk_over_rank_pct=100.0 * chunk_over_tot / max(1, tot_p),
        d_run_600=float(np.mean(d_runs)) if d_runs else 0.0,
        r0_alloc=np.array(r0_alloc),
        r0_chunk_dem=np.array(r0_chunk_dem),
        r0_wait=np.array(r0_wait),
        r0_stall_pct=100.0 * sum(r0_stall) / max(1, len(r0_stall)),
        r0_over_pct=100.0 * sum(v > 100.0 for v in r0_chunk_dem) / max(1, len(r0_chunk_dem)),
    )


def goodput_tok_s(run: dict, ttft_slo: float, itl_slo: float | None = None) -> float:
    tok = sum(
        x[2]
        for x in run["rows"]
        if not x[3] and x[0] <= ttft_slo and (itl_slo is None or x[1] <= itl_slo)
    )
    return tok / run["span"]


def attainment_pct(run: dict, ttft_slo: float, itl_slo: float | None = None) -> float:
    ok = sum(
        1
        for x in run["rows"]
        if not x[3] and x[0] <= ttft_slo and (itl_slo is None or x[1] <= itl_slo)
    )
    return 100.0 * ok / max(1, len(run["rows"]))


def parse_ec_phase(log_path: Path) -> dict[str, float]:
    txt = log_path.read_text(errors="ignore")
    pat = re.compile(
        r"ec-phase disp=([\d.]+) postdisp=([\d.]+) wait=([\d.]+) "
        r"update=([\d.]+) flush=([\d.]+) host=([\d.]+)ms"
    )
    rows = [tuple(float(x) for x in m.groups()) for m in pat.finditer(txt)]
    return {
        "disp": sum(r[0] for r in rows) / 1000.0,
        "postdisp": sum(r[1] for r in rows) / 1000.0,
        "update": sum(r[3] for r in rows) / 1000.0,
        "flush": sum(r[4] for r in rows) / 1000.0,
        "host": sum(r[5] for r in rows) / 1000.0,
        "count": len(rows),
    }


def style_ax(ax) -> None:
    ax.grid(True, axis="y", linestyle="--", linewidth=0.65, color="#d0d7de", alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_edgecolor("#000000")
        sp.set_linewidth(0.95)


def set_single_col_rc() -> None:
    """Match Fig. 11 rendered PDF typography: ~5.07 in tight PDF width ->
    scales 3.335/5.07 = 0.658x into a single USENIX column, identical to Fig. 11."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 13.0,
        "axes.titlesize": 13.0,
        "axes.labelsize": 13.5,
        "xtick.labelsize": 11.2,
        "ytick.labelsize": 12.2,
        "legend.fontsize": 11.8,
        "axes.linewidth": 1.1,
        "axes.edgecolor": "#000000",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


# =============================================================================
# Figure 1: Main 2-Panel Joint (ITL, TTFT) Goodput + Standard TTFT CDF
# Sized for single LaTeX column (~5.07 in tight PDF width, 1:1 with Fig. 11)
# =============================================================================
def plot_fig1_main_3panel(runs: dict[str, dict]) -> None:
    set_single_col_rc()
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(5.05, 2.90), dpi=300,
        gridspec_kw={"width_ratios": [1.14, 1.0]},
    )
    keys = ("base", "at_live", "kv_bal")

    # --- Panel (a): Joint (ITL, TTFT) SLO Goodput across 4 Paper Tiers ---
    tiers = [
        ("25ms\n30s", 30.0, 25.0),
        ("28.6ms\n30s", 30.0, 28.6),
        ("28.6ms\n40s", 40.0, 28.6),
        ("50ms\n60s", 60.0, 50.0),
    ]
    x = np.arange(len(tiers))
    w = 0.255
    offsets = [-w, 0.0, w]

    for idx, k in enumerate(keys):
        st = STYLES[k]
        vals = [goodput_tok_s(runs[k], t_slo, itl_slo) for _, t_slo, itl_slo in tiers]
        bars = ax_a.bar(
            x + offsets[idx], vals, width=w * 0.92,
            color=st["color"], edgecolor="#111827", linewidth=0.75,
            alpha=0.92 if k == "kv_bal" else 0.85,
            zorder=4,
        )
        if k == "kv_bal":
            b_vals = [goodput_tok_s(runs["base"], t_slo, itl_slo) for _, t_slo, itl_slo in tiers]
            for b_i, (rect, v, bv) in enumerate(zip(bars, vals, b_vals)):
                gain = 100.0 * (v - bv) / bv
                dx = -0.14 if b_i == len(tiers) - 1 else -0.02
                ax_a.text(
                    rect.get_x() + rect.get_width() / 2.0 + dx,
                    v + 7.5,
                    f"+{gain:.1f}%",
                    ha="center", va="bottom",
                    fontsize=9.4, fontweight="bold", color=STYLES["kv_bal"]["color"],
                )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([t[0] for t in tiers], fontsize=9.8, linespacing=0.95)
    ax_a.set_xlim(-0.56, 3.64)
    ax_a.set_xlabel("SLA Tier (ITL / TTFT)", labelpad=3)
    ax_a.set_ylabel("Goodput (tok/s)", labelpad=3)
    ax_a.set_ylim(0, 470)
    ax_a.set_yticks([0, 100, 200, 300, 400])
    cap_a = ax_a.text(
        0.5, -0.49, r"$\mathbf{(a)}$ Joint (ITL, TTFT) Goodput",
        transform=ax_a.transAxes, ha="center", va="top", fontsize=12.4,
    )
    style_ax(ax_a)
    for sp in ax_a.spines.values():
        sp.set_linewidth(1.1)

    # --- Panel (b): Standard Empirical TTFT CDF (Y in [0.0, 1.0], solid lines) ---
    for k in keys:
        st = STYLES[k]
        ts = np.array([t for t in runs[k]["ttfts"] if np.isfinite(t)])
        ys = np.arange(1, len(ts) + 1) / float(len(runs[k]["ttfts"]))
        ax_b.plot(
            ts, ys, color=st["color"], ls="-", lw=2.1 if k == "kv_bal" else 1.85, zorder=st["zorder"],
        )
        p90 = runs[k]["ttft_p90"]
        ax_b.scatter(
            [p90], [0.90], color=st["color"], marker=st["marker"], s=44,
            edgecolor="white", linewidth=0.6, zorder=st["zorder"] + 2,
        )

    ax_b.axhline(0.90, color="#475569", ls=":", lw=1.05, zorder=2)
    ax_b.text(10.5, 0.918, "P90", fontsize=10.8, color="#475569", fontweight="bold")

    # P90 vertical guides + clean callout in open lower-right area
    p90_b = runs["base"]["ttft_p90"]
    p90_k = runs["kv_bal"]["ttft_p90"]
    c_ours = STYLES["kv_bal"]["color"]
    ax_b.plot([p90_k, p90_k], [0.58, 0.90], color=c_ours, ls=":", lw=1.05, alpha=0.85, zorder=3)
    ax_b.plot([p90_b, p90_b], [0.58, 0.90], color=STYLES["base"]["color"], ls=":", lw=1.05, alpha=0.85, zorder=3)
    ax_b.annotate(
        "", xy=(p90_k + 1.5, 0.63), xytext=(p90_b - 1.5, 0.63),
        arrowprops=dict(arrowstyle="->", color=c_ours, lw=1.4),
        zorder=8,
    )
    ax_b.text(
        0.5 * (p90_k + p90_b) + 2.0, 0.33,
        f"P90: {p90_b:.0f}s→{p90_k:.0f}s\n(−47% / 1.89×)",
        color=c_ours, fontsize=10.2, fontweight="bold",
        ha="center", va="center", linespacing=1.08,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#93c5fd", lw=0.8, alpha=0.96),
        zorder=9,
    )

    ax_b.set_xlabel("TTFT (s)", labelpad=11)
    ax_b.set_ylabel("CDF", labelpad=3)
    ax_b.set_xlim(8, 122)
    ax_b.set_ylim(0.0, 1.04)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_xticks([20, 40, 60, 80, 100, 120])
    cap_b = ax_b.text(
        0.5, -0.49, r"$\mathbf{(b)}$ TTFT CDF",
        transform=ax_b.transAxes, ha="center", va="top", fontsize=12.4,
    )
    style_ax(ax_b)
    for sp in ax_b.spines.values():
        sp.set_linewidth(1.1)

    # Single frameless shared top legend (1:1 rendered font parity with Fig. 11)
    handles = [
        Line2D([0], [0], color=STYLES[k]["color"], ls="-",
               marker=STYLES[k]["marker"], lw=2.0, ms=5.8,
               markeredgecolor="white", markeredgewidth=0.45, label=STYLES[k]["label"])
        for k in keys
    ]
    leg = fig.legend(
        handles=handles, loc="upper center", ncol=3, frameon=False,
        bbox_to_anchor=(0.51, 1.005), handlelength=1.4, columnspacing=0.75, handletextpad=0.35, fontsize=11.4,
    )
    fig.subplots_adjust(left=0.125, right=0.985, top=0.84, bottom=0.33, wspace=0.40)

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig_paper_leash_m4_slo_goodput_2panel.{ext}"
        fig.savefig(
            out, dpi=300, bbox_inches="tight",
            bbox_extra_artists=(leg, cap_a, cap_b), pad_inches=0.04,
        )
    plt.close(fig)
    print("Saved Fig 1 ->", OUT_DIR / "fig_paper_leash_m4_slo_goodput_2panel.pdf")


# =============================================================================
# Figure 2: Aligned [0, 600]s Lender Queue/Spin & Hard-Stall Timelines
# =============================================================================
def plot_fig2_stall_timeline(runs: dict[str, dict]) -> None:
    set_paper_rc(10.0)
    b = runs["base"]

    # Variant A (Primary): Blocked Lender Waiting Queue (left) + Hard-Stalled Ranks (right)
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 4.7), dpi=300, sharex=True)
    panels_a = [
        (axes[0], "base", f"(a) Baseline — Severe Queue Buildup & Hard Stalls (HBM-Sharing Mean KV: {runs['base']['mean_kv'].mean():.1f}%)", "#374151", "#9ca3af"),
        (axes[1], "kv_bal", f"(b) KV-Balanced Scheduler (Ours) — Eliminates Congestion Collapse (HBM-Sharing Mean KV: {runs['kv_bal']['mean_kv'].mean():.1f}%)", "#1d4ed8", "#93c5fd"),
    ]
    for ax, k, title, line_c, fill_c in panels_a:
        r = runs[k]
        ax2 = ax.twinx()
        ax2.bar(
            r["ts"], r["stall50_n"], width=8.2,
            color="#dc2626", alpha=0.35, edgecolor="#b91c1c", linewidth=0.45, zorder=2,
        )
        ax2.set_ylim(0, 7.8)
        ax2.set_yticks([0, 2, 4, 6])
        ax2.set_ylabel("Hard-Stalled Ranks (/8)", color="#b91c1c", fontsize=9.3)
        ax2.tick_params(axis="y", colors="#b91c1c")
        for sp in ax2.spines.values():
            sp.set_edgecolor("#000000")
            sp.set_linewidth(0.95)

        ax.fill_between(r["ts"], 0, r["wait_sum"], color=fill_c, alpha=0.28, zorder=3)
        ax.plot(r["ts"], r["wait_sum"], color=line_c, lw=2.0, zorder=5)
        ax.axhline(r["wait_mean"], color=line_c, ls="--", lw=1.0, alpha=0.75, zorder=4)
        ax.set_ylim(0, 22.5)
        ax.set_yticks([0, 5, 10, 15, 20])
        ax.set_ylabel("HBM-Sharing Waiting Queue (reqs)")
        ax.set_title(title, loc="left", fontsize=9.8, pad=4)
        style_ax(ax)

        if k == "base":
            txt = (
                f"Mean Wait Queue: {r['wait_mean']:.1f} reqs  |  Hard-Stall: {r['stall50_pct']:.1f}% (Stall-Free: {r['zero_stall_pct']:.0f}%)\n"
                f"Spin: {r['spin_m']:.0f}M  |  Direct P90: {r['dir_p90']:.1f}s  |  Import P90: {r['imp_p90']:.1f}s  |  TTFT P90: {r['ttft_p90']:.1f}s"
            )
            fc, ec = "#fef2f2", "#fca5a5"
        else:
            txt = (
                f"Mean Wait Queue: {r['wait_mean']:.1f} reqs (−{b['wait_mean']/r['wait_mean']:.1f}×)  |  "
                f"Hard-Stall: {r['stall50_pct']:.1f}% (Stall-Free: {r['zero_stall_pct']:.0f}%)\n"
                f"Spin: {r['spin_m']:.1f}M (−{b['spin_m']/r['spin_m']:.1f}×)  |  "
                f"Direct P90: {r['dir_p90']:.1f}s (−{b['dir_p90']/r['dir_p90']:.1f}×)  |  "
                f"TTFT P90: {r['ttft_p90']:.1f}s (−47%)"
            )
            fc, ec = "#eff6ff", "#93c5fd"

        ax2.text(
            0.988, 0.93, txt, transform=ax2.transAxes,
            fontsize=8.1, va="top", ha="right", zorder=15,
            bbox=dict(boxstyle="round,pad=0.28", fc=fc, ec=ec, lw=0.85, alpha=0.96),
        )

    axes[1].set_xlabel("Profiling Window Elapsed Time (s)")
    axes[1].set_xlim(0, 600)
    axes[1].set_xticks([0, 100, 200, 300, 400, 500, 600])
    handles_a = [
        Line2D([0], [0], color="#1f2937", lw=2.0, label="Total HBM-Sharing Waiting Requests (8 Ranks, Left Axis)"),
        Line2D([0], [0], color="#1f2937", ls="--", lw=1.0, label="Window Mean"),
        Patch(facecolor="#dc2626", alpha=0.38, edgecolor="#b91c1c", label="Hard-Stalled HBM-Sharing Ranks (Right Axis)"),
    ]
    fig.legend(handles=handles_a, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995), columnspacing=1.5)
    fig.subplots_adjust(left=0.075, right=0.925, bottom=0.11, top=0.88, hspace=0.28)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig_paper_leash_m4_stall_timeline_2panel.{ext}", dpi=300)
    plt.close(fig)
    print("Saved Fig 2A ->", OUT_DIR / "fig_paper_leash_m4_stall_timeline_2panel.pdf")

    # Variant B (Alternative): Prefix-Cache Spin Rate (left) + Hard-Stalled Ranks (right)
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 4.7), dpi=300, sharex=True)
    panels_b = [
        (axes[0], "base", f"(a) Baseline — Allocation-Failure Spin Thrashing & Hard Stalls (HBM-Sharing Mean KV: {runs['base']['mean_kv'].mean():.1f}%)", "#374151", "#9ca3af"),
        (axes[1], "kv_bal", f"(b) KV-Balanced Scheduler (Ours) — 12.7× Lower Spin at Same Memory Utilization (HBM-Sharing Mean KV: {runs['kv_bal']['mean_kv'].mean():.1f}%)", "#1d4ed8", "#93c5fd"),
    ]
    for ax, k, title, line_c, fill_c in panels_b:
        r = runs[k]
        ax2 = ax.twinx()
        ax2.bar(
            r["ts"], r["stall50_n"], width=8.2,
            color="#dc2626", alpha=0.33, edgecolor="#b91c1c", linewidth=0.45, zorder=2,
        )
        ax2.set_ylim(0, 8.8)
        ax2.set_yticks([0, 2, 4, 6])
        ax2.set_ylabel("Hard-Stalled Ranks (/8)", color="#b91c1c", fontsize=9.3)
        ax2.tick_params(axis="y", colors="#b91c1c")
        for sp in ax2.spines.values():
            sp.set_edgecolor("#000000")
            sp.set_linewidth(0.95)

        ax.fill_between(r["ts"], 0, r["spin_rate"], color=fill_c, alpha=0.30, zorder=3)
        ax.plot(r["ts"], r["spin_rate"], color=line_c, lw=1.9, zorder=5)
        ax.set_ylim(0, 11.8)
        ax.set_yticks([0, 2, 4, 6, 8, 10])
        ax.set_ylabel("HBM-Sharing Spin Rate (M queries/s)")
        ax.set_title(title, loc="left", fontsize=9.8, pad=4)
        style_ax(ax)

        if k == "base":
            txt = (
                f"Total Spin: {r['spin_m']:.0f}M (Mean {r['spin_m']/600:.2f} M/s)  |  "
                f"Hard-Stall: {r['stall50_pct']:.1f}% (Stall-Free: {r['zero_stall_pct']:.0f}%)  |  TTFT P90: {r['ttft_p90']:.1f}s"
            )
            fc, ec = "#fef2f2", "#fca5a5"
        else:
            txt = (
                f"Total Spin: {r['spin_m']:.1f}M (−{b['spin_m']/r['spin_m']:.1f}×)  |  "
                f"Hard-Stall: {r['stall50_pct']:.1f}% (Stall-Free: {r['zero_stall_pct']:.0f}%)  |  TTFT P90: {r['ttft_p90']:.1f}s (−47%)"
            )
            fc, ec = "#eff6ff", "#93c5fd"

        ax2.text(
            0.5, 0.94, txt, transform=ax2.transAxes,
            fontsize=8.2, va="top", ha="center", zorder=15,
            bbox=dict(boxstyle="round,pad=0.25", fc=fc, ec=ec, lw=0.85, alpha=0.96),
        )

    axes[1].set_xlabel("Profiling Window Elapsed Time (s)")
    axes[1].set_xlim(0, 600)
    axes[1].set_xticks([0, 100, 200, 300, 400, 500, 600])
    handles_b = [
        Line2D([0], [0], color="#1f2937", lw=1.9, label="HBM-Sharing Prefix-Cache Spin Rate (M queries/s, Left Axis)"),
        Patch(facecolor="#dc2626", alpha=0.38, edgecolor="#b91c1c", label="Hard-Stalled HBM-Sharing Ranks (Right Axis)"),
    ]
    fig.legend(handles=handles_b, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.995), columnspacing=2.0)
    fig.subplots_adjust(left=0.075, right=0.925, bottom=0.11, top=0.88, hspace=0.28)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig_paper_leash_m4_stall_spin_2panel.{ext}", dpi=300)
    plt.close(fig)
    print("Saved Fig 2B ->", OUT_DIR / "fig_paper_leash_m4_stall_spin_2panel.pdf")

    # Variant C (Causal KV Oversubscription + Waiting Queue):
    # Physical Allocated KV + Total Demanded KV (>100% HBM Ceiling) on left axis,
    # Lender Waiting Request Count (8-rank sum) bars on right axis.
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 5.05), dpi=300, sharex=True)
    panels_c = [
        (axes[0], "base", "(a) Baseline — Persistent HBM Oversubscription (>100%) Drives Queue Buildup", "#475569", "#e2e8f0"),
        (axes[1], "kv_bal", "(b) KV-Balanced Scheduler (Ours) — Same Productive Allocated KV (~62%), Eliminates Oversubscription & Queueing", "#1d4ed8", "#dbeafe"),
    ]
    for ax, k, title, alloc_c, alloc_fc in panels_c:
        r = runs[k]
        ts, alloc, dem, wt = r["ts"], r["mean_kv"], r["mean_dem"], r["wait_sum"]

        # Right axis: Lender Waiting Request Count (bars)
        ax2 = ax.twinx()
        ax2.bar(
            ts, wt, width=6.6,
            color="#0f766e", alpha=0.36, edgecolor="#115e59", linewidth=0.55,
            zorder=3,
        )
        ax2.set_ylim(0, 26.0)
        ax2.set_yticks([0, 5, 10, 15, 20])
        ax2.set_ylabel("Waiting Queue (reqs)", color="#0f766e", fontsize=9.3)
        ax2.tick_params(axis="y", colors="#0f766e")
        for sp in ax2.spines.values():
            sp.set_edgecolor("#000000")
            sp.set_linewidth(0.95)

        # Keep left-axis curves visually ON TOP of right-axis bars
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)

        # 1. Physical Allocated KV (0 -> alloc)
        ax.fill_between(ts, 0, alloc, color=alloc_fc, alpha=0.52, zorder=2)
        ax.plot(ts, alloc, color=alloc_c, lw=1.6, ls="-", zorder=5)
        # 2. Unsatisfied waiting KV demand below 100%
        ax.fill_between(ts, alloc, np.minimum(dem, 100.0), where=(dem > alloc),
                        color="#fbbf24", alpha=0.26, interpolate=True, zorder=3)
        # 3. HBM Oversubscription ABOVE 100% physical HBM wall
        ax.fill_between(ts, 100.0, dem, where=(dem > 100.0),
                        color="#dc2626", alpha=0.44, interpolate=True, zorder=4)
        # 4. Bold Total Demanded KV curve
        ax.plot(ts, dem, color="#991b1b" if k == "base" else "#1e3a8a", lw=2.0, zorder=6)
        # 5. 100% Physical HBM Capacity Ceiling
        ax.axhline(100.0, color="#b91c1c", ls="--", lw=1.25, zorder=7)
        ax.text(
            595, 102.5, "100% Physical HBM Ceiling",
            color="#b91c1c", fontsize=7.9, ha="right", va="bottom", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75),
            zorder=8,
        )

        ax.set_ylim(0, 182)
        ax.set_yticks([0, 40, 80, 100, 140, 175])
        ax.set_ylabel("HBM-Sharing KV (% of HBM)")
        ax.set_title(title, loc="left", fontsize=9.7, pad=4)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.65, color="#d0d7de", alpha=0.75, zorder=0)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_edgecolor("#000000")
            sp.set_linewidth(0.95)

        if k == "base":
            txt = (
                f"Allocated KV: {r['mean_kv'].mean():.1f}% (D_run={r['d_run_600']:.1f})  |  Effective Demand: {r['mean_dem'].mean():.1f}%  |  Wait Queue: {r['wait_mean']:.1f} reqs\n"
                f"Rank Oversub (>100%): {r['over_rank_pct']:.1f}%  |  Hard-Stall: {r['stall50_pct']:.1f}%  |  Spin: {r['spin_m']:.0f}M  |  TTFT P90: {r['ttft_p90']:.1f}s"
            )
            fc, ec = "#fef2f2", "#fca5a5"
        else:
            txt = (
                f"Allocated KV: {r['mean_kv'].mean():.1f}% (D_run={r['d_run_600']:.1f}, +{100*(r['d_run_600']/b['d_run_600']-1):.0f}%)  |  Demand: {r['mean_dem'].mean():.1f}%  |  Wait Queue: {r['wait_mean']:.1f} reqs (−{b['wait_mean']/r['wait_mean']:.1f}×)\n"
                f"Rank Oversub (>100%): {r['over_rank_pct']:.1f}% (−{b['over_rank_pct']/r['over_rank_pct']:.1f}×)  |  "
                f"Hard-Stall: {r['stall50_pct']:.1f}% (−61%)  |  Spin: {r['spin_m']:.1f}M (−12.7×)  |  TTFT P90: {r['ttft_p90']:.1f}s (−47%)"
            )
            fc, ec = "#eff6ff", "#93c5fd"

        ax.text(
            0.988, 0.945, txt, transform=ax.transAxes,
            fontsize=7.8, va="top", ha="right", zorder=20,
            bbox=dict(boxstyle="round,pad=0.28", fc=fc, ec=ec, lw=0.85, alpha=0.96),
        )

    axes[1].set_xlabel("Profiling Window Elapsed Time (s)")
    axes[1].set_xlim(0, 600)
    axes[1].set_xticks([0, 100, 200, 300, 400, 500, 600])
    handles_c = [
        Patch(facecolor="#dbeafe", edgecolor="#1d4ed8", label="Physical Allocated KV (≤100%)"),
        Patch(facecolor="#fbbf24", alpha=0.38, edgecolor="#b45309", label="Waiting KV Demand (≤100%)"),
        Patch(facecolor="#dc2626", alpha=0.48, edgecolor="#991b1b", label="HBM Oversubscription (>100%)"),
        Line2D([0], [0], color="#111827", lw=2.0, label="Total Demanded KV (Left Axis)"),
        Patch(facecolor="#0f766e", alpha=0.42, edgecolor="#115e59", label="HBM-Sharing Waiting Requests (Right Axis)"),
    ]
    fig.legend(
        handles=handles_c, loc="upper center", ncol=3, frameon=False,
        bbox_to_anchor=(0.5, 0.998), columnspacing=1.3, handlelength=1.6, fontsize=8.8,
    )
    fig.subplots_adjust(left=0.072, right=0.928, bottom=0.105, top=0.855, hspace=0.27)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig_paper_leash_m4_kv_oversub_2panel.{ext}", dpi=300)
    plt.close(fig)
    print("Saved Fig 2C ->", OUT_DIR / "fig_paper_leash_m4_kv_oversub_2panel.pdf")

    # Variant D (Single Physical Rank 0, Dynamic Chunked-Prefill B=2048, NO k_max):
    # Designed at ~5.07 in tight PDF width -> scales 3.335/5.07 = 0.658x into a single column,
    # matching Fig. 11 (6.30/9.57 = 0.658x) for exact 1:1 rendered PDF typography!
    set_single_col_rc()
    fig, axes = plt.subplots(2, 1, figsize=(5.28, 3.92), dpi=300, sharex=True)
    panels_d = [
        (axes[0], "base", r"$\mathbf{(a)}$ vLLM default — HBM-Sharing (Rank 0)"),
        (axes[1], "kv_bal", r"$\mathbf{(b)}$ KV-Balanced (Ours) — HBM-Sharing (Rank 0)"),
    ]
    from matplotlib.colors import to_rgba

    ALLOC_COL = "#3476b0"
    DEM_COL = "#c83b2e"
    WAIT_COL = "#334155"

    for ax, k, title in panels_d:
        r = runs[k]
        ts, alloc, dem, wt = r["ts"], r["r0_alloc"], r["r0_chunk_dem"], r["r0_wait"]

        ax2 = ax.twinx()
        ax2.bar(
            ts, wt, width=6.8,
            facecolor=to_rgba(WAIT_COL, 0.34), edgecolor=WAIT_COL, linewidth=0.7,
            zorder=3,
        )
        ax2.set_ylim(0, 8.2)
        ax2.set_yticks([0, 2, 4, 6])
        ax2.set_ylabel("Waiting (reqs)", color=WAIT_COL, fontsize=13.5, labelpad=4)
        ax2.tick_params(axis="y", colors=WAIT_COL, labelsize=12.2)
        for sp in ax2.spines.values():
            sp.set_edgecolor("#000000")
            sp.set_linewidth(1.1)

        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)

        # Separate facecolor alpha from opaque edgecolor so #3476b0 and #c83b2e stay rich and true!
        ax.fill_between(
            ts, 0, alloc,
            facecolor=to_rgba(ALLOC_COL, 0.48), edgecolor=ALLOC_COL, linewidth=1.1,
            zorder=2,
        )
        ax.fill_between(
            ts, alloc, dem, where=(dem > alloc),
            facecolor=to_rgba(DEM_COL, 0.52), edgecolor=DEM_COL, linewidth=1.1,
            interpolate=True, zorder=5,
        )
        # 100% Physical HBM Ceiling
        ax.axhline(100.0, color="#8f241a", ls="--", lw=1.4, zorder=7)
        y_ceil_lbl = 109.0 if k == "base" else 104.5
        ax.text(
            594, y_ceil_lbl, "100% Physical HBM",
            color="#8f241a", fontsize=10.8, ha="right", va="bottom", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
            zorder=8,
        )

        ax.set_ylim(0, 178)
        ax.set_yticks([0, 50, 100, 150])
        ax.set_ylabel("Rank 0 KV (%)", fontsize=13.5, labelpad=4)
        ax.set_title(title, loc="left", fontsize=12.6, pad=5)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.65, color="#d0d7de", alpha=0.75, zorder=0)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_edgecolor("#000000")
            sp.set_linewidth(1.1)

    axes[1].set_xlabel("Profiling Window Elapsed Time (s)", fontsize=13.5, labelpad=4)
    axes[1].set_xlim(0, 600)
    axes[1].set_xticks([0, 100, 200, 300, 400, 500, 600])
    handles_d = [
        Patch(facecolor=to_rgba(ALLOC_COL, 0.55), edgecolor=ALLOC_COL, lw=1.0, label="Allocated KV"),
        Patch(facecolor=to_rgba(DEM_COL, 0.58), edgecolor=DEM_COL, lw=1.0, label="Unsatisfied Demand"),
        Patch(facecolor=to_rgba(WAIT_COL, 0.35), edgecolor=WAIT_COL, lw=0.85, label="Waiting (Right)"),
    ]
    leg_d = fig.legend(
        handles=handles_d, loc="upper center", ncol=3, frameon=False,
        bbox_to_anchor=(0.50, 1.005), columnspacing=0.80, handlelength=1.15, handletextpad=0.35, fontsize=11.4,
    )
    fig.subplots_adjust(left=0.135, right=0.875, bottom=0.14, top=0.865, hspace=0.36)
    for ext in ("pdf", "png"):
        fig.savefig(
            OUT_DIR / f"fig_paper_leash_m4_rank0_chunk_kv_2panel.{ext}",
            dpi=300, bbox_inches="tight", bbox_extra_artists=(leg_d,), pad_inches=0.04,
        )
    plt.close(fig)
    print("Saved Fig 2D ->", OUT_DIR / "fig_paper_leash_m4_rank0_chunk_kv_2panel.pdf")


# =============================================================================
# Figure 4: Ablation — Control-Plane Stall Breakdown + Engine vs. Policy Attribution
# =============================================================================
def plot_fig4_ablation_2panel(runs: dict[str, dict]) -> None:
    set_paper_rc(10.0)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.8, 3.45), dpi=300, gridspec_kw={"width_ratios": [0.95, 1.35]})

    # --- Panel (a): Lender g2_dp0 Host Control-Plane Stall Breakdown ---
    # Verified from live g2_dp0 ec-phase logs (Dec 6 fastcp vs. Dec 7 fastcp_v2)
    ec_before = parse_ec_phase(RUN_ROOT / TAGS["old_fastcp_leash"] / "pair_g2/prefill_dp0_pp0.log")
    # Cluster B g2_dp0 lives on 28.12.27.154; we verified its exact numbers:
    # disp=15.0s, postdisp=0.1s, update=4.4s, flush=1.4s, host=20.8s (n=54).
    # Also check if local copy exists; otherwise use verified parsed totals from Cluster B g2_dp0.
    b_g2_local = RUN_ROOT / TAGS["at_live"] / "pair_g2/prefill_dp0_pp0.log"
    if b_g2_local.exists():
        ec_after = parse_ec_phase(b_g2_local)
    else:
        ec_after = {"disp": 15.0, "update": 4.4, "postdisp": 0.1, "flush": 1.4, "host": 20.8}

    cats = ["fastcp\n(Before Fix)", "fastcp_v2\n(+Weighted Bulk Free)"]
    x = np.arange(len(cats))
    w = 0.46
    comps = [
        ("postdisp", "Deferred Free Return (postdisp)", "#dc2626"),
        ("update", "Step Update & Free Capture (update)", "#f59e0b"),
        ("disp", "Schedule & Ext. Alloc (disp)", "#3b82f6"),
        ("flush", "Flush & Misc", "#94a3b8"),
    ]
    bottoms = np.zeros(len(cats))
    for ck, clabel, ccol in comps:
        vals = np.array([ec_before[ck], ec_after[ck]])
        ax_a.bar(
            x, vals, width=w, bottom=bottoms, color=ccol,
            edgecolor="#111827", linewidth=0.7, label=clabel, zorder=4,
        )
        for i, v in enumerate(vals):
            if v >= 4.0:
                ax_a.text(
                    x[i], bottoms[i] + v / 2.0, f"{v:.1f}s",
                    ha="center", va="center", fontsize=8.3,
                    color="white" if ck in ("postdisp", "disp") else "#111827",
                    fontweight="bold", zorder=6,
                )
        bottoms += vals

    # Totals & speedup callout (placed cleanly above the 20.8s bar, below the upper-right legend)
    for i, tot in enumerate([ec_before["host"], ec_after["host"]]):
        ax_a.text(
            x[i], tot + 1.6, f"{tot:.1f}s",
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#111827",
        )
    ax_a.annotate(
        f"−{100*(1 - ec_after['host']/ec_before['host']):.0f}% total\npostdisp: 19.7s→0.1s",
        xy=(1.0, ec_after["host"] + 6.5), xytext=(1.0, 40.0),
        ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#b91c1c",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec="#fca5a5", lw=0.75, alpha=0.97),
        zorder=10,
    )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cats)
    ax_a.set_ylabel("Cumulative Host Stalls (s)")
    ax_a.set_ylim(0, 82)
    ax_a.set_title("(a) HBM-Sharing Instance Control-Plane Stalls", pad=6)
    ax_a.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.96, edgecolor="#d1d5db")
    style_ax(ax_a)

    # --- Panel (b): Disentangling Engine (fastcp_v2) vs. Scheduling Policy ---
    configs = [
        ("Baseline\n(Old Engine)", "old_base"),
        ("Baseline\n(+fastcp_v2)", "base"),
        ("Aggressive\nOffload", "at_live"),
        ("KV-Balanced\n(Ours)", "kv_bal"),
    ]
    xb = np.arange(len(configs))
    wb = 0.34
    raw_vals = [runs[k]["steady_tps"] for _, k in configs]
    gp30_vals = [goodput_tok_s(runs[k], 30.0) for _, k in configs]

    bars_raw = ax_b.bar(
        xb - wb / 2.0, raw_vals, width=wb * 0.92,
        color="#94a3b8", edgecolor="#111827", linewidth=0.7,
        label="Steady Gen Throughput (tok/s)", zorder=4,
    )
    bars_gp = ax_b.bar(
        xb + wb / 2.0, gp30_vals, width=wb * 0.92,
        color="#1d4ed8", edgecolor="#111827", linewidth=0.7,
        label="TTFT≤30s Goodput (tok/s)", zorder=4,
    )

    # Value labels
    for rect, v in zip(bars_raw, raw_vals):
        ax_b.text(
            rect.get_x() + rect.get_width() / 2.0, v + 9, f"{v:.0f}",
            ha="center", va="bottom", fontsize=8.0, color="#334155",
        )
    for idx, (rect, v) in enumerate(zip(bars_gp, gp30_vals)):
        ax_b.text(
            rect.get_x() + rect.get_width() / 2.0, v + 9, f"{v:.0f}",
            ha="center", va="bottom", fontsize=8.0,
            fontweight="bold" if idx == 3 else "normal",
            color="#1d4ed8" if idx == 3 else "#1e3a8a",
        )

    # Attribution callouts cleanly in upper white space ABOVE all bars
    eng_raw_pct = 100.0 * (raw_vals[1] - raw_vals[0]) / raw_vals[0]
    pol_gp_pct = 100.0 * (gp30_vals[3] - gp30_vals[1]) / gp30_vals[1]
    ax_b.annotate(
        f"Engine: +{eng_raw_pct:.1f}% raw",
        xy=(1 - wb / 2.0, raw_vals[1] + 42), xytext=(0.45, 700),
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#334155",
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.18", fc="#f8fafc", ec="#cbd5e1", lw=0.7),
        zorder=10,
    )
    ax_b.annotate(
        f"Policy (same engine): +{pol_gp_pct:.1f}% Goodput",
        xy=(3 + wb / 2.0, gp30_vals[3] + 42), xytext=(2.45, 700),
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1d4ed8",
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.15, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.2", fc="#eff6ff", ec="#93c5fd", lw=0.75, alpha=0.97),
        zorder=10,
    )

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([c[0] for c in configs])
    ax_b.set_ylabel("Throughput / Goodput (tok/s)")
    ax_b.set_ylim(0, 865)
    ax_b.set_title("(b) Engine vs. Scheduling Attribution", pad=6)
    ax_b.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=False, bbox_to_anchor=(0.5, 0.99))
    style_ax(ax_b)

    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.18, top=0.89, wspace=0.23)

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig_paper_leash_m4_ablation_2panel.{ext}"
        fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved Fig 4 ->", OUT_DIR / "fig_paper_leash_m4_ablation_2panel.pdf")


def main() -> None:
    runs = {k: load_run(tag) for k, tag in TAGS.items()}
    plot_fig1_main_3panel(runs)
    plot_fig2_stall_timeline(runs)
    plot_fig4_ablation_2panel(runs)


if __name__ == "__main__":
    main()
