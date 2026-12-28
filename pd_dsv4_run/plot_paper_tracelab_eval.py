#!/usr/bin/env python3
"""
Paper Publication Figures for TraceLab Cross-Workload Generalization Evaluation.
Exact ACM SOSP / Aegaeon minimalist aesthetic matching Figure 1 & Figure 2:
  - STIXGeneral serif typography, Type-42 vector PDF + 300 DPI PNG
  - Frameless single-row top legend, 4-sided black box, subtle peak guides
  - Full [0, 1800)s online evaluation window (consistent with AgentX main figures)

Generates:
  1. fig_paper_tracelab_dsv32_4panel.{png,pdf}   — 2x2 DeepSeek-V3.2 (15/15 complete)
       (a) Goodput vs. Concurrency (25ms ITL / 15s TTFT)
       (b) Peak Goodput across 4 SLA Tiers (20/10, 25/15, 28.6/15, 25/30)
       (c) SLO Attainment (%) vs. Concurrency (with 90% SLO Target line)
       (d) TTFT P90 (s) vs. Concurrency (log-scale with 15s/30s guides)
  2. fig_paper_tracelab_goodput_3models.{png,pdf} — 1x3 Cross-Model Goodput (mirrors Fig 1)
  3. fig_paper_tracelab_pareto_3models.{png,pdf}  — 1x3 Cross-Model Decode Pareto (mirrors Fig 2)
  4. data_tracelab_eval_summary.json              — Consolidated verified JSON cache
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(
    0,
    "/dockerdata/ukv3m/agentx_repro/experiments/"
    "glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n",
)
import analyze_12n as a12  # noqa: E402

OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
DSV_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/tracelab_2p2d_mtp1_20261205_isl135k/dsv32")
GLM_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/tracelab_2p2d_mtp1_20261205_isl149k/glm51")
M4_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/tracelab_2p2d_mistral4_nvfp4_dspark3_isl512k_20261205/mistral4")
NONUKV_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/native_pp2tp4_tracelab_20261207")

SYS_KEYS = ("ukv", "nonukv", "base", "hs")
STYLES = {
    "ukv":    dict(label="UnifiedKV (PP2×TP4)", color="#1f77b4", marker="o", lw=1.80, ms=5.0, ls="-", zorder=6),
    "nonukv": dict(label="vLLM (PP2×TP4)",      color="#d62728", marker="D", lw=1.65, ms=4.3, ls="-", zorder=5),
    "base":   dict(label="vLLM (DP8×EP8)",      color="#ff7f0e", marker="s", lw=1.70, ms=4.6, ls="-", zorder=4),
    "hs":     dict(label="HiSparse (DP8×EP8)",  color="#2ca02c", marker="^", lw=1.70, ms=4.8, ls="-", zorder=3),
}

FIVE_TIERS = [
    ("20ms_10s", 20.0, 10.0),
    ("25ms_15s", 25.0, 15.0),
    ("28p6ms_15s", 28.6, 15.0),
    ("25ms_30s", 25.0, 30.0),
    ("28p6ms_30s", 28.6, 30.0),
]


def _extract_case(case_dir: Path, skip_seconds: float = 0.0) -> dict | None:
    sf = case_dir / ("summary_steady900.json" if skip_seconds > 0 else "summary_full.json")
    if not sf.exists():
        return None
    res = json.loads(sf.read_text())[0]
    if res.get("status") != "completed":
        return None

    # Reuse precomputed 3 tiers + compute 25ms_30s & 28p6ms_30s directly from profile_export.jsonl (fast)
    jsla_raw = res.get("joint_sla") or {}
    sla = {
        "20ms_10s": {
            "gp": float((jsla_raw.get("strict_20ms_10s") or {}).get("joint_goodput_tok_s") or 0.0),
            "att": float((jsla_raw.get("strict_20ms_10s") or {}).get("joint_attainment_pct") or 0.0),
        },
        "25ms_15s": {
            "gp": float((jsla_raw.get("standard_25ms_15s") or {}).get("joint_goodput_tok_s") or 0.0),
            "att": float((jsla_raw.get("standard_25ms_15s") or {}).get("joint_attainment_pct") or 0.0),
        },
        "28p6ms_15s": {
            "gp": float((jsla_raw.get("inferencex_28p6ms_15s") or {}).get("joint_goodput_tok_s") or 0.0),
            "att": float((jsla_raw.get("inferencex_28p6ms_15s") or {}).get("joint_attainment_pct") or 0.0),
        },
    }

    pexp = case_dir / "perf_out/aiperf/profile_export.jsonl"
    win = res.get("profiling_window")
    if pexp.exists() and isinstance(win, dict) and win.get("start") and win.get("sent_end"):
        t_start, t_end = float(win["start"]), float(win["sent_end"])
        profile = []
        started = []
        for line in pexp.open(errors="ignore"):
            if not line.strip():
                continue
            r = json.loads(line)
            md = r.get("metadata") or {}
            if md.get("benchmark_phase") != "profiling":
                continue
            if md.get("was_cancelled") or md.get("context_overflow_skip"):
                continue
            profile.append(r)
            s_ns = md.get("request_start_ns")
            if s_ns is not None and t_start <= (s_ns / 1e9) < t_end:
                started.append(r)
        a12.JOINT_SLA_TIERS = [("25ms_30s", 25.0, 30.0), ("28p6ms_30s", 28.6, 30.0)]
        extra = a12._joint_sla(started, profile, win)
        for tk in ("25ms_30s", "28p6ms_30s"):
            v = extra.get(tk) or {}
            sla[tk] = {
                "gp": float(v.get("joint_goodput_tok_s") or 0.0),
                "att": float(v.get("joint_attainment_pct") or 0.0),
            }

    sw = res.get("send_window") or {}
    srv_gen = None
    if isinstance(sw.get("decode"), dict):
        srv_gen = sw["decode"].get("server_gen_tok_s")
    if not srv_gen:
        srv_gen = sw.get("output_tok_s_est") or (res.get("output_tokens") or {}).get("window_tok_s")

    return {
        "reqs": res.get("profile_requests", 0),
        "errs": res.get("error_records", 0),
        "srv_gen": float(srv_gen or 0.0),
        "ttft_mean_s": float((res["ttft_ms"].get("mean") or 0.0) / 1000.0),
        "ttft_p50_s": float((res["ttft_ms"].get("p50") or 0.0) / 1000.0),
        "ttft_p90_s": float((res["ttft_ms"].get("p90") or 0.0) / 1000.0),
        "itl_p50_ms": float(res["itl_ms"].get("p50") or 0.0),
        "itl_p90_ms": float(res["itl_ms"].get("p90") or 0.0),
        "sla": sla,
    }


def collect_all() -> dict:
    specs = {
        "dsv32": (
            DSV_ROOT,
            [32, 40, 48, 56, 64, 72, 80, 88, 96],
            lambda r, p: r / f"ukv_tp4/p{p}_r12_popt_c2k_minl512_sticky_opt_v2_bsmla",
            lambda r, p: NONUKV_ROOT / f"dsv32/p{p}_nonukv_pp2dp4_pp2tp4",
            lambda r, p: r / f"base_dp8/p{p}/base_dp8_p{p}",
            lambda r, p: r / f"hisparse_dp8/p{p}/hisparse_dp8_p{p}",
        ),
        "glm51": (
            GLM_ROOT,
            [8, 16, 24, 32, 40, 48, 56, 64],
            lambda r, p: r / f"ukv_tp4/p{p}_r12_popt_c2k_minl512_sticky_opt_v2_bsmla",
            lambda r, p: NONUKV_ROOT / f"glm51/p{p}_nonukv_pp2dp4_pp2tp4",
            lambda r, p: r / f"base_dp8/p{p}/base_dp8_p{p}",
            lambda r, p: r / f"hisparse_dp8/p{p}/hisparse_dp8_p{p}",
        ),
        "mistral4": (
            M4_ROOT,
            [4, 8, 12, 16, 20, 24, 28, 32],
            lambda r, p: r / f"ukv_tp4/p{p}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v7_ecfast",
            lambda r, p: NONUKV_ROOT / f"mistral4/p{p}_nonukv_pp2dp4_pp2tp4",
            lambda r, p: r / f"base_dp8/p{p}/base_dp8_dspark3_p{p}",
            lambda r, p: r / f"hisparse_dp8/p{p}/hisparse_dp8_dspark3_p{p}",
        ),
    }

    out = {"full": {}, "steady900": {}}
    for wname, skip in [("full", 0.0), ("steady900", 900.0)]:
        for mkey, (root, pars, fn_u, fn_n, fn_b, fn_h) in specs.items():
            out[wname][mkey] = {"pars": pars, "ukv": {}, "nonukv": {}, "base": {}, "hs": {}}
            for p in pars:
                for skey, fn in [("ukv", fn_u), ("nonukv", fn_n), ("base", fn_b), ("hs", fn_h)]:
                    rec = _extract_case(fn(root, p), skip_seconds=skip)
                    if rec is not None:
                        out[wname][mkey][skey][str(p)] = rec
    (OUT_DIR / "data_tracelab_eval_summary.json").write_text(json.dumps(out, indent=2))
    return out


def set_paper_rc(base_fs: float = 12.0) -> None:
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": base_fs,
        "axes.labelsize": base_fs + 0.5,
        "xtick.labelsize": base_fs - 0.8,
        "ytick.labelsize": base_fs - 0.5,
        "legend.fontsize": base_fs + 0.2,
        "axes.linewidth": 1.05,
        "axes.edgecolor": "#000000",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.major.width": 0.95,
        "ytick.major.width": 0.95,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def pareto_split(pts: list[tuple[float, float]]):
    pareto, dom = [], []
    for i, (x, y) in enumerate(pts):
        is_dom = any(
            (x2 <= x and y2 >= y) and (x2 < x or y2 > y)
            for j, (x2, y2) in enumerate(pts)
            if i != j
        )
        (dom if is_dom else pareto).append((x, y))
    pareto.sort(key=lambda t: t[0])
    return pareto, dom


def plot_dsv32_4panel(data: dict) -> None:
    """2x2 Camera-Ready DeepSeek-V3.2 TraceLab Codex Figure (15/15 complete, Full [0,1800)s)."""
    set_paper_rc(11.5)
    d = data["full"]["dsv32"]
    pars = d["pars"]
    par_x = np.array(pars, dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), dpi=300)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # --- Panel (a): Goodput vs Concurrency (25ms ITL / 15s TTFT) ---
    x_lo, x_hi = 27.0, 101.0
    for skey in SYS_KEYS:
        st = STYLES[skey]
        pts = [(p, d[skey][str(p)]["sla"]["25ms_15s"]["gp"]) for p in pars if str(p) in d[skey]]
        if not pts:
            continue
        xs = np.array([t[0] for t in pts], dtype=float)
        ys = np.array([t[1] for t in pts], dtype=float)
        ax_a.plot(
            xs, ys, color=st["color"], marker=st["marker"],
            lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
        )
        bi = int(np.argmax(ys))
        px, py = xs[bi], ys[bi]
        ax_a.plot([x_lo, px], [py, py], color=st["color"], ls="--", lw=0.75, alpha=0.55, zorder=1)
        ax_a.plot([px, px], [0, py], color=st["color"], ls="--", lw=0.75, alpha=0.55, zorder=1)

    # Annotate peak gain cleanly above UKV peak
    u_peak_p, u_peak_v = max(
        ((p, d["ukv"][str(p)]["sla"]["25ms_15s"]["gp"]) for p in pars if str(p) in d["ukv"]),
        key=lambda t: t[1],
    )
    best_other_a = max(
        max((d[sk][str(p)]["sla"]["25ms_15s"]["gp"] for p in pars if str(p) in d[sk]), default=0.0)
        for sk in ("nonukv", "base", "hs")
    )
    ax_a.annotate(
        f"+{(u_peak_v/best_other_a - 1)*100:.1f}% vs. best",
        xy=(u_peak_p, u_peak_v), xytext=(u_peak_p + 20, u_peak_v + 42),
        fontsize=10.0, fontweight="bold", color="#1f77b4",
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0),
    )
    ax_a.set_xlim(x_lo, x_hi)
    ax_a.set_ylim(0, 560)
    ax_a.set_xticks(pars)
    ax_a.set_yticks([0, 150, 300, 450])
    ax_a.set_xlabel("Concurrency", labelpad=3)
    ax_a.set_ylabel("Goodput (tok/s)", labelpad=4)
    ax_a.grid(axis="y", ls=":", alpha=0.35, color="#888888")
    ax_a.set_title(r"$\mathbf{(a)}$ Goodput vs. Concurrency (25ms / 15s)", fontsize=11.8, pad=6)

    # --- Panel (b): Peak Goodput across 4 SLA Tiers ---
    tier_specs = [
        ("20ms_10s", "20ms/10s"),
        ("25ms_15s", "25ms/15s"),
        ("28p6ms_15s", "28.6ms/15s"),
        ("25ms_30s", "25ms/30s"),
    ]
    x_pos = np.arange(len(tier_specs))
    w = 0.19
    offsets = {"ukv": -1.5 * w, "nonukv": -0.5 * w, "base": 0.5 * w, "hs": 1.5 * w}
    hatches = {"ukv": "", "nonukv": "\\\\", "base": "", "hs": "///"}

    for skey in SYS_KEYS:
        st = STYLES[skey]
        vals = [
            max((d[skey][str(p)]["sla"][tk]["gp"] for p in pars if str(p) in d[skey]), default=0.0)
            for tk, _ in tier_specs
        ]
        bars = ax_b.bar(
            x_pos + offsets[skey], vals, width=w,
            color=st["color"], edgecolor="#222222", linewidth=0.65,
            hatch=hatches[skey], alpha=0.92, zorder=3,
        )
        if skey == "ukv":
            for i, (bar, v) in enumerate(zip(bars, vals)):
                tk = tier_specs[i][0]
                best_other = max(
                    max((d[sk][str(p)]["sla"][tk]["gp"] for p in pars if str(p) in d[sk]), default=0.0)
                    for sk in ("nonukv", "base", "hs")
                )
                pct = (v / best_other - 1.0) * 100.0 if best_other > 0 else 0.0
                ax_b.text(
                    bar.get_x() + bar.get_width() / 2.0, v + 12,
                    f"+{pct:.0f}%" if pct >= 0 else f"{pct:.0f}%",
                    ha="center", va="bottom",
                    fontsize=9.0, fontweight="bold", color="#1f77b4",
                )

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([lbl for _, lbl in tier_specs], fontsize=10.0)
    ax_b.set_ylim(0, 680)
    ax_b.set_yticks([0, 200, 400, 600])
    ax_b.set_ylabel("Peak Goodput (tok/s)", labelpad=4)
    ax_b.grid(axis="y", ls=":", alpha=0.35, color="#888888")
    ax_b.set_title(r"$\mathbf{(b)}$ Peak Goodput across SLA Tiers", fontsize=11.8, pad=6)

    # --- Panel (c): SLO Attainment (%) vs Concurrency (25ms / 15s) ---
    ax_c.axhline(90.0, color="#666666", ls="--", lw=1.0, zorder=1)
    ax_c.text(99.0, 91.5, "90% SLO", ha="right", va="bottom", fontsize=9.5, color="#555555")
    for skey in SYS_KEYS:
        st = STYLES[skey]
        pts = [(p, d[skey][str(p)]["sla"]["25ms_15s"]["att"]) for p in pars if str(p) in d[skey]]
        if not pts:
            continue
        ax_c.plot(
            [t[0] for t in pts], [t[1] for t in pts], color=st["color"], marker=st["marker"],
            lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
        )
    ax_c.set_xlim(x_lo, x_hi)
    ax_c.set_ylim(-3, 105)
    ax_c.set_xticks(pars)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Concurrency", labelpad=3)
    ax_c.set_ylabel("SLO Attainment (%)", labelpad=4)
    ax_c.grid(axis="y", ls=":", alpha=0.35, color="#888888")
    ax_c.set_title(r"$\mathbf{(c)}$ SLO Attainment (25ms / 15s)", fontsize=11.8, pad=6)

    # --- Panel (d): TTFT P90 (s) vs Concurrency ---
    ax_d.axhline(15.0, color="#666666", ls="--", lw=0.95, zorder=1)
    ax_d.text(28.5, 16.5, "15s SLO", ha="left", va="bottom", fontsize=9.0, color="#555555")
    for skey in SYS_KEYS:
        st = STYLES[skey]
        pts = [(p, d[skey][str(p)]["ttft_p90_s"]) for p in pars if str(p) in d[skey]]
        if not pts:
            continue
        ax_d.plot(
            [t[0] for t in pts], [t[1] for t in pts], color=st["color"], marker=st["marker"],
            lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
        )
    # Annotate P96 reduction cleanly in open whitespace
    u96 = d["ukv"]["96"]["ttft_p90_s"]
    b96 = d["base"]["96"]["ttft_p90_s"]
    ax_d.annotate(
        f"{b96/u96:.1f}× lower\nvs. DP8",
        xy=(96, u96), xytext=(78, 8.2), ha="center", va="center",
        fontsize=9.4, fontweight="bold", color="#1f77b4",
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0),
    )
    ax_d.set_yscale("log")
    ax_d.set_xlim(x_lo, x_hi)
    ax_d.set_ylim(5.5, 1600)
    ax_d.set_xticks(pars)
    ax_d.set_yticks([10, 30, 100, 300, 1000])
    ax_d.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_d.minorticks_off()
    ax_d.set_xlabel("Concurrency", labelpad=3)
    ax_d.set_ylabel("TTFT P90 (s, log)", labelpad=4)
    ax_d.grid(axis="y", ls=":", alpha=0.35, color="#888888")
    ax_d.set_title(r"$\mathbf{(d)}$ Tail Prefill Latency (TTFT P90)", fontsize=11.8, pad=6)

    handles = [
        Line2D(
            [0], [0], color=STYLES[k]["color"], marker=STYLES[k]["marker"],
            lw=STYLES[k]["lw"], ms=STYLES[k]["ms"], label=STYLES[k]["label"],
        )
        for k in SYS_KEYS
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.52, 0.995), columnspacing=1.3, handlelength=1.8,
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.895, bottom=0.095, wspace=0.25, hspace=0.38)

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"fig_paper_tracelab_dsv32_4panel.{ext}"
        plt.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
        print("Saved:", out)
    plt.close(fig)


def plot_glm51_4panel(data: dict) -> None:
    """2x2 Camera-Ready GLM-5.1 TraceLab Codex Figure (Full [0,1800)s, symmetric 3-sys points)."""
    set_paper_rc(11.5)
    d = data["full"]["glm51"]
    # Use concurrencies where all 3 systems are complete (auto-includes P16 once finished)
    pars = [p for p in d["pars"] if all(str(p) in d[s] for s in ("ukv", "base", "hs"))]
    par_x = np.array(pars, dtype=float)
    x_span = max(1.0, par_x[-1] - par_x[0])
    x_lo = par_x[0] - x_span * 0.09
    x_hi = par_x[-1] + x_span * 0.09

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), dpi=300)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # --- Panel (a): Goodput vs Concurrency (25ms ITL / 15s TTFT) ---
    for skey in SYS_KEYS:
        st = STYLES[skey]
        pts = [(p, d[skey][str(p)]["sla"]["25ms_15s"]["gp"]) for p in pars if str(p) in d[skey]]
        if not pts:
            continue
        xs = np.array([t[0] for t in pts], dtype=float)
        ys = np.array([t[1] for t in pts], dtype=float)
        ax_a.plot(
            xs, ys, color=st["color"], marker=st["marker"],
            lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
        )
        bi = int(np.argmax(ys))
        px, py = xs[bi], ys[bi]
        ax_a.plot([x_lo, px], [py, py], color=st["color"], ls="--", lw=0.75, alpha=0.55, zorder=1)
        ax_a.plot([px, px], [0, py], color=st["color"], ls="--", lw=0.75, alpha=0.55, zorder=1)

    u_peak_p, u_peak_v = max(
        ((p, d["ukv"][str(p)]["sla"]["25ms_15s"]["gp"]) for p in pars), key=lambda t: t[1]
    )
    other_peak_v = max(
        max((d[sk][str(p)]["sla"]["25ms_15s"]["gp"] for p in pars if str(p) in d[sk]), default=0.0)
        for sk in ("nonukv", "base", "hs")
    )
    ax_a.annotate(
        f"+{(u_peak_v/other_peak_v - 1)*100:.1f}% vs. best",
        xy=(u_peak_p, u_peak_v), xytext=(u_peak_p + 12.0, u_peak_v + 42),
        ha="center", fontsize=9.8, fontweight="bold", color="#1f77b4",
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0),
    )
    ax_a.set_xlim(x_lo, x_hi)
    ax_a.set_ylim(0, 465)
    ax_a.set_xticks(pars)
    ax_a.set_yticks([0, 100, 200, 300, 400])
    ax_a.set_xlabel("Concurrency", labelpad=3)
    ax_a.set_ylabel("Goodput (tok/s)", labelpad=4)
    ax_a.grid(axis="y", ls=":", alpha=0.35, color="#888888")
    ax_a.set_title(r"$\mathbf{(a)}$ Goodput vs. Concurrency (25ms / 15s)", fontsize=11.8, pad=6)

    # --- Panel (b): Peak Goodput across 4 SLA Tiers ---
    tier_specs = [
        ("20ms_10s", "20ms/10s"),
        ("25ms_15s", "25ms/15s"),
        ("28p6ms_15s", "28.6ms/15s"),
        ("25ms_30s", "25ms/30s"),
    ]
    x_pos = np.arange(len(tier_specs))
    w = 0.19
    offsets = {"ukv": -1.5 * w, "nonukv": -0.5 * w, "base": 0.5 * w, "hs": 1.5 * w}
    hatches = {"ukv": "", "nonukv": "\\\\", "base": "", "hs": "///"}

    for skey in SYS_KEYS:
        st = STYLES[skey]
        vals = [
            max((d[skey][str(p)]["sla"][tk]["gp"] for p in pars if str(p) in d[skey]), default=0.0)
            for tk, _ in tier_specs
        ]
        bars = ax_b.bar(
            x_pos + offsets[skey], vals, width=w,
            color=st["color"], edgecolor="#222222", linewidth=0.65,
            hatch=hatches[skey], alpha=0.92, zorder=3,
        )
        if skey == "ukv":
            for i, (bar, v) in enumerate(zip(bars, vals)):
                tk = tier_specs[i][0]
                best_other = max(
                    max((d[sk][str(p)]["sla"][tk]["gp"] for p in pars if str(p) in d[sk]), default=0.0)
                    for sk in ("nonukv", "base", "hs")
                )
                pct = (v / best_other - 1.0) * 100.0 if best_other > 0 else 0.0
                ax_b.text(
                    bar.get_x() + bar.get_width() / 2.0, v + 10,
                    f"+{pct:.0f}%" if pct >= 0 else f"{pct:.0f}%",
                    ha="center", va="bottom",
                    fontsize=9.0, fontweight="bold", color="#1f77b4",
                )

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([lbl for _, lbl in tier_specs], fontsize=10.0)
    ax_b.set_ylim(0, 540)
    ax_b.set_yticks([0, 150, 300, 450])
    ax_b.set_ylabel("Peak Goodput (tok/s)", labelpad=4)
    ax_b.grid(axis="y", ls=":", alpha=0.35, color="#888888")
    ax_b.set_title(r"$\mathbf{(b)}$ Peak Goodput across SLA Tiers", fontsize=11.8, pad=6)

    # --- Panel (c): SLO Attainment (%) vs Concurrency (25ms / 15s) ---
    ax_c.axhline(90.0, color="#666666", ls="--", lw=1.0, zorder=1)
    ax_c.text(x_hi - 0.8, 91.5, "90% SLO", ha="right", va="bottom", fontsize=9.5, color="#555555")
    for skey in SYS_KEYS:
        st = STYLES[skey]
        pts = [(p, d[skey][str(p)]["sla"]["25ms_15s"]["att"]) for p in pars if str(p) in d[skey]]
        if not pts:
            continue
        ax_c.plot(
            [t[0] for t in pts], [t[1] for t in pts], color=st["color"], marker=st["marker"],
            lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
        )
    ax_c.set_xlim(x_lo, x_hi)
    ax_c.set_ylim(-3, 105)
    ax_c.set_xticks(pars)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Concurrency", labelpad=3)
    ax_c.set_ylabel("SLO Attainment (%)", labelpad=4)
    ax_c.grid(axis="y", ls=":", alpha=0.35, color="#888888")
    ax_c.set_title(r"$\mathbf{(c)}$ SLO Attainment (25ms / 15s)", fontsize=11.8, pad=6)

    # --- Panel (d): TTFT P90 (s) vs Concurrency ---
    ax_d.axhline(15.0, color="#666666", ls="--", lw=0.95, zorder=1)
    ax_d.text(x_lo + 1.0, 16.0, "15s SLO", ha="left", va="bottom", fontsize=9.2, color="#555555")
    for skey in SYS_KEYS:
        st = STYLES[skey]
        pts = [(p, d[skey][str(p)]["ttft_p90_s"]) for p in pars if str(p) in d[skey]]
        if not pts:
            continue
        ax_d.plot(
            [t[0] for t in pts], [t[1] for t in pts], color=st["color"], marker=st["marker"],
            lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
        )
    u48 = d["ukv"]["48"]["ttft_p90_s"]
    b48 = d["base"]["48"]["ttft_p90_s"]
    ax_d.annotate(
        f"{b48/u48:.1f}× lower\nvs. DP8 @ P48",
        xy=(48, u48), xytext=(55.5, 6.2), ha="center",
        fontsize=9.2, fontweight="bold", color="#1f77b4",
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0),
    )
    ax_d.set_yscale("log")
    ax_d.set_xlim(x_lo, x_hi)
    ax_d.set_ylim(4.0, 1100.0)
    ax_d.set_xticks(pars)
    ax_d.set_yticks([10, 30, 100, 300, 1000])
    ax_d.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_d.minorticks_off()
    ax_d.set_xlabel("Concurrency", labelpad=3)
    ax_d.set_ylabel("TTFT P90 (s, log)", labelpad=4)
    ax_d.grid(axis="y", ls=":", alpha=0.35, color="#888888")
    ax_d.set_title(r"$\mathbf{(d)}$ Tail Prefill Latency (TTFT P90)", fontsize=11.8, pad=6)

    handles = [
        Line2D(
            [0], [0], color=STYLES[k]["color"], marker=STYLES[k]["marker"],
            lw=STYLES[k]["lw"], ms=STYLES[k]["ms"], label=STYLES[k]["label"],
        )
        for k in SYS_KEYS
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.52, 0.995), columnspacing=1.3, handlelength=1.8,
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.895, bottom=0.095, wspace=0.25, hspace=0.38)

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"fig_paper_tracelab_glm51_4panel.{ext}"
        plt.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
        print("Saved:", out)
    plt.close(fig)


def plot_mistral4_4panel(data: dict) -> None:
    """2x2 Camera-Ready Mistral-Large-4 TraceLab Ultra-Long Figure (Full [0,1800)s)."""
    set_paper_rc(11.5)
    d = data["full"]["mistral4"]
    pars = d["pars"]
    par_x = np.array(pars, dtype=float)
    x_span = par_x[-1] - par_x[0]
    x_lo = par_x[0] - x_span * 0.09
    x_hi = par_x[-1] + x_span * 0.09

    def _plot_series(ax, skey, get_y):
        st = STYLES[skey]
        pts = [(p, get_y(d[skey][str(p)])) for p in pars if str(p) in d[skey]]
        if not pts:
            return [], []
        xs = np.array([t[0] for t in pts], dtype=float)
        ys = np.array([t[1] for t in pts], dtype=float)
        valid_idx = [pars.index(int(x)) for x in xs]
        seg_start = 0
        for k in range(1, len(valid_idx)):
            if valid_idx[k] != valid_idx[k - 1] + 1:
                ax.plot(xs[seg_start:k], ys[seg_start:k], color=st["color"], marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"])
                ax.plot([xs[k - 1], xs[k]], [ys[k - 1], ys[k]], color=st["color"], ls=":", lw=1.15, alpha=0.65, zorder=st["zorder"] - 1)
                seg_start = k
        ax.plot(xs[seg_start:], ys[seg_start:], color=st["color"], marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"])
        return xs, ys

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), dpi=300)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # --- Panel (a): Goodput vs Concurrency (25ms ITL / 30s TTFT, matching AgentX Fig 1c) ---
    peaks = {}
    for skey in SYS_KEYS:
        xs, ys = _plot_series(ax_a, skey, lambda v: v["sla"]["25ms_30s"]["gp"])
        if len(ys):
            bi = int(np.argmax(ys))
            px, py = xs[bi], ys[bi]
            peaks[skey] = (px, py)
            st = STYLES[skey]
            ax_a.plot([x_lo, px], [py, py], color=st["color"], ls="--", lw=0.75, alpha=0.55, zorder=1)
            ax_a.plot([px, px], [0, py], color=st["color"], ls="--", lw=0.75, alpha=0.55, zorder=1)

    if "ukv" in peaks:
        up, uv = peaks["ukv"]
        best_other = max(peaks.get(sk, (0, 0))[1] for sk in ("nonukv", "base", "hs"))
        ax_a.annotate(
            f"+{(uv/best_other - 1)*100:.1f}% vs. best",
            xy=(up, uv), xytext=(up + 6.5, uv + 34),
            ha="center", fontsize=10.0, fontweight="bold", color="#1f77b4",
            arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0),
        )
    ax_a.set_xlim(x_lo, x_hi)
    ax_a.set_ylim(0, 380)
    ax_a.set_xticks(pars)
    ax_a.set_yticks([0, 100, 200, 300])
    ax_a.set_xlabel("Concurrency", labelpad=3)
    ax_a.set_ylabel("Goodput (tok/s)", labelpad=4)
    ax_a.grid(axis="y", ls=":", alpha=0.35, color="#888888")
    ax_a.set_title(r"$\mathbf{(a)}$ Goodput vs. Concurrency (25ms / 30s)", fontsize=11.8, pad=6)

    # --- Panel (b): Peak Goodput across 4 SLA Tiers ---
    tier_specs = [
        ("20ms_10s", "20ms/10s"),
        ("25ms_15s", "25ms/15s"),
        ("25ms_30s", "25ms/30s"),
        ("28p6ms_30s", "28.6ms/30s"),
    ]
    x_pos = np.arange(len(tier_specs))
    w = 0.19
    offsets = {"ukv": -1.5 * w, "nonukv": -0.5 * w, "base": 0.5 * w, "hs": 1.5 * w}
    hatches = {"ukv": "", "nonukv": "\\\\", "base": "", "hs": "///"}

    for skey in SYS_KEYS:
        st = STYLES[skey]
        vals = [
            max((v["sla"][tk]["gp"] for v in d[skey].values()), default=0.0)
            for tk, _ in tier_specs
        ]
        bars = ax_b.bar(
            x_pos + offsets[skey], vals, width=w,
            color=st["color"], edgecolor="#222222", linewidth=0.65,
            hatch=hatches[skey], alpha=0.92, zorder=3,
        )
        if skey == "ukv":
            for i, (bar, v) in enumerate(zip(bars, vals)):
                tk = tier_specs[i][0]
                best_other = max(
                    max((x["sla"][tk]["gp"] for x in d[sk].values()), default=0.0)
                    for sk in ("nonukv", "base", "hs")
                )
                pct = (v / best_other - 1.0) * 100.0 if best_other > 0 else 0.0
                ax_b.text(
                    bar.get_x() + bar.get_width() / 2.0, v + 7,
                    f"+{pct:.0f}%" if pct >= 0 else f"{pct:.0f}%",
                    ha="center", va="bottom",
                    fontsize=9.0, fontweight="bold", color="#1f77b4",
                )

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([lbl for _, lbl in tier_specs], fontsize=9.8)
    ax_b.set_ylim(0, 355)
    ax_b.set_yticks([0, 100, 200, 300])
    ax_b.set_ylabel("Peak Goodput (tok/s)", labelpad=4)
    ax_b.grid(axis="y", ls=":", alpha=0.35, color="#888888")
    ax_b.set_title(r"$\mathbf{(b)}$ Peak Goodput across SLA Tiers", fontsize=11.8, pad=6)

    # --- Panel (c): SLO Attainment (%) vs Concurrency (25ms / 30s) ---
    ax_c.axhline(90.0, color="#666666", ls="--", lw=1.0, zorder=1)
    ax_c.text(x_hi - 0.5, 91.5, "90% SLO", ha="right", va="bottom", fontsize=9.5, color="#555555")
    for skey in SYS_KEYS:
        _plot_series(ax_c, skey, lambda v: v["sla"]["25ms_30s"]["att"])
    ax_c.set_xlim(x_lo, x_hi)
    ax_c.set_ylim(-3, 105)
    ax_c.set_xticks(pars)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Concurrency", labelpad=3)
    ax_c.set_ylabel("SLO Attainment (%)", labelpad=4)
    ax_c.grid(axis="y", ls=":", alpha=0.35, color="#888888")
    ax_c.set_title(r"$\mathbf{(c)}$ SLO Attainment (25ms / 30s)", fontsize=11.8, pad=6)

    # --- Panel (d): TTFT P90 (s) vs Concurrency ---
    ax_d.axhline(30.0, color="#666666", ls="--", lw=0.95, zorder=1)
    ax_d.text(x_lo + 0.6, 33.5, "30s SLO", ha="left", va="bottom", fontsize=9.2, color="#555555")
    for skey in SYS_KEYS:
        _plot_series(ax_d, skey, lambda v: v["ttft_p90_s"])
    if "32" in d["ukv"] and "32" in d["base"]:
        u32 = d["ukv"]["32"]["ttft_p90_s"]
        b32 = d["base"]["32"]["ttft_p90_s"]
        ax_d.annotate(
            f"{b32/u32:.1f}× lower\nvs. vLLM DP8",
            xy=(32, u32), xytext=(27.0, 10.5), ha="center",
            fontsize=9.2, fontweight="bold", color="#1f77b4",
            arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0),
        )
    ax_d.set_yscale("log")
    ax_d.set_xlim(x_lo, x_hi)
    ax_d.set_ylim(6.5, 3200.0)
    ax_d.set_xticks(pars)
    ax_d.set_yticks([10, 30, 100, 300, 1000, 3000])
    ax_d.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_d.minorticks_off()
    ax_d.set_xlabel("Concurrency", labelpad=3)
    ax_d.set_ylabel("TTFT P90 (s, log)", labelpad=4)
    ax_d.grid(axis="y", ls=":", alpha=0.35, color="#888888")
    ax_d.set_title(r"$\mathbf{(d)}$ Tail Prefill Latency (TTFT P90)", fontsize=11.8, pad=6)

    handles = [
        Line2D(
            [0], [0], color=STYLES[k]["color"], marker=STYLES[k]["marker"],
            lw=STYLES[k]["lw"], ms=STYLES[k]["ms"], label=STYLES[k]["label"],
        )
        for k in SYS_KEYS
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.52, 0.995), columnspacing=1.3, handlelength=1.8,
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.895, bottom=0.095, wspace=0.25, hspace=0.38)

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"fig_paper_tracelab_mistral4_4panel.{ext}"
        plt.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
        print("Saved:", out)
    plt.close(fig)


def plot_3models_goodput(data: dict) -> None:
    """1x3 Cross-Model TraceLab Goodput (exact mirror of AgentX Figure 1)."""
    set_paper_rc(12.5)
    w = data["full"]

    panels = [
        dict(
            mkey="dsv32", tier="25ms_15s",
            subcap=r"$\mathbf{(a)}$ DeepSeek-V3.2 (135K, 25ms/15s)",
            ylim=(0, 540), yticks=[0, 150, 300, 450],
        ),
        dict(
            mkey="glm51", tier="25ms_15s",
            subcap=r"$\mathbf{(b)}$ GLM-5.1 (149K, 25ms/15s)",
            ylim=(0, 460), yticks=[0, 100, 200, 300, 400],
        ),
        dict(
            mkey="mistral4", tier="25ms_30s",
            subcap=r"$\mathbf{(c)}$ Mistral-Large-4 (530K, 25ms/30s)",
            ylim=(0, 345), yticks=[0, 100, 200, 300],
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.85), dpi=300)

    for idx, (ax, pinfo) in enumerate(zip(axes, panels)):
        m = w[pinfo["mkey"]]
        avail_pars = [p for p in m["pars"] if any(str(p) in m[sk] for sk in SYS_KEYS)]
        pars = avail_pars if avail_pars else m["pars"]
        par_x = np.array(pars, dtype=float)
        x_span = max(1.0, par_x[-1] - par_x[0])
        x_lo = par_x[0] - x_span * 0.09
        x_hi = par_x[-1] + x_span * 0.09

        for skey in SYS_KEYS:
            st = STYLES[skey]
            pts = [(p, m[skey][str(p)]["sla"][pinfo["tier"]]["gp"]) for p in pars if str(p) in m[skey]]
            if not pts:
                continue
            xs = np.array([t[0] for t in pts], dtype=float)
            ys = np.array([t[1] for t in pts], dtype=float)
            # Bridge missing interior point with dotted segment if any
            valid_idx = [pars.index(int(x)) for x in xs]
            seg_start = 0
            for k in range(1, len(valid_idx)):
                if valid_idx[k] != valid_idx[k - 1] + 1:
                    ax.plot(xs[seg_start:k], ys[seg_start:k], color=st["color"], marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"])
                    ax.plot([xs[k - 1], xs[k]], [ys[k - 1], ys[k]], color=st["color"], ls=":", lw=1.15, alpha=0.65, zorder=st["zorder"] - 1)
                    seg_start = k
            ax.plot(xs[seg_start:], ys[seg_start:], color=st["color"], marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"])

            bi = int(np.argmax(ys))
            px, py = xs[bi], ys[bi]
            ax.plot([x_lo, px], [py, py], color=st["color"], ls="--", lw=0.75, alpha=0.55, zorder=1)
            ax.plot([px, px], [0, py], color=st["color"], ls="--", lw=0.75, alpha=0.55, zorder=1)

        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(*pinfo["ylim"])
        ax.set_xticks(par_x)
        ax.set_yticks(pinfo["yticks"])
        if idx == 0:
            ax.set_ylabel("Goodput (tok/s)", labelpad=4)
        ax.set_xlabel("Concurrency", labelpad=3)
        ax.text(0.5, -0.37, pinfo["subcap"], transform=ax.transAxes, ha="center", va="top", fontsize=12.2)

    handles = [
        Line2D([0], [0], color=STYLES[k]["color"], marker=STYLES[k]["marker"], lw=STYLES[k]["lw"], ms=STYLES[k]["ms"], label=STYLES[k]["label"])
        for k in SYS_KEYS
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.525, 1.04), columnspacing=1.3, handlelength=1.8,
    )
    fig.subplots_adjust(left=0.075, right=0.992, top=0.85, bottom=0.28, wspace=0.22)

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"fig_paper_tracelab_goodput_3models.{ext}"
        plt.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
        print("Saved:", out)
    plt.close(fig)


def plot_3models_pareto(data: dict) -> None:
    """1x3 Cross-Model TraceLab Decode Pareto Frontier (exact mirror of AgentX Figure 2)."""
    set_paper_rc(11.0)
    w = data["full"]

    panels = [
        dict(
            mkey="dsv32",
            subcap=r"$\mathbf{(a)}$ DeepSeek-V3.2 (135K)",
            xlim=(11.5, 21.0), xticks=[12, 14, 16, 18, 20],
            ylim=(360, 650), yticks=[400, 500, 600],
            ref_itls=[20.0],
        ),
        dict(
            mkey="glm51",
            subcap=r"$\mathbf{(b)}$ GLM-5.1 (149K)",
            xlim=(11.2, 23.8), xticks=[12, 15, 18, 21],
            ylim=(190, 580), yticks=[200, 300, 400, 500],
            ref_itls=[20.0],
        ),
        dict(
            mkey="mistral4",
            subcap=r"$\mathbf{(c)}$ Mistral-Large-4 (530K)",
            xlim=(10.5, 24.0), xticks=[12, 15, 18, 21, 24],
            ylim=(85, 365), yticks=[100, 180, 260, 340],
            ref_itls=[20.0],
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 2.85), dpi=300)

    for idx, (ax, pinfo) in enumerate(zip(axes, panels)):
        m = w[pinfo["mkey"]]
        pars = m["pars"]
        for rx in pinfo["ref_itls"]:
            ax.axvline(rx, color="#999999", ls="--", lw=0.85, alpha=0.8, zorder=1)

        for skey in SYS_KEYS:
            st = STYLES[skey]
            pts = [
                (m[skey][str(p)]["itl_p50_ms"], m[skey][str(p)]["srv_gen"])
                for p in pars if str(p) in m[skey]
            ]
            if not pts:
                continue
            pareto, dom = pareto_split(pts)
            px = [t[0] for t in pareto]
            py = [t[1] for t in pareto]
            ax.plot(px, py, color=st["color"], marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"])
            if py:
                ax.plot([pinfo["xlim"][0], px[-1]], [py[-1], py[-1]], color=st["color"], ls="--", lw=0.75, alpha=0.50, zorder=1)
            if dom:
                ax.scatter(
                    [t[0] for t in dom], [t[1] for t in dom],
                    facecolors="none", edgecolors=st["color"], marker=st["marker"],
                    s=24, linewidths=1.0, alpha=0.55, zorder=st["zorder"] - 1,
                )

        ax.set_xlim(*pinfo["xlim"])
        ax.set_ylim(*pinfo["ylim"])
        ax.set_xticks(pinfo["xticks"])
        ax.set_yticks(pinfo["yticks"])
        if idx == 0:
            ax.set_ylabel("Throughput (tok/s)", labelpad=4)
        ax.set_xlabel("Median ITL (ms)", labelpad=3)
        ax.text(0.5, -0.37, pinfo["subcap"], transform=ax.transAxes, ha="center", va="top", fontsize=11.5)

    handles = [
        Line2D([0], [0], color=STYLES[k]["color"], marker=STYLES[k]["marker"], lw=STYLES[k]["lw"], ms=STYLES[k]["ms"], label=STYLES[k]["label"])
        for k in SYS_KEYS
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.525, 1.04), columnspacing=1.3, handlelength=1.8,
    )
    fig.subplots_adjust(left=0.075, right=0.992, top=0.85, bottom=0.28, wspace=0.22)

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"fig_paper_tracelab_pareto_3models.{ext}"
        plt.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
        print("Saved:", out)
    plt.close(fig)


def main() -> None:
    data = collect_all()
    plot_dsv32_4panel(data)
    plot_glm51_4panel(data)
    plot_mistral4_4panel(data)
    plot_3models_goodput(data)
    plot_3models_pareto(data)

    print("\n=== TraceLab Peak Goodput Summary (Full [0, 1800)s) ===")
    for mkey, tier in [("dsv32", "25ms_15s"), ("glm51", "25ms_15s"), ("mistral4", "25ms_30s")]:
        m = data["full"][mkey]
        print(f"[{mkey} · {tier}]")
        peaks = {}
        for skey in SYS_KEYS:
            pts = [(int(p), v["sla"][tier]["gp"]) for p, v in m[skey].items()]
            if not pts:
                continue
            bp, bv = max(pts, key=lambda t: t[1])
            peaks[skey] = (bp, bv)
            print(f"  {skey:6s}: peak={bv:6.1f} tok/s @ P{bp} (n={len(pts)}/{len(m['pars'])})")
        if "ukv" in peaks:
            ub = peaks["ukv"][1]
            for other in ("nonukv", "base", "hs"):
                if other in peaks and peaks[other][1] > 0:
                    print(f"    UKV vs {other}: +{(ub/peaks[other][1]-1)*100:.1f}% ({ub/peaks[other][1]:.2f}x)")


if __name__ == "__main__":
    main()
