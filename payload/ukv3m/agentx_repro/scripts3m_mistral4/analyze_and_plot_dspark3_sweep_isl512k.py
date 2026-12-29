#!/usr/bin/env python3
"""Multi-SLA & Concurrency-Scaling (P32 / P48 / P64) Analyzer & Plotter for
Mistral-Large-4-1T-A52B-NVFP4 DSpark (k=3) vs No-MTP on 32xH20-3e (2P2D, ISL~512K).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SC_DIR = Path(
    "/dockerdata/ukv3m/agentx_repro/experiments/"
    "glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n"
)
sys.path.insert(0, str(SC_DIR))

import analyze_12n as a12  # noqa: E402
from analyze import _client_logs, _metric, _profiling_window  # noqa: E402

SLA_TIERS = (
    ("strict_20ms_10s", 20.0, 10.0),
    ("standard_25ms_15s", 25.0, 15.0),
    ("inferencex_28p6ms_15s", 28.6, 15.0),
    ("relaxed_28p6ms_30s", 28.6, 30.0),
    ("longctx_28p6ms_60s", 28.6, 60.0),
    ("longctx_33p3ms_30s", 33.3, 30.0),
    ("longctx_35ms_60s", 35.0, 60.0),
    ("longctx_40ms_60s", 40.0, 60.0),
    ("longctx_50ms_120s", 50.0, 120.0),
)


def evaluate_case(case_dir: Path, skip_s: float) -> dict[str, Any]:
    a12.JOINT_SLA_TIERS = SLA_TIERS
    return a12.analyze_case(str(case_dir), skip_s)


def summarize_one(r: dict[str, Any]) -> dict[str, Any]:
    sw = r.get("send_window") or {}
    dec = sw.get("decode") or {}
    pre = sw.get("prefill") or {}
    pt = pre.get("prefill_tokens") or {}
    sd = dec.get("spec_decode") or {}
    insts = sw.get("instances") or {}
    preempts = sum(
        (v.get("preemptions") or 0.0)
        for k, v in insts.items()
        if k.startswith("d")
    )
    hw = sw.get("handoff_wait") or {}
    return {
        "case": r["case"],
        "status": r["status"],
        "parallel": r["parallel"],
        "reqs": r["profile_requests"],
        "errs": r["error_records"],
        "isl_mean": (r.get("input_tokens") or {}).get("mean"),
        "osl_mean": (r.get("output_tokens") or {}).get("mean"),
        "win_out_tok_s": sw.get("output_tok_s_est"),
        "srv_gen_tok_s": dec.get("server_gen_tok_s"),
        "accept_len": sd.get("accept_len"),
        "ttft_s": {k: (v / 1000.0 if v is not None else None) for k, v in (r.get("ttft_ms") or {}).items()},
        "itl_ms": r.get("itl_ms") or {},
        "d_run_mean": (dec.get("running_sum") or {}).get("mean"),
        "d_wait_mean": (dec.get("waiting_sum") or {}).get("mean"),
        "d_kv_mean": (dec.get("kv_usage_mean") or {}).get("mean"),
        "d_kv_max": (dec.get("kv_usage_busiest_rank") or {}).get("max"),
        "d_preemptions": preempts,
        "l1_hit": pt.get("local_hits_ratio"),
        "l3_hit": pt.get("store_hits_ratio"),
        "handoff_d_after_p_s": (hw.get("d_first_after_p_done_s") or {}).get("mean"),
        "joint_sla": r.get("joint_sla") or {},
    }


def make_figure(data: dict[str, dict[str, dict[str, Any]]], out_png: Path, win: str, title_win: str) -> None:
    w = data[win]
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.0), dpi=180)
    fig.suptitle(
        f"Mistral-Large-4-1T-A52B-NVFP4 | DSpark (k=3) P32→P48→P64 Scaling vs. No-MTP P32 | 32×H20-3e ISL ~512K ({title_win})",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    pars = [32, 48, 64]
    c_base = "#64748B"
    c_hs = "#F59E0B"
    c_ukv = "#10B981"

    # (a) Concurrency scaling: Raw Throughput & InferenceX 28.6ms^15s Goodput
    ax = axes[0, 0]
    b_raw = [w[f"base_dspark_p{p}"]["win_out_tok_s"] or 0 for p in pars]
    h_raw = [w[f"hisparse_dspark_p{p}"]["win_out_tok_s"] or 0 for p in pars]
    b_sla = [(w[f"base_dspark_p{p}"]["joint_sla"]["inferencex_28p6ms_15s"]["joint_goodput_tok_s"] or 0) for p in pars]
    h_sla = [(w[f"hisparse_dspark_p{p}"]["joint_sla"]["inferencex_28p6ms_15s"]["joint_goodput_tok_s"] or 0) for p in pars]

    ax.plot(pars, h_raw, "-o", color=c_hs, linewidth=2.5, markersize=8, label="HiSparse DP8 + DSpark k=3 (Raw tok/s)")
    ax.plot(pars, b_raw, "-s", color=c_base, linewidth=2.5, markersize=8, label="Base DP8 + DSpark k=3 (Raw tok/s)")
    ax.plot(pars, h_sla, "--^", color="#D97706", linewidth=2.0, markersize=7, label="HiSparse + DSpark (28.6ms∧15s Goodput)")
    ax.plot(pars, b_sla, "--v", color="#334155", linewidth=2.0, markersize=7, label="Base + DSpark (28.6ms∧15s Goodput)")
    if "ukv_nomtp_p32" in w:
        ukv_raw = w["ukv_nomtp_p32"]["win_out_tok_s"] or 0
        ukv_sla = w["ukv_nomtp_p32"]["joint_sla"]["inferencex_28p6ms_15s"]["joint_goodput_tok_s"] or 0
        ax.scatter([32], [ukv_raw], color=c_ukv, s=110, marker="D", zorder=6, label=f"UKV TP4 No-MTP P32 Raw ({ukv_raw:.0f})")
        ax.scatter([32], [ukv_sla], color="#047857", s=110, marker="*", zorder=6, label=f"UKV TP4 No-MTP P32 28.6ms∧15s ({ukv_sla:.0f})")
    for p, hr, br, hs, bs in zip(pars, h_raw, b_raw, h_sla, b_sla):
        h_dy = 9 if hr >= br else -14
        b_dy = -14 if hr >= br else 9
        ax.annotate(f"{hr:.0f}", (p, hr), textcoords="offset points", xytext=(0, h_dy), ha="center", fontsize=8.5, fontweight="bold", color="#B45309")
        ax.annotate(f"{br:.0f}", (p, br), textcoords="offset points", xytext=(0, b_dy), ha="center", fontsize=8.5, fontweight="bold", color="#334155")
    ax.set_xticks(pars)
    ax.set_xticklabels([f"P={p}" for p in pars], fontsize=10)
    ax.set_ylabel("Output Throughput / Goodput (tok/s)", fontsize=10)
    ax.set_title("(a) Concurrency Scaling Wall (P32 → P48 → P64) at ISL ~512K", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8, loc="upper right")
    ax.set_ylim(0, max(480, max(h_raw + b_raw) * 1.18))

    # (b) P32 DSpark vs No-MTP Multi-SLA Goodput Comparison
    ax = axes[0, 1]
    tiers = [
        ("raw", "Raw Gen"),
        ("standard_25ms_15s", "25ms∧15s"),
        ("inferencex_28p6ms_15s", "28.6ms∧15s"),
        ("relaxed_28p6ms_30s", "28.6ms∧30s"),
        ("longctx_28p6ms_60s", "28.6ms∧60s"),
        ("longctx_40ms_60s", "40ms∧60s"),
    ]
    comp_keys = [
        ("base_nomtp_p32", "Base No-MTP", "#94A3B8"),
        ("hisparse_nomtp_p32", "HiSparse No-MTP", "#FCD34D"),
        ("ukv_nomtp_p32", "UKV TP4 No-MTP", c_ukv),
        ("base_dspark_p32", "Base + DSpark k=3", "#334155"),
        ("hisparse_dspark_p32", "HiSparse + DSpark k=3", "#D97706"),
    ]
    x = np.arange(len(tiers))
    bw = 0.16
    for idx, (ck, lbl, col) in enumerate(comp_keys):
        if ck not in w:
            continue
        vals = []
        for tk, _ in tiers:
            if tk == "raw":
                vals.append(w[ck]["win_out_tok_s"] or 0.0)
            else:
                vals.append((w[ck]["joint_sla"].get(tk) or {}).get("joint_goodput_tok_s") or 0.0)
        bars = ax.bar(x + (idx - 2) * bw, vals, width=bw, color=col, label=lbl, edgecolor="#1E293B", linewidth=0.5)
        for b, v in zip(bars, vals):
            if v >= 20:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 4, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([t[1] for t in tiers], fontsize=8.5)
    ax.set_ylabel("Goodput / Throughput (tok/s)", fontsize=10)
    ax.set_title("(b) P=32 Multi-SLA Goodput: DSpark k=3 vs. No-MTP Baselines", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.6, loc="upper left", ncol=2)
    ax.set_ylim(0, max(480, ax.get_ylim()[1] * 1.18))

    # (c) Queue Collapse & Prefix Cache Cliff across P32 -> P48 -> P64
    ax = axes[1, 0]
    b_wait = [w[f"base_dspark_p{p}"]["d_wait_mean"] or 0 for p in pars]
    h_wait = [w[f"hisparse_dspark_p{p}"]["d_wait_mean"] or 0 for p in pars]
    b_hit = [100.0 * ((w[f"base_dspark_p{p}"]["l1_hit"] or 0) + (w[f"base_dspark_p{p}"]["l3_hit"] or 0)) for p in pars]
    h_hit = [100.0 * ((w[f"hisparse_dspark_p{p}"]["l1_hit"] or 0) + (w[f"hisparse_dspark_p{p}"]["l3_hit"] or 0)) for p in pars]
    xp = np.arange(len(pars))
    ax.bar(xp - 0.18, b_wait, width=0.34, color=c_base, edgecolor="#1E293B", label="Base + DSpark: D_wait mean (reqs)")
    ax.bar(xp + 0.18, h_wait, width=0.34, color=c_hs, edgecolor="#1E293B", label="HiSparse + DSpark: D_wait mean (reqs)")
    for i, (bwv, hwv) in enumerate(zip(b_wait, h_wait)):
        ax.text(i - 0.18, bwv + 1.2, f"{bwv:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.text(i + 0.18, hwv + 1.2, f"{hwv:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2 = ax.twinx()
    ax2.plot(xp, b_hit, "--s", color="#1E293B", linewidth=2.0, label="Base L1+L3 Hit Rate (%)")
    ax2.plot(xp, h_hit, "--o", color="#B45309", linewidth=2.0, label="HiSparse L1+L3 Hit Rate (%)")
    ax2.set_ylabel("Prefill L1+L3 Cache Hit Rate (%)", fontsize=10)
    ax2.set_ylim(0, 112)
    ax.set_xticks(xp)
    ax.set_xticklabels([f"P={p}" for p in pars], fontsize=10)
    ax.set_ylabel("Mean Decode Waiting Queue (reqs)", fontsize=10)
    ax.set_title("(c) Dual Collapse Mechanism: D_wait Explosion & L1+L3 Cache Cliff", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.8, loc="upper left")

    # (d) ITL P50/P90 & TTFT P50 across P32..P64 + No-MTP P32
    ax = axes[1, 1]
    pts = [
        ("Base\nNo-MTP P32", "base_nomtp_p32"),
        ("HiSparse\nNo-MTP P32", "hisparse_nomtp_p32"),
        ("UKV TP4\nNo-MTP P32", "ukv_nomtp_p32"),
        ("Base\nDSpark P32", "base_dspark_p32"),
        ("HiSparse\nDSpark P32", "hisparse_dspark_p32"),
        ("Base\nDSpark P48", "base_dspark_p48"),
        ("HiSparse\nDSpark P48", "hisparse_dspark_p48"),
        ("Base\nDSpark P64", "base_dspark_p64"),
        ("HiSparse\nDSpark P64", "hisparse_dspark_p64"),
    ]
    x4 = np.arange(len(pts))
    itl50 = [(w[k]["itl_ms"].get("p50") or 0) if w[k]["reqs"] > 0 else 0.0 for _, k in pts]
    ttft50 = [(w[k]["ttft_s"].get("p50") or np.nan) if w[k]["reqs"] > 0 else np.nan for _, k in pts]
    ax.bar(x4, itl50, width=0.55, color=["#94A3B8", "#FCD34D", c_ukv, c_base, c_hs, c_base, c_hs, c_base, c_hs], edgecolor="#1E293B", alpha=0.85, label="ITL P50 (ms)")
    ax.axhline(28.6, color="#DC2626", linestyle="--", linewidth=1.1, label="28.6 ms ITL SLO")
    for i, ((_, k), v) in enumerate(zip(pts, itl50)):
        lbl = f"{v:.1f}ms" if w[k]["reqs"] > 0 else "0 reqs\n(stalled)"
        ax.text(i, v + 0.7, lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#DC2626" if w[k]["reqs"] == 0 else "#0F172A")
    ax3 = ax.twinx()
    valid_idx = [i for i, v in enumerate(ttft50) if np.isfinite(v) and v > 0]
    ax3.plot([x4[i] for i in valid_idx], [ttft50[i] for i in valid_idx], "-D", color="#DC2626", linewidth=2.0, markersize=6, label="TTFT P50 (s, log)")
    ax3.set_yscale("log")
    ax3.set_ylabel("TTFT P50 (s, log scale)", fontsize=10, color="#DC2626")
    ax3.set_ylim(5, 4000)
    ax.set_xticks(x4)
    ax.set_xticklabels([p[0] for p in pts], fontsize=7.5)
    ax.set_ylabel("ITL P50 (ms)", fontsize=10)
    ax.set_ylim(0, 48)
    ax.set_title("(d) ITL P50 Speedup vs. TTFT P50 Queueing Wall", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax3.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.8, loc="upper left")

    plt.tight_layout(rect=(0, 0, 1, 0.955))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def png_to_b64(path: Path) -> str:
    im = Image.open(path).convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    r_nomtp = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_isl512k_20261129/mistral4")
    r_dspark = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4")

    cases = {
        "base_nomtp_p32": r_nomtp / "base_dp8/p32/base_dp8_p32",
        "hisparse_nomtp_p32": r_nomtp / "hisparse_dp8/p32/hisparse_dp8_p32",
        "ukv_nomtp_p32": r_nomtp / "ukv_tp4/p32_r12_popt_c2k_minl_csa16_safenvls",
        "base_dspark_p32": r_dspark / "base_dp8/p32/base_dp8_dspark3_p32",
        "base_dspark_p48": r_dspark / "base_dp8/p48/base_dp8_dspark3_p48",
        "base_dspark_p64": r_dspark / "base_dp8/p64/base_dp8_dspark3_p64_fresh",
        "hisparse_dspark_p32": r_dspark / "hisparse_dp8/p32/hisparse_dp8_dspark3_p32",
        "hisparse_dspark_p48": r_dspark / "hisparse_dp8/p48/hisparse_dp8_dspark3_p48_fresh",
        "hisparse_dspark_p64": r_dspark / "hisparse_dp8/p64/hisparse_dp8_dspark3_p64",
    }

    out: dict[str, dict[str, Any]] = {"full_0_1800": {}, "steady_900_1800": {}}
    for k, d in cases.items():
        if not d.exists():
            print(f"SKIP missing {k}: {d}")
            continue
        out["full_0_1800"][k] = summarize_one(evaluate_case(d, 0.0))
        out["steady_900_1800"][k] = summarize_one(evaluate_case(d, 900.0))

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")

    out_dir = Path(args.out_dir)
    make_figure(out, out_dir / "mistral4_dspark3_p32_p48_p64_full1800.png", "full_0_1800", "Full Window [0, 1800)s")
    make_figure(out, out_dir / "mistral4_dspark3_p32_p48_p64_steady900.png", "steady_900_1800", "Steady Window [900, 1800)s")

    for win in ("full_0_1800", "steady_900_1800"):
        print(f"\n================ {win} ================")
        for k, s in out[win].items():
            sla = s["joint_sla"]
            g25 = (sla.get("standard_25ms_15s") or {}).get("joint_goodput_tok_s") or 0
            g28 = (sla.get("inferencex_28p6ms_15s") or {}).get("joint_goodput_tok_s") or 0
            g30 = (sla.get("relaxed_28p6ms_30s") or {}).get("joint_goodput_tok_s") or 0
            g60 = (sla.get("longctx_28p6ms_60s") or {}).get("joint_goodput_tok_s") or 0
            g40 = (sla.get("longctx_40ms_60s") or {}).get("joint_goodput_tok_s") or 0
            a28 = (sla.get("inferencex_28p6ms_15s") or {}).get("joint_attainment_pct") or 0
            a30 = (sla.get("relaxed_28p6ms_30s") or {}).get("joint_attainment_pct") or 0
            a60 = (sla.get("longctx_28p6ms_60s") or {}).get("joint_attainment_pct") or 0
            print(
                f"{k:22s} reqs={s['reqs']:3d} err={s['errs']} raw={s['win_out_tok_s'] or 0:6.1f} "
                f"acc={s['accept_len'] or 0:4.2f} "
                f"TTFT(m/50/90)={s['ttft_s'].get('mean') or 0:6.1f}/{s['ttft_s'].get('p50') or 0:6.1f}/{s['ttft_s'].get('p90') or 0:6.1f}s "
                f"ITL(m/50/90/99)={s['itl_ms'].get('mean') or 0:5.1f}/{s['itl_ms'].get('p50') or 0:4.1f}/{s['itl_ms'].get('p90') or 0:5.1f}/{s['itl_ms'].get('p99') or 0:6.1f}ms "
                f"Dwait={s['d_wait_mean'] or 0:5.1f} L1/L3={(s['l1_hit'] or 0)*100:4.1f}/{(s['l3_hit'] or 0)*100:4.1f}% "
                f"G[25∧15={g25:5.1f} 28.6∧15={g28:5.1f}({a28:4.1f}%) 28.6∧30={g30:5.1f}({a30:4.1f}%) 28.6∧60={g60:5.1f}({a60:4.1f}%) 40∧60={g40:5.1f}]"
            )


if __name__ == "__main__":
    main()
