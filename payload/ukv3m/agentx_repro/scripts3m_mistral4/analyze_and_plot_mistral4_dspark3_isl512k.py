#!/usr/bin/env python3
"""4-Line Multi-SLA & Micro-Architectural Analyzer + Plotter for
32-Card (2P2D) Mistral-Large-4-1T-A52B-NVFP4 + DSpark (k=3) AgentX ISL~512K Benchmark.

Compares:
  1. base_dp8        : Upstream V2 Runner Base DP8 + DSpark k=3 (HBM only)
  2. base_dp8_ukv_v1 : UKV V1 Runner Base DP8 + DSpark k=3 (UNIFIED_KV=0, Gate 2 baseline)
  3. hisparse_dp8    : Upstream V2 Runner HiSparse DP8 + DSpark k=3 (HBM + 64G Host/rank)
  4. ukv_tp4         : UKV V1 Runner TP4 + DSpark k=3 (CSA=16 + Safe NVLS + FSG next_n=4)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SC_DIR = Path(
    "/dockerdata/ukv3m/agentx_repro/experiments/"
    "glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n"
)
sys.path.insert(0, str(SC_DIR))

import analyze_12n as a12  # noqa: E402
from analyze import _client_logs, _metric, _profiling_window  # noqa: E402

EXTENDED_SLA_TIERS = (
    ("strict_20ms_10s", 20.0, 10.0),
    ("standard_25ms_15s", 25.0, 15.0),
    ("inferencex_28p6ms_15s", 28.6, 15.0),
    ("relaxed_28p6ms_30s", 28.6, 30.0),
    ("longctx_28p6ms_60s", 28.6, 60.0),
    ("longctx_33p3ms_15s", 33.3, 15.0),
    ("longctx_33p3ms_30s", 33.3, 30.0),
    ("longctx_33p3ms_60s", 33.3, 60.0),
    ("longctx_35ms_30s", 35.0, 30.0),
    ("longctx_35ms_60s", 35.0, 60.0),
    ("longctx_40ms_30s", 40.0, 30.0),
    ("longctx_40ms_60s", 40.0, 60.0),
    ("longctx_45ms_60s", 45.0, 60.0),
    ("longctx_50ms_120s", 50.0, 120.0),
)


def load_profile_records(case_dir: Path) -> list[dict[str, Any]]:
    p = case_dir / "perf_out" / "aiperf" / "profile_export.jsonl"
    if not p.exists():
        p = case_dir / "aiperf" / "profile_export.jsonl"
    rows = []
    for line in p.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        meta = rec.get("metadata") or {}
        if meta.get("benchmark_phase") == "profiling":
            rows.append(rec)
    return rows


def extract_spec_decode_stats(case_dir: Path) -> dict[str, Any]:
    """Extract cumulative DSpark draft / accept stats from metrics_timeline.jsonl."""
    mt = case_dir / "metrics_timeline.jsonl"
    if not mt.exists():
        return {}
    last_line = ""
    with mt.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                last_line = line
    if not last_line:
        return {}
    row = json.loads(last_line)
    drafts = 0.0
    accepted = 0.0
    draft_toks = 0.0
    # Format 1: run_4p4d_mistral4_dp4 (row["d"] = {"t1": {...}, "t2": {...}})
    if isinstance(row.get("d"), dict):
        for dm in row["d"].values():
            if isinstance(dm, dict):
                drafts += float(dm.get("vllm:spec_decode_num_drafts_total", 0.0) or 0.0)
                accepted += float(
                    dm.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) or 0.0
                )
                draft_toks += float(
                    dm.get("vllm:spec_decode_num_draft_tokens_total", 0.0) or 0.0
                )
    # Format 2: run_2p2d_mistral4_dp8_agentx (row["instances"] or row["decode"])
    for key in ("instances", "decode", "servers"):
        sub = row.get(key)
        if isinstance(sub, dict):
            for name, m in sub.items():
                if isinstance(m, dict) and (name.startswith("d") or "decode" in name):
                    drafts += float(
                        m.get("vllm:spec_decode_num_drafts_total", 0.0) or 0.0
                    )
                    accepted += float(
                        m.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) or 0.0
                    )
                    draft_toks += float(
                        m.get("vllm:spec_decode_num_draft_tokens_total", 0.0) or 0.0
                    )
    if drafts <= 0:
        return {}
    return {
        "drafts": drafts,
        "draft_tokens": draft_toks,
        "accepted_tokens": accepted,
        "accept_len": 1.0 + accepted / drafts,
        "accept_rate": accepted / max(draft_toks, 1.0),
    }


def evaluate_extended_slas(
    case_dir: Path, skip_seconds: float = 0.0
) -> dict[str, Any]:
    a12.JOINT_SLA_TIERS = EXTENDED_SLA_TIERS
    summary = a12.analyze_case(str(case_dir), skip_seconds)

    profile = load_profile_records(case_dir)
    logs = _client_logs(case_dir)
    window = _profiling_window(logs, skip_seconds)
    started = (
        [
            r
            for r in profile
            if r["metadata"]["request_start_ns"] / 1e9 >= window["start"]
        ]
        if window and skip_seconds
        else profile
    )

    summary["raw_ttft_s"] = [
        _metric(r, "time_to_first_token") / 1000.0
        for r in started
        if not r.get("error") and _metric(r, "time_to_first_token") is not None
    ]
    summary["raw_itl_ms"] = [
        _metric(r, "inter_token_latency")
        for r in started
        if not r.get("error") and _metric(r, "inter_token_latency") is not None
    ]
    summary["spec_decode"] = extract_spec_decode_stats(case_dir)
    return summary


def make_plots(
    results: dict[str, dict[str, Any]],
    out_png: Path,
    window_title: str,
) -> None:
    sys_order = [
        k
        for k in ("base_dp8", "base_dp8_ukv_v1", "hisparse_dp8", "ukv_tp4")
        if k in results
    ]
    labels = {
        "base_dp8": "V2 Base DP8\n(HBM Only)",
        "base_dp8_ukv_v1": "V1-UKV Base DP8\n(Gate 2 Pre-CG)",
        "hisparse_dp8": "V2 HiSparse DP8\n(HBM + 64G Host)",
        "ukv_tp4": "V1-UKV TP4\n(CSA16+NVLS+FSG4)",
    }
    colors = {
        "base_dp8": "#64748B",
        "base_dp8_ukv_v1": "#94A3B8",
        "hisparse_dp8": "#F59E0B",
        "ukv_tp4": "#10B981",
    }

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2), dpi=180)
    fig.suptitle(
        f"Mistral-Large-4-1T-A52B-NVFP4 + DSpark (k=3) | 32×H20-3e (2P2D, P=32) | "
        f"AgentX ISL ~512K ({window_title})",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Raw Output Throughput vs Multi-Tier SLA Goodput (tok/s)
    ax = axes[0, 0]
    tier_keys = [
        ("raw", "Raw Gen\n(No SLA)"),
        ("strict_20ms_10s", "Strict\n20ms ∧ 10s"),
        ("standard_25ms_15s", "Standard\n25ms ∧ 15s"),
        ("inferencex_28p6ms_15s", "InferenceX\n28.6ms ∧ 15s"),
        ("relaxed_28p6ms_30s", "Relaxed\n28.6ms ∧ 30s"),
        ("longctx_28p6ms_60s", "LongCtx\n28.6ms ∧ 60s"),
        ("longctx_45ms_60s", "LongCtx-22t/s\n45ms ∧ 60s"),
    ]
    x = np.arange(len(tier_keys))
    w = 0.18
    for idx, sk in enumerate(sys_order):
        r = results[sk]
        sw = r.get("send_window") or {}
        vals = []
        atts = []
        for tk, _ in tier_keys:
            if tk == "raw":
                vals.append(sw.get("output_tok_s_est") or 0.0)
                atts.append(None)
            else:
                sla = r["joint_sla"].get(tk) or {}
                vals.append(sla.get("joint_goodput_tok_s") or 0.0)
                atts.append(sla.get("joint_attainment_pct"))
        bars = ax.bar(
            x + (idx - (len(sys_order) - 1) / 2) * w,
            vals,
            width=w,
            color=colors[sk],
            label=labels[sk].replace("\n", " "),
            edgecolor="#1E293B",
            linewidth=0.6,
        )
        for b, v, att in zip(bars, vals, atts):
            if v > 0:
                if att is None:
                    txt = f"{v:.0f}"
                else:
                    att_s = f"{att:.1f}%" if att < 10.0 else f"{att:.0f}%"
                    txt = f"{v:.0f}\n{att_s}"
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + 4,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=6.0 if att is not None else 6.8,
                    fontweight="bold",
                    linespacing=0.95,
                )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in tier_keys], fontsize=8.5)
    ax.set_ylabel("Output Goodput / Throughput (tok/s)", fontsize=10)
    ax.set_title(
        "(a) Raw Throughput vs. Joint SLA Goodput (tok/s & Attainment %)",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, loc="upper right")
    ax.set_ylim(0, max(540, ax.get_ylim()[1] * 1.20))

    # Panel B: TTFT Distribution (Mean / P50 / P90 / P95)
    ax = axes[0, 1]
    t_metrics = [("mean", "Mean"), ("p50", "P50"), ("p90", "P90"), ("p95", "P95")]
    xt = np.arange(len(t_metrics))
    for idx, sk in enumerate(sys_order):
        ts = results[sk]["ttft_ms"]
        vals = [(ts.get(k) or 0.0) / 1000.0 for k, _ in t_metrics]
        bars = ax.bar(
            xt + (idx - (len(sys_order) - 1) / 2) * w,
            vals,
            width=w,
            color=colors[sk],
            label=labels[sk].replace("\n", " "),
            edgecolor="#1E293B",
            linewidth=0.6,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 2.0,
                f"{v:.1f}s",
                ha="center",
                va="bottom",
                fontsize=7.0,
            )
    ax.axhline(15.0, color="#DC2626", linestyle="--", linewidth=1.0, label="15s TTFT SLO")
    ax.axhline(30.0, color="#2563EB", linestyle=":", linewidth=1.0, label="30s TTFT SLO")
    ax.set_xticks(xt)
    ax.set_xticklabels([lbl for _, lbl in t_metrics], fontsize=9.5)
    ax.set_ylabel("Time To First Token — TTFT (s)", fontsize=10)
    ax.set_title(
        "(b) TTFT Percentiles (Admission Queueing + Prefill + Handoff)",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8, loc="upper left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)

    # Panel C: ITL CDF + SLA Thresholds
    ax = axes[1, 0]
    for sk in sys_order:
        arr = np.sort(np.asarray(results[sk]["raw_itl_ms"], dtype=float))
        if len(arr) > 0:
            y = np.arange(1, len(arr) + 1) / len(arr) * 100.0
            ls = "--" if sk == "base_dp8_ukv_v1" else "-"
            ax.plot(
                arr,
                y,
                linewidth=2.3,
                linestyle=ls,
                color=colors[sk],
                label=(
                    f"{labels[sk].splitlines()[0]} "
                    f"(P50={np.median(arr):.1f}ms, P90={np.percentile(arr, 90):.1f}ms)"
                ),
            )
    for thr, name, col in (
        (20.0, "20ms (50 t/s)", "#047857"),
        (25.0, "25ms (40 t/s)", "#991B1B"),
        (28.6, "28.6ms (35 t/s)", "#DC2626"),
        (35.0, "35ms (28.6 t/s)", "#2563EB"),
    ):
        ax.axvline(thr, color=col, linestyle="--", linewidth=1.0, alpha=0.8)
        ax.text(thr + 0.4, 8 + (thr - 20) * 2.2, name, color=col, fontsize=7.8, rotation=90)
    ax.set_xlim(5, 80)
    ax.set_ylim(0, 103)
    ax.set_xlabel("Per-Request Inter-Token Latency — ITL (ms)", fontsize=10)
    ax.set_ylabel("Requests Meeting ITL ≤ x (%)", fontsize=10)
    ax.set_title(
        "(c) Per-Request ITL CDF (DSpark k=3 + UKV TP4 NVLS vs. DP8)",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, loc="lower right")

    # Panel D: TTFT CDF (Log-Scale X)
    ax = axes[1, 1]
    for sk in sys_order:
        arr = np.sort(np.asarray(results[sk]["raw_ttft_s"], dtype=float))
        if len(arr) > 0:
            y = np.arange(1, len(arr) + 1) / len(arr) * 100.0
            ls = "--" if sk == "base_dp8_ukv_v1" else "-"
            ax.plot(
                np.maximum(arr, 0.2),
                y,
                linewidth=2.3,
                linestyle=ls,
                color=colors[sk],
                label=f"{labels[sk].splitlines()[0]} (P50={np.median(arr):.1f}s, P90={np.percentile(arr, 90):.1f}s)",
            )
    for thr, name, col in (
        (10.0, "10s", "#991B1B"),
        (15.0, "15s", "#DC2626"),
        (30.0, "30s", "#2563EB"),
        (60.0, "60s", "#7C3AED"),
    ):
        ax.axvline(thr, color=col, linestyle="--", linewidth=1.0, alpha=0.8)
        ax.text(thr * 1.05, 10, f"TTFT ≤ {name}", color=col, fontsize=8, rotation=90)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 600)
    ax.set_ylim(0, 103)
    ax.set_xlabel("Time To First Token — TTFT (s, log scale)", fontsize=10)
    ax.set_ylabel("Requests Meeting TTFT ≤ x (%)", fontsize=10)
    ax.set_title(
        "(d) Per-Request TTFT CDF (Log Scale)",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, loc="lower right")

    plt.tight_layout(rect=(0, 0, 1, 0.955))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default="")
    ap.add_argument("--base-v1-dir", default="")
    ap.add_argument("--hisparse-dir", default="")
    ap.add_argument("--ukv-dir", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-steady-png", default="")
    ap.add_argument("--out-full-png", default="")
    args = ap.parse_args()

    dirs = {
        k: Path(v)
        for k, v in (
            ("base_dp8", args.base_dir),
            ("base_dp8_ukv_v1", args.base_v1_dir),
            ("hisparse_dp8", args.hisparse_dir),
            ("ukv_tp4", args.ukv_dir),
        )
        if v and Path(v).exists()
    }

    all_out: dict[str, Any] = {"full_0_1800": {}, "steady_900_1800": {}}
    for k, d in dirs.items():
        all_out["full_0_1800"][k] = evaluate_extended_slas(d, skip_seconds=0.0)
        all_out["steady_900_1800"][k] = evaluate_extended_slas(d, skip_seconds=900.0)

    # Also archive summary_full.json and summary_steady900.json in ukv_dir
    if "ukv_tp4" in dirs:
        for fname, win in (
            ("summary_full.json", "full_0_1800"),
            ("summary_steady900.json", "steady_900_1800"),
        ):
            rec = {
                rk: rv
                for rk, rv in all_out[win]["ukv_tp4"].items()
                if rk not in ("raw_ttft_s", "raw_itl_ms")
            }
            (dirs["ukv_tp4"] / fname).write_text(
                json.dumps(rec, indent=2), encoding="utf-8"
            )

    if args.out_steady_png and all_out["steady_900_1800"]:
        make_plots(
            all_out["steady_900_1800"],
            Path(args.out_steady_png),
            "Steady Window [900, 1800)s",
        )
    if args.out_full_png and all_out["full_0_1800"]:
        make_plots(
            all_out["full_0_1800"],
            Path(args.out_full_png),
            "Full Window [0, 1800)s",
        )

    clean_out: dict[str, Any] = {"full_0_1800": {}, "steady_900_1800": {}}
    for win in ("full_0_1800", "steady_900_1800"):
        for k, r in all_out[win].items():
            rc = {
                rk: rv
                for rk, rv in r.items()
                if rk not in ("raw_ttft_s", "raw_itl_ms")
            }
            clean_out[win][k] = rc
            sw = rc.get("send_window") or {}
            sd = rc.get("spec_decode") or {}
            ttft = rc.get("ttft_ms") or {}
            itl = rc.get("itl_ms") or {}
            print(f"\n=== [{win}] {k} ===")
            print(
                f"  reqs={rc['profile_requests']} errs={rc['error_records']} "
                f"win_tok_s={sw.get('output_tok_s_est') or 0.0:.2f} "
                f"ISL_mean={rc['input_tokens']['mean']:.0f} "
                f"OSL_mean={rc['output_tokens']['mean']:.0f} "
                f"TTFT_p50={(ttft.get('p50') or 0)/1000:.2f}s "
                f"TTFT_p90={(ttft.get('p90') or 0)/1000:.2f}s "
                f"ITL_p50={itl.get('p50') or 0:.2f}ms "
                f"ITL_p90={itl.get('p90') or 0:.2f}ms "
                f"accept_len={sd.get('accept_len') or 0:.4f}"
            )
            for tname, _, _ in EXTENDED_SLA_TIERS:
                s = rc["joint_sla"][tname]
                print(
                    f"    {tname:24s}: joint={s['joint_attainment_pct']:6.2f}% "
                    f"(TTFT={s['ttft_attainment_pct']:6.2f}%, ITL={s['itl_attainment_pct']:6.2f}%) "
                    f"goodput={s['joint_goodput_tok_s'] or 0.0:6.2f} tok/s"
                )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(clean_out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
