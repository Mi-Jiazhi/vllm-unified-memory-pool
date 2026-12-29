#!/usr/bin/env python3
"""Comprehensive Multi-SLA & Micro-Architectural Analyzer + Plotter for
32-Card (2P2D) Mistral-Large-4-1T-A52B-NVFP4 (No-MTP) AgentX ISL~512K Benchmark.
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
    # Standard InferenceX / Production tiers
    ("strict_20ms_10s", 20.0, 10.0),
    ("standard_25ms_15s", 25.0, 15.0),
    ("inferencex_28p6ms_15s", 28.6, 15.0),
    ("relaxed_28p6ms_30s", 28.6, 30.0),
    ("longctx_28p6ms_60s", 28.6, 60.0),
    # 512K Ultra-Long-Context No-MTP tiers (30, 28.6, 25, 22.2, 20 tok/s)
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
    return summary


def make_plots(
    results: dict[str, dict[str, Any]],
    out_png: Path,
    window_title: str,
) -> None:
    sys_order = [k for k in ("base_dp8", "hisparse_dp8", "ukv_tp4") if k in results]
    labels = {
        "base_dp8": "Base DP8\n(HBM Only)",
        "hisparse_dp8": "HiSparse DP8\n(HBM + 64G Host/rank)",
        "ukv_tp4": "UKV TP4 (P-Opt)\n(CSA=16 + NVLS + FSG)",
    }
    colors = {
        "base_dp8": "#64748B",
        "hisparse_dp8": "#F59E0B",
        "ukv_tp4": "#10B981",
    }

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.8), dpi=180)
    fig.suptitle(
        f"Mistral-Large-4-1T-A52B-NVFP4 (No-MTP) | 32×H20-3e (2P2D, P=32) | "
        f"1M AgentX Filtered ISL ~512K ({window_title})",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Raw Output Throughput vs Multi-Tier SLA Goodput (tok/s)
    ax = axes[0, 0]
    tier_keys = [
        ("raw", "Raw Gen\n(No SLA)"),
        ("inferencex_28p6ms_15s", "InferenceX\n28.6ms ∧ 15s"),
        ("relaxed_28p6ms_30s", "Relaxed\n28.6ms ∧ 30s"),
        ("longctx_33p3ms_30s", "LongCtx-30t/s\n33.3ms ∧ 30s"),
        ("longctx_35ms_60s", "LongCtx-28.6t/s\n35ms ∧ 60s"),
        ("longctx_45ms_60s", "LongCtx-22t/s\n45ms ∧ 60s"),
    ]
    x = np.arange(len(tier_keys))
    w = 0.25
    for idx, sk in enumerate(sys_order):
        r = results[sk]
        sw = r.get("send_window") or {}
        vals = []
        for tk, _ in tier_keys:
            if tk == "raw":
                vals.append(sw.get("output_tok_s_est") or 0.0)
            else:
                vals.append(
                    (r["joint_sla"].get(tk) or {}).get("joint_goodput_tok_s") or 0.0
                )
        bars = ax.bar(
            x + (idx - (len(sys_order) - 1) / 2) * w,
            vals,
            width=w,
            color=colors[sk],
            label=labels[sk].replace("\n", " "),
            edgecolor="#1E293B",
            linewidth=0.6,
        )
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + 5,
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in tier_keys], fontsize=8.5)
    ax.set_ylabel("Output Goodput / Throughput (tok/s)", fontsize=10)
    ax.set_title(
        "(a) Raw Output Throughput vs. Joint SLA Goodput Across Tiers",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.set_ylim(0, max(620, ax.get_ylim()[1] * 1.16))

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
                b.get_height() + 2.5,
                f"{v:.1f}s",
                ha="center",
                va="bottom",
                fontsize=7.5,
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
    ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)

    # Panel C: ITL CDF + SLA Thresholds
    ax = axes[1, 0]
    for sk in sys_order:
        arr = np.sort(np.asarray(results[sk]["raw_itl_ms"], dtype=float))
        if len(arr) > 0:
            y = np.arange(1, len(arr) + 1) / len(arr) * 100.0
            ax.plot(
                arr,
                y,
                linewidth=2.3,
                color=colors[sk],
                label=(
                    f"{labels[sk].splitlines()[0]} "
                    f"(P50={np.median(arr):.1f}ms, P90={np.percentile(arr, 90):.1f}ms)"
                ),
            )
    for thr, name, col in (
        (25.0, "25ms (40 t/s)", "#991B1B"),
        (28.6, "28.6ms (35 t/s)", "#DC2626"),
        (35.0, "35ms (28.6 t/s)", "#2563EB"),
        (40.0, "40ms (25 t/s)", "#7C3AED"),
    ):
        ax.axvline(thr, color=col, linestyle="--", linewidth=1.0, alpha=0.8)
        ax.text(thr + 0.35, 12 + (thr - 25) * 3.0, name, color=col, fontsize=7.8, rotation=90)
    ax.set_xlim(18, 56)
    ax.set_ylim(0, 103)
    ax.set_xlabel("Per-Request Inter-Token Latency — ITL (ms)", fontsize=10)
    ax.set_ylabel("Requests Meeting ITL ≤ x (%)", fontsize=10)
    ax.set_title(
        "(c) Per-Request ITL CDF (TP4 NVLS vs. HBM TP1 vs. PCIe Host L2)",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.2, loc="lower right")

    # Panel D: TTFT CDF (Log-Scale X) + Decode Waiting Queue Annotation
    ax = axes[1, 1]
    for sk in sys_order:
        arr = np.sort(np.asarray(results[sk]["raw_ttft_s"], dtype=float))
        srv_d = ((results[sk].get("send_window") or {}).get("decode")) or {}
        d_wait = (srv_d.get("waiting_sum") or {}).get("mean")
        w_str = f", D_wait={d_wait:.1f}" if d_wait is not None else ""
        if len(arr) > 0:
            y = np.arange(1, len(arr) + 1) / len(arr) * 100.0
            ax.plot(
                np.maximum(arr, 0.2),
                y,
                linewidth=2.3,
                color=colors[sk],
                label=f"{labels[sk].splitlines()[0]} (P50={np.median(arr):.1f}s{w_str})",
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
        "(d) Per-Request TTFT CDF & Decode Admission Queueing",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.2, loc="lower right")

    plt.tight_layout(rect=(0, 0, 1, 0.955))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default="")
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
            ("hisparse_dp8", args.hisparse_dir),
            ("ukv_tp4", args.ukv_dir),
        )
        if v and Path(v).exists()
    }

    all_out: dict[str, Any] = {"full_0_1800": {}, "steady_900_1800": {}}
    for k, d in dirs.items():
        all_out["full_0_1800"][k] = evaluate_extended_slas(d, skip_seconds=0.0)
        all_out["steady_900_1800"][k] = evaluate_extended_slas(d, skip_seconds=900.0)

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
            print(f"\n=== [{win}] {k} ===")
            print(
                f"  reqs={rc['profile_requests']} errs={rc['error_records']} "
                f"win_tok_s={sw.get('output_tok_s_est') or 0.0:.2f} "
                f"ISL_mean={rc['input_tokens']['mean']:.0f} "
                f"OSL_mean={rc['output_tokens']['mean']:.0f}"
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
