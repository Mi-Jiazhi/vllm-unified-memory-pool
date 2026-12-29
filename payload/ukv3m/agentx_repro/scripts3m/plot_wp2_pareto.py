#!/usr/bin/env python3
"""Plot 4-panel WP2 Pareto Frontier (ITL vs Throughput) with SemiAnalysis & MLPerf SLA lines."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_pts(path: Path) -> tuple[list[float], list[float], list[int]]:
    if not path.exists():
        return [], [], []
    data = json.loads(path.read_text(encoding="utf-8"))
    pts = []
    for k, st in data.get("levels", {}).items():
        if not isinstance(st, dict):
            continue
        bs = int(round(float(st.get("d_running", st.get("target_bs", 0)))))
        itl = float(st.get("itl_mean_ms", 0.0))
        tps = float(st.get("server_gen_tok_s", 0.0))
        if itl > 0 and tps > 0:
            pts.append((itl, tps, bs))
    pts.sort(key=lambda x: (x[2], x[0]))
    return [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/dockerdata/ukv3m/agentx_repro/runs4p4d/bsi_wp2_20261127")
    out_png = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "wp2_pareto_4panel_20261127.png"

    panels = [
        (
            "DeepSeek-V3.2 128K (MTP=1)",
            [
                ("UKV TP4 (+BSI)", root / "dsv32_128k_mtp1_ukv_tp4_bsi1/summary.json", "#1f77b4", "o", 2.5),
                ("Base3 TP4 (+BSI)", root / "dsv32_128k_mtp1_base3_tp4_bsi1/summary.json", "#7f7f7f", "s", 2.0),
                ("HiSparse TP8", root / "dsv32_128k_mtp1_hisparse_tp8/summary.json", "#d62728", "^", 2.0),
                ("HiSparse DP8", root / "dsv32_128k_mtp1_hisparse_dp8/summary.json", "#2ca02c", "D", 2.2),
            ],
            [(15.0, "MLPerf 15ms", "#555555"), (28.6, "SemiAnalysis 28.6ms", "#e6550d"), (30.0, "MLPerf 30ms", "#888888")],
            (5, 42),
        ),
        (
            "GLM-5.1 128K (No-MTP)",
            [
                ("UKV TP4 (+BSI)", root / "glm51_128k_nomtp_ukv_tp4_bsi1/summary.json", "#1f77b4", "o", 2.5),
                ("Base3 TP4 (+BSI)", root / "glm51_128k_nomtp_base3_tp4_bsi1/summary.json", "#7f7f7f", "s", 2.0),
                ("HiSparse TP8", root / "glm51_128k_nomtp_hisparse_tp8/summary.json", "#d62728", "^", 2.0),
                ("HiSparse DP8", root / "glm51_128k_nomtp_hisparse_dp8/summary.json", "#2ca02c", "D", 2.2),
            ],
            [(28.6, "SemiAnalysis 28.6ms", "#e6550d"), (30.0, "MLPerf 30ms", "#555555"), (40.0, "MLPerf 40ms", "#888888")],
            (14, 58),
        ),
        (
            "GLM-5.1 192K (No-MTP)",
            [
                ("UKV TP4 (+BSI)", root / "glm51_192k_nomtp_ukv_tp4_bsi1/summary.json", "#1f77b4", "o", 2.5),
                ("Base3 TP4 (+BSI)", root / "glm51_192k_nomtp_base3_tp4_bsi1/summary.json", "#7f7f7f", "s", 2.0),
                ("HiSparse TP8", root / "glm51_192k_nomtp_hisparse_tp8/summary.json", "#d62728", "^", 2.0),
                ("HiSparse DP8", root / "glm51_192k_nomtp_hisparse_dp8/summary.json", "#2ca02c", "D", 2.2),
            ],
            [(28.6, "SemiAnalysis 28.6ms", "#e6550d"), (30.0, "MLPerf 30ms", "#555555"), (40.0, "MLPerf 40ms", "#888888")],
            (14, 50),
        ),
        (
            "GLM-5.1 128K (MTP=1)",
            [
                ("UKV TP4 (+BSI)", root / "glm51_128k_mtp1_ukv_tp4_bsi1/summary.json", "#1f77b4", "o", 2.5),
                ("Base3 TP4 (+BSI)", root / "glm51_128k_mtp1_base3_tp4_bsi1/summary.json", "#7f7f7f", "s", 2.0),
                ("HiSparse TP8", root / "glm51_128k_mtp1_hisparse_tp8/summary.json", "#d62728", "^", 2.0),
                ("HiSparse DP8", root / "glm51_128k_mtp1_hisparse_dp8/summary.json", "#2ca02c", "D", 2.2),
            ],
            [(15.0, "MLPerf 15ms", "#555555"), (28.6, "SemiAnalysis 28.6ms", "#e6550d"), (30.0, "MLPerf 30ms", "#888888")],
            (8, 42),
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=160)
    for ax, (title, lines, slas, xlim) in zip(axes.flat, panels):
        for label, path, color, marker, lw in lines:
            xs, ys, bss = load_pts(path)
            if not xs:
                continue
            ax.plot(xs, ys, label=label, color=color, marker=marker, linewidth=lw, markersize=6)
            # Annotate max bs point
            ax.annotate(f"bs={bss[-1]}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(4, 4), fontsize=7.5, color=color)
        ymax = ax.get_ylim()[1]
        for x_sla, sla_label, sc in slas:
            ax.axvline(x_sla, linestyle="--", linewidth=1.2, color=sc, alpha=0.8)
            ax.text(x_sla + 0.3, ymax * 0.96, sla_label, rotation=90, va="top", ha="left", fontsize=7.5, color=sc)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Mean ITL (ms/token)", fontsize=10)
        ax.set_ylabel("Decode Throughput (tok/s per 8xH20-3e D)", fontsize=10)
        ax.set_xlim(*xlim)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

    fig.suptitle("WP2 Pareto Frontiers (8xH20-3e Single-D): Batch-Split Indexer + UKV vs. Base3 / HiSparse TP8 / HiSparse DP8", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
