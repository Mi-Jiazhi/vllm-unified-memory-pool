#!/usr/bin/env python3
"""
Paper Figure 3 — SLO Scaling Sensitivity on Flagship Model: Mistral-Large-4 (512K, NVFP4).
Minimalist ACM SOSP / Aegaeon Style, matching Figure 1:
  - 1x4 single-row layout: 0.75x, 1.0x (basic), 1.25x, 1.5x basic
  - basic = 25 ms ITL / 30 s TTFT (exact match to Figure 1(c))
  - Full [0, 1800)s online evaluation, P = 4..32 step 4 (8 points)
  - 4 systems matching Figure 1:
      UnifiedKV (PP2xTP4), vLLM (PP2xTP4), vLLM (DP8xEP8), HiSparse (DP8xEP8)

Outputs:
  - pd_dsv4_run/data_fig3_mistral4_slo_scale_1x4.json
  - pd_dsv4_run/fig_paper_fig3_mistral4_slo_scale_1x4.png (300 DPI)
  - pd_dsv4_run/fig_paper_fig3_mistral4_slo_scale_1x4.pdf (Type-42 vector)
"""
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
M4_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4")

PARS = [4, 8, 12, 16, 20, 24, 28, 32]
TIERS = [
    ("0.75x", 18.75, 22.5, r"0.75$\times$ basic", "18.75ms/22.5s"),
    ("1.0x",  25.00, 30.0, r"1.0$\times$ basic",  "25ms/30s"),
    ("1.25x", 31.25, 37.5, r"1.25$\times$ basic", "31.25ms/37.5s"),
    ("1.5x",  37.50, 45.0, r"1.5$\times$ basic",  "37.5ms/45s"),
]

STYLES = {
    "ukv":    dict(label="UnifiedKV (PP2×TP4)", color="#1f77b4", marker="o", lw=1.45, ms=4.1, ls="-", zorder=6),
    "nonukv": dict(label="vLLM (PP2×TP4)",      color="#d62728", marker="s", lw=1.35, ms=3.7, ls="-", zorder=5),
    "base":   dict(label="vLLM (DP8×EP8)",      color="#ff7f0e", marker="o", lw=1.40, ms=3.9, ls="-", zorder=4),
    "hs":     dict(label="HiSparse (DP8×EP8)",  color="#2ca02c", marker="o", lw=1.40, ms=3.9, ls="-", zorder=3),
}


def collect_data() -> dict:
    mis_json = json.loads((M4_ROOT / "sweep_3sys_p4_to_p32_dspark3_isl512k.json").read_text())["full_0_1800"]
    out = {t[0]: {s: [] for s in ("ukv", "nonukv", "base", "hs")} for t in TIERS}

    for p in PARS:
        base_case = mis_json["base_dp8"][str(p)]["case"]
        hs_case = mis_json["hisparse_dp8"][str(p)]["case"]
        dirs = {
            "ukv":    M4_ROOT / f"ukv_tp4/p{p}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v2_opta",
            "nonukv": M4_ROOT / f"nonukv_pp2dp4_pp2tp4/p{p}_nonukv_pp2dp4_pp2tp4",
            "base":   M4_ROOT / f"base_dp8/p{p}/{base_case}",
            "hs":     M4_ROOT / f"hisparse_dp8/p{p}/{hs_case}",
        }
        for skey, cdir in dirs.items():
            sf_p = cdir / "summary_full.json"
            if sf_p.exists():
                sf = json.loads(sf_p.read_text())[0]
                win = sf["profiling_window"]
            else:
                mk = "base_dp8" if skey == "base" else "hisparse_dp8"
                win = mis_json[mk][str(p)]["profiling_window"]
            start, sent_end = float(win["start"]), float(win["sent_end"])

            recs = [
                json.loads(line)
                for line in (cdir / "perf_out/aiperf/profile_export.jsonl").read_text().splitlines()
                if line.strip()
            ]
            prof = [r for r in recs if (r.get("metadata") or {}).get("benchmark_phase") == "profiling"]
            for tkey, itl_slo, ttft_slo, _, _ in TIERS:
                passing = [r for r in prof if a12._req_meets_sla(r, itl_slo, ttft_slo)]
                gp = a12._send_window_output_rate(passing, start, sent_end)
                out[tkey][skey].append(round(float(gp or 0.0), 2))

    payload = {
        "model": "Mistral-Large-4 (512K, NVFP4)",
        "basic_slo": "25ms ITL / 30s TTFT",
        "window": "full_0_1800",
        "pars": PARS,
        "data": out,
    }
    (OUT_DIR / "data_fig3_mistral4_slo_scale_1x4.json").write_text(json.dumps(payload, indent=2))
    return payload


def main() -> None:
    raw = collect_data()

    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 10.2,
        "axes.labelsize": 10.2,
        "xtick.labelsize": 8.8,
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

    fig, axes = plt.subplots(1, 4, figsize=(11.6, 2.7), dpi=300, sharey=True)
    par_x = np.array(PARS, dtype=float)
    x_span = par_x[-1] - par_x[0]
    x_lo = par_x[0] - x_span * 0.08
    x_hi = par_x[-1] + x_span * 0.08
    letters = ["a", "b", "c", "d"]

    print("=== Mistral-Large-4 (512K) 1x4 SLO Scaling Summary (basic = 25ms/30s) ===")
    for idx, (ax, (tkey, _, _, scale_tex, slo_lbl)) in enumerate(zip(axes, TIERS)):
        peaks = {}
        for skey in ("ukv", "nonukv", "base", "hs"):
            st = STYLES[skey]
            ys = np.array(raw["data"][tkey][skey], dtype=float)
            ax.plot(
                par_x, ys,
                color=st["color"], marker=st["marker"], linestyle=st["ls"],
                linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"],
            )
            bi = int(np.argmax(ys))
            px, py = par_x[bi], ys[bi]
            peaks[skey] = (int(px), float(py))
            if py > 10.0:
                ax.plot([x_lo, px], [py, py], color=st["color"], linestyle="--", linewidth=0.72, alpha=0.55, zorder=1)
                ax.plot([px, px], [0, py], color=st["color"], linestyle="--", linewidth=0.72, alpha=0.55, zorder=1)

        ub = peaks["ukv"][1]
        print(
            f"  [{tkey:5s} {slo_lbl:13s}] "
            f"UKV={ub:5.1f}@P{peaks['ukv'][0]} | "
            f"nonUKV={peaks['nonukv'][1]:5.1f} ({ub/peaks['nonukv'][1]:.2f}x) | "
            f"Base={peaks['base'][1]:5.1f} ({ub/peaks['base'][1]:.2f}x) | "
            f"HS={peaks['hs'][1]:5.1f} ({ub/peaks['hs'][1]:.2f}x)"
        )

        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(0, 440)
        ax.set_xticks(PARS)
        ax.set_yticks([0, 100, 200, 300, 400])
        if idx == 0:
            ax.set_ylabel("Goodput (tok/s)", labelpad=4)
        ax.set_xlabel("Concurrency", labelpad=3)
        ax.text(
            0.5, -0.35,
            rf"$\mathbf{{({letters[idx]})}}$ {scale_tex} ({slo_lbl})",
            transform=ax.transAxes, ha="center", va="top", fontsize=9.8,
        )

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
        bbox_to_anchor=(0.52, 1.055), columnspacing=1.8, handlelength=2.1, handletextpad=0.55,
    )

    fig.subplots_adjust(left=0.060, right=0.992, top=0.865, bottom=0.27, wspace=0.12)

    png_path = OUT_DIR / "fig_paper_fig3_mistral4_slo_scale_1x4.png"
    pdf_path = OUT_DIR / "fig_paper_fig3_mistral4_slo_scale_1x4.pdf"
    plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved:", png_path)
    print("Saved:", pdf_path)


if __name__ == "__main__":
    main()
