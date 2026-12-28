#!/usr/bin/env python3
"""
Paper Main Figure 1 — Minimalist ACM SOSP / Aegaeon-style 1x3 Single-Metric Goodput Figure.
  (a) DeepSeek-V3.2 (135K):   25 ms ITL / 15 s TTFT  (P = 32..96, step 8)
  (b) GLM-5.1 (149K):         25 ms ITL / 15 s TTFT  (P = 8..64, step 8)
  (c) Mistral-Large-4 (512K): 25 ms ITL / 30 s TTFT  (P = 4..32, step 4)
  Window: Full 30-min online evaluation [0, 1800)s.
  Systems (4 lines):
    - UKV (Opt v1: P=PP2xDP4, D=PP2xTP4, Unified KV)
    - vLLM Base (DP8)
    - HiSparse (DP8 + 64 GiB/rank host pool)
    - vLLM (PP2xDP4/TP4) (Non-UKV ablation: same parallelism as UKV, Unified KV disabled)

Re-running this script refreshes data_fig1_updated_20261202.json directly from the
latest completed run directories and regenerates PNG (300 DPI) + Type-42 vector PDF.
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
DSV_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32")
GLM_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51")
M4_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4")


def _read_25_15(case_dir: Path) -> float | None:
    sf = case_dir / "summary_full.json"
    if not sf.exists():
        return None
    row = json.loads(sf.read_text())[0]
    if row.get("status") != "completed":
        return None
    return row["joint_sla"]["standard_25ms_15s"]["joint_goodput_tok_s"]


def _eval_25_30(case_dir: Path) -> float | None:
    if not (case_dir / "perf_out/aiperf/profile_export.jsonl").exists():
        return None
    st_path = case_dir / "status.json"
    if st_path.exists():
        st = json.loads(st_path.read_text())
        if st.get("status") != "completed":
            return None
    a12.JOINT_SLA_TIERS = [("25ms_30s", 25.0, 30.0)]
    res = a12.analyze_case(case_dir)
    if res.get("status") != "completed":
        return None
    return res["joint_sla"]["25ms_30s"]["joint_goodput_tok_s"]


def _read_25_15_prefer_v2(root: Path, p: int) -> float | None:
    v2 = _read_25_15(root / f"ukv_tp4/p{p}_r12_popt_c2k_minl512_sticky_opt_v2_bsmla")
    if v2 is not None:
        return v2
    return _read_25_15(root / f"ukv_tp4/p{p}_r12_popt_c2k_minl512_sticky_opt_v1")


def collect_data() -> dict:
    old_grid = json.loads((OUT_DIR / "data_5x3_slo_grid_full1800.json").read_text())
    dsv_pars = [32, 40, 48, 56, 64, 72, 80, 88, 96]
    glm_pars = [8, 16, 24, 32, 40, 48, 56, 64]
    m4_pars = [4, 8, 12, 16, 20, 24, 28, 32]

    data = {
        "dsv32": {
            "pars": dsv_pars,
            "tier": "25ms_15s",
            "ukv": [_read_25_15_prefer_v2(DSV_ROOT, p) for p in dsv_pars],
            "base": [_read_25_15(DSV_ROOT / f"base_dp8/p{p}/base_dp8_p{p}") for p in dsv_pars],
            "hs": [_read_25_15(DSV_ROOT / f"hisparse_dp8/p{p}/hisparse_dp8_p{p}") for p in dsv_pars],
            "nonukv": [_read_25_15(DSV_ROOT / f"nonukv_pp2dp4_pp2tp4/p{p}_nonukv_pp2dp4_pp2tp4") for p in dsv_pars],
        },
        "glm51": {
            "pars": glm_pars,
            "tier": "25ms_15s",
            "ukv": [_read_25_15_prefer_v2(GLM_ROOT, p) for p in glm_pars],
            "base": [_read_25_15(GLM_ROOT / f"base_dp8/p{p}/base_dp8_p{p}") for p in glm_pars],
            "hs": [_read_25_15(GLM_ROOT / f"hisparse_dp8/p{p}/hisparse_dp8_p{p}") for p in glm_pars],
            "nonukv": [_read_25_15(GLM_ROOT / f"nonukv_pp2dp4_pp2tp4/p{p}_nonukv_pp2dp4_pp2tp4") for p in glm_pars],
        },
        "mistral4": {
            "pars": m4_pars,
            "tier": "25ms_30s",
            "ukv": [_eval_25_30(M4_ROOT / f"ukv_tp4/p{p}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v2_opta") for p in m4_pars],
            "base": old_grid["mistral4"]["data"]["25ms_30s"]["base"],
            "hs": old_grid["mistral4"]["data"]["25ms_30s"]["hs"],
            "nonukv": [_eval_25_30(M4_ROOT / f"nonukv_pp2dp4_pp2tp4/p{p}_nonukv_pp2dp4_pp2tp4") for p in m4_pars],
        },
    }
    (OUT_DIR / "data_fig1_updated_20261202.json").write_text(json.dumps(data, indent=2))
    return data


def main() -> None:
    cache_path = OUT_DIR / "data_fig1_updated_20261202.json"
    raw = json.loads(cache_path.read_text()) if cache_path.exists() else collect_data()

    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 13.0,
        "axes.labelsize": 13.5,
        "xtick.labelsize": 11.6,
        "ytick.labelsize": 12.2,
        "legend.fontsize": 13.0,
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

    STYLES = {
        "ukv":    dict(label="UnifiedKV (PP2×TP4)", color="#1f77b4", marker="o", lw=1.75, ms=4.8, ls="-", zorder=6),
        "nonukv": dict(label="vLLM (PP2×TP4)",      color="#d62728", marker="s", lw=1.65, ms=4.4, ls="-", zorder=5),
        "base":   dict(label="vLLM (DP8×EP8)",      color="#ff7f0e", marker="o", lw=1.70, ms=4.6, ls="-", zorder=4),
        "hs":     dict(label="HiSparse (DP8×EP8)",  color="#2ca02c", marker="o", lw=1.70, ms=4.6, ls="-", zorder=3),
    }

    panels = [
        dict(
            mkey="dsv32",
            subcap=r"$\mathbf{(a)}$ DeepSeek-V3.2 (135K, 25ms/15s)",
            ylim=(0, 990),
            yticks=[0, 300, 600, 900],
        ),
        dict(
            mkey="glm51",
            subcap=r"$\mathbf{(b)}$ GLM-5.1 (149K, 25ms/15s)",
            ylim=(0, 740),
            yticks=[0, 200, 400, 600],
        ),
        dict(
            mkey="mistral4",
            subcap=r"$\mathbf{(c)}$ Mistral-Large-4 (512K, 25ms/30s)",
            ylim=(0, 420),
            yticks=[0, 100, 200, 300, 400],
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.75), dpi=300)

    for idx, (ax, pinfo) in enumerate(zip(axes, panels)):
        mkey = pinfo["mkey"]
        par_x = np.array(raw[mkey]["pars"], dtype=float)
        x_span = par_x[-1] - par_x[0]
        x_lo = par_x[0] - x_span * 0.075
        x_hi = par_x[-1] + x_span * 0.075

        for skey in ("ukv", "base", "hs", "nonukv"):
            st = STYLES[skey]
            vals = raw[mkey][skey]
            xs = np.array([x for x, v in zip(par_x, vals) if v is not None], dtype=float)
            ys = np.array([v for v in vals if v is not None], dtype=float)
            if len(xs) == 0:
                continue

            # Plot contiguous runs as solid segments; if there is an interior gap
            # (e.g. a single pending point mid-sweep), bridge it with a faint dotted line.
            valid_idx = [i for i, v in enumerate(vals) if v is not None]
            seg_start = 0
            for k in range(1, len(valid_idx)):
                if valid_idx[k] != valid_idx[k - 1] + 1:
                    ax.plot(
                        xs[seg_start:k], ys[seg_start:k],
                        color=st["color"], marker=st["marker"], linestyle=st["ls"],
                        linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"],
                    )
                    ax.plot(
                        [xs[k - 1], xs[k]], [ys[k - 1], ys[k]],
                        color=st["color"], linestyle=":", linewidth=1.1, alpha=0.65,
                        zorder=st["zorder"] - 1,
                    )
                    seg_start = k
            ax.plot(
                xs[seg_start:], ys[seg_start:],
                color=st["color"], marker=st["marker"], linestyle=st["ls"],
                linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"],
            )

            bi = int(np.argmax(ys))
            px, py = xs[bi], ys[bi]
            ax.plot([x_lo, px], [py, py], color=st["color"], linestyle="--", linewidth=0.75, alpha=0.55, zorder=1)
            ax.plot([px, px], [0, py], color=st["color"], linestyle="--", linewidth=0.75, alpha=0.55, zorder=1)

        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(*pinfo["ylim"])
        ax.set_xticks(par_x)
        ax.set_yticks(pinfo["yticks"])

        if idx == 0:
            ax.set_ylabel("Goodput (tok/s)", labelpad=4)

        ax.set_xlabel("Concurrency", labelpad=3)
        ax.text(
            0.5, -0.39, pinfo["subcap"], transform=ax.transAxes,
            ha="center", va="top", fontsize=13.0,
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
        bbox_to_anchor=(0.525, 1.045), columnspacing=1.35, handlelength=1.9, handletextpad=0.45,
    )

    fig.subplots_adjust(left=0.078, right=0.992, top=0.85, bottom=0.28, wspace=0.22)

    png_path = OUT_DIR / "fig_paper_fig1_goodput_3models.png"
    pdf_path = OUT_DIR / "fig_paper_fig1_goodput_3models.pdf"
    plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # Print peak summary for paper text citation
    print("=== Paper Peak Summary (Full [0, 1800)s) ===")
    for mkey in ("dsv32", "glm51", "mistral4"):
        pars = raw[mkey]["pars"]
        print(f"[{mkey} · {raw[mkey]['tier']}]")
        peaks = {}
        for skey in ("ukv", "base", "hs", "nonukv"):
            pts = [(p, v) for p, v in zip(pars, raw[mkey][skey]) if v is not None]
            if not pts:
                continue
            bp, bv = max(pts, key=lambda t: t[1])
            peaks[skey] = (bp, bv)
            print(f"  {skey:7s}: peak={bv:6.2f} tok/s @ P{bp}  (n={len(pts)}/{len(pars)})")
        if "ukv" in peaks:
            ub = peaks["ukv"][1]
            for other in ("base", "hs", "nonukv"):
                if other in peaks and peaks[other][1] > 0:
                    pct = (ub / peaks[other][1] - 1.0) * 100.0
                    print(f"    UKV vs {other:7s}: +{pct:.1f}% ({ub / peaks[other][1]:.2f}x)")
    print("Saved:", png_path)
    print("Saved:", pdf_path)


if __name__ == "__main__":
    main()
