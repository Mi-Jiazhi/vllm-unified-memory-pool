#!/usr/bin/env python3
"""
Paper Figure 2 — Pure Decode Pareto Frontier (Server Throughput vs. Median ITL).
Minimalist ACM SOSP / Aegaeon Style, matching Figure 1:
  - Classic STIXGeneral serif typography, 4-sided black box, pure white background
  - Frameless single-row top legend (UKV blue, vLLM Base orange, HiSparse green)
  - Full concurrency sweep across all 3 models (100% uniform Opt v2 WS-1A for
    DS-V3.2 and GLM-5.1; Opt v1 for Mistral-Large-4):
      (a) DeepSeek-V3.2 (135K):   P32..P96 step 8 (9 points, pure Opt v2 WS-1A)
      (b) GLM-5.1 (149K):         P8..P64  step 8 (8 points, pure Opt v2 WS-1A)
      (c) Mistral-Large-4 (512K): P4..P32  step 4 (8 points, Opt v1)
    Full [0, 1800)s online evaluation.
  - Clean Pareto frontier (monotonically non-dominated operating points; dominated overload
    points shown faintly as hollow markers for full transparency)
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 10.5,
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

OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
DSV_BASE = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32")
GLM_BASE = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51")
MIS_BASE = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4")

mis_json = json.loads((MIS_BASE / "sweep_3sys_p4_to_p32_dspark3_isl512k.json").read_text())["full_0_1800"]

STYLES = {
    "ukv":  dict(label="UKV",       color="#1f77b4", marker="o", lw=1.5, ms=4.5, zorder=5),
    "base": dict(label="vLLM Base", color="#ff7f0e", marker="o", lw=1.5, ms=4.5, zorder=4),
    "hs":   dict(label="HiSparse",  color="#2ca02c", marker="o", lw=1.5, ms=4.5, zorder=3),
}

def pareto_split(pts):
    """Given list of (itl, tps), return (pareto_pts_sorted_by_itl, dominated_pts)."""
    # A point (x, y) is dominated if exists (x2, y2) with x2 <= x and y2 >= y (and strictly better on one)
    pareto, dom = [], []
    for i, (x, y) in enumerate(pts):
        is_dom = any(
            (x2 <= x and y2 >= y) and (x2 < x or y2 > y)
            for j, (x2, y2) in enumerate(pts) if i != j
        )
        (dom if is_dom else pareto).append((x, y))
    pareto.sort(key=lambda t: t[0])
    return pareto, dom

def _read_itl_tps(case_dir: Path):
    sf = case_dir / "summary_full.json"
    if not sf.exists():
        return None
    row = json.loads(sf.read_text())[0]
    if row.get("status") != "completed":
        return None
    return (row["itl_ms"]["p50"], row["send_window"]["decode"]["server_gen_tok_s"])

def _load_sweep(root: Path, pars, skey: str):
    pts = []
    for p in pars:
        if skey == "ukv":
            pt = _read_itl_tps(root / f"ukv_tp4/p{p}_r12_popt_c2k_minl512_sticky_opt_v2_bsmla")
        elif skey == "base":
            pt = _read_itl_tps(root / f"base_dp8/p{p}/base_dp8_p{p}")
        else:
            pt = _read_itl_tps(root / f"hisparse_dp8/p{p}/hisparse_dp8_p{p}")
        if pt is not None:
            pts.append(pt)
    return pts

def load_dsv(skey):
    return _load_sweep(DSV_BASE, (32, 40, 48, 56, 64, 72, 80, 88, 96), skey)

def load_glm(skey):
    return _load_sweep(GLM_BASE, (8, 16, 24, 32, 40, 48, 56, 64), skey)

def load_mis(skey):
    pts = []
    for p in (4, 8, 12, 16, 20, 24, 28, 32):
        if skey == "ukv":
            r = json.loads((MIS_BASE / "ukv_tp4" / f"p{p}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v2_opta" / "summary_full.json").read_text())[0]
        elif skey == "base":
            r = mis_json["base_dp8"][str(p)]
        else:
            r = mis_json["hisparse_dp8"][str(p)]
        pts.append((r["itl_ms"]["p50"], r["send_window"]["decode"]["server_gen_tok_s"]))
    return pts

panels = [
    dict(
        subcap=r"$\mathbf{(a)}$ DeepSeek-V3.2 (135K)",
        xlim=(13.8, 25.6), xticks=[15, 18, 21, 24],
        ylim=(480, 1400),  yticks=[600, 900, 1200],
        ref_itls=[20.0, 25.0],
        series={"ukv": load_dsv("ukv"), "base": load_dsv("base"), "hs": load_dsv("hs")},
    ),
    dict(
        subcap=r"$\mathbf{(b)}$ GLM-5.1 (149K)",
        xlim=(12.6, 26.2), xticks=[13, 16, 19, 22, 25],
        ylim=(100, 1040),  yticks=[200, 400, 600, 800, 1000],
        ref_itls=[25.0],
        series={"ukv": load_glm("ukv"), "base": load_glm("base"), "hs": load_glm("hs")},
    ),
    dict(
        subcap=r"$\mathbf{(c)}$ Mistral-Large-4 (512K)",
        xlim=(11.8, 23.0), xticks=[12, 15, 18, 21],
        ylim=(20, 470),    yticks=[100, 200, 300, 400],
        ref_itls=[20.0],
        series={"ukv": load_mis("ukv"), "base": load_mis("base"), "hs": load_mis("hs")},
    ),
]

fig, axes = plt.subplots(1, 3, figsize=(11.4, 2.8), dpi=300)

for idx, (ax, pinfo) in enumerate(zip(axes, panels)):
    # Subtle grey vertical dashed reference line (matching Aegaeon's thin grey dashed SLO guide)
    for rx in pinfo["ref_itls"]:
        ax.axvline(rx, color="#999999", linestyle="--", linewidth=0.85, alpha=0.8, zorder=1)

    for skey in ("ukv", "base", "hs"):
        st = STYLES[skey]
        pareto, dom = pareto_split(pinfo["series"][skey])
        px = [t[0] for t in pareto]
        py = [t[1] for t in pareto]
        ax.plot(
            px, py,
            color=st["color"], marker=st["marker"],
            linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"],
        )
        # Subtle horizontal peak drop line to left axis (consistent with Figure 1)
        if py:
            top_x, top_y = px[-1], py[-1]
            ax.plot([pinfo["xlim"][0], top_x], [top_y, top_y],
                    color=st["color"], linestyle="--", linewidth=0.75, alpha=0.50, zorder=1)
        # Optional faint hollow markers for Pareto-dominated overload points
        if dom:
            dx = [t[0] for t in dom]
            dy = [t[1] for t in dom]
            ax.scatter(dx, dy, s=16, facecolors="white", edgecolors=st["color"],
                       linewidths=0.9, alpha=0.45, zorder=2)

    ax.set_xlim(*pinfo["xlim"])
    ax.set_ylim(*pinfo["ylim"])
    ax.set_xticks(pinfo["xticks"])
    ax.set_yticks(pinfo["yticks"])

    if idx == 0:
        ax.set_ylabel("Throughput (tok/s)", labelpad=4)

    ax.set_xlabel("Median ITL (ms)", labelpad=3)
    ax.text(0.5, -0.34, pinfo["subcap"], transform=ax.transAxes,
            ha="center", va="top", fontsize=10.8)

handles = [
    Line2D([0], [0], color=STYLES[k]["color"], marker=STYLES[k]["marker"],
           linewidth=STYLES[k]["lw"], markersize=STYLES[k]["ms"], label=STYLES[k]["label"])
    for k in ("ukv", "base", "hs")
]
fig.legend(
    handles=handles, loc="upper center", ncol=3, frameon=False,
    bbox_to_anchor=(0.52, 1.04), columnspacing=2.5, handlelength=2.2, handletextpad=0.6,
)

fig.subplots_adjust(left=0.068, right=0.992, top=0.87, bottom=0.25, wspace=0.19)

png_path = OUT_DIR / "fig_paper_fig2_decode_pareto_3models.png"
pdf_path = OUT_DIR / "fig_paper_fig2_decode_pareto_3models.pdf"
plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
print("Saved:", png_path)
print("Saved:", pdf_path)
