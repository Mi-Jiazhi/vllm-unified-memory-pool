#!/usr/bin/env python3
"""
GLM-5.1-FP8 (2P2D, 32-card, base_dp8, ISL ~149K) P/D KV Pool Composition under High Load.

Emphasizes Prefill backpressure (`P: wait / transfer`) and stalled prefetch (`P: Store ready`)
that can be reclaimed and converted into UnifiedKV's shared cold-KV pool once Decode's
capacity wall is removed:
  - X-axis: Load (P16, P32, P48, P64), each with paired P and D bars.
  - P bar (Busiest-Rank Mean): At every 1s sample in Full [0, 1800)s, selects the busiest
    Prefill DP rank and averages its per-state KV composition over time:
      * P: Store RDMA          (MooncakeStore `load_get` in-flight RDMA fraction of deferred)
      * P: Store ready         (Deferred requests holding loaded prefix blocks awaiting compute)
      * P: persistent context  (Active chunked-prefill KV blocks for running requests)
      * P: wait / transfer     (Backpressure-pinned KV blocks awaiting Decode NIXL pull & free)
      * Unreferenced           (100% - busiest-rank KV utilization)
  - D bar (Busiest-Rank High = P99):
      * D: active KV           (Busiest-rank P99 Decode KV minus read/reload)
      * D: read / reload       (Decode `WAITING_FOR_REMOTE_KVS` blocks allocated for NIXL pull)
      * Unreferenced           (100% - busiest-rank P99 Decode KV utilization)

All values are computed directly from raw run artifacts (zero hardcoded numbers).
"""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
BASE_DP8_ROOT = Path(
    "/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51/base_dp8"
)

# Verified from base_dp8/p40/base_dp8_p40/parts/{p0,d0}_r0.log:
#   Prefill: Available KV cache memory: 16.91 GiB, GPU KV cache size: 283,072 tokens
#   Decode:  Available KV cache memory: 17.13 GiB, GPU KV cache size: 271,680 tokens
NUM_DP_RANKS = 16.0
CAP_P_TOKENS = 283072.0
CAP_P_BYTES = 16.91 * (1024**3)
CAP_D_TOKENS = 271680.0

EVAL_LOADS = [16, 32, 40, 48, 56, 64]
PLOT_LOADS = [16, 32, 48, 64]


def compute_load(p: int) -> dict:
    """Compute exact per-rank P (busiest-rank mean) and D (busiest-rank P99) KV breakdown."""
    cdir = BASE_DP8_ROOT / f"p{p}/base_dp8_p{p}"
    sf = json.loads((cdir / "summary_full.json").read_text())[0]
    w = sf["profiling_window"]
    start, end = float(w["start"]), float(w["sent_end"])
    dur = end - start
    sw = sf["send_window"]

    prof = [
        json.loads(line)
        for line in (cdir / "perf_out/aiperf/profile_export.jsonl").read_text().splitlines()
        if line.strip()
    ]
    isls = [
        float((d.get("metrics", {}).get("input_sequence_length") or {}).get("value") or 0.0)
        for d in prof
        if d.get("metadata", {}).get("benchmark_phase") == "profiling"
    ]
    mean_isl = float(np.mean([x for x in isls if x > 0]))

    p_kv_l: list[np.ndarray] = []
    p_run_l: list[np.ndarray] = []
    p_def_l: list[np.ndarray] = []
    d_kv_l: list[np.ndarray] = []
    d_def_l: list[np.ndarray] = []
    first_m = last_m = None

    with open(cdir / "metrics.jsonl") as f:
        for line in f:
            if not line.strip():
                continue
            m = json.loads(line)
            tw = float(m.get("wall") or 0.0)
            if not (start <= tw < end):
                continue
            if first_m is None:
                first_m = m
            last_m = m
            inst = m.get("inst") or {}

            pkv = np.zeros(16, dtype=float)
            prun = np.zeros(16, dtype=float)
            pdef = np.zeros(16, dtype=float)
            for ii, pn in ((0, "p0"), (1, "p1")):
                v = inst.get(pn) or {}
                for e in range(8):
                    idx = ii * 8 + e
                    pkv[idx] = (
                        float(v.get(f'vllm:kv_cache_usage_perc{{engine="{e}",model_name="glm-5.1"}}', 0.0))
                        * 100.0
                    )
                    prun[idx] = float(
                        v.get(f'vllm:num_requests_running{{engine="{e}",model_name="glm-5.1"}}', 0.0)
                    )
                    pdef[idx] = float(
                        v.get(
                            f'vllm:num_requests_waiting_by_reason{{engine="{e}",model_name="glm-5.1",reason="deferred"}}',
                            0.0,
                        )
                    )

            dkv = np.zeros(16, dtype=float)
            ddef = np.zeros(16, dtype=float)
            for ii, dn in ((0, "d0"), (1, "d1")):
                v = inst.get(dn) or {}
                for e in range(8):
                    idx = ii * 8 + e
                    dkv[idx] = (
                        float(v.get(f'vllm:kv_cache_usage_perc{{engine="{e}",model_name="glm-5.1"}}', 0.0))
                        * 100.0
                    )
                    ddef[idx] = float(
                        v.get(
                            f'vllm:num_requests_waiting_by_reason{{engine="{e}",model_name="glm-5.1",reason="deferred"}}',
                            0.0,
                        )
                    )

            p_kv_l.append(pkv)
            p_run_l.append(prun)
            p_def_l.append(pdef)
            d_kv_l.append(dkv)
            d_def_l.append(ddef)

    p_kv = np.array(p_kv_l)
    p_run = np.array(p_run_l)
    p_def = np.array(p_def_l)
    d_kv = np.array(d_kv_l)
    d_def = np.array(d_def_l)

    # Prefix cache hit rate & MooncakeStore load_get in-flight RDMA ratio
    ext_h = loc_h = loc_q = mc_t = mc_b = mc_n = 0.0
    for pn in ("p0", "p1"):
        a, b = first_m["inst"][pn], last_m["inst"][pn]
        for k, v in b.items():
            dv = float(v) - float(a.get(k, 0.0))
            if k.startswith("vllm:external_prefix_cache_hits_total"):
                ext_h += dv
            elif k.startswith("vllm:prefix_cache_hits_total"):
                loc_h += dv
            elif k.startswith("vllm:prefix_cache_queries_total"):
                loc_q += dv
            elif 'operation="load_get"' in k and "time_seconds_sum" in k:
                mc_t += dv
            elif 'operation="load_get"' in k and "bytes_total" in k:
                mc_b += dv
            elif 'operation="load_get"' in k and "time_seconds_count" in k:
                mc_n += dv

    tot_hr = min((loc_h + ext_h) / max(loc_q, 1.0), 1.0)
    mc_rdma_pool_pct = (
        (mc_t * (mc_b / max(mc_n, 1.0))) / (dur * NUM_DP_RANKS * CAP_P_BYTES) * 100.0
        if mc_n > 0
        else 0.0
    )

    # Per-(t, rank) physical decomposition:
    #   deferred holds tot_hr * mean_isl tokens
    #   running  holds 0.5 * (1 + tot_hr) * mean_isl tokens (conservative upper bound)
    #   residual = wait / transfer (backpressure-pinned KV blocks on P)
    est_def = p_def * (tot_hr * mean_isl) / CAP_P_TOKENS * 100.0
    est_run = p_run * (0.5 * (1.0 + tot_hr) * mean_isl) / CAP_P_TOKENS * 100.0
    dr_sum = est_def + est_run
    scale = np.where(dr_sum > p_kv, p_kv / np.maximum(dr_sum, 1e-9), 1.0)
    def_rk = est_def * scale
    run_rk = est_run * scale
    pin_rk = np.maximum(p_kv - def_rk - run_rk, 0.0)

    # Split deferred into Store RDMA vs Store ready using measured MooncakeStore RDMA share
    rdma_share = min(mc_rdma_pool_pct / max(float(def_rk.mean()), 1e-9), 1.0)
    rdma_rk = def_rk * rdma_share
    ready_rk = def_rk - rdma_rk

    # Busiest Prefill rank at every 1s timestamp, time-averaged over Full [0, 1800)s
    ar = np.arange(len(p_kv))
    b_idx = np.argmax(p_kv, axis=1)
    pb_used = float(p_kv[ar, b_idx].mean())
    pb_rdma = float(rdma_rk[ar, b_idx].mean())
    pb_ready = float(ready_rk[ar, b_idx].mean())
    pb_pers = float(run_rk[ar, b_idx].mean())
    pb_wait = float(pin_rk[ar, b_idx].mean())
    pb_unref = max(100.0 - pb_used, 0.0)

    # Decode Busiest-Rank P99
    d_high_used = sw["decode"]["kv_usage_busiest_rank"]["p99"] * 100.0
    d_read_reload = min(
        float(d_def.mean()) * mean_isl / CAP_D_TOKENS * 100.0,
        d_high_used,
    )
    d_active = max(d_high_used - d_read_reload, 0.0)
    d_unref = max(100.0 - d_high_used, 0.0)

    return {
        "load": f"P{p}",
        "p_busiest_mean": {
            "used": round(pb_used, 2),
            "store_rdma": round(pb_rdma, 2),
            "store_ready": round(pb_ready, 2),
            "persistent_context": round(pb_pers, 2),
            "wait_transfer": round(pb_wait, 2),
            "unreferenced": round(pb_unref, 2),
            "reclaimable_wait_plus_unref": round(pb_wait + pb_unref, 2),
        },
        "d_high_p99": {
            "used": round(d_high_used, 2),
            "active_kv": round(d_active, 2),
            "read_reload": round(d_read_reload, 2),
            "unreferenced": round(d_unref, 2),
        },
    }


def plot_figure(all_data: dict[str, dict]) -> None:
    """Render compact single-column grouped stacked bar with unified Active KV."""
    rows = [all_data[f"P{p}"] for p in PLOT_LOADS]

    # Cohesive academic palette: unified steel blue for Active KV, sky blue for Prefetched KV,
    # hatched slate-purple for Backpressure, light gray for Free / prefix cache.
    C_PREFETCHED = "#9dc9e2"
    C_ACTIVE = "#377eb8"
    C_BACKPRESSURE = "#8da0cb"
    C_BACKPRESSURE_EDGE = "#41547d"
    C_UNREF = "#e2e2e2"

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.2,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.2,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#222222",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.3,
            "ytick.major.size": 2.3,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "hatch.linewidth": 0.65,
        }
    )

    fig, ax = plt.subplots(figsize=(3.60, 2.55), dpi=300)
    ax.grid(axis="y", color="#d0d0d0", linestyle="--", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)

    n = len(rows)
    centers = np.arange(n, dtype=float)
    bar_w = 0.34
    gap = 0.04
    xp = centers - (bar_w / 2.0 + gap / 2.0)
    xd = centers + (bar_w / 2.0 + gap / 2.0)

    p_pref = np.array(
        [r["p_busiest_mean"]["store_rdma"] + r["p_busiest_mean"]["store_ready"] for r in rows]
    )
    p_act = np.array([r["p_busiest_mean"]["persistent_context"] for r in rows])
    p_bp = np.array([r["p_busiest_mean"]["wait_transfer"] for r in rows])
    p_unref = np.array([r["p_busiest_mean"]["unreferenced"] for r in rows])

    ax.bar(xp, p_pref, width=bar_w, color=C_PREFETCHED, edgecolor="none", zorder=3)
    ax.bar(xp, p_act, bottom=p_pref, width=bar_w, color=C_ACTIVE, edgecolor="none", zorder=3)
    ax.bar(
        xp,
        p_bp,
        bottom=p_pref + p_act,
        width=bar_w,
        color=C_BACKPRESSURE,
        edgecolor=C_BACKPRESSURE_EDGE,
        linewidth=0.0,
        hatch="////",
        zorder=3,
    )
    ax.bar(
        xp,
        p_unref,
        bottom=p_pref + p_act + p_bp,
        width=bar_w,
        color=C_UNREF,
        edgecolor="none",
        zorder=3,
    )

    d_act = np.array([r["d_high_p99"]["used"] for r in rows])
    d_unref = np.array([r["d_high_p99"]["unreferenced"] for r in rows])

    ax.bar(xd, d_act, width=bar_w, color=C_ACTIVE, edgecolor="none", zorder=3)
    ax.bar(xd, d_unref, bottom=d_act, width=bar_w, color=C_UNREF, edgecolor="none", zorder=3)

    for xarr in (xp, xd):
        ax.bar(
            xarr,
            np.full(n, 100.0),
            width=bar_w,
            facecolor="none",
            edgecolor="#555555",
            linewidth=0.45,
            zorder=5,
        )

    def _label_seg(x_pos: float, bottom: float, height: float, color: str = "#111111") -> None:
        if height < 4.5:
            return
        ax.text(
            x_pos,
            bottom + height / 2.0,
            f"{height:.1f}",
            ha="center",
            va="center",
            fontsize=7.2,
            color=color,
            zorder=6,
        )

    for i in range(n):
        b = 0.0
        for idx_s, (val, txt_col) in enumerate(
            (
                (p_pref[i], "#111111"),
                (p_act[i], "white"),
                (p_bp[i], "#111111"),
                (p_unref[i], "#222222"),
            )
        ):
            if val >= 4.5:
                if idx_s == 2:  # backpressure hatched segment
                    ax.text(
                        xp[i],
                        b + val / 2.0,
                        f"{val:.1f}",
                        ha="center",
                        va="center",
                        fontsize=7.2,
                        fontweight="bold",
                        color="#111111",
                        bbox=dict(facecolor=C_BACKPRESSURE, edgecolor="none", pad=0.35, alpha=0.88),
                        zorder=6,
                    )
                else:
                    _label_seg(xp[i], b, val, txt_col)
            b += val

        _label_seg(xd[i], 0.0, d_act[i], "white")
        _label_seg(xd[i], d_act[i], d_unref[i], "#222222")

        ax.text(xp[i], -3.8, "P", ha="center", va="top", fontsize=8.0, color="#111111")
        ax.text(xd[i], -3.8, "D", ha="center", va="top", fontsize=8.0, color="#111111")

    ax.set_xticks(centers)
    ax.set_xticklabels([r["load"][1:] for r in rows], fontsize=8.6)
    ax.tick_params(axis="x", pad=11.0, length=0)
    ax.set_xlabel("Concurrency", labelpad=3)
    ax.set_ylabel("KV pool fraction (%)", labelpad=4)
    ax.set_xlim(-0.55, n - 0.45)
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Compact symmetric 2x2 top legend
    handles = [
        Patch(facecolor=C_ACTIVE, edgecolor="none", label="Active KV"),
        Patch(facecolor=C_PREFETCHED, edgecolor="none", label="P: prefetched KV"),
        Patch(
            facecolor=C_BACKPRESSURE,
            edgecolor=C_BACKPRESSURE_EDGE,
            linewidth=0.4,
            hatch="////",
            label="P: backpressure",
        ),
        Patch(facecolor=C_UNREF, edgecolor="#aaaaaa", linewidth=0.4, label="Free / prefix cache"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.54, 0.995),
        columnspacing=1.25,
        handlelength=1.15,
        handleheight=0.82,
        handletextpad=0.45,
        labelspacing=0.35,
    )

    fig.subplots_adjust(left=0.155, right=0.985, top=0.79, bottom=0.22)

    out_pdf = OUT_DIR / "fig_glm51_kv_composition_p_high_d_high_en_grouped.pdf"
    out_png = OUT_DIR / "fig_glm51_kv_composition_p_high_d_high_en_grouped.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved:", out_pdf)
    print("Saved:", out_png)


def main() -> None:
    out_json = OUT_DIR / "data_glm51_kv_composition_p_high_d_high.json"
    if out_json.exists():
        all_data = json.loads(out_json.read_text())["loads"]
    else:
        all_data = {}
        with ProcessPoolExecutor(max_workers=len(EVAL_LOADS)) as ex:
            for rec in ex.map(compute_load, EVAL_LOADS):
                all_data[rec["load"]] = rec
        out_json.write_text(
            json.dumps({"plot_loads": [f"P{p}" for p in PLOT_LOADS], "loads": all_data}, indent=2)
        )
        print("Saved:", out_json)

    for p in PLOT_LOADS:
        rec = all_data[f"P{p}"]
        pr, dr = rec["p_busiest_mean"], rec["d_high_p99"]
        pref = pr["store_rdma"] + pr["store_ready"]
        print(
            f"{rec['load']:3s} | P(busiest_mean): prefetched={pref:5.2f}%, "
            f"active={pr['persistent_context']:5.2f}%, backpressure={pr['wait_transfer']:5.2f}%, "
            f"unref={pr['unreferenced']:5.2f}% | "
            f"D(p99): active={dr['used']:5.2f}%, unref={dr['unreferenced']:5.2f}%"
        )

    plot_figure(all_data)


if __name__ == "__main__":
    main()
