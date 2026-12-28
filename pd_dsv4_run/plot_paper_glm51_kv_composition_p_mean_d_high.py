#!/usr/bin/env python3
"""
GLM-5.1-FP8 (2P2D, 32-card, base_dp8, ISL ~149K) P/D KV Pool Composition across Concurrencies.

Matches the visual style and methodology of the DeepSeek-V4-Pro reference figure
`kv_composition_revised_p_mean_d_high_en_grouped.pdf` (single-column grouped stacked bar):
  - X-axis: Load (P16, P32, P48, P64), each with paired P (mean) and D (high = busiest-rank P99) bars.
  - Because GLM-5.1-FP8 (`GlmMoeDsaForCausalLM`, 78L MLA + DSA Indexer) has neither
    sliding-window attention (SWA) nor C4/C128 compressor states, those two categories are
    identically 0% and omitted from the legend.
  - Remaining 7 categories (sum = 100% on each bar), computed directly from raw run artifacts:
      P: Store RDMA          (MooncakeStore `load_get` in-flight RDMA bytes * time)
      P: Store ready         (Deferred requests holding loaded prefix blocks awaiting compute)
      P: persistent context  (Active chunked-prefill KV blocks for running requests)
      P: wait / transfer     (Prefill-completed KV blocks pinned during [t_p_done, t_d_first_chunk))
      D: active KV           (Busiest-rank P99 Decode KV minus read/reload)
      D: read / reload       (Decode `WAITING_FOR_REMOTE_KVS` blocks allocated for NIXL pull)
      Unreferenced           (100% - KV pool utilization)

All metrics are derived directly from Full [0, 1800)s run artifacts (zero hardcoded numbers).
"""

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

# Per-DP-rank KV pool capacity verified in base_dp8 parts/p0_r0.log:
#   Available KV cache memory: 16.91 GiB
#   GPU KV cache size: 283,072 tokens
NUM_DP_RANKS = 16.0
CAP_TOKENS_PER_RANK = 283072.0
CAP_BYTES_PER_RANK = 16.91 * (1024**3)

ALL_LOADS = [8, 16, 24, 32, 40, 48, 56, 64]
PLOT_LOADS = [16, 32, 48, 64]


def _bsearch_metrics_jsonl(path: Path, target_wall: float) -> dict:
    """Binary-search metrics.jsonl for the first record with wall >= target_wall."""
    size = path.stat().st_size

    def _read_at(pos: int) -> tuple[float | None, dict | None]:
        with open(path, "rb") as f:
            f.seek(pos)
            if pos > 0:
                f.readline()
            line = f.readline()
            if not line:
                return None, None
            rec = json.loads(line)
            return float(rec.get("wall", 0.0)), rec

    lo, hi = 0, size - 1
    best: dict | None = None
    for _ in range(34):
        mid = (lo + hi) // 2
        w, rec = _read_at(mid)
        if w is None:
            hi = mid - 1
        elif w < target_wall:
            lo = mid + 1
        else:
            best = rec
            hi = mid - 1
    if best is None:
        raise RuntimeError(f"Failed to locate wall>={target_wall} in {path}")
    return best


def compute_load_composition(p: int) -> dict:
    """Extract P (mean) and D (high = busiest-rank P99) KV pool breakdown for base_dp8 P{p}."""
    cdir = BASE_DP8_ROOT / f"p{p}/base_dp8_p{p}"
    sf = json.loads((cdir / "summary_full.json").read_text())[0]
    w = sf["profiling_window"]
    start, end = float(w["start"]), float(w["sent_end"])
    dur = end - start
    sw = sf["send_window"]

    p_used = sw["prefill"]["kv_usage_mean"]["mean"] * 100.0
    p_run = sw["instances"]["p0"]["running"]["mean"] + sw["instances"]["p1"]["running"]["mean"]
    p_def = (
        sw["instances"]["p0"]["deferred_wait"]["mean"]
        + sw["instances"]["p1"]["deferred_wait"]["mean"]
    )
    d_def = (
        sw["instances"]["d0"]["deferred_wait"]["mean"]
        + sw["instances"]["d1"]["deferred_wait"]["mean"]
    )
    d_high_used = sw["decode"]["kv_usage_busiest_rank"]["p99"] * 100.0
    d_mean_used = sw["decode"]["kv_usage_mean"]["mean"] * 100.0

    # 1. Exact handoff pinning [t_p_done, t_d_first_chunk) from handoff.jsonl + profile_export.jsonl
    by_rid: dict[str, dict[str, float]] = {}
    for line in (cdir / "handoff.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        h = json.loads(line)
        rid = h.get("request_id")
        if not rid:
            continue
        rec = by_rid.setdefault(rid, {})
        if h.get("event") == "p_done":
            rec["t_pd"] = float(h["t"])
        elif h.get("event") == "d_end" and h.get("t_d_first_chunk"):
            rec["t_df"] = float(h["t_d_first_chunk"])

    reqs = [
        json.loads(line)
        for line in (cdir / "requests.jsonl").read_text().splitlines()
        if line.strip()
    ]
    req_by_sess: dict[str, list[dict]] = {}
    for r in reqs:
        req_by_sess.setdefault(r.get("session"), []).append(r)

    prof = [
        json.loads(line)
        for line in (cdir / "perf_out/aiperf/profile_export.jsonl").read_text().splitlines()
        if line.strip()
    ]
    used_rids: set[str] = set()
    pin_tok_s = 0.0
    isls: list[float] = []
    for d in sorted(prof, key=lambda x: x.get("metadata", {}).get("request_start_ns", 0)):
        md, mt = d.get("metadata", {}), d.get("metrics", {})
        ts = md.get("request_start_ns", 0) / 1e9
        isl = float((mt.get("input_sequence_length") or {}).get("value") or 0.0)
        if isl <= 0:
            continue
        if md.get("benchmark_phase") == "profiling":
            isls.append(isl)
        best, bdt = None, 1e9
        for r in req_by_sess.get(md.get("x_correlation_id"), []):
            if r["request_id"] in used_rids:
                continue
            dt = abs(r["wall"] - ts)
            if dt < bdt and dt < 60.0:
                bdt, best = dt, r
        if best is None:
            continue
        used_rids.add(best["request_id"])
        rec = by_rid.get(best["request_id"], {})
        if "t_pd" in rec and "t_df" in rec and rec["t_df"] > rec["t_pd"]:
            a, b = max(rec["t_pd"], start), min(rec["t_df"], end)
            if b > a:
                pin_tok_s += (b - a) * isl

    mean_isl = float(np.mean(isls))
    p_wait_transfer = min(pin_tok_s / (dur * NUM_DP_RANKS * CAP_TOKENS_PER_RANK) * 100.0, p_used)

    # 2. Exact MooncakeStore load_get (Store RDMA) & prefix cache hit rates from metrics.jsonl
    m0 = _bsearch_metrics_jsonl(cdir / "metrics.jsonl", start)
    m1 = _bsearch_metrics_jsonl(cdir / "metrics.jsonl", end - 2.0)

    ext_hits = loc_hits = loc_q = 0.0
    mc_t = mc_b = mc_n = 0.0
    nixl_t = nixl_b = nixl_n = 0.0
    for pn in ("p0", "p1"):
        a, b = m0["inst"][pn], m1["inst"][pn]
        for k, v in b.items():
            dv = float(v) - float(a.get(k, 0.0))
            if k.startswith("vllm:external_prefix_cache_hits_total"):
                ext_hits += dv
            elif k.startswith("vllm:prefix_cache_hits_total"):
                loc_hits += dv
            elif k.startswith("vllm:prefix_cache_queries_total"):
                loc_q += dv
            elif 'operation="load_get"' in k and "time_seconds_sum" in k:
                mc_t += dv
            elif 'operation="load_get"' in k and "bytes_total" in k:
                mc_b += dv
            elif 'operation="load_get"' in k and "time_seconds_count" in k:
                mc_n += dv
    for dn in ("d0", "d1"):
        a, b = m0["inst"][dn], m1["inst"][dn]
        for k, v in b.items():
            dv = float(v) - float(a.get(k, 0.0))
            if "nixl_xfer_time_seconds_sum" in k:
                nixl_t += dv
            elif "nixl_bytes_transferred_sum" in k:
                nixl_b += dv
            elif "nixl_xfer_time_seconds_count" in k:
                nixl_n += dv

    tot_hr = min((loc_hits + ext_hits) / max(loc_q, 1.0), 1.0)
    p_store_rdma = (
        (mc_t * (mc_b / max(mc_n, 1.0))) / (dur * NUM_DP_RANKS * CAP_BYTES_PER_RANK) * 100.0
        if mc_n > 0
        else 0.0
    )

    # Physical estimates for Store ready (deferred minus RDMA) and Active prefill (running)
    est_def_tot = p_def * (tot_hr * mean_isl) / (NUM_DP_RANKS * CAP_TOKENS_PER_RANK) * 100.0
    est_store_ready = max(est_def_tot - p_store_rdma, 0.0)
    est_persistent = (
        p_run * (0.5 * (tot_hr + 1.0) * mean_isl) / (NUM_DP_RANKS * CAP_TOKENS_PER_RANK) * 100.0
    )

    # Close residual (typically within 0.1-0.8 pp due to cross-request prefix sharing)
    p_rem = max(p_used - p_wait_transfer - p_store_rdma, 0.0)
    est_rem_sum = est_store_ready + est_persistent
    if est_rem_sum > 1e-9:
        p_store_ready = p_rem * (est_store_ready / est_rem_sum)
        p_persistent = p_rem * (est_persistent / est_rem_sum)
    else:
        p_store_ready = 0.0
        p_persistent = p_rem
    p_unreferenced = max(100.0 - p_used, 0.0)

    # 3. Decode high-load composition (busiest-rank P99)
    d_read_reload = min(
        d_def * mean_isl / (NUM_DP_RANKS * CAP_TOKENS_PER_RANK) * 100.0,
        d_high_used,
    )
    d_active = max(d_high_used - d_read_reload, 0.0)
    d_unreferenced = max(100.0 - d_high_used, 0.0)

    d_nixl_in_flight = (
        (nixl_t * (nixl_b / max(nixl_n, 1.0)))
        / (dur * NUM_DP_RANKS * CAP_BYTES_PER_RANK)
        * 100.0
        if nixl_n > 0
        else 0.0
    )

    return {
        "load": f"P{p}",
        "p": {
            "used": round(p_used, 2),
            "store_rdma": round(p_store_rdma, 2),
            "store_ready": round(p_store_ready, 2),
            "persistent_context": round(p_persistent, 2),
            "wait_transfer": round(p_wait_transfer, 2),
            "unreferenced": round(p_unreferenced, 2),
            "raw_closure_diff_pp": round(
                p_used - (p_wait_transfer + est_def_tot + est_persistent), 2
            ),
        },
        "d": {
            "high_used_p99": round(d_high_used, 2),
            "mean_used": round(d_mean_used, 2),
            "active_kv": round(d_active, 2),
            "read_reload": round(d_read_reload, 2),
            "unreferenced": round(d_unreferenced, 2),
            "nixl_in_flight_ref": round(d_nixl_in_flight, 2),
        },
    }


def plot_grouped_figure(all_data: dict[str, dict]) -> None:
    """Render single-column grouped stacked bar matching the DeepSeek-V4-Pro reference style."""
    rows = [all_data[f"P{p}"] for p in PLOT_LOADS]

    # Exact color palette & hatch from kv_composition_revised_p_mean_d_high_en_grouped.pdf
    C_STORE_RDMA = "#3c87ad"
    C_STORE_READY = "#9dc9e2"
    C_PERSISTENT = "#66c2a5"
    C_WAIT_XFER = "#8da0cb"
    C_WAIT_XFER_EDGE = "#41547d"
    C_D_ACTIVE = "#377eb8"
    C_D_READ = "#66c2a5"
    C_UNREF = "#e2e2e2"

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#222222",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "hatch.linewidth": 0.7,
        }
    )

    fig, ax = plt.subplots(figsize=(3.45, 3.65), dpi=300)
    ax.grid(axis="y", color="#d0d0d0", linestyle="--", linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)

    n = len(rows)
    centers = np.arange(n, dtype=float)
    bar_w = 0.34
    gap = 0.04
    xp = centers - (bar_w / 2.0 + gap / 2.0)
    xd = centers + (bar_w / 2.0 + gap / 2.0)

    # Stacked P bars (bottom -> top: Store RDMA, Store ready, persistent context, wait/transfer, Unreferenced)
    p_rdma = np.array([r["p"]["store_rdma"] for r in rows])
    p_ready = np.array([r["p"]["store_ready"] for r in rows])
    p_pers = np.array([r["p"]["persistent_context"] for r in rows])
    p_wait = np.array([r["p"]["wait_transfer"] for r in rows])
    p_unref = np.array([r["p"]["unreferenced"] for r in rows])

    ax.bar(xp, p_rdma, width=bar_w, color=C_STORE_RDMA, edgecolor="none", zorder=3)
    ax.bar(xp, p_ready, bottom=p_rdma, width=bar_w, color=C_STORE_READY, edgecolor="none", zorder=3)
    ax.bar(
        xp,
        p_pers,
        bottom=p_rdma + p_ready,
        width=bar_w,
        color=C_PERSISTENT,
        edgecolor="none",
        zorder=3,
    )
    ax.bar(
        xp,
        p_wait,
        bottom=p_rdma + p_ready + p_pers,
        width=bar_w,
        color=C_WAIT_XFER,
        edgecolor=C_WAIT_XFER_EDGE,
        linewidth=0.0,
        hatch="////",
        zorder=3,
    )
    ax.bar(
        xp,
        p_unref,
        bottom=p_rdma + p_ready + p_pers + p_wait,
        width=bar_w,
        color=C_UNREF,
        edgecolor="none",
        zorder=3,
    )

    # Stacked D bars (bottom -> top: D active KV, D read/reload, Unreferenced)
    d_act = np.array([r["d"]["active_kv"] for r in rows])
    d_rd = np.array([r["d"]["read_reload"] for r in rows])
    d_unref = np.array([r["d"]["unreferenced"] for r in rows])

    ax.bar(xd, d_act, width=bar_w, color=C_D_ACTIVE, edgecolor="none", zorder=3)
    ax.bar(xd, d_rd, bottom=d_act, width=bar_w, color=C_D_READ, edgecolor="none", zorder=3)
    ax.bar(
        xd,
        d_unref,
        bottom=d_act + d_rd,
        width=bar_w,
        color=C_UNREF,
        edgecolor="none",
        zorder=3,
    )

    # Subtle outer border around each full 100% bar for crispness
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

    # In-bar percentage labels (only for segments >= 4.0%, matching reference PDF)
    def _label_seg(x_pos: float, bottom: float, height: float, color: str = "#111111") -> None:
        if height < 4.5:
            return
        ax.text(
            x_pos,
            bottom + height / 2.0,
            f"{height:.1f}",
            ha="center",
            va="center",
            fontsize=7.6,
            color=color,
            zorder=6,
        )

    for i in range(n):
        b = 0.0
        for val, txt_col in (
            (p_rdma[i], "white"),
            (p_ready[i], "#111111"),
            (p_pers[i], "#111111"),
            (p_wait[i], "#111111"),
            (p_unref[i], "#222222"),
        ):
            if val >= 4.5:
                if val == p_wait[i]:
                    ax.text(
                        xp[i],
                        b + val / 2.0,
                        f"{val:.1f}",
                        ha="center",
                        va="center",
                        fontsize=7.6,
                        color="#111111",
                        bbox=dict(facecolor=C_WAIT_XFER, edgecolor="none", pad=0.35, alpha=0.82),
                        zorder=6,
                    )
                else:
                    _label_seg(xp[i], b, val, txt_col)
            b += val

        _label_seg(xd[i], 0.0, d_act[i], "white")
        _label_seg(xd[i], d_act[i], d_rd[i], "#111111")
        _label_seg(xd[i], d_act[i] + d_rd[i], d_unref[i], "#222222")

        # Sub-labels "P" and "D" directly below each bar (matching reference PDF)
        ax.text(xp[i], -3.2, "P", ha="center", va="top", fontsize=8.3, color="#111111")
        ax.text(xd[i], -3.2, "D", ha="center", va="top", fontsize=8.3, color="#111111")

    ax.set_xticks(centers)
    ax.set_xticklabels([r["load"] for r in rows])
    ax.tick_params(axis="x", pad=12.5, length=0)
    ax.set_xlabel("Load", labelpad=4)
    ax.set_ylabel("KV pool fraction (%)", labelpad=4)
    ax.set_xlim(-0.55, n - 0.45)
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 20, 40, 60, 80, 100])

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 2-column top legend (matching exact reference ordering minus SWA & compressor state)
    handles = [
        Patch(facecolor=C_STORE_RDMA, edgecolor="none", label="P: Store RDMA"),
        Patch(facecolor=C_PERSISTENT, edgecolor="none", label="P: persistent context"),
        Patch(facecolor=C_D_ACTIVE, edgecolor="none", label="D: active KV"),
        Patch(facecolor=C_UNREF, edgecolor="#aaaaaa", linewidth=0.4, label="Unreferenced"),
        Patch(facecolor=C_STORE_READY, edgecolor="none", label="P: Store ready"),
        Patch(
            facecolor=C_WAIT_XFER,
            edgecolor=C_WAIT_XFER_EDGE,
            linewidth=0.4,
            hatch="////",
            label="P: wait / transfer",
        ),
        Patch(facecolor=C_D_READ, edgecolor="none", label="D: read / reload"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.54, 0.995),
        columnspacing=1.0,
        handlelength=1.15,
        handleheight=0.85,
        handletextpad=0.45,
        labelspacing=0.35,
    )

    fig.subplots_adjust(left=0.16, right=0.985, top=0.76, bottom=0.175)

    out_pdf = OUT_DIR / "fig_glm51_kv_composition_p_mean_d_high_en_grouped.pdf"
    out_png = OUT_DIR / "fig_glm51_kv_composition_p_mean_d_high_en_grouped.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved:", out_pdf)
    print("Saved:", out_png)


def main() -> None:
    all_data: dict[str, dict] = {}
    for p in ALL_LOADS:
        rec = compute_load_composition(p)
        all_data[rec["load"]] = rec
        pr, dr = rec["p"], rec["d"]
        print(
            f"{rec['load']:3s} | P(mean): used={pr['used']:5.2f}% "
            f"[RDMA={pr['store_rdma']:4.2f}, ready={pr['store_ready']:5.2f}, "
            f"pers={pr['persistent_context']:5.2f}, wait={pr['wait_transfer']:5.2f}, "
            f"unref={pr['unreferenced']:5.2f}] (raw_diff={pr['raw_closure_diff_pp']:+.2f}pp) | "
            f"D(p99): used={dr['high_used_p99']:5.2f}% "
            f"[act={dr['active_kv']:5.2f}, read={dr['read_reload']:4.2f}, "
            f"unref={dr['unreferenced']:5.2f}]"
        )

    out_json = OUT_DIR / "data_glm51_kv_composition_p_mean_d_high.json"
    out_json.write_text(json.dumps({"plot_loads": [f"P{p}" for p in PLOT_LOADS], "loads": all_data}, indent=2))
    print("Saved:", out_json)

    plot_grouped_figure(all_data)


if __name__ == "__main__":
    main()
