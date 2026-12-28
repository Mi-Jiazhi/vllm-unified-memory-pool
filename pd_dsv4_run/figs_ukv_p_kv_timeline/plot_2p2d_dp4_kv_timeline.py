#!/usr/bin/env python3
"""Plot 2P2D (2 pairs x [4xDP Prefill + 1xTP4 Decode]) UKV P/D KV-pool timelines.

Strictly follows pd_dsv4_run/GUIDE_ukv_pd_kv_timeline.md:
  1. P pool residual: own = used - warm - cold (never heuristically split);
     request concurrency curves (P_run / P_wait / D_run / D_wait) plotted separately.
  2. Cold-page accounting parameterized by C4A_PERMUTE and warm ratio r:
     - glm51_p16 layout (Indexer block=64, MLA page=16):
         warm = ceil(L/64) + ceil(L/16) during [t_p_done, min(t_wr + 1.0, t_end))
         cold = cold_frac * ceil(L/16)  during [min(t_wr + 1.0, t_end), t_end)
         where cold_frac = (1 - r) when C4A_PERMUTE=1 (0.88 for r=0.12),
                           0.95    when C4A_PERMUTE=0.
     - dsv4 layout (block=64):
         warm = ceil(L/64), cold = (1 - r) * ceil(L/64) (or 0.95 when permute=0).
  3. D pool attribution tightly closed with P warm-release:
     - glm51_p16: d_base = ceil(L/64) + r * ceil(L/16) (Indexer + r*warm MLA),
                  d_res  = max(d_used - d_base, 0) (output + handoff transient).
  4. D freeze detection: jointly checks (d_run, d_kv, d_wait) flat >= 120s while
     non-idle, annotates freeze line, and truncates summary window.

Outputs in --out:
  - <tag>_pd_both_timeline.png     (Pair g1 & g2: P pool, D pool, Queue dynamics)
  - <tag>_8dp_p_pool_split.png     (2x4 grid: per-DP-rank P0..P7 KV split + queues)
  - pool_split_summary.json        (Full [0, 1800)s and Steady [900, 1800)s stats)
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def step_sum(times: np.ndarray, events: list[tuple[float, float, float]]) -> np.ndarray:
    if not events:
        return np.zeros_like(times, dtype=float)
    pts = sorted([(a, v) for a, b, v in events] + [(b, -v) for a, b, v in events])
    ts = np.array([p[0] for p in pts], dtype=float)
    cs = np.cumsum([p[1] for p in pts], dtype=float)
    idx = np.searchsorted(ts, times, side="right") - 1
    return np.where(idx >= 0, cs[np.clip(idx, 0, None)], 0.0)


def freeze_at(
    x: np.ndarray,
    gauges: tuple[np.ndarray, ...],
    a: float = 300.0,
    min_gap: float = 120.0,
    min_value: float = 1.0,
) -> float | None:
    if x.size < 10:
        return None
    still = np.ones(x.size - 1, dtype=bool)
    for g in gauges:
        still &= np.abs(np.diff(np.asarray(g, dtype=float))) < 1e-9
    best, start = None, None
    for i, is_still in enumerate(still):
        if not is_still:
            start = None
            continue
        if start is None:
            start = i
        length = float(x[i + 1] - x[start])
        if length >= min_gap and x[start] >= a and float(gauges[0][start]) >= min_value:
            if best is None or x[start] < best:
                best = float(x[start])
    return best


def parse_min_blocks(log_path: Path) -> int:
    vals = []
    if not log_path.exists():
        raise FileNotFoundError(f"Missing log file: {log_path}")
    for line in log_path.read_text(errors="ignore").splitlines():
        if "packed KV layout:" in line:
            m = re.search(r"num_blocks=(\d+)", line)
            if m and int(m.group(1)) > 1000:
                vals.append(int(m.group(1)))
    if not vals:
        raise ValueError(f"No packed KV layout num_blocks>1000 found in {log_path}")
    return min(vals)


def blocks_warm(isl: float, layout: str) -> float:
    if layout == "glm51_p16":
        return float(np.ceil(isl / 64.0) + np.ceil(isl / 16.0))
    return float(np.ceil(isl / 64.0))


def blocks_cold(isl: float, cold_frac: float, layout: str) -> float:
    if layout == "glm51_p16":
        return cold_frac * float(np.ceil(isl / 16.0))
    return cold_frac * float(np.ceil(isl / 64.0))


def blocks_d_base(isl: float, ratio: float, layout: str) -> float:
    if layout == "glm51_p16":
        return float(np.ceil(isl / 64.0) + ratio * np.ceil(isl / 16.0))
    return float(np.ceil(isl / 256.0) + ratio * np.ceil(isl / 64.0) + 107.0)


def load_and_match(run_dir: Path) -> tuple[float, list[dict], list[dict], list[int], list[int], dict]:
    status = json.loads((run_dir / "status.json").read_text())
    sf = json.loads((run_dir / "summary_full.json").read_text())[0]
    t0 = float(sf["profiling_window"]["start"])

    # Discover pair names (g1/g2 or p1/p2)
    pair_dirs = sorted([p for p in run_dir.iterdir() if p.is_dir() and p.name.startswith("pair_")])
    pair_names = [p.name.removeprefix("pair_") for p in pair_dirs]
    assert len(pair_names) == 2, f"Expected 2 pairs, found {pair_names}"

    p_totals = []
    d_totals = []
    for pname in pair_names:
        pdir = run_dir / f"pair_{pname}"
        for dp in range(4):
            p_totals.append(parse_min_blocks(pdir / f"prefill_dp{dp}_pp0.log"))
        d_totals.append(parse_min_blocks(pdir / "decode_pp0.log"))

    h_by_rid = {}
    for line in (run_dir / "handoff.jsonl").read_text().splitlines():
        if line.strip():
            h = json.loads(line)
            h_by_rid[h["request_id"]] = h

    reqs_j = [json.loads(l) for l in (run_dir / "requests.jsonl").read_text().splitlines() if l.strip()]
    prof_j = [
        json.loads(l)
        for l in (run_dir / "perf_out/aiperf/profile_export.jsonl").read_text().splitlines()
        if l.strip()
    ]

    req_by_sess: dict[str, list[dict]] = {}
    for r in reqs_j:
        req_by_sess.setdefault(r.get("session"), []).append(r)

    matched = []
    used_rids: set[str] = set()
    for d in sorted(prof_j, key=lambda x: x.get("metadata", {}).get("request_start_ns", 0)):
        md = d.get("metadata", {})
        mt = d.get("metrics", {})
        t_start = md.get("request_start_ns", 0) / 1e9
        t_end = md.get("request_end_ns", 0) / 1e9
        ttft_ms = (mt.get("time_to_first_token") or {}).get("value")
        isl = float((mt.get("input_sequence_length") or {}).get("value") or 0)
        osl = float((mt.get("output_sequence_length") or {}).get("value") or 0)
        t_ttft = (t_start + ttft_ms / 1e3) if ttft_ms is not None else None
        corr = md.get("x_correlation_id")

        best, best_dt = None, 1e9
        for r in req_by_sess.get(corr, []):
            if r["request_id"] in used_rids:
                continue
            dt = abs(r["wall"] - t_start)
            if dt < best_dt and dt < 60.0:
                best_dt = dt
                best = r

        if best is not None:
            used_rids.add(best["request_id"])
            h = h_by_rid.get(best["request_id"])
            matched.append(
                {
                    "phase": md.get("benchmark_phase", ""),
                    "isl": isl,
                    "osl": osl,
                    "t_start": t_start,
                    "t_ttft": t_ttft,
                    "t_end": t_end,
                    "p_idx": int(best["prefill_index"]),
                    "d_idx": int(best["decode_index"]),
                    "t_p_done": float(h["t_p_done"]) if h and h.get("t_p_done") is not None else None,
                    "t_d_first": float(h["t_d_first_chunk"])
                    if h and h.get("t_d_first_chunk") is not None
                    else None,
                }
            )

    tl = [json.loads(l) for l in (run_dir / "metrics_timeline.jsonl").read_text().splitlines() if l.strip()]
    return t0, matched, tl, p_totals, d_totals, {"status": status, "pair_names": pair_names}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layout", choices=("glm51_p16", "dsv4"), default="glm51_p16")
    ap.add_argument("--a", type=float, default=0.0)
    ap.add_argument("--b", type=float, default=1800.0)
    ap.add_argument("--steady-a", type=float, default=900.0)
    ap.add_argument("--cold-frac", type=float, default=None)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0, matched, tl, p_totals, d_totals, meta = load_and_match(run_dir)
    status = meta["status"]
    pair_names = meta["pair_names"]
    ratio = float(status.get("ratio", 0.12))
    permute = int(status.get("c4a_permute", 1))
    cold_frac = args.cold_frac if args.cold_frac is not None else ((1.0 - ratio) if permute else 0.95)
    cold_pct_lbl = int(round(cold_frac * 100))
    warm_pct_lbl = int(round(ratio * 100))

    T = np.array([row["wall"] for row in tl], dtype=float)
    x = T - t0

    # Per-DP-rank P series (P0..P7)
    p_series = []
    for pi in range(8):
        g = pair_names[0] if pi < 4 else pair_names[1]
        dp = pi % 4
        tp = p_totals[pi]
        used = np.array([row["p_metrics"][g][dp]["vllm:kv_cache_usage_perc"] for row in tl], dtype=float) * tp
        p_run = np.array([row["p_metrics"][g][dp]["vllm:num_requests_running"] for row in tl], dtype=float)
        p_wait = np.array([row["p_metrics"][g][dp]["vllm:num_requests_waiting"] for row in tl], dtype=float)

        warm_ev, cold_ev = [], []
        for m in matched:
            if m["p_idx"] != pi or m["isl"] <= 0 or m["t_p_done"] is None:
                continue
            L = m["isl"]
            bw = blocks_warm(L, args.layout)
            bc = blocks_cold(L, cold_frac, args.layout)
            t_fin = m["t_p_done"]
            t_wr = m["t_d_first"] if m["t_d_first"] is not None else m["t_ttft"]
            t_end = m["t_end"]
            if t_wr is not None and t_wr < t_end:
                t_wp = min(t_wr + 1.0, t_end)
                warm_ev.append((t_fin, t_wp, bw))
                cold_ev.append((t_wp, t_end, bc))
            else:
                warm_ev.append((t_fin, t_end, bw))

        warm = step_sum(T, warm_ev)
        cold = step_sum(T, cold_ev)
        own = used - warm - cold
        p_series.append(
            {
                "name": f"P{pi}",
                "pair": g,
                "dp": dp,
                "total": tp,
                "used": used,
                "own": own,
                "warm": warm,
                "cold": cold,
                "p_run": p_run,
                "p_wait": p_wait,
            }
        )

    # Per-D series (D0, D1)
    d_series = []
    for di, g in enumerate(pair_names):
        td = d_totals[di]
        d_used = np.array([row["d"][g]["vllm:kv_cache_usage_perc"] for row in tl], dtype=float) * td
        d_run = np.array([row["d"][g]["vllm:num_requests_running"] for row in tl], dtype=float)
        d_wait = np.array([row["d"][g]["vllm:num_requests_waiting"] for row in tl], dtype=float)
        base_ev = []
        for m in matched:
            if m["d_idx"] != di or m["isl"] <= 0:
                continue
            t_start_d = m["t_d_first"] if m["t_d_first"] is not None else (m["t_ttft"] or m["t_p_done"])
            if t_start_d is None or t_start_d >= m["t_end"]:
                continue
            base_ev.append((t_start_d, m["t_end"], blocks_d_base(m["isl"], ratio, args.layout)))
        d_base_raw = step_sum(T, base_ev)
        d_base_arr = np.minimum(d_base_raw, d_used)
        d_res = np.maximum(d_used - d_base_arr, 0.0)
        frz = freeze_at(x, (d_run, d_used / td * 100.0, d_wait), a=max(300.0, args.a))
        d_series.append(
            {
                "name": f"D{di}",
                "pair": g,
                "total": td,
                "used": d_used,
                "base": d_base_arr,
                "res": d_res,
                "d_run": d_run,
                "d_wait": d_wait,
                "freeze": frz,
            }
        )

    freezes = [ds["freeze"] for ds in d_series if ds["freeze"] is not None]
    b_plot = min([args.b] + freezes)
    m_full = (x >= args.a) & (x <= b_plot)
    m_st = (x >= args.steady_a) & (x < b_plot)
    xs = x[m_full]

    # Build summary JSON
    summary: dict = {
        "meta": {
            "tag": args.tag,
            "run_dir": str(run_dir),
            "layout": args.layout,
            "ratio": ratio,
            "c4a_permute": permute,
            "cold_frac": round(cold_frac, 4),
            "matched_requests": len(matched),
            "window_full": [args.a, round(b_plot, 1)],
            "window_steady": [args.steady_a, round(b_plot, 1)],
        }
    }
    for ps in p_series:
        tp = ps["total"]
        summary[ps["name"]] = {
            "total_blocks": tp,
            "full_used_pct": round(float(ps["used"][m_full].mean() / tp * 100), 2),
            "full_own_pct": round(float(ps["own"][m_full].mean() / tp * 100), 2),
            "full_warm_pct": round(float(ps["warm"][m_full].mean() / tp * 100), 2),
            "full_cold_pct": round(float(ps["cold"][m_full].mean() / tp * 100), 2),
            "steady_used_pct": round(float(ps["used"][m_st].mean() / tp * 100), 2),
            "steady_own_pct": round(float(ps["own"][m_st].mean() / tp * 100), 2),
            "steady_warm_pct": round(float(ps["warm"][m_st].mean() / tp * 100), 2),
            "steady_cold_pct": round(float(ps["cold"][m_st].mean() / tp * 100), 2),
            "neg_own_pct": round(float(np.mean(ps["own"][m_full] < -0.02 * tp) * 100), 2),
            "steady_p_run": round(float(ps["p_run"][m_st].mean()), 2),
            "steady_p_wait": round(float(ps["p_wait"][m_st].mean()), 2),
        }
    for ds in d_series:
        td = ds["total"]
        summary[ds["name"]] = {
            "total_blocks": td,
            "freeze_s": None if ds["freeze"] is None else round(ds["freeze"], 1),
            "full_used_pct": round(float(ds["used"][m_full].mean() / td * 100), 2),
            "full_base_pct": round(float(ds["base"][m_full].mean() / td * 100), 2),
            "full_res_pct": round(float(ds["res"][m_full].mean() / td * 100), 2),
            "peak_used_pct": round(float(ds["used"][m_full].max() / td * 100), 2),
            "steady_used_pct": round(float(ds["used"][m_st].mean() / td * 100), 2),
            "steady_base_pct": round(float(ds["base"][m_st].mean() / td * 100), 2),
            "steady_res_pct": round(float(ds["res"][m_st].mean() / td * 100), 2),
            "steady_d_run": round(float(ds["d_run"][m_st].mean()), 2),
            "steady_d_wait": round(float(ds["d_wait"][m_st].mean()), 2),
        }

    # --- Figure 1: Pair-Level P/D KV Pool Split & Queue Timeline (3x2) ---
    fig, axes = plt.subplots(3, 2, figsize=(16.5, 10.6), sharex=True, dpi=180)
    for ci, pname in enumerate(pair_names):
        p_grp = p_series[ci * 4 : (ci + 1) * 4]
        ds = d_series[ci]
        tp_sum = sum(p["total"] for p in p_grp)
        td = ds["total"]

        p_used_sum = sum(p["used"] for p in p_grp) / tp_sum * 100.0
        p_own_sum = np.maximum(sum(p["own"] for p in p_grp), 0.0) / tp_sum * 100.0
        p_warm_sum = np.maximum(sum(p["warm"] for p in p_grp), 0.0) / tp_sum * 100.0
        p_cold_sum = np.maximum(sum(p["cold"] for p in p_grp), 0.0) / tp_sum * 100.0
        p_busiest = np.max([p["used"] / p["total"] * 100.0 for p in p_grp], axis=0)

        p_run_sum = sum(p["p_run"] for p in p_grp)
        p_wait_sum = sum(p["p_wait"] for p in p_grp)

        # Row 0: P Pool
        axp = axes[0, ci]
        axp.stackplot(
            xs,
            p_own_sum[m_full],
            p_warm_sum[m_full],
            p_cold_sum[m_full],
            colors=["#4c78a8", "#f5a642", "#d15b52"],
            labels=[
                "P own (p_run + p_def + pin)",
                "P warm handoff (100% KV)",
                f"P cold held for D ({cold_pct_lbl}% MLA)",
            ],
            alpha=0.92,
            linewidth=0,
        )
        axp.plot(xs, p_used_sum[m_full], color="#111111", lw=1.0, label="P avg used (%)")
        axp.plot(xs, p_busiest[m_full], color="#7a1c1c", lw=0.9, ls="--", alpha=0.85, label="P busiest DP rank (%)")
        axp.axvline(args.steady_a, color="#444444", ls=":", lw=1.0)
        if ds["freeze"] is not None:
            axp.axvline(ds["freeze"], color="black", lw=1.2)
        st_used = p_used_sum[m_st].mean()
        st_own = (sum(p["own"] for p in p_grp)[m_st].mean() / tp_sum) * 100.0
        st_cold = p_cold_sum[m_st].mean()
        axp.set_title(
            f"Pair {pname}: Prefill Pool (4×DP, {tp_sum/1e3:.1f}K blocks) — "
            f"Steady avg={st_used:.1f}% (own={st_own:.1f}%, cold={st_cold:.1f}%)",
            fontsize=10.2,
        )
        axp.set_ylim(0, 105)
        axp.grid(alpha=0.25)
        if ci == 0:
            axp.set_ylabel("P KV Pool (%)", fontsize=10)
            axp.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

        # Row 1: D Pool
        axd = axes[1, ci]
        d_base_pct = ds["base"] / td * 100.0
        d_res_pct = ds["res"] / td * 100.0
        d_used_pct = ds["used"] / td * 100.0
        axd.stackplot(
            xs,
            d_base_pct[m_full],
            d_res_pct[m_full],
            colors=["#2e9e3d", "#8fd18f"],
            labels=[
                f"D base (Indexer + {warm_pct_lbl}% warm MLA)",
                "D transient residual (output + handoff)",
            ],
            alpha=0.92,
            linewidth=0,
        )
        axd.plot(xs, d_used_pct[m_full], color="#111111", lw=1.0, label="D total used (%)")
        axd.axvline(args.steady_a, color="#444444", ls=":", lw=1.0)
        if ds["freeze"] is not None:
            axd.axvline(ds["freeze"], color="black", lw=1.2)
        axd.set_title(
            f"Pair {pname}: Decode Pool (TP4, {td/1e3:.1f}K blocks) — "
            f"Steady avg={d_used_pct[m_st].mean():.1f}% (peak={d_used_pct[m_full].max():.1f}%)",
            fontsize=10.2,
        )
        axd.set_ylim(0, 105)
        axd.grid(alpha=0.25)
        if ci == 0:
            axd.set_ylabel("D KV Pool (%)", fontsize=10)
            axd.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

        # Row 2: Queue Dynamics
        axq = axes[2, ci]
        axq.plot(xs, p_run_sum[m_full], color="#3b6fb6", lw=1.1, label=f"P_run (steady {p_run_sum[m_st].mean():.1f})")
        axq.plot(xs, p_wait_sum[m_full], color="#c8443c", lw=1.1, label=f"P_wait (steady {p_wait_sum[m_st].mean():.1f})")
        axq.plot(xs, ds["d_run"][m_full], color="#2ca02c", lw=1.2, label=f"D_run (steady {ds['d_run'][m_st].mean():.1f})")
        axq.plot(
            xs,
            ds["d_wait"][m_full],
            color="#8c6bb1",
            lw=1.0,
            ls="--",
            label=f"D_wait (steady {ds['d_wait'][m_st].mean():.2f})",
        )
        axq.axvline(args.steady_a, color="#444444", ls=":", lw=1.0)
        if ds["freeze"] is not None:
            axq.axvline(ds["freeze"], color="black", lw=1.2)
        axq.set_title(f"Pair {pname}: Prefill vs Decode Queue Dynamics", fontsize=10.2)
        axq.set_xlabel(f"Profiling Time (s) [dotted line = steady window start {args.steady_a:.0f}s]", fontsize=9.5)
        axq.set_xlim(args.a, b_plot)
        axq.grid(alpha=0.25)
        axq.legend(loc="upper right", fontsize=8.0, ncol=2, framealpha=0.92)
        if ci == 0:
            axq.set_ylabel("Active / Queued Reqs", fontsize=10)

    fig.suptitle(
        f"{args.title}: Pair-Level P/D KV Pool Split & Queue Timeline [{args.a:.0f}, {b_plot:.0f})s",
        fontsize=12.5,
        y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.968])
    out_both = out_dir / f"{args.tag}_pd_both_timeline.png"
    fig.savefig(out_both, dpi=180)
    plt.close(fig)

    # --- Figure 2: Per-DP-Rank P KV Pool Split (2x4 grid: P0..P7) ---
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 8.2), sharex=True, sharey=True, dpi=180)
    max_q = max(
        max(float(p["p_run"][m_full].max()), float(p["p_wait"][m_full].max()))
        for p in p_series
    )
    q_ylim = max(10.0, np.ceil((max_q + 1.0) / 2.0) * 2.0)

    for idx, ps in enumerate(p_series):
        r_i, c_i = divmod(idx, 4)
        ax = axes[r_i, c_i]
        tp = ps["total"]
        own_p = np.maximum(ps["own"], 0.0) / tp * 100.0
        warm_p = np.maximum(ps["warm"], 0.0) / tp * 100.0
        cold_p = np.maximum(ps["cold"], 0.0) / tp * 100.0
        used_p = ps["used"] / tp * 100.0

        ax.stackplot(
            xs,
            own_p[m_full],
            warm_p[m_full],
            cold_p[m_full],
            colors=["#4c78a8", "#f5a642", "#d15b52"],
            labels=["own", "warm", f"cold ({cold_pct_lbl}%)"],
            alpha=0.92,
            linewidth=0,
        )
        ax.plot(xs, used_p[m_full], color="#111111", lw=0.85)
        ax.axvline(args.steady_a, color="#444444", ls=":", lw=0.9)
        ax.set_ylim(0, 105)
        ax.set_xlim(args.a, b_plot)
        ax.grid(alpha=0.22)

        ax2 = ax.twinx()
        ax2.plot(xs, ps["p_run"][m_full], color="#1f77b4", lw=0.85, ls="--", alpha=0.85, label="p_run")
        ax2.plot(xs, ps["p_wait"][m_full], color="#8c2d2d", lw=0.85, ls=":", alpha=0.85, label="p_wait")
        ax2.set_ylim(0, q_ylim)
        if c_i != 3:
            ax2.set_yticklabels([])
        else:
            ax2.set_ylabel("Reqs (run/wait)", fontsize=8.5)

        st_u = used_p[m_st].mean()
        st_o = ps["own"][m_st].mean() / tp * 100.0
        st_c = cold_p[m_st].mean()
        ax.set_title(
            f"{ps['name']} ({ps['pair']} dp{ps['dp']}) | st_used={st_u:.0f}% own={st_o:.0f}% cold={st_c:.0f}%",
            fontsize=9.0,
        )
        if c_i == 0:
            ax.set_ylabel("P KV Pool (%)", fontsize=9.2)
        if r_i == 1:
            ax.set_xlabel("Time (s)", fontsize=9.2)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9)
            ax2.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

    avg_tp = sum(p_totals) / len(p_totals)
    fig.suptitle(
        f"{args.title}: Per-DP-Rank P KV Pool Split (8 × {avg_tp/1e3:.1f}K blocks) & P_run/P_wait [{args.a:.0f}, {b_plot:.0f})s",
        fontsize=12.2,
        y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.962])
    out_8dp = out_dir / f"{args.tag}_8dp_p_pool_split.png"
    fig.savefig(out_8dp, dpi=180)
    plt.close(fig)

    # Save summary JSON
    out_json = out_dir / "pool_split_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote: {out_both}")
    print(f"Wrote: {out_8dp}")
    print(f"Wrote: {out_json}")


if __name__ == "__main__":
    main()
