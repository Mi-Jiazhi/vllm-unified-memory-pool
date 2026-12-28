#!/usr/bin/env python3
"""
Paper Motivation Figure — D-to-P Backpressure Cascade Live Trace on vLLM DP8 (GLM-5.1 149K, P40).
Minimalist ACM SOSP / Aegaeon Style (1 Hz ground-truth telemetry, t = 250..410 s):
  - Top panel:    Decode KV Mean (stuck below 58% 1-slot DP8 ceiling) vs. Prefill KV Breakdown
                  (Active Prefill vs. Backpressure-Pinned KV already finished prefilling)
  - Bottom panel: Decode Capacity Wait (root cause) tracking Pinned Reqs on P (r = +0.902)
                  while Active Prefill Running Reqs collapses to 0 (upstream compute stall)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
CDIR = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51/base_dp8/p40/base_dp8_p40")


def step_sum(times: np.ndarray, events: list[tuple[float, float, float]]) -> np.ndarray:
    if not events:
        return np.zeros_like(times, dtype=float)
    pts = sorted([(a, v) for a, b, v in events] + [(b, -v) for a, b, v in events])
    ts_e = np.array([p[0] for p in pts], dtype=float)
    cs = np.cumsum([p[1] for p in pts], dtype=float)
    idx = np.searchsorted(ts_e, times, side="right") - 1
    return np.where(idx >= 0, cs[np.clip(idx, 0, None)], 0.0)


def main() -> None:
    sf = json.loads((CDIR / "summary_full.json").read_text())[0]
    w = sf["profiling_window"]
    start, end = float(w["start"]), float(w["sent_end"])

    # Match [t_p_done, t_ttft) intervals
    p_done_by_rid = {}
    for line in (CDIR / "handoff.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        h = json.loads(line)
        if h.get("event") == "p_done":
            p_done_by_rid[h["request_id"]] = float(h["t"])

    reqs_j = [json.loads(l) for l in (CDIR / "requests.jsonl").read_text().splitlines() if l.strip()]
    req_by_sess = {}
    for r in reqs_j:
        req_by_sess.setdefault(r.get("session"), []).append(r)

    prof_j = [
        json.loads(l)
        for l in (CDIR / "perf_out/aiperf/profile_export.jsonl").read_text().splitlines()
        if l.strip()
    ]
    used = set()
    evs_cnt, evs_tok = [], []
    for d in sorted(prof_j, key=lambda x: x.get("metadata", {}).get("request_start_ns", 0)):
        md, mt = d.get("metadata", {}), d.get("metrics", {})
        ts = md.get("request_start_ns", 0) / 1e9
        ttft_ms = (mt.get("time_to_first_token") or {}).get("value")
        isl = float((mt.get("input_sequence_length") or {}).get("value") or 0)
        if ttft_ms is None or isl <= 0:
            continue
        t_ttft = ts + ttft_ms / 1e3
        best, bdt = None, 1e9
        for r in req_by_sess.get(md.get("x_correlation_id"), []):
            if r["request_id"] in used:
                continue
            dt = abs(r["wall"] - ts)
            if dt < bdt and dt < 60.0:
                bdt, best = dt, r
        if best is None:
            continue
        used.add(best["request_id"])
        t_pd = p_done_by_rid.get(best["request_id"])
        if t_pd is not None and t_ttft > t_pd:
            evs_cnt.append((t_pd, t_ttft, 1.0))
            evs_tok.append((t_pd, t_ttft, isl))

    # Stream 1Hz metrics.jsonl
    ts_list, p_kv, p_run, d_kv, d_cwait = [], [], [], [], []
    with open(CDIR / "metrics.jsonl") as f:
        for line in f:
            if not line.strip():
                continue
            m = json.loads(line)
            ts = float(m.get("wall") or 0.0)
            if not (start <= ts < end):
                continue
            pv, pr, dv, dcw = [], 0.0, [], 0.0
            for k, v in (m.get("inst") or {}).items():
                if not isinstance(v, dict):
                    continue
                if k.startswith("p"):
                    for mk, mv in v.items():
                        if mk.startswith("vllm:kv_cache_usage_perc"):
                            pv.append(float(mv) * 100.0)
                        elif mk.startswith("vllm:num_requests_running"):
                            pr += float(mv)
                elif k.startswith("d"):
                    for mk, mv in v.items():
                        if mk.startswith("vllm:kv_cache_usage_perc"):
                            dv.append(float(mv) * 100.0)
                        elif mk.startswith("vllm:num_requests_waiting_by_reason") and 'reason="capacity"' in mk:
                            dcw += float(mv)
            if pv and dv:
                ts_list.append(ts)
                p_kv.append(np.mean(pv))
                p_run.append(pr)
                d_kv.append(np.mean(dv))
                d_cwait.append(dcw)

    T = np.array(ts_list, dtype=float)
    rel_t = T - start
    p_kv = np.array(p_kv, dtype=float)
    p_run = np.array(p_run, dtype=float)
    d_kv = np.array(d_kv, dtype=float)
    d_cwait = np.array(d_cwait, dtype=float)

    pinned_reqs = step_sum(T, evs_cnt)
    pinned_pct = np.minimum(step_sum(T, evs_tok) / (16.0 * 257000.0) * 100.0, p_kv)
    corr_r = float(np.corrcoef(d_cwait, pinned_reqs)[0, 1])

    # Slice 160-second showcase window: t in [250, 410]s
    t_lo, t_hi = 250.0, 410.0
    m = (rel_t >= t_lo) & (rel_t <= t_hi)
    xs = rel_t[m]

    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 10.0,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.4,
            "axes.linewidth": 1.05,
            "axes.edgecolor": "#000000",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6.2, 4.15), dpi=300, sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0]}
    )

    # Highlight stall episode window t = [302, 340]s where P_run collapses to 0
    for ax in (ax1, ax2):
        ax.axvspan(302, 340, color="#fde8e8", alpha=0.55, zorder=0)
        ax.grid(axis="y", color="#e0e0e0", linestyle="--", linewidth=0.65, zorder=1)
        ax.set_axisbelow(True)

    # --- Top Panel: KV Cache Occupancy (%) ---
    ax1.fill_between(xs, 0, pinned_pct[m], color="#d9534f", alpha=0.45, label="P KV: Backpressure-Pinned", zorder=2)
    ax1.fill_between(xs, pinned_pct[m], p_kv[m], color="#7a9ec2", alpha=0.45, label="P KV: Active Prefill", zorder=2)
    ax1.plot(xs, p_kv[m], color="#111111", lw=1.2, label="P KV Mean (total)", zorder=4)
    ax1.plot(xs, d_kv[m], color="#ff7f0e", lw=1.45, ls="--", label="D KV Mean (16 DP ranks)", zorder=5)
    ax1.axhline(58.0, color="#8c4400", lw=0.95, ls=":", zorder=3)
    ax1.text(252.0, 59.5, "1-slot DP8 ceiling (~58% = 149K / 257K)", fontsize=7.8,
             color="#8c4400", style="italic", va="bottom", ha="left", zorder=6)

    # Peak pinned annotation at t=326s placed cleanly in upper-right open whitespace
    j_pk = int(np.argmax(pinned_pct[m]))
    ax1.annotate(
        f"t={xs[j_pk]:.0f}s: {pinned_pct[m][j_pk]:.0f}%/{p_kv[m][j_pk]:.0f}% (92% pinned)",
        xy=(xs[j_pk], pinned_pct[m][j_pk]),
        xytext=(369, 68.0),
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#a81d1d",
        arrowprops=dict(arrowstyle="->", color="#a81d1d", lw=0.95, connectionstyle="arc3,rad=-0.12", shrinkB=2),
        bbox=dict(facecolor="white", edgecolor="#d9534f", lw=0.65, pad=1.3, alpha=0.96),
        zorder=7,
    )

    ax1.set_ylim(0, 78)
    ax1.set_yticks([0, 20, 40, 60])
    ax1.set_ylabel("KV Usage (%)", labelpad=4)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.50, 1.24), ncol=2, frameon=False,
               fontsize=8.2, columnspacing=1.4, handlelength=1.8, handletextpad=0.5)

    # --- Bottom Panel: Backpressure & Compute Stall ---
    ax2.plot(xs, d_cwait[m], color="#ff7f0e", lw=1.45, label="D Capacity Wait (root cause)", zorder=4)
    ax2.plot(xs, pinned_reqs[m], color="#c82829", lw=1.45, ls="--",
             label=f"Pinned Reqs on P (r = +{corr_r:.2f} with D wait)", zorder=5)
    ax2.step(xs, p_run[m], where="post", color="#1f77b4", lw=1.35, label="Active Prefill Reqs (P_run)", zorder=4)

    ax2.annotate(
        "Prefill stalled (P_run = 0)\nwhile 5–11 reqs pinned on P",
        xy=(315, 0.15),
        xytext=(377, 11.4),
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1f4e79",
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.95, connectionstyle="arc3,rad=0.14"),
        bbox=dict(facecolor="white", edgecolor="#1f77b4", lw=0.65, pad=1.3, alpha=0.96),
        zorder=7,
    )

    ax2.set_xlim(t_lo, t_hi)
    ax2.set_xticks([250, 275, 300, 325, 350, 375, 400])
    ax2.set_ylim(-0.7, 13.8)
    ax2.set_yticks([0, 3, 6, 9, 12])
    ax2.set_ylabel("Requests", labelpad=4)
    ax2.set_xlabel("Profiling Time (s) — vLLM (DP8×EP8), GLM-5.1 (149K), P40", labelpad=3)
    ax2.legend(loc="upper left", ncol=1, frameon=True, facecolor="white", edgecolor="#cccccc",
               framealpha=0.95, fontsize=7.4, handlelength=1.8, borderpad=0.3, labelspacing=0.22)

    fig.subplots_adjust(left=0.11, right=0.985, top=0.88, bottom=0.12, hspace=0.12)

    png_path = OUT_DIR / "fig_paper_motiv_dp8_backpressure_trace.png"
    pdf_path = OUT_DIR / "fig_paper_motiv_dp8_backpressure_trace.pdf"
    plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {png_path} (full-window corr={corr_r:.3f})")
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
