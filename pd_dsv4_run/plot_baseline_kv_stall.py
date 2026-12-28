#!/usr/bin/env python3
"""Plot 8-Lender aggregate + 4 per-rank KV utilization vs. Prefill Running timeline."""
import json
import re
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

RUN_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/leash_3p2d_mistral4_512k_20261206")
FIG_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/figures_leash_3p2d")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_run(tag: str, title_prefix: str, out_name: str) -> Path:
    base = RUN_ROOT / tag
    out_png = FIG_DIR / out_name

    # Detect Profiling start time from client.log
    w_ts = p_ts = None
    for ln in (base / "client.log").read_text(errors="ignore").splitlines():
        m = re.match(r"^(\d\d):(\d\d):(\d\d)\.(\d+)", ln)
        if not m:
            continue
        sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0
        if w_ts is None and "Phase warmup (warmup) started" in ln:
            w_ts = sec
        if p_ts is None and "Phase profiling (profiling) started" in ln:
            p_ts = sec
    prof_t = (p_ts - w_ts) % 86400

    snaps = [json.loads(l) for l in (base / "metrics_timeline.jsonl").open() if l.strip()]
    prof = [s for s in snaps if prof_t <= s["t"] <= prof_t + 620]
    ts = [s["t"] - prof_t for s in prof]

    ranks = [(g, r) for g in ("g1", "g2") for r in range(4)]
    kv_by_r, run_by_r, wait_by_r = {}, {}, {}
    for g, r in ranks:
        key = f"{g}_dp{r}"
        kv_by_r[key] = [100.0 * s["p_metrics"][g][r].get("vllm:kv_cache_usage_perc", 0.0) for s in prof]
        run_by_r[key] = [s["p_metrics"][g][r].get("vllm:num_requests_running", 0.0) for s in prof]
        wait_by_r[key] = [s["p_metrics"][g][r].get("vllm:num_requests_waiting", 0.0) for s in prof]

    mean_kv = [sum(kv_by_r[f"{g}_dp{r}"][i] for g, r in ranks) / 8.0 for i in range(len(ts))]
    tot_run = [sum(run_by_r[f"{g}_dp{r}"][i] for g, r in ranks) for i in range(len(ts))]
    stalled_ranks = [
        sum(
            1
            for g, r in ranks
            if run_by_r[f"{g}_dp{r}"][i] == 0
            and wait_by_r[f"{g}_dp{r}"][i] > 0
            and kv_by_r[f"{g}_dp{r}"][i] >= 50.0
        )
        for i in range(len(ts))
    ]
    stalled_hi_ranks = [
        sum(
            1
            for g, r in ranks
            if run_by_r[f"{g}_dp{r}"][i] == 0
            and wait_by_r[f"{g}_dp{r}"][i] > 0
            and kv_by_r[f"{g}_dp{r}"][i] >= 70.0
        )
        for i in range(len(ts))
    ]

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig = plt.figure(figsize=(14, 9.5), dpi=180)
    gs = gridspec.GridSpec(3, 2, height_ratios=[1.15, 1.0, 1.0], hspace=0.40, wspace=0.26)

    c_kv = "#D62728"
    c_run = "#1F77B4"
    c_stall = "#FFCDD2"

    # Top panel: 8-Lender Aggregate
    ax0 = fig.add_subplot(gs[0, :])
    ax0_r = ax0.twinx()
    l1, = ax0.plot(ts, mean_kv, color=c_kv, lw=2.2, label="Mean Lender KV Cache Utilization (%)")
    l2, = ax0_r.step(ts, tot_run, where="post", color=c_run, lw=2.0, label="Total Prefill Running Requests (8 Lender Ranks)")
    ax0.axhline(65.0, color=c_kv, ls=":", lw=1.0, alpha=0.5)
    ax0.set_ylim(0, 108)
    ax0_r.set_ylim(-0.3, max(10.5, max(tot_run) + 1.5))
    ax0.set_xlim(0, 600)
    ax0.set_xlabel("Profiling Timeline (s)")
    ax0.set_ylabel("KV Cache Utilization (%)", color=c_kv, fontweight="bold")
    ax0_r.set_ylabel("Prefill Running Reqs (Total)", color=c_run, fontweight="bold")
    ax0.tick_params(axis="y", colors=c_kv)
    ax0_r.tick_params(axis="y", colors=c_run)
    ax0_r.grid(False)
    ax0.set_title(
        f"{title_prefix} — 8-Lender Aggregate: KV Utilization vs. Active Prefill Requests",
        fontweight="bold", pad=8,
    )
    avg_st = sum(stalled_ranks) / len(stalled_ranks)
    avg_hi = sum(stalled_hi_ranks) / len(stalled_hi_ranks)
    ax0.text(
        0.01, 0.91,
        f"Hard stalls (Run=0, Wait>0): KV≥50% avg {avg_st:.2f}/8 ({100*avg_st/8:.1f}%) | KV≥70% avg {avg_hi:.2f}/8 ({100*avg_hi/8:.1f}%) | peak {max(stalled_ranks)}/8",
        transform=ax0.transAxes, fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF3E0", edgecolor="#FB8C00", alpha=0.92),
    )
    ax0.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="upper right", framealpha=0.92, fontsize=9)

    # Bottom 2x2: same 4 ranks for 1-to-1 visual comparison with Baseline!
    sel = ["g2_dp3", "g1_dp2", "g2_dp1", "g1_dp1"]
    for idx, rk in enumerate(sel):
        row = 1 + idx // 2
        col = idx % 2
        ax = fig.add_subplot(gs[row, col])
        axr = ax.twinx()
        kvs = kv_by_r[rk]
        runs = run_by_r[rk]
        waits = wait_by_r[rk]

        in_span = False
        span_start = 0.0
        stall_cnt = 0
        streak = 0
        max_streak = 0
        for i in range(len(ts)):
            st = (runs[i] == 0 and waits[i] > 0 and kvs[i] >= 50.0)
            if st:
                stall_cnt += 1
                streak += 1
                max_streak = max(max_streak, streak)
            else:
                streak = 0
            if st and not in_span:
                in_span = True
                span_start = ts[i] - 5.0
            elif not st and in_span:
                in_span = False
                ax.axvspan(max(0, span_start), ts[i] - 5.0, color=c_stall, alpha=0.65, zorder=0)
        if in_span:
            ax.axvspan(max(0, span_start), ts[-1], color=c_stall, alpha=0.65, zorder=0)

        p1, = ax.plot(ts, kvs, color=c_kv, lw=1.9, label="KV Util (%)")
        p2, = axr.step(ts, runs, where="post", color=c_run, lw=1.8, label="Prefill Running")
        ax.set_ylim(0, 108)
        axr.set_ylim(-0.15, max(2.5, max(runs) + 0.6))
        axr.set_yticks([0, 1, 2])
        ax.set_xlim(0, 600)
        ax.set_xlabel("Profiling Timeline (s)")
        ax.set_ylabel("KV Util (%)", color=c_kv)
        axr.set_ylabel("Running Reqs", color=c_run)
        ax.tick_params(axis="y", colors=c_kv)
        axr.tick_params(axis="y", colors=c_run)
        axr.grid(False)
        pct_stall = 100.0 * stall_cnt / len(ts)
        ax.set_title(
            f"Lender Rank {rk} (Longest Stall ~{max_streak*10}s)  [Stall: {pct_stall:.0f}% of time]",
            fontsize=10, fontweight="bold",
        )
        if idx == 0:
            sp_patch = Patch(facecolor=c_stall, alpha=0.75, label="KV Hard Stall (Run=0, Wait>0)")
            ax.legend(
                [p1, p2, sp_patch],
                ["KV Util (%)", "Prefill Running", "KV Hard Stall (Run=0, Wait>0)"],
                loc="upper right", fontsize=8, framealpha=0.92,
            )

    fig.suptitle(
        f"{title_prefix}: Lender KV Utilization vs. Prefill Running Requests",
        fontsize=13, fontweight="bold", y=0.985,
    )
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED: {out_png}")
    return out_png


if __name__ == "__main__":
    plot_run(
        "ab_p32_atlive_cap85",
        "Adaptive LEASH (at_live, cap=0.85, θ=20, P=32)",
        "fig_leash_atlive_p32_kv_stall_timeline.png",
    )
    plot_run(
        "ab_p32_leash_ftlive_v2",
        "Fixed-Threshold LEASH (ft_live, θ=30, P=32)",
        "fig_leash_ftlive_p32_kv_stall_timeline.png",
    )
