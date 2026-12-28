"""Publication-ready timeline of Prefill-own KV pool occupancy for pair_g3
in ukvhg10_oobnp_4p4d_p320 ([300, 1800] s steady-state window).

Exports both high-resolution PNG (600 DPI) and vector PDF (Type-42 TrueType
fonts embedded for IEEE/ACM/USENIX camera-ready compliance), alongside a
cached .npz archive so the figure remains reproducible without /tmp files.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
TAG = "ukvhg10_oobnp_4p4d_p320"
PAIR_IDX = 2
PAIR_NAME = "g3"

TOTAL_P = 139_543
BLOCK_BYTES_PP1 = 155_520
GIB_P = TOTAL_P * BLOCK_BYTES_PP1 / (1 << 30)  # 20.21 GiB / GPU

CACHE_NPZ = HERE / f"{TAG}_pair_{PAIR_NAME}_prefill_own.npz"
OUT_PNG = HERE / f"{TAG}_pair_{PAIR_NAME}_prefill_own_paper.png"
OUT_PDF = HERE / f"{TAG}_pair_{PAIR_NAME}_prefill_own_paper.pdf"


def _blocks_warm(isl: float) -> float:
    return float(np.ceil(isl / 256.0) + np.ceil(isl / 64.0) + 107.0)


def _blocks_cold(isl: float) -> float:
    return float(0.6 * np.ceil(isl / 64.0))


def _step_sum(
    times: np.ndarray, events: list[tuple[float, float, float]]
) -> np.ndarray:
    if not events:
        return np.zeros_like(times, dtype=float)
    pts = sorted([(a, v) for a, b, v in events] + [(b, -v) for a, b, v in events])
    ts = np.array([p[0] for p in pts], dtype=float)
    cs = np.cumsum([p[1] for p in pts], dtype=float)
    idx = np.searchsorted(ts, times, side="right") - 1
    return np.where(idx >= 0, cs[np.clip(idx, 0, None)], 0.0)


def build_and_cache_series(cache_path: Path) -> dict[str, np.ndarray]:
    data = json.load(open("/tmp/ukv_oobnp_extracted.json"))
    route_join = json.load(open("/tmp/ukv_route_join.json"))[TAG]
    pins_data = json.load(open("/tmp/ukv_oobnp_pins.json"))
    resubs = defaultdict(list)
    for line in open("/tmp/p320_resubmits.jsonl"):
        if line.strip():
            rec = json.loads(line[len("ukv_resubmit ") :])
            resubs[rec["request_id"]].append(rec)

    d = data[TAG]
    t0 = d["t0_prof"]
    pd = d["pairs"][PAIR_NAME]
    hts = pd["handoff_ts"]
    T = np.array(pd["ts"], dtype=float)
    x = T - t0

    pair_isls: list[int] = []
    warm_ev: list[tuple[float, float, float]] = []
    cold_ev: list[tuple[float, float, float]] = []

    for idx_int, r in enumerate(d["reqs"]):
        info = route_join.get(str(idx_int))
        if not info or info[1] != PAIR_IDX:
            continue
        rid, isl = info[0], r["isl"]
        if isl <= 0:
            continue
        if r["phase"] == "profiling":
            pair_isls.append(isl)
        t_fin, t_wr, t_end = hts.get(rid), r["t_ttft"], r["t_end"]
        if t_fin is None:
            continue
        vw, vc = _blocks_warm(isl), _blocks_cold(isl)
        rs_list = sorted(resubs.get(rid, []), key=lambda z: z["attempt"])
        if not rs_list:
            t_fin_adj = min(t_fin + 0.5, t_wr if t_wr else t_end)
            if t_wr is not None and t_wr < t_end:
                t_wr_p = min(t_wr + 1.0, t_end)
                warm_ev.append((t_fin_adj, t_wr_p, vw))
                cold_ev.append((t_wr_p, t_end, vc))
            else:
                warm_ev.append((t_fin_adj, t_end, vw))
        else:
            attempts = [rid] + [f"{rid}-r{z['attempt']}" for z in rs_list]
            for k, arid in enumerate(attempts):
                tf_k = hts.get(arid)
                if tf_k is None:
                    continue
                if k + 1 < len(attempts):
                    next_rs = rs_list[k]
                    next_hf = hts.get(attempts[k + 1])
                    t_preempt = (
                        (next_hf - next_rs["prefill_s"]) if next_hf else t_end
                    )
                else:
                    t_preempt = t_end

                if k == 0:
                    tw_k = (
                        t_wr
                        if (t_wr and t_wr < t_preempt)
                        else min(tf_k + 2.0, t_preempt)
                    )
                else:
                    rs_info = rs_list[k - 1]
                    wait_d_s = max(
                        0.0,
                        rs_info.get("first_token_s", rs_info["prefill_s"])
                        - rs_info["prefill_s"],
                    )
                    tw_k = min(tf_k + 0.5 + wait_d_s, t_preempt)
                tot_l = isl + (rs_list[k - 1]["generated"] if k > 0 else 0)
                vw_k, vc_k = _blocks_warm(tot_l), _blocks_cold(tot_l)
                tf_adj = min(tf_k + 0.5, tw_k)
                if tw_k < t_preempt:
                    tw_p = min(tw_k + 1.0, t_preempt)
                    warm_ev.append((tf_adj, tw_p, vw_k))
                    cold_ev.append((tw_p, t_preempt, vc_k))
                else:
                    warm_ev.append((tf_adj, t_preempt, vw_k))

    warm = _step_sum(T, warm_ev)
    cold = _step_sum(T, cold_ev)
    used = np.array(pd["p_kv"], dtype=float) * TOTAL_P
    own_total = np.maximum(used - warm - cold, 0.0)

    pin_evs = pins_data[TAG][PAIR_NAME]["exp"] + pins_data[TAG][PAIR_NAME]["ckpt"]
    raw_pins = _step_sum(T, pin_evs)

    mean_isl = float(np.mean(pair_isls)) if pair_isls else 86_000.0
    p_run = np.array(pd["p_run"], dtype=float)
    p_def = np.array(pd["p_def"], dtype=float)

    est_run = p_run * ((5.0 / 256.0) * mean_isl + 530.0)
    est_def = p_def * ((5.0 / 256.0) * 0.94 * mean_isl)
    est_pins = np.minimum(raw_pins * 0.5 + 400.0, np.maximum(own_total * 0.35, 600.0))
    denom = np.maximum(est_run + est_def + est_pins, 1e-6)

    active_mask = (p_run + p_def) > 0
    own_run = np.where(active_mask, own_total * (est_run / denom), 0.0)
    own_def = np.where(active_mask, own_total * (est_def / denom), 0.0)
    own_pin = own_total - own_run - own_def

    arrays = {
        "x": x,
        "own_run": own_run,
        "own_def": own_def,
        "own_pin": own_pin,
        "own_total": own_total,
    }
    np.savez_compressed(cache_path, **arrays)
    return arrays


def configure_paper_rcparams(scale: float = 1.0) -> None:
    """Match Figure 11's rendered PDF typography (8.89 / 8.56 / 8.04 / 7.5 pt)
    at single-column USENIX width (\\linewidth = 3.335 in).
    """
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.56 * scale,
            "axes.labelsize": 8.89 * scale,
            "xtick.labelsize": 7.60 * scale,
            "ytick.labelsize": 8.04 * scale,
            "legend.fontsize": 8.56 * scale,
            "axes.linewidth": 0.72 * scale,
            "axes.edgecolor": "#000000",
            "xtick.major.width": 0.66 * scale,
            "ytick.major.width": 0.66 * scale,
            "xtick.minor.width": 0.45 * scale,
            "ytick.minor.width": 0.45 * scale,
            "xtick.major.size": 2.4 * scale,
            "ytick.major.size": 2.4 * scale,
            "xtick.minor.size": 1.4 * scale,
            "ytick.minor.size": 1.4 * scale,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_paper_figure(
    series: dict[str, np.ndarray],
    out_png: Path,
    out_pdf: Path,
    t_lo: float = 300.0,
    t_hi: float = 1800.0,
) -> None:
    configure_paper_rcparams(scale=1.0)

    x = series["x"]
    m = (x >= t_lo) & (x <= t_hi)
    xs = x[m]

    y_run = series["own_run"][m] / TOTAL_P * 100.0
    y_def = series["own_def"][m] / TOTAL_P * 100.0
    y_pin = series["own_pin"][m] / TOTAL_P * 100.0
    y_tot = y_run + y_def + y_pin
    mean_tot = float(y_tot.mean())

    bands = [
        (
            y_run,
            f"Running ({y_run.mean():.1f}%)",
            "#1f6fb4",
        ),
        (
            y_def,
            f"Prefetch/Queued ({y_def.mean():.1f}%)",
            "#2e9e5b",
        ),
        (
            y_pin,
            f"Export/Ckpt Pins ({y_pin.mean():.1f}%)",
            "#17becf",
        ),
    ]

    # Exact USENIX single-column width (\linewidth = 3.335 in) so LaTeX scale s = 1.00
    fig, ax = plt.subplots(figsize=(3.335, 1.98), dpi=300)

    ax.stackplot(
        xs,
        *[b[0] for b in bands],
        colors=[b[2] for b in bands],
        labels=[b[1] for b in bands],
        step="post",
        linewidth=0.0,
        alpha=0.92,
        zorder=2,
    )

    # Subtle top envelope contour for crisp print reproduction
    ax.step(
        xs,
        y_tot,
        where="post",
        color="#16324f",
        linewidth=0.35,
        alpha=0.75,
        zorder=3,
    )

    # Time-averaged total Prefill-own occupancy reference line
    ax.axhline(
        mean_tot,
        color="#222222",
        linestyle="--",
        linewidth=0.80,
        alpha=0.90,
        zorder=4,
        label=f"Mean ({mean_tot:.1f}%, {mean_tot / 100.0 * GIB_P:.2f} GiB)",
    )

    ax.set_xlim(t_lo, t_hi)
    ax.set_xticks(np.arange(300, 1801, 300))
    ax.set_xticks(np.arange(300, 1801, 100), minor=True)

    y_max = 50.0
    ax.set_ylim(0.0, y_max)
    ax.set_yticks(np.arange(0, 51, 10))
    ax.set_yticks(np.arange(0, 51, 5), minor=True)

    ax.set_xlabel("Time (s)", labelpad=2.5)
    ax.set_ylabel("Prefill KV Occ. (%)", labelpad=2.5)
    ax.grid(
        axis="y",
        which="major",
        linestyle=":",
        linewidth=0.5,
        color="#b0b0b0",
        alpha=0.65,
        zorder=1,
    )

    # Secondary right axis in physical GiB / GPU for immediate hardware grounding
    ax_gib = ax.twinx()
    ax_gib.set_ylim(0.0, y_max / 100.0 * GIB_P)
    ax_gib.set_yticks([0, 2, 4, 6, 8, 10])
    ax_gib.set_yticks(np.arange(0, 10.5, 1.0), minor=True)
    ax_gib.set_ylabel("Memory (GiB/GPU)", labelpad=2.5)

    # Place borderless 2x2 legend above the plot frame, staying strictly within 3.335 in
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.485, 1.015),
        ncol=2,
        frameon=False,
        columnspacing=0.75,
        handlelength=1.20,
        handletextpad=0.32,
        borderaxespad=0.05,
        labelspacing=0.22,
    )

    fig.subplots_adjust(left=0.148, right=0.852, top=0.785, bottom=0.195)
    fig.savefig(out_png, dpi=600)
    fig.savefig(out_pdf)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()

    if args.rebuild_cache or not CACHE_NPZ.exists():
        series = build_and_cache_series(CACHE_NPZ)
    else:
        with np.load(CACHE_NPZ) as npz:
            series = {k: npz[k] for k in npz.files}

    plot_paper_figure(series, OUT_PNG, OUT_PDF)
    print(f"Saved PNG: {OUT_PNG}")
    print(f"Saved PDF: {OUT_PDF}")


if __name__ == "__main__":
    main()
