#!/usr/bin/env python3
"""Plot P/D KV-pool composition timelines from extract_kv_timeline.py JSON.

Generates three figures per run tag:
  1. <tag>_p_pool_split_timeline.png       (2x2 grid: P pairs + request counts)
  2. <tag>_d_pool_split_timeline.png       (2x2 grid: D pairs)
  3. <tag>_pair_<rep>_pd_both_timeline.png (P + D + request counts stacked)
and writes pool_split_summary.json.

Key conventions (see GUIDE_ukv_pd_kv_timeline.md):
  * P pool:
      warm = ceil(isl / 64) during [t_handoff, min(t_ttft + 1.0, t_end))
      cold = cold_frac * ceil(isl / 64) during [min(t_ttft + 1.0, t_end), t_end)
             where cold_frac = 0.95 for C4A_PERMUTE=0, 0.60 for C4A_PERMUTE=1
      own  = used - warm - cold  (genuinely measured residual; NOT split by heuristic)
  * D pool:
      d_base = ceil(isl / 256) + 0.4 * ceil(isl / 64) + 107  (0.4*CSA + C128A + window tail)
      d_def  = d_def_reqs * (0.6 * ceil(isl / 64))
      d_res  = max(d_used - d_base - d_def, 0)
  * Freeze detection:
      Detects crashed consumers whose /metrics froze mid-window and cuts the
      plotted/summarized window at the earliest freeze across pairs.

Usage:
  python3 plot_kv_timeline.py --json /tmp/ukv_hg13_cg288_v2.json --permute 0
  python3 plot_kv_timeline.py --json run_b1.json --permute 1 --a 300 --b 1800
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

_CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if Path(_CJK).exists():
    font_manager.fontManager.addfont(_CJK)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=_CJK).get_name()
plt.rcParams["axes.unicode_minus"] = False

TOTAL_P_DEF = 139_543
TOTAL_D_DEF = 119_890
DEFAULT_OUT = Path(__file__).resolve().parent


def blocks_warm(isl: float, layout: str = "dsv4") -> float:
    if layout == "glm51_p16":
        return float(np.ceil(isl / 64.0) + np.ceil(isl / 16.0))
    return float(np.ceil(isl / 64.0))


def blocks_cold(isl: float, cold_frac: float, layout: str = "dsv4") -> float:
    if layout == "glm51_p16":
        return cold_frac * float(np.ceil(isl / 16.0))
    return cold_frac * float(np.ceil(isl / 64.0))


def d_base(isl: float, layout: str = "dsv4") -> float:
    if layout == "glm51_p16":
        return float(np.ceil(isl / 64.0) + 0.4 * np.ceil(isl / 16.0))
    return float(np.ceil(isl / 256.0) + 0.4 * np.ceil(isl / 64.0) + 107.0)


def d_def_blocks(isl: float, layout: str = "dsv4") -> float:
    if layout == "glm51_p16":
        return float(np.ceil(isl / 64.0) + 0.4 * np.ceil(isl / 16.0))
    return float(0.6 * np.ceil(isl / 64.0))


def step_sum(times: np.ndarray, events: list[tuple[float, float, float]]) -> np.ndarray:
    if not events:
        return np.zeros_like(times, float)
    pts = sorted([(a, v) for a, b, v in events] + [(b, -v) for a, b, v in events])
    ts = np.array([p[0] for p in pts])
    cs = np.cumsum([p[1] for p in pts])
    idx = np.searchsorted(ts, times, side="right") - 1
    return np.where(idx >= 0, cs[np.clip(idx, 0, None)], 0.0)


def freeze_at(
    x: np.ndarray,
    gauges: tuple[np.ndarray, ...],
    a: float = 300.0,
    min_gap: float = 120.0,
    min_value: float = 5.0,
) -> float | None:
    if x.size < 10:
        return None
    still = np.ones(x.size - 1, dtype=bool)
    for g in gauges:
        still &= np.abs(np.diff(np.asarray(g, float))) < 1e-9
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


def load_runs(paths: list[str]) -> dict:
    runs: dict = {}
    for p in paths:
        runs.update(json.load(open(p)))
    return runs


def build_pair(
    d_run: dict,
    t0: float,
    pname: str,
    p_idx: int,
    cold_frac: float,
    layout: str = "dsv4",
) -> dict:
    pd = d_run["pairs"][pname]
    info = pd["info"]
    total_p = min((nb for _, nb in info["p_blocks"]), default=TOTAL_P_DEF)
    total_d = min((nb for _, nb in info["d_blocks"]), default=TOTAL_D_DEF)

    hts = pd["handoff_ts"]
    T = np.array(pd["ts"], float)
    x = T - t0

    warm_ev, cold_ev, req_isls = [], [], []
    for r in d_run["reqs"]:
        if r.get("p_idx") != p_idx:
            continue
        rid, isl = r.get("rid"), r["isl"]
        if not rid or isl <= 0:
            continue
        if r["phase"] == "profiling":
            req_isls.append(isl)
        t_fin = hts.get(rid)
        if t_fin is None:
            continue
        t_wr, t_end = r["t_ttft"], r["t_end"]
        if t_wr is not None and t_wr < t_end:
            t_wp = min(t_wr + 1.0, t_end)
            warm_ev.append((t_fin, t_wp, blocks_warm(isl, layout)))
            cold_ev.append((t_wp, t_end, blocks_cold(isl, cold_frac, layout)))
        else:
            warm_ev.append((t_fin, t_end, blocks_warm(isl, layout)))

    warm = step_sum(T, warm_ev)
    cold = step_sum(T, cold_ev)
    used = np.array(pd["p_kv"], float) * total_p
    own = used - warm - cold
    neg_frac = float(np.mean(own[(x >= 300) & (x < 1800)] < -0.02 * total_p))

    return {
        "x": x,
        "total_p": total_p,
        "total_d": total_d,
        "own": own,
        "warm": warm,
        "cold": cold,
        "used": used,
        "free": total_p - used,
        "p_run": np.array(pd["p_run"], float),
        "p_def": np.array(pd["p_def"], float),
        "p_cap": np.array(pd["p_cap"], float),
        "d_run": np.array(pd["d_run"], float),
        "d_def": np.array(pd["d_def"], float),
        "d_kv": np.array(pd["d_kv"], float) * 100.0,
        "neg_frac": neg_frac,
        "mean_isl": float(np.mean(req_isls)) if req_isls else 83000.0,
        "layout": layout,
        "freeze": freeze_at(
            x,
            (
                np.array(pd["d_run"], float),
                np.array(pd["d_kv"], float),
                np.array(pd["d_def"], float),
            ),
        ),
    }


def p_bands(cold_frac: float, layout: str = "dsv4"):
    if layout == "glm51_p16":
        cold_lbl = f"借出：D 解码中未释放的 MLA 冷页（~{cold_frac:.2f}·MLA_p16）"
    else:
        cold_lbl = f"借出：D 解码中未释放的 C4A 捆绑块（~{cold_frac:.2f}·C4A）"
    return [
        ("own", "P 自己（p_run + p_def + pin；已用 − warm − 借出冷页）", "#3b6fb6"),
        ("warm", "借出：等 D 的 warm release", "#f0a030"),
        ("cold", cold_lbl, "#c8443c"),
        ("free", "空闲", "#e6e6e6"),
    ]


D_KEYS = ("d_base_band", "d_res", "d_def_band", "d_free")
D_COLORS = ("#b03a2e", "#8e44ad", "#16a085", "#e6e6e6")


def d_labels(layout: str = "dsv4"):
    base_lbl = (
        "D 基底（Indexer + 0.4×MLA_p16）"
        if layout == "glm51_p16"
        else "D 基底（0.4×CSA + C128A + 窗口尾）"
    )
    return (
        base_lbl,
        "在跑瞬态 / 草稿 / 写回锁块",
        "交接读取 / 等准入",
        "空闲",
    )


def build_d_bands(s: dict) -> dict:
    td = s["total_d"]
    layout = s.get("layout", "dsv4")
    d_used = s["d_kv"] / 100.0 * td
    out = dict(s)
    out["d_free"] = td - d_used
    isl = s["mean_isl"]
    base = s["d_run"] * d_base(isl, layout)
    defr = s["d_def"] * d_def_blocks(isl, layout)
    raw = base + defr
    scale = np.where(raw > d_used, d_used / np.maximum(raw, 1e-9), 1.0)
    out["d_base_band"] = base * scale
    out["d_def_band"] = defr * scale
    out["d_res"] = np.maximum(d_used - out["d_base_band"] - out["d_def_band"], 0.0)
    return out


def mark_freeze(ax, freeze: float | None, y: float | None = None) -> None:
    if freeze is None:
        return
    ax.axvline(freeze, color="black", lw=1.1, alpha=0.8)
    if y is not None:
        ax.annotate(
            f"D 崩溃后指标冻结 t≈{freeze:.0f}s",
            xy=(freeze, y),
            xytext=(freeze + 10, y),
            fontsize=8.0,
            va="center",
        )


def panel_title(s: dict, pn: str, a: float, b: float) -> str:
    x = s["x"]
    m = (x >= a) & (x < b)
    tp = s["total_p"]
    return (
        f"{pn}（已用 {100 * (1 - s['free'][m].mean() / tp):.1f}% = "
        f"自己 {100 * s['own'][m].mean() / tp:.1f}% + "
        f"warm {100 * s['warm'][m].mean() / tp:.1f}% + "
        f"冷页 {100 * s['cold'][m].mean() / tp:.1f}% | "
        f"p_run {s['p_run'][m].mean():.1f} / p_def {s['p_def'][m].mean():.1f} / "
        f"等块 {s['p_cap'][m].mean():.0f} | D {s['d_kv'][m].mean():.0f}%）"
    )


def plot_p_grid(ps: dict, tag: str, a: float, b: float, out_path: Path, bands) -> None:
    pnames = list(ps)
    fig, axes = plt.subplots(2, 2, figsize=(17.5, 10.2), sharex=True, sharey=True)
    flat = list(np.atleast_1d(axes).flat)
    for ax, pn in zip(flat, pnames):
        s = ps[pn]
        tp = s["total_p"]
        m = (s["x"] >= a) & (s["x"] <= b)
        xs = s["x"][m]
        ax.stackplot(
            xs,
            *[np.maximum(s[k][m], 0) / tp * 100 for k, _, _ in bands],
            colors=[c for _, _, c in bands],
            labels=[lbl for _, lbl, _ in bands],
            step="post",
            linewidth=0,
        )
        mark_freeze(ax, s["freeze"], 102.5)
        ax.set_title(panel_title(s, pn, a, b), fontsize=10.2)
        ax.set_xlim(a, b)
        ax.set_ylim(0, 106)
        ax.grid(axis="y", alpha=0.3)

    if len(pnames) < 4:
        ax = flat[3]
        ref = ps[pnames[0]]
        xg = ref["x"]
        m = (xg >= a) & (xg <= b)
        xs = xg[m]
        for pn in pnames:
            s = ps[pn]
            ax.plot(xs, np.interp(xs, s["x"], s["p_run"]), lw=1.0, label=f"{pn} p_run")
        ax.plot(xs, ref["p_def"][m], lw=1.0, ls="--", color="#2e9e5b", label=f"p_def（{pnames[0]}）")
        ax.plot(xs, ref["p_cap"][m], lw=1.0, ls=":", color="#888888", label=f"等块 p_cap（{pnames[0]}）")
        mark_freeze(ax, ref["freeze"], float(np.nanmax(ref["p_cap"][m])) * 0.9)
        ax.set_title("同一窗口的请求数", fontsize=10.2)
        ax.set_xlim(a, b)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, ncol=2)

    flat[0].set_ylabel("P 池占比（%）")
    flat[2].set_ylabel("P 池占比（%）")
    flat[2].set_xlabel("profiling 开始后的秒数")
    flat[3].set_xlabel("profiling 开始后的秒数")
    flat[0].legend(loc="lower left", fontsize=8.2, ncol=2, framealpha=0.92)
    fig.suptitle(f"{tag}：各 P 节点 KV 池构成（[{a:.0f}, {b:.0f}) s）", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=135)
    plt.close(fig)


def plot_d_grid(ps: dict, tag: str, a: float, b: float, out_path: Path) -> None:
    pnames = list(ps)
    fig, axes = plt.subplots(2, 2, figsize=(17.5, 10), sharex=True, sharey=True)
    flat = list(np.atleast_1d(axes).flat)
    for ax, pn in zip(flat, pnames):
        s = build_d_bands(ps[pn])
        td = s["total_d"]
        m = (s["x"] >= a) & (s["x"] <= b)
        xs = s["x"][m]
        ax.stackplot(
            xs,
            *[np.maximum(s[k][m], 0) / td * 100 for k in D_KEYS],
            colors=D_COLORS,
            labels=d_labels(s.get("layout", "dsv4")),
            step="post",
            linewidth=0,
        )
        mark_freeze(ax, s["freeze"], 102.5)
        ax.set_title(
            f"{pn}（D 已用 {100 * (1 - s['d_free'][m].mean() / td):.1f}% | d_run {s['d_run'][m].mean():.1f}）",
            fontsize=10.3,
        )
        ax.set_xlim(a, b)
        ax.set_ylim(0, 106)
        ax.grid(axis="y", alpha=0.3)
    if len(pnames) < 4:
        flat[3].axis("off")
    flat[0].set_ylabel("D 池占比（%）")
    flat[2].set_ylabel("D 池占比（%）")
    flat[2].set_xlabel("profiling 开始后的秒数")
    flat[3].set_xlabel("profiling 开始后的秒数")
    flat[0].legend(loc="upper left", fontsize=8.0, ncol=2, framealpha=0.92)
    fig.suptitle(f"{tag}：各 D 节点 KV 池构成（[{a:.0f}, {b:.0f}) s）", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=135)
    plt.close(fig)


def plot_pd_pair(s: dict, tag: str, pn: str, a: float, b: float, out_path: Path, bands) -> None:
    tp, td = s["total_p"], s["total_d"]
    x = s["x"]
    m = (x >= a) & (x <= b)
    xs = x[m]
    sd = build_d_bands(s)
    fig, (axp, axd, axn) = plt.subplots(
        3, 1, figsize=(16, 11.5), sharex=True, gridspec_kw={"height_ratios": [2.4, 2.4, 1.2]}
    )
    axp.stackplot(
        xs,
        *[np.maximum(s[k][m], 0) / tp * 100 for k, _, _ in bands],
        colors=[c for _, _, c in bands],
        labels=[lbl for _, lbl, _ in bands],
        step="post",
        linewidth=0,
    )
    mark_freeze(axp, s["freeze"], 102.5)
    axp.set_ylim(0, 106)
    axp.set_ylabel("P 池占比（%）")
    axp.set_title(
        f"{tag} · {pn}：P 池与 D 池对照（[{a:.0f}, {b:.0f}) s | P {tp:,} 块 | D {td:,} 块）",
        fontsize=12.5,
    )
    axp.grid(axis="y", alpha=0.3)
    axp.legend(loc="lower left", fontsize=8.5, ncol=2, framealpha=0.92)

    axd.stackplot(
        xs,
        *[np.maximum(sd[k][m], 0) / td * 100 for k in D_KEYS],
        colors=D_COLORS,
        labels=d_labels(s.get("layout", "dsv4")),
        step="post",
        linewidth=0,
    )
    mark_freeze(axd, s["freeze"], 102.5)
    axd.set_ylim(0, 106)
    axd.set_ylabel("D 池占比（%）")
    axd.grid(axis="y", alpha=0.3)
    axd.legend(loc="upper left", fontsize=8.5, ncol=2, framealpha=0.92)

    axn.step(xs, s["d_run"][m], where="post", color="#b03a2e", lw=1.25, label="D 在跑 d_run")
    axn.step(xs, s["d_def"][m], where="post", color="#16a085", lw=1.1, label="D 交接 d_def")
    axn.step(xs, s["p_def"][m], where="post", color="#2e9e5b", lw=1.0, alpha=0.85, label="P 预取待算 p_def")
    axn.step(xs, s["p_run"][m], where="post", color="#1f6fb4", lw=1.0, alpha=0.85, label="P 计算中 p_run")
    mark_freeze(axn, s["freeze"], float(np.nanmax(s["d_run"][m])) * 0.95)
    axn.set_xlim(a, b)
    axn.set_ylabel("请求数")
    axn.set_xlabel("profiling 开始后的秒数")
    axn.grid(axis="y", alpha=0.3)
    axn.legend(loc="upper left", fontsize=8.5, ncol=4, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=135)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", nargs="+", required=True, help="Input JSON(s) from extract_kv_timeline.py")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output directory")
    ap.add_argument("--a", type=float, default=300.0, help="Window start (s after profiling start)")
    ap.add_argument("--b", type=float, default=1800.0, help="Window end (s after profiling start)")
    ap.add_argument(
        "--permute",
        type=int,
        choices=(0, 1),
        default=0,
        help="UNIFIED_KV_PRODUCER_C4A_PERMUTE (0 -> cold=0.95*C4A, 1 -> cold=0.60*C4A)",
    )
    ap.add_argument("--cold-frac", type=float, default=None, help="Override cold fraction directly")
    ap.add_argument("--rep-pair", default=None, help="Representative pair name for combined P+D plot")
    ap.add_argument(
        "--model-layout",
        choices=("dsv4", "glm51_p16"),
        default="dsv4",
        help="KV packed block accounting layout (dsv4: block=64; glm51_p16: indexer=64 + MLA page=16)",
    )
    args = ap.parse_args()

    cold_frac = args.cold_frac if args.cold_frac is not None else (0.60 if args.permute else 0.95)
    bands = p_bands(cold_frac, args.model_layout)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.json)

    summary = {}
    for tag, d in runs.items():
        t0 = d["t0_prof"]
        pnames = list(d["pairs"].keys())
        ps = {pn: build_pair(d, t0, pn, i, cold_frac, args.model_layout) for i, pn in enumerate(pnames)}

        freezes = [s["freeze"] for s in ps.values() if s["freeze"] is not None]
        b_plot = min([args.b] + freezes)

        plot_p_grid(ps, tag, args.a, b_plot, out / f"{tag}_p_pool_split_timeline.png", bands)
        plot_d_grid(ps, tag, args.a, b_plot, out / f"{tag}_d_pool_split_timeline.png")
        rep = args.rep_pair or ("g2" if tag == "ukvhg11_fs_4p4d_p320" else pnames[0])
        if rep in ps:
            plot_pd_pair(
                ps[rep],
                tag,
                f"pair_{rep}",
                args.a,
                b_plot,
                out / f"{tag}_pair_{rep}_pd_both_timeline.png",
                bands,
            )

        summary[tag] = {}
        for pn, s in ps.items():
            x = s["x"]
            m = (x >= args.a) & (x < b_plot)
            tp = s["total_p"]
            summary[tag][pn] = {
                "window": [args.a, round(b_plot, 1)],
                "cold_frac": cold_frac,
                "freeze_s": None if s["freeze"] is None else round(s["freeze"], 1),
                "used_pct": round(100 * (1 - s["free"][m].mean() / tp), 1),
                "own_pct": round(100 * s["own"][m].mean() / tp, 1),
                "warm_pct": round(100 * s["warm"][m].mean() / tp, 1),
                "cold_pct": round(100 * s["cold"][m].mean() / tp, 1),
                "free_pct": round(100 * s["free"][m].mean() / tp, 1),
                "p_run": round(float(s["p_run"][m].mean()), 2),
                "p_def": round(float(s["p_def"][m].mean()), 2),
                "p_cap": round(float(s["p_cap"][m].mean()), 1),
                "d_run": round(float(s["d_run"][m].mean()), 1),
                "d_kv_pct": round(float(s["d_kv"][m].mean()), 1),
                "neg_own_pct": round(s["neg_frac"] * 100, 2),
                "mean_isl": round(s["mean_isl"]),
            }

    (out / "pool_split_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False)
    )
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"\nwrote figures + pool_split_summary.json to {out}")


if __name__ == "__main__":
    main()
