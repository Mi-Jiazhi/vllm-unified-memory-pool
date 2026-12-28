"""P KV pool timeline of a single-pair run: lent to D vs prefill's own, per schedule() call.

Exact per call: free blocks (ukvsched). Per request (ukvreq): finished -> warm release ->
freed. Blocks of a finished request awaiting warm release and of its cold C4A pages after
it are linear in its prompt length (fit to the KV census, R^2 = 1.000, coef.json); prefill's
own KV (loading + loaded + running) plus ownerless pins is the rest of the used pool.

Usage: timeline.py RUN_DIR OUT_DIR [A B]
"""

import json
import sys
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

BLOCK_BYTES = 299_520
TOTAL = 70_677
HERE = Path(__file__).parent


def load(run):
    """Trace records; also sets TOTAL / BLOCK_BYTES from the run's own pool."""
    global TOTAL, BLOCK_BYTES
    out = {k: [] for k in ("ukvreq", "ukvsched", "ukvkv")}
    for log in sorted(Path(run).glob("pair_*/p*/*/prefill.log")):
        for line in open(log, errors="replace"):
            if "packed KV layout: bytes_per_block=" in line and BLOCK_BYTES == 299_520:
                BLOCK_BYTES = int(line.split("bytes_per_block=")[1].split()[0])
            for tag, dst in out.items():
                i = line.find(f"] {tag} ")
                if i >= 0:
                    dst.append(json.loads(line[i + len(tag) + 3 :]))
                    break
    if out["ukvkv"]:
        TOTAL = sum(out["ukvkv"][0]["total"].values())
    return out


def step_sum(times, events):
    """Value at each time of a sum of [start, end) boxes given as (start, end, value)."""
    pts = sorted([(a, v) for a, b, v in events] + [(b, -v) for a, b, v in events])
    ts = np.array([p[0] for p in pts])
    cs = np.cumsum([p[1] for p in pts])
    idx = np.searchsorted(ts, times, side="right") - 1
    return np.where(idx >= 0, cs[np.clip(idx, 0, None)], 0.0)


def main():
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    a = float(sys.argv[3]) if len(sys.argv) > 3 else 300
    b = float(sys.argv[4]) if len(sys.argv) > 4 else 1800
    out.mkdir(parents=True, exist_ok=True)
    coef = json.load(open(HERE / "coef.json"))
    d = load(run)
    t0 = json.load(open(run / "summary.json"))["window"]["profiling_start"]
    warm_ev, cold_ev = [], []
    for r in d["ukvreq"]:
        if "finished" not in r:
            continue
        p = r["prompt"]
        vw = coef["fin_warm"][0] * p + coef["fin_warm"][1]
        vc = coef["fin_cold"][0] * p + coef["fin_cold"][1]
        if "warm_release" in r:
            warm_ev.append((r["finished"], r["warm_release"], vw))
            if "freed" in r:
                cold_ev.append((r["warm_release"], r["freed"], vc))
        elif "freed" in r:
            warm_ev.append((r["finished"], r["freed"], vw))
    sched = [s for s in d["ukvsched"] if a <= s["t"] - t0 < b]
    T = np.array([s["t"] for s in sched])
    x = T - t0
    free = np.array([s["free_blocks"] for s in sched], float)
    warm = step_sum(T, warm_ev)
    cold = step_sum(T, cold_ev)
    n_warm = step_sum(T, [(s, e, 1.0) for s, e, _ in warm_ev])
    n_cold = step_sum(T, [(s, e, 1.0) for s, e, _ in cold_ev])
    tokens = np.array([8192 - min(max(s["budget_left"], 0), 8192) for s in sched], float)
    used = TOTAL - free
    own = used - warm - cold
    kind = np.array(
        ["full" if s["budget_left"] <= 0 else "empty" if s["budget_left"] >= 8192 else "partial"
         for s in sched]
    )
    need = np.array(
        [sum((s.get("fails", {}).get("load", {}).get("need") or {}).values()) for s in sched], float
    )

    # Validation against the exact census.
    census = [c for c in d["ukvkv"] if a <= c["t"] - t0 < b]
    ct = np.array([c["t"] for c in census])
    c_warm = np.array([sum(c["held"].get("fin_warm", {}).values()) for c in census])
    c_cold = np.array([sum(c["held"].get("fin_cold", {}).values()) for c in census])
    c_free = np.array([sum(c["free"].values()) for c in census])
    c_own = np.array(
        [sum(sum(c["held"].get(k, {}).values()) for k in ("loading", "loaded", "running", "waiting"))
         for c in census]
    )
    c_pin = TOTAL - c_free - c_warm - c_cold - c_own
    m_warm, m_cold = step_sum(ct, warm_ev), step_sum(ct, cold_ev)
    val = {
        "census_n": len(census),
        "fin_warm_mae": float(np.abs(m_warm - c_warm).mean()),
        "fin_cold_mae": float(np.abs(m_cold - c_cold).mean()),
        "census_own_mean": float(c_own.mean()),
        "census_pins_mean": float(c_pin.mean()),
        "census_own_by_state_mean": {
            k: float(np.mean([sum(c["held"].get(k, {}).values()) for c in census]))
            for k in ("loading", "loaded", "running", "waiting")
        },
    }

    gib = BLOCK_BYTES / 2**30

    def stats(v):
        return {
            "mean": float(v.mean()), "p50": float(np.median(v)), "p95": float(np.percentile(v, 95)),
            "max": float(v.max()), "mean_pct": float(100 * v.mean() / TOTAL),
            "p95_pct": float(100 * np.percentile(v, 95) / TOTAL),
            "max_pct": float(100 * v.max() / TOTAL), "mean_gib": float(v.mean() * gib),
            "max_gib": float(v.max() * gib),
        }

    res = {"run": run.name, "window": [a, b], "calls": len(sched),
           "bands": {k: stats(v) for k, v in
                     (("prefill_own_plus_pins", own), ("fin_warm", warm), ("fin_cold", cold),
                      ("lent_total", warm + cold), ("free", free))},
           "validation": val}
    # Short steps vs full steps, and what changed over the preceding 10 s.
    by = {}
    for k in ("full", "partial", "empty"):
        m = kind == k
        by[k] = {"n": int(m.sum()),
                 **{n: float(v[m].mean()) for n, v in
                    (("own", own), ("warm", warm), ("cold", cold), ("free", free))}}
    short = np.where(kind != "full")[0]
    d_own, d_lent = [], []
    for i in short:
        j = np.searchsorted(x, x[i] - 10)
        d_own.append(own[i] - own[j]); d_lent.append((warm + cold)[i] - (warm + cold)[j])
    res["by_step_kind"] = by
    res["short_10s_delta"] = {"own_mean": float(np.mean(d_own)), "lent_mean": float(np.mean(d_lent)),
                              "own_up_frac": float(np.mean(np.array(d_own) > 0)),
                              "lent_up_frac": float(np.mean(np.array(d_lent) > 0))}
    res["short_demand"] = {
        "need_mean": float(need[kind != "full"].mean()),
        "own_plus_need_mean": float((own + need)[kind != "full"].mean()),
    }
    json.dump(res, open(out / f"{run.name}_stats.json", "w"), indent=1, ensure_ascii=False)
    np.savez(out / f"{run.name}_series.npz", x=x, own=own, warm=warm, cold=cold, free=free,
             kind=kind, need=need, n_warm=n_warm, n_cold=n_cold, tokens=tokens)

    colors = {"own": "#3b6fb6", "warm": "#f0a030", "cold": "#c8443c", "free": "#e6e6e6"}

    def panel(ax, lo, hi, title):
        m = (x >= lo) & (x < hi)
        xs = x[m]
        ax.stackplot(xs, own[m] / TOTAL * 100, warm[m] / TOTAL * 100, cold[m] / TOTAL * 100,
                     free[m] / TOTAL * 100, colors=[colors[k] for k in ("own", "warm", "cold", "free")],
                     labels=["Prefill 自己（计算中 + 加载中 + 已加载待算 + 无主 pin）",
                             "借出：已结束、等 D 的 warm release", "借出：冷 C4A 页（D 解码中）", "空闲"],
                     step="post", linewidth=0)
        for k, c, y in (("partial", "#555555", 101.5), ("empty", "black", 103.5)):
            mk = m & (kind == k)
            ax.scatter(x[mk], np.full(mk.sum(), y), marker="|", s=60, color=c, linewidths=1.2,
                       label="不满步" if k == "partial" else "空步")
        ax.set_xlim(lo, hi); ax.set_ylim(0, 106)
        ax.set_ylabel("P 的 KV 池占比（%）"); ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    fig, (ax, axc) = plt.subplots(2, 1, figsize=(16, 9), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.2]})
    panel(ax, a, b, f"{run.name}：P 的 KV 池构成（每次 schedule()，池 {TOTAL} 块 ≈ {TOTAL * gib:.1f} GiB/GPU）")
    ax.legend(loc="lower left", fontsize=9, ncol=3, framealpha=0.9)
    axc.step(x, n_cold, where="post", color=colors["cold"], lw=1, label="D 上解码中的请求数（冷页借出）")
    axc.step(x, n_warm, where="post", color=colors["warm"], lw=1, label="等 warm release 的请求数")
    axc.set_ylabel("请求数"); axc.grid(axis="y", alpha=0.3)
    axt = axc.twinx()
    axt.bar(x, tokens, width=1.2, color="#7a7a7a", alpha=0.35, label="本步调度 token")
    axt.set_ylim(0, 8192 * 2.2); axt.set_yticks([0, 8192]); axt.set_ylabel("每步 token")
    h1, l1 = axc.get_legend_handles_labels(); h2, l2 = axt.get_legend_handles_labels()
    axc.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, ncol=3)
    axc.set_xlabel("profiling 开始后的秒数")
    fig.tight_layout(); fig.savefig(out / f"{run.name}_timeline.png", dpi=130); plt.close(fig)

    # Zoom: the empty-step clusters with the most empty steps in a 90 s window.
    emp = x[kind == "empty"]
    picks, used_t = [], []
    for t in sorted(emp, key=lambda t: -np.sum(np.abs(emp - t) < 30)):
        if all(abs(t - u) > 120 for u in used_t):
            used_t.append(t); picks.append(t)
        if len(picks) == 3:
            break
    fig, axes = plt.subplots(len(picks), 1, figsize=(14, 4.2 * len(picks)))
    for ax, t in zip(np.atleast_1d(axes), sorted(picks)):
        panel(ax, t - 60, t + 30, f"空步附近（{t - 60:.0f}–{t + 30:.0f} s）")
        m = (x >= t - 60) & (x < t + 30)
        mn = m & (need > 0)
        ax.scatter(x[mn], (own + need)[mn] / TOTAL * 100, s=10, color="#0d2140", zorder=5,
                   label="Prefill 自己 + 被拒的加载需要")
    np.atleast_1d(axes)[0].legend(loc="lower left", fontsize=8, ncol=3, framealpha=0.9)
    np.atleast_1d(axes)[-1].set_xlabel("profiling 开始后的秒数")
    fig.tight_layout(); fig.savefig(out / f"{run.name}_zoom.png", dpi=130); plt.close(fig)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
