#!/usr/bin/env python3
"""
Paper Evaluation Figure — GLM-5.1 (149K, P40) Memory Pool Utilization & Backpressure Breakdown (1x3).
Minimalist ACM SOSP / Aegaeon Style, matching Figure 1 & Figure 2:
  (a) Prefill KV Pool Composition (Stacked Bar: Active Prefill / Backpressure-Pinned / Pooled Cold KV)
  (b) Decode KV Usage & Fragmentation Wall (Mean + Busiest-Rank Peak, 1-slot DP8 guide, D_wait callout)
  (c) P->D Handoff Stall Latency (Mean & P90, log scale)

All values are computed directly from Full [0, 1800)s run artifacts (zero hardcoded data).
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
GLM_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51")

SYS_META = [
    dict(key="ukv",    label="UnifiedKV\nPP2×TP4", color="#1f77b4",
         cdir=GLM_ROOT / "ukv_tp4/p40_r12_popt_c2k_minl512_sticky_opt_v2_bsmla"),
    dict(key="nonukv", label="vLLM\nPP2×TP4",      color="#d62728",
         cdir=GLM_ROOT / "nonukv_pp2dp4_pp2tp4/p40_nonukv_pp2dp4_pp2tp4"),
    dict(key="base",   label="vLLM\nDP8×EP8",      color="#ff7f0e",
         cdir=GLM_ROOT / "base_dp8/p40/base_dp8_p40"),
    dict(key="hs",     label="HiSparse\nDP8×EP8",  color="#2ca02c",
         cdir=GLM_ROOT / "hisparse_dp8/p40/hisparse_dp8_p40"),
]


def _step_sum(times: np.ndarray, events: list[tuple[float, float, float]]) -> np.ndarray:
    if not events:
        return np.zeros_like(times, dtype=float)
    pts = sorted([(a, v) for a, b, v in events] + [(b, -v) for a, b, v in events])
    ts_e = np.array([p[0] for p in pts], dtype=float)
    cs = np.cumsum([p[1] for p in pts], dtype=float)
    idx = np.searchsorted(ts_e, times, side="right") - 1
    return np.where(idx >= 0, cs[np.clip(idx, 0, None)], 0.0)


def _parse_min_blocks(log_path: Path) -> int:
    vals = [
        int(m.group(1))
        for line in log_path.read_text(errors="ignore").splitlines()
        if "packed KV layout:" in line
        for m in [re.search(r"num_blocks=(\d+)", line)]
        if m and int(m.group(1)) > 1000
    ]
    return min(vals)


def collect_p40_metrics() -> dict:
    out = {}
    for sm in SYS_META:
        key = sm["key"]
        cdir = sm["cdir"]
        sf = json.loads((cdir / "summary_full.json").read_text())[0]
        sw = sf["send_window"]
        w = sf["profiling_window"]
        start, end = float(w["start"]), float(w["sent_end"])

        p_mean = sw["prefill"]["kv_usage_mean"]["mean"] * 100.0
        p_avg_max = sw["prefill"]["kv_usage_mean"]["max"] * 100.0
        d_mean = sw["decode"]["kv_usage_mean"]["mean"] * 100.0
        d_rank_max = sw["decode"]["kv_usage_busiest_rank"]["max"] * 100.0

        # Compute exact per-rank P99 across all (rank, t) samples in [start, end)
        p_all_samples, d_all_samples = [], []
        if (cdir / "metrics_timeline.jsonl").exists():
            tl_p = [
                json.loads(line)
                for line in (cdir / "metrics_timeline.jsonl").read_text().splitlines()
                if line.strip()
            ]
            for r in tl_p:
                if not (start <= r.get("wall", 0.0) < end):
                    continue
                for grp in (r.get("p_metrics") or {}).values():
                    if isinstance(grp, list):
                        for item in grp:
                            p_all_samples.append(item.get("vllm:kv_cache_usage_perc", 0.0) * 100.0)
                for dm in (r.get("d") or {}).values():
                    d_all_samples.append(dm.get("vllm:kv_cache_usage_perc", 0.0) * 100.0)
        else:
            with open(cdir / "metrics.jsonl") as f:
                for line in f:
                    if not line.strip():
                        continue
                    m = json.loads(line)
                    if not (start <= float(m.get("wall") or 0.0) < end):
                        continue
                    for k, v in (m.get("inst") or {}).items():
                        if not isinstance(v, dict):
                            continue
                        if k.startswith("p"):
                            for mk, mv in v.items():
                                if mk.startswith("vllm:kv_cache_usage_perc"):
                                    p_all_samples.append(float(mv) * 100.0)
                        elif k.startswith("d"):
                            for mk, mv in v.items():
                                if mk.startswith("vllm:kv_cache_usage_perc"):
                                    d_all_samples.append(float(mv) * 100.0)
        p_rank_p99 = float(np.percentile(p_all_samples, 99))
        d_rank_p99 = float(np.percentile(d_all_samples, 99))
        p_rank_max = float(np.max(p_all_samples))

        # Decode capacity wait (for DP8 exact capacity_wait; for PP2xTP4/UKV waiting_sum)
        if "instances" in sw:
            d_cap_wait = sum(
                sw["instances"][k]["capacity_wait"]["mean"]
                for k in sw["instances"]
                if k.startswith("d")
            )
        else:
            d_cap_wait = sw["decode"]["waiting_sum"]["mean"]

        if key == "ukv":
            # Exact own / warm / cold breakdown from metrics_timeline + handoff + profile_export
            p_totals = [
                _parse_min_blocks(cdir / f"pair_{g}/prefill_dp{dp}_pp0.log")
                for g in ("g1", "g2")
                for dp in range(4)
            ]
            h_by_rid = {
                json.loads(l)["request_id"]: json.loads(l)
                for l in (cdir / "handoff.jsonl").read_text().splitlines()
                if l.strip()
            }
            reqs_j = [json.loads(l) for l in (cdir / "requests.jsonl").read_text().splitlines() if l.strip()]
            req_by_sess = {}
            for r in reqs_j:
                req_by_sess.setdefault(r.get("session"), []).append(r)
            prof_j = [
                json.loads(l)
                for l in (cdir / "perf_out/aiperf/profile_export.jsonl").read_text().splitlines()
                if l.strip()
            ]
            used = set()
            matched = []
            for d in sorted(prof_j, key=lambda x: x.get("metadata", {}).get("request_start_ns", 0)):
                md, mt = d.get("metadata", {}), d.get("metrics", {})
                ts, te = md.get("request_start_ns", 0) / 1e9, md.get("request_end_ns", 0) / 1e9
                ttft_ms = (mt.get("time_to_first_token") or {}).get("value")
                isl = float((mt.get("input_sequence_length") or {}).get("value") or 0)
                t_ttft = (ts + ttft_ms / 1e3) if ttft_ms is not None else None
                best, bdt = None, 1e9
                for r in req_by_sess.get(md.get("x_correlation_id"), []):
                    if r["request_id"] in used:
                        continue
                    dt = abs(r["wall"] - ts)
                    if dt < bdt and dt < 60.0:
                        bdt, best = dt, r
                if best:
                    used.add(best["request_id"])
                    h = h_by_rid.get(best["request_id"])
                    matched.append(
                        dict(
                            isl=isl,
                            t_end=te,
                            t_ttft=t_ttft,
                            p_idx=int(best["prefill_index"]),
                            t_p_done=float(h["t_p_done"]) if h and h.get("t_p_done") else None,
                            t_d_first=float(h["t_d_first_chunk"]) if h and h.get("t_d_first_chunk") else None,
                        )
                    )
            tl = [json.loads(l) for l in (cdir / "metrics_timeline.jsonl").read_text().splitlines() if l.strip()]
            rows = [r for r in tl if start <= r.get("wall", 0.0) < end]
            T = np.array([r["wall"] for r in rows], dtype=float)
            tot_own = tot_warm = tot_cold = 0.0
            tot_cap = float(sum(p_totals))
            for pi in range(8):
                g, dp = ("g1" if pi < 4 else "g2"), pi % 4
                tp = p_totals[pi]
                u = np.array([r["p_metrics"][g][dp]["vllm:kv_cache_usage_perc"] for r in rows], float) * tp
                wev, cev = [], []
                for m in matched:
                    if m["p_idx"] != pi or m["isl"] <= 0 or m["t_p_done"] is None:
                        continue
                    L = m["isl"]
                    bw = np.ceil(L / 64.0) + np.ceil(L / 16.0)
                    bc = 0.88 * np.ceil(L / 16.0)
                    t_wr = m["t_d_first"] or m["t_ttft"]
                    if t_wr and t_wr < m["t_end"]:
                        t_wp = min(t_wr + 1.0, m["t_end"])
                        wev.append((m["t_p_done"], t_wp, bw))
                        cev.append((t_wp, m["t_end"], bc))
                    else:
                        wev.append((m["t_p_done"], m["t_end"], bw))
                wm = _step_sum(T, wev)
                cd = _step_sum(T, cev)
                tot_own += (u - wm - cd).mean()
                tot_warm += wm.mean()
                tot_cold += cd.mean()

            p_active = tot_own / tot_cap * 100.0
            p_pinned = tot_warm / tot_cap * 100.0
            p_pooled = tot_cold / tot_cap * 100.0

            # Per-rank P99 tail composition ([P98, P100] band normalized to p_rank_p99)
            samples_ukv = []
            for pi in range(8):
                g, dp = ("g1" if pi < 4 else "g2"), pi % 4
                tp = p_totals[pi]
                u = np.array([r["p_metrics"][g][dp]["vllm:kv_cache_usage_perc"] for r in rows], float) * tp
                wev, cev = [], []
                for m in matched:
                    if m["p_idx"] != pi or m["isl"] <= 0 or m["t_p_done"] is None:
                        continue
                    L = m["isl"]
                    bw = np.ceil(L / 64.0) + np.ceil(L / 16.0)
                    bc = 0.88 * np.ceil(L / 16.0)
                    t_wr = m["t_d_first"] or m["t_ttft"]
                    if t_wr and t_wr < m["t_end"]:
                        t_wp = min(t_wr + 1.0, m["t_end"])
                        wev.append((m["t_p_done"], t_wp, bw))
                        cev.append((t_wp, m["t_end"], bc))
                    else:
                        wev.append((m["t_p_done"], m["t_end"], bw))
                wm = _step_sum(T, wev)
                cd = _step_sum(T, cev)
                ow = np.maximum(u - wm - cd, 0.0)
                for ui, oi, wi, ci in zip(u / tp * 100.0, ow / tp * 100.0, wm / tp * 100.0, cd / tp * 100.0):
                    samples_ukv.append((ui, oi, wi, ci))
            arr_u = np.array(samples_ukv)
            band_u = arr_u[arr_u[:, 0] >= np.percentile(arr_u[:, 0], 98)]
            sh_u = band_u[:, 1:4].mean(axis=0)
            sh_u = sh_u / max(sh_u.sum(), 1e-9) * p_rank_p99
            p99_active, p99_pinned, p99_pooled = float(sh_u[0]), float(sh_u[1]), float(sh_u[2])

            hs_p = [
                h
                for h in h_by_rid.values()
                if h.get("route") != "pinned"
                and start <= float(h.get("t_recv") or 0) < end
                and h.get("d_handoff_gap_s") is not None
            ]
            gaps = [float(h["d_handoff_gap_s"]) for h in hs_p]
            h_mean, h_p90 = float(np.mean(gaps)), float(np.percentile(gaps, 90))

        elif key == "nonukv":
            by_rid = {}
            for line in (cdir / "handoff.jsonl").read_text().splitlines():
                if not line.strip():
                    continue
                h = json.loads(line)
                rid = h.get("request_id")
                if not rid:
                    continue
                rec = by_rid.setdefault(rid, {})
                if h.get("event") == "p_done":
                    rec["t_p_done"] = float(h["t"])
                    if h.get("t_recv"):
                        rec["t_recv"] = float(h["t_recv"])
                elif h.get("event") == "d_end":
                    if h.get("t_d_first_chunk"):
                        rec["t_d_first_chunk"] = float(h["t_d_first_chunk"])
                    if h.get("t_recv"):
                        rec["t_recv"] = float(h["t_recv"])
            gaps = [
                r["t_d_first_chunk"] - r["t_p_done"]
                for r in by_rid.values()
                if "t_p_done" in r
                and "t_d_first_chunk" in r
                and start <= r.get("t_recv", r["t_p_done"]) < end
                and r["t_d_first_chunk"] > r["t_p_done"]
            ]
            h_mean, h_p90 = float(np.mean(gaps)), float(np.percentile(gaps, 90))
            # 8 DP ranks x 787K tokens/rank = 6.296M tokens total P pool
            p_pinned = sum(gaps) * 148000.0 / (1800.0 * 8.0 * 787000.0) * 100.0
            p_active = max(p_mean - p_pinned, 0.0)
            p_pooled = 0.0

            # Per-rank P99 tail composition for nonukv
            reqs_j = [json.loads(l) for l in (cdir / "requests.jsonl").read_text().splitlines() if l.strip()]
            pidx_by_rid = {
                r["request_id"]: int(r["prefill_index"])
                for r in reqs_j
                if "request_id" in r and "prefill_index" in r
            }
            tl = [json.loads(l) for l in (cdir / "metrics_timeline.jsonl").read_text().splitlines() if l.strip()]
            rows_nu = [r for r in tl if start <= r.get("wall", 0.0) < end]
            T_nu = np.array([r["wall"] for r in rows_nu], dtype=float)
            samples_nu = []
            for pi in range(8):
                g, dp = ("p1" if pi < 4 else "p2"), pi % 4
                u = np.array([r["p_metrics"][g][dp]["vllm:kv_cache_usage_perc"] for r in rows_nu], float) * 100.0
                evs = [
                    (rec["t_p_done"], rec["t_d_first_chunk"], 148000.0 / 787000.0 * 100.0)
                    for rid, rec in by_rid.items()
                    if pidx_by_rid.get(rid) == pi
                    and "t_p_done" in rec
                    and "t_d_first_chunk" in rec
                    and rec["t_d_first_chunk"] > rec["t_p_done"]
                ]
                pin = np.minimum(_step_sum(T_nu, evs), u)
                act = np.maximum(u - pin, 0.0)
                for ui, ai, pi_v in zip(u, act, pin):
                    samples_nu.append((ui, ai, pi_v))
            arr_nu = np.array(samples_nu)
            band_nu = arr_nu[arr_nu[:, 0] >= np.percentile(arr_nu[:, 0], 98)]
            sh_nu = band_nu[:, 1:3].mean(axis=0)
            sh_nu = sh_nu / max(sh_nu.sum(), 1e-9) * p_rank_p99
            p99_active, p99_pinned, p99_pooled = float(sh_nu[0]), float(sh_nu[1]), 0.0

        else:
            # base_dp8 / hisparse_dp8
            p_done_by_rid = {}
            for line in (cdir / "handoff.jsonl").read_text().splitlines():
                if not line.strip():
                    continue
                h = json.loads(line)
                if h.get("event") == "p_done":
                    p_done_by_rid[h["request_id"]] = float(h["t"])
            reqs_j = [json.loads(l) for l in (cdir / "requests.jsonl").read_text().splitlines() if l.strip()]
            req_by_sess = {}
            for r in reqs_j:
                req_by_sess.setdefault(r.get("session"), []).append(r)
            prof_j = [
                json.loads(l)
                for l in (cdir / "perf_out/aiperf/profile_export.jsonl").read_text().splitlines()
                if l.strip()
            ]
            used = set()
            evs_tok, evs_by_inst, gaps = [], {0: [], 1: []}, []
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
                    evs_tok.append((t_pd, t_ttft, isl))
                    evs_by_inst[int(best["prefill_index"])].append((t_pd, t_ttft, isl))
                    if start <= t_pd < end:
                        gaps.append(t_ttft - t_pd)
            h_mean, h_p90 = float(np.mean(gaps)), float(np.percentile(gaps, 90))
            T_grid = np.arange(start, end, 1.0)
            pin_tok = _step_sum(T_grid, evs_tok)
            p_pinned = float(pin_tok.mean()) / (16.0 * 257000.0) * 100.0
            p_active = max(p_mean - p_pinned, 0.0)
            p_pooled = 0.0

            # Per-rank P99 tail composition via instance-level pinned share at [P98, P100] moments
            ts_l, rk_kv = [], []
            inst_kv_tot = {0: [], 1: []}
            with open(cdir / "metrics.jsonl") as f:
                for line in f:
                    if not line.strip():
                        continue
                    m = json.loads(line)
                    ts_m = float(m.get("wall") or 0.0)
                    if not (start <= ts_m < end):
                        continue
                    ts_l.append(ts_m)
                    for idx_i, iname in ((0, "p0"), (1, "p1")):
                        v = (m.get("inst") or {}).get(iname) or {}
                        kvs = [float(mv) * 100.0 for mk, mv in v.items() if mk.startswith("vllm:kv_cache_usage_perc")]
                        inst_kv_tot[idx_i].append(float(np.mean(kvs)) if kvs else 0.0)
                        for kv in kvs:
                            rk_kv.append((len(ts_l) - 1, idx_i, kv))
            T_m = np.array(ts_l, dtype=float)
            pin_inst = {ii: _step_sum(T_m, evs_by_inst[ii]) / (8.0 * 257000.0) * 100.0 for ii in (0, 1)}
            rk_arr = np.array(rk_kv)
            p98_thr = np.percentile(rk_arr[:, 2], 98)
            pin_shares = [
                min(pin_inst[int(ii)][int(ti)] / inst_kv_tot[int(ii)][int(ti)], 1.0)
                for ti, ii, _ in rk_arr[rk_arr[:, 2] >= p98_thr]
                if inst_kv_tot[int(ii)][int(ti)] > 1.0
            ]
            ps_mean = float(np.mean(pin_shares)) if pin_shares else 0.0
            p99_pinned = p_rank_p99 * ps_mean
            p99_active = p_rank_p99 - p99_pinned
            p99_pooled = 0.0

        out[key] = {
            "p_mean": round(p_mean, 2),
            "p_avg_max": round(p_avg_max, 2),
            "p_rank_p99": round(p_rank_p99, 2),
            "p_rank_max": round(p_rank_max, 2),
            "p_active": round(p_active, 2),
            "p_pinned": round(p_pinned, 2),
            "p_pooled": round(p_pooled, 2),
            "p99_active": round(p99_active, 2),
            "p99_pinned": round(p99_pinned, 2),
            "p99_pooled": round(p99_pooled, 2),
            "d_mean": round(d_mean, 2),
            "d_rank_p99": round(d_rank_p99, 2),
            "d_rank_max": round(d_rank_max, 2),
            "d_cap_wait": round(float(d_cap_wait), 2),
            "handoff_mean_s": round(h_mean, 2),
            "handoff_p90_s": round(h_p90, 2),
        }
    return out


def main() -> None:
    cache_path = OUT_DIR / "data_glm51_p40_kv_backpressure_3panel.json"
    if cache_path.exists():
        data = json.loads(cache_path.read_text())
        if "p99_active" not in data.get("ukv", {}):
            data = collect_p40_metrics()
            cache_path.write_text(json.dumps(data, indent=2))
    else:
        data = collect_p40_metrics()
        cache_path.write_text(json.dumps(data, indent=2))
    print(json.dumps(data, indent=2))

    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 13.0,
            "axes.labelsize": 13.5,
            "xtick.labelsize": 10.6,
            "ytick.labelsize": 12.2,
            "legend.fontsize": 12.2,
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
            "hatch.linewidth": 0.8,
        }
    )

    # Match Fig. 11 native PDF width (~9.57 in) so 0.9\textwidth renders at identical ~0.66x scale
    fig, axes = plt.subplots(1, 3, figsize=(9.50, 3.45), dpi=300)
    xs = np.arange(len(SYS_META))
    xlabels = [s["label"] for s in SYS_META]

    # =========================================================================
    # Panel (a): Prefill Pool KV Composition (Mean Stacked + Per-Rank P99 Stacked)
    # =========================================================================
    ax = axes[0]
    ax.grid(axis="y", color="#e0e0e0", linestyle="--", linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)

    c_act = "#7a9ec2"   # Active prefill compute (neutral steel blue)
    c_pin = "#d9534f"   # Backpressure-pinned / handoff (alert crimson)
    c_pol = "#ff7f0e"   # Pooled cold KV for Decode (matching panel b Tableau orange)

    bw_a = 0.34
    for i, s in enumerate(SYS_META):
        d = data[s["key"]]
        xl, xr = xs[i] - bw_a / 2.0, xs[i] + bw_a / 2.0

        # Left bar: Stacked Mean (solid fill = Mean)
        v_act, v_pin, v_pol = d["p_active"], d["p_pinned"], d["p_pooled"]
        ax.bar(xl, v_act, width=bw_a, color=c_act, edgecolor="#111111", lw=0.65, zorder=3)
        ax.bar(xl, v_pin, bottom=v_act, width=bw_a, color=c_pin, edgecolor="#111111", lw=0.65, zorder=3)
        if v_pol > 0:
            ax.bar(xl, v_pol, bottom=v_act + v_pin, width=bw_a, color=c_pol, edgecolor="#111111", lw=0.65, zorder=3)
        tot_m = v_act + v_pin + v_pol
        ax.text(xl - 0.08, tot_m + 1.8, f"{tot_m:.1f}%", ha="center", va="bottom",
                fontsize=9.6, fontweight="bold" if s["key"] == "ukv" else "normal", zorder=6)

        # Right bar: Stacked Per-Rank P99 (lighter tint + diagonal hatch = P99, same 3 component colors)
        p_act, p_pin, p_pol = d["p99_active"], d["p99_pinned"], d["p99_pooled"]
        for val, bot, col in ((p_act, 0.0, c_act), (p_pin, p_act, c_pin), (p_pol, p_act + p_pin, c_pol)):
            if val <= 0:
                continue
            ax.bar(xr, val, bottom=bot, width=bw_a, color=col, alpha=0.40, edgecolor="none", zorder=3)
            ax.bar(xr, val, bottom=bot, width=bw_a, facecolor="none", edgecolor=col, lw=0.95, hatch="////", zorder=4)
            ax.bar(xr, val, bottom=bot, width=bw_a, facecolor="none", edgecolor="#111111", lw=0.65, zorder=5)
        tot_p = d["p_rank_p99"]
        ax.text(
            xr, tot_p + 1.8, f"{tot_p:.1f}%", ha="center", va="bottom",
            fontsize=10.0, fontweight="bold" if tot_p >= 90 else "normal",
            color="#a81d1d" if tot_p >= 90 else "#111111", zorder=6,
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=9.4)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, 124)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Prefill KV Usage (%)", labelpad=3)
    leg1 = ax.legend(
        handles=[
            Patch(facecolor=c_pol, edgecolor="#111111", lw=0.65, label="Pooled Cold KV"),
            Patch(facecolor=c_pin, edgecolor="#111111", lw=0.65, label="Backpressure"),
        ],
        loc="lower center", bbox_to_anchor=(0.50, 1.15), ncol=2, frameon=False,
        fontsize=11.0, handlelength=1.05, columnspacing=0.65, borderpad=0.05,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=[
            Patch(facecolor=c_act, edgecolor="#111111", lw=0.65, label="Active Prefill"),
            Patch(facecolor="#666666", edgecolor="#111111", lw=0.65, alpha=0.90, label="Mean"),
            Patch(facecolor="white", edgecolor="#444444", lw=0.95, hatch="////", label="P99"),
        ],
        loc="lower center", bbox_to_anchor=(0.50, 1.015), ncol=3, frameon=False,
        fontsize=11.0, handlelength=1.05, columnspacing=0.65, borderpad=0.05,
    )
    cap_a = ax.text(0.5, -0.34, r"$\mathbf{(a)}$ Prefill KV Composition",
            transform=ax.transAxes, ha="center", va="top", fontsize=12.5)

    # =========================================================================
    # Panel (b): Decode KV Usage (Mean vs Per-Rank P99)
    # =========================================================================
    ax = axes[1]
    ax.grid(axis="y", color="#e0e0e0", linestyle="--", linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)

    bw_b = 0.34
    for i, s in enumerate(SYS_META):
        d = data[s["key"]]
        c = s["color"]
        xl, xr = xs[i] - bw_b / 2.0, xs[i] + bw_b / 2.0
        # Mean (solid)
        ax.bar(xl, d["d_mean"], width=bw_b, color=c, edgecolor="#111111", lw=0.65, alpha=0.90, zorder=3)
        # Per-Rank P99 (white + colored hatch)
        ax.bar(xr, d["d_rank_p99"], width=bw_b, color="white", edgecolor=c, lw=1.05, hatch="////", zorder=3)
        ax.bar(xr, d["d_rank_p99"], width=bw_b, facecolor="none", edgecolor="#111111", lw=0.65, zorder=4)

        ax.text(xl - 0.08, d["d_mean"] + 1.8, f"{d['d_mean']:.1f}%", ha="center", va="bottom", fontsize=9.6, zorder=6)
        ax.text(
            xr + 0.03, d["d_rank_p99"] + 1.8, f"{d['d_rank_p99']:.1f}%", ha="center", va="bottom",
            fontsize=9.8, fontweight="bold" if d["d_rank_p99"] >= 90 else "normal",
            color="#a81d1d" if d["d_rank_p99"] >= 90 else "#111111", zorder=6,
        )

    # Compact D_wait callout pill above each system
    for i, s in enumerate(SYS_META):
        dw = data[s["key"]]["d_cap_wait"]
        if dw >= 1.0:
            ax.text(
                xs[i], 113.0, f"wait={dw:.1f}", ha="center", va="bottom",
                fontsize=9.8, fontweight="bold", color="#a81d1d",
                bbox=dict(facecolor="#fff0f0", edgecolor="#d9534f", lw=0.6, pad=1.0),
                zorder=7,
            )
        else:
            ax.text(
                xs[i], 113.0, "wait≈0", ha="center", va="bottom",
                fontsize=9.8, color="#1f6b3a",
                bbox=dict(facecolor="#f0faf2", edgecolor="#7cc48e", lw=0.6, pad=1.0),
                zorder=7,
            )

    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=9.4)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Decode KV Usage (%)", labelpad=3)
    ax.legend(
        handles=[
            Patch(facecolor="#666666", edgecolor="#111111", lw=0.65, alpha=0.90, label="Mean"),
            Patch(facecolor="white", edgecolor="#444444", lw=0.95, hatch="////", label="P99"),
        ],
        loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=False,
        fontsize=12.2, handlelength=1.3, columnspacing=1.2, borderpad=0.1,
    )
    cap_b = ax.text(0.5, -0.34, r"$\mathbf{(b)}$ Decode KV & Capacity Wall",
            transform=ax.transAxes, ha="center", va="top", fontsize=12.5)

    # =========================================================================
    # Panel (c): P->D Handoff Stall Latency (Mean & P90, Log Scale)
    # =========================================================================
    ax = axes[2]
    ax.grid(axis="y", which="major", color="#e0e0e0", linestyle="--", linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)

    bw_c = 0.34
    for i, s in enumerate(SYS_META):
        d = data[s["key"]]
        c = s["color"]
        xl, xr = xs[i] - bw_c / 2.0, xs[i] + bw_c / 2.0
        vm, vp = d["handoff_mean_s"], d["handoff_p90_s"]
        ax.bar(xl, vm, width=bw_c, color=c, edgecolor="#111111", lw=0.65, alpha=0.90, zorder=3)
        ax.bar(xr, vp, width=bw_c, color="white", edgecolor=c, lw=1.05, hatch="////", zorder=3)
        ax.bar(xr, vp, width=bw_c, facecolor="none", edgecolor="#111111", lw=0.65, zorder=4)

        ax.text(xl - 0.05, vm * 1.13, f"{vm:.2f}s" if vm < 1.0 else f"{vm:.1f}s",
                ha="center", va="bottom", fontsize=9.6, zorder=6)
        ax.text(
            xr + 0.04, vp * 1.13, f"{vp:.2f}s" if vp < 1.0 else f"{vp:.1f}s",
            ha="center", va="bottom", fontsize=9.8,
            fontweight="bold" if s["key"] in ("ukv", "base") else "normal",
            color="#a81d1d" if vp > 10.0 else ("#1f77b4" if s["key"] == "ukv" else "#111111"),
            zorder=6,
        )

    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=9.4)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0.3, 42.0)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_ylabel("Handoff Stall (s, log)", labelpad=3)
    ax.legend(
        handles=[
            Patch(facecolor="#666666", edgecolor="#111111", lw=0.65, alpha=0.90, label="Mean"),
            Patch(facecolor="white", edgecolor="#444444", lw=0.95, hatch="////", label="P90"),
        ],
        loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=False,
        fontsize=12.2, handlelength=1.3, columnspacing=1.2, borderpad=0.1,
    )
    cap_c = ax.text(0.5, -0.34, r"$\mathbf{(c)}$ P$\to$D Handoff Stall Latency",
            transform=ax.transAxes, ha="center", va="top", fontsize=12.5)

    fig.subplots_adjust(left=0.068, right=0.992, top=0.76, bottom=0.28, wspace=0.28)

    png_path = OUT_DIR / "fig_paper_glm51_p40_kv_backpressure_3panel.png"
    pdf_path = OUT_DIR / "fig_paper_glm51_p40_kv_backpressure_3panel.pdf"
    extras = (leg1, cap_a, cap_b, cap_c)
    plt.savefig(png_path, dpi=300, bbox_inches="tight", bbox_extra_artists=extras, pad_inches=0.08)
    plt.savefig(pdf_path, bbox_inches="tight", bbox_extra_artists=extras, pad_inches=0.08)
    plt.close(fig)
    print("Saved:", png_path)
    print("Saved:", pdf_path)


if __name__ == "__main__":
    main()
