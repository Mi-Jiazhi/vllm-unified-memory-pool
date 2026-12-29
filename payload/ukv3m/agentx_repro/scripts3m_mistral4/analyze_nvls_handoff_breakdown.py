#!/usr/bin/env python3
"""Analyze P-side per-round NVLS persistent fetch latency, bandwidth utilization,
and exact GPU-timestamp-aligned conflict attribution against D-side IPC Handoffs.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Mirrors struct UkvNvlsTraceRecord (64 bytes) in unified_kv_peer_fetch.cu
RECORD_DTYPE = np.dtype(
    [
        ("copy_start_ns", "<u8"),
        ("copy_end_ns", "<u8"),
        ("stamp", "<u8"),
        ("snap_ns", "<u4"),
        ("gather_ns", "<u4"),
        ("cmp_ns", "<u4"),
        ("total_pages", "<u4"),
        ("total_rows", "<u4"),
        ("fetch_seq", "<u4"),
        ("layer_index", "<u4"),
        ("request_count", "<u2"),
        ("dispatch_mode", "<u2"),
        ("row_bytes", "<u4"),
        ("pad0", "<u4"),
    ]
)
assert RECORD_DTYPE.itemsize == 64

NVLINK_THEORETICAL_GBS = 450.0  # H20-3e NV18 unidirectional TX theoretical
NVLINK_EMPIRICAL_GBS = 373.0    # H20-3e NV18 measured pure-write ceiling


def build_gpu_to_wall_mapper(anchors: list[tuple[int, int, int]]):
    """Build piecewise-linear gpu_ns -> host_wall_ns mapper from (h_ns, g_ns, unc_ns)."""
    valid = [a for a in anchors if a[1] > 0 and a[0] > 0]
    if not valid:
        raise ValueError("No valid clock anchors")
    tight = [a for a in valid if 0 <= a[2] <= 500_000]
    chosen = tight if tight else valid
    chosen.sort(key=lambda x: x[1])
    # Deduplicate identical gpu_ns
    dedup = []
    for a in chosen:
        if not dedup or a[1] > dedup[-1][1]:
            dedup.append(a)
    g_arr = np.array([a[1] for a in dedup], dtype=np.float64)
    off_arr = np.array([a[0] - a[1] for a in dedup], dtype=np.float64)

    def map_fn(gpu_ns: np.ndarray) -> np.ndarray:
        gf = gpu_ns.astype(np.float64)
        off = np.interp(gf, g_arr, off_arr)
        return (gpu_ns.astype(np.int64) + np.rint(off).astype(np.int64))

    return map_fn, dedup


def count_overlaps(
    starts: np.ndarray, ends: np.ndarray, intervals: list[tuple[int, int]]
) -> tuple[np.ndarray, np.ndarray]:
    """For each query [starts[i], ends[i]], compute:
    - active_count: number of intervals overlapping [starts[i], ends[i]]
    - overlap_frac: fraction of [starts[i], ends[i]] covered by >=1 interval
    Uses exact event sweep-line over sorted events.
    """
    n = len(starts)
    active_cnt = np.zeros(n, dtype=np.int32)
    any_overlap = np.zeros(n, dtype=np.bool_)
    if not intervals or n == 0:
        return active_cnt, any_overlap

    # Merge intervals for fast any-overlap binary search, and keep raw intervals for count
    ivs = sorted((s, e) for s, e in intervals if e > s)
    if not ivs:
        return active_cnt, any_overlap

    merged: list[tuple[int, int]] = []
    for s, e in ivs:
        if not merged or s > merged[-1][1]:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
    m_starts = np.array([x[0] for x in merged], dtype=np.int64)
    m_ends = np.array([x[1] for x in merged], dtype=np.int64)

    # An interval [ms, me] overlaps [qs, qe] iff ms <= qe and me >= qs.
    # For sorted disjoint merged intervals, find rightmost merged interval with ms <= qe:
    idx = np.searchsorted(m_starts, ends, side="right") - 1
    has = (idx >= 0) & (m_ends[np.maximum(idx, 0)] >= starts)
    any_overlap = has

    # Exact concurrency count via prefix sum of raw interval starts/ends evaluated at midpoint
    mid = (starts + ends) // 2
    raw_s = np.sort(np.array([x[0] for x in ivs], dtype=np.int64))
    raw_e = np.sort(np.array([x[1] for x in ivs], dtype=np.int64))
    # Intervals covering mid: raw_s <= mid minus raw_e < mid
    cnt_mid = np.searchsorted(raw_s, mid, side="right") - np.searchsorted(
        raw_e, mid, side="left"
    )
    active_cnt = np.where(has, np.maximum(cnt_mid, 1), 0).astype(np.int32)
    return active_cnt, any_overlap


def pcts(arr: np.ndarray) -> dict[str, float]:
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "p999": float(np.percentile(arr, 99.9)),
        "max": float(np.max(arr)),
    }


def summarize_subset(
    copy_us: np.ndarray,
    tot_us: np.ndarray,
    snap_us: np.ndarray,
    payload_bytes: np.ndarray,
    total_pages: np.ndarray,
    total_rows: np.ndarray,
    bw_tx: np.ndarray,
    mask: np.ndarray,
) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    c = copy_us[mask]
    t = tot_us[mask]
    s = snap_us[mask]
    b = payload_bytes[mask]
    p = total_pages[mask]
    r = total_rows[mask]
    bw = bw_tx[mask]
    # Bytes-weighted effective bandwidth = sum(bytes) / sum(copy_ns)
    eff_bw = float(np.sum(b) / max(np.sum(c) * 1e3, 1.0))
    return {
        "n": n,
        "copy_us": pcts(c),
        "tot_us": pcts(t),
        "snap_us": pcts(s),
        "payload_kib": pcts(b / 1024.0),
        "total_pages_mean": float(np.mean(p)),
        "total_rows_mean": float(np.mean(r)),
        "rows_per_page_mean": float(np.sum(r) / max(np.sum(p), 1)),
        "bw_tx_gbs": pcts(bw),
        "bw_tx_weighted_gbs": eff_bw,
        "util_450_pct_mean": float(np.mean(bw) / NVLINK_THEORETICAL_GBS * 100.0),
        "util_450_pct_p50": float(np.percentile(bw, 50) / NVLINK_THEORETICAL_GBS * 100.0),
        "util_450_pct_weighted": eff_bw / NVLINK_THEORETICAL_GBS * 100.0,
        "util_373_pct_weighted": eff_bw / NVLINK_EMPIRICAL_GBS * 100.0,
        "bw_mc_agg_weighted_gbs": 4.0 * eff_bw,
    }


def load_bench_t0_ns(case_dir: Path) -> int | None:
    """Recover benchmark start Unix timestamp (ns) from metrics_timeline.jsonl or status.json."""
    mt = case_dir / "metrics_timeline.jsonl"
    if mt.exists():
        with mt.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                ts = obj.get("wall") or obj.get("ts") or obj.get("timestamp")
                elapsed = obj.get("elapsed_s", obj.get("t"))
                if ts is not None:
                    ts_ns = int(float(ts) * 1e9)
                    if elapsed is not None:
                        return ts_ns - int(float(elapsed) * 1e9)
                    return ts_ns
    st = case_dir / "status.json"
    if st.exists():
        obj = json.loads(st.read_text())
        for k in ("profile_start_ts", "bench_start_ts", "start_ts"):
            if k in obj and obj[k]:
                return int(float(obj[k]) * 1e9)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir", type=Path)
    ap.add_argument("--steady-start-s", type=float, default=900.0)
    ap.add_argument("--steady-end-s", type=float, default=1800.0)
    ap.add_argument("--zoom-start-s", type=float, default=1200.0)
    ap.add_argument("--zoom-dur-s", type=float, default=60.0)
    ap.add_argument("--out-prefix", type=str, default="")
    args = ap.parse_args()

    case_dir: Path = args.case_dir
    trace_root = case_dir / "nvls_trace"
    if not trace_root.exists():
        raise SystemExit(f"Missing trace dir: {trace_root}")

    t0_ns = load_bench_t0_ns(case_dir)
    print(f"Case dir: {case_dir} | bench t0_ns={t0_ns}")

    host_dirs = sorted(p for p in trace_root.iterdir() if p.is_dir())
    if not host_dirs:
        host_dirs = [trace_root]

    all_copy_us = []
    all_tot_us = []
    all_snap_us = []
    all_bytes = []
    all_pages = []
    all_rows = []
    all_bw = []
    all_regime = []  # 0=clean, 1=other_p, 2=same_p
    all_same_cnt = []
    all_wall_start = []
    all_host_gpu = []
    all_dispatch = []

    ipc_summary_rows = []
    zoom_candidate = None
    per_host_gpu_stats = {}

    for hdir in host_dirs:
        host = hdir.name
        # 1. Load D-side IPC warm handoff traces on this host
        ipc_by_pgpu: dict[int, list[tuple[int, int]]] = defaultdict(list)
        ipc_all: list[tuple[int, int]] = []
        ipc_clock_checks = []
        for jpath in sorted(hdir.glob("ipc_warm_*.jsonl")):
            clocks = []
            events = []
            with jpath.open() as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if obj.get("kind") == "clock":
                        clocks.append(
                            (
                                int(obj["host_ns"]),
                                int(obj["gpu_ns"]),
                                int(obj.get("uncertainty_ns", 0)),
                            )
                        )
                    elif obj.get("kind") == "ipc_warm":
                        events.append(obj)
            if not events:
                continue
            mapper = None
            if clocks:
                mapper, _ = build_gpu_to_wall_mapper(clocks)
            for ev in events:
                pgpu = int(ev.get("producer_gpu", -1))
                g0 = int(ev.get("gpu_start_ns", 0))
                g1 = int(ev.get("gpu_end_ns", 0))
                sub_ns = int(ev.get("submit_wall_ns", 0))
                done_ns = int(ev.get("done_wall_ns", 0))
                if mapper is not None and g0 > 0 and g1 > g0:
                    w = mapper(np.array([g0, g1], dtype=np.uint64))
                    w0, w1 = int(w[0]), int(w[1])
                    # Sanity check against CPU submit/done bounds
                    ipc_clock_checks.append(
                        (w0 - sub_ns) / 1e6
                    )  # queue delay ms (>= 0)
                    gpu_ms = (g1 - g0) / 1e6
                else:
                    w0, w1 = sub_ns, done_ns
                    gpu_ms = (done_ns - sub_ns) / 1e6
                ipc_by_pgpu[pgpu].append((w0, w1))
                ipc_all.append((w0, w1))
                ipc_summary_rows.append(
                    {
                        "host": host,
                        "pp_rank": int(ev.get("pp_rank", -1)),
                        "tp_rank": int(ev.get("tp_rank", -1)),
                        "producer_gpu": pgpu,
                        "bytes": int(ev.get("bytes", 0)),
                        "items": int(ev.get("items", 0)),
                        "gpu_ms": gpu_ms,
                        "wall_ms": (done_ns - sub_ns) / 1e6,
                        "w0": w0,
                        "w1": w1,
                    }
                )

        # 2. Load P-side NVLS per-round traces on this host
        for cpath in sorted(hdir.glob("nvls_*.clock.jsonl")):
            meta = None
            anchors = []
            with cpath.open() as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if obj.get("kind") == "meta":
                        meta = obj
                        if obj.get("init_gpu_ns", 0) > 0:
                            anchors.append(
                                (
                                    int(obj["init_host_ns"]),
                                    int(obj["init_gpu_ns"]),
                                    100_000,
                                )
                            )
                    elif obj.get("kind") == "anchor":
                        if obj.get("uncertainty_ns", -1) >= 0:
                            anchors.append(
                                (
                                    int(obj["host_ns"]),
                                    int(obj["gpu_ns"]),
                                    int(obj["uncertainty_ns"]),
                                )
                            )
            if meta is None:
                continue
            bpath = hdir / meta["trace_file"]
            if not bpath.exists():
                continue
            raw_size = bpath.stat().st_size
            n_rec = raw_size // RECORD_DTYPE.itemsize
            if n_rec == 0:
                continue
            recs = np.fromfile(bpath, dtype=RECORD_DTYPE, count=n_rec)
            # Filter valid non-zero payload rounds
            valid = (
                (recs["copy_end_ns"] > recs["copy_start_ns"])
                & (recs["total_rows"] > 0)
                & (recs["row_bytes"] > 0)
            )
            recs = recs[valid]
            if recs.size == 0:
                continue

            mapper, dedup_anchors = build_gpu_to_wall_mapper(anchors)
            w_start = mapper(recs["copy_start_ns"])
            w_end = mapper(recs["copy_end_ns"])

            if t0_ns is None:
                t0_ns = int(w_start.min())

            # Filter steady-state window [steady_start_s, steady_end_s)
            rel_s = (w_start - t0_ns) / 1e9
            in_steady = (rel_s >= args.steady_start_s) & (rel_s < args.steady_end_s)
            if not np.any(in_steady):
                # Fallback to all records if short run
                in_steady = np.ones(recs.size, dtype=np.bool_)

            recs_s = recs[in_steady]
            ws = w_start[in_steady]
            we = w_end[in_steady]
            pgpu = int(meta["prefill_device"])

            copy_ns = (recs_s["copy_end_ns"] - recs_s["copy_start_ns"]).astype(
                np.float64
            )
            copy_us = copy_ns / 1e3
            snap_us = recs_s["snap_ns"].astype(np.float64) / 1e3
            gather_us = recs_s["gather_ns"].astype(np.float64) / 1e3
            cmp_us = recs_s["cmp_ns"].astype(np.float64) / 1e3
            tot_us = copy_us + snap_us + gather_us + cmp_us
            p_bytes = recs_s["total_rows"].astype(np.float64) * recs_s[
                "row_bytes"
            ].astype(np.float64)
            bw_tx = p_bytes / copy_ns  # bytes/ns == GB/s

            same_ivs = ipc_by_pgpu.get(pgpu, [])
            other_ivs = []
            for k_gpu, ivs in ipc_by_pgpu.items():
                if k_gpu != pgpu:
                    other_ivs.extend(ivs)

            same_cnt, same_ov = count_overlaps(ws, we, same_ivs)
            _, other_ov = count_overlaps(ws, we, other_ivs)
            regime = np.zeros(recs_s.size, dtype=np.int8)
            regime[other_ov] = 1
            regime[same_ov] = 2

            key = f"{host}:gpu{pgpu}"
            per_host_gpu_stats[key] = {
                "anchors": len(dedup_anchors),
                "total_records_file": int(n_rec),
                "steady_records": int(recs_s.size),
                "clean": summarize_subset(
                    copy_us,
                    tot_us,
                    snap_us,
                    p_bytes,
                    recs_s["total_pages"],
                    recs_s["total_rows"],
                    bw_tx,
                    regime == 0,
                ),
                "other_p_handoff": summarize_subset(
                    copy_us,
                    tot_us,
                    snap_us,
                    p_bytes,
                    recs_s["total_pages"],
                    recs_s["total_rows"],
                    bw_tx,
                    regime == 1,
                ),
                "same_p_handoff": summarize_subset(
                    copy_us,
                    tot_us,
                    snap_us,
                    p_bytes,
                    recs_s["total_pages"],
                    recs_s["total_rows"],
                    bw_tx,
                    regime == 2,
                ),
            }

            # Pick best zoom timeline candidate (the host:gpu with richest same_p overlaps in zoom window)
            rel_s_steady = (ws - t0_ns) / 1e9
            zmask = (rel_s_steady >= args.zoom_start_s) & (
                rel_s_steady < args.zoom_start_s + args.zoom_dur_s
            )
            z_same = int(np.sum(zmask & (regime == 2)))
            if z_same > 0 and (
                zoom_candidate is None or z_same > zoom_candidate["z_same"]
            ):
                zoom_candidate = {
                    "key": key,
                    "z_same": z_same,
                    "rel_s": rel_s_steady[zmask],
                    "copy_us": copy_us[zmask],
                    "bw_tx": bw_tx[zmask],
                    "bytes": p_bytes[zmask],
                    "regime": regime[zmask],
                    "same_ivs": [
                        ((s - t0_ns) / 1e9, (e - t0_ns) / 1e9)
                        for s, e in same_ivs
                        if (e - t0_ns) / 1e9 >= args.zoom_start_s
                        and (s - t0_ns) / 1e9 <= args.zoom_start_s + args.zoom_dur_s
                    ],
                }

            all_copy_us.append(copy_us)
            all_tot_us.append(tot_us)
            all_snap_us.append(snap_us)
            all_bytes.append(p_bytes)
            all_pages.append(recs_s["total_pages"])
            all_rows.append(recs_s["total_rows"])
            all_bw.append(bw_tx)
            all_regime.append(regime)
            all_same_cnt.append(same_cnt)
            all_wall_start.append(ws)
            all_dispatch.append(recs_s["dispatch_mode"])

    if not all_copy_us:
        raise SystemExit("No NVLS trace records found!")

    copy_us = np.concatenate(all_copy_us)
    tot_us = np.concatenate(all_tot_us)
    snap_us = np.concatenate(all_snap_us)
    p_bytes = np.concatenate(all_bytes)
    pages = np.concatenate(all_pages)
    rows = np.concatenate(all_rows)
    bw_tx = np.concatenate(all_bw)
    regime = np.concatenate(all_regime)
    same_cnt = np.concatenate(all_same_cnt)
    dispatch = np.concatenate(all_dispatch)

    mc_mask = dispatch == 0
    overall = {
        "window_s": [args.steady_start_s, args.steady_end_s],
        "total_rounds": int(copy_us.size),
        "multicast_rounds": int(mc_mask.sum()),
        "unicast_rounds": int((~mc_mask).sum()),
        "regime_counts": {
            "clean": int((regime == 0).sum()),
            "other_p_handoff": int((regime == 1).sum()),
            "same_p_handoff": int((regime == 2).sum()),
        },
        "regime_share_pct": {
            "clean": float((regime == 0).mean() * 100.0),
            "other_p_handoff": float((regime == 1).mean() * 100.0),
            "same_p_handoff": float((regime == 2).mean() * 100.0),
        },
        "all": summarize_subset(
            copy_us, tot_us, snap_us, p_bytes, pages, rows, bw_tx, np.ones_like(mc_mask)
        ),
        "clean": summarize_subset(
            copy_us, tot_us, snap_us, p_bytes, pages, rows, bw_tx, regime == 0
        ),
        "other_p_handoff": summarize_subset(
            copy_us, tot_us, snap_us, p_bytes, pages, rows, bw_tx, regime == 1
        ),
        "same_p_handoff": summarize_subset(
            copy_us, tot_us, snap_us, p_bytes, pages, rows, bw_tx, regime == 2
        ),
    }

    # Payload-size stratified comparison (removes batch/miss-count confounding!)
    buckets = [
        ("<64 KiB", 0, 64 * 1024),
        ("64-128 KiB", 64 * 1024, 128 * 1024),
        ("128-256 KiB", 128 * 1024, 256 * 1024),
        ("256-512 KiB", 256 * 1024, 512 * 1024),
        ("512-1024 KiB", 512 * 1024, 1024 * 1024),
        (">=1024 KiB", 1024 * 1024, 1 << 40),
    ]
    stratified = {}
    for label, lo, hi in buckets:
        bmask = (p_bytes >= lo) & (p_bytes < hi)
        stratified[label] = {
            "all": summarize_subset(
                copy_us, tot_us, snap_us, p_bytes, pages, rows, bw_tx, bmask
            ),
            "clean": summarize_subset(
                copy_us,
                tot_us,
                snap_us,
                p_bytes,
                pages,
                rows,
                bw_tx,
                bmask & (regime == 0),
            ),
            "other_p_handoff": summarize_subset(
                copy_us,
                tot_us,
                snap_us,
                p_bytes,
                pages,
                rows,
                bw_tx,
                bmask & (regime == 1),
            ),
            "same_p_handoff": summarize_subset(
                copy_us,
                tot_us,
                snap_us,
                p_bytes,
                pages,
                rows,
                bw_tx,
                bmask & (regime == 2),
            ),
        }

    # IPC warm handoff summary in steady window
    steady_ipc = [
        r
        for r in ipc_summary_rows
        if args.steady_start_s <= (r["w0"] - t0_ns) / 1e9 < args.steady_end_s
    ]
    ipc_stats = {}
    if steady_ipc:
        gpu_ms = np.array([r["gpu_ms"] for r in steady_ipc], dtype=np.float64)
        wall_ms = np.array([r["wall_ms"] for r in steady_ipc], dtype=np.float64)
        mb = np.array([r["bytes"] / (1024 * 1024) for r in steady_ipc], dtype=np.float64)
        bw = np.array(
            [r["bytes"] / max(r["gpu_ms"] * 1e6, 1.0) for r in steady_ipc],
            dtype=np.float64,
        )
        ipc_stats = {
            "count_rank_transfers": len(steady_ipc),
            "gpu_ms": pcts(gpu_ms),
            "wall_ms": pcts(wall_ms),
            "mb": pcts(mb),
            "per_rank_bw_gbs": pcts(bw),
        }

    out_prefix = (
        Path(args.out_prefix)
        if args.out_prefix
        else (case_dir / "nvls_handoff_breakdown")
    )
    summary = {
        "overall": overall,
        "stratified_by_payload": stratified,
        "ipc_warm_steady": ipc_stats,
        "per_host_gpu": per_host_gpu_stats,
    }
    json_path = Path(f"{out_prefix}.json")
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote summary JSON: {json_path}")

    # --- Plot 4-panel breakdown figure ---
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=150)
    colors = {0: "#2b6cb0", 1: "#d69e2e", 2: "#c53030"}
    labels = {
        0: f"Clean (No Handoff, n={overall['regime_counts']['clean']:,})",
        1: f"Other-P Handoff (n={overall['regime_counts']['other_p_handoff']:,})",
        2: f"Same-P Handoff (n={overall['regime_counts']['same_p_handoff']:,})",
    }

    # Panel A: CDF of copy_us across regimes
    ax = axes[0, 0]
    xmax = float(np.percentile(copy_us, 99.5)) * 1.15
    for r_id in (0, 1, 2):
        vals = np.sort(copy_us[regime == r_id])
        if vals.size == 0:
            continue
        y = np.linspace(0, 100, vals.size)
        step = max(1, vals.size // 4000)
        ax.plot(
            vals[::step],
            y[::step],
            color=colors[r_id],
            lw=2.0,
            label=labels[r_id],
        )
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 100.5)
    ax.set_xlabel("NVLS Persistent Fetch Copy Time (us)")
    ax.set_ylabel("CDF (%)")
    ax.set_title("A. Per-Round Miss-Token Copy Latency CDF by Handoff Regime")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel B: Stratified copy_us (P50 & P99) by payload size bucket
    ax = axes[0, 1]
    b_labels = [b[0] for b in buckets]
    x = np.arange(len(b_labels))
    w = 0.25
    for idx_r, (r_name, r_col, r_lbl) in enumerate(
        [
            ("clean", colors[0], "Clean"),
            ("other_p_handoff", colors[1], "Other-P Handoff"),
            ("same_p_handoff", colors[2], "Same-P Handoff"),
        ]
    ):
        p50s = [
            stratified[bl][r_name]["copy_us"]["p50"]
            if stratified[bl][r_name]["n"] >= 20
            else 0.0
            for bl in b_labels
        ]
        p99s = [
            stratified[bl][r_name]["copy_us"]["p99"]
            if stratified[bl][r_name]["n"] >= 20
            else 0.0
            for bl in b_labels
        ]
        ax.bar(
            x + (idx_r - 1) * w,
            p50s,
            width=w,
            color=r_col,
            alpha=0.85,
            label=f"{r_lbl} P50",
        )
        ax.plot(
            x + (idx_r - 1) * w,
            p99s,
            marker="o",
            ls="--",
            color=r_col,
            ms=5,
            lw=1.3,
            label=f"{r_lbl} P99",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(b_labels, rotation=18, fontsize=8.5)
    ax.set_ylabel("Copy Time (us)")
    ax.set_title("B. Payload-Stratified Copy Latency (P50 bars, P99 markers)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2)

    # Panel C: Bandwidth (GB/s & % of 450 GB/s) vs Payload Size by Regime
    ax = axes[1, 0]
    for r_id, r_name in [(0, "clean"), (1, "other_p_handoff"), (2, "same_p_handoff")]:
        bws = [
            stratified[bl][r_name]["bw_tx_weighted_gbs"]
            if stratified[bl][r_name]["n"] >= 20
            else np.nan
            for bl in b_labels
        ]
        ax.plot(
            x,
            bws,
            marker="s",
            lw=2.2,
            ms=6,
            color=colors[r_id],
            label=f"{r_name} (weighted TX GB/s)",
        )
    ax.axhline(
        NVLINK_EMPIRICAL_GBS,
        color="#4a5568",
        ls=":",
        lw=1.2,
        label=f"Empirical NV18 ceiling ({NVLINK_EMPIRICAL_GBS:.0f} GB/s)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(b_labels, rotation=18, fontsize=8.5)
    ax.set_ylabel("Physical NVLink TX Bandwidth (GB/s)")
    ax.set_title("C. Bytes-Weighted Physical TX Bandwidth vs Payload Size")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    y0, y1 = ax.get_ylim()
    ax2.set_ylim(y0 / NVLINK_THEORETICAL_GBS * 100.0, y1 / NVLINK_THEORETICAL_GBS * 100.0)
    ax2.set_ylabel("NVLink TX Utilization (% of 450 GB/s)")
    ax.legend(fontsize=8.0, loc="upper left")

    # Panel D: High-res timeline on zoom_candidate P GPU
    ax = axes[1, 1]
    if zoom_candidate is not None:
        zs = zoom_candidate["rel_s"]
        zc = zoom_candidate["copy_us"]
        zr = zoom_candidate["regime"]
        # Shade same_p IPC handoff intervals
        first_span = True
        for s_iv, e_iv in zoom_candidate["same_ivs"]:
            ax.axvspan(
                s_iv,
                e_iv,
                color="#feb2b2",
                alpha=0.35,
                label="Same-P IPC Handoff active" if first_span else None,
            )
            first_span = False
        for r_id, lbl in [(0, "Clean"), (1, "Other-P"), (2, "Same-P")]:
            m = zr == r_id
            if np.any(m):
                ax.scatter(
                    zs[m],
                    zc[m],
                    s=4,
                    alpha=0.55,
                    color=colors[r_id],
                    label=lbl,
                    rasterized=True,
                )
        ax.set_ylim(0, float(np.percentile(zc, 99.8)) * 1.2)
        ax.set_xlabel("Elapsed Time in Run (s)")
        ax.set_ylabel("Copy Time (us)")
        ax.set_title(
            f"D. 60s Steady-State Timeline ({zoom_candidate['key']})"
        )
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.0, loc="upper right", markerscale=2.5)
    else:
        ax.text(0.5, 0.5, "No zoom window overlaps", ha="center", va="center")

    fig.suptitle(
        f"Mistral-4 2P2D UKV (P=12, Opt v1) — P-Side NVLS Persistent Fetch Breakdown "
        f"[{args.steady_start_s:.0f}, {args.steady_end_s:.0f})s",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    png_path = Path(f"{out_prefix}.png")
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Wrote figure: {png_path}")

    # Console summary table
    print("\n=== OVERALL STEADY-STATE BREAKDOWN ===")
    for k in ("all", "clean", "other_p_handoff", "same_p_handoff"):
        st = overall[k]
        if st["n"] == 0:
            continue
        print(
            f"{k:16s} n={st['n']:8d} | "
            f"copy_us p50={st['copy_us']['p50']:5.1f} p90={st['copy_us']['p90']:5.1f} "
            f"p99={st['copy_us']['p99']:6.1f} max={st['copy_us']['max']:7.1f} | "
            f"rows/pg={st['rows_per_page_mean']:.2f} | "
            f"BW_tx_wt={st['bw_tx_weighted_gbs']:6.1f} GB/s "
            f"({st['util_450_pct_weighted']:4.1f}% of 450, {st['util_373_pct_weighted']:4.1f}% of 373)"
        )
    print("\n=== PAYLOAD-STRATIFIED (Clean vs Same-P Handoff) ===")
    for bl in b_labels:
        sc = stratified[bl]["clean"]
        ss = stratified[bl]["same_p_handoff"]
        if sc["n"] == 0 or ss["n"] == 0:
            continue
        ratio_p50 = ss["copy_us"]["p50"] / max(sc["copy_us"]["p50"], 1e-6)
        ratio_p99 = ss["copy_us"]["p99"] / max(sc["copy_us"]["p99"], 1e-6)
        print(
            f"{bl:13s} | clean(n={sc['n']:7d}): p50={sc['copy_us']['p50']:5.1f}us p99={sc['copy_us']['p99']:5.1f}us BW={sc['bw_tx_weighted_gbs']:5.1f}GB/s "
            f"| same_p(n={ss['n']:6d}): p50={ss['copy_us']['p50']:5.1f}us ({ratio_p50:.2f}x) p99={ss['copy_us']['p99']:5.1f}us ({ratio_p99:.2f}x) BW={ss['bw_tx_weighted_gbs']:5.1f}GB/s"
        )


if __name__ == "__main__":
    main()
