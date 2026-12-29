#!/usr/bin/env python3
"""Mistral-Large-4-1T-A52B-NVFP4 (72L, PP 35+37) NVLS v4 torch.profiler deep dissector.

Dissects both PP0 (35L: 25 own-idx + 10 shared-idx, 35 own-KV) and
PP1 (37L: 1 anchor L35 + 9 idx-leaders + 18 shared-idx + 9 KV-sharing -> L35)
across TP0 (NVLS v4 Leader) and TP1 (NVLS v4 Slave):
  1. Macro step period, GPU busy/idle union, PP0 vs PP1 balance (SendRecv wait).
  2. PP0 NCCL pp_sampled_tokens Broadcast SM contention (mb=0 vs steady-state).
  3. Kernel-family GPU time breakdown (ms/mb & ms/tok).
  4. Per-layer-type (5 structural buckets) UKV NVLS v4 exposed overhead:
     - DPM total vs critical-path exposed (beyond parallel ConcatMLAQ)
     - FlashMLA_fwd duration vs low-miss compute floor (exposed peer-fetch wait)
     - ukv_tokbuf_fill total vs critical-path exposed (beyond parallel AllReduce+QK)
     - Indexer (MQA logits + cooperative_topk + p2p_bcast_send/recv)
  5. Per-layer table across all 72 layers + P-side [ukv-nvls-stats] correlation.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

# Mistral-Large-4 exact 72-layer structural map
# PP0: L00..L34 (35 layers)
PP0_OWN_IDX = set(range(0, 17)) | {19, 20, 23, 24, 27, 28, 31, 32}  # 25 layers
PP0_SHARED_IDX = set(range(0, 35)) - PP0_OWN_IDX  # 10 layers

# PP1: L35..L71 (37 layers)
PP1_ANCHOR = {35}  # 1 layer (own-idx, own-KV, anchor for 9 KV-sharing layers)
PP1_KV_SHARING = {39, 43, 47, 51, 55, 59, 63, 67, 71}  # 9 layers (own-idx, shared-KV -> L35)
PP1_IDX_LEADERS = {36, 40, 44, 48, 52, 56, 60, 64, 68}  # 9 layers (own-idx, own-KV)
PP1_SHARED_IDX = set(range(35, 72)) - PP1_ANCHOR - PP1_KV_SHARING - PP1_IDX_LEADERS  # 18 layers


def layer_bucket(gl: int) -> str:
    if gl < 35:
        return "PP0_own_idx_own_kv" if gl in PP0_OWN_IDX else "PP0_shared_idx_own_kv"
    if gl == 35:
        return "PP1_anchor_L35"
    if gl in PP1_IDX_LEADERS:
        return "PP1_own_idx_own_kv"
    if gl in PP1_SHARED_IDX:
        return "PP1_shared_idx_own_kv"
    if gl in PP1_KV_SHARING:
        return "PP1_own_idx_shared_kv"
    return "unknown"


def has_indexer(gl: int) -> bool:
    if gl < 35:
        return gl in PP0_OWN_IDX
    return gl in (PP1_ANCHOR | PP1_IDX_LEADERS | PP1_KV_SHARING)


def shares_kv(gl: int) -> bool:
    return gl in PP1_KV_SHARING


def load_gpu_events(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    evs = data.get("traceEvents", []) if isinstance(data, dict) else data
    gpu_cats = {"kernel", "gpu_memcpy", "gpu_memset"}
    out = [
        e
        for e in evs
        if e.get("ph") == "X"
        and float(e.get("dur", 0.0)) > 0
        and str(e.get("cat", "")).lower() in gpu_cats
    ]
    out.sort(key=lambda e: (e["ts"], -e["dur"]))
    return out


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    intervals.sort()
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        ls, le = merged[-1]
        if s <= le:
            if e > le:
                merged[-1] = (ls, e)
        else:
            merged.append((s, e))
    return merged


def classify_family(name: str, cat: str) -> str:
    nl = name.lower()
    cl = cat.lower()
    if "memcpy" in cl or "memcpy" in nl:
        return "Memcpy"
    if "memset" in cl or "memset" in nl:
        return "Memset"
    if "ukv_detect_publish_map" in nl:
        return "UKV_DPM"
    if "ukv_tokbuf_fill" in nl:
        return "UKV_TokbufFill"
    if "ukv_p2p_bcast" in nl:
        return "UKV_P2P_Bcast"
    if any(k in nl for k in ("ukv_", "unified_kv", "peer_fetch", "writeback")):
        return "UKV_Other"
    if "nccldevkernel_sendrecv" in nl:
        return "NCCL_PP_SendRecv"
    if "nccldevkernel_broadcast" in nl:
        return "NCCL_PP_Broadcast"
    if any(k in nl for k in ("allreduce", "all_reduce", "nccl")):
        return "NCCL_TP_AllReduce"
    if "flash_fwd_splitkv_mla" in nl:
        return "FlashMLA_Sparse"
    if "flash_fwd_mla_combine" in nl:
        return "FlashMLA_Combine"
    if any(k in nl for k in ("paged_mqa_logits", "cooperative_topk", "_indexer_", "indexer_k_quant")):
        return "Indexer_MQA_TopK"
    if any(k in nl for k in ("humming<", "topkgating", "moe_align", "moe_")):
        return "Humming_MoE"
    if "concat_and_cache_ds_mla" in nl or "concatmlaq" in nl:
        return "KV_Write_ConcatQ"
    if "deep_gemm" in nl:
        return "DeepGEMM_Dense"
    if any(k in nl for k in ("nvjet", "cutlass", "cublas", "splitkreduce", "gemm")):
        return "cuBLAS_GEMM"
    return "Norm_RoPE_Quant_Elem"


def analyze_rank(path: Path, pp_stage: int, tp_rank: int) -> dict[str, Any]:
    k = load_gpu_events(path)
    n_layers = 35 if pp_stage == 0 else 37
    l_offset = 0 if pp_stage == 0 else 35

    mla = [e for e in k if "flash_fwd_splitkv_mla" in e["name"].lower()]
    dpm = [e for e in k if "ukv_detect_publish_map" in e["name"].lower()]
    tbf = [e for e in k if "ukv_tokbuf_fill" in e["name"].lower()]
    combine = [e for e in k if "flash_fwd_mla_combine" in e["name"].lower()]
    concat_q = [e for e in k if "concatmlaq" in e["name"].lower()]
    concat_kv = [e for e in k if "concat_and_cache_ds_mla" in e["name"].lower()]
    mqa = [e for e in k if "paged_mqa_logits<" in e["name"].lower()]
    topk = [e for e in k if "cooperative_topk" in e["name"].lower()]
    bcast = [e for e in k if "ukv_p2p_bcast" in e["name"].lower()]
    sendrecv = [e for e in k if "nccldevkernel_sendrecv" in e["name"].lower()]
    pp_bcast = [e for e in k if "nccldevkernel_broadcast" in e["name"].lower()]

    n_mb = len(mla) // n_layers
    assert len(dpm) == len(mla), f"DPM {len(dpm)} != MLA {len(mla)}"
    assert len(tbf) == len(mla), f"TBF {len(tbf)} != MLA {len(mla)}"

    # Use steady-state microbatches [2, n_mb - 1)
    mb_lo = 2
    mb_hi = max(mb_lo + 1, n_mb - 1)
    n_mb_win = mb_hi - mb_lo

    # Exact microbatch boundaries using L0 (or L35) FlashMLA start timestamps
    mb_starts = [mla[mb * n_layers]["ts"] for mb in range(mb_lo, mb_hi + 1)]
    win_start = mb_starts[0]
    win_end = mb_starts[-1]
    win_ms = (win_end - win_start) / 1000.0
    mb_gaps_ms = [(b - a) / 1000.0 for a, b in zip(mb_starts[:-1], mb_starts[1:])]
    mb_period_ms = win_ms / n_mb_win
    tok_period_ms = 2.0 * mb_period_ms

    win_k = [e for e in k if win_start <= e["ts"] < win_end]
    # GPU busy union: all kernels, and excluding NCCL PP wait kernels
    all_union_ms = sum(e - s for s, e in merge_intervals([(x["ts"], x["ts"] + x["dur"]) for x in win_k])) / 1000.0
    comp_union_ms = sum(
        e - s
        for s, e in merge_intervals(
            [
                (x["ts"], x["ts"] + x["dur"])
                for x in win_k
                if classify_family(x["name"], str(x.get("cat", "")))
                not in ("NCCL_PP_SendRecv", "NCCL_PP_Broadcast")
            ]
        )
    ) / 1000.0

    # Family sums
    fam_us: dict[str, float] = defaultdict(float)
    fam_cnt: dict[str, int] = defaultdict(int)
    for e in win_k:
        f = classify_family(e["name"], str(e.get("cat", "")))
        fam_us[f] += e["dur"]
        fam_cnt[f] += 1
    families = {
        f: {
            "ms_per_mb": round(us / 1000.0 / n_mb_win, 3),
            "ms_per_tok": round(2.0 * us / 1000.0 / n_mb_win, 3),
            "calls_per_mb": round(fam_cnt[f] / n_mb_win, 2),
        }
        for f, us in sorted(fam_us.items(), key=lambda x: -x[1])
    }

    # Indexer & bcast mapping per layer
    idx_layers = [l for l in range(n_layers) if has_indexer(l + l_offset)]
    n_idx = len(idx_layers)
    idx_pos_map = {l: i for i, l in enumerate(idx_layers)}

    # Build quick lookup for ConcatMLAQ end time right before each layer's FlashMLA
    # and for all non-TBF kernels right around TBF to measure true TBF exposed time.
    # For each layer l in mb, find ConcatMLAQ in [dpm_start - 10, mla_start + 5]
    # and find concurrent kernels overlapping TBF on other streams.
    import bisect
    all_ts = [e["ts"] for e in k]

    per_layer: list[dict[str, Any]] = []
    bucket_agg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for l in range(n_layers):
        gl = l + l_offset
        bkt = layer_bucket(gl)
        dpm_durs = []
        dpm_exposed = []
        mla_durs = []
        comb_durs = []
        tbf_durs = []
        tbf_exposed = []
        mqa_durs = []
        topk_durs = []
        bcast_durs = []
        dpm_after_bcast = []
        concat_span_durs = []

        for mb in range(mb_lo, mb_hi):
            idx = mb * n_layers + l
            e_dpm = dpm[idx]
            e_mla = mla[idx]
            e_comb = combine[idx]
            e_tbf = tbf[idx]

            dpm_s, dpm_e = e_dpm["ts"], e_dpm["ts"] + e_dpm["dur"]
            mla_s, mla_e = e_mla["ts"], e_mla["ts"] + e_mla["dur"]
            tbf_s, tbf_e = e_tbf["ts"], e_tbf["ts"] + e_tbf["dur"]

            dpm_durs.append(e_dpm["dur"])
            mla_durs.append(e_mla["dur"])
            comb_durs.append(e_comb["dur"])
            tbf_durs.append(e_tbf["dur"])

            # Find ConcatMLAQ + concat_and_cache running in parallel with DPM
            lo_i = bisect.bisect_left(all_ts, dpm_s - 25.0)
            hi_i = bisect.bisect_right(all_ts, mla_s + 5.0)
            cq_ends = [
                k[j]["ts"] + k[j]["dur"]
                for j in range(lo_i, hi_i)
                if "concatmlaq" in k[j]["name"].lower() and k[j]["ts"] >= dpm_s - 15.0
            ]
            if cq_ends:
                cq_end = max(cq_ends)
                # Net critical-path time added by DPM beyond ConcatMLAQ completion
                # (relative to the parallel attention-prep branch)
                dpm_exp = max(0.0, dpm_e - cq_end)
                concat_span_durs.append(max(0.0, cq_end - dpm_s))
            else:
                dpm_exp = e_dpm["dur"]
            dpm_exposed.append(dpm_exp)

            # TBF exposed time: find all OTHER-stream non-NCCL-PP-bcast kernels active during [tbf_s, tbf_e]
            tbf_tid = e_tbf.get("tid")
            tlo = bisect.bisect_left(all_ts, tbf_s - 500.0)
            thi = bisect.bisect_right(all_ts, tbf_e + 5.0)
            other_iv = []
            for j in range(tlo, thi):
                ej = k[j]
                if ej.get("tid") == tbf_tid:
                    continue
                if "nccldevkernel_broadcast" in ej["name"].lower():
                    continue
                s2 = max(tbf_s, ej["ts"])
                e2 = min(tbf_e, ej["ts"] + ej["dur"])
                if e2 > s2:
                    other_iv.append((s2, e2))
            covered = sum(en - st for st, en in merge_intervals(other_iv))
            tbf_exposed.append(max(0.0, e_tbf["dur"] - covered))

            if l in idx_pos_map:
                ip = mb * n_idx + idx_pos_map[l]
                if len(mqa) == n_mb * n_idx:
                    mqa_durs.append(mqa[ip]["dur"])
                if len(topk) == n_mb * n_idx:
                    topk_durs.append(topk[ip]["dur"])
                if len(bcast) == n_mb * n_idx:
                    eb = bcast[ip]
                    bcast_durs.append(eb["dur"])
                    # On TP1, active DPM after bcast_recv ends:
                    dpm_after_bcast.append(max(0.0, dpm_e - (eb["ts"] + eb["dur"])))

        row = {
            "layer": gl,
            "bucket": bkt,
            "has_idx": has_indexer(gl),
            "shares_kv": shares_kv(gl),
            "dpm_med": round(statistics.median(dpm_durs), 2),
            "dpm_exp_med": round(statistics.median(dpm_exposed), 2),
            "concat_par_med": round(statistics.median(concat_span_durs), 2) if concat_span_durs else 0.0,
            "mla_med": round(statistics.median(mla_durs), 2),
            "mla_mean": round(statistics.mean(mla_durs), 2),
            "mla_p90": round(sorted(mla_durs)[int(0.9 * len(mla_durs))], 2),
            "comb_med": round(statistics.median(comb_durs), 2),
            "tbf_med": round(statistics.median(tbf_durs), 2),
            "tbf_exp_med": round(statistics.median(tbf_exposed), 2),
            "mqa_med": round(statistics.median(mqa_durs), 2) if mqa_durs else 0.0,
            "topk_med": round(statistics.median(topk_durs), 2) if topk_durs else 0.0,
            "bcast_med": round(statistics.median(bcast_durs), 2) if bcast_durs else 0.0,
            "dpm_after_bcast_med": round(statistics.median(dpm_after_bcast), 2) if dpm_after_bcast else 0.0,
        }
        per_layer.append(row)
        for metric_k in (
            "dpm_med", "dpm_exp_med", "concat_par_med", "mla_med", "mla_mean",
            "tbf_med", "tbf_exp_med", "mqa_med", "topk_med", "bcast_med", "dpm_after_bcast_med",
        ):
            bucket_agg[bkt][metric_k].append(row[metric_k])

    # Estimate low-miss FlashMLA compute floor on this stage (5th percentile / min of layer medians)
    all_mla_meds = sorted(r["mla_med"] for r in per_layer)
    mla_floor = round(statistics.median(all_mla_meds[:4]), 2)  # median of 4 fastest layers

    buckets_summary = {}
    for bkt, mdict in bucket_agg.items():
        cnt = len(mdict["mla_med"])
        mean_mla = statistics.mean(mdict["mla_mean"])
        exposed_fetch_in_mla = max(0.0, mean_mla - mla_floor)
        buckets_summary[bkt] = {
            "n_layers": cnt,
            "dpm_us_mean": round(statistics.mean(mdict["dpm_med"]), 2),
            "dpm_exp_us_mean": round(statistics.mean(mdict["dpm_exp_med"]), 2),
            "concat_par_us_mean": round(statistics.mean(mdict["concat_par_med"]), 2),
            "mla_us_mean": round(mean_mla, 2),
            "mla_us_min": round(min(mdict["mla_med"]), 2),
            "mla_us_max": round(max(mdict["mla_med"]), 2),
            "mla_excess_over_floor_us": round(exposed_fetch_in_mla, 2),
            "tbf_us_mean": round(statistics.mean(mdict["tbf_med"]), 2),
            "tbf_exp_us_mean": round(statistics.mean(mdict["tbf_exp_med"]), 2),
            "mqa_us_mean": round(statistics.mean(mdict["mqa_med"]), 2),
            "topk_us_mean": round(statistics.mean(mdict["topk_med"]), 2),
            "bcast_us_mean": round(statistics.mean(mdict["bcast_med"]), 2),
            "dpm_after_bcast_us_mean": round(statistics.mean(mdict["dpm_after_bcast_med"]), 2),
            # Per-bucket contribution per token (2 microbatches * n_layers) in ms
            "dpm_exp_ms_per_tok": round(2.0 * cnt * statistics.mean(mdict["dpm_exp_med"]) / 1000.0, 3),
            "mla_excess_ms_per_tok": round(2.0 * cnt * exposed_fetch_in_mla / 1000.0, 3),
            "tbf_exp_ms_per_tok": round(2.0 * cnt * statistics.mean(mdict["tbf_exp_med"]) / 1000.0, 3),
        }

    # Check PP0 NCCL Broadcast contention: mb=0 vs steady-state mqa_logits
    mqa_mb0_med = 0.0
    mqa_ss_med = 0.0
    if len(mqa) == n_mb * n_idx and n_mb >= 4:
        mqa_mb0_med = round(statistics.median([mqa[i]["dur"] for i in range(n_idx)]), 2)
        mqa_ss_med = round(
            statistics.median([mqa[mb * n_idx + i]["dur"] for mb in range(mb_lo, mb_hi) for i in range(n_idx)]),
            2,
        )

    sr_win = [e["dur"] for e in sendrecv if win_start <= e["ts"] < win_end]
    pb_win = [e["dur"] for e in pp_bcast if win_start <= e["ts"] < win_end]

    tot_dpm_exp_tok = round(sum(b["dpm_exp_ms_per_tok"] for b in buckets_summary.values()), 3)
    tot_mla_exc_tok = round(sum(b["mla_excess_ms_per_tok"] for b in buckets_summary.values()), 3)
    tot_tbf_exp_tok = round(sum(b["tbf_exp_ms_per_tok"] for b in buckets_summary.values()), 3)

    return {
        "path": str(path),
        "pp_stage": pp_stage,
        "tp_rank": tp_rank,
        "n_layers": n_layers,
        "n_mb_total": n_mb,
        "n_mb_win": n_mb_win,
        "mb_period_ms": round(mb_period_ms, 3),
        "mb_period_med_ms": round(statistics.median(mb_gaps_ms), 3),
        "tok_period_ms": round(tok_period_ms, 3),
        "all_stream_busy_ms_per_tok": round(2.0 * all_union_ms / n_mb_win, 3),
        "compute_busy_ms_per_tok": round(2.0 * comp_union_ms / n_mb_win, 3),
        "compute_busy_pct": round(100.0 * comp_union_ms / max(1e-6, win_ms), 2),
        "sendrecv_med_us": round(statistics.median(sr_win), 1) if sr_win else 0.0,
        "sendrecv_ms_per_tok": round(2.0 * sum(sr_win) / 1000.0 / n_mb_win, 3) if sr_win else 0.0,
        "pp_bcast_med_ms": round(statistics.median(pb_win) / 1000.0, 3) if pb_win else 0.0,
        "mqa_mb0_med_us": mqa_mb0_med,
        "mqa_ss_med_us": mqa_ss_med,
        "mqa_sm_contention_ms_per_tok": round(
            2.0 * n_idx * max(0.0, mqa_ss_med - mqa_mb0_med) / 1000.0, 3
        ) if (mqa_mb0_med > 0 and mqa_ss_med > 0) else 0.0,
        "mla_compute_floor_us": mla_floor,
        "exposed_ukv_summary_ms_per_tok": {
            "dpm_exposed_ms": tot_dpm_exp_tok,
            "mla_excess_over_floor_ms": tot_mla_exc_tok,
            "tbf_exposed_ms": tot_tbf_exp_tok,
            "total_exposed_ms": round(tot_dpm_exp_tok + tot_mla_exc_tok + tot_tbf_exp_tok, 3),
        },
        "families": families,
        "buckets": buckets_summary,
        "per_layer": per_layer,
    }


def find_rank_trace(prof_dir: Path, host: str, rank: int) -> Path:
    pats = sorted(glob.glob(str(prof_dir / host / f"*rank{rank}*.pt.trace.json.gz")))
    if not pats:
        raise FileNotFoundError(f"No trace for rank{rank} under {prof_dir / host}")
    return Path(pats[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prof-dir", required=True, help="e.g. .../torch_profile/bs32")
    ap.add_argument("--host-a", default="28.12.26.57")
    ap.add_argument("--host-b", default="28.12.131.79")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    pd = Path(args.prof_dir)
    specs = [
        ("PP0_TP0", args.host_a, 0, 0, 0),
        ("PP0_TP1", args.host_a, 1, 0, 1),
        ("PP1_TP0", args.host_b, 4, 1, 0),
        ("PP1_TP1", args.host_b, 5, 1, 1),
    ]
    res = {}
    for lbl, host, rank, pp, tp in specs:
        p = find_rank_trace(pd, host, rank)
        print(f"Analyzing {lbl}: {p.name} ...", flush=True)
        res[lbl] = analyze_rank(p, pp_stage=pp, tp_rank=tp)

    Path(args.out_json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {args.out_json}\n")

    print("=== MACRO SUMMARY (ms / token step, 2 microbatches) ===")
    hdr = f"{'Metric':<32}" + "".join(f"{k:>14}" for k in res)
    print(hdr)
    print("-" * len(hdr))
    for mk in (
        "n_mb_win", "mb_period_ms", "tok_period_ms",
        "compute_busy_ms_per_tok", "compute_busy_pct",
        "sendrecv_med_us", "sendrecv_ms_per_tok", "pp_bcast_med_ms",
        "mqa_mb0_med_us", "mqa_ss_med_us", "mqa_sm_contention_ms_per_tok",
        "mla_compute_floor_us",
    ):
        print(f"{mk:<32}" + "".join(f"{str(res[k][mk]):>14}" for k in res))

    print("\n=== EXPOSED UKV NVLS v4 OVERHEAD SUMMARY (ms / token step) ===")
    for ek in ("dpm_exposed_ms", "mla_excess_over_floor_ms", "tbf_exposed_ms", "total_exposed_ms"):
        print(
            f"{ek:<32}"
            + "".join(f"{res[k]['exposed_ukv_summary_ms_per_tok'][ek]:>14.3f}" for k in res)
        )

    print("\n=== PER-BUCKET DISSECTION (TP0 Leader) ===")
    for lbl in ("PP0_TP0", "PP1_TP0"):
        print(f"\n--- {lbl} (MLA compute floor = {res[lbl]['mla_compute_floor_us']} us) ---")
        print(
            f"{'Bucket':<24} {'N':>3} {'DPM':>6} {'DPMexp':>7} {'MLA':>6} {'MLAexc':>7} "
            f"{'TBF':>6} {'TBFexp':>7} {'MQA':>6} {'TopK':>6} {'Bcast':>6} | "
            f"{'DPM_ms':>7} {'MLA_ms':>7} {'TBF_ms':>7}"
        )
        for bkt, b in res[lbl]["buckets"].items():
            print(
                f"{bkt:<24} {b['n_layers']:>3d} {b['dpm_us_mean']:>6.1f} {b['dpm_exp_us_mean']:>7.1f} "
                f"{b['mla_us_mean']:>6.1f} {b['mla_excess_over_floor_us']:>7.1f} "
                f"{b['tbf_us_mean']:>6.1f} {b['tbf_exp_us_mean']:>7.1f} "
                f"{b['mqa_us_mean']:>6.1f} {b['topk_us_mean']:>6.1f} {b['bcast_us_mean']:>6.1f} | "
                f"{b['dpm_exp_ms_per_tok']:>7.3f} {b['mla_excess_ms_per_tok']:>7.3f} {b['tbf_exp_ms_per_tok']:>7.3f}"
            )

    print("\n=== KERNEL FAMILIES (ms / token step) ===")
    all_fams = sorted({f for k in res for f in res[k]["families"]})
    print(f"{'Family':<24}" + "".join(f"{k:>14}" for k in res))
    for f in all_fams:
        print(
            f"{f:<24}"
            + "".join(f"{res[k]['families'].get(f, {}).get('ms_per_tok', 0.0):>14.3f}" for k in res)
        )


if __name__ == "__main__":
    main()
