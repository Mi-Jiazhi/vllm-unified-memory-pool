#!/usr/bin/env python3
"""Exact 4-System Decode Breakdown Analyzer + SOSP-Style Figure for Mistral-Large-4 (512K, bs=8, DSpark k=3).

Parses torch.profiler traces across ALL 8 Decode GPUs for each of the 4 systems:
  1. UnifiedKV (PP2xTP4, d_run=8)
  2. vLLM (PP2xTP4, d_run=3 capacity-capped)
  3. vLLM (DP8xEP8, d_run=8)
  4. HiSparse (DP8xEP8, d_run=8)

Computes per-decode-step (1 target + 3 DSpark draft tokens):
  - Exact step time (ms/step) and effective ITL (ms/tok)
  - Raw kernel GPU time per category (ms/step)
  - Sweep-line exposed critical-path wall-time per category (ms/step, summing to 100% of step time)
  - Overlapped/hidden GPU time per category (ms/step)
  - Saves JSON summary + publication-grade stacked bar comparison figure (PNG + PDF).
"""
from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/m4_512k_4sys_prof_20261203")
OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")

# Mutually-exclusive categories in priority order for sweep-line critical-path attribution
# (when side-stream async work overlaps with primary compute, primary compute owns the wall slice,
#  while non-overlapped side-stream tail is attributed to the side-stream category).
CATEGORIES = [
    "MoE (NVFP4)",
    "Attention (FlashMLA)",
    "Sparse Indexer",
    "Comm (TP/PP/EP)",
    "Linear & SharedExp",
    "UKV / HiSparse DataPlane",
    "DSpark & Norm/Quant/Misc",
    "GPU Idle / Host Gap",
]
CAT_PRIORITY = {c: i for i, c in enumerate(CATEGORIES)}


def classify_kernel(name: str, cat: str) -> str:
    nl = name.lower()
    # 1. UKV / HiSparse specialized memory-pool data plane
    if any(k in nl for k in (
        "ukv_detect_publish_map", "ukv_tokbuf_fill", "ukv_ipc_warm",
        "ukv_nvls", "ukv_peer", "ukv_p2p_allgather",
        "hisparse_", "gather_compact", "resolve_residency",
    )):
        return "UKV / HiSparse DataPlane"
    if cat == "gpu_memcpy" and ("htod" in nl or "dtoh" in nl):
        return "UKV / HiSparse DataPlane"

    # 2. MoE compute (Humming NVFP4 routed experts + gating/align/combine)
    if any(k in nl for k in (
        "humming", "moe_align_block_size", "moe_fused_mul_sum",
        "topkgating", "fused_moe", "grouped_topk", "moe_sum",
    )):
        return "MoE (NVFP4)"

    # 3. Attention (FlashMLA_Sparse + Combine)
    if any(k in nl for k in (
        "flash_fwd_splitkv_mla", "flash_fwd_mla_combine",
    )):
        return "Attention (FlashMLA)"

    # 4. Sparse Indexer (DSA MQA logits + TopK + indexer Q/K/RoPE)
    if any(k in nl for k in (
        "fp8_paged_mqa_logits", "cooperative_topk", "_indexer_q_kernel",
        "indexer_k", "sparse_attn_indexer",
    )):
        return "Sparse Indexer"

    # 5. Distributed Communication (TP AllReduce, PP SendRecv/Broadcast, EP AllGather/ReduceScatter)
    if any(k in nl for k in (
        "allreduce", "reducescatter", "allgather", "sendrecv",
        "nccldevkernel", "cross_device_reduce",
    )):
        return "Comm (TP/PP/EP)"

    # 6. Linear Projections & Shared Expert (DeepGEMM, cuBLASLt/nvjet, CUTLASS)
    if any(k in nl for k in (
        "deep_gemm::sm90_fp8_gemm", "nvjet_sm90", "splitkreduce",
        "ll_bf16_dotprod", "cutlass", "cublas", "gemm", "gemv",
    )):
        return "Linear & SharedExp"

    # 7. Everything else: DSpark draft attention/sampling, RMSNorm, FP8 quant, SiLU/act_and_mul, RoPE, copy
    return "DSpark & Norm/Quant/Misc"


def analyze_single_trace(trace_path: Path, n_moe_layers: int) -> dict:
    with gzip.open(trace_path, "rt") as f:
        evs = json.load(f).get("traceEvents", [])
    kernels = [
        e for e in evs
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
        and e.get("dur", 0.0) > 0.0
    ]
    if not kernels:
        raise RuntimeError(f"No GPU kernels in {trace_path}")

    # Count exact execution units (microbatches for PP2, full steps for DP8) via humming GEMM1 count / n_moe_layers
    humming_counts = defaultdict(int)
    for e in kernels:
        n = e.get("name", "")
        if "humming<" in n:
            humming_counts[n[:60]] += 1
    if not humming_counts:
        raise RuntimeError(f"No humming kernels found in {trace_path}")
    # First two shapes are gate_up and down (each called once per MoE layer per unit)
    max_h = max(humming_counts.values())
    n_units = max_h / float(n_moe_layers)

    t_min = min(e["ts"] for e in kernels)
    t_max = max(e["ts"] + e["dur"] for e in kernels)
    span_us = t_max - t_min

    # Raw kernel time per category
    raw_us = defaultdict(float)
    sub_us = defaultdict(float)
    points = []
    for e in kernels:
        s = e["ts"]
        en = s + e["dur"]
        cname = classify_kernel(e.get("name", ""), e.get("cat", ""))
        raw_us[cname] += e["dur"]
        # Fine sub-buckets for detailed commentary
        nl = e.get("name", "").lower()
        if "ukv_detect_publish_map" in nl:
            sub_us["ukv_dpm"] += e["dur"]
        elif "ukv_tokbuf_fill" in nl:
            sub_us["ukv_tokbuf"] += e["dur"]
        elif "ukv_p2p_allgather" in nl:
            sub_us["ukv_bsi_ag"] += e["dur"]
        elif "hisparse_resolve_residency" in nl:
            sub_us["hs_resolve"] += e["dur"]
        elif "hisparse_" in nl or (e.get("cat") == "gpu_memcpy" and ("htod" in nl or "dtoh" in nl)):
            sub_us["hs_pcie_other"] += e["dur"]
        elif "reducescatter" in nl:
            sub_us["ep_rs"] += e["dur"]
        elif "allgather" in nl and "nccl" in nl:
            sub_us["ep_ag"] += e["dur"]
        elif "allreduce" in nl:
            sub_us["tp_ar"] += e["dur"]
        elif "sendrecv" in nl or "broadcast" in nl:
            sub_us["pp_p2p"] += e["dur"]
        elif "flash_fwd_splitkv_mla" in nl:
            sub_us["mla_splitkv"] += e["dur"]
        elif "flash_fwd_mla_combine" in nl:
            sub_us["mla_combine"] += e["dur"]
        elif "fp8_paged_mqa_logits" in nl:
            sub_us["idx_logits"] += e["dur"]
        elif "cooperative_topk" in nl:
            sub_us["idx_topk"] += e["dur"]
        elif "6144u, 1536u" in e.get("name", "") and "deep_gemm" in nl:
            sub_us["shared_exp_down"] += e["dur"]
        elif "_fwd_grouped_kernel" in nl or "_topk_topp" in nl or "cunn_softmax" in nl or "scan_innermost" in nl:
            sub_us["dspark_draft_sample"] += e["dur"]

        points.append((s, 1, cname))
        points.append((en, -1, cname))

    # Sweep-line exact critical-path wall-time attribution (sums to exact span_us)
    points.sort(key=lambda x: (x[0], x[1]))
    active = defaultdict(int)
    cp_us = defaultdict(float)
    prev_t = t_min
    idx = 0
    n_pts = len(points)
    while idx < n_pts:
        cur_t = points[idx][0]
        dt = cur_t - prev_t
        if dt > 0:
            active_cats = [c for c, cnt in active.items() if cnt > 0]
            if not active_cats:
                cp_us["GPU Idle / Host Gap"] += dt
            else:
                winner = min(active_cats, key=lambda c: CAT_PRIORITY[c])
                cp_us[winner] += dt
        while idx < n_pts and points[idx][0] == cur_t:
            _, delta, cname = points[idx]
            active[cname] += delta
            idx += 1
        prev_t = cur_t

    scale = 1.0 / (n_units * 1000.0)  # convert total us -> ms per unit
    return {
        "file": trace_path.name,
        "n_units": n_units,
        "unit_ms": span_us * scale,
        "raw_ms": {c: raw_us.get(c, 0.0) * scale for c in CATEGORIES},
        "cp_ms": {c: cp_us.get(c, 0.0) * scale for c in CATEGORIES},
        "sub_ms": {k: v * scale for k, v in sub_us.items()},
    }


def aggregate_system(tag: str, mode: str) -> dict:
    sdir = ROOT / tag
    summary = json.loads((sdir / "summary.json").read_text())
    res = summary["result"]

    if mode in ("ukv", "nonukv"):
        # PP0 has 35 layers = 34 MoE + 1 Dense; PP1 has 37 layers = 37 MoE
        # One full request decode step = 1 PP0 microbatch + 1 PP1 microbatch
        pp0_files = sorted((sdir / "traces/bs8/pp0").glob("dp0_pp0_tp*.json.gz"))
        pp1_files = sorted((sdir / "traces/bs8/pp1").glob("dp0_pp1_tp*.json.gz"))
        pp0_res = [analyze_single_trace(p, 34) for p in pp0_files]
        pp1_res = [analyze_single_trace(p, 37) for p in pp1_files]

        raw_ms = {c: float(np.mean([r["raw_ms"][c] for r in pp0_res]) + np.mean([r["raw_ms"][c] for r in pp1_res])) for c in CATEGORIES}
        cp_ms = {c: float(np.mean([r["cp_ms"][c] for r in pp0_res]) + np.mean([r["cp_ms"][c] for r in pp1_res])) for c in CATEGORIES}
        all_subs = set().union(*(r["sub_ms"].keys() for r in pp0_res + pp1_res))
        sub_ms = {k: float(np.mean([r["sub_ms"].get(k, 0.0) for r in pp0_res]) + np.mean([r["sub_ms"].get(k, 0.0) for r in pp1_res])) for k in all_subs}
        step_ms = float(np.mean([r["unit_ms"] for r in pp0_res]) + np.mean([r["unit_ms"] for r in pp1_res]))
        stage_info = {
            "pp0_mb_ms": round(float(np.mean([r["unit_ms"] for r in pp0_res])), 3),
            "pp1_mb_ms": round(float(np.mean([r["unit_ms"] for r in pp1_res])), 3),
            "pp0_n_mb": round(float(np.mean([r["n_units"] for r in pp0_res])), 1),
            "pp1_n_mb": round(float(np.mean([r["n_units"] for r in pp1_res])), 1),
        }
    else:
        # PP1 x DP8+EP8: 72 layers = 71 MoE + 1 Dense
        dp_files = sorted((sdir / "traces/bs8/dp8").glob("bs8_dp*_rank0.*.json.gz"))
        dp_res = [analyze_single_trace(p, 71) for p in dp_files]
        raw_ms = {c: float(np.mean([r["raw_ms"][c] for r in dp_res])) for c in CATEGORIES}
        cp_ms = {c: float(np.mean([r["cp_ms"][c] for r in dp_res])) for c in CATEGORIES}
        all_subs = set().union(*(r["sub_ms"].keys() for r in dp_res))
        sub_ms = {k: float(np.mean([r["sub_ms"].get(k, 0.0) for r in dp_res])) for k in all_subs}
        step_ms = float(np.mean([r["unit_ms"] for r in dp_res]))
        stage_info = {
            "n_ranks": len(dp_res),
            "step_ms_min_max": [round(min(r["unit_ms"] for r in dp_res), 3), round(max(r["unit_ms"] for r in dp_res), 3)],
            "n_steps": round(float(np.mean([r["n_units"] for r in dp_res])), 1),
        }

    return {
        "tag": tag,
        "mode": mode,
        "clean_metrics": {
            "d_run": res["actual_d_running"],
            "d_wait": res["d_waiting"],
            "capacity_capped": res["capacity_capped"],
            "gen_tok_s": res["d_gen_tok_s"],
            "eff_itl_ms": res["eff_itl_ms"],
            "accept_len": res["accept_len"],
            "clean_step_ms": res["est_step_ms"],
            "d_kv_mean_pct": res["d_kv_mean_pct"],
            "d_kv_max_pct": res["d_kv_max_pct"],
        },
        "trace_step_ms": round(step_ms, 3),
        "stage_info": stage_info,
        "cp_ms": {k: round(v, 3) for k, v in cp_ms.items()},
        "raw_ms": {k: round(v, 3) for k, v in raw_ms.items()},
        "overlap_hidden_ms": {k: round(max(raw_ms[k] - cp_ms[k], 0.0), 3) for k in CATEGORIES if k != "GPU Idle / Host Gap"},
        "sub_ms": {k: round(v, 3) for k, v in sorted(sub_ms.items())},
    }


def plot_breakdown(results: list[dict]) -> None:
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 10.2,
        "axes.labelsize": 10.4,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.9,
        "axes.linewidth": 1.05,
        "axes.edgecolor": "#000000",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    LABELS = [
        "UnifiedKV\n(Opt v1)\nbs=8",
        "UnifiedKV\n(Opt A)\nbs=8",
        "vLLM\n(PP2×TP4)\nbs=3 (cap)",
        "vLLM\n(DP8×EP8)\nbs=8",
        "HiSparse\n(DP8×EP8)\nbs=8",
    ]
    COLORS = {
        "MoE (NVFP4)":              "#1f77b4",
        "Linear & SharedExp":       "#6baed6",
        "Comm (TP/PP/EP)":          "#ff7f0e",
        "Attention (FlashMLA)":     "#2ca02c",
        "Sparse Indexer":           "#98df8a",
        "UKV / HiSparse DataPlane": "#d62728",
        "DSpark & Norm/Quant/Misc": "#9467bd",
        "GPU Idle / Host Gap":      "#cccccc",
    }
    PLOT_ORDER = [
        "MoE (NVFP4)",
        "Linear & SharedExp",
        "Comm (TP/PP/EP)",
        "Attention (FlashMLA)",
        "Sparse Indexer",
        "UKV / HiSparse DataPlane",
        "DSpark & Norm/Quant/Misc",
        "GPU Idle / Host Gap",
    ]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.4, 3.65), dpi=300)
    x = np.arange(len(results), dtype=float)
    w = 0.54

    # (a) Exposed Critical-Path Step Breakdown (ms/step, sums to 100% of step time)
    bottom0 = np.zeros(len(results))
    for cat in PLOT_ORDER:
        vals = np.array([r["cp_ms"][cat] for r in results])
        ax0.bar(x, vals, width=w, bottom=bottom0, color=COLORS[cat],
                edgecolor="#222222", linewidth=0.55, label=cat, zorder=3)
        bottom0 += vals

    for i, r in enumerate(results):
        tot = r["trace_step_ms"]
        itl = r["clean_metrics"]["eff_itl_ms"]
        ax0.text(x[i], tot + 1.1, f"{tot:.1f} ms\n(ITL {itl:.1f})",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    ax0.set_xlim(-0.55, len(results) - 0.45)
    ax0.set_ylim(0, 66)
    ax0.set_xticks(x)
    ax0.set_xticklabels(LABELS, fontsize=8.8)
    ax0.set_yticks([0, 15, 30, 45, 60])
    ax0.set_ylabel("Decode Step Time (ms/step)", labelpad=4)
    ax0.text(0.5, -0.32, r"$\mathbf{(a)}$ Critical-Path Step Breakdown (Non-Overlapped Wall Time)",
             transform=ax0.transAxes, ha="center", va="top", fontsize=10.2)

    # (b) Raw Cumulative GPU Kernel Time (ms/step, showing multi-stream overlap explicitly)
    bottom1 = np.zeros(len(results))
    for cat in PLOT_ORDER[:-1]:  # exclude idle
        vals = np.array([r["raw_ms"][cat] for r in results])
        ax1.bar(x, vals, width=w, bottom=bottom1, color=COLORS[cat],
                edgecolor="#222222", linewidth=0.55, zorder=3)
        bottom1 += vals

    for i, r in enumerate(results):
        raw_tot = sum(r["raw_ms"][c] for c in PLOT_ORDER[:-1])
        ov = raw_tot - (r["trace_step_ms"] - r["cp_ms"]["GPU Idle / Host Gap"])
        ax1.text(x[i], raw_tot + 1.1, f"{raw_tot:.1f} ms\n(ov {ov:.1f})",
                 ha="center", va="bottom", fontsize=8.4)

    ax1.set_xlim(-0.55, len(results) - 0.45)
    ax1.set_ylim(0, 88)
    ax1.set_xticks(x)
    ax1.set_xticklabels(LABELS, fontsize=8.8)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_ylabel("Raw GPU Kernel Sum (ms/step)", labelpad=4)
    ax1.text(0.5, -0.32, r"$\mathbf{(b)}$ Total GPU Kernel Time & Multi-Stream Overlap",
             transform=ax1.transAxes, ha="center", va="top", fontsize=10.2)

    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.515, 1.07), columnspacing=1.2, handlelength=1.4, handletextpad=0.45,
    )
    fig.subplots_adjust(left=0.065, right=0.99, top=0.83, bottom=0.26, wspace=0.20)

    png_path = OUT_DIR / "fig_m4_512k_bs8_decode_breakdown_4sys.png"
    pdf_path = OUT_DIR / "fig_m4_512k_bs8_decode_breakdown_4sys.pdf"
    plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved:", png_path)
    print("Saved:", pdf_path)


def _agg_worker(spec):
    tag, m = spec
    r = aggregate_system(tag, "ukv" if m == "ukv_optA" else m)
    r["mode"] = m
    return r


def main() -> None:
    specs = [
        ("ukv_pp2tp4_512k_bs8", "ukv"),
        ("ukv_pp2tp4_512k_bs8_optA", "ukv_optA"),
        ("nonukv_pp2tp4_512k_bs8", "nonukv"),
        ("base_dp8_512k_bs8", "base_dp8"),
        ("hisparse_dp8_512k_bs8", "hisparse_dp8"),
    ]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=5) as ex:
        results = list(ex.map(_agg_worker, specs))
    out_json = OUT_DIR / "data_m4_512k_bs8_decode_breakdown_4sys.json"
    out_json.write_text(json.dumps(results, indent=2))
    print("Saved:", out_json)

    print("\n=== CRITICAL-PATH WALL-TIME BREAKDOWN (ms/step) ===")
    hdr = f"{'Category':26s} | " + " | ".join(f"{r['mode']:>12s}" for r in results)
    print(hdr)
    print("-" * len(hdr))
    for c in CATEGORIES:
        print(f"{c:26s} | " + " | ".join(f"{r['cp_ms'][c]:9.2f} ms" for r in results))
    print("-" * len(hdr))
    print(f"{'TOTAL Trace Step (ms)':26s} | " + " | ".join(f"{r['trace_step_ms']:9.2f} ms" for r in results))
    print(f"{'Clean Step / Eff ITL':26s} | " + " | ".join(f"{r['clean_metrics']['clean_step_ms']:5.1f}/{r['clean_metrics']['eff_itl_ms']:4.1f}ms" for r in results))

    print("\n=== RAW KERNEL SUM (ms/step, includes multi-stream overlap) ===")
    for c in CATEGORIES[:-1]:
        print(f"{c:26s} | " + " | ".join(f"{r['raw_ms'][c]:9.2f} ms" for r in results))

    print("\n=== FINE SUB-BUCKETS (raw ms/step) ===")
    for r in results:
        print(f"  {r['mode']:13s}: {r['sub_ms']}")

    plot_breakdown(results)


if __name__ == "__main__":
    main()
