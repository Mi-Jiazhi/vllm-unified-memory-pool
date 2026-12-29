#!/usr/bin/env python3
"""Analyze torch.profiler traces for Decode TP Batch-Split Indexer A/B (BSI=0 vs BSI=1).

Given one or two torch_profile directories (containing host subdirs with *.pt.trace.json.gz),
parses GPU kernel events per rank and computes per-step (per-61L / per-78L) time for:
  - sm90_fp8_paged_mqa_logits (Indexer logits GEMM)
  - cooperative_topk / persistent_topk / top_k_per_row (Indexer TopK)
  - ukv_p2p_allgather_kernel / ukv_p2p_bcast_* (TP Indexer TopK sync)
  - ukv_detect_publish_map / ukv_wait (UKV DPM + wait)
  - FlashMLA / MoE / GEMM / AllReduce
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path


def classify_kernel(name: str) -> str:
    n = name.lower()
    if "paged_mqa_logits" in n or "mqa_logits" in n:
        return "indexer_logits"
    if "topk" in n and ("cooperative" in n or "persistent" in n or "radix" in n or "top_k_per_row" in n):
        return "indexer_topk"
    if "p2p_allgather" in n:
        return "p2p_allgather"
    if "p2p_bcast" in n:
        return "p2p_bcast"
    if "detect_publish_map" in n or "ukv_wait" in n or "token_buffer" in n or "tokbuf" in n:
        return "ukv_dpm_wait"
    if "flash_fwd_splitkv_mla" in n or "flashmla" in n or "sm90_mla" in n:
        return "mla_attn"
    if "humming" in n or "grouped_gemm" in n or "moe" in n:
        return "moe"
    if "allreduce" in n or "nccl" in n or "custom_ar" in n or "all_reduce" in n:
        return "comm_nccl_ar"
    return "other"


def analyze_trace_file(path: Path, layers_per_stage: int) -> dict | None:
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"  [warn] failed reading {path}: {e}", file=sys.stderr)
        return None
    events = data.get("traceEvents", [])
    kernels = [
        e for e in events
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
        and isinstance(e.get("dur"), (int, float))
    ]
    if not kernels:
        return None

    # Count steps using indexer_logits (or p2p_bcast/p2p_allgather for slave ranks where logits skipped!)
    counts: dict[str, int] = {}
    durs_us: dict[str, float] = {}
    for k in kernels:
        cat = classify_kernel(k.get("name", ""))
        counts[cat] = counts.get(cat, 0) + 1
        durs_us[cat] = durs_us.get(cat, 0.0) + float(k["dur"])

    # Determine number of full PP-stage steps in the trace window
    # Every layer launches either indexer_logits (BSI=1 or TP0) or p2p_bcast (BSI=0 slave) or p2p_allgather (BSI=1)
    layer_launches = max(
        counts.get("indexer_logits", 0),
        counts.get("p2p_allgather", 0),
        counts.get("p2p_bcast", 0),
    )
    if layer_launches < layers_per_stage:
        return None
    n_steps = layer_launches / float(layers_per_stage)

    # Also compute wall span between first and last kernel in trace
    ts_min = min(float(k["ts"]) for k in kernels)
    ts_max = max(float(k["ts"]) + float(k["dur"]) for k in kernels)
    wall_ms_per_step = ((ts_max - ts_min) / 1000.0) / n_steps

    per_step_ms = {c: (durs_us.get(c, 0.0) / 1000.0) / n_steps for c in (
        "indexer_logits", "indexer_topk", "p2p_allgather", "p2p_bcast",
        "ukv_dpm_wait", "mla_attn", "moe", "comm_nccl_ar", "other"
    )}
    return {
        "file": str(path),
        "n_steps": round(n_steps, 2),
        "wall_ms_per_step": round(wall_ms_per_step, 3),
        "counts": counts,
        "per_step_ms": {k: round(v, 3) for k, v in per_step_ms.items()},
    }


def summarize_dir(prof_dir: Path, layers_pp0: int = 31, layers_pp1: int = 30) -> dict:
    host_dirs = sorted(p for p in prof_dir.iterdir() if p.is_dir())
    out = {}
    for idx, hd in enumerate(host_dirs):
        # Heuristic: host_a has PP0 (31L for dsv32), host_b has PP1 (30L for dsv32)
        traces = sorted(hd.glob("*.json*"))
        stage_res = []
        for t in traces:
            # Try inferring PP0 vs PP1 from filename if present, else idx
            lps = layers_pp0 if idx == 0 else layers_pp1
            r = analyze_trace_file(t, lps)
            if r is not None:
                stage_res.append(r)
        if stage_res:
            out[hd.name] = stage_res
    return out


def print_summary(label: str, prof_dir: Path, layers_pp0: int = 31, layers_pp1: int = 30) -> dict:
    print(f"\n=== {label} ({prof_dir}) ===")
    res = summarize_dir(prof_dir, layers_pp0, layers_pp1)
    # Sum PP0 + PP1 (critical path = max across TP ranks in each PP stage)
    stage_totals: dict[str, dict[str, float]] = {}
    for host, ranks in res.items():
        print(f"  Host {host} ({len(ranks)} rank traces):")
        keys = ["indexer_logits", "indexer_topk", "p2p_allgather", "p2p_bcast", "ukv_dpm_wait", "mla_attn"]
        for r in ranks:
            m = r["per_step_ms"]
            fname = Path(r["file"]).name[:42]
            print(
                f"    {fname:42s} steps={r['n_steps']:5.1f} wall={r['wall_ms_per_step']:6.2f}ms | "
                f"logits={m['indexer_logits']:5.2f} topk={m['indexer_topk']:5.2f} "
                f"ag={m['p2p_allgather']:5.3f} bcast={m['p2p_bcast']:5.3f} "
                f"dpm={m['ukv_dpm_wait']:5.2f} mla={m['mla_attn']:5.2f}"
            )
        # Critical path across TP ranks on this PP stage (use max of logits+topk, mean of ag)
        stage_totals[host] = {
            k: max(r["per_step_ms"][k] for r in ranks) for k in keys
        }
        stage_totals[host]["idx_total_max"] = max(
            r["per_step_ms"]["indexer_logits"] + r["per_step_ms"]["indexer_topk"] for r in ranks
        )
        stage_totals[host]["wall_mean"] = sum(r["wall_ms_per_step"] for r in ranks) / len(ranks)

    if stage_totals:
        full_61l = {
            k: sum(st[k] for st in stage_totals.values())
            for k in ["indexer_logits", "indexer_topk", "idx_total_max", "p2p_allgather", "p2p_bcast"]
        }
        print(
            f"  >> 61L-sum (PP0+PP1 critical path): "
            f"logits={full_61l['indexer_logits']:.2f} ms, "
            f"topk={full_61l['indexer_topk']:.2f} ms, "
            f"logits+topk={full_61l['idx_total_max']:.2f} ms, "
            f"p2p_allgather={full_61l['p2p_allgather']:.3f} ms, "
            f"p2p_bcast={full_61l['p2p_bcast']:.3f} ms"
        )
        return full_61l
    return {}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: analyze_bsi_profile.py <dir1> [<dir2> ...] [--layers 31,30]")
        sys.exit(1)
    l0, l1 = 31, 30
    dirs = []
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "--layers" and i + 1 < len(sys.argv):
            l0, l1 = [int(x) for x in sys.argv[i + 1].split(",")]
            i += 2
        else:
            dirs.append(Path(sys.argv[i]))
            i += 1
    summaries = []
    for d in dirs:
        summaries.append((d.parent.parent.name + "/" + d.name, print_summary(d.parent.parent.name + "/" + d.name, d, l0, l1)))
    if len(summaries) == 2 and summaries[0][1] and summaries[1][1]:
        a, b = summaries[0][1], summaries[1][1]
        if a["idx_total_max"] > 0:
            drop_pct = (1.0 - b["idx_total_max"] / a["idx_total_max"]) * 100.0
            print(
                f"\n=== A/B DELTA ({summaries[0][0]} -> {summaries[1][0]}) ===\n"
                f"  logits+topk: {a['idx_total_max']:.2f} ms -> {b['idx_total_max']:.2f} ms "
                f"({drop_pct:+.1f}% reduction, {a['idx_total_max']/max(1e-6, b['idx_total_max']):.2f}x speedup)\n"
                f"  allgather comm: {b['p2p_allgather']:.3f} ms/step (vs bcast {a['p2p_bcast']:.3f} ms/step)"
            )
