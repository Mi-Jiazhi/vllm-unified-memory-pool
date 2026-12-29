#!/usr/bin/env python3
"""Deep comparative torch.profiler trace analyzer for GLM-5.1-FP8 (Base2 TP8 vs Base3 PP2 vs UKV Tier1+hg18).

Computes per-token-step normalized metrics from raw Chrome/Kineto trace (.pt.trace.json.gz):
  1. True step count & period (from periodic anchor kernels)
  2. All-stream interval union -> True GPU Busy time vs True All-Stream Idle/Bubble time
  3. Bubble histogram (<100us, 100-500us, 500us-2ms, >2ms) + top gaps with prev/next kernel context
  4. CUDA Graph launches vs eager kernel launches per step
  5. Kernel family GPU time breakdown (Humming MoE, DeepGEMM/Dense GEMM, FlashMLA Sparse,
     get_mla_metadata, Indexer MQA, UKV PeerFetch/Staging/Merge, NCCL TP, NCCL PP,
     Memcpy HtoD/DtoH/DtoD, Elementwise/Norm/RoPE/Quant)
  6. Top-25 individual kernels per trace
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_trace(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8', errors='replace') as f:
        data = json.load(f)
    return data.get('traceEvents', []) if isinstance(data, dict) else data


def classify_kernel(name: str, cat: str) -> str:
    nl = name.lower()
    cl = cat.lower()
    if 'memcpy' in cl or 'memcpy' in nl:
        if 'htod' in nl or 'h2d' in nl:
            return 'Memcpy_HtoD'
        if 'dtoh' in nl or 'd2h' in nl:
            return 'Memcpy_DtoH'
        if 'dtod' in nl or 'd2d' in nl:
            return 'Memcpy_DtoD'
        return 'Memcpy_Other'
    if 'memset' in cl or 'memset' in nl:
        return 'Memset'

    # UKV custom kernels (check before generic copy/elementwise)
    if any(k in nl for k in (
        'unified_kv', 'ukv_', 'peer_fetch', 'tokbuf', 'detect_compact',
        'merge_sink', 'writeback', 'staging', 'c4a', 'mark_counted',
        'publish_plan', 'wait_completion', 'snapshot_control', 'remap_slot',
        'copy_2d_tables', 'scatter_multi_table', 'build_and_publish',
        'row_map', 'resident_bitmap', 'compact_miss', 'token_buffer',
    )):
        return 'UKV_Custom'

    # NCCL / communication
    if 'nccl' in nl or 'all_reduce' in nl or 'allreduce' in nl or 'cross_device_reduce' in nl or 'symm_mem' in nl:
        if 'sendrecv' in nl or 'broadcast' in nl:
            return 'NCCL_PP_SendRecv_Bcast'
        return 'NCCL_TP_Collective'

    # FlashMLA metadata vs attention
    if 'get_mla_metadata' in nl or 'mla_metadata' in nl:
        return 'FlashMLA_Metadata'
    if 'flash_fwd_splitkv_mla' in nl or 'flashmla' in nl or 'mla_combine' in nl or 'combine_mla' in nl or 'sparse_mla' in nl:
        return 'FlashMLA_Sparse'

    # Indexer / MQA logits / topk / hadamard
    if any(k in nl for k in ('mqa_logits', 'paged_mqa', 'hadamard', 'top_k', 'topk', 'radixselect', 'indexer')):
        return 'Indexer_MQA_TopK'

    # Humming MoE
    if 'humming' in nl or 'moe_align' in nl or 'fused_moe' in nl or 'grouped_gemm' in nl or 'moe_sum' in nl or 'moe_perm' in nl or 'moe_unperm' in nl:
        return 'Humming_MoE'

    # DeepGEMM / GEMM
    if 'deep_gemm' in nl or 'deepgemm' in nl or 'fp8_gemm_nt' in nl or 'sm90_fp8_gemm' in nl:
        return 'DeepGEMM'
    if any(k in nl for k in ('gemm', 'cutlass', 'cublas', 'nvjet', 'gemv', 'matmul', 'bmm', 'splitkreduce')):
        return 'Dense_GEMM'

    # KV cache write / reshape_and_cache
    if 'reshape_and_cache' in nl or 'concat_and_cache' in nl or 'indexer_k_quant' in nl:
        return 'KV_Cache_Write'

    # Norm / RoPE / Quant / Activation / Elementwise
    if any(k in nl for k in (
        'rms_norm', 'rmsnorm', 'layernorm', 'rotary', 'rope', 'silu', 'swiglu',
        'quant', 'fp8', 'scaled_fp8', 'act_and_mul', 'elementwise', 'vectorized_elementwise',
        'unrolled_elementwise', 'index_elementwise', 'catarray', 'copy_kernel', 'fill_functor',
        'reduce_kernel', 'softmax', 'argmax', 'sampling', 'rejection', 'triton_',
    )):
        return 'Norm_RoPE_Quant_Elem'

    return 'Other_GPU'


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


def detect_steps(gpu_events: list[dict[str, Any]], expected_step_ms: float | None = None) -> tuple[int, float, float, list[float]]:
    """Detect steady-state step boundaries from trace GPU events.

    Returns (num_full_intervals, median_period_ms, active_span_s, boundary_timestamps_us).
    """
    if not gpu_events:
        return 0, 0.0, 0.0, []

    t_min = min(e['ts'] for e in gpu_events)
    t_max = max(e['ts'] + e['dur'] for e in gpu_events)
    span_s = max(1e-6, (t_max - t_min) / 1e6)

    # Try periodic anchor kernels:
    # 1. For PP2, ncclDevKernel_SendRecv or ncclDevKernel_Broadcast happens once per microbatch
    # 2. For TP8 / PP1 or PP2, look for any kernel with count between 5 and 200 whose
    #    inter-arrival gaps have low CV (coefficient of variation) and median > 5ms.
    by_name: dict[str, list[float]] = defaultdict(list)
    for e in gpu_events:
        by_name[e['name']].append(e['ts'])

    best_score = float('inf')
    best_ts: list[float] = []
    best_med_ms = 0.0

    for name, ts_list in by_name.items():
        if not (6 <= len(ts_list) <= 250):
            continue
        ts_list.sort()
        gaps = [(b - a) / 1000.0 for a, b in zip(ts_list[:-1], ts_list[1:])]
        if not gaps:
            continue
        med = statistics.median(gaps)
        if med < 5.0 or med > 200.0:
            continue
        # Reject kernels that happen multiple times per step in bursts (where many gaps are tiny)
        close_frac = sum(1 for g in gaps if 0.65 * med <= g <= 1.35 * med) / len(gaps)
        if close_frac < 0.70:
            continue
        # Prefer anchors that cover most of the trace span
        coverage = (ts_list[-1] - ts_list[0]) / max(1.0, (t_max - t_min))
        if coverage < 0.60:
            continue
        inliers = [g for g in gaps if 0.65 * med <= g <= 1.35 * med]
        cv = (statistics.pstdev(inliers) / max(1e-6, statistics.mean(inliers))) if len(inliers) >= 3 else 1.0
        # Prefer exact expected period if known
        pen = 0.0
        if expected_step_ms is not None:
            ratio = med / expected_step_ms
            pen = abs(math.log(max(1e-3, ratio))) * 2.0
        score = cv + (1.0 - close_frac) + pen
        if score < best_score:
            best_score = score
            best_ts = ts_list
            best_med_ms = med

    if best_ts:
        return len(best_ts) - 1, best_med_ms, span_s, best_ts

    # Fallback: estimate from expected_step_ms if provided
    if expected_step_ms and expected_step_ms > 0:
        n_est = max(1, int(round(span_s * 1000.0 / expected_step_ms)))
        return n_est, expected_step_ms, span_s, []
    return 1, span_s * 1000.0, span_s, []


def analyze_single_trace(
    path: Path,
    mb_per_token: int = 1,
    expected_mb_ms: float | None = None,
) -> dict[str, Any]:
    events = load_trace(path)
    gpu_cats = {'kernel', 'gpu_memcpy', 'gpu_memset'}
    gpu_events: list[dict[str, Any]] = []
    cuda_runtime: list[dict[str, Any]] = []

    for e in events:
        if e.get('ph') != 'X':
            continue
        cat = str(e.get('cat', '')).lower()
        dur = float(e.get('dur', 0.0))
        if dur <= 0:
            continue
        if cat in gpu_cats:
            gpu_events.append(e)
        elif cat == 'cuda_runtime':
            cuda_runtime.append(e)

    if not gpu_events:
        return {'path': str(path), 'error': 'no GPU events'}

    n_mbs, med_mb_ms, full_span_s, boundaries = detect_steps(gpu_events, expected_mb_ms)

    # Restrict analysis to [boundaries[0], boundaries[-1]] so we get an exact integer number of microbatches!
    if len(boundaries) >= 4:
        win_start = boundaries[1]  # skip first partial/warmup boundary
        win_end = boundaries[-1]
        n_mbs_win = len(boundaries) - 2
    else:
        win_start = min(e['ts'] for e in gpu_events)
        win_end = max(e['ts'] + e['dur'] for e in gpu_events)
        n_mbs_win = max(1, n_mbs)

    win_gpu = [e for e in gpu_events if win_start <= e['ts'] < win_end]
    win_rt = [e for e in cuda_runtime if win_start <= e['ts'] < win_end]
    win_ms = (win_end - win_start) / 1000.0
    n_tokens = n_mbs_win / float(mb_per_token)
    mb_period_ms = win_ms / max(1, n_mbs_win)
    token_period_ms = win_ms / max(1e-6, n_tokens)

    # All-stream GPU busy union (total, and excluding waiting NCCL PP SendRecv/Broadcast)
    intervals = [(float(e['ts']), float(e['ts']) + float(e['dur'])) for e in win_gpu]
    merged = merge_intervals(intervals)
    busy_us = sum(e - s for s, e in merged)
    busy_ms = busy_us / 1000.0
    idle_ms = max(0.0, win_ms - busy_ms)

    non_pp_intervals = [
        (float(e['ts']), float(e['ts']) + float(e['dur']))
        for e in win_gpu
        if classify_kernel(e['name'], str(e.get('cat', ''))) != 'NCCL_PP_SendRecv_Bcast'
    ]
    non_pp_merged = merge_intervals(non_pp_intervals)
    compute_busy_ms = sum(e - s for s, e in non_pp_merged) / 1000.0
    compute_idle_ms = max(0.0, win_ms - compute_busy_ms)

    # Map merged interval endpoints to last-ending / first-starting kernel for gap attribution
    by_end: dict[float, str] = {}
    by_start: dict[float, str] = {}
    for e in win_gpu:
        s = float(e['ts'])
        en = s + float(e['dur'])
        by_end[en] = e['name']
        by_start[s] = e['name']

    gaps_us: list[tuple[float, str, str]] = []
    for (s1, e1), (s2, e2) in zip(merged[:-1], merged[1:]):
        g = s2 - e1
        if g > 0:
            gaps_us.append((g, by_end.get(e1, '?'), by_start.get(s2, '?')))

    gap_bins = {
        'lt_100us_ms_per_tok': sum(g for g, _, _ in gaps_us if g < 100.0) / 1000.0 / n_tokens,
        '100_500us_ms_per_tok': sum(g for g, _, _ in gaps_us if 100.0 <= g < 500.0) / 1000.0 / n_tokens,
        '500us_2ms_ms_per_tok': sum(g for g, _, _ in gaps_us if 500.0 <= g < 2000.0) / 1000.0 / n_tokens,
        'gt_2ms_ms_per_tok': sum(g for g, _, _ in gaps_us if g >= 2000.0) / 1000.0 / n_tokens,
        'gt_500us_count_per_tok': sum(1 for g, _, _ in gaps_us if g >= 500.0) / n_tokens,
        'gt_2ms_count_per_tok': sum(1 for g, _, _ in gaps_us if g >= 2000.0) / n_tokens,
    }
    top_gaps = sorted(gaps_us, key=lambda x: x[0], reverse=True)[:12]

    # Kernel family sums (sum across streams) + per-family merged busy time
    fam_sum_us: dict[str, float] = defaultdict(float)
    fam_cnt: dict[str, int] = defaultdict(int)
    fam_intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
    kern_sum_us: dict[str, float] = defaultdict(float)
    kern_cnt: dict[str, int] = defaultdict(int)
    kern_fam: dict[str, str] = {}

    htod_bytes = 0
    dtoh_bytes = 0
    for e in win_gpu:
        name = e['name']
        cat = str(e.get('cat', ''))
        dur = float(e['dur'])
        fam = classify_kernel(name, cat)
        fam_sum_us[fam] += dur
        fam_cnt[fam] += 1
        fam_intervals[fam].append((float(e['ts']), float(e['ts']) + dur))
        kern_sum_us[name] += dur
        kern_cnt[name] += 1
        kern_fam[name] = fam
        args = e.get('args', {})
        if isinstance(args, dict) and 'bytes' in args:
            b = int(args['bytes'])
            if fam == 'Memcpy_HtoD':
                htod_bytes += b
            elif fam == 'Memcpy_DtoH':
                dtoh_bytes += b

    # Runtime launch stats
    rt_counts: dict[str, int] = defaultdict(int)
    for e in win_rt:
        rt_counts[e['name']] += 1
    graph_launches = sum(v for k, v in rt_counts.items() if 'graphlaunch' in k.lower())
    eager_launches = sum(v for k, v in rt_counts.items() if 'launchkernel' in k.lower())
    stream_syncs = sum(v for k, v in rt_counts.items() if 'synchronize' in k.lower())

    fam_table = {}
    for fam, total_us in sorted(fam_sum_us.items(), key=lambda x: x[1], reverse=True):
        m_us = sum(en - st for st, en in merge_intervals(fam_intervals[fam]))
        fam_table[fam] = {
            'sum_ms_per_tok': round(total_us / 1000.0 / n_tokens, 3),
            'merged_ms_per_tok': round(m_us / 1000.0 / n_tokens, 3),
            'sum_ms_per_mb': round(total_us / 1000.0 / n_mbs_win, 3),
            'calls_per_mb': round(fam_cnt[fam] / n_mbs_win, 1),
            'calls_per_tok': round(fam_cnt[fam] / n_tokens, 1),
        }

    top_kernels = []
    for kname, total_us in sorted(kern_sum_us.items(), key=lambda x: x[1], reverse=True)[:30]:
        cnt = kern_cnt[kname]
        top_kernels.append({
            'family': kern_fam[kname],
            'name': kname[:120],
            'ms_per_tok': round(total_us / 1000.0 / n_tokens, 3),
            'ms_per_mb': round(total_us / 1000.0 / n_mbs_win, 3),
            'mean_us': round(total_us / cnt, 1),
            'calls_per_mb': round(cnt / n_mbs_win, 1),
        })

    return {
        'path': str(path),
        'mb_per_token': mb_per_token,
        'n_mbs_win': n_mbs_win,
        'n_tokens_win': round(n_tokens, 2),
        'win_ms': round(win_ms, 2),
        'mb_period_ms': round(mb_period_ms, 3),
        'med_mb_ms': round(med_mb_ms, 3),
        'token_period_ms': round(token_period_ms, 3),
        'gpu_busy_ms_per_tok': round(busy_ms / n_tokens, 3),
        'gpu_busy_ms_per_mb': round(busy_ms / n_mbs_win, 3),
        'gpu_idle_ms_per_tok': round(idle_ms / n_tokens, 3),
        'gpu_idle_ms_per_mb': round(idle_ms / n_mbs_win, 3),
        'gpu_busy_pct': round(100.0 * busy_ms / max(1e-6, win_ms), 2),
        'compute_busy_ms_per_tok': round(compute_busy_ms / n_tokens, 3),
        'compute_idle_ms_per_tok': round(compute_idle_ms / n_tokens, 3),
        'compute_busy_pct': round(100.0 * compute_busy_ms / max(1e-6, win_ms), 2),
        'gpu_sum_ms_per_tok': round(sum(fam_sum_us.values()) / 1000.0 / n_tokens, 3),
        'graph_launches_per_mb': round(graph_launches / n_mbs_win, 1),
        'eager_launches_per_mb': round(eager_launches / n_mbs_win, 1),
        'stream_syncs_per_mb': round(stream_syncs / n_mbs_win, 1),
        'htod_mb_per_mb': round(htod_bytes / 1e6 / n_mbs_win, 3),
        'dtoh_mb_per_mb': round(dtoh_bytes / 1e6 / n_mbs_win, 3),
        'gap_bins': {k: round(v, 3) for k, v in gap_bins.items()},
        'top_gaps': [
            {'gap_ms': round(g / 1000.0, 3), 'prev': p[:70], 'next': n[:70]}
            for g, p, n in top_gaps
        ],
        'families': fam_table,
        'top_kernels': top_kernels,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace', action='append', required=True, help='label=path:mb_per_token[:expected_mb_ms]')
    ap.add_argument('--out-json', required=True)
    args = ap.parse_args()

    out = {}
    for spec in args.trace:
        label, rest = spec.split('=', 1)
        parts = rest.split(':')
        path = Path(parts[0])
        mb_per_tok = int(parts[1]) if len(parts) > 1 else 1
        exp_ms = float(parts[2]) if len(parts) > 2 else None
        print(f'Analyzing {label}: {path} (mb_per_tok={mb_per_tok}, exp_mb_ms={exp_ms})...', flush=True)
        out[label] = analyze_single_trace(path, mb_per_token=mb_per_tok, expected_mb_ms=exp_ms)

    Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\nWrote {args.out_json}')

    # Print concise comparison table
    labels = list(out.keys())
    print('\n=== SUMMARY (ms / token step) ===')
    hdr = f"{'Metric':<28}" + ''.join(f"{lb:>22}" for lb in labels)
    print(hdr)
    print('-' * len(hdr))
    for k in (
        'n_mbs_win', 'mb_period_ms', 'token_period_ms',
        'gpu_busy_ms_per_tok', 'gpu_idle_ms_per_tok', 'gpu_busy_pct',
        'compute_busy_ms_per_tok', 'compute_idle_ms_per_tok', 'compute_busy_pct',
        'gpu_sum_ms_per_tok',
        'graph_launches_per_mb', 'eager_launches_per_mb', 'stream_syncs_per_mb',
        'htod_mb_per_mb', 'dtoh_mb_per_mb',
    ):
        row = f"{k:<28}" + ''.join(f"{str(out[lb].get(k, '-')):>22}" for lb in labels)
        print(row)

    print('\n=== KERNEL FAMILIES (sum ms / token step) ===')
    all_fams = sorted({f for lb in labels for f in out[lb].get('families', {}).keys()})
    for f in all_fams:
        row = f"{f:<28}" + ''.join(
            f"{out[lb].get('families', {}).get(f, {}).get('sum_ms_per_tok', 0.0):>22.3f}"
            for lb in labels
        )
        print(row)

    print('\n=== ALL-STREAM GAP HISTOGRAM (ms / token step) ===')
    for gk in ('lt_100us_ms_per_tok', '100_500us_ms_per_tok', '500us_2ms_ms_per_tok', 'gt_2ms_ms_per_tok', 'gt_500us_count_per_tok', 'gt_2ms_count_per_tok'):
        row = f"{gk:<28}" + ''.join(
            f"{out[lb].get('gap_bins', {}).get(gk, 0.0):>22.3f}"
            for lb in labels
        )
        print(row)


if __name__ == '__main__':
    main()
