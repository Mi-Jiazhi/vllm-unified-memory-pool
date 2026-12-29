#!/usr/bin/env python3
"""Analyze HiSparse DP8+EP8 torch.profiler traces across batch sizes.

Computes for every `bs` directory under `<run_dir>/torch_profile/`:
  1. Complete decode step detection (using 61-layer MQA logits cadence)
  2. Per-step kernel time breakdown (ms/step) by category:
       - HiSparse_Gather_H2D  (hisparse_gather_compact / Memcpy HtoD)
       - HiSparse_Resolve_LRU (hisparse_resolve_residency / other hisparse)
       - DSA_Indexer_TopK     (fp8_paged_mqa_logits, topk)
       - MLA_Attention        (flash_fwd_splitkv_mla, mla)
       - MoE_Compute          (humming, moe, silu_and_mul)
       - EP_Comm_NCCL         (nccl / allgather / reducescatter / allreduce)
       - Linear_GEMM          (deep_gemm / cublas / nvjet / cutlass)
       - Other
  3. Exact stream-overlap analysis on the active decode window:
       - Total HiSparse IO time (sum of HiSparse kernels per step)
       - Overlapped HiSparse IO time (concurrent with non-HiSparse compute kernels)
       - Exposed HiSparse IO time (NOT overlapped with compute — true critical-path stall!)
  4. Cross-rank (DP0..DP7) aggregation: active-rank mean, max, and straggler spread.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    s = sorted(intervals)
    merged = [s[0]]
    for a, b in s[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            if b > pb:
                merged[-1] = (pa, b)
        else:
            merged.append((a, b))
    return merged


def total_len(intervals: list[tuple[float, float]]) -> float:
    return sum(b - a for a, b in intervals)


def overlap_len(
    a_list: list[tuple[float, float]], b_list: list[tuple[float, float]]
) -> float:
    i = j = 0
    ov = 0.0
    while i < len(a_list) and j < len(b_list):
        a0, a1 = a_list[i]
        b0, b1 = b_list[j]
        lo = a0 if a0 > b0 else b0
        hi = a1 if a1 < b1 else b1
        if hi > lo:
            ov += hi - lo
        if a1 < b1:
            i += 1
        else:
            j += 1
    return ov


def classify_kernel(name: str, cat: str) -> str:
    nl = name.lower()
    if 'hisparse_gather' in nl or 'memcpy htod' in nl or 'memcpy h2d' in nl:
        return 'HiSparse_Gather_H2D'
    if 'hisparse' in nl:
        return 'HiSparse_Resolve_LRU'
    if cat == 'gpu_memcpy':
        if 'htod' in nl or 'h2d' in nl:
            return 'HiSparse_Gather_H2D'
        return 'Other'
    if 'fp8_paged_mqa_logits' in nl or 'mqa_logits' in nl or 'topk' in nl or 'indexer' in nl:
        return 'DSA_Indexer_TopK'
    if 'flash_fwd_splitkv_mla' in nl or 'flashmla' in nl or 'mla_metadata' in nl or 'combine_mla' in nl:
        return 'MLA_Attention'
    if 'nccl' in nl or 'allgather' in nl or 'reducescatter' in nl or 'allreduce' in nl or 'all_reduce' in nl or 'cross_device' in nl:
        return 'EP_Comm_NCCL'
    if 'humming' in nl or 'moe' in nl or 'expert' in nl or 'grouped' in nl or 'marlin' in nl:
        return 'MoE_Compute'
    if 'gemm' in nl or 'cutlass' in nl or 'cublas' in nl or 'nvjet' in nl or 'w8a8' in nl or 'bmm' in nl:
        return 'Linear_GEMM'
    return 'Other'


def analyze_trace(path: Path, num_layers: int = 61) -> dict:
    with gzip.open(path, 'rt') as f:
        data = json.load(f)

    gpu_evs = [
        e for e in data.get('traceEvents', [])
        if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memcpy')
    ]
    if not gpu_evs:
        return {'file': path.name, 'active': False, 'steps': 0}

    # Detect step boundaries via FlashMLA sparse decode (strictly 1 call per layer = 61/step)
    mqas = sorted(
        [e for e in gpu_evs if 'flash_fwd_splitkv_mla' in e.get('name', '').lower()],
        key=lambda x: x['ts'],
    )
    hs_gathers = sorted(
        [e for e in gpu_evs if 'hisparse_gather' in e.get('name', '').lower()],
        key=lambda x: x['ts'],
    )
    if len(mqas) < num_layers * 2:
        # Idle rank (e.g. at bs=1 where 7 of 8 DP ranks run dummy steps)
        return {
            'file': path.name,
            'active': False,
            'mqa_calls': len(mqas),
            'hs_gather_calls': len(hs_gathers),
            'steps': 0,
        }

    # Align to first full layer-0 boundary: find inter-layer gaps vs inter-step gaps?
    # Actually every 61 MQA calls is 1 full step. Take complete contiguous steps [1 .. n_full-1]
    # to avoid partial first/last steps at profiler start/stop boundaries.
    n_total_steps = len(mqas) // num_layers
    # Find the exact layer-0 offset by locating the largest gap in the first 61 MQA calls
    # (between layer 60 of step k and layer 0 of step k+1 there is lm_head/sample/step gap)
    first_gaps = [
        (mqas[i + 1]['ts'] - (mqas[i]['ts'] + mqas[i]['dur']), i + 1)
        for i in range(min(num_layers, len(mqas) - 1))
    ]
    offset = max(first_gaps, key=lambda x: x[0])[1] % num_layers

    step_anchors = [mqas[offset + s * num_layers]['ts'] for s in range((len(mqas) - offset) // num_layers)]
    if len(step_anchors) < 3:
        return {'file': path.name, 'active': False, 'steps': 0, 'mqa_calls': len(mqas)}

    # Use complete steps from step_anchors[1] to step_anchors[-1]
    win_start = step_anchors[1]
    win_end = step_anchors[-1]
    n_steps = len(step_anchors) - 2
    step_periods_ms = [
        (step_anchors[i + 1] - step_anchors[i]) / 1000.0
        for i in range(1, len(step_anchors) - 1)
    ]

    win_evs = [e for e in gpu_evs if win_start <= e['ts'] < win_end]

    by_cat_us = defaultdict(float)
    by_cat_calls = defaultdict(int)
    hs_kernel_names = defaultdict(lambda: [0.0, 0])

    hs_gather_ivs: list[tuple[float, float]] = []
    hs_resolve_ivs: list[tuple[float, float]] = []
    hs_all_ivs: list[tuple[float, float]] = []
    non_hs_ivs: list[tuple[float, float]] = []
    non_hs_non_nccl_ivs: list[tuple[float, float]] = []
    all_gpu_ivs: list[tuple[float, float]] = []

    for e in win_evs:
        ts = float(e['ts'])
        dur = float(e.get('dur', 0.0))
        if dur <= 0:
            continue
        iv = (ts, ts + dur)
        all_gpu_ivs.append(iv)
        cat = classify_kernel(e.get('name', ''), e.get('cat', ''))
        by_cat_us[cat] += dur
        by_cat_calls[cat] += 1
        if cat in ('HiSparse_Gather_H2D', 'HiSparse_Resolve_LRU'):
            hs_all_ivs.append(iv)
            hs_kernel_names[e.get('name', '')[:80]][0] += dur
            hs_kernel_names[e.get('name', '')[:80]][1] += 1
            if cat == 'HiSparse_Gather_H2D':
                hs_gather_ivs.append(iv)
            else:
                hs_resolve_ivs.append(iv)
        else:
            non_hs_ivs.append(iv)
            if cat != 'EP_Comm_NCCL':
                non_hs_non_nccl_ivs.append(iv)

    m_hs_all = merge_intervals(hs_all_ivs)
    m_hs_gather = merge_intervals(hs_gather_ivs)
    m_hs_resolve = merge_intervals(hs_resolve_ivs)
    m_non_hs = merge_intervals(non_hs_ivs)
    m_non_hs_comp = merge_intervals(non_hs_non_nccl_ivs)
    m_all_gpu = merge_intervals(all_gpu_ivs)

    hs_all_union_ms = total_len(m_hs_all) / 1000.0 / n_steps
    hs_gather_union_ms = total_len(m_hs_gather) / 1000.0 / n_steps
    hs_resolve_union_ms = total_len(m_hs_resolve) / 1000.0 / n_steps

    # Overlap with ANY non-HiSparse GPU work (compute + EP comm)
    ov_all_ms = overlap_len(m_hs_all, m_non_hs) / 1000.0 / n_steps
    exposed_all_ms = hs_all_union_ms - ov_all_ms

    ov_gather_ms = overlap_len(m_hs_gather, m_non_hs) / 1000.0 / n_steps
    exposed_gather_ms = hs_gather_union_ms - ov_gather_ms

    ov_resolve_ms = overlap_len(m_hs_resolve, m_non_hs) / 1000.0 / n_steps
    exposed_resolve_ms = hs_resolve_union_ms - ov_resolve_ms

    # Also measure per-layer gap between MQA/TopK end and FlashMLA start vs HiSparse gather
    wall_ms = (win_end - win_start) / 1000.0 / n_steps
    gpu_busy_ms = total_len(m_all_gpu) / 1000.0 / n_steps

    return {
        'file': path.name,
        'active': True,
        'steps': n_steps,
        'wall_step_ms': round(wall_ms, 3),
        'wall_step_p50_ms': round(sorted(step_periods_ms)[len(step_periods_ms) // 2], 3),
        'gpu_busy_ms': round(gpu_busy_ms, 3),
        'gpu_idle_gap_ms': round(wall_ms - gpu_busy_ms, 3),
        'cat_ms_per_step': {
            k: round(v / 1000.0 / n_steps, 3)
            for k, v in sorted(by_cat_us.items(), key=lambda x: -x[1])
        },
        'cat_calls_per_step': {
            k: round(v / n_steps, 1)
            for k, v in sorted(by_cat_calls.items())
        },
        'hisparse_io': {
            'gather_h2d_total_ms': round(hs_gather_union_ms, 3),
            'gather_h2d_overlapped_ms': round(ov_gather_ms, 3),
            'gather_h2d_exposed_ms': round(exposed_gather_ms, 3),
            'resolve_lru_total_ms': round(hs_resolve_union_ms, 3),
            'resolve_lru_overlapped_ms': round(ov_resolve_ms, 3),
            'resolve_lru_exposed_ms': round(exposed_resolve_ms, 3),
            'total_io_union_ms': round(hs_all_union_ms, 3),
            'total_io_overlapped_ms': round(ov_all_ms, 3),
            'total_io_exposed_ms': round(exposed_all_ms, 3),
            'total_io_pct_of_step': round(100.0 * hs_all_union_ms / wall_ms, 2),
            'exposed_io_pct_of_step': round(100.0 * exposed_all_ms / wall_ms, 2),
        },
        'hisparse_kernels': {
            k: {'ms_per_step': round(v[0] / 1000.0 / n_steps, 3), 'calls_per_step': round(v[1] / n_steps, 1)}
            for k, v in sorted(hs_kernel_names.items(), key=lambda x: -x[1][0])
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--layers', type=int, default=61)
    ap.add_argument('--out-json', default='')
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    prof_root = run_dir / 'torch_profile'
    summary_path = run_dir / 'summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    out = {'run_dir': str(run_dir), 'levels': {}}

    bs_dirs = sorted(
        [d for d in prof_root.iterdir() if d.is_dir() and d.name.startswith('bs')],
        key=lambda d: int(d.name[2:]),
    )
    print(f'Found {len(bs_dirs)} bs directories under {prof_root}')
    print(
        f'{"bs":>4s} | {"ITL(ms)":>7s} | {"Wall":>6s} | {"HS_Total":>8s} | {"GatherH2D":>9s} | '
        f'{"Resolve":>7s} | {"Exposed":>7s} | {"Exp%":>5s} | {"Hit%":>6s} | {"H2D/GPU":>7s} | '
        f'{"Idx":>5s} | {"MLA":>5s} | {"MoE":>5s} | {"EP":>5s} | {"GEMM":>5s}'
    )
    print('-' * 128)

    for bdir in bs_dirs:
        bs_key = bdir.name
        bs = int(bs_key[2:])
        # Only worker GPU traces (exclude async_llm frontend trace if any)
        gzs = sorted([p for p in bdir.glob('*.json.gz') if 'async_llm' not in p.name])
        rank_res = [analyze_trace(p, args.layers) for p in gzs]
        active = [r for r in rank_res if r.get('active')]
        if not active:
            print(f'{bs:4d} | NO ACTIVE TRACES ({len(gzs)} files)')
            continue

        def avg(fn):
            return sum(fn(r) for r in active) / len(active)

        def mx(fn):
            return max(fn(r) for r in active)

        lvl_sum = summary.get('levels', {}).get(bs_key, {})
        clean_itl = lvl_sum.get('itl_mean_ms', 0.0)
        hit_rate = lvl_sum.get('hisparse_hit_rate', 0.0) * 100.0
        h2d_gpu = lvl_sum.get('hisparse_h2d_per_gpu_gb_s', 0.0)

        agg = {
            'bs': bs,
            'active_ranks': len(active),
            'total_ranks': len(gzs),
            'clean_itl_ms': clean_itl,
            'clean_gen_tok_s': lvl_sum.get('server_gen_tok_s', 0.0),
            'hisparse_hit_rate_pct': round(hit_rate, 2),
            'hisparse_h2d_per_gpu_gb_s': h2d_gpu,
            'wall_step_ms_mean': round(avg(lambda r: r['wall_step_ms']), 3),
            'hs_total_ms_mean': round(avg(lambda r: r['hisparse_io']['total_io_union_ms']), 3),
            'hs_total_ms_max': round(mx(lambda r: r['hisparse_io']['total_io_union_ms']), 3),
            'hs_gather_ms_mean': round(avg(lambda r: r['hisparse_io']['gather_h2d_total_ms']), 3),
            'hs_gather_ms_max': round(mx(lambda r: r['hisparse_io']['gather_h2d_total_ms']), 3),
            'hs_resolve_ms_mean': round(avg(lambda r: r['hisparse_io']['resolve_lru_total_ms']), 3),
            'hs_exposed_ms_mean': round(avg(lambda r: r['hisparse_io']['total_io_exposed_ms']), 3),
            'hs_exposed_ms_max': round(mx(lambda r: r['hisparse_io']['total_io_exposed_ms']), 3),
            'hs_gather_exposed_ms_mean': round(avg(lambda r: r['hisparse_io']['gather_h2d_exposed_ms']), 3),
            'hs_exposed_pct_mean': round(avg(lambda r: r['hisparse_io']['exposed_io_pct_of_step']), 2),
            'cat_ms_mean': {
                k: round(avg(lambda r, kk=k: r['cat_ms_per_step'].get(kk, 0.0)), 3)
                for k in (
                    'HiSparse_Gather_H2D', 'HiSparse_Resolve_LRU', 'DSA_Indexer_TopK',
                    'MLA_Attention', 'MoE_Compute', 'EP_Comm_NCCL', 'Linear_GEMM', 'Other',
                )
            },
            'ranks': rank_res,
        }
        out['levels'][bs_key] = agg
        cm = agg['cat_ms_mean']
        print(
            f'{bs:4d} | {clean_itl:7.2f} | {agg["wall_step_ms_mean"]:6.2f} | '
            f'{agg["hs_total_ms_mean"]:8.2f} | {agg["hs_gather_ms_mean"]:9.2f} | '
            f'{agg["hs_resolve_ms_mean"]:7.2f} | {agg["hs_exposed_ms_mean"]:7.2f} | '
            f'{agg["hs_exposed_pct_mean"]:4.1f}% | {hit_rate:5.2f}% | {h2d_gpu:5.2f}G/s | '
            f'{cm["DSA_Indexer_TopK"]:5.2f} | {cm["MLA_Attention"]:5.2f} | '
            f'{cm["MoE_Compute"]:5.2f} | {cm["EP_Comm_NCCL"]:5.2f} | {cm["Linear_GEMM"]:5.2f}'
        )

    out_path = Path(args.out_json) if args.out_json else (run_dir / 'hisparse_dp8_io_analysis.json')
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\nSaved detailed JSON to {out_path}')


if __name__ == '__main__':
    main()
