#!/usr/bin/env python3
"""Exact 8-rank torch.profiler breakdown for GLM-5.1-FP8 (78L, No-MTP, 128K Prompt) at bs=8.

Arms:
  1. baseline_tp8 (Extrap 78L from 18L + 30L real 128K bs=8 traces: 18L + 5*(30L - 18L),
     preserving exact 1x embedding/lm_head/3-dense-layers + exact 75x MoE layers!)
  2. baseline_dp8_ep8 (Real 78L 128K bs=8)
  3. hisparse_dp8_ep8 (Real 78L 128K bs=8)
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, '/dockerdata/ukv3m/agentx_repro/scripts3m')
from analyze_glm51_bs8_breakdown import (
    CATEGORIES,
    SUB_CATEGORIES,
    classify,
    merge_intervals,
    overlap_len,
    pct,
    sweep_line_attribution,
    total_len,
)

RUN_ROOT = Path('/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_128k_bs8_breakdown_20261203')


def analyze_rank_trace_nlayers(path: Path, is_dp: bool, num_layers: int) -> dict:
    with gzip.open(path, 'rt') as f:
        data = json.load(f)

    gpu_evs = [
        e for e in data.get('traceEvents', [])
        if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')
    ]
    mlas = sorted(
        [e for e in gpu_evs if 'flash_fwd_splitkv_mla' in e.get('name', '').lower()],
        key=lambda x: x['ts'],
    )
    assert len(mlas) >= num_layers * 3, f'Too few MLA calls ({len(mlas)}) in {path.name} for {num_layers}L'

    first_gaps = [
        (mlas[i + 1]['ts'] - (mlas[i]['ts'] + mlas[i]['dur']), i + 1)
        for i in range(num_layers)
    ]
    offset = max(first_gaps, key=lambda x: x[0])[1] % num_layers
    anchors = [
        mlas[offset + s * num_layers]['ts']
        for s in range((len(mlas) - offset) // num_layers)
    ]

    win_start = float(anchors[1])
    win_end = float(anchors[-1])
    n_steps = len(anchors) - 2
    step_periods_ms = [
        (anchors[i + 1] - anchors[i]) / 1000.0 for i in range(1, len(anchors) - 1)
    ]

    win_evs = [
        e for e in gpu_evs
        if (e['ts'] + e.get('dur', 0.0)) > win_start and e['ts'] < win_end and e.get('dur', 0.0) > 0
    ]

    raw_coarse = defaultdict(float)
    raw_fine = defaultdict(float)
    sweep_input = []
    ivs_by_coarse: dict[str, list[tuple[float, float]]] = defaultdict(list)
    ivs_non_hs: list[tuple[float, float]] = []
    ivs_non_sh: list[tuple[float, float]] = []
    hs_gather_durs_us: list[float] = []
    hs_resolve_durs_us: list[float] = []
    nccl_ag_durs_us: list[float] = []
    nccl_rs_durs_us: list[float] = []

    for e in win_evs:
        s = float(e['ts'])
        dur = float(e['dur'])
        ed = s + dur
        cs = max(s, win_start)
        ce = min(ed, win_end)
        cdur = ce - cs
        if cdur <= 0:
            continue
        name = e.get('name', '')
        cat = e.get('cat', '')
        coarse, fine = classify(name, cat, is_dp)
        raw_coarse[coarse] += cdur
        raw_fine[fine] += cdur
        sweep_input.append((cs, ce, coarse, fine))
        ivs_by_coarse[coarse].append((cs, ce))
        if coarse != 'HiSparse_Offload':
            ivs_non_hs.append((cs, ce))
        if coarse != 'MoE_Shared_Expert':
            ivs_non_sh.append((cs, ce))
        if fine == 'HiSparse_Gather_H2D':
            hs_gather_durs_us.append(dur)
        elif fine == 'HiSparse_Resolve_LRU':
            hs_resolve_durs_us.append(dur)
        elif fine == 'Comm_EP_AllGather':
            nccl_ag_durs_us.append(dur)
        elif fine == 'Comm_EP_ReduceScatter':
            nccl_rs_durs_us.append(dur)

    excl_coarse_us, excl_fine_us, gpu_busy_us = sweep_line_attribution(
        sweep_input, win_start, win_end
    )
    wall_ms = (win_end - win_start) / 1000.0 / n_steps
    gpu_busy_ms = gpu_busy_us / 1000.0 / n_steps

    m_hs = merge_intervals(ivs_by_coarse['HiSparse_Offload'])
    m_non_hs = merge_intervals(ivs_non_hs)
    hs_union_ms = total_len(m_hs) / 1000.0 / n_steps
    hs_ov_ms = overlap_len(m_hs, m_non_hs) / 1000.0 / n_steps
    hs_exposed_ms = hs_union_ms - hs_ov_ms

    m_sh = merge_intervals(ivs_by_coarse['MoE_Shared_Expert'])
    m_non_sh = merge_intervals(ivs_non_sh)
    sh_union_ms = total_len(m_sh) / 1000.0 / n_steps
    sh_ov_ms = overlap_len(m_sh, m_non_sh) / 1000.0 / n_steps
    sh_exposed_ms = sh_union_ms - sh_ov_ms

    return {
        'file': path.name,
        'n_steps': n_steps,
        'wall_step_ms': round(wall_ms, 4),
        'wall_step_p50_ms': round(pct(step_periods_ms, 0.50), 4),
        'gpu_busy_ms': round(gpu_busy_ms, 4),
        'gpu_idle_gap_ms': round(wall_ms - gpu_busy_ms, 4),
        'excl_coarse_ms': {
            k: round(excl_coarse_us.get(k, 0.0) / 1000.0 / n_steps, 4)
            for k in CATEGORIES
        },
        'raw_coarse_ms': {
            k: round(raw_coarse.get(k, 0.0) / 1000.0 / n_steps, 4)
            for k in CATEGORIES if k != 'CPU_Launch_Sync_Gap'
        },
        'excl_fine_ms': {
            k: round(excl_fine_us.get(k, 0.0) / 1000.0 / n_steps, 4)
            for k in SUB_CATEGORIES + ['CPU_Launch_Sync_Gap']
        },
        'raw_fine_ms': {
            k: round(raw_fine.get(k, 0.0) / 1000.0 / n_steps, 4)
            for k in SUB_CATEGORIES
        },
        'overlap': {
            'shared_expert_raw_ms': round(raw_coarse.get('MoE_Shared_Expert', 0.0) / 1000.0 / n_steps, 4),
            'shared_expert_overlapped_ms': round(sh_ov_ms, 4),
            'shared_expert_exposed_ms': round(sh_exposed_ms, 4),
            'hisparse_raw_ms': round(raw_coarse.get('HiSparse_Offload', 0.0) / 1000.0 / n_steps, 4),
            'hisparse_overlapped_ms': round(hs_ov_ms, 4),
            'hisparse_exposed_ms': round(hs_exposed_ms, 4),
        },
        'tail_us': {
            'hs_gather_p50': round(pct(hs_gather_durs_us, 0.50), 2),
            'hs_gather_p90': round(pct(hs_gather_durs_us, 0.90), 2),
            'hs_gather_p99': round(pct(hs_gather_durs_us, 0.99), 2),
            'hs_gather_max': round(max(hs_gather_durs_us), 2) if hs_gather_durs_us else 0.0,
            'hs_resolve_p50': round(pct(hs_resolve_durs_us, 0.50), 2),
            'hs_resolve_p99': round(pct(hs_resolve_durs_us, 0.99), 2),
            'nccl_ag_p50': round(pct(nccl_ag_durs_us, 0.50), 2),
            'nccl_ag_p90': round(pct(nccl_ag_durs_us, 0.90), 2),
            'nccl_ag_p99': round(pct(nccl_ag_durs_us, 0.99), 2),
            'nccl_rs_p50': round(pct(nccl_rs_durs_us, 0.50), 2),
            'nccl_rs_p90': round(pct(nccl_rs_durs_us, 0.90), 2),
            'nccl_rs_p99': round(pct(nccl_rs_durs_us, 0.99), 2),
        },
    }


def aggregate_dir(tag: str, is_dp: bool, num_layers: int) -> dict:
    arm_dir = RUN_ROOT / tag
    summary = json.loads((arm_dir / 'summary.json').read_text())
    bs8 = summary['levels']['bs8']
    gzs = sorted((arm_dir / 'torch_profile' / 'bs8').glob('*.json.gz'))
    ranks = [analyze_rank_trace_nlayers(p, is_dp, num_layers) for p in gzs]

    def mean_of(fn):
        vals = [fn(r) for r in ranks]
        return sum(vals) / len(vals)

    return {
        'tag': tag,
        'num_layers': num_layers,
        'clean_itl_ms': bs8['itl_mean_ms'],
        'clean_gen_tok_s': bs8['server_gen_tok_s'],
        'd_kv_usage': bs8['d_kv_usage'],
        'n_ranks': len(ranks),
        'n_steps_mean': round(mean_of(lambda r: r['n_steps']), 1),
        'wall_step_ms_mean': round(mean_of(lambda r: r['wall_step_ms']), 4),
        'gpu_busy_ms_mean': round(mean_of(lambda r: r['gpu_busy_ms']), 4),
        'gpu_idle_gap_ms_mean': round(mean_of(lambda r: r['gpu_idle_gap_ms']), 4),
        'excl_coarse_ms': {
            k: round(mean_of(lambda r, kk=k: r['excl_coarse_ms'][kk]), 4)
            for k in CATEGORIES
        },
        'raw_coarse_ms': {
            k: round(mean_of(lambda r, kk=k: r['raw_coarse_ms'][kk]), 4)
            for k in CATEGORIES if k != 'CPU_Launch_Sync_Gap'
        },
        'excl_fine_ms': {
            k: round(mean_of(lambda r, kk=k: r['excl_fine_ms'][kk]), 4)
            for k in SUB_CATEGORIES + ['CPU_Launch_Sync_Gap']
        },
        'raw_fine_ms': {
            k: round(mean_of(lambda r, kk=k: r['raw_fine_ms'][kk]), 4)
            for k in SUB_CATEGORIES
        },
        'overlap_mean': {
            k: round(mean_of(lambda r, kk=k: r['overlap'][kk]), 4)
            for k in ranks[0]['overlap']
        },
        'tail_us_mean': {
            k: round(mean_of(lambda r, kk=k: r['tail_us'][kk]), 2)
            for k in ranks[0]['tail_us']
        },
        'ranks': ranks,
    }


def extrapolate_tp8_78l(r18: dict, r30: dict) -> dict:
    """Exact component-wise differential reconstruction: 78L = 18L + 5 * (30L - 18L).

    Since 18L = 3 dense + 15 MoE and 30L = 3 dense + 27 MoE,
    18L + 5*(30L - 18L) = 1x(embed + lm_head + sampling + 3 dense) + 75x(MoE layer)!
    """
    def extrap(v18: float, v30: float) -> float:
        return round(v18 + 5.0 * (v30 - v18), 4)

    # For Dense_MLP_L0_2 and LM_Head_Sampling, both are fixed across 18L and 30L (3 dense layers + 1 lm_head),
    # and the differential formula v18 + 5*(v30-v18) automatically keeps them fixed (modulo tiny noise; clamp noise cleanly).
    excl_coarse = {
        k: max(0.0, extrap(r18['excl_coarse_ms'][k], r30['excl_coarse_ms'][k]))
        for k in CATEGORIES
    }
    raw_coarse = {
        k: max(0.0, extrap(r18['raw_coarse_ms'][k], r30['raw_coarse_ms'][k]))
        for k in CATEGORIES if k != 'CPU_Launch_Sync_Gap'
    }
    excl_fine = {
        k: max(0.0, extrap(r18['excl_fine_ms'][k], r30['excl_fine_ms'][k]))
        for k in SUB_CATEGORIES + ['CPU_Launch_Sync_Gap']
    }
    raw_fine = {
        k: max(0.0, extrap(r18['raw_fine_ms'][k], r30['raw_fine_ms'][k]))
        for k in SUB_CATEGORIES
    }
    wall = round(sum(excl_coarse.values()), 4)
    clean_extrap = round(r18['clean_itl_ms'] + 5.0 * (r30['clean_itl_ms'] - r18['clean_itl_ms']), 2)
    return {
        'tag': 'baseline_tp8_78L_extrap',
        'num_layers': 78,
        'clean_itl_ms': clean_extrap,
        'clean_itl_18L_ms': r18['clean_itl_ms'],
        'clean_itl_30L_ms': r30['clean_itl_ms'],
        'wall_step_18L_ms': r18['wall_step_ms_mean'],
        'wall_step_30L_ms': r30['wall_step_ms_mean'],
        'wall_step_ms_mean': wall,
        'gpu_busy_ms_mean': round(wall - excl_coarse['CPU_Launch_Sync_Gap'], 4),
        'gpu_idle_gap_ms_mean': excl_coarse['CPU_Launch_Sync_Gap'],
        'excl_coarse_ms': excl_coarse,
        'raw_coarse_ms': raw_coarse,
        'excl_fine_ms': excl_fine,
        'raw_fine_ms': raw_fine,
    }


def main() -> None:
    tp18 = aggregate_dir('baseline_tp8_18L', False, 18)
    tp30 = aggregate_dir('baseline_tp8_30L', False, 30)
    tp78 = extrapolate_tp8_78l(tp18, tp30)
    dp78 = aggregate_dir('baseline_dp8_ep8', True, 78)
    hs78 = aggregate_dir('hisparse_dp8_ep8', True, 78)

    report = {
        'prompt_len': 131072,
        'bs': 8,
        'baseline_tp8_18L': tp18,
        'baseline_tp8_30L': tp30,
        'baseline_tp8': tp78,
        'baseline_dp8_ep8': dp78,
        'hisparse_dp8_ep8': hs78,
    }
    out_path = RUN_ROOT / 'bs8_128k_breakdown_analysis.json'
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')

    print('\n' + '=' * 108)
    print('128K (131,072 tokens) bs=8 END-TO-END CONSISTENCY CHECK (8-Rank Mean, GLM-5.1-FP8 78L)')
    print('=' * 108)
    print(f'TP8 18L: clean={tp18["clean_itl_ms"]:.2f} ms, wall={tp18["wall_step_ms_mean"]:.3f} ms ({tp18["n_steps_mean"]:.0f} steps)')
    print(f'TP8 30L: clean={tp30["clean_itl_ms"]:.2f} ms, wall={tp30["wall_step_ms_mean"]:.3f} ms ({tp30["n_steps_mean"]:.0f} steps)')
    print(f'TP8 78L (extrap 18L+5*(30L-18L)): clean={tp78["clean_itl_ms"]:.2f} ms, wall={tp78["wall_step_ms_mean"]:.3f} ms')
    print(f'DP8 78L (real):                   clean={dp78["clean_itl_ms"]:.2f} ms, wall={dp78["wall_step_ms_mean"]:.3f} ms ({dp78["n_steps_mean"]:.0f} steps, kv={dp78["d_kv_usage"]*100:.1f}%)')
    print(f'HiSparse DP8 78L (real):          clean={hs78["clean_itl_ms"]:.2f} ms, wall={hs78["wall_step_ms_mean"]:.3f} ms ({hs78["n_steps_mean"]:.0f} steps, kv={hs78["d_kv_usage"]*100:.1f}%)')

    print('\n' + '=' * 118)
    print('EXCLUSIVE WALL-CLOCK BREAKDOWN AT 128K, bs=8 (ms/step, sums to 100% of Wall Step)')
    print('=' * 118)
    print(f'{"Component":<24s} | {"TP8(78L*)":>9s} | {"DP8(78L)":>9s} | {"HiSp(78L)":>9s} | {"DP8-TP8":>9s} | {"HiSp-DP8":>9s} | {"Norm(TP/DP/HS)":>20s}')
    print('-' * 118)
    base = hs78['wall_step_ms_mean']
    for k in CATEGORIES:
        v1 = tp78['excl_coarse_ms'][k]
        v2 = dp78['excl_coarse_ms'][k]
        v3 = hs78['excl_coarse_ms'][k]
        print(f'{k:<24s} | {v1:9.3f} | {v2:9.3f} | {v3:9.3f} | {v2-v1:+9.3f} | {v3-v2:+9.3f} | {v1/base:5.3f} / {v2/base:5.3f} / {v3/base:5.3f}')
    s1, s2, s3 = tp78['wall_step_ms_mean'], dp78['wall_step_ms_mean'], hs78['wall_step_ms_mean']
    print('-' * 118)
    print(f'{"TOTAL":<24s} | {s1:9.3f} | {s2:9.3f} | {s3:9.3f} | {s2-s1:+9.3f} | {s3-s2:+9.3f} | {s1/base:5.3f} / {s2/base:5.3f} / {s3/base:5.3f}')

    print('\n' + '=' * 118)
    print('FINE-GRAINED KEY SUB-COMPONENTS AT 128K, bs=8 (excl ms/step)')
    print('=' * 118)
    for k in SUB_CATEGORIES + ['CPU_Launch_Sync_Gap']:
        e1 = tp78['excl_fine_ms'][k]
        e2 = dp78['excl_fine_ms'][k]
        e3 = hs78['excl_fine_ms'][k]
        if max(e1, e2, e3) < 0.05:
            continue
        print(f'{k:<24s} | {e1:8.3f} | {e2:8.3f} | {e3:8.3f} | {e2-e1:+8.3f} | {e3-e2:+8.3f}')

    hs_raw = [r['overlap']['hisparse_raw_ms'] for r in hs78['ranks']]
    ag_raw = [r['raw_fine_ms']['Comm_EP_AllGather'] for r in hs78['ranks']]
    corr = float(np.corrcoef(hs_raw, ag_raw)[0, 1])
    print(f'\n128K HiSparse overlap: {hs78["overlap_mean"]}')
    print(f'128K HiSparse tail (us): {hs78["tail_us_mean"]}')
    print(f'128K Baseline DP8 tail (us): {dp78["tail_us_mean"]}')
    print(f'128K Pearson r(HiSparse, EP_AllGather) across 8 DP ranks = {corr:+.3f}')
    print(f'Saved -> {out_path}')


if __name__ == '__main__':
    main()
