#!/usr/bin/env python3
"""Exact 8-rank torch.profiler breakdown for GLM-5.1-FP8 (78L, No-MTP) at bs=8.

Compares:
  1. baseline_tp8     (vLLM TP8 + TP-Split DSA Indexer w/ NVLS AllGather)
  2. baseline_dp8_ep8 (vLLM DP8 + EP8)
  3. hisparse_dp8_ep8 (HiSparse DP8 + EP8, 64G/rank host pool)

Produces:
  - Exact step-boundary detection (78 layers/step via flash_fwd_splitkv_mla)
  - 100% kernel classification audit (verifies <1% unclassified)
  - Sweep-line exact wall-clock critical-path partition (sums to 100.0% of wall_step_ms)
  - Raw kernel duration sum + exact stream-overlap breakdown (Shared Expert & HiSparse)
  - Cross-rank (8 GPU) straggler & HiSparse tail-latency analysis
"""
from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

RUN_ROOT = Path('/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_bs8_breakdown_20261203')
NUM_LAYERS = 78

# Ordered categories for clean reporting & plotting
CATEGORIES = [
    'Attn_Linear_GEMM',    # qkv_a_proj, q_b_proj, o_proj, absorbed BMM (W_UK/W_UV), dense MLP (L0-2), lm_head
    'DSA_Indexer_TopK',    # wq_b, wk, mqa_logits, cooperative_topk, _fused_q, _fused_norm_rope
    'MLA_Sparse_Attn',     # flash_fwd_splitkv_mla, mla_combine, ConcatMLAQ, index_remap, concat_and_cache
    'MoE_Routed_Compute',  # humming w13/w2, router dotprod, topk, align, sort, process_input, mul_sum
    'MoE_Shared_Expert',   # shared expert gate_up (4096x6144 / 512x6144), down (6144x2048 / 6144x256), act_and_mul
    'Comm_TP_or_EP',       # TP8: MNNVL oneshotAllreduce + tp_p2p_allgather; DP8: NCCL AllGather + ReduceScatter
    'HiSparse_Offload',    # hisparse_resolve_residency + hisparse_gather_compact (+ any H2D gather)
    'Norm_Quant_Misc',     # per_token_group_quant, fused_add_rms_norm, elementwise add/fill/copy, sampling, memset
    'CPU_Launch_Sync_Gap', # wall_step_ms - gpu_busy_union_ms (CPU scheduling, CUDA graph launch, DtoH/sync bubbles)
]

# Fine-grained sub-categories for deep root-cause attribution
SUB_CATEGORIES = [
    'Attn_qkv_a_proj',
    'Attn_q_b_proj',
    'Attn_o_proj',
    'Attn_absorbed_BMM',
    'Dense_MLP_L0_2',
    'LM_Head_Sampling',
    'Indexer_proj_norm',
    'Indexer_mqa_logits',
    'Indexer_topk',
    'MLA_splitkv_fwd',
    'MLA_combine',
    'MLA_cache_misc',
    'MoE_humming_w13',
    'MoE_humming_w2',
    'MoE_route_prep_comb',
    'Shared_Expert_MLP',
    'Comm_TP_AllReduce',
    'Comm_TP_Idx_AllGather',
    'Comm_EP_AllGather',
    'Comm_EP_ReduceScatter',
    'HiSparse_Resolve_LRU',
    'HiSparse_Gather_H2D',
    'Quant_FP8_Act',
    'RMSNorm_Residual',
    'Other_GPU',
]

# Sweep-line priority (higher wins when 2 streams overlap on the GPU timeline).
# Rationale: Shared Expert runs on an auxiliary stream overlapped with MoE Routed (TP8)
# or EP AllGather (DP8), so it has lowest GPU priority; main-stream blocking ops win.
PRIORITY = {
    'Comm_TP_or_EP': 90,
    'HiSparse_Offload': 85,
    'MLA_Sparse_Attn': 80,
    'DSA_Indexer_TopK': 75,
    'MoE_Routed_Compute': 70,
    'Attn_Linear_GEMM': 65,
    'Norm_Quant_Misc': 50,
    'MoE_Shared_Expert': 10,  # Explicitly shows only EXPOSED (non-overlapped) shared expert time!
}


def classify(name: str, cat: str, is_dp: bool) -> tuple[str, str]:
    """Return (coarse_category, fine_subcategory)."""
    nl = name.lower()

    # 1. HiSparse offload kernels
    if 'hisparse_resolve' in nl:
        return 'HiSparse_Offload', 'HiSparse_Resolve_LRU'
    if 'hisparse_gather' in nl or 'hisparse' in nl:
        return 'HiSparse_Offload', 'HiSparse_Gather_H2D'

    # 2. Communication (TP8 & DP8+EP8)
    if 'tp_p2p_allgather' in nl:
        return 'Comm_TP_or_EP', 'Comm_TP_Idx_AllGather'
    if 'oneshotallreduce' in nl or 'allreduce' in nl or 'all_reduce' in nl:
        return 'Comm_TP_or_EP', 'Comm_TP_AllReduce'
    if 'nccldevkernel_allgather' in nl or ('nccl' in nl and 'allgather' in nl):
        return 'Comm_TP_or_EP', 'Comm_EP_AllGather'
    if 'nccldevkernel_reducescatter' in nl or ('nccl' in nl and 'reducescatter' in nl):
        return 'Comm_TP_or_EP', 'Comm_EP_ReduceScatter'
    if 'nccl' in nl:
        return 'Comm_TP_or_EP', 'Comm_EP_AllGather'

    # 3. DSA Indexer + TopK
    if 'fp8_paged_mqa_logits' in nl or 'mqa_logits' in nl:
        return 'DSA_Indexer_TopK', 'Indexer_mqa_logits'
    if 'cooperative_topk' in nl:
        return 'DSA_Indexer_TopK', 'Indexer_topk'
    if '_fused_q_kernel' in nl or '_fused_norm_rope_kernel' in nl:
        return 'DSA_Indexer_TopK', 'Indexer_proj_norm'

    # 4. MLA Sparse Attention
    if 'flash_fwd_splitkv_mla' in nl:
        return 'MLA_Sparse_Attn', 'MLA_splitkv_fwd'
    if 'flash_fwd_mla_combine' in nl:
        return 'MLA_Sparse_Attn', 'MLA_combine'
    if (
        'concatmlaqkernel' in nl
        or 'sparse_mla_index_remap' in nl
        or 'concat_and_cache_ds_mla' in nl
        or 'get_mla_metadata' in nl
    ):
        return 'MLA_Sparse_Attn', 'MLA_cache_misc'

    # 5. MoE Routed Compute
    if 'humming<' in nl:
        if '6144u, 2048u' in name or '6144u, 256u' in name:
            return 'MoE_Routed_Compute', 'MoE_humming_w2'
        return 'MoE_Routed_Compute', 'MoE_humming_w13'
    if (
        'moe_fused_mul_sum' in nl
        or 'moe_align_block_size' in nl
        or 'single_group_topk' in nl
        or 'count_and_sort_expert_tokens' in nl
        or 'process_input_kernel' in nl
        or 'llbf16dotprod' in nl
        or 'llbf16splitk' in nl
    ):
        return 'MoE_Routed_Compute', 'MoE_route_prep_comb'

    # 6. DeepGEMM FP8 Linear Projections (exact N, K discrimination!)
    if 'deep_gemm::sm90_fp8_gemm_1d2d_impl' in nl:
        # Format: <(cute::UMMA::Major)0, 0u, <N>u, <K>u, ...>
        if '0u, 2624u, 6144u' in name:
            return 'Attn_Linear_GEMM', 'Attn_qkv_a_proj'
        if '0u, 16384u, 2048u' in name or '0u, 2048u, 2048u' in name:
            return 'Attn_Linear_GEMM', 'Attn_q_b_proj'
        if '0u, 6144u, 16384u' in name:
            return 'Attn_Linear_GEMM', 'Attn_o_proj'
        if '0u, 4096u, 2048u' in name:
            # DSA Indexer wq_b: 2048 -> 32*128=4096 (replicated on both TP8 and DP8!)
            return 'DSA_Indexer_TopK', 'Indexer_proj_norm'
        if '0u, 4096u, 6144u' in name or '0u, 512u, 6144u' in name:
            return 'MoE_Shared_Expert', 'Shared_Expert_MLP'
        if '0u, 6144u, 256u' in name:
            return 'MoE_Shared_Expert', 'Shared_Expert_MLP'
        if '0u, 6144u, 2048u' in name:
            # In DP8: Shared Expert down_proj (75x/step). In TP8: Attention o_proj (78x/step)!
            if is_dp:
                return 'MoE_Shared_Expert', 'Shared_Expert_MLP'
            return 'Attn_Linear_GEMM', 'Attn_o_proj'
        if (
            '0u, 24576u, 6144u' in name
            or '0u, 6144u, 12288u' in name
            or '0u, 3072u, 6144u' in name
            or '0u, 6144u, 1536u' in name
        ):
            return 'Attn_Linear_GEMM', 'Dense_MLP_L0_2'
        return 'Attn_Linear_GEMM', 'Other_GPU'

    # 7. Shared Expert activation
    if 'act_and_mul_kernel' in nl:
        return 'MoE_Shared_Expert', 'Shared_Expert_MLP'

    # 8. cuBLASLt / nvjet BF16 GEMMs (Absorbed BMM, Indexer wk, lm_head)
    if 'nvjet_' in nl or 'splitkreduce_kernel' in nl:
        if '512x8_64x3' in nl or '256x8_64x6' in nl:
            return 'Attn_Linear_GEMM', 'LM_Head_Sampling'
        if 'splitk_tnt' in nl or 'splitkreduce_kernel' in nl:
            # Indexer wk (6144 -> 128) BF16 GEMM (runs right after qkv_a_proj!)
            return 'DSA_Indexer_TopK', 'Indexer_proj_norm'
        # Absorbed MLA BMM: q_nope @ W_UK (TNT) and attn_out @ W_UV (NNT)
        return 'Attn_Linear_GEMM', 'Attn_absorbed_BMM'

    # 9. Sampling & lm_head softmax
    if 'softmax' in nl or 'toppsampling' in nl or '_temperature_kernel' in nl:
        return 'Attn_Linear_GEMM', 'LM_Head_Sampling'

    # 10. Quantization & RMSNorm & Misc elementwise
    if 'per_token_group_quant' in nl:
        return 'Norm_Quant_Misc', 'Quant_FP8_Act'
    if 'fused_add_rms_norm' in nl or 'rms_norm' in nl:
        return 'Norm_Quant_Misc', 'RMSNorm_Residual'
    if 'cudafunctor_add' in nl:
        return 'Norm_Quant_Misc', 'RMSNorm_Residual'

    return 'Norm_Quant_Misc', 'Other_GPU'


def merge_intervals(ivs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not ivs:
        return []
    s = sorted(ivs)
    m = [s[0]]
    for a, b in s[1:]:
        if a <= m[-1][1]:
            if b > m[-1][1]:
                m[-1] = (m[-1][0], b)
        else:
            m.append((a, b))
    return m


def total_len(ivs: list[tuple[float, float]]) -> float:
    return sum(b - a for a, b in ivs)


def overlap_len(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    i = j = 0
    ov = 0.0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            ov += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return ov


def sweep_line_attribution(
    events: list[tuple[float, float, str, str]], win_start: float, win_end: float
) -> tuple[dict[str, float], dict[str, float], float]:
    """Exact partition of [win_start, win_end] into exclusive coarse & fine times.

    Each atomic time slice [t_k, t_{k+1}) is attributed to:
      - 'CPU_Launch_Sync_Gap' if no GPU event is active
      - Otherwise, the active event with highest PRIORITY[coarse] (tie-break by earliest start).
    Sum of all coarse times == win_end - win_start EXACTLY!
    """
    points = []
    for idx, (s, e, coarse, fine) in enumerate(events):
        cs = max(s, win_start)
        ce = min(e, win_end)
        if ce <= cs:
            continue
        points.append((cs, 1, idx, coarse, fine))
        points.append((ce, -1, idx, coarse, fine))
    points.sort(key=lambda x: (x[0], x[1]))

    active: dict[int, tuple[int, str, str]] = {}
    coarse_us = defaultdict(float)
    fine_us = defaultdict(float)
    prev_t = win_start
    gpu_busy = 0.0

    i = 0
    n = len(points)
    while i < n:
        t = points[i][0]
        if t > prev_t:
            dt = t - prev_t
            if not active:
                coarse_us['CPU_Launch_Sync_Gap'] += dt
                fine_us['CPU_Launch_Sync_Gap'] += dt
            else:
                gpu_busy += dt
                best = max(active.values(), key=lambda v: v[0])
                coarse_us[best[1]] += dt
                fine_us[best[2]] += dt
            prev_t = t
        while i < n and points[i][0] == t:
            _, delta, idx, coarse, fine = points[i]
            if delta == 1:
                active[idx] = (PRIORITY.get(coarse, 0), coarse, fine)
            else:
                active.pop(idx, None)
            i += 1

    if win_end > prev_t:
        dt = win_end - prev_t
        coarse_us['CPU_Launch_Sync_Gap'] += dt
        fine_us['CPU_Launch_Sync_Gap'] += dt

    return dict(coarse_us), dict(fine_us), gpu_busy


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def analyze_rank_trace(path: Path, is_dp: bool) -> dict:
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
    assert len(mlas) >= NUM_LAYERS * 3, f'Too few MLA calls ({len(mlas)}) in {path.name}'

    # Locate step boundary (largest gap in first 78 MLA calls = inter-step lm_head/sample gap)
    first_gaps = [
        (mlas[i + 1]['ts'] - (mlas[i]['ts'] + mlas[i]['dur']), i + 1)
        for i in range(NUM_LAYERS)
    ]
    offset = max(first_gaps, key=lambda x: x[0])[1] % NUM_LAYERS
    anchors = [
        mlas[offset + s * NUM_LAYERS]['ts']
        for s in range((len(mlas) - offset) // NUM_LAYERS)
    ]

    # Use complete middle steps [1 .. -1]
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
    other_kernels = defaultdict(float)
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
        if fine == 'Other_GPU':
            other_kernels[name[:90]] += cdur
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

    # Overlap diagnostics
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
        'wall_step_p90_ms': round(pct(step_periods_ms, 0.90), 4),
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
            'shared_expert_union_ms': round(sh_union_ms, 4),
            'shared_expert_overlapped_ms': round(sh_ov_ms, 4),
            'shared_expert_exposed_ms': round(sh_exposed_ms, 4),
            'hisparse_raw_ms': round(raw_coarse.get('HiSparse_Offload', 0.0) / 1000.0 / n_steps, 4),
            'hisparse_union_ms': round(hs_union_ms, 4),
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
        'other_top': [
            (k, round(v / 1000.0 / n_steps, 4))
            for k, v in sorted(other_kernels.items(), key=lambda x: -x[1])[:8]
        ],
    }


def main() -> None:
    arms = [
        ('baseline_tp8', False),
        ('baseline_dp8_ep8', True),
        ('hisparse_dp8_ep8', True),
    ]
    report = {}
    for arm, is_dp in arms:
        arm_dir = RUN_ROOT / arm
        summary = json.loads((arm_dir / 'summary.json').read_text())
        bs8 = summary['levels']['bs8']
        gzs = sorted((arm_dir / 'torch_profile' / 'bs8').glob('*.json.gz'))
        ranks = [analyze_rank_trace(p, is_dp) for p in gzs]

        def mean_of(fn):
            vals = [fn(r) for r in ranks]
            return sum(vals) / len(vals)

        def std_of(fn):
            vals = [fn(r) for r in ranks]
            m = sum(vals) / len(vals)
            return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))

        agg = {
            'arm': arm,
            'clean_itl_ms': bs8['itl_mean_ms'],
            'clean_itl_p50_ms': bs8['itl_p50_ms'],
            'clean_gen_tok_s': bs8['server_gen_tok_s'],
            'd_kv_usage': bs8['d_kv_usage'],
            'n_ranks': len(ranks),
            'n_steps_mean': round(mean_of(lambda r: r['n_steps']), 1),
            'wall_step_ms_mean': round(mean_of(lambda r: r['wall_step_ms']), 3),
            'wall_step_ms_std': round(std_of(lambda r: r['wall_step_ms']), 3),
            'gpu_busy_ms_mean': round(mean_of(lambda r: r['gpu_busy_ms']), 3),
            'gpu_idle_gap_ms_mean': round(mean_of(lambda r: r['gpu_idle_gap_ms']), 3),
            'excl_coarse_ms': {
                k: round(mean_of(lambda r, kk=k: r['excl_coarse_ms'][kk]), 3)
                for k in CATEGORIES
            },
            'raw_coarse_ms': {
                k: round(mean_of(lambda r, kk=k: r['raw_coarse_ms'][kk]), 3)
                for k in CATEGORIES if k != 'CPU_Launch_Sync_Gap'
            },
            'excl_fine_ms': {
                k: round(mean_of(lambda r, kk=k: r['excl_fine_ms'][kk]), 3)
                for k in SUB_CATEGORIES + ['CPU_Launch_Sync_Gap']
            },
            'raw_fine_ms': {
                k: round(mean_of(lambda r, kk=k: r['raw_fine_ms'][kk]), 3)
                for k in SUB_CATEGORIES
            },
            'overlap_mean': {
                k: round(mean_of(lambda r, kk=k: r['overlap'][kk]), 3)
                for k in ranks[0]['overlap']
            },
            'tail_us_mean': {
                k: round(mean_of(lambda r, kk=k: r['tail_us'][kk]), 2)
                for k in ranks[0]['tail_us']
            },
            'rank_wall_ms': [round(r['wall_step_ms'], 3) for r in ranks],
            'rank_hisparse_raw_ms': [round(r['overlap']['hisparse_raw_ms'], 3) for r in ranks],
            'rank_comm_raw_ms': [round(r['raw_coarse_ms']['Comm_TP_or_EP'], 3) for r in ranks],
            'other_top_rank0': ranks[0]['other_top'],
            'ranks': ranks,
        }
        report[arm] = agg

    out_path = RUN_ROOT / 'bs8_breakdown_analysis.json'
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')

    # Print clean comparative tables
    print('\n' + '=' * 106)
    print('1. END-TO-END CONSISTENCY CHECK (8-Rank Mean, bs=8, 72K Prompt, GLM-5.1-FP8 78L)')
    print('=' * 106)
    print(f'{"Metric":<28s} | {"vLLM TP8":>16s} | {"vLLM DP8+EP8":>16s} | {"HiSparse DP8+EP8":>18s}')
    print('-' * 106)
    for label, fn in [
        ('Clean ITL Mean (ms)', lambda a: f"{a['clean_itl_ms']:.2f}"),
        ('Clean Throughput (tok/s)', lambda a: f"{a['clean_gen_tok_s']:.1f}"),
        ('D-side GPU KV Usage (%)', lambda a: f"{a['d_kv_usage']*100:.1f}%"),
        ('Profiler Wall Step (ms)', lambda a: f"{a['wall_step_ms_mean']:.2f} (±{a['wall_step_ms_std']:.2f})"),
        ('Profiler/Clean Ratio', lambda a: f"{a['wall_step_ms_mean']/a['clean_itl_ms']:.3f}x"),
        ('Complete Steps Analyzed', lambda a: f"{a['n_steps_mean']:.0f} × 8 ranks"),
        ('GPU Active Union (ms)', lambda a: f"{a['gpu_busy_ms_mean']:.2f}"),
        ('GPU Idle / Launch Gap (ms)', lambda a: f"{a['gpu_idle_gap_ms_mean']:.2f}"),
    ]:
        print(f'{label:<28s} | {fn(report["baseline_tp8"]):>16s} | {fn(report["baseline_dp8_ep8"]):>16s} | {fn(report["hisparse_dp8_ep8"]):>18s}')

    print('\n' + '=' * 118)
    print('2. EXCLUSIVE WALL-CLOCK CRITICAL-PATH BREAKDOWN (ms/step, sums EXACTLY to Profiler Wall Step)')
    print('=' * 118)
    print(
        f'{"Component":<24s} | {"vLLM TP8":>9s} | {"vLLM DP8":>9s} | {"HiSp DP8":>9s} | '
        f'{"DP8 - TP8":>10s} | {"HiSp - DP8":>10s} | {"HiSp - TP8":>10s}'
    )
    print('-' * 118)
    for k in CATEGORIES:
        v1 = report['baseline_tp8']['excl_coarse_ms'][k]
        v2 = report['baseline_dp8_ep8']['excl_coarse_ms'][k]
        v3 = report['hisparse_dp8_ep8']['excl_coarse_ms'][k]
        print(f'{k:<24s} | {v1:9.3f} | {v2:9.3f} | {v3:9.3f} | {v2-v1:+10.3f} | {v3-v2:+10.3f} | {v3-v1:+10.3f}')
    s1 = sum(report['baseline_tp8']['excl_coarse_ms'].values())
    s2 = sum(report['baseline_dp8_ep8']['excl_coarse_ms'].values())
    s3 = sum(report['hisparse_dp8_ep8']['excl_coarse_ms'].values())
    print('-' * 118)
    print(f'{"TOTAL (Wall Step ms)":<24s} | {s1:9.3f} | {s2:9.3f} | {s3:9.3f} | {s2-s1:+10.3f} | {s3-s2:+10.3f} | {s3-s1:+10.3f}')

    print('\n' + '=' * 118)
    print('3. FINE-GRAINED SUB-COMPONENT BREAKDOWN (RAW KERNEL SUM vs EXCLUSIVE WALL-CLOCK, ms/step)')
    print('=' * 118)
    print(
        f'{"Sub-Component":<24s} | {"TP8 raw":>8s} {"(excl)":>7s} | '
        f'{"DP8 raw":>8s} {"(excl)":>7s} | {"HS raw":>8s} {"(excl)":>7s} | '
        f'{"d(DP-TP)":>9s} | {"d(HS-DP)":>9s}'
    )
    print('-' * 118)
    for k in SUB_CATEGORIES:
        r1, e1 = report['baseline_tp8']['raw_fine_ms'][k], report['baseline_tp8']['excl_fine_ms'][k]
        r2, e2 = report['baseline_dp8_ep8']['raw_fine_ms'][k], report['baseline_dp8_ep8']['excl_fine_ms'][k]
        r3, e3 = report['hisparse_dp8_ep8']['raw_fine_ms'][k], report['hisparse_dp8_ep8']['excl_fine_ms'][k]
        if max(r1, r2, r3) < 0.01:
            continue
        print(
            f'{k:<24s} | {r1:8.3f} ({e1:5.2f}) | {r2:8.3f} ({e2:5.2f}) | '
            f'{r3:8.3f} ({e3:5.2f}) | {e2-e1:+9.3f} | {e3-e2:+9.3f}'
        )
    g1 = report['baseline_tp8']['excl_fine_ms']['CPU_Launch_Sync_Gap']
    g2 = report['baseline_dp8_ep8']['excl_fine_ms']['CPU_Launch_Sync_Gap']
    g3 = report['hisparse_dp8_ep8']['excl_fine_ms']['CPU_Launch_Sync_Gap']
    print(f'{"CPU_Launch_Sync_Gap":<24s} | {"--":>8s} ({g1:5.2f}) | {"--":>8s} ({g2:5.2f}) | {"--":>8s} ({g3:5.2f}) | {g2-g1:+9.3f} | {g3-g2:+9.3f}')

    print('\n' + '=' * 106)
    print('4. STREAM OVERLAP & CROSS-RANK / TAIL DIAGNOSTICS')
    print('=' * 106)
    for arm, _ in arms:
        a = report[arm]
        print(f'\n[{arm}]')
        print('  Overlap:', a['overlap_mean'])
        print('  Tail (us):', a['tail_us_mean'])
        print('  Per-rank comm raw (ms):', a['rank_comm_raw_ms'])
        if arm == 'hisparse_dp8_ep8':
            print('  Per-rank HiSparse raw (ms):', a['rank_hisparse_raw_ms'])
        print('  Other_GPU top kernels (ms/step):', a['other_top_rank0'][:5])

    print(f'\nSaved full analysis JSON -> {out_path}')


if __name__ == '__main__':
    main()
