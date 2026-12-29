#!/usr/bin/env python3
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path


def load_trace(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8', errors='replace') as f:
        return json.load(f).get('traceEvents', [])


def classify_kernel(name: str) -> str:
    n = name.lower()
    if 'humming' in n or 'moe_' in n or 'moealign' in n or 'grouped_topk' in n:
        return '1_moe_humming'
    if 'reject' in n or 'gumbel' in n or 'softmax' in n or 'flashinfer' in n or 'top_k' in n or 'top_p' in n or 'argmax' in n or 'multinomial' in n:
        return '2_vocab_sample_reject'
    if '129280' in n or 'lm_head' in n or 'vocab' in n:
        return '2_vocab_sample_reject'
    if 'peer_fetch' in n or 'ukv' in n or 'staging' in n or 'c4a' in n:
        return '5_ukv_overhead'
    if 'nccl' in n or 'allreduce' in n or 'all_reduce' in n or 'allgather' in n or 'symm_mem' in n or 'reduce_scatter' in n:
        return '4_attn_dense_comm'
    if 'mla' in n or 'deep_gemm' in n or 'cutlass' in n or 'cublas' in n or 'gemm' in n or 'indexer' in n or 'rmsnorm' in n or 'rope' in n or 'rotary' in n or 'silu' in n or 'quant' in n:
        return '4_attn_dense_comm'
    return 'other'


def analyze_file(path: Path) -> dict:
    events = load_trace(path)
    # Count decode steps via CUDAGraph launch or execute_model / propose
    # Use cudaGraphLaunch count or distinct step markers
    gpu_kernels = [e for e in events if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]
    cpu_ops = [e for e in events if e.get('ph') == 'X' and e.get('cat') in ('cpu_op', 'user_annotation', 'python_function')]

    # Estimate number of steps from execute_model or cudaGraphLaunch
    graph_launches = [e for e in events if e.get('ph') == 'X' and 'cudaGraphLaunch' in e.get('name', '')]
    # Also check step time span
    if not gpu_kernels:
        return {'error': 'no_gpu_kernels'}
    t_min = min(e['ts'] for e in gpu_kernels)
    t_max = max(e['ts'] + e.get('dur', 0) for e in gpu_kernels)
    total_span_ms = (t_max - t_min) / 1000.0

    # Group kernels by bucket and top individual names
    bucket_us = defaultdict(float)
    kernel_us = defaultdict(float)
    kernel_cnt = defaultdict(int)
    for k in gpu_kernels:
        dur = float(k.get('dur', 0.0))
        name = k.get('name', '')
        b = classify_kernel(name)
        bucket_us[b] += dur
        kernel_us[name] += dur
        kernel_cnt[name] += 1

    # Count distinct target steps (e.g. flash_mla / humming_moe / nccl)
    # In PP2 with 2 microbatches, each step runs ~60 layers. Let's report both total_ms and top kernels.
    top_kernels = sorted(kernel_us.items(), key=lambda x: -x[1])[:15]
    # Check CPU sample / rejection / stack ops
    cpu_sample_us = sum(
        float(e.get('dur', 0.0))
        for e in cpu_ops
        if any(k in e.get('name', '').lower() for k in ('rejection', 'sample', 'draft_probs', 'compute_logits', 'propose'))
    )
    return {
        'span_ms': round(total_span_ms, 2),
        'num_graph_launches': len(graph_launches),
        'buckets_total_ms': {k: round(v / 1000.0, 2) for k, v in sorted(bucket_us.items())},
        'cpu_sample_total_ms': round(cpu_sample_us / 1000.0, 2),
        'top_kernels_ms': [(name[:90], round(us / 1000.0, 2), kernel_cnt[name]) for name, us in top_kernels],
    }


def main() -> None:
    trace_dir = Path(sys.argv[1])
    out = {}
    for pat in ('*pp0_tp0*', '*pp1_tp0*'):
        files = sorted(trace_dir.glob(f'{pat}.pt.trace.json*'))
        if files:
            out[files[0].name] = analyze_file(files[0])
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
