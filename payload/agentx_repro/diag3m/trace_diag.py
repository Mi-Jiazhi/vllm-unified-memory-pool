#!/usr/bin/env python3
"""Compare GPU kernel time of two torch-profiler traces (one P rank each).

Usage: trace_diag.py LABEL_A TRACE_A LABEL_B TRACE_B [--top N]
Sums device-side kernel durations by category and by kernel name over the
whole trace (both traces cover the same cold 64K prefill, 8 engine steps).
"""

import argparse
import gzip
import json
import re
from collections import Counter

CATEGORIES = [
    ('attention (flash/sparse mla)', r'flash|mla|sparse_attn|fmha|attention|attn'),
    ('indexer / top-k', r'index|topk|top_k|mqa_logits|logits'),
    ('MoE (marlin / experts)', r'marlin|moe|expert|fused_moe|grouped'),
    ('dense GEMM', r'gemm|cutlass|sm90|nvjet|deep_gemm|matmul|cublas|fp8_gemm|einsum'),
    ('collectives (NCCL)', r'nccl|allreduce|all_reduce|allgather|reduce_scatter|cross_device'),
    ('unified KV / cache ops', r'ukv|unified|permut|bundle|reshape_and_cache|cache|scatter|gather|slot'),
    ('copy / memset', r'memcpy|memset|copy|Memcpy|Memset'),
    ('elementwise / norm / act', r'elementwise|vectorized|norm|silu|act|rope|rotary|softmax|reduce|add|mul|cast|quant'),
]


def load(path):
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt') as handle:
        trace = json.load(handle)
    events = trace['traceEvents'] if isinstance(trace, dict) else trace
    kernels = [e for e in events if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]
    span = (max(e['ts'] + e['dur'] for e in kernels) - min(e['ts'] for e in kernels)) / 1e3 if kernels else 0
    return kernels, span


def categorize(name):
    lowered = name.lower()
    for label, pattern in CATEGORIES:
        if re.search(pattern, lowered):
            return label
    return 'other'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('label_a')
    parser.add_argument('trace_a')
    parser.add_argument('label_b')
    parser.add_argument('trace_b')
    parser.add_argument('--top', type=int, default=15)
    args = parser.parse_args()
    data = {}
    for label, path in ((args.label_a, args.trace_a), (args.label_b, args.trace_b)):
        kernels, span = load(path)
        by_cat, by_name, streams = Counter(), Counter(), Counter()
        for e in kernels:
            by_cat[categorize(e['name'])] += e['dur'] / 1e3
            by_name[e['name'][:90]] += e['dur'] / 1e3
            streams[(e.get('args') or {}).get('stream', '?')] += e['dur'] / 1e3
        data[label] = (by_cat, by_name, span, len(kernels), streams)
        print(f'{label}: {len(kernels)} kernels, GPU busy {sum(by_cat.values()):.0f} ms over a {span:.0f} ms span; '
              f'streams {dict((k, round(v)) for k, v in streams.most_common(4))}')
    a, b = data[args.label_a], data[args.label_b]
    print(f'\n{"category":32s} {args.label_a:>12s} {args.label_b:>12s} {"diff ms":>10s} {"ratio":>7s}')
    for label in [c for c, _ in CATEGORIES] + ['other']:
        x, y = a[0].get(label, 0), b[0].get(label, 0)
        print(f'{label:32s} {x:12.0f} {y:12.0f} {x - y:10.0f} {x / y if y else float("inf"):7.2f}')
    total_a, total_b = sum(a[0].values()), sum(b[0].values())
    print(f'{"TOTAL":32s} {total_a:12.0f} {total_b:12.0f} {total_a - total_b:10.0f} {total_a / total_b:7.2f}')
    print(f'\ntop kernels by extra time in {args.label_a}:')
    names = set(a[1]) | set(b[1])
    diffs = sorted(names, key=lambda n: -(a[1].get(n, 0) - b[1].get(n, 0)))
    for name in diffs[:args.top]:
        print(f'  {a[1].get(name, 0):9.0f} {b[1].get(name, 0):9.0f}  {name}')


if __name__ == '__main__':
    main()
