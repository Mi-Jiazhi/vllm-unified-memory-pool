#!/usr/bin/env python3
"""Diagnostics only: per-step breakdown of a D torch-profiler trace.

Usage: analyze_decode_trace.py TRACE.pt.trace.json.gz [--min-generation N] [--json OUT]

Steps are vLLM's execute_context_*_generation_* annotations with no prefill
tokens. Within the GPU span from the first to the last profiled decode step,
kernel time is split into categories (overlapping kernels counted once, by
the first matching category) and the rest is GPU idle.
"""

import argparse
import collections
import gzip
import json
import re

STEP = re.compile(r'execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)')
CATEGORIES = (
    ('ukv_wait', ('wait_completion', 'spin_publish', 'wait_request_slot')),
    ('ukv_other', ('ukv_',)),
    ('nccl', ('nccl',)),
    ('attention', ('sparse', 'flash', 'mla', 'attn', 'indexer', 'mqa_logits', 'topk')),
    ('gemm_moe', ('gemm', 'nvjet', 'marlin', 'cutlass', 'moe')),
)


def category(name: str) -> str:
    low = name.lower()
    for label, keys in CATEGORIES:
        if any(k in low for k in keys):
            return label
    return 'other'


def union_length(intervals):
    total, end = 0.0, None
    for start, stop in sorted(intervals):
        if end is None or start > end:
            total += stop - start
            end = stop
        elif stop > end:
            total += stop - end
            end = stop
    return total


def analyze(path: str, min_generation: int) -> dict:
    events = json.load(gzip.open(path))['traceEvents']
    cpu_steps, gpu_steps = [], []
    for e in events:
        m = STEP.fullmatch(e.get('name', ''))
        if not m or int(m.group(2)) != 0 or int(m.group(4)) < min_generation:
            continue
        span = (e['ts'], e['ts'] + e['dur'])
        (gpu_steps if e.get('cat') == 'gpu_user_annotation' else cpu_steps).append(span)
    if not gpu_steps:
        raise SystemExit(f'{path}: no decode steps with generation >= {min_generation}')
    gpu_steps.sort()
    cpu_steps.sort()
    # The GPU annotation repeats per graph segment; CPU annotations are one per step.
    lo, hi = gpu_steps[0][0], max(stop for _, stop in gpu_steps)
    kernels = [(e['ts'], e['ts'] + e['dur'], e['name']) for e in events
               if e.get('cat') == 'kernel' and e['ts'] >= lo and e['ts'] + e['dur'] <= hi]
    by_cat = collections.defaultdict(list)
    for start, stop, name in kernels:
        by_cat[category(name)].append((start, stop))
    span = hi - lo
    n = len(cpu_steps) or len(gpu_steps)
    claimed, out = [], {}
    for label, _ in CATEGORIES + (('other', ()),):
        exclusive = union_length(claimed + by_cat[label]) - union_length(claimed)
        claimed += by_cat[label]
        out[label] = round(exclusive / n / 1e3, 3)
    busy = union_length(claimed)
    out['gpu_idle'] = round((span - busy) / n / 1e3, 3)
    launches = [e for e in events if e.get('cat') == 'cuda_runtime' and 'GraphLaunch' in e.get('name', '')
                and lo <= e['ts'] <= hi]
    totals = collections.Counter()
    counts = collections.Counter()
    for start, stop, name in kernels:
        totals[name[:90]] += stop - start
        counts[name[:90]] += 1
    starts = [s for s, _ in cpu_steps]
    periods = [b - a for a, b in zip(starts, starts[1:])]
    return {
        'trace': path, 'steps': n, 'gpu_annotations': len(gpu_steps),
        'cpu_step_ms_mean': round(sum(b - a for a, b in cpu_steps) / len(cpu_steps) / 1e3, 3)
        if cpu_steps else None,
        'batch_sizes': sorted({int(STEP.fullmatch(e['name']).group(4)) for e in events
                               if e.get('cat') == 'gpu_user_annotation' and STEP.fullmatch(e.get('name', ''))
                               and int(STEP.fullmatch(e['name']).group(2)) == 0}),
        'step_period_ms_mean': round(sum(periods) / len(periods) / 1e3, 3) if periods else None,
        'gpu_span_per_step_ms': round(span / n / 1e3, 3),
        'gpu_busy_frac': round(busy / span, 3),
        'per_step_ms': out,
        'graph_launches_per_step': round(len(launches) / n, 1),
        'graph_launch_cpu_ms_per_step': round(sum(e['dur'] for e in launches) / n / 1e3, 3),
        'top_kernels_ms_per_step': [(name, counts[name] / n, round(t / n / 1e3, 3))
                                    for name, t in totals.most_common(15)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('traces', nargs='+')
    parser.add_argument('--min-generation', type=int, default=8)
    parser.add_argument('--json')
    args = parser.parse_args()
    results = [analyze(path, args.min_generation) for path in args.traces]
    for r in results:
        print(json.dumps({k: v for k, v in r.items() if k != 'top_kernels_ms_per_step'}))
        for name, per_step, ms in r['top_kernels_ms_per_step']:
            print(f'    {ms:8.3f} ms  x{per_step:5.1f}  {name}')
    if args.json:
        with open(args.json, 'w') as sink:
            json.dump(results, sink, indent=2)


if __name__ == '__main__':
    main()
