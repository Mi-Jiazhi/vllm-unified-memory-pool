#!/usr/bin/env python3
"""Per-step kernel breakdown of D's torch traces at several batch sizes.

The batch comes from the ``execute_context_*_generation_<B>(<B>)`` annotations;
decode steps are counted by the sampler kernel (one launch per step), whose
start-to-start median is the GPU step period. GPU busy time is the union of
all kernel intervals (streams overlap). Kernels are grouped by their template
arguments with tile shapes stripped, so a tile-config switch shows up as a
time change of the same GEMM, and per-config times are listed separately.

--families prints per-step time of kernel families (tile parameters
ignored) at every batch.

Usage: analyze_traces.py TRACE.json.gz... [--compare A B] [--top N] [--families]
"""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

STEP_RE = re.compile(r'execute_context_\d+\(\d+\)_generation_(\d+)\(')
SAMPLER = '_gumbel_sample_kernel'


FAMILIES = [
    ('DeepGEMM FP8 dense GEMM', re.compile(r'sm90_fp8_gemm_1d2d_impl')),
    ('swap-AB FP8 dense GEMM (fix 12)', re.compile(r'fp8_gemm_kernel_swapAB')),
    ('cuBLASLt GEMM (nvjet)', re.compile(r'^nvjet_|cublasLt::splitKreduce')),
    ('mHC pre-norm TF32 GEMM', re.compile(r'tf32_hc_prenorm_gemm')),
    ('MoE (Marlin / Humming)', re.compile(r'marlin_moe|^void humming|moe_align|topkGating|act_and_mul')),
    ('all-reduce / all-gather', re.compile(r'all_reduce|AllGather|AllReduce|ncclDevKernel')),
    ('sparse MLA decode', re.compile(r'flash_fwd_splitkv_mla|get_mla_metadata|combine')),
    ('indexer (mqa logits + top-k)', re.compile(r'paged_mqa_logits|FilteredTopK|topk', re.I)),
    ('sampling', re.compile(r'gumbel|sample|softmax', re.I)),
]


def family(name: str) -> str:
    return next((f for f, rx in FAMILIES if rx.search(name)), 'other')


def short(name: str, n: int = 120) -> str:
    name = re.sub(r'\s+', ' ', name)
    return name if len(name) <= n else name[:n - 3] + '...'


def load(path: Path) -> dict:
    events = json.load(gzip.open(path))['traceEvents']
    batches = Counter(int(m.group(1)) for e in events if e.get('cat') == 'gpu_user_annotation'
                      for m in [STEP_RE.search(e.get('name', ''))] if m)
    kernels = sorted((e['ts'], e['dur'], e['name']) for e in events
                     if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset'))
    samples = [ts for ts, _, name in kernels if name.startswith(SAMPLER)]
    n = len(samples)
    periods = sorted(b - a for a, b in zip(samples, samples[1:]))
    busy, end = 0.0, None
    for ts, dur, _ in kernels:
        if end is None or ts >= end:
            busy += dur
            end = ts + dur
        elif ts + dur > end:
            busy += ts + dur - end
            end = ts + dur
    per_kernel = defaultdict(float)
    for _, dur, name in kernels:
        per_kernel[short(name)] += dur
    return {'batch': batches.most_common(1)[0][0], 'steps': n, 'period_us': periods[len(periods) // 2],
            'busy_us': busy / n, 'kernels': {k: v / n for k, v in per_kernel.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('traces', nargs='+', type=Path)
    ap.add_argument('--compare', nargs=2, type=int)
    ap.add_argument('--top', type=int, default=14)
    ap.add_argument('--families', action='store_true')
    args = ap.parse_args()
    runs = sorted((load(p) for p in args.traces), key=lambda r: r['batch'])
    print('| batch | steps | GPU step period us (median) | GPU busy us / step | idle us / step |')
    print('| ---: | ---: | ---: | ---: | ---: |')
    for r in runs:
        print(f"| {r['batch']} | {r['steps']} | {r['period_us']:.0f} | {r['busy_us']:.0f} | "
              f"{r['period_us'] - r['busy_us']:.0f} |")
    if args.families:
        fam = [defaultdict(float) for _ in runs]
        for f, r in zip(fam, runs):
            for name, t in r['kernels'].items():
                f[family(name)] += t
        names = [f for f, _ in FAMILIES] + ['other']
        print('\nkernel time per step by family (us; streams overlap, so the sum exceeds busy time)')
        print('| family | ' + ' | '.join(str(r['batch']) for r in runs) + ' |')
        print('| --- |' + ' ---: |' * len(runs))
        for n in names:
            print(f'| {n} | ' + ' | '.join(f'{f[n]:.0f}' for f in fam) + ' |')
    if args.compare:
        a, b = (next(r for r in runs if r['batch'] == x) for x in args.compare)
        names = set(a['kernels']) | set(b['kernels'])
        rows = sorted(((b['kernels'].get(n, 0) - a['kernels'].get(n, 0), n) for n in names), reverse=True)
        print(f"\nkernel time per step, batch {a['batch']} -> {b['batch']} (us)")
        print(f"| kernel | {a['batch']} | {b['batch']} | delta |")
        print('| --- | ---: | ---: | ---: |')
        for d, n in rows[:args.top] + rows[-6:]:
            print(f"| {n} | {a['kernels'].get(n, 0):.1f} | {b['kernels'].get(n, 0):.1f} | {d:+.1f} |")
        print(f"| (all) | {sum(a['kernels'].values()):.1f} | {sum(b['kernels'].values()):.1f} | "
              f"{sum(b['kernels'].values()) - sum(a['kernels'].values()):+.1f} |")


if __name__ == '__main__':
    main()
