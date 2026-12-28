#!/usr/bin/env python3
"""Adaptive threshold (at / atg, three eta values) vs fixed threshold and load-based routing on 5P3D."""
import sys, glob, collections, random
sys.path.insert(0, '.')
from analyze import read_rows
from bootstrap import rate, ci, max_lend
rows = read_rows(sorted(glob.glob('results/sweep_5p3d_fine*.jsonl.gz')) + sorted(glob.glob('results/sweep_5p3d_adapt_*.jsonl.gz')))
data = collections.defaultdict(lambda: collections.defaultdict(dict))
for r in rows:
    eta = r['extra'].get('eta')
    key = (r['policy'], r['theta']) if r['policy'] not in ('at', 'atg') else (r['policy'], eta if eta is not None else 0.002)
    data[key][(r['lend'], r['lanes'])][r['seed']] = r
lends = [0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
lanes = sorted({r['lanes'] for r in rows})
seeds = sorted({r['seed'] for r in rows})
show = [('lwg', 5.0), ('ftg', 10.0)] + [(p, e) for p in ('at', 'atg') for e in (0.0005, 0.002, 0.01)]
name = lambda v: {'lwg': '按排队时间路由(查账)', 'ftg': 'LEASH 固定 θ=10(查账)'}.get(v[0], f'{v[0]} η={v[1]:g}')
point = {v: [rate(data[v], x, lanes, seeds, 100, 80) for x in lends] for v in show}
rng = random.Random(0); boots = {v: [] for v in show}
for _ in range(300):
    s = [rng.choice(seeds) for _ in seeds]
    for v in show:
        boots[v].append([rate(data[v], x, lanes, s, 100, 80) for x in lends])
print('max sustainable req/s (5P3D, SLO TTFT p90<=100s ITL p90<=80ms, 16 seeds)')
print(f'{"policy":24s}' + ''.join(f'{x:>8.0%}' for x in lends) + '   >=95%峰值时最大借出')
peak = max(point[('lwg', 5.0)])
for v in show:
    est = max_lend(point[v], lends, 0.95 * peak)
    bs = [b for b in (max_lend(b, lends, 0.95 * peak) for b in boots[v]) if b is not None]
    lo, hi = ci(bs) if bs else (None, None)
    iso = f'{est:.1%} [{lo:.1%},{hi:.1%}]' if est is not None and lo is not None else 'n/a'
    print(f'{name(v):24s}' + ''.join(f'{p:8.3f}' for p in point[v]) + f'   {iso}')
for base in (('ftg', 10.0),):
    print(f'paired diff vs {name(base)}: % [95% CI req/s]')
    for v in show:
        if v[0] not in ('atg', 'at'): continue
        cells = []
        for i in range(len(lends)):
            d = [b[i] - a[i] for a, b in zip(boots[base], boots[v])]
            lo, hi = ci(d); rel = (point[v][i] - point[base][i]) / point[base][i]
            cells.append(f'{rel:+.1%}{"*" if lo > 0 or hi < 0 else " "}')
        print(f'{name(v):24s}' + ''.join(f'{c:>8s}' for c in cells))
