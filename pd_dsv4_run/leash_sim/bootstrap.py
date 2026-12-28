#!/usr/bin/env python3
"""Paired bootstrap over seeds for the fine sweep.

Seeds are common random numbers (a seed fixes every lane's trace sequence),
so policies are compared on the same resampled seed sets. Reports, per lend
fraction, the max sustainable req/s under the SLO with a 95% interval, the
paired difference of each policy against `lw` (queue-time routing, same
guard), and the largest guaranteed lend that still sustains a target rate.

Usage: python bootstrap.py results/sweep_5p3d_fine*.jsonl.gz [--ttft 100] [--itl 80] [--json out.json]
"""

import argparse
import collections
import json
import random

from analyze import read_rows, sustainable


def load(paths):
    rows = read_rows(paths)
    data = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in rows:
        data[(r['policy'], r['theta'])][(r['lend'], r['lanes'])][r['seed']] = r
    seeds = sorted({r['seed'] for r in rows})
    lends = sorted({r['lend'] for r in rows})
    lanes = sorted({r['lanes'] for r in rows})
    return rows, data, seeds, lends, lanes


def rate(cells, lend, lanes, seeds, ttft, itl):
    pts = []
    for n in lanes:
        runs = [cells[(lend, n)][s] for s in seeds if s in cells[(lend, n)]]
        if runs:
            k = len(runs)
            pts.append({'lanes': n, 'req_s': sum(r['req_s'] for r in runs) / k,
                        'ttft_p90': sum(r['ttft_p90'] for r in runs) / k,
                        'itl_p90': sum(r['itl_p90'] for r in runs) / k, 'runs': runs})
    best = sustainable(pts, ttft, itl)
    return best[0] if best else 0.0


def max_lend(curve, lends, target):
    best = None
    for i, x in enumerate(lends):
        if curve[i] >= target:
            best = x
            if i + 1 < len(lends) and curve[i + 1] < target:
                best = x + (curve[i] - target) / (curve[i] - curve[i + 1]) * (lends[i + 1] - x)
    return best


def ci(values):
    values = sorted(values)
    return values[int(0.025 * len(values))], values[min(len(values) - 1, int(0.975 * len(values)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--ttft', type=float, default=100.0)
    ap.add_argument('--itl', type=float, default=80.0)
    ap.add_argument('--boot', type=int, default=300)
    ap.add_argument('--json')
    args = ap.parse_args()
    rows, data, seeds, lends, lanes = load(args.paths)
    variants = sorted(data)
    point = {v: [rate(data[v], x, lanes, seeds, args.ttft, args.itl) for x in lends] for v in variants}
    picks = []
    for kind in ('ft', 'ftg'):
        cands = [v for v in variants if v[0] == kind]
        if cands:
            picks.append(max(cands, key=lambda v: sum(point[v])))
    gtheta = picks[-1]
    show = [v for v in (('rr', 5.0), ('lw', 5.0), ('lwg', 5.0), ('at', 5.0)) if v in data] + picks
    rng = random.Random(0)
    boots = {v: [] for v in show}
    for _ in range(args.boot):
        sample = [rng.choice(seeds) for _ in seeds]
        for v in show:
            boots[v].append([rate(data[v], x, lanes, sample, args.ttft, args.itl) for x in lends])
    name = lambda v: v[0] if v[0] not in ('ft', 'ftg') else f'{v[0]}(theta={v[1]:g})'
    print(f'{rows[0]["topology"]}: {len(seeds)} seeds, SLO TTFT p90 <= {args.ttft:g}s ITL p90 <= {args.itl:g}ms')
    print('max sustainable req/s [95% CI]')
    print('policy           ' + ''.join(f'{x:>20.0%}' for x in lends))
    for v in show:
        cells = []
        for i, x in enumerate(lends):
            lo, hi = ci([b[i] for b in boots[v]])
            cells.append(f'{point[v][i]:.3f} [{lo:.3f},{hi:.3f}]')
        print(f'{name(v):16s} ' + ''.join(f'{c:>20s}' for c in cells))
    diffs_out = {}
    for base in [b for b in (('lw', 5.0), ('lwg', 5.0)) if b in boots]:
        print(f'paired difference vs {name(base)} (% of {name(base)}) [95% CI of req/s difference]')
        for v in show:
            if v == base:
                continue
            cells = []
            for i, x in enumerate(lends):
                diffs = [b[i] - a[i] for a, b in zip(boots[base], boots[v])]
                lo, hi = ci(diffs)
                rel = (point[v][i] - point[base][i]) / max(1e-9, point[base][i])
                cells.append(f'{rel:+.1%} [{lo:+.3f},{hi:+.3f}]')
                diffs_out.setdefault(f'{name(v)} vs {name(base)}', []).append((rel, lo, hi))
            print(f'{name(v):16s} ' + ''.join(f'{c:>20s}' for c in cells))
    peak = max(max(point[b]) for b in (('lw', 5.0), ('lwg', 5.0)) if b in point)
    iso = {}
    print(f'largest guaranteed lend sustaining a target rate (best load-based peak {peak:.3f})')
    for frac in (0.9, 0.95):
        target = frac * peak
        row = {}
        for v in show:
            est = max_lend(point[v], lends, target)
            bs = [max_lend(b, lends, target) for b in boots[v]]
            bs = [b for b in bs if b is not None]
            row[name(v)] = (est, ci(bs) if bs else (None, None))
        iso[frac] = row
        print(f'  >= {frac:.0%} of lw peak ({target:.3f}): ' + '; '.join(
            f'{k} {e:.1%} [{c[0]:.1%},{c[1]:.1%}]' if e is not None and c[0] is not None else f'{k} n/a'
            for k, (e, c) in row.items()))
    if args.json:
        json.dump({'topology': rows[0]['topology'], 'lends': lends, 'ttft': args.ttft, 'itl': args.itl,
                   'global_theta': gtheta[1],
                   'point': {name(v): point[v] for v in variants},
                   'ci': {name(v): [ci([b[i] for b in boots[v]]) for i in range(len(lends))] for v in show},
                   'iso': {str(k): v for k, v in iso.items()}, 'diffs': diffs_out}, open(args.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
