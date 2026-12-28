#!/usr/bin/env python3
"""Shared pool (no ledger) vs ledger, each with load-based and LEASH routing.

Both sweeps use the same scenario and seeds, so the bootstrap resamples one
seed set per replicate and evaluates every variant on it (paired). The shared
pool has no lend fraction; the ledger variants are reported per lend fraction
and at their best one.

Usage: python compare_pool.py LEDGER.jsonl.gz SHARED.jsonl.gz [--boot 300]
"""

import argparse
import random
import statistics as st

from analyze import sustainable
from bootstrap import ci, load


def curve(cells, lend, lanes, seeds):
    pts = []
    for n in lanes:
        runs = [cells[(lend, n)][s] for s in seeds if s in cells[(lend, n)]]
        if runs:
            k = len(runs)
            pts.append({'lanes': n, 'req_s': sum(r['req_s'] for r in runs) / k,
                        'ttft_p90': sum(r['ttft_p90'] for r in runs) / k,
                        'itl_p90': sum(r['itl_p90'] for r in runs) / k, 'runs': runs})
    return pts


def rate(cells, lend, lanes, seeds, ttft, itl):
    best = sustainable(curve(cells, lend, lanes, seeds), ttft, itl)
    return (best[0], best[1]) if best else (0.0, None)


def detail(p):
    if p is None:
        return 'n/a'
    runs = p['runs']
    m = lambda f: st.mean(f(r) for r in runs)
    return (f"lanes {p['lanes']:3d} TTFT p90 {p['ttft_p90']:5.1f} ITL p90 {p['itl_p90']:4.1f} | "
            f"P1 busy {m(lambda r: r['L']['busy']):.2f} P2 busy {m(lambda r: r['F']['busy']):.2f} | "
            f"P1 own p99 {m(lambda r: r['L']['own_p99']):4.1f} lent mean {m(lambda r: r['L']['lent']):4.1f} "
            f"max {m(lambda r: r['L']['lent_max']):4.1f} | D active {m(lambda r: r['D']['active']):4.1f} "
            f"queue {m(lambda r: r['D']['queue']):4.1f} | P1 tok share "
            f"{m(lambda r: r['lender_tok_share']):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ledger')
    ap.add_argument('shared')
    ap.add_argument('--ttft', type=float, default=100.0)
    ap.add_argument('--itl', type=float, default=80.0)
    ap.add_argument('--boot', type=int, default=300)
    args = ap.parse_args()
    _, ldata, lseeds, lends, llanes = load([args.ledger])
    _, sdata, sseeds, _, slanes = load([args.shared])
    seeds = sorted(set(lseeds) & set(sseeds))
    T, I = args.ttft, args.itl

    def pick(data, kind, lend_list, lanes):
        cands = [v for v in data if v[0] == kind]
        return max(cands, key=lambda v: sum(rate(data[v], x, lanes, seeds, T, I)[0]
                                            for x in lend_list))

    s_ft = pick(sdata, 'ft', [0.0], slanes)
    l_ftg = pick(ldata, 'ftg', lends, llanes)
    variants = {
        'shared lw': (sdata[('lw', 5.0)], [0.0], slanes),
        f'shared ft(theta={s_ft[1]:g})': (sdata[s_ft], [0.0], slanes),
        'ledger lwg': (ldata[('lwg', 5.0)], lends, llanes),
        f'ledger ftg(theta={l_ftg[1]:g})': (ldata[l_ftg], lends, llanes),
    }
    names = list(variants)

    def evaluate(sample):
        return {k: [rate(cells, x, lanes, sample, T, I)[0] for x in xs]
                for k, (cells, xs, lanes) in variants.items()}

    point = evaluate(seeds)
    rng = random.Random(0)
    boots = [evaluate([rng.choice(seeds) for _ in seeds]) for _ in range(args.boot)]

    print(f'2P1D, {len(seeds)} paired seeds, SLO TTFT p90 <= {T:g}s ITL p90 <= {I:g}ms, '
          f'{args.boot} bootstrap replicates')
    print('\n[1] max sustainable req/s [95% CI]')
    for k in names[:2]:
        lo, hi = ci([b[k][0] for b in boots])
        print(f'  {k:22s} {point[k][0]:.3f} [{lo:.3f}, {hi:.3f}]')
    print('  ' + ' ' * 22 + ''.join(f'{x:>21.0%}' for x in lends))
    for k in names[2:]:
        cells = []
        for i in range(len(lends)):
            lo, hi = ci([b[k][i] for b in boots])
            cells.append(f'{point[k][i]:.3f} [{lo:.3f},{hi:.3f}]')
        print(f'  {k:22s}' + ''.join(f'{c:>21s}' for c in cells))
    for k in names[2:]:
        i = max(range(len(lends)), key=lambda j: point[k][j])
        lo, hi = ci([max(b[k]) for b in boots])
        print(f'  {k} best lend {lends[i]:.0%}: {point[k][i]:.3f} '
              f'[CI of best-over-lends {lo:.3f}, {hi:.3f}]')

    def diff(a, ia, b, ib):
        """b - a; ia / ib index a lend, or None for the best over lends."""
        pick_v = lambda vals, i: max(vals) if i is None else vals[i]
        d = [pick_v(r[b], ib) - pick_v(r[a], ia) for r in boots]
        lo, hi = ci(d)
        base = pick_v(point[a], ia)
        rel = (pick_v(point[b], ib) - base) / max(base, 1e-9)
        return f'{rel:+.1%} [{lo:+.3f}, {hi:+.3f}]'

    s_lw, s_f, l_lw, l_f = names
    print('\n[2] paired differences (relative; 95% CI of req/s difference)')
    print(f'  routing under the shared pool: {s_f} vs {s_lw}: {diff(s_lw, 0, s_f, 0)}')
    print(f'  routing under the ledger: {l_f} vs {l_lw}, per lend:')
    print('    ' + '  '.join(f'{x:.0%} {diff(l_lw, i, l_f, i)}' for i, x in enumerate(lends)))
    print(f'  pool policy, load routing: {s_lw} vs {l_lw} at its best lend: '
          f'{diff(l_lw, None, s_lw, 0)}')
    print(f'  pool policy, LEASH routing: {s_f} vs {l_f} at its best lend: '
          f'{diff(l_f, None, s_f, 0)}')
    print(f'  {s_f} vs {l_f} per lend:')
    print('    ' + '  '.join(f'{x:.0%} {diff(l_f, i, s_f, 0)}' for i, x in enumerate(lends)))

    print('\n[3] state at each variant\'s SLO point (all seeds)')
    for k, (cells, xs, lanes) in variants.items():
        for x in xs:
            value, p = rate(cells, x, lanes, seeds, T, I)
            tag = '' if x == 0.0 else f' lend {x:.0%}'
            print(f'  {k + tag:30s} {value:.3f} req/s | {detail(p)}')


if __name__ == '__main__':
    main()
