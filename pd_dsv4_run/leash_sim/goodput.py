#!/usr/bin/env python3
"""Goodput (DistServe-style) of routing policies on a shared-pool 2P1D.

For each policy and scenario, the max request rate at which at least a target
share of requests meets TTFT <= X and per-request ITL <= 80 ms, interpolated
between closed-loop load points (seed-mean attainment), paired by seed.

Usage: python goodput.py [--seeds 16]
"""

import argparse
import multiprocessing as mp
import random
import statistics as st

import sim
import workload
from calibrate_q17 import Q17

TTFTS = (10.0, 20.0, 30.0, 45.0, 60.0, 100.0)
ITL_SLO = 80.0
TARGETS = (0.9, 0.99)
_T = None


def _init():
    global _T
    _T = workload.load()


def scen(r):
    return dict(d_res_per_100k=0.0177 * (r * 0.79 + 0.21) / (0.4 * 0.79 + 0.21),
                lend_per_100k=0.0120 * (1 - r) / 0.6)


def _run(task):
    (name, itl, r, frees_lenders), (policy, theta), lanes, seed = task
    lenders, frees = frees_lenders
    p = dict(Q17)
    p.update(scen(r))
    p['itl0_ms'] *= itl
    p['itl1_ms'] *= itl
    cfg = sim.Config(lenders=lenders, frees=frees, lanes=lanes, policy=policy, theta=theta, ledger=False,
                     reclaim='eager', seed=seed, free_depth=2, free_lr_factor=1.0, free_speed=1.13, **p)
    s = sim.Sim(cfg, _T).run()
    win = [q for q in s.done if cfg.warmup_s <= q.issue_t < s.end_t]
    ok = {x: sum(1 for q in win if q.t_ftok - q.issue_t <= x and q.itl_ms <= ITL_SLO) for x in TTFTS}
    return task, {'n': len(win), 'req_s': len(win) / cfg.measure_s, 'ok': ok}


def max_rate(points, x, target):
    """Largest seed-mean req/s with attainment >= target, interpolated."""
    best = 0.0
    for i, p in enumerate(points):
        att = p['att'][x]
        if att >= target:
            value = p['req_s']
            if i + 1 < len(points):
                q = points[i + 1]
                if q['att'][x] < target and q['req_s'] > p['req_s']:
                    f = (att - target) / (att - q['att'][x])
                    value = p['req_s'] + f * (q['req_s'] - p['req_s'])
            best = max(best, value)
    return best


def curve(cells, lanes, seeds):
    pts = []
    for n in lanes:
        rows = [cells[n][s] for s in seeds]
        pts.append({'req_s': st.mean(r['req_s'] for r in rows),
                    'att': {x: st.mean(r['ok'][x] / max(1, r['n']) for r in rows) for x in TTFTS}})
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=16)
    ap.add_argument('--boot', type=int, default=200)
    args = ap.parse_args()
    scenarios = [
        ('q17 now (r=0.4)', 1.0, 0.4, (1, 1)),
        ('ITL x0.65, r=0.4', 0.65, 0.4, (1, 1)),
        ('ITL x0.65, r=0.2', 0.65, 0.2, (1, 1)),
        ('ITL x0.5, r=0.4', 0.5, 0.4, (1, 1)),
        ('ITL x0.5, r=0.2', 0.5, 0.2, (1, 1)),
    ]
    policies = [('lw', 5.0), ('lwf', 0.5), ('lwf', 2.0), ('lwf', 5.0), ('ft', 2.0), ('ft', 20.0)]
    lanes = {1.0: [24, 32, 40, 48, 56, 64, 72, 80, 96],
             0.65: [48, 64, 80, 96, 112, 128, 144, 160],
             0.5: [64, 80, 96, 112, 128, 144, 160, 192]}
    tasks = [(sc, pol, n, s) for sc in scenarios for pol in policies for n in lanes[sc[1]]
             for s in range(args.seeds)]
    with mp.Pool(300, initializer=_init) as pool:
        res = pool.map(_run, tasks, chunksize=1)
    data = {}
    for (sc, pol, n, s), o in res:
        data.setdefault((sc[0], pol), {}).setdefault(n, {})[s] = o
    seeds = list(range(args.seeds))
    rng = random.Random(0)
    samples = [[rng.choice(seeds) for _ in seeds] for _ in range(args.boot)]
    print(f'2P1D shared pool; goodput = max req/s with >= target of requests meeting TTFT <= X and ITL <= {ITL_SLO:g} ms; '
          f'{args.seeds} seeds, paired bootstrap {args.boot}; cells: req/s (rel. to lw) [95% CI of the difference] ; * = CI excludes 0')
    for sc in scenarios:
        L = lanes[sc[1]]
        base_cells = data[(sc[0], ('lw', 5.0))]
        for target in TARGETS:
            print(f'\n== {sc[0]}, attainment >= {target:.0%}')
            print('policy     ' + ''.join(f'{"TTFT<=" + format(x, "g") + "s":>24s}' for x in TTFTS))
            base_pt = curve(base_cells, L, seeds)
            base_b = [curve(base_cells, L, smp) for smp in samples]
            for pol in policies:
                cells = data[(sc[0], pol)]
                pt = curve(cells, L, seeds)
                bs = [curve(cells, L, smp) for smp in samples]
                row = []
                for x in TTFTS:
                    v = max_rate(pt, x, target)
                    b0 = max_rate(base_pt, x, target)
                    if pol == ('lw', 5.0):
                        row.append(f'{v:.3f}')
                        continue
                    diffs = sorted(max_rate(b, x, target) - max_rate(a, x, target) for a, b in zip(base_b, bs))
                    lo, hi = diffs[int(.025 * len(diffs))], diffs[int(.975 * len(diffs)) - 1]
                    rel = (v / b0 - 1) * 100 if b0 > 0 else float('nan')
                    star = '*' if lo > 0 or hi < 0 else ' '
                    row.append(f'{v:.3f} ({rel:+5.1f}%){star}')
                name = pol[0] if pol[0] == 'lw' else f'{pol[0]}({pol[1]:g})'
                print(f'{name:10s} ' + ''.join(f'{c:>24s}' for c in row))


if __name__ == '__main__':
    main()
