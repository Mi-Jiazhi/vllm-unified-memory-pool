#!/usr/bin/env python3
"""How many 30-minute AIPerf-protocol runs a real 2P1D A/B needs to separate LEASH
from queue-time routing (same ledger), at fixed concurrency, per speed scenario."""
import math
import os
import statistics as st
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sim  # noqa: E402
import workload  # noqa: E402

SCEN = {
    'realistic (V2, SM cut, TP8 free P, D V1)': dict(pp_mode='v2', lender_speed=1.36, free_speed=2.07, tail_scale=1.28),
    'P-bound (P2 as slow as P1)': dict(pp_mode='none', lender_speed=1.0, free_speed=1.0, tail_scale=1.0),
}
T = None


def one(args):
    global T
    if T is None:
        T = workload.load()
    scen, lanes, lend, policy, theta, seed = args
    cfg = sim.Config(lenders=1, frees=1, lanes=lanes, ledger=True, lend_frac=lend, policy=policy, theta=theta, seed=seed,
                     warmup_s=0, measure_s=1800, grace_s=600, **SCEN[scen])
    o = sim.run(cfg, T)
    return args, o['req_s'], o['ttft_mean'], o['ttft_p90'], o['L0']['own_p99'], o['L0']['busy'], o['F0']['busy'], o['redirects']


def main():
    tasks = [(s, n, x, p, th, seed) for s in SCEN for n in (64, 128) for x in (0.75, 0.85)
             for p, th in (('lwg', 5.0), ('ftg', 5.0), ('ft', 2.0)) for seed in range(16)]
    with ProcessPoolExecutor(256) as ex:
        res = list(ex.map(one, tasks, chunksize=1))
    by = {}
    for args, *vals in res:
        by[args] = vals
    for s in SCEN:
        print(f'== {s}')
        for n in (64, 128):
            for x in (0.75, 0.85):
                base = [by[(s, n, x, 'lwg', 5.0, k)] for k in range(16)]
                for p, th in (('ftg', 5.0), ('ft', 2.0)):
                    alt = [by[(s, n, x, p, th, k)] for k in range(16)]
                    out = []
                    for i, name in ((0, 'req/s'), (2, 'TTFT p90')):
                        d = [a[i] - b[i] for a, b in zip(alt, base)]
                        mean, sd = st.mean(d), st.stdev(d)
                        rel = mean / st.mean(b[i] for b in base)
                        need = math.ceil((2 * sd / abs(mean)) ** 2) if mean else 999
                        out.append(f'{name} {rel:+.1%} (paired sd {sd / st.mean(b[i] for b in base):.1%}, runs for 2σ: {need})')
                    mech = (f'P1 own p99 {st.mean(b[3] for b in base):.0f}->{st.mean(a[3] for a in alt):.0f}%, '
                            f'P1 busy {st.mean(b[4] for b in base):.2f}->{st.mean(a[4] for a in alt):.2f}, '
                            f'redirects {st.mean(b[6] for b in base):.0f}->{st.mean(a[6] for a in alt):.0f}')
                    print(f'  p{n} lend {x:.0%} {p}{th:g} vs lwg: ' + '; '.join(out) + ' | ' + mech)


if __name__ == '__main__':
    main()
