#!/usr/bin/env python3
"""Stage-0 check for a real 2P1D test: routing only, no ledger (today's unbounded lending).
Does intensity routing change P1's own demand, its collisions with lent pages, and P1/P2 load?"""
import os
import statistics as st
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sim  # noqa: E402
import workload  # noqa: E402

SPEED = dict(pp_mode='v1', lender_speed=1.0, free_speed=2.07, tail_scale=1.28)
T = None


def one(args):
    global T
    if T is None:
        T = workload.load()
    lanes, policy, theta, seed = args
    s = sim.Sim(sim.Config(lenders=1, frees=1, lanes=lanes, ledger=False, reclaim='lazy', policy=policy, theta=theta,
                           seed=seed, warmup_s=0, measure_s=1800, grace_s=600, **SPEED), T).run()
    out = sim.summarize(s)
    C = 80239
    free = [100 * (C - x['L0']['run_lr'] - x['L0']['ws'] - x['L0']['staged'] - x['L0']['handoff'] - x['L0']['lent']) / C
            for x in s.samples]
    blocked = sum(x['L0']['state'] in ('admit_mem', 'admit_reserve', 'chunk_mem') for x in s.samples) / len(s.samples)
    return (out['req_s'], out['ttft_p90'], out['L0']['own_p99'], out['L0']['own_max'], out['L0']['lent'],
            100 * sum(f < 2.7 for f in free) / len(free), 100 * blocked, out['L0']['busy'], out['F0']['busy'])


def main():
    names = ('req/s', 'TTFT p90', 'P1 own p99', 'P1 own max', 'P1 lent mean', '% time P1 free<2.7%',
             '% time P1 memory-blocked', 'P1 busy', 'P2 busy')
    with ProcessPoolExecutor(128) as ex:
        for lanes in (64, 128):
            for policy, theta in (('rr', 5.0), ('lw', 5.0), ('ft', 5.0), ('ft', 20.0)):
                rows = list(ex.map(one, [(lanes, policy, theta, k) for k in range(16)]))
                cols = list(zip(*rows))
                print(f'p{lanes} {policy}{"" if policy in ("rr", "lw") else theta:<5} ' +
                      ' | '.join(f'{n} {st.mean(c):.3g}' for n, c in zip(names, cols)))


if __name__ == '__main__':
    main()
