#!/usr/bin/env python3
"""Main LEASH sweep: guaranteed lend fraction x routing policy x load.

Every run uses the same ledger on all lenders (eager reclamation, slack 2%),
so every point honors the lend guarantee; policies differ only in which P a
request goes to. Writes one JSON line per run to results/sweep_<topology>.jsonl.

Usage: python sweep.py --topology 2p1d [--seeds 4] [--procs 256]
"""

import argparse
import itertools
import json
import multiprocessing as mp
from pathlib import Path

import sim
import workload

TOPOLOGIES = {
    '2p1d': {'lenders': 1, 'frees': 1, 'lanes': [16, 24, 32, 40, 48, 64, 80, 96]},
    '3p2d': {'lenders': 2, 'frees': 1, 'lanes': [32, 48, 64, 80, 96, 128, 160, 192]},
    '4p2d': {'lenders': 2, 'frees': 2, 'lanes': [32, 48, 64, 80, 96, 128, 160, 192]},
    '5p3d': {'lenders': 3, 'frees': 2, 'lanes': [48, 64, 80, 96, 128, 160, 192, 240]},
    '4p3d': {'lenders': 3, 'frees': 1, 'lanes': [48, 64, 80, 96, 128, 160, 192, 240]},
}
LEND = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
THETAS = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
KEEP = ('req_s', 'out_tok_s', 'ttft_mean', 'ttft_p50', 'ttft_p90', 'ttft_p99', 'itl_mean', 'itl_p90',
        'redirects', 'violations', 'lender_tok_share', 'theta_final', 'local_hit_share', 'completed',
        'seg_queue', 'seg_load_wait', 'seg_compute', 'seg_d_wait')
_TRACES = None


def _init():
    global _TRACES
    _TRACES = workload.load()


def _run(task):
    topo, policy, theta, x, lanes, seed, extra = task
    t = TOPOLOGIES[topo]
    kwargs = {'eta': 0.002, 'ledger': True}
    kwargs.update(extra)
    cfg = sim.Config(lenders=t['lenders'], frees=t['frees'], lanes=lanes, policy=policy, theta=theta,
                     lend_frac=x, seed=seed, **kwargs)
    out = sim.run(cfg, _TRACES)
    row = {'topology': topo, 'policy': policy, 'theta': theta, 'lend': x, 'lanes': lanes, 'seed': seed,
           'extra': extra}
    row.update({k: out[k] for k in KEEP})
    lenders = [f'L{i}' for i in range(t['lenders'])]
    frees = [f'F{i}' for i in range(t['frees'])]
    ds = [f'D{i}' for i in range(t['lenders'])]
    mean = lambda names, key: sum(out[n][key] for n in names) / len(names)
    row['L'] = {k: mean(lenders, k) for k in ('busy', 'work_tok_s', 'own_mean', 'own_p99', 'own_max', 'lent',
                                              'lent_max', 'run_lr', 'ws', 'staged', 'handoff', 'n_wait')}
    row['L']['own_p99_max'] = max(out[n]['own_p99'] for n in lenders)
    row['F'] = {k: mean(frees, k) for k in ('busy', 'work_tok_s', 'own_mean', 'own_p99', 'cache', 'n_wait')}
    row['D'] = {k: mean(ds, k) for k in ('active', 'queue', 'res')}
    return row


def tasks(topo, seeds, extra, policies=None, lends=None, lanes=None, thetas=None):
    if policies is None:
        policies = [('lw', 5.0), ('rr', 5.0), ('at', 5.0)] + [('ft', th) for th in (thetas or THETAS)]
    for (policy, theta), x, n, seed in itertools.product(policies, lends or LEND,
                                                         lanes or TOPOLOGIES[topo]['lanes'], range(seeds)):
        yield topo, policy, theta, x, n, seed, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topology', choices=sorted(TOPOLOGIES), required=True)
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--procs', type=int, default=256)
    ap.add_argument('--tag', default='')
    ap.add_argument('--set', nargs='*', default=[], help='Config overrides key=value (floats)')
    ap.add_argument('--policies', nargs='*', help='policy[:theta] entries, e.g. lw at ft:2')
    ap.add_argument('--lends', nargs='*', type=float)
    ap.add_argument('--lanes', nargs='*', type=int)
    args = ap.parse_args()
    def _value(v):
        try:
            return float(v)
        except ValueError:
            return v

    extra = {k: _value(v) for k, v in (kv.split('=') for kv in args.set)}
    policies = None
    if args.policies:
        policies = [(p.split(':')[0], float(p.split(':')[1]) if ':' in p else 5.0) for p in args.policies]
    out = Path(__file__).resolve().parent / 'results' / f'sweep_{args.topology}{args.tag}.jsonl'
    out.parent.mkdir(exist_ok=True)
    work = list(tasks(args.topology, args.seeds, extra, policies, args.lends, args.lanes))
    with mp.Pool(args.procs, initializer=_init) as pool, out.open('w') as sink:
        for i, row in enumerate(pool.imap_unordered(_run, work, chunksize=4)):
            sink.write(json.dumps(row) + '\n')
            if (i + 1) % 500 == 0:
                print(f'{i + 1}/{len(work)}', flush=True)
    print('wrote', out, len(work))


if __name__ == '__main__':
    main()
