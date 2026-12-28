#!/usr/bin/env python3
"""Calibration check: simulated 1P1D Unified KV (current code paths) vs the
measured M3 PP2xTP4 p64 run (data/m3/summary.json and the leak-fix census).

Usage: python validate.py [--seeds N] [--lanes 64]
"""

import argparse
import json
import statistics as st

import sim
import workload

MEASURED = {
    'req_s': 0.180, 'out_tok_s': 207.7, 'ttft_mean': 161.4, 'ttft_p90': 270.4, 'itl_mean': 63.0,
    'prompt_mean': 99937, 'out_mean': 1154, 'computed_share': 0.077,
    'seg_queue': 120.0, 'seg_load_wait': 31.5,
    'L0.n_run': 1.5, 'L0.n_wait': 17.4, 'L0.own_mean': 48.7, 'L0.own_p90': 69.5, 'L0.lent': 30.5,
    'L0.staged': 14.9, 'L0.handoff': 7.7, 'D0.active': 11.2,
}


def flat(out):
    row = {}
    for k, v in out.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                row[f'{k}.{kk}'] = vv
        else:
            row[k] = v
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--lanes', type=int, default=64)
    ap.add_argument('--set', nargs='*', default=[], help='Config overrides key=value')
    args = ap.parse_args()
    traces = workload.load()
    overrides = {}
    for kv in args.set:
        k, v = kv.split('=')
        overrides[k] = type(getattr(sim.Config, k))(v) if not isinstance(getattr(sim.Config, k), bool) else v == '1'
    rows = []
    for seed in range(args.seeds):
        cfg = sim.Config(lenders=1, frees=0, lanes=args.lanes, ledger=False, reclaim='lazy', seed=seed, **overrides)
        rows.append(flat(sim.run(cfg, traces)))
    keys = list(MEASURED) + ['seg_compute', 'seg_d_wait', 'seg_handoff', 'L0.busy', 'L0.work_tok_s', 'L0.ws',
                             'L0.run_lr', 'L0.own_max', 'L0.n_load', 'local_hit_share']
    print(f'{"metric":18s} {"measured":>10s} {"sim mean":>10s} {"sim min":>10s} {"sim max":>10s}')
    for k in keys:
        vals = [r[k] for r in rows if k in r]
        m = MEASURED.get(k)
        print(f'{k:18s} {m if m is not None else "":>10} {st.mean(vals):10.3f} {min(vals):10.3f} {max(vals):10.3f}')


if __name__ == '__main__':
    main()
