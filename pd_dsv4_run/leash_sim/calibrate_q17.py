#!/usr/bin/env python3
"""Calibration against q17 (2026-11-05, branch unified_kv_deepseekV4_flash at
8d6ee6ee9c, tree headrb1_dec1): 1P1D Unified KV PP2xTP4 + store, AgentX p64,
1800 s send window, P without async scheduling, SM cut, lazy reclamation.

Measured values (pair 丙, runs3m/q17_decopt_1105/dec_m3_p64):
  summary.json        requests issued in the window, TTFT / ITL, P / D gauges
  load_idle.txt       per-request P timeline (arrive -> admit -> first compute
                      -> handoff -> first token) and step round trip
  census_mean.txt     P pool categories (% of 80,463 blocks)
  exec_*.jsonl        per-stage GPU time per step: stage 0 0.846 s +
                      0.1346 ms/token, stage 1 1.178 s + 0.159 ms/token
  itl_vs_batch.txt    decode chunk gap by batch size

Usage: python calibrate_q17.py [--seeds 16] [--set key=value ...]
"""

import argparse
import multiprocessing as mp
import statistics as st

import sim
import workload

MEASURED = {
    'req_s': 0.401, 'out_tok_s': 399.3, 'ttft_mean': 20.45, 'ttft_p90': 38.48,
    'itl_mean': 72.3, 'itl_p90': 80.4, 'prompt_mean': 97411, 'out_mean': 995,
    'computed_share': 0.055,
    'seg_queue': 4.72, 'seg_load_wait': 5.12, 'seg_compute': 5.47, 'seg_handoff': 4.10,
    'L0.busy': 0.71, 'L0.work_tok_s': 2109, 'L0.n_run': 1.6, 'L0.n_wait': 3.8,
    'L0.run_lr+ws': 19.2, 'L0.staged': 5.4, 'L0.handoff': 9.1, 'L0.own_mean': 33.7,
    'L0.lent': 35.3, 'D0.active': 26.0,
}
# Round trip = stage 0 + stage 1 GPU time; spacing = stage 1 (the main thread
# overlaps it at depth 2). lender_speed 1.05 makes up for the smaller steps the
# simulated scheduler packs (5.5K vs 6.0K tokens). Loads: admit -> learned 3.7 s
# with the read, two steps of lookahead past a spent budget (L5 config).
# handoff_s: P handoff -> first token; warm_release_s: the P holds the whole
# prompt that long after decode admission (3.4 requests at 0.40 req/s). Lent
# and resident pages per 100K tokens and the decode ITL fit the census and
# itl_vs_batch.txt; restores are skipped (prompt exported at handoff).
Q17 = dict(
    pp_mode='v2', lender_speed=1.05, rtt_base=2.02, rtt_per_tok=0.294e-3, rtt_per_tok_ctx=0.0,
    period_base=1.18, period_per_tok=0.159e-3,
    load_ctrl_s=2.6, load_s_per_100k=0.40, load_lookahead_steps=2,
    handoff_s=4.0, warm_release_s=8.5, restore_s=1.0,
    lend_per_100k=0.0120, d_res_per_100k=0.0177, itl0_ms=37.4, itl1_ms=1.30,
    tail_scale=0.92,
)
_TRACES = None


def _init():
    global _TRACES
    _TRACES = workload.load()


def flat(out):
    row = {}
    for k, v in out.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                row[f'{k}.{kk}'] = vv
        else:
            row[k] = v
    if 'L0.run_lr' in row:
        row['L0.run_lr+ws'] = row['L0.run_lr'] + row['L0.ws']
    return row


def _run(task):
    seed, params = task
    cfg = sim.Config(lenders=1, frees=0, lanes=params.pop('lanes', 64), ledger=False,
                     reclaim='lazy', seed=seed, **params)
    return flat(sim.run(cfg, _TRACES))


def _value(text):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=16)
    ap.add_argument('--procs', type=int, default=64)
    ap.add_argument('--set', nargs='*', default=[], help='overrides key=value on top of Q17')
    args = ap.parse_args()
    params = dict(Q17, warmup_s=600.0, measure_s=1800.0, grace_s=600.0)
    params.update({k: _value(v) for k, v in (kv.split('=') for kv in args.set)})
    with mp.Pool(min(args.procs, args.seeds), initializer=_init) as pool:
        rows = pool.map(_run, [(s, dict(params)) for s in range(args.seeds)])
    keys = list(MEASURED) + ['L0.own_p90', 'L0.own_max', 'L0.n_load', 'L0.cache', 'seg_d_wait',
                             'local_hit_share']
    print(' '.join(f'{k}={v}' for k, v in sorted(params.items())))
    print(f'{"metric":16s} {"measured":>9s} {"sim mean":>9s} {"sim min":>9s} {"sim max":>9s} {"sim/meas":>8s}')
    for k in keys:
        vals = [r[k] for r in rows if k in r and r[k] == r[k]]
        if not vals:
            continue
        m = MEASURED.get(k)
        ratio = f'{st.mean(vals) / m:8.2f}' if m else ''
        print(f'{k:16s} {m if m is not None else "":>9} {st.mean(vals):9.3f} {min(vals):9.3f} '
              f'{max(vals):9.3f} {ratio}')


if __name__ == '__main__':
    main()
