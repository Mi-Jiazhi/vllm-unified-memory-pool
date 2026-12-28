#!/usr/bin/env python3
"""Which constraint binds at each lend fraction: per policy, the largest load
that meets the SLO (seed means), with lent pages against the lend budget, the
lender's own demand against its local budget, and P utilization.

Usage: python analysis/constraints.py results/sweep_5p3d_smcut_v2_dv2.jsonl.gz lwg:5 ftg:10 [--json out.json]
"""

import argparse
import collections
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyze import read_rows  # noqa: E402


def table(path, policies, ttft=100.0, itl=80.0):
    rows = read_rows([path])
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r['policy'], r['theta'], r['lend'], r['lanes'])].append(r)
    lanes = sorted({r['lanes'] for r in rows})
    lends = sorted({r['lend'] for r in rows})
    out = []
    for x in lends:
        for policy, theta in policies:
            best = None
            for n in lanes:
                runs = groups.get((policy, theta, x, n))
                if runs and st.mean(r['ttft_p90'] for r in runs) <= ttft and st.mean(r['itl_p90'] for r in runs) <= itl:
                    best = (n, runs)
            if best is None:
                continue
            n, runs = best
            m = lambda f: st.mean(f(r) for r in runs)
            out.append({'lend': x, 'policy': policy, 'theta': theta, 'lanes': n, 'local': 100 * (1 - x - 0.02),
                        'req_s': m(lambda r: r['req_s']), 'ttft_p90': m(lambda r: r['ttft_p90']),
                        'itl_p90': m(lambda r: r['itl_p90']), 'd_active': m(lambda r: r['D']['active']),
                        'lent_mean': m(lambda r: r['L']['lent']), 'lent_max': m(lambda r: r['L']['lent_max']),
                        'own_p99': m(lambda r: r['L']['own_p99']), 'own_max': m(lambda r: r['L']['own_max']),
                        'l_busy': m(lambda r: r['L']['busy']), 'f_busy': m(lambda r: r['F']['busy']),
                        'redirects': m(lambda r: r['redirects'])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('policies', nargs='+')
    ap.add_argument('--json')
    args = ap.parse_args()
    pols = [(p.split(':')[0], float(p.split(':')[1])) for p in args.policies]
    out = table(args.path, pols)
    for r in out:
        print(f"{r['lend']:.0%} {r['policy']}{r['theta']:g} lanes {r['lanes']}: req/s {r['req_s']:.3f} TTFT p90 {r['ttft_p90']:.0f}s "
              f"ITL p90 {r['itl_p90']:.1f} | D {r['d_active']:.1f} | lent {r['lent_mean']:.1f}/{r['lent_max']:.1f} of {100 * r['lend']:.0f} | "
              f"own p99 {r['own_p99']:.1f} of local {r['local']:.0f} | L busy {r['l_busy']:.2f} F busy {r['f_busy']:.2f} | redirects {r['redirects']:.0f}")
    if args.json:
        json.dump(out, open(args.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
