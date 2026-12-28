#!/usr/bin/env python3
"""Max sustainable throughput under SLO for each (topology, policy, lend).

For every lane count the seed means of req/s, TTFT p90 and ITL p90 are taken;
the sustainable throughput is the req/s at the largest load that meets both
SLOs, linearly interpolated to the TTFT crossing with the next load point.
`ft*` is the fixed threshold with theta tuned per lend fraction, `ft@g` the
single theta that is best on average over lend fractions.

Usage: python analyze.py results/sweep_2p1d.jsonl [--ttft 100] [--itl 80] [--json out.json]
"""

import argparse
import collections
import gzip
import json
import statistics as st


def read_rows(paths):
    rows = []
    for path in paths:
        with (gzip.open(path, 'rt') if path.endswith('.gz') else open(path)) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def load(path):
    rows = read_rows([path])
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r['policy'], r['theta'], r['lend'], r['lanes'])].append(r)
    return rows, groups


def curve(groups, policy, theta, lend, lanes):
    pts = []
    for n in lanes:
        runs = groups.get((policy, theta, lend, n), [])
        if not runs:
            continue
        pts.append({'lanes': n, 'req_s': st.mean(r['req_s'] for r in runs),
                    'ttft_p90': st.mean(r['ttft_p90'] for r in runs),
                    'itl_p90': st.mean(r['itl_p90'] for r in runs), 'runs': runs})
    return pts


def sustainable(pts, ttft_slo, itl_slo):
    best = None
    for i, p in enumerate(pts):
        if p['ttft_p90'] <= ttft_slo and p['itl_p90'] <= itl_slo:
            value = p['req_s']
            if i + 1 < len(pts):
                q = pts[i + 1]
                if q['ttft_p90'] > ttft_slo and q['itl_p90'] <= itl_slo and q['req_s'] > p['req_s']:
                    f = (ttft_slo - p['ttft_p90']) / (q['ttft_p90'] - p['ttft_p90'])
                    value = p['req_s'] + f * (q['req_s'] - p['req_s'])
            if best is None or value > best[0]:
                best = (value, p)
    return best


def aux(p):
    runs = p['runs']
    m = lambda f: st.mean(f(r) for r in runs)
    return {'lanes': p['lanes'], 'redirects_per_h': m(lambda r: r['redirects']),
            'L_own_p99': m(lambda r: r['L']['own_p99']), 'L_own_max': m(lambda r: r['L']['own_max']),
            'L_busy': m(lambda r: r['L']['busy']), 'F_busy': m(lambda r: r['F']['busy']),
            'L_work_share': m(lambda r: r['L']['work_tok_s'] * r['_nl'] /
                              max(1e-9, r['L']['work_tok_s'] * r['_nl'] + r['F']['work_tok_s'] * r['_nf'])),
            'D_active': m(lambda r: r['D']['active']), 'L_lent': m(lambda r: r['L']['lent']),
            'local_hit': m(lambda r: r['local_hit_share']), 'ttft_p90': p['ttft_p90'], 'itl_p90': p['itl_p90']}


def analyze(path, ttft_slo, itl_slo):
    rows, groups = load(path)
    nl = {'2p1d': (1, 1), '5p3d': (3, 2), '4p3d': (3, 1)}[rows[0]['topology']]
    for r in rows:
        r['_nl'], r['_nf'] = nl
    lanes = sorted({r['lanes'] for r in rows})
    lends = sorted({r['lend'] for r in rows})
    thetas = sorted({r['theta'] for r in rows if r['policy'] == 'ft'})
    table = collections.defaultdict(dict)
    detail = collections.defaultdict(dict)
    for x in lends:
        for policy in ('rr', 'lw', 'at'):
            best = sustainable(curve(groups, policy, 5.0, x, lanes), ttft_slo, itl_slo)
            table[policy][x] = best[0] if best else 0.0
            detail[policy][x] = aux(best[1]) if best else None
        per_theta = {}
        for th in thetas:
            best = sustainable(curve(groups, 'ft', th, x, lanes), ttft_slo, itl_slo)
            per_theta[th] = best
            table[f'ft{th:g}'][x] = best[0] if best else 0.0
        th_best = max(per_theta, key=lambda th: per_theta[th][0] if per_theta[th] else 0.0)
        table['ft*'][x] = per_theta[th_best][0] if per_theta[th_best] else 0.0
        detail['ft*'][x] = dict(aux(per_theta[th_best][1]), theta=th_best) if per_theta[th_best] else None
    g = max(thetas, key=lambda th: sum(table[f'ft{th:g}'].values()))
    table['ft@g'] = dict(table[f'ft{g:g}'])
    return {'topology': rows[0]['topology'], 'ttft_slo': ttft_slo, 'itl_slo': itl_slo, 'lends': lends,
            'global_theta': g, 'table': {k: dict(v) for k, v in table.items()},
            'detail': {k: dict(v) for k, v in detail.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('--ttft', type=float, default=100.0)
    ap.add_argument('--itl', type=float, default=80.0)
    ap.add_argument('--json')
    args = ap.parse_args()
    res = analyze(args.path, args.ttft, args.itl)
    lends = res['lends']
    print(f"{res['topology']}  SLO: TTFT p90 <= {args.ttft:g}s, ITL p90 <= {args.itl:g}ms; "
          f"global theta {res['global_theta']:g}")
    print('policy  ' + ' '.join(f'{x:>7.0%}' for x in lends))
    for k in ('rr', 'lw', 'at', 'ft@g', 'ft*'):
        print(f'{k:7s} ' + ' '.join(f'{res["table"][k][x]:7.3f}' for x in lends))
    print('ft* theta: ' + ' '.join(f'{(res["detail"]["ft*"][x] or {}).get("theta", float("nan")):g}' for x in lends))
    for k in ('lw', 'ft*'):
        print(f'-- {k} at its SLO point')
        for x in lends:
            d = res['detail'][k][x]
            if d:
                print(f'  {x:.0%}: lanes {d["lanes"]} redirects/h {d["redirects_per_h"]:.0f} L own p99 {d["L_own_p99"]:.1f} '
                      f'L busy {d["L_busy"]:.2f} F busy {d["F_busy"]:.2f} L work share {d["L_work_share"]:.2f} '
                      f'D active {d["D_active"]:.1f} lent {d["L_lent"]:.1f} local hit {d["local_hit"]:.2f}')
    if args.json:
        json.dump(res, open(args.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
