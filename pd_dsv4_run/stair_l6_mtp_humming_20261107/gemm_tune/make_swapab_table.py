#!/usr/bin/env python3
"""Build the VLLM_FP8_SWAPAB_TABLE file from bench_swapab.py sweeps.

An M (multiple of 4) is listed for a shape when swap-AB takes less than
--ratio of DeepGEMM's time with HBM-resident weights (--cold sweep) and is
not slower with L2-resident weights (default sweep).

Usage: make_swapab_table.py COLD.json HOT.json OUT.json [--m-range 65:96]
"""

import argparse
import json

from bench_gemm_m import FP8_SHAPES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('cold')
    ap.add_argument('hot')
    ap.add_argument('out')
    ap.add_argument('--ratio', type=float, default=0.97)
    ap.add_argument('--m-range', default='1:256', help='only list M in LO:HI')
    args = ap.parse_args()
    lo_m, hi_m = (int(v) for v in args.m_range.split(':'))
    cold = json.load(open(args.cold))
    hot = json.load(open(args.hot))['fp8']
    shapes = {}
    for name, (n, k) in FP8_SHAPES.items():
        ranges = []
        for m_str, r in sorted(cold['fp8'][name].items(), key=lambda kv: int(kv[0])):
            m = int(m_str)
            h = hot[name][m_str]
            win = (lo_m <= m <= hi_m and r['fi_w8a8'] < args.ratio * r['dg']
                   and h['fi_w8a8'] <= h['dg'])
            if not win:
                continue
            if ranges and ranges[-1][1] == m - 4:
                ranges[-1][1] = m
            else:
                ranges.append([m - 3 if m > 4 else 1, m])
        shapes[f'{n},{k}'] = ranges
        print(f'{name:14s} ({n},{k}): {ranges}')
    json.dump({'device': cold['device'], 'ratio': args.ratio, 'm_range': args.m_range,
               'shapes': shapes}, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
