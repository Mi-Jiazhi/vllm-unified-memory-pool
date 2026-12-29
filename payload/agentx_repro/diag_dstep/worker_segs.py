#!/usr/bin/env python3
"""Diagnostics only: per-stage worker segment timings of a diag_dstep run.

Usage: worker_segs.py RUN_DIR T0 T1 [X0 X1]
RUN_DIR holds a/ (stage 0 host) and b/ (stage 1 host) rpc_*.jsonl. For the
first rpc file of each host (TP rank 0) prints, over execute_model calls in
[T0, T1] minus [X0, X1]: mean call / GPU span / idle for normal (< 80 ms) and
long (>= 120 ms) calls, and every segment's mean ms per step, p99, max, calls
over 50 ms and mean ms inside long calls (retire.inputs, retire.gpu,
warm.first_post, warm.piece_post, conn.*).
"""

import glob
import json
import os
import statistics
import sys


def main():
    run, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    x0, x1 = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (0.0, -1.0)
    out = {}
    for side in ('a', 'b'):
        paths = sorted(glob.glob(os.path.join(run, side, 'rpc_*.jsonl')))
        if not paths:
            continue
        rows = []
        with open(paths[0]) as source:
            for line in source:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if t0 <= r['t'] <= t1 and not x0 <= r['t'] <= x1 and r['m'] == 'execute_model' and r.get('tok'):
                    rows.append(r)
        if not rows:
            continue
        n = len(rows)
        normal = [r for r in rows if r['call_s'] < 0.08]
        long_ = [r for r in rows if r['call_s'] >= 0.12]

        def means(rs):
            if not rs:
                return None
            gpu = [r['gpu_ms'] for r in rs if r.get('gpu_ms') is not None]
            return {'n': len(rs), 'call_ms': round(statistics.fmean(r['call_s'] for r in rs) * 1e3, 1),
                    'gpu_ms': round(statistics.fmean(gpu), 1) if gpu else None,
                    'idle_ms': round(statistics.fmean(r['idle_s'] for r in rs) * 1e3, 1)}

        segs = {}
        for r in rows:
            for k, (v, _) in r['seg'].items():
                segs.setdefault(k, []).append(v)
        seg_out = {}
        for k in sorted(segs, key=lambda k: -sum(segs[k]))[:12]:
            v = sorted(segs[k])
            in_long = sum(r['seg'].get(k, [0])[0] for r in long_)
            seg_out[k] = {'ms_per_step': round(sum(v) / n * 1e3, 3), 'calls': len(v),
                          'p99_ms': round(v[min(len(v) - 1, int(0.99 * len(v)))] * 1e3, 1),
                          'max_ms': round(v[-1] * 1e3, 1), 'over_50ms': sum(1 for x in v if x > 0.05),
                          'ms_per_long_call': round(in_long / max(1, len(long_)) * 1e3, 1)}
        out[f'pp{"ab".index(side)}'] = {'file': os.path.basename(paths[0]), 'steps': n, 'normal': means(normal),
                                         'long': means(long_), 'segments': seg_out}
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
