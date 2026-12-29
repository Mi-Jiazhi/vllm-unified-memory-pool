#!/usr/bin/env python3
"""D-side HiSparse time series of one 12-node case inside a given window.

From the 1 Hz /metrics samples (metrics.jsonl), on a BIN-second grid from START:
counter deltas summed over the D instances (HiSparse hot-buffer hits / misses,
host -> device bytes, generated tokens, preemptions) and gauge means (D running,
KV usage, requests waiting for capacity, HiSparse pending page transfers and
host-pool usage). HiSparse counters are flushed in batches, so aggregate several
bins before taking rates.

Usage: python3 hs_timeline_12n.py CASE_DIR START END [--bin 30] [--decode d0,d1,d2]
"""

import argparse
import json
from pathlib import Path

COUNTERS = {
    'hit': 'vllm:hisparse_cache_hits_total',
    'miss': 'vllm:hisparse_cache_misses_total',
    'h2d_bytes': 'vllm:hisparse_host_to_device_bytes_total',
    'gen': 'vllm:generation_tokens_total',
    'preempt': 'vllm:num_preemptions_total',
}
GAUGES = {
    'run': ('vllm:num_requests_running{', ''),
    'kv': ('vllm:kv_cache_usage_perc', ''),
    'cap': ('vllm:num_requests_waiting_by_reason{', 'reason="capacity"'),
    'pending': ('vllm:hisparse_pending_page_transfers', ''),
    'host': ('vllm:hisparse_host_cache_usage_perc', ''),
}


def _s(metrics, prefix, label=''):
    return sum(v for k, v in metrics.items() if k.startswith(prefix) and label in k)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('case')
    ap.add_argument('start', type=float)
    ap.add_argument('end', type=float)
    ap.add_argument('--bin', type=float, default=30.0)
    ap.add_argument('--decode', default='d0,d1,d2')
    args = ap.parse_args()
    ds = args.decode.split(',')

    bins = {}
    for line in open(Path(args.case) / 'metrics.jsonl'):
        if not line.strip():
            continue
        r = json.loads(line)
        wall = r.get('wall', 0.0)
        inst = r.get('inst') or {}
        if not args.start <= wall < args.end or not all(inst.get(d) for d in ds):
            continue
        b = int((wall - args.start) // args.bin)
        cnt = {k: sum(_s(inst[d], p) for d in ds) for k, p in COUNTERS.items()}
        gauge = {k: sum(_s(inst[d], *p) for d in ds) for k, p in GAUGES.items()}
        e = bins.setdefault(b, {'n': 0, 'sum': dict.fromkeys(GAUGES, 0.0), 'c0': cnt, 't0': wall})
        e['n'] += 1
        for k, v in gauge.items():
            e['sum'][k] += v
        e['c1'], e['t1'] = cnt, wall

    out = []
    prev = None
    for b in sorted(bins):
        e = bins[b]
        # Deltas run from the previous bin's last sample, so no flush is lost at a boundary.
        c0, t0 = (prev['c1'], prev['t1']) if prev else (e['c0'], e['t0'])
        row = {'min': round(b * args.bin / 60, 3), 'seconds': round(e['t1'] - t0, 3), 'samples': e['n']}
        row.update({k: e['c1'][k] - c0[k] for k in COUNTERS})
        row.update({k: e['sum'][k] / e['n'] for k in GAUGES})
        out.append(row)
        prev = e
    print(json.dumps({'case': Path(args.case).name, 'start': args.start, 'end': args.end,
                      'bin_s': args.bin, 'decode': ds, 'bins': out}))


if __name__ == '__main__':
    main()
