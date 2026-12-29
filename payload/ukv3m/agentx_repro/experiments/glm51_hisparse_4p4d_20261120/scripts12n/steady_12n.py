#!/usr/bin/env python3
"""Stationarity series of 12-node group cases over the whole AIPerf send window.

Per case, on a BIN-second grid from the profiling start: client in-flight
requests (all / subagent) and their input-token sum, requests started and their
mean input length, mean latency / TTFT of the requests started in the bin, live
streams (first request start .. last request end, warmup included), and from the
1 Hz /metrics samples P running / waiting and D running / capacity / deferred /
KV / preemptions. Also each run's phase-start modes (AIPerf log), how many root
sessions and streams sent their first profiling request in each interval, and
the D KV pool in tokens (startup logs).

Usage: python3 steady_12n.py --output steady.json [--bin 120] CASE_DIR [CASE_DIR ...]
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from analyze import _client_logs, _profiling_window
from analyze_12n import _startup

FIRST_BINS = [(0, 10), (10, 60), (60, 600), (600, 1200), (1200, 1800), (1800, 2400), (2400, 3000), (3000, 3600)]


def _g(metrics: Dict[str, float], prefix: str, label: str = '') -> float:
    return sum(v for k, v in metrics.items() if k.startswith(prefix) and label in k)


def _mean(xs: List[float], d: int = 1):
    return round(sum(xs) / len(xs), d) if xs else None


def steady(path: str, bin_s: float) -> Dict[str, Any]:
    case = Path(path)
    status = json.loads((case / 'status.json').read_text())
    insts = status['instances']
    logs = _client_logs(case)
    window = _profiling_window(logs)
    t0, t1 = window['profiling_start'], window['sent_end']
    nb = int((t1 - t0) // bin_s)

    acc: Dict[str, List[List[float]]] = {}
    with open(case / 'metrics.jsonl') as f:
        for line in f:
            r = json.loads(line)
            if not (t0 <= r['wall'] < t0 + nb * bin_s) or not all(r['inst'].get(i['name']) for i in insts):
                continue
            b = int((r['wall'] - t0) // bin_s)
            m = {i['name']: r['inst'][i['name']] for i in insts}
            ps = [i['name'] for i in insts if i['role'] == 'prefill']
            ds = [i['name'] for i in insts if i['role'] == 'decode']
            kv = [_g(m[n], 'vllm:kv_cache_usage_perc{') for n in ds]
            row = {
                'p_run': sum(_g(m[n], 'vllm:num_requests_running{') for n in ps),
                'p_wait': sum(_g(m[n], 'vllm:num_requests_waiting{') for n in ps),
                'd_run': sum(_g(m[n], 'vllm:num_requests_running{') for n in ds),
                'd_cap': sum(_g(m[n], 'vllm:num_requests_waiting_by_reason{', 'reason="capacity"') for n in ds),
                'd_def': sum(_g(m[n], 'vllm:num_requests_waiting_by_reason{', 'reason="deferred"') for n in ds),
                'd_kv': 100 * sum(kv) / len(kv), 'd_kv_max': 100 * max(kv),
                'd_pre_total': sum(_g(m[n], 'vllm:num_preemptions_total{') for n in ds),
            }
            for k, v in row.items():
                acc.setdefault(k, [[] for _ in range(nb)])[b].append(v)

    recs = []
    for line in open(case / 'perf_out' / 'aiperf' / 'profile_export.jsonl'):
        x = json.loads(line)
        md, mt = x['metadata'], x['metrics']
        recs.append({
            'phase': md.get('benchmark_phase'), 's': md['request_start_ns'] / 1e9, 'e': md['request_end_ns'] / 1e9,
            'sid': md.get('x_correlation_id'), 'root': md.get('root_correlation_id'), 'sub': bool(md.get('agent_depth')),
            'isl': (mt.get('input_sequence_length') or {}).get('value') or 0,
            'lat': (mt.get('request_latency') or {}).get('value'), 'ttft': (mt.get('time_to_first_token') or {}).get('value'),
        })
    prof = [r for r in recs if r['phase'] == 'profiling']
    span: Dict[str, List[Any]] = {}
    for r in recs:
        a = span.setdefault(r['sid'], [r['s'], r['e'], r['sub']])
        a[0], a[1] = min(a[0], r['s']), max(a[1], r['e'])

    bins = []
    pre_prev = None
    for b in range(nb):
        lo, hi = t0 + b * bin_s, t0 + (b + 1) * bin_s
        mid = (lo + hi) / 2
        started = [r for r in prof if lo <= r['s'] < hi]
        infl = [r for r in prof if r['s'] <= mid < r['e']]
        alive = [a for a in span.values() if a[0] <= mid <= a[1]]
        row = {'min': round(b * bin_s / 60, 2)}
        for k, v in acc.items():
            if k != 'd_pre_total':
                row[k] = _mean(v[b], 2)
        pre = max(acc['d_pre_total'][b]) if acc.get('d_pre_total') and acc['d_pre_total'][b] else None
        row['d_pre'] = None if pre is None else pre - (pre_prev if pre_prev is not None else min(acc['d_pre_total'][b]))
        pre_prev = pre if pre is not None else pre_prev
        row.update(
            inflight=len(infl), inflight_sub=sum(1 for r in infl if r['sub']),
            ctx_m=round(sum(r['isl'] for r in infl) / 1e6, 2),
            started=len(started), isl=_mean([r['isl'] for r in started if r['isl']], 0),
            lat_s=_mean([r['lat'] / 1000 for r in started if r['lat']]),
            ttft_s=_mean([r['ttft'] / 1000 for r in started if r['ttft']]),
            alive=len(alive), alive_sub=sum(1 for a in alive if a[2]),
        )
        bins.append(row)

    first_root: Dict[str, float] = {}
    first_stream: Dict[str, float] = {}
    for r in prof:
        first_root[r['root']] = min(first_root.get(r['root'], r['s']), r['s'])
        first_stream[r['sid']] = min(first_stream.get(r['sid'], r['s']), r['s'])
    first = [{'lo': lo, 'hi': hi,
              'roots': sum(1 for v in first_root.values() if lo <= v - t0 < hi),
              'streams': sum(1 for v in first_stream.values() if lo <= v - t0 < hi)}
             for lo, hi in FIRST_BINS if lo < t1 - t0]

    warm = re.search(r'WARMUP (burst|spread)', logs)
    prof_start = re.search(r'PROFILING execute: resuming \d+ trajectory sessions \((burst|spread); '
                           r'first-request spread ([0-9.]+)s\)', logs)
    warm_s = re.search(r'Phase warmup \(warmup\) complete \|.*?elapsed=([0-9.]+)s', logs)
    pool = sum(min(st['kv_tokens']) for i in insts if i['role'] == 'decode'
               for st in [_startup(case, i)] if st['kv_tokens'])
    return {
        'case': case.name, 'bin_s': bin_s, 'window_s': round(t1 - t0, 1),
        'warmup_mode': warm and warm.group(1), 'warmup_s': warm_s and float(warm_s.group(1)),
        'profiling_mode': prof_start and prof_start.group(1),
        'first_request_spread_s': prof_start and float(prof_start.group(2)),
        'd_pool_tokens': pool, 'bins': bins, 'first_request': first,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--bin', type=float, default=120.0, help='bin width in seconds')
    parser.add_argument('cases', nargs='+')
    args = parser.parse_args()
    out = [steady(path, args.bin) for path in args.cases]
    Path(args.output).write_text(json.dumps(out), encoding='utf-8')
    for c in out:
        print(c['case'], c['warmup_mode'], c['warmup_s'], c['profiling_mode'], c['first_request_spread_s'],
              'pool', c['d_pool_tokens'], 'bins', len(c['bins']), 'first', c['first_request'][:3])


if __name__ == '__main__':
    main()
