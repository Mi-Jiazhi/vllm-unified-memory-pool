#!/usr/bin/env python3
"""Bottleneck time series of 12-node group cases for the detailed report.

For each case, inside the AIPerf send window on a 10 s grid (minutes since the
window start): P running / waiting / GPU % / KV %, D running / capacity /
deferred / KV mean and max, the lower bound of requests whose prefill is done
but D has not started decoding them (P first-token count - D first-token count
- D deferred), the number of P stalled by D backpressure (waiting > 0, nothing
running, no store load, KV held) and of P idle on store loads, D generated and
locally recomputed prompt tok/s (engine log) and P -> D GB (NIXL counter, or
P's MooncakeConnector log lines on main); D preemption times; a bottleneck class
per 10 s cell (0 P, 1 D, 2 both, 3 load pacing; rules as the reference report);
5-minute window output tok/s; NIXL GiB over the window.

Usage: python3 extract_bn_12n.py --output bn.json [--skip-seconds N] CASE_DIR [CASE_DIR ...]
  (--skip-seconds: the window, and minute 0, start N s into profiling)
"""

import argparse
import glob
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

from analyze import _client_logs, _profiling_window, _send_window_output_rate
from analyze_12n import kv_transfer_log

STEP = 10.0
WAITING = 'vllm:num_requests_waiting_by_reason{'
ENGINE_LINE = re.compile(r'INFO (\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2}) \[loggers\.py:\d+\] Engine 000: '
                         r'Avg prompt throughput: ([0-9.]+) tokens/s, Avg generation throughput: ([0-9.]+) tokens/s')


def _s(metrics: Dict[str, float], prefix: str, label: str = '') -> float:
    return sum(v for k, v in metrics.items() if k.startswith(prefix) and label in k)


def _gpu(record: Dict[str, Any], inst: Dict[str, Any]) -> float:
    ids = {int(g) for g in inst['gpus'].split(',')}
    vals = [g['util_pct'] for h in inst['hosts'] for g in record['gpus'].get(h) or [] if g['index'] in ids]
    return sum(vals) / len(vals) if vals else 0.0


def _engine_gen(case: Path, name: str, year: int) -> List[tuple]:
    """(wall, generated tok/s, computed prompt tok/s) of the instance's engine log lines."""
    path = case / 'parts' / f'{name}_r0.log'
    out = []
    for line in path.open(errors='ignore') if path.exists() else []:
        m = ENGINE_LINE.search(line)
        if m:
            mo, d, h, mi, s = (int(v) for v in m.groups()[:5])
            out.append((time.mktime((year, mo, d, h, mi, s, 0, 0, -1)), float(m.group(7)), float(m.group(6))))
    return out


def extract(path: str, skip_s: float = 0.0) -> Dict[str, Any]:
    case = Path(path)
    status = json.loads((case / 'status.json').read_text())
    insts = status['instances']
    ps = [i for i in insts if i['role'] == 'prefill']
    ds = [i for i in insts if i['role'] == 'decode']
    window = _profiling_window(_client_logs(case), skip_s)
    start, end = window['start'], window['sent_end']
    year = time.localtime(start).tm_year
    rows = [json.loads(line) for line in open(case / 'metrics.jsonl') if line.strip()]
    rows = [r for r in rows if start <= r['wall'] < end and all(r['inst'].get(i['name']) for i in insts)]

    nbins = int((end - start) // STEP) + 1
    acc: Dict[str, List[List[float]]] = {}
    stall_cells: List[List[int]] = [[] for _ in range(nbins)]
    p_bound_cells: List[List[int]] = [[] for _ in range(nbins)]
    preempt_t: List[float] = []
    last_pre = None
    xfer_first = xfer_last = None

    def add(key: str, b: int, v: float) -> None:
        acc.setdefault(key, [[] for _ in range(nbins)])[b].append(v)

    for r in rows:
        b = min(nbins - 1, int((r['wall'] - start) // STEP))
        m = r['inst']
        p_run = [_s(m[i['name']], 'vllm:num_requests_running{') for i in ps]
        p_wait = [_s(m[i['name']], 'vllm:num_requests_waiting{') for i in ps]
        p_def = [_s(m[i['name']], WAITING, 'reason="deferred"') for i in ps]
        p_kv = [_s(m[i['name']], 'vllm:kv_cache_usage_perc') for i in ps]
        p_gpu = [_gpu(r, i) for i in ps]
        d_def = sum(_s(m[i['name']], WAITING, 'reason="deferred"') for i in ds)
        d_kv = [_s(m[i['name']], 'vllm:kv_cache_usage_perc') for i in ds]
        p_ttft = sum(_s(m[i['name']], 'vllm:time_to_first_token_seconds_count') for i in ps)
        d_ttft = sum(_s(m[i['name']], 'vllm:time_to_first_token_seconds_count') for i in ds)
        stalled = sum(1 for w, run, de, kv in zip(p_wait, p_run, p_def, p_kv) if w > 0 and run == 0 and de == 0 and kv > 0)
        store_idle = sum(1 for run, de in zip(p_run, p_def) if run == 0 and de > 0)
        add('p_run', b, sum(p_run))
        add('p_wait', b, sum(p_wait))
        add('p_gpu', b, sum(p_gpu) / len(p_gpu))
        add('d_gpu', b, sum(_gpu(r, i) for i in ds) / len(ds))
        add('p_kv', b, 100 * sum(p_kv) / len(p_kv))
        add('d_run', b, sum(_s(m[i['name']], 'vllm:num_requests_running{') for i in ds))
        add('d_cap', b, sum(_s(m[i['name']], WAITING, 'reason="capacity"') for i in ds))
        add('d_def', b, d_def)
        add('d_kv_avg', b, 100 * sum(d_kv) / len(d_kv))
        add('d_kv_max', b, 100 * max(d_kv))
        add('wait_d', b, max(0.0, p_ttft - d_ttft - d_def))
        add('p_stall_d', b, stalled)
        add('p_store_idle', b, store_idle)
        stall_cells[b].append(1 if stalled else 0)
        p_bound_cells[b].append(1 if any(w >= 1 and g >= 85 for w, g in zip(p_wait, p_gpu)) else 0)
        pre = sum(_s(m[i['name']], 'vllm:num_preemptions_total') for i in ds)
        if last_pre is not None and pre > last_pre:
            preempt_t.append(round((r['wall'] - start) / 60, 3))
        last_pre = pre
        xfer = sum(_s(m[i['name']], 'vllm:nixl_bytes_transferred_sum') for i in ds)
        xfer_first = xfer if xfer_first is None else xfer_first
        add('d_xfer', b, xfer)
        xfer_last = xfer

    series = {k: [sum(c) / len(c) if c else None for c in cells] for k, cells in acc.items()}
    for k, v in series.items():
        prev = 0.0
        for i, x in enumerate(v):
            v[i] = prev if x is None else x
            prev = v[i]
    # NIXL GB pulled per 10 s cell, from the cumulative byte counter.
    cum = series.pop('d_xfer')
    series['d_xfer_gb'] = [max(0.0, (cum[i] - cum[i - 1]) / 1e9) if i else 0.0 for i in range(nbins)]
    xfer_gib = round((xfer_last - xfer_first) / 2 ** 30, 1) if xfer_first is not None else None
    xfer_source = 'nixl'
    # main has no NIXL counter; P logs MooncakeConnector transfers per 10 s instead.
    mooncake = [(wall, f.get('Num successful transfers', 0.0) * f.get('Avg MB per transfer', 0.0) / 1e3)
                for wall, conn, f in kv_transfer_log(case, [p['name'] for p in ps], year)
                if conn == 'MooncakeConnector' and start <= wall < end]
    if mooncake and not any(series['d_xfer_gb']):
        series['d_xfer_gb'] = [0.0] * nbins
        for wall, gb in mooncake:
            series['d_xfer_gb'][min(nbins - 1, int((wall - start) // STEP))] += gb
        xfer_gib = round(sum(gb for _, gb in mooncake) * 1e9 / 2 ** 30, 1)
        xfer_source = 'mooncake'
    gen = [[] for _ in range(nbins)]
    recompute = [[] for _ in range(nbins)]
    for d in ds:
        for wall, rate, prompt in _engine_gen(case, d['name'], year):
            if start <= wall < end:
                gen[min(nbins - 1, int((wall - start) // STEP))].append(rate)
                recompute[min(nbins - 1, int((wall - start) // STEP))].append(prompt)
    series['d_gen'] = [sum(g) if g else 0.0 for g in gen]
    series['d_recompute'] = [sum(g) if g else 0.0 for g in recompute]

    pre_cells = {int(t * 60 // STEP) for t in preempt_t}
    bands = []
    for b in range(nbins):
        d_bound = (series['wait_d'][b] >= 1 or (stall_cells[b] and sum(stall_cells[b]) > len(stall_cells[b]) / 2)
                   or b in pre_cells)
        p_bound = bool(p_bound_cells[b]) and sum(p_bound_cells[b]) > len(p_bound_cells[b]) / 2
        cls = 2 if d_bound and p_bound else 1 if d_bound else 0 if p_bound else 3
        bands.append(cls)
    merged = []
    for b, cls in enumerate(bands):
        t0, t1 = round(b * STEP / 60, 3), round((b + 1) * STEP / 60, 3)
        if merged and merged[-1][2] == cls:
            merged[-1][1] = t1
        else:
            merged.append([t0, t1, cls])
    share = [round(100 * bands.count(k) / len(bands), 1) for k in range(4)]
    heat = []
    per = int(120 // STEP)
    for c0 in range(0, nbins - 1, per):
        cells = bands[c0:c0 + per]
        counts = [cells.count(k) for k in range(4)]
        heat.append(max((1, 2, 0, 3), key=lambda k: counts[k]))

    profile_paths = glob.glob(str(case / 'perf_out' / '**' / 'profile_export.jsonl'), recursive=True)
    profile = [json.loads(line) for line in open(profile_paths[0]) if line.strip()]
    profile = [r for r in profile if r['metadata'].get('benchmark_phase') == 'profiling']
    win5 = [round(_send_window_output_rate(profile, s, min(s + 300, end)), 1)
            for s in [start + 300 * k for k in range(int((end - start) // 300) + 1)] if s < end - 1]
    return {
        'group': status['group'], 'level': status['parallel'],
        't0': 0.0, 't1': round((end - start) / 60, 3),
        'series': {k: [round(x, 3) for x in v] for k, v in series.items()},
        'bands': merged, 'preempt_t': preempt_t, 'share': share, 'heat': heat, 'win5': win5,
        'xfer_gib': xfer_gib, 'xfer_source': xfer_source,
        'p_count': len(ps), 'd_count': len(ds),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--skip-seconds', type=float, default=0.0,
                        help='drop the first N seconds of the AIPerf send window')
    parser.add_argument('cases', nargs='+')
    args = parser.parse_args()
    out = [extract(path, args.skip_seconds) for path in args.cases]
    Path(args.output).write_text(json.dumps(out), encoding='utf-8')
    for c in out:
        print(c['group'], c['level'], 'share P/D/both/pace', c['share'], 'preempts', len(c['preempt_t']),
              'xfer GiB', c['xfer_gib'], 'win5', c['win5'])


if __name__ == '__main__':
    main()
