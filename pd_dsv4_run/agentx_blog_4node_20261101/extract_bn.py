#!/usr/bin/env python3
"""Per-case bottleneck timeline for the visual report: 5 s bins over the AIPerf send window.

Usage: extract_bn.py CFG LEVEL CASE_DIR > out.json
Reads metrics.jsonl (1 Hz sampler), perf_out/**/profile_export.jsonl, client.log and
status.json of one run_case_3m.py case; stdlib only.
"""

import glob
import json
import re
import sys
from pathlib import Path

BIN = 5
BAND = 10
GPU_GROUPS = {
    'pp': {'prefill': [('gpus', range(0, 4)), ('gpus_b', range(0, 4))],
           'decode': [('gpus', range(4, 8)), ('gpus_b', range(4, 8))]},
    'split': {'prefill': [('gpus', range(8))], 'decode': [('gpus_b', range(8))]},
    'quad': {'prefill': [('gpus', range(8)), ('gpus_b', range(8))],
             'decode': [('gpus_c', range(8)), ('gpus_d', range(8))]},
}


def series(metrics, prefix, label=None):
    return sum(v for k, v in metrics.items() if k.startswith(prefix) and (label is None or label in k))


def gpu_util(record, groups):
    vals = [g['util_pct'] for key, ids in groups for g in (record.get(key) or []) if g['index'] in ids]
    return sum(vals) / len(vals) if vals else None


def main() -> None:
    cfg, level, case = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    status = json.loads((case / 'status.json').read_text())
    layout = status['env_overrides']['UKV_LAYOUT']
    logs = (case / 'client.log').read_text(errors='ignore')
    m = re.search(r'PhaseRecordsStats\(phase=CreditPhase\.PROFILING.*?start_ns=(\d+), sent_end_ns=(\d+), '
                  r'requests_end_ns=(\d+)', logs)
    start, end, req_end = (int(v) / 1e9 for v in m.groups())
    nbins = int((end - start) // BIN)
    acc = [dict() for _ in range(nbins)]
    preempt_t = []
    last_d_pre = last_p_pre = None
    xfer_first = xfer_last = None
    groups = GPU_GROUPS[layout]
    with open(case / 'metrics.jsonl') as fh:
        for line in fh:
            r = json.loads(line)
            if not (r['prefill'] and r['decode']):
                continue
            t = r['wall']
            p, d = r['prefill'], r['decode']
            dpre = series(d, 'vllm:num_preemptions_total') + series(p, 'vllm:num_preemptions_total')
            if start <= t < end:
                if last_d_pre is not None and dpre > last_d_pre:
                    preempt_t.append(round((t - start) / 60, 3))
                xb = series(d, 'vllm:nixl_bytes_transferred_sum')
                xfer_first = xb if xfer_first is None else xfer_first
                xfer_last = xb
            last_d_pre = dpre
            if not (start <= t < start + nbins * BIN):
                continue
            b = acc[int((t - start) // BIN)]
            p_run = series(p, 'vllm:num_requests_running{')
            p_def = series(p, 'vllm:num_requests_waiting_by_reason{', 'reason="deferred"')
            p_wait = series(p, 'vllm:num_requests_waiting{')
            p_kv = series(p, 'vllm:kv_cache_usage_perc')
            sample = {
                'p_run': p_run, 'p_wait': p_wait, 'p_def': p_def,
                'p_gpu': gpu_util(r, groups['prefill']), 'p_kv': 100 * p_kv,
                'd_run': series(d, 'vllm:num_requests_running{'),
                'd_cap': series(d, 'vllm:num_requests_waiting_by_reason{', 'reason="capacity"'),
                'd_def': series(d, 'vllm:num_requests_waiting_by_reason{', 'reason="deferred"'),
                'd_kv': 100 * series(d, 'vllm:kv_cache_usage_perc'),
                'd_gpu': gpu_util(r, groups['decode']),
                # P has a queue but nothing running or loading, yet holds blocks: D back-pressure.
                'p_stall_d': 1.0 if (p_wait >= 1 and p_run == 0 and p_def == 0 and p_kv > 0.02) else 0.0,
                'p_store_idle': 1.0 if (p_run == 0 and p_def > 0) else 0.0,
            }
            for k, v in sample.items():
                if v is not None:
                    acc_k = b.setdefault(k, [0.0, 0])
                    acc_k[0] += v
                    acc_k[1] += 1
    keys = ['p_run', 'p_wait', 'p_def', 'p_gpu', 'p_kv', 'd_run', 'd_cap', 'd_def', 'd_kv', 'd_gpu',
            'p_stall_d', 'p_store_idle']
    out_series = {k: [round(b[k][0] / b[k][1], 2) if k in b and b[k][1] else None for b in acc] for k in keys}

    profile_path = glob.glob(str(case / 'perf_out' / '**' / 'profile_export.jsonl'), recursive=True)[0]
    profile = [json.loads(x) for x in open(profile_path) if x.strip()]
    profile = [x for x in profile if x['metadata'].get('benchmark_phase') == 'profiling']

    def metric(rec, name):
        item = rec.get('metrics', {}).get(name)
        return item.get('value') if isinstance(item, dict) else None

    tok = [0.0] * nbins
    win5 = [0.0] * int((end - start + 30) // 300)
    lat_ttft, lat_dec = [], []
    for rec in profile:
        out = metric(rec, 'output_sequence_length') or 0
        rs, re_ = rec['metadata']['request_start_ns'] / 1e9, rec['metadata']['request_end_ns'] / 1e9
        ttft = (metric(rec, 'time_to_first_token') or 0) / 1000
        ds = rs + ttft
        if start <= rs < end and metric(rec, 'request_latency') is not None:
            lat_ttft.append(ttft)
            lat_dec.append(max(0.0, re_ - ds))
        if out <= 0 or re_ <= ds:
            continue
        rate = out / (re_ - ds)
        for i in range(nbins):
            a, z = start + i * BIN, start + (i + 1) * BIN
            ov = min(re_, z) - max(ds, a)
            if ov > 0:
                tok[i] += rate * ov
        for i in range(len(win5)):
            a, z = start + i * 300, min(start + (i + 1) * 300, end)
            ov = min(re_, z) - max(ds, a)
            if ov > 0:
                win5[i] += rate * ov / (z - a)
    out_series['out_tok_s'] = [round(v / BIN, 1) for v in tok]

    # 10 s bands: 0 = P, 1 = D, 2 = P and D, 3 = pacing.
    per = BAND // BIN
    bands, counts = [], [0, 0, 0, 0]
    for i in range(0, nbins - per + 1, per):
        def mean(k):
            vals = [v for v in out_series[k][i:i + per] if v is not None]
            return sum(vals) / len(vals) if vals else 0.0
        t0, t1 = i * BIN / 60, (i + per) * BIN / 60
        # No per-request "prefill done, waiting for D memory" counter here: D's KV nearly
        # full with requests it has not admitted stands in for it.
        d_lim = (mean('p_stall_d') > 0.5 or any(t0 <= x < t1 for x in preempt_t)
                 or (mean('d_cap') >= 1 and mean('d_kv') >= 90))
        p_lim = mean('p_wait') >= 1 and mean('p_gpu') >= 85
        code = 2 if (p_lim and d_lim) else 0 if p_lim else 1 if d_lim else 3
        counts[code] += 1
        if bands and bands[-1][2] == code:
            bands[-1][1] = round(t1, 3)
        else:
            bands.append([round(t0, 3), round(t1, 3), code])
    total = sum(counts) or 1
    result = {
        'cfg': cfg, 'level': level, 'layout': layout, 'bin_s': BIN,
        'window_min': round((end - start) / 60, 2), 'grace_end_min': round((req_end - start) / 60, 2),
        'series': out_series, 'bands': bands, 'preempt_t': preempt_t,
        'share': {'p': 100 * counts[0] / total, 'd': 100 * counts[1] / total,
                  'both': 100 * counts[2] / total, 'pace': 100 * counts[3] / total},
        'win5_tok_s': [round(v, 1) for v in win5],
        'xfer_gib': round((xfer_last - xfer_first) / 2**30, 1) if xfer_first is not None else None,
        'lat': {'ttft_s': round(sum(lat_ttft) / len(lat_ttft), 2), 'decode_s': round(sum(lat_dec) / len(lat_dec), 2)},
    }
    print(json.dumps(result, separators=(',', ':')))


if __name__ == '__main__':
    main()
