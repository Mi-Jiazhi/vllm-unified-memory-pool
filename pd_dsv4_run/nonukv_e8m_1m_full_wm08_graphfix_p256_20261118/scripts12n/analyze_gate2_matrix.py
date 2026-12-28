#!/usr/bin/env python3
from __future__ import annotations

import glob
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def _stats(values: list[float]) -> dict[str, float]:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {}
    return {
        'mean': round(statistics.mean(vals), 2),
        'p50': round(_pct(vals, 0.50), 2),
        'p90': round(_pct(vals, 0.90), 2),
        'p99': round(_pct(vals, 0.99), 2),
        'max': round(max(vals), 2),
    }


def _metric(rec: dict[str, Any], name: str) -> float | None:
    m = rec.get('metrics', {}).get(name)
    return float(m['value']) if isinstance(m, dict) and m.get('value') is not None else None


def _profiling_window(client_text: str) -> dict[str, float]:
    m = re.search(
        r'PhaseRecordsStats\(phase=CreditPhase\.PROFILING.*?start_ns=(\d+), sent_end_ns=(\d+), requests_end_ns=(\d+)',
        client_text,
    )
    if not m:
        raise RuntimeError('PhaseRecordsStats PROFILING not found in client log')
    s, se, re_end = (int(v) / 1e9 for v in m.groups())
    return {'start': s, 'sent_end': se, 'requests_end': re_end}


def _send_window_output_rate(records: list[dict[str, Any]], start: float, end: float) -> float:
    tokens = 0.0
    for rec in records:
        out = _metric(rec, 'output_sequence_length') or 0.0
        req_s = rec['metadata']['request_start_ns'] / 1e9
        req_e = rec['metadata']['request_end_ns'] / 1e9
        dec_s = req_s + (_metric(rec, 'time_to_first_token') or 0.0) / 1000.0
        if out <= 0 or req_e <= dec_s:
            continue
        ov = max(0.0, min(req_e, end) - max(dec_s, start))
        tokens += out * ov / (req_e - dec_s)
    return round(tokens / max(1e-6, end - start), 2)


def analyze_aiperf_dir(run_dir: Path) -> dict[str, Any]:
    log_paths = [run_dir / 'client.log'] + [
        Path(p) for p in glob.glob(str(run_dir / '**' / 'aiperf.log'), recursive=True)
    ]
    client_txt = '\n'.join(p.read_text(errors='ignore') for p in log_paths if p.exists())
    win = _profiling_window(client_txt)
    t0, t_send_end, t_all_end = win['start'], win['sent_end'], win['requests_end']

    exp_files = glob.glob(str(run_dir / '**' / 'profile_export_aiperf.json'), recursive=True)
    aiperf_exp = json.loads(Path(exp_files[0]).read_text()) if exp_files else {}

    rec_files = glob.glob(str(run_dir / '**' / 'profile_export.jsonl'), recursive=True)
    records = []
    if rec_files:
        for line in Path(rec_files[0]).open(errors='ignore'):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get('metadata', {}).get('credit_phase') in ('profiling', 'CreditPhase.PROFILING', None):
                rs = r.get('metadata', {}).get('request_start_ns', 0) / 1e9
                if rs >= t0 - 1.0:
                    records.append(r)

    def window_slice(w_start: float, w_end: float, is_full: bool = False) -> dict[str, Any]:
        if is_full:
            sub_sent = records
            sub_done = records
            dur = max(1e-6, t_all_end - t0)
            tok_s = aiperf_exp.get('output_token_throughput', {}).get('avg') or _send_window_output_rate(records, t0, t_all_end)
        else:
            sub_sent = [r for r in records if w_start <= r['metadata']['request_start_ns'] / 1e9 < w_end]
            sub_done = [r for r in records if w_start <= r['metadata']['request_end_ns'] / 1e9 < w_end]
            dur = max(1e-6, w_end - w_start)
            tok_s = _send_window_output_rate(records, w_start, w_end)

        ttfts = [(_metric(r, 'time_to_first_token') or 0.0) / 1000.0 for r in sub_sent if _metric(r, 'time_to_first_token') is not None]
        # TTFOT: time_to_first_output_token or request_latency when thinking
        ttfots = []
        e2es = []
        itls = []
        for r in sub_sent:
            rl = _metric(r, 'request_latency')
            if rl is not None:
                e2es.append(rl / 1000.0)
            tfot = _metric(r, 'time_to_first_output_token')
            if tfot is not None:
                ttfots.append(tfot / 1000.0)
            itl = _metric(r, 'inter_token_latency')
            if itl is not None:
                itls.append(itl)

        return {
            'output_tok_s': round(float(tok_s), 2),
            'completed_reqs': len(sub_done),
            'sent_reqs': len(sub_sent),
            'qps': round(len(sub_done) / dur, 2),
            'ttft_s': _stats(ttfts),
            'ttfot_s': _stats(ttfots),
            'itl_ms': _stats(itls),
            'e2e_s': _stats(e2es),
        }

    return {
        'run_dir': str(run_dir),
        'window_bounds_s': {'send_s': round(t_send_end - t0, 1), 'full_s': round(t_all_end - t0, 1)},
        'w_900_1800': window_slice(t0 + 900.0, t_send_end),
        'w_300_1800': window_slice(t0 + 300.0, t_send_end),
        'w_full_0_2400': window_slice(t0, t_all_end, is_full=True),
    }


if __name__ == '__main__':
    out = {}
    for p_str in sys.argv[1:]:
        p = Path(p_str)
        out[p.name] = analyze_aiperf_dir(p)
    print(json.dumps(out, indent=2))
