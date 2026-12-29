#!/usr/bin/env python3
"""Summarize 12-node group cases: AIPerf records + 1 Hz per-instance /metrics + part logs.

Multi-instance form of analyze.py / store_report.py (whose helpers it reuses).
Per case: client-side throughput and latency, then inside the AIPerf send
window, per instance and per role: running / waiting, KV usage, GPU
utilisation, mean queue / prefill / decode time from vLLM's request histograms,
preemptions, P prefill token split (local hits, store hits, computed), store
operations; 5-minute windows; startup capacity per instance; proxy routing.

Usage: python3 analyze_12n.py --output summary.json [--skip-seconds N] CASE_DIR [CASE_DIR ...]
  --skip-seconds: start the send window N s into profiling; the per-request
  stats (TTFT, ITL, ...) then cover the requests sent from there on.
"""

import argparse
import glob
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from analyze import (_client_logs, _intervals, _lane_stats, _metric, _profiling_window, _send_window_output_rate,
                     _series, _series_with_label, _stats)
from store_report import _operations, _store_usage, _token_split

WAITING_PREFIX = 'vllm:num_requests_waiting_by_reason{'
PHASES = ('request_queue_time', 'request_prefill_time', 'request_decode_time', 'request_inference_time',
          'time_to_first_token', 'e2e_request_latency')
PROMPT_SOURCES = ('local_compute', 'local_cache_hit', 'external_kv_transfer')
JOINT_SLA_TIERS = (
    ('strict_20ms_10s', 20.0, 10.0),
    ('standard_25ms_15s', 25.0, 15.0),
    ('inferencex_28p6ms_15s', 28.6, 15.0),
)
# Each line reports the 10 s since the previous one, per sub-connector.
XFER_LINE = re.compile(r'INFO (\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2}) \[metrics\.py:\d+\] KV Transfer metrics: (.*)$')
XFER_CONNECTOR = re.compile(r'(\w+)=\{([^}]*)\}')
XFER_FIELD = re.compile(r"'([^']+)': (?:np\.float64\()?(-?[0-9.]+(?:e[-+]?\d+)?)")


def kv_transfer_log(case: Path, names: List[str], year: int) -> List[tuple]:
    """(wall, connector, fields) of every KV Transfer metrics line of the instances' head logs."""
    out = []
    for name in names:
        path = case / 'parts' / f'{name}_r0.log'
        for line in path.open(errors='ignore') if path.exists() else []:
            match = XFER_LINE.search(line)
            if match is None:
                continue
            month, day, hour, minute, second = (int(v) for v in match.groups()[:5])
            wall = time.mktime((year, month, day, hour, minute, second, 0, 0, -1))
            for connector, body in XFER_CONNECTOR.findall(match.group(6)):
                out.append((wall, connector, {k: float(v) for k, v in XFER_FIELD.findall(body)}))
    return out


def _kv_transfer_sums(rows: List[tuple], start: Optional[float] = None,
                      end: Optional[float] = None) -> Dict[str, Dict[str, float]]:
    """Per-connector totals: counts / keys / bytes summed; MooncakeConnector GB from n x avg MB.

    MooncakeConnector counts one transfer per TP worker, so requests = transfers / TP.
    """
    out: Dict[str, Dict[str, float]] = {}
    for wall, connector, fields in rows:
        if start is not None and not start <= wall < end:
            continue
        sums = out.setdefault(connector, {})
        if connector == 'MooncakeConnector':
            n = fields.get('Num successful transfers', 0.0)
            sums['transfers'] = sums.get('transfers', 0.0) + n
            sums['gb'] = sums.get('gb', 0.0) + n * fields.get('Avg MB per transfer', 0.0) / 1e3
            for key, label in (('Num failed transfers', 'failed_transfers'), ('Num failed recvs', 'failed_recvs'),
                               ('Num KV expired reqs', 'expired_reqs')):
                sums[label] = sums.get(label, 0.0) + fields.get(key, 0.0)
        else:
            for key, value in fields.items():
                if key.endswith(('_count', '_total_keys', '_total_bytes', '_failed_keys')):
                    sums[key] = sums.get(key, 0.0) + value
    return out


def _gpu_utils(record: Dict[str, Any], inst: Dict[str, Any]) -> List[float]:
    ids = {int(g) for g in inst['gpus'].split(',')}
    return [gpu['util_pct'] for host in inst['hosts'] for gpu in record['gpus'].get(host) or []
            if gpu['index'] in ids]


def _delta(window: List[Dict[str, Any]], name: str, prefix: str) -> float:
    rows = [r['inst'][name] for r in window if r['inst'].get(name)]
    return _series(rows[-1], prefix) - _series(rows[0], prefix) if len(rows) >= 2 else 0.0


def _phase_means(window: List[Dict[str, Any]], name: str) -> Dict[str, Optional[float]]:
    """Mean seconds per finished request of each phase histogram over the window."""
    out = {}
    for phase in PHASES:
        count = _delta(window, name, f'vllm:{phase}_seconds_count')
        total = _delta(window, name, f'vllm:{phase}_seconds_sum')
        out[phase] = total / count if count else None
    out['finished'] = _delta(window, name, 'vllm:e2e_request_latency_seconds_count')
    return out


def _instance_window(window: List[Dict[str, Any]], inst: Dict[str, Any]) -> Dict[str, Any]:
    name = inst['name']
    rows = [r['inst'][name] for r in window if r['inst'].get(name)]
    dp = max(1, int(inst.get('dp', 1)))
    kv_rank_max = []
    for m in rows:
        vals = [v for k, v in m.items() if k.startswith('vllm:kv_cache_usage_perc')]
        if vals:
            kv_rank_max.append(max(vals))
    result = {
        'running': _stats([_series(m, 'vllm:num_requests_running{') for m in rows]),
        'waiting': _stats([_series(m, 'vllm:num_requests_waiting{') for m in rows]),
        'capacity_wait': _stats([_series_with_label(m, WAITING_PREFIX, 'reason="capacity"') for m in rows]),
        'deferred_wait': _stats([_series_with_label(m, WAITING_PREFIX, 'reason="deferred"') for m in rows]),
        'kv_usage': _stats([_series(m, 'vllm:kv_cache_usage_perc') / dp for m in rows]),
        'kv_usage_busiest_rank': _stats(kv_rank_max),
        'gpu_util': _stats([u for r in window for u in _gpu_utils(r, inst)]),
        'preemptions': _delta(window, name, 'vllm:num_preemptions_total'),
        'phase_mean_s': _phase_means(window, name),
        'prompt_tokens_by_source': {
            source: _series_with_label(rows[-1], 'vllm:prompt_tokens_by_source_total', f'source="{source}"')
            - _series_with_label(rows[0], 'vllm:prompt_tokens_by_source_total', f'source="{source}"')
            for source in PROMPT_SOURCES} if len(rows) >= 2 else {},
        'generation_tokens': _delta(window, name, 'vllm:generation_tokens_total'),
    }
    if len(rows) >= 2:
        result['store_ops'] = _operations(rows[0], rows[-1])
    if inst['role'] == 'prefill' and len(rows) >= 2:
        result['prefill_tokens'] = _token_split([{'prefill': rows[0], 'wall': window[0]['wall']},
                                                 {'prefill': rows[-1], 'wall': window[-1]['wall']}])
    hits = _delta(window, name, 'vllm:hisparse_cache_hits_total')
    misses = _delta(window, name, 'vllm:hisparse_cache_misses_total')
    if rows and any(k.startswith('vllm:hisparse_') for k in rows[-1]):
        seconds = max(window[-1]['wall'] - window[0]['wall'], 1.0)
        h2d = _delta(window, name, 'vllm:hisparse_host_to_device_bytes_total')
        result['hisparse'] = {
            'hits': hits, 'misses': misses,
            'hit_rate': hits / (hits + misses) if hits + misses else None,
            'h2d_gb': h2d / 1e9, 'h2d_gb_s': h2d / 1e9 / seconds,
            'host_usage': _stats([_series(m, 'vllm:hisparse_host_cache_usage_perc') for m in rows]),
            'pending_page_transfers': _stats([_series(m, 'vllm:hisparse_pending_page_transfers') for m in rows]),
        }
    if rows and any(k.startswith('vllm:nixl_') for k in rows[-1]):
        result['nixl'] = {
            'transfers': _delta(window, name, 'vllm:nixl_xfer_time_seconds_count'),
            'gb': _delta(window, name, 'vllm:nixl_bytes_transferred_sum') / 1e9,
            'failed_transfers': _delta(window, name, 'vllm:nixl_num_failed_transfers'),
            'failed_notifications': _delta(window, name, 'vllm:nixl_num_failed_notifications'),
            'expired_reqs': _delta(window, name, 'vllm:nixl_num_kv_expired_reqs'),
        }
    drafts = _delta(window, name, 'vllm:spec_decode_num_drafts_total{')
    if drafts > 0:
        accepted = _delta(window, name, 'vllm:spec_decode_num_accepted_tokens_total{')
        draft_tokens = _delta(window, name, 'vllm:spec_decode_num_draft_tokens_total{')
        per_pos = 'vllm:spec_decode_num_accepted_tokens_per_pos_total'
        positions = sorted({int(key.split('position="')[1].split('"')[0]) for key in rows[-1] if key.startswith(per_pos)})
        result['spec_decode'] = {
            'drafts': drafts,
            'accepted_tokens': accepted,
            'accept_len': 1 + accepted / drafts,
            'draft_accept_rate': accepted / draft_tokens if draft_tokens else None,
            'pos_accept': [(_series_with_label(rows[-1], per_pos, f'position="{p}"')
                            - _series_with_label(rows[0], per_pos, f'position="{p}"')) / drafts for p in positions],
        }
    return result


def _role_window(window: List[Dict[str, Any]], role: str, count: int) -> Dict[str, Any]:
    rows = [r for r in window if r[role]]
    busiest = []
    for r in rows:
        vals = [
            v
            for inst_m in (r.get('inst') or {}).values()
            if inst_m
            for k, v in inst_m.items()
            if k.startswith('vllm:kv_cache_usage_perc')
        ]
        # Prefer per-role instance lookup when available.
        role_vals = [
            v
            for name, inst_m in (r.get('inst') or {}).items()
            if inst_m and ((role == 'decode' and name.startswith('d')) or (role == 'prefill' and name.startswith('p')))
            for k, v in inst_m.items()
            if k.startswith('vllm:kv_cache_usage_perc')
        ]
        if role_vals:
            busiest.append(max(role_vals))
        elif vals:
            busiest.append(max(vals))
    result = {
        'running_sum': _stats([_series(r[role], 'vllm:num_requests_running{') for r in rows]),
        'waiting_sum': _stats([_series(r[role], 'vllm:num_requests_waiting{') for r in rows]),
        'kv_usage_mean': _stats([_series(r[role], 'vllm:kv_cache_usage_perc') / count for r in rows]),
        'kv_usage_busiest_rank': _stats(busiest),
    }
    if len(rows) >= 2:
        result['store_ops'] = _operations(rows[0][role], rows[-1][role])
        if role == 'decode':
            gen_tok = _series(rows[-1][role], 'vllm:generation_tokens_total') - _series(rows[0][role], 'vllm:generation_tokens_total')
            sec = max(rows[-1]['wall'] - rows[0]['wall'], 1e-6)
            result['server_gen_tok_s'] = gen_tok / sec
            drafts = _series(rows[-1][role], 'vllm:spec_decode_num_drafts_total{') - _series(rows[0][role], 'vllm:spec_decode_num_drafts_total{')
            draft_tok = _series(rows[-1][role], 'vllm:spec_decode_num_draft_tokens_total{') - _series(rows[0][role], 'vllm:spec_decode_num_draft_tokens_total{')
            accepted = _series(rows[-1][role], 'vllm:spec_decode_num_accepted_tokens_total{') - _series(rows[0][role], 'vllm:spec_decode_num_accepted_tokens_total{')
            if drafts > 0 or draft_tok > 0:
                result['spec_decode'] = {
                    'drafts': drafts,
                    'draft_tokens': draft_tok,
                    'accepted_tokens': accepted,
                    'accept_len': (1.0 + accepted / drafts) if drafts > 0 else None,
                    'draft_accept_rate': (accepted / draft_tok) if draft_tok > 0 else None,
                }
    if role == 'prefill' and len(rows) >= 2:
        result['prefill_tokens'] = _token_split(rows)
    return result


def _server_window(window: List[Dict[str, Any]], instances: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        'instances': {inst['name']: _instance_window(window, inst) for inst in instances},
        **{role: _role_window(
            window, role,
            sum(max(1, int(i.get('dp', 1))) for i in instances if i['role'] == role)
        ) for role in ('prefill', 'decode')},
    }


def _windows_5min(profile, all_records, sampled, instances, start: float, end: float) -> List[Dict[str, Any]]:
    intervals = _intervals(all_records)
    rows = []
    begin = start
    while begin < end - 1:
        finish = min(begin + 300, end)
        started = [r for r in profile if begin <= r['metadata']['request_start_ns'] / 1e9 < finish]
        window = [r for r in sampled if begin <= r['wall'] < finish]
        server = _server_window(window, instances)
        rows.append({
            'from_min': round((begin - start) / 60),
            'to_min': round((finish - start) / 60),
            'new_requests': len(started),
            'ttft_s': _stats([(_metric(r, 'time_to_first_token') or 0) / 1000 for r in started]),
            'client_inflight': _stats([sum(1 for s, e, _ in intervals if s <= t < e)
                                       for t in range(int(begin), int(finish))]),
            'prefill': {k: server['prefill'][k] for k in ('running_sum', 'waiting_sum', 'kv_usage_mean')},
            'decode': {k: server['decode'][k] for k in ('running_sum', 'waiting_sum', 'kv_usage_mean')},
            'phase_mean_s': {name: v['phase_mean_s'] for name, v in server['instances'].items()},
        })
        begin = finish
    return rows


ENGINE_LINE = re.compile(r'INFO (\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2}) \[loggers\.py:\d+\] Engine 000: '
                         r'Avg prompt throughput: ([0-9.]+) tokens/s, Avg generation throughput: ([0-9.]+) tokens/s')


def _engine_rates(case: Path, inst: Dict[str, Any], year: int, start: float, end: float) -> Dict[str, Any]:
    """Computed prompt / generated tok/s from the head's 10 s engine log lines.

    The prefix-cache query counters are re-incremented on every scheduler step
    that retries a capacity-blocked request, so under KV pressure they
    overstate the prompt tokens many times; the engine line counts computed
    tokens only. A line covers the interval since the previous line.
    """
    path = case / 'parts' / f"{inst['name']}_r0.log"
    if not path.exists():
        return {}
    prompt = generated = 0.0
    previous = None
    for line in path.open(errors='ignore'):
        match = ENGINE_LINE.search(line)
        if match is None:
            continue
        month, day, hour, minute, second = (int(v) for v in match.groups()[:5])
        wall = time.mktime((year, month, day, hour, minute, second, 0, 0, -1))
        if previous is not None and start <= wall <= end:
            span = wall - max(previous, start)
            prompt += float(match.group(6)) * span
            generated += float(match.group(7)) * span
        previous = wall
    seconds = end - start
    return {'computed_prompt_tok_s': prompt / seconds, 'generated_tok_s': generated / seconds}


def _startup(case: Path, inst: Dict[str, Any]) -> Dict[str, Any]:
    text = ''.join(Path(p).read_text(errors='ignore') for p in glob.glob(str(case / 'parts' / f"{inst['name']}_r*.log")))
    return {
        'weights_gib': sorted({float(v) for v in re.findall(r'Model loading took ([0-9.]+) GiB', text)}),
        'kv_gib': sorted({float(v) for v in re.findall(r'Available KV cache memory: ([0-9.]+) GiB', text)}),
        'kv_tokens': sorted({int(v.replace(',', '')) for v in re.findall(r'GPU KV cache size: ([0-9,]+) tokens', text)}),
        'fatal_errors': len(re.findall(r'EngineCore encountered a fatal error', text)),
        'tracebacks': text.count('Traceback (most recent call last)'),
    }


def _handoff(case: Path) -> Dict[str, int]:
    text_p = ''.join(Path(p).read_text(errors='ignore') for p in glob.glob(str(case / 'parts' / 'p*_r*.log')))
    text_d = ''.join(Path(p).read_text(errors='ignore') for p in glob.glob(str(case / 'parts' / 'd*_r*.log')))
    proxy = (case / 'proxy.log').read_text(errors='ignore') if (case / 'proxy.log').exists() else ''
    return {
        'p_send_timeouts': len(re.findall(r'timed out after .* without being sent', text_p)),
        'p_missing_transfer_id': len(re.findall(r'Missing transfer_id', text_p)),
        'p_send_failures': len(re.findall(r'Sending to .* failed \(ret=', text_p)),
        'p_expired_before_send': len(re.findall(r'expired before sending on P side', text_p)),
        'xfer_errors': len(re.findall(r'Error happens during transferring kvcache|MooncakeXferMetadata transfer failed',
                                      text_p + text_d)),
        'd_pull_failures': len(re.findall(r'pulling kv_caches for .* failed', text_d)),
        'd_p_ready_timeouts': len(re.findall(r'Timeout waiting for P side ready', text_d)),
        'd_layout_mismatch': text_d.count('pipeline_layout_mismatch'),
        'proxy_prefill_failures': len(re.findall(r'Prefill request .* (failed|cancelled)', proxy)),
        'proxy_decode_failures': len(re.findall(r'Decode request .* failed', proxy)),
        'nixl_xfer_failures': text_d.count('NIXL transfer failure'),
        'nixl_p_expired': text_p.count('Releasing expired KV blocks'),
        'nixl_declined_expired': (text_p + text_d).count('Declining expired remote read'),
        'nixl_after_expiry': text_p.count('Potentially invalid KV blocks'),
    }


def _handoff_wait(case: Path, start: float, end: float) -> Dict[str, Any]:
    """From the proxy's handoff log, for requests received inside the window:
    P response (prefill done) after receipt, and D's first chunk after P's response."""
    path = case / 'handoff.jsonl'
    if not path.exists():
        return {}
    p_done, d_end = {}, {}
    for line in path.open():
        if not line.strip():
            continue
        event = json.loads(line)
        (p_done if event['event'] == 'p_done' else d_end)[event['request_id']] = event
    p_s, gap_s = [], []
    for rid, d in d_end.items():
        if not start <= d['t_recv'] < end or rid not in p_done:
            continue
        p_s.append(p_done[rid]['t'] - d['t_recv'])
        if d.get('t_d_first_chunk'):
            gap_s.append(d['t_d_first_chunk'] - p_done[rid]['t'])
    return {'requests': len(p_s), 'p_done_after_recv_s': _stats(p_s), 'd_first_after_p_done_s': _stats(gap_s)}


def _routing(case: Path, start: Optional[float], end: Optional[float]) -> Dict[str, Any]:
    path = case / 'requests.jsonl'
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.open() if line.strip()]
    inside = [r for r in rows if start is None or start <= r['wall'] < end]
    sessions: Dict[int, set] = {}
    for r in rows:
        if r.get('session'):
            sessions.setdefault(r['prefill_index'], set()).add(r['session'])
    return {
        'requests': len(rows),
        'by_prefill': dict(sorted(Counter(r['prefill_index'] for r in rows).items())),
        'by_decode': dict(sorted(Counter(r['decode_index'] for r in rows).items())),
        'by_prefill_send_window': dict(sorted(Counter(r['prefill_index'] for r in inside).items())),
        'reasons': dict(Counter(r['route'] for r in rows)),
        'sessions_by_prefill': {k: len(v) for k, v in sorted(sessions.items())},
        'prompt_chars_by_prefill_send_window': {
            k: sum(r['message_content_chars'] for r in inside if r['prefill_index'] == k)
            for k in sorted({r['prefill_index'] for r in inside})},
    }


def _req_meets_sla(r: Dict[str, Any], itl_slo_ms: float, ttft_slo_s: float) -> bool:
    if r.get('error'):
        return False
    ttft_ms = _metric(r, 'time_to_first_token')
    if ttft_ms is None or ttft_ms > ttft_slo_s * 1000.0:
        return False
    itl_ms = _metric(r, 'inter_token_latency')
    out_tok = _metric(r, 'output_sequence_length') or 0
    if itl_ms is None:
        return out_tok <= 1
    return itl_ms <= itl_slo_ms


def _joint_sla(
    started: List[Dict[str, Any]],
    profile: List[Dict[str, Any]],
    window: Optional[Dict[str, float]],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    n_tot = len(started)
    win_sec = (window['sent_end'] - window['start']) if window else None
    for label, itl_slo_ms, ttft_slo_s in JOINT_SLA_TIERS:
        passing_started = [r for r in started if _req_meets_sla(r, itl_slo_ms, ttft_slo_s)]
        passing_ttft = [
            r for r in started
            if not r.get('error')
            and (_metric(r, 'time_to_first_token') is not None)
            and (_metric(r, 'time_to_first_token') <= ttft_slo_s * 1000.0)
        ]
        passing_itl = [
            r for r in started
            if not r.get('error')
            and (
                (_metric(r, 'inter_token_latency') is not None and _metric(r, 'inter_token_latency') <= itl_slo_ms)
                or (_metric(r, 'inter_token_latency') is None and (_metric(r, 'output_sequence_length') or 0) <= 1)
            )
        ]
        passing_profile = [r for r in profile if _req_meets_sla(r, itl_slo_ms, ttft_slo_s)]
        goodput = (
            _send_window_output_rate(passing_profile, window['start'], window['sent_end'])
            if window
            else None
        )
        started_goodput = (
            sum((_metric(r, 'output_sequence_length') or 0) for r in passing_started) / win_sec
            if win_sec and win_sec > 0
            else None
        )
        out[label] = {
            'itl_slo_ms': itl_slo_ms,
            'ttft_slo_s': ttft_slo_s,
            'total_requests': n_tot,
            'passing_requests': len(passing_started),
            'joint_attainment_pct': round(100.0 * len(passing_started) / n_tot, 2) if n_tot else None,
            'ttft_attainment_pct': round(100.0 * len(passing_ttft) / n_tot, 2) if n_tot else None,
            'itl_attainment_pct': round(100.0 * len(passing_itl) / n_tot, 2) if n_tot else None,
            'joint_goodput_tok_s': round(goodput, 2) if goodput is not None else None,
            'started_goodput_tok_s': round(started_goodput, 2) if started_goodput is not None else None,
        }
    return out


def _ukv_timeline_window(timeline: List[Dict[str, Any]], start: float, end: float) -> Dict[str, Any]:
    rows = [r for r in timeline if start <= r.get('wall', 0.0) < end]
    if not rows:
        return {}
    d_runs = [r.get('agg_d_running', 0.0) for r in rows]
    d_waits = [r.get('agg_d_waiting', 0.0) for r in rows]
    d_kv_means = []
    d_kv_maxes = []
    p_kv_means = []
    for r in rows:
        d_vals = [dm.get('vllm:kv_cache_usage_perc', 0.0) for dm in (r.get('d') or {}).values()]
        if d_vals:
            d_kv_means.append(sum(d_vals) / len(d_vals))
            d_kv_maxes.append(max(d_vals))
        p_vals = [v for plist in (r.get('p') or {}).values() for v in plist]
        if p_vals:
            p_kv_means.append(sum(p_vals) / len(p_vals))

    def _d_sum(snap: Dict[str, Any], key: str) -> float:
        return sum(dm.get(key, 0.0) for dm in (snap.get('d') or {}).values())

    def _p_sum(snap: Dict[str, Any], key: str) -> float:
        return sum(
            pm.get(key, 0.0)
            for pmlist in (snap.get('p_metrics') or {}).values()
            for pm in pmlist
        )

    out: Dict[str, Any] = {
        'sampled_points': len(rows),
        'decode': {
            'running_sum': _stats(d_runs),
            'waiting_sum': _stats(d_waits),
            'kv_usage_mean': _stats(d_kv_means),
            'kv_usage_busiest_rank': _stats(d_kv_maxes),
        },
        'prefill': {
            'kv_usage_mean': _stats(p_kv_means),
        },
    }
    if len(rows) >= 2:
        first, last = rows[0], rows[-1]
        sec = max(last['wall'] - first['wall'], 1e-6)
        gen_delta = _d_sum(last, 'vllm:generation_tokens_total') - _d_sum(first, 'vllm:generation_tokens_total')
        preempt_delta = _d_sum(last, 'vllm:num_preemptions_total') - _d_sum(first, 'vllm:num_preemptions_total')
        out['decode']['server_gen_tok_s'] = gen_delta / sec
        out['decode']['preemptions'] = preempt_delta
        drafts = _d_sum(last, 'vllm:spec_decode_num_drafts_total') - _d_sum(first, 'vllm:spec_decode_num_drafts_total')
        draft_tok = _d_sum(last, 'vllm:spec_decode_num_draft_tokens_total') - _d_sum(first, 'vllm:spec_decode_num_draft_tokens_total')
        accepted = _d_sum(last, 'vllm:spec_decode_num_accepted_tokens_total') - _d_sum(first, 'vllm:spec_decode_num_accepted_tokens_total')
        if drafts > 0 or draft_tok > 0:
            out['decode']['spec_decode'] = {
                'drafts': drafts,
                'draft_tokens': draft_tok,
                'accepted_tokens': accepted,
                'accept_len': (1.0 + accepted / drafts) if drafts > 0 else None,
                'draft_accept_rate': (accepted / draft_tok) if draft_tok > 0 else None,
            }
        p_q = _p_sum(last, 'vllm:prefix_cache_queries_total') - _p_sum(first, 'vllm:prefix_cache_queries_total')
        p_l1 = _p_sum(last, 'vllm:prefix_cache_hits_total') - _p_sum(first, 'vllm:prefix_cache_hits_total')
        p_l3 = _p_sum(last, 'vllm:external_prefix_cache_hits_total') - _p_sum(first, 'vllm:external_prefix_cache_hits_total')
        if p_q > 0:
            out['prefill']['prefill_tokens'] = {
                'queries': p_q,
                'local_hits': p_l1,
                'store_hits': p_l3,
                'computed': max(0.0, p_q - p_l1 - p_l3),
                'local_hits_ratio': p_l1 / p_q,
                'store_hits_ratio': p_l3 / p_q,
                'computed_ratio': max(0.0, p_q - p_l1 - p_l3) / p_q,
            }
    return out


def analyze_case(path: str, skip_s: float = 0.0) -> Dict[str, Any]:
    case = Path(path)
    status = json.loads((case / 'status.json').read_text())
    instances = status.get('instances') or []
    is_ukv_run = not instances and (case / 'metrics_timeline.jsonl').exists()
    profile_paths = glob.glob(str(case / 'perf_out' / '**' / 'profile_export.jsonl'), recursive=True)
    all_profile = [json.loads(line) for line in open(profile_paths[0]) if line.strip()] if profile_paths else []
    profile = [r for r in all_profile if r['metadata'].get('benchmark_phase') == 'profiling']
    sampled = [json.loads(line) for line in open(case / 'metrics.jsonl') if line.strip()] \
        if (case / 'metrics.jsonl').exists() else []
    timeline = [json.loads(line) for line in open(case / 'metrics_timeline.jsonl') if line.strip()] \
        if (case / 'metrics_timeline.jsonl').exists() else []
    logs = _client_logs(case)
    window = _profiling_window(logs, skip_s)
    # With a skipped head, the per-request stats cover the requests sent inside the window.
    started = [r for r in profile if r['metadata']['request_start_ns'] / 1e9 >= window['start']] \
        if window and skip_s else profile
    input_tokens = [_metric(r, 'input_sequence_length') for r in started]
    output_tokens = [_metric(r, 'output_sequence_length') for r in started]
    result: Dict[str, Any] = {
        'case': case.name,
        'group': status.get('group', 'ukv_tp4'),
        'parallel': status['parallel'],
        'status': status['status'],
        'error': status.get('error'),
        'instances': instances,
        'profile_requests': len(started),
        'error_records': sum(1 for r in started if r.get('error')),
        'input_tokens': _stats(input_tokens),
        'output_tokens': _stats(output_tokens),
        'ttft_ms': _stats([_metric(r, 'time_to_first_token') for r in started]),
        'itl_ms': _stats([_metric(r, 'inter_token_latency') for r in started if _metric(r, 'inter_token_latency')]),
        'latency_ms': _stats([_metric(r, 'request_latency') for r in started]),
        'joint_sla': _joint_sla(started, profile, window),
        'lanes': _lane_stats(logs),
        'startup': {inst['name']: _startup(case, inst) for inst in instances},
        'kv_handoff': _handoff(case) if instances else {},
        'store': _store_usage(case),
    }
    year = time.localtime(status.get('case_start_wall') or status.get('start_wall') or time.time()).tm_year
    xfer_rows = {role: kv_transfer_log(case, [i['name'] for i in instances if i['role'] == role], year)
                 for role in ('prefill', 'decode')}
    result['kv_transfer_log'] = {role: _kv_transfer_sums(rows) for role, rows in xfer_rows.items()}
    summary_paths = glob.glob(str(case / 'perf_out' / '**' / 'profile_export_aiperf.json'), recursive=True)
    if summary_paths:
        aiperf = json.load(open(summary_paths[0]))
        result['aiperf'] = {
            'request_throughput': (aiperf.get('request_throughput') or {}).get('avg'),
            'output_token_throughput': (aiperf.get('output_token_throughput') or {}).get('avg'),
        }
    result['routing'] = _routing(case, window and window['start'], window and window['sent_end'])
    if window is not None:
        start, end = window['start'], window['sent_end']
        result['profiling_window'] = window
        intervals = _intervals(all_profile)
        if is_ukv_run:
            ukv_win = _ukv_timeline_window(timeline, start, end)
            result['send_window'] = {
                'seconds': end - start,
                'client_inflight': _stats([sum(1 for s, e, _ in intervals if s <= t < e) for t in range(int(start), int(end))]),
                'output_tok_s_est': _send_window_output_rate(profile, start, end),
                **ukv_win,
            }
        else:
            inside = [r for r in sampled if start <= r['wall'] < end]
            result['send_window'] = {
                'seconds': end - start,
                'sampled_seconds': len(inside),
                'client_inflight': _stats([sum(1 for s, e, _ in intervals if s <= t < e) for t in range(int(start), int(end))]),
                'output_tok_s_est': _send_window_output_rate(profile, start, end),
                **_server_window(inside, instances),
            }
            result['windows_5min'] = _windows_5min(profile, all_profile, sampled, instances, start, end)
            result['send_window']['kv_transfer_log'] = {role: _kv_transfer_sums(rows, start, end)
                                                        for role, rows in xfer_rows.items()}
            result['send_window']['handoff_wait'] = _handoff_wait(case, start, end)
            rates = {inst['name']: _engine_rates(case, inst, year, start, end) for inst in instances}
            computed = sum(r.get('computed_prompt_tok_s', 0.0) for n, r in rates.items() if n.startswith('p'))
            # Input tokens of the requests whose first token came inside the window.
            prefilled = sum(
                (_metric(r, 'input_sequence_length') or 0) for r in profile
                if start <= r['metadata']['request_start_ns'] / 1e9 + (_metric(r, 'time_to_first_token') or 0) / 1000 < end)
            result['send_window']['engine_rates'] = rates
            result['send_window']['prefill_computed_tok_s'] = computed
            result['send_window']['prefilled_input_tok_s'] = prefilled / (end - start)
            result['send_window']['prefix_reuse_est'] = 1 - computed * (end - start) / prefilled if prefilled else None
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--skip-seconds', type=float, default=0.0,
                        help='drop the first N seconds of the AIPerf send window')
    parser.add_argument('cases', nargs='+')
    args = parser.parse_args()
    results = [analyze_case(path, args.skip_seconds) for path in args.cases]
    Path(args.output).write_text(json.dumps(results, indent=2), encoding='utf-8')
    for r in results:
        w = r.get('send_window', {})
        mc = r['kv_transfer_log']['prefill'].get('MooncakeConnector', {})
        d_insts = w.get('instances', {})
        sla = r.get('joint_sla', {})
        sla_str = ' '.join(
            f"{k}:{v.get('joint_attainment_pct')}%/{v.get('joint_goodput_tok_s')}t/s"
            for k, v in sla.items()
        )
        dec = w.get('decode', {})
        pre = w.get('prefill', {})
        pt = pre.get('prefill_tokens', {})
        sd = dec.get('spec_decode', {})
        print(
            r['case'], r['status'], f"requests={r['profile_requests']}",
            f"errs={r['error_records']}",
            f"out_tok_s={r.get('aiperf', {}).get('output_token_throughput')}",
            f"window_out_tok_s={w.get('output_tok_s_est')}",
            f"srv_gen={dec.get('server_gen_tok_s')}",
            f"TTFT_s(mean/p50/p90/p95)={(r['ttft_ms'].get('mean') or 0)/1000:.2f}/{(r['ttft_ms'].get('p50') or 0)/1000:.2f}/{(r['ttft_ms'].get('p90') or 0)/1000:.2f}/{(r['ttft_ms'].get('p95') or 0)/1000:.2f}",
            f"ITL_ms(mean/p50/p90/p99)={r['itl_ms'].get('mean') or 0:.1f}/{r['itl_ms'].get('p50') or 0:.1f}/{r['itl_ms'].get('p90') or 0:.1f}/{r['itl_ms'].get('p99') or 0:.1f}",
            f"SLA=[{sla_str}]",
            f"accept_len={sd.get('accept_len')}",
            f"L1/L3={pt.get('local_hits_ratio')}/{pt.get('store_hits_ratio')}",
            f"D_kv(mean/max_rank)={dec.get('kv_usage_mean', {}).get('mean')}/{dec.get('kv_usage_busiest_rank', {}).get('max')}",
            f"D_wait_mean={dec.get('waiting_sum', {}).get('mean')}",
            f"routing={r['routing'].get('reasons')}",
        )


if __name__ == '__main__':
    main()
