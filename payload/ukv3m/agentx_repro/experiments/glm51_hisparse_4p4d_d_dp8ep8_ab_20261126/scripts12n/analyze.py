#!/usr/bin/env python3
"""Summarize AgentX 4P4D runs: AIPerf request records + 1 Hz vLLM /metrics samples + service logs.

Usage: python3 analyze.py --output summary.json --case 4p4d_p32 runs/<run>/p32/4p4d_p32 [--case ...]
"""

import argparse
import glob
import json
import re
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

# side -> [(record key, GPU indexes)]; 'gpus' is host A, 'gpus_b' host B,
# 'gpus_c' / 'gpus_d' D's two hosts under quad.
GPU_GROUPS = {
    'pp': {'prefill': [('gpus', {0, 1, 2, 3}), ('gpus_b', {0, 1, 2, 3})],
           'decode': [('gpus', {4, 5, 6, 7}), ('gpus_b', {4, 5, 6, 7})]},
    'split': {'prefill': [('gpus', set(range(8)))], 'decode': [('gpus_b', set(range(8)))]},
    'quad': {'prefill': [('gpus', set(range(8))), ('gpus_b', set(range(8)))],
             'decode': [('gpus_c', set(range(8))), ('gpus_d', set(range(8)))]},
}
LAYOUT = 'pp'
WAITING_PREFIX = 'vllm:num_requests_waiting_by_reason{'


def _gpu_utils(record: Dict[str, Any], side: str) -> List[float]:
    return [gpu['util_pct'] for key, ids in GPU_GROUPS[LAYOUT][side]
            for gpu in record.get(key) or [] if gpu['index'] in ids]


def _pct(values: List[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def _stats(values: List[Optional[float]]) -> Dict[str, float]:
    # Error records carry no metrics.
    values = [v for v in values if v is not None]
    if not values:
        return {}
    return {
        'mean': statistics.mean(values),
        'p50': _pct(values, 0.5),
        'p90': _pct(values, 0.9),
        'p95': _pct(values, 0.95),
        'p99': _pct(values, 0.99),
        'max': max(values),
    }


def _metric(record: Dict[str, Any], name: str) -> Optional[float]:
    item = record.get('metrics', {}).get(name)
    return item.get('value') if isinstance(item, dict) else None


def _series(metrics: Dict[str, float], prefix: str) -> float:
    return sum(value for key, value in metrics.items() if key.startswith(prefix))


def _series_with_label(metrics: Dict[str, float], prefix: str, label: str) -> float:
    return sum(value for key, value in metrics.items() if key.startswith(prefix) and label in key)


def _counter_delta(records: List[Dict[str, Any]], side: str, prefix: str) -> float:
    values = [_series(record[side], prefix) for record in records if record[side]]
    return max(values) - min(values) if values else 0.0


def _count_lines(path: Path, pattern: str) -> int:
    if not path.exists():
        return 0
    regex = re.compile(pattern)
    return sum(1 for line in path.open(errors='ignore') if regex.search(line))


def _client_logs(root: Path) -> str:
    paths = [root / 'client.log'] + [Path(p) for p in glob.glob(str(root / 'perf_out' / '**' / 'aiperf.log'), recursive=True)]
    return '\n'.join(p.read_text(errors='ignore') for p in paths if p.exists())


def _profiling_window(text: str, skip_s: float = 0.0) -> Optional[Dict[str, float]]:
    """Profiling start / send-end / requests-end wall seconds from AIPerf PhaseRecordsStats.

    skip_s drops the head of the send window: 'start' is the profiling start + skip_s.
    """
    match = re.search(
        r'PhaseRecordsStats\(phase=CreditPhase\.PROFILING.*?start_ns=(\d+), sent_end_ns=(\d+), requests_end_ns=(\d+)',
        text,
    )
    if match is None:
        return None
    start, sent_end, requests_end = (int(value) / 1e9 for value in match.groups())
    if not 0 <= skip_s < sent_end - start:
        raise ValueError(f'skip {skip_s} s outside the {sent_end - start:.0f} s send window')
    return {'start': start + skip_s, 'sent_end': sent_end, 'requests_end': requests_end,
            'profiling_start': start, 'skip_s': skip_s}


def _lane_stats(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    match = re.search(r'PROFILING: (\d+) rootless \+ (\d+) gated-parent lanes of (\d+)', text)
    if match:
        out['rootless_lanes'], out['gated_parent_lanes'], out['lanes'] = (int(v) for v in match.groups())
    match = re.search(r'Session-tree slots for phase profiling: peak_open=(\d+)', text)
    if match:
        out['peak_open_trees'] = int(match.group(1))
    branches = re.findall(r'BranchOrchestrator stats: spawned=(\d+) completed=(\d+)', text)
    if branches:
        out['branches_spawned'], out['branches_completed'] = (int(v) for v in branches[-1])
    match = re.search(r'Phase warmup \(warmup\) complete \| completed=(\d+).*?elapsed=([0-9.]+)s', text)
    if match:
        out['warmup_requests'], out['warmup_seconds'] = int(match.group(1)), float(match.group(2))
    match = re.search(r'Phase profiling \(profiling\) complete \| completed=([\d,]+), cancelled=(\d+), errors=(\d+)', text)
    if match:
        out['profiling_completed'] = int(match.group(1).replace(',', ''))
        out['profiling_cancelled'], out['profiling_errors'] = int(match.group(2)), int(match.group(3))
    return out


def _send_window_output_rate(profile: List[Dict[str, Any]], start: float, end: float) -> float:
    """Estimate output tok/s inside [start, end) by spreading each request's tokens over first-token..end."""
    tokens = 0.0
    for record in profile:
        output = _metric(record, 'output_sequence_length') or 0
        request_start = record['metadata']['request_start_ns'] / 1e9
        request_end = record['metadata']['request_end_ns'] / 1e9
        decode_start = request_start + (_metric(record, 'time_to_first_token') or 0) / 1000
        if output <= 0 or request_end <= decode_start:
            continue
        overlap = max(0.0, min(request_end, end) - max(decode_start, start))
        tokens += output * overlap / (request_end - decode_start)
    return tokens / (end - start)


def _intervals(records: List[Dict[str, Any]]) -> List[tuple]:
    return [
        (r['metadata']['request_start_ns'] / 1e9, r['metadata']['request_end_ns'] / 1e9, r['metadata'].get('agent_depth', 0))
        for r in records
    ]


def _server_window(window: List[Dict[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for side in ('prefill', 'decode'):
        result[side] = {
            'running': _stats([_series(r[side], 'vllm:num_requests_running{') for r in window]),
            'capacity_wait': _stats([_series_with_label(r[side], WAITING_PREFIX, 'reason="capacity"') for r in window]),
            'deferred_wait': _stats([_series_with_label(r[side], WAITING_PREFIX, 'reason="deferred"') for r in window]),
            'kv_usage': _stats([_series(r[side], 'vllm:kv_cache_usage_perc') for r in window]),
            'gpu_util': _stats([util for r in window for util in _gpu_utils(r, side)]),
        }
    return result


def _window_stats(
    profile: List[Dict[str, Any]],
    all_records: List[Dict[str, Any]],
    sampled: List[Dict[str, Any]],
    start: float,
    end: float,
) -> Dict[str, Any]:
    """Client in-flight requests, server queues and P prefill compute inside the profiling send window."""
    intervals = _intervals(all_records)
    inflight, inflight_sub = [], []
    for second in range(int(start), int(end)):
        active = [depth for begin, finish, depth in intervals if begin <= second < finish]
        inflight.append(len(active))
        inflight_sub.append(sum(1 for depth in active if depth > 0))
    window = [r for r in sampled if start <= r['wall'] < end and r['prefill'] and r['decode']]
    result: Dict[str, Any] = {
        'seconds': end - start,
        'sampled_seconds': len(window),
        'client_inflight': _stats(inflight),
        'client_inflight_subagent': _stats(inflight_sub),
        'output_tok_s_est': _send_window_output_rate(profile, start, end),
    }
    result.update(_server_window(window))
    if len(window) >= 2:
        delta = {
            name: _series(window[-1]['prefill'], prefix) - _series(window[0]['prefill'], prefix)
            for name, prefix in (
                ('queries', 'vllm:prefix_cache_queries_total'),
                ('gpu_hits', 'vllm:prefix_cache_hits_total'),
                ('cpu_hits', 'vllm:external_prefix_cache_hits_total'),
            )
        }
        computed = delta['queries'] - delta['gpu_hits'] - delta['cpu_hits']
        result['prefill_tokens'] = {
            **delta,
            'gpu_hit_ratio': delta['gpu_hits'] / delta['queries'] if delta['queries'] else None,
            'cpu_hit_ratio': delta['cpu_hits'] / delta['queries'] if delta['queries'] else None,
            'computed': computed,
            'computed_tok_s': computed / (window[-1]['wall'] - window[0]['wall']),
        }
    return result


def _windows_5min(
    profile: List[Dict[str, Any]],
    all_records: List[Dict[str, Any]],
    sampled: List[Dict[str, Any]],
    start: float,
    end: float,
) -> List[Dict[str, Any]]:
    intervals = _intervals(all_records)
    rows = []
    begin = start
    while begin < end - 1:
        finish = min(begin + 300, end)
        started = [r for r in profile if begin <= r['metadata']['request_start_ns'] / 1e9 < finish]
        inflight = [sum(1 for s, e, _ in intervals if s <= t < e) for t in range(int(begin), int(finish))]
        window = [r for r in sampled if begin <= r['wall'] < finish and r['prefill'] and r['decode']]
        row: Dict[str, Any] = {
            'from_min': round((begin - start) / 60),
            'to_min': round((finish - start) / 60),
            'new_requests': len(started),
            'ttft_s': _stats([(_metric(r, 'time_to_first_token') or 0) / 1000 for r in started]),
            'client_inflight': _stats(inflight),
        }
        row.update(_server_window(window))
        rows.append(row)
        begin = finish
    return rows


def analyze_case(name: str, path: str) -> Dict[str, Any]:
    global LAYOUT
    root = Path(path)
    status = json.loads((root / 'status.json').read_text()) if (root / 'status.json').exists() else {}
    LAYOUT = (status.get('env_overrides') or {}).get('UKV_LAYOUT', 'pp')
    profile_path = glob.glob(str(root / 'perf_out' / '**' / 'profile_export.jsonl'), recursive=True)[0]
    all_profile = [json.loads(line) for line in open(profile_path) if line.strip()]
    profile = [r for r in all_profile if r['metadata'].get('benchmark_phase') == 'profiling']
    sampled = [json.loads(line) for line in open(root / 'metrics.jsonl') if line.strip()]
    requests = [json.loads(line) for line in open(root / 'requests.jsonl') if line.strip()]
    logs = _client_logs(root)

    input_tokens = [_metric(r, 'input_sequence_length') for r in profile]
    output_tokens = [_metric(r, 'output_sequence_length') for r in profile]
    result: Dict[str, Any] = {
        'case': name,
        'profile_requests': len(profile),
        'conversations': len({r['metadata'].get('conversation_id') for r in profile}),
        'source_kinds': {},
        'max_agent_depth': max((r['metadata'].get('agent_depth', 0) for r in profile), default=0),
        'input_tokens': _stats(input_tokens),
        'output_tokens': _stats(output_tokens),
        'total_tokens': _stats([a + b for a, b in zip(input_tokens, output_tokens) if a is not None and b is not None]),
        'ttft_ms': _stats([_metric(r, 'time_to_first_token') for r in profile]),
        'itl_ms': _stats([_metric(r, 'inter_token_latency') for r in profile if _metric(r, 'inter_token_latency')]),
        'latency_ms': _stats([_metric(r, 'request_latency') for r in profile]),
        'thinking_high_injected': all(
            r.get('chat_template_kwargs') == {'thinking': True, 'reasoning_effort': 'high'} for r in requests
        ),
        'request_log_count': len(requests),
        'lanes': _lane_stats(logs),
    }
    for record in profile:
        kind = record['metadata'].get('source_kind', 'unknown')
        result['source_kinds'][kind] = result['source_kinds'].get(kind, 0) + 1
    result['ttft_s_by_kind'] = {
        kind: _stats([(_metric(r, 'time_to_first_token') or 0) / 1000 for r in profile if r['metadata'].get('source_kind') == kind])
        for kind in result['source_kinds']
    }

    for side in ('prefill', 'decode'):
        rows = [r for r in sampled if r[side]]
        result[side] = {
            'kv_usage': _stats([_series(r[side], 'vllm:kv_cache_usage_perc') for r in rows]),
            'running': _stats([_series(r[side], 'vllm:num_requests_running{') for r in rows]),
            'capacity_wait': _stats([_series_with_label(r[side], WAITING_PREFIX, 'reason="capacity"') for r in rows]),
            'deferred_wait': _stats([_series_with_label(r[side], WAITING_PREFIX, 'reason="deferred"') for r in rows]),
            'prefix_queries': _counter_delta(sampled, side, 'vllm:prefix_cache_queries_total'),
            'prefix_hits': _counter_delta(sampled, side, 'vllm:prefix_cache_hits_total'),
            'external_queries': _counter_delta(sampled, side, 'vllm:external_prefix_cache_queries_total'),
            'external_hits': _counter_delta(sampled, side, 'vllm:external_prefix_cache_hits_total'),
            'preemptions': _counter_delta(sampled, side, 'vllm:num_preemptions_total'),
        }

    decode_queries = result['decode']['external_queries']
    result['kv_handoff'] = {
        'p_missing_transfer_id_warnings': _count_lines(root / 'prefill.log', r'Missing transfer_id'),
        'p_send_timeouts': _count_lines(root / 'prefill.log', r'timed out after .* without being sent'),
        'p_ready_timeouts': _count_lines(root / 'prefill.log', r'Timeout waiting for P side ready'),
        'd_pull_failure_lines': _count_lines(root / 'decode.log', r'pulling kv_caches for .* failed'),
        'proxy_prefill_failures': _count_lines(root / 'proxy.log', r'Prefill request .* (failed|cancelled)'),
        'warmup_error_records': sum(
            1 for r in all_profile if r['metadata'].get('benchmark_phase') == 'warmup' and r.get('error')
        ),
        'd_external_hit_rate': result['decode']['external_hits'] / decode_queries if decode_queries else None,
    }

    result['deployment'] = status.get('deployment')
    result['layout'] = LAYOUT
    result['startup'] = {}
    for side, log in (('prefill', root / 'prefill.log'), ('decode', root / 'decode.log')):
        text = log.read_text(errors='ignore') if log.exists() else ''
        result['startup'][side] = {
            'weights_gib': sorted({float(v) for v in re.findall(r'Model loading took ([0-9.]+) GiB', text)}),
            'kv_gib': sorted({float(v) for v in re.findall(r'Available KV cache memory: ([0-9.]+) GiB', text)}),
            'kv_tokens': sorted({int(v.replace(',', '')) for v in re.findall(r'GPU KV cache size: ([0-9,]+) tokens', text)}),
        }

    summary_paths = glob.glob(str(root / 'perf_out' / '**' / 'profile_export_aiperf.json'), recursive=True)
    if summary_paths:
        aiperf = json.load(open(summary_paths[0]))
        result['aiperf'] = {
            'request_throughput': (aiperf.get('request_throughput') or {}).get('avg'),
            'output_token_throughput': (aiperf.get('output_token_throughput') or {}).get('avg'),
        }
    window = _profiling_window(logs)
    if window is not None:
        result['profiling_window'] = window
        result['send_window'] = _window_stats(profile, all_profile, sampled, window['start'], window['sent_end'])
        result['windows_5min'] = _windows_5min(profile, all_profile, sampled, window['start'], window['sent_end'])
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--case', nargs=2, action='append', required=True, metavar=('NAME', 'CASE_DIR'))
    args = parser.parse_args()
    results = [analyze_case(name, path) for name, path in args.case]
    Path(args.output).write_text(json.dumps(results, indent=2), encoding='utf-8')
    for r in results:
        w = r.get('send_window', {})
        print(
            r['case'],
            f"requests={r['profile_requests']}",
            f"out_tok_s={r.get('aiperf', {}).get('output_token_throughput')}",
            f"TTFT_mean_s={r['ttft_ms']['mean'] / 1000:.2f}",
            f"ITL_mean_ms={r['itl_ms']['mean']:.1f}",
            f"inflight_mean/max={w.get('client_inflight', {}).get('mean', 0):.1f}/{w.get('client_inflight', {}).get('max', 0)}",
            f"lanes={r['lanes']}",
            f"kv_handoff={r['kv_handoff']}",
        )


if __name__ == '__main__':
    main()
