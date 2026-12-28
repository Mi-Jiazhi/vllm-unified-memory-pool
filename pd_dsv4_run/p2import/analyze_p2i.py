#!/usr/bin/env python3
"""Summarize 2P1D import runs: analyze.py's AgentX summary, P2 load, and the proxy's per-route legs.

Usage: python3 analyze_p2i.py --output summary.json --case NAME CASE_DIR [--case ...]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import analyze


def _legs(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in rows if 'error' not in r]
    return {
        'requests': len(rows),
        'errors': len(rows) - len(ok),
        'prompt_tokens': analyze._stats([r.get('p1_prompt_tokens') for r in ok]),
        'p2_s': analyze._stats([r['t_p2_done'] - r['t_p2_start'] for r in ok if 't_p2_done' in r]),
        'p1_s': analyze._stats([r['t_p1_done'] - r['t_p1_start'] for r in ok if 't_p1_done' in r]),
        'first_chunk_s': analyze._stats([r['t_first_chunk'] - r['wall'] for r in ok if 't_first_chunk' in r]),
    }


def _computed_tokens(window: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Prefill tokens a producer computed: connector queries cover what the local
    cache missed, so queries - hits holds for imports (N - (N - 1)) as well."""
    if len(window) < 2:
        return {}
    delta = {
        name: analyze._series(window[-1]['prefill'], prefix) - analyze._series(window[0]['prefill'], prefix)
        for name, prefix in (
            ('local_queries', 'vllm:prefix_cache_queries_total'),
            ('local_hits', 'vllm:prefix_cache_hits_total'),
            ('external_queries', 'vllm:external_prefix_cache_queries_total'),
            ('external_hits', 'vllm:external_prefix_cache_hits_total'),
        )
    }
    computed = delta['external_queries'] - delta['external_hits']
    return {**delta, 'computed': computed, 'computed_tok_s': computed / (window[-1]['wall'] - window[0]['wall'])}


def _p2_window(sampled: List[Dict[str, Any]], start: float, end: float) -> Dict[str, Any]:
    window = [r for r in sampled if start <= r['wall'] < end and r['prefill']]
    return {
        'sampled_seconds': len(window),
        'running': analyze._stats([analyze._series(r['prefill'], 'vllm:num_requests_running{') for r in window]),
        'waiting': analyze._stats([analyze._series(r['prefill'], 'vllm:num_requests_waiting{') for r in window]),
        'kv_usage': analyze._stats([analyze._series(r['prefill'], 'vllm:kv_cache_usage_perc') for r in window]),
        'gpu_util': analyze._stats([gpu['util_pct'] for r in window for gpu in r.get('gpus_b') or []]),
        'prefill_tokens': _computed_tokens(window),
    }


def analyze_case(name: str, path: str) -> Dict[str, Any]:
    root = Path(path)
    result = analyze.analyze_case(name, path)
    window = result.get('profiling_window')
    if window is None:
        return result
    start, end = window['start'], window['sent_end']
    requests = [json.loads(line) for line in open(root / 'requests.jsonl') if line.strip()]
    sent = [r for r in requests if start <= r['wall'] < end]
    result['routes'] = {
        'direct': _legs([r for r in sent if not r.get('imported')]),
        'import': _legs([r for r in sent if r.get('imported')]),
    }
    sampled_p1 = [json.loads(line) for line in open(root / 'metrics.jsonl') if line.strip()]
    result['p1_prefill_tokens'] = _computed_tokens(
        [r for r in sampled_p1 if start <= r['wall'] < end and r['prefill']]
    )
    p2_path = root / 'metrics_p2.jsonl'
    if p2_path.exists():
        sampled = [json.loads(line) for line in open(p2_path) if line.strip()]
        result['p2'] = _p2_window(sampled, start, end)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--case', nargs=2, action='append', required=True, metavar=('NAME', 'CASE_DIR'))
    args = parser.parse_args()
    summary = [analyze_case(name, path) for name, path in args.case]
    Path(args.output).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
