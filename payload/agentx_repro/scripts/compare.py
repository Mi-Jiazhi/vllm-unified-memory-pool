#!/usr/bin/env python3
"""Side-by-side table of AgentX cases from analyze.py summaries (guide section 5.3 columns).

Usage: python3 compare.py summary.json [summary.json ...] [--markdown out.md]
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

GROUPS = {
    'ukv_pre': 'Unified KV 修复前',
    'ukv_post': 'Unified KV 修复后',
    'ukv_head': 'Unified KV store 关',
    'ukv_store': 'Unified KV store 开',
    'ukv_store1t': 'store 开（1 TB + restore 60 s）',
    '4p4d': 'vLLM PD baseline',
}


def _get(record: Dict[str, Any], *path: str) -> Optional[float]:
    value: Any = record
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value if isinstance(value, (int, float)) else None


def _fmt(value: Optional[float], spec: str, scale: float = 1.0) -> str:
    return '—' if value is None else format(value * scale, spec)


def _pair(a: Optional[float], b: Optional[float], spec: str, scale: float = 1.0, unit: str = '') -> str:
    return f'{_fmt(a, spec, scale)} / {_fmt(b, spec, scale)}{unit}'


def row(record: Dict[str, Any]) -> Dict[str, str]:
    window = record.get('send_window', {})
    tokens = window.get('prefill_tokens', {})
    lanes = record.get('lanes', {})
    return {
        'requests': str(record['profile_requests']),
        'errors': str(lanes.get('profiling_errors', '—')),
        'out_tok_s': _fmt(_get(record, 'aiperf', 'output_token_throughput'), '.1f'),
        'req_s': _fmt(_get(record, 'aiperf', 'request_throughput'), '.3f'),
        'ttft': _pair(_get(record, 'ttft_ms', 'mean'), _get(record, 'ttft_ms', 'p90'), '.2f', 1e-3, ' s'),
        'ttft_p50': _fmt(_get(record, 'ttft_ms', 'p50'), '.2f', 1e-3),
        'itl': _fmt(_get(record, 'itl_ms', 'mean'), '.1f'),
        'latency': _fmt(_get(record, 'latency_ms', 'mean'), '.1f', 1e-3),
        'inflight': _pair(_get(window, 'client_inflight', 'mean'), _get(window, 'client_inflight', 'max'), '.1f'),
        'd_running': _pair(_get(window, 'decode', 'running', 'mean'), _get(window, 'decode', 'running', 'max'), '.1f'),
        'd_kv_max': _fmt(_get(window, 'decode', 'kv_usage', 'max'), '.1%'),
        'p_wait': _pair(
            _get(window, 'prefill', 'capacity_wait', 'mean'), _get(window, 'prefill', 'capacity_wait', 'max'), '.1f'
        ),
        'p_gpu_hit': _fmt(tokens.get('gpu_hit_ratio'), '.1%'),
        'p_cpu_hit': _fmt(tokens.get('cpu_hit_ratio'), '.1%'),
        'p_compute': _fmt(tokens.get('computed_tok_s'), '.0f'),
        'd_preempt': _fmt(_get(record, 'decode', 'preemptions'), '.0f'),
        'd_hit_rate': _fmt(_get(record, 'kv_handoff', 'd_external_hit_rate'), '.3f'),
    }


COLUMNS = [
    ('requests', '请求数'),
    ('errors', '错误'),
    ('out_tok_s', '输出吞吐 tok/s'),
    ('req_s', '请求吞吐 req/s'),
    ('ttft', 'TTFT 均值 / p90'),
    ('ttft_p50', 'TTFT p50 s'),
    ('itl', 'ITL 均值 ms'),
    ('latency', '请求延迟均值 s'),
    ('inflight', '客户端在飞 均值 / 峰值'),
    ('d_running', 'D 运行 均值 / 峰值'),
    ('d_kv_max', 'D KV 峰值'),
    ('p_wait', 'P 排队 均值 / 峰值'),
    ('p_gpu_hit', 'P GPU 前缀命中'),
    ('p_cpu_hit', 'P 外部命中（CPU offload / store）'),
    ('p_compute', 'P 新 token 计算 tok/s'),
    ('d_preempt', 'D 抢占'),
    ('d_hit_rate', 'D 远端命中率'),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('summaries', nargs='+')
    parser.add_argument('--markdown', default=None)
    args = parser.parse_args()

    cases: Dict[str, Dict[str, Any]] = {}
    for path in args.summaries:
        for record in json.loads(Path(path).read_text()):
            cases[record['case']] = record

    by_parallel: Dict[int, List[str]] = {}
    for name in cases:
        match = re.fullmatch(r'(.+)_p(\d+)', name)
        if match:
            by_parallel.setdefault(int(match.group(2)), []).append(name)

    lines: List[str] = []
    for parallel in sorted(by_parallel):
        names = sorted(by_parallel[parallel], key=lambda n: list(GROUPS).index(n.rsplit('_p', 1)[0])
                       if n.rsplit('_p', 1)[0] in GROUPS else 99)
        rows = {name: row(cases[name]) for name in names}
        lines.append(f'### parallel = {parallel}\n')
        lines.append('| 指标 | ' + ' | '.join(GROUPS.get(n.rsplit('_p', 1)[0], n) for n in names) + ' |')
        lines.append('| --- |' + ' ---: |' * len(names))
        for key, title in COLUMNS:
            lines.append(f'| {title} | ' + ' | '.join(rows[n][key] for n in names) + ' |')
        lines.append('')
    text = '\n'.join(lines)
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
