#!/usr/bin/env python3
"""Mooncake store and prefix-reuse figures for Unified KV AgentX cases.

Usage: python3 store_report.py [--json out.json] CASE_DIR [CASE_DIR ...]

Per case, inside the AIPerf profiling send window (same window as analyze.py):
P prefill token split (local prefix-cache hits, store hits, computed), Mooncake
store operations (calls, keys, bytes, mean time), and over the whole case:
restore commits, store exports (queued / done / skipped by reason), store
occupancy from the master log, and fatal errors.
"""

import argparse
import glob
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

OP_PREFIX = 'vllm:mooncake_store_operation_'
OP_LABELS = re.compile(r'operation="([^"]+)".*status="([^"]+)"')


def _series(metrics: Dict[str, float], prefix: str) -> float:
    return sum(value for key, value in metrics.items() if key.startswith(prefix))


def _window(case: Path) -> Optional[Dict[str, float]]:
    paths = [case / 'client.log'] + [Path(p) for p in glob.glob(str(case / 'perf_out' / '**' / 'aiperf.log'), recursive=True)]
    text = '\n'.join(p.read_text(errors='ignore') for p in paths if p.exists())
    match = re.search(
        r'PhaseRecordsStats\(phase=CreditPhase\.PROFILING.*?start_ns=(\d+), sent_end_ns=(\d+), requests_end_ns=(\d+)', text
    )
    if match is None:
        return None
    start, sent_end, requests_end = (int(v) / 1e9 for v in match.groups())
    return {'start': start, 'sent_end': sent_end, 'requests_end': requests_end}


def _operations(first: Dict[str, float], last: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    """Counter deltas of the Mooncake store metrics, keyed by operation/status."""
    out: Dict[str, Dict[str, float]] = {}
    for key, value in last.items():
        if not key.startswith(OP_PREFIX):
            continue
        labels = OP_LABELS.search(key)
        if labels is None:
            continue
        name = key[len(OP_PREFIX):key.index('{')]
        op = f'{labels.group(1)}:{labels.group(2)}'
        out.setdefault(op, {})
        out[op][name] = out[op].get(name, 0.0) + value - first.get(key, 0.0)
    for values in out.values():
        count = values.get('time_seconds_count', 0.0)
        values['mean_ms'] = 1000 * values.get('time_seconds_sum', 0.0) / count if count else None
    return out


def _token_split(window: List[Dict[str, Any]]) -> Dict[str, Any]:
    first, last = window[0]['prefill'], window[-1]['prefill']
    delta = {
        name: _series(last, prefix) - _series(first, prefix)
        for name, prefix in (
            ('queries', 'vllm:prefix_cache_queries_total'),
            ('local_hits', 'vllm:prefix_cache_hits_total'),
            ('store_hits', 'vllm:external_prefix_cache_hits_total'),
        )
    }
    queries = delta['queries']
    delta['computed'] = queries - delta['local_hits'] - delta['store_hits']
    seconds = window[-1]['wall'] - window[0]['wall']
    delta['computed_tok_s'] = delta['computed'] / seconds if seconds else None
    for name in ('local_hits', 'store_hits', 'computed'):
        delta[f'{name}_ratio'] = delta[name] / queries if queries else None
    return delta


EXPORT_LINE = re.compile(r'Mooncake export (queued|done|skipped): request=(\S+) (.*)$')
COVERED = 'covered_at_handoff'


def _phase(rest: str) -> str:
    """The export phase; logs before handoff exports have none (= full)."""
    match = re.search(r' phase=(\w+)', rest)
    return match.group(1) if match else 'full'


def _quantile(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def _exports(log: str) -> Dict[str, Any]:
    restores = Counter(re.findall(r'kind=restore request=\S+ status=(\w+)', log))
    committed = set(re.findall(r'kind=restore request=(\S+) status=committed', log))
    queued, done, skipped = [], [], Counter()
    by_phase: Dict[str, Counter] = {}
    seconds_by_phase: Dict[str, List[float]] = {}
    exported_originals: Dict[str, set] = {'handoff': set(), 'full': set()}
    covered = 0
    for line in log.splitlines():
        match = EXPORT_LINE.search(line)
        if match is None:
            continue
        kind, request, rest = match.groups()
        phase = _phase(rest)
        counts = by_phase.setdefault(phase, Counter())
        if kind == 'queued':
            tokens = int(re.search(r'tokens=(\d+)', rest).group(1))
            queued.append((request, tokens, phase))
            counts['queued'] += 1
            if not request.startswith('ukv-export:') and phase in exported_originals:
                exported_originals[phase].add(request)
        elif kind == 'done':
            seconds = float(re.search(r'seconds=([0-9.]+)', rest).group(1))
            done.append(seconds)
            counts['done'] += 1
            seconds_by_phase.setdefault(phase, []).append(seconds)
        else:
            reason = re.search(r'reason=(\S+)', rest).group(1)
            if reason == COVERED:
                covered += 1
                continue
            skipped[reason] += 1
            counts['skipped'] += 1
    phases = {}
    for phase, counts in by_phase.items():
        seconds = seconds_by_phase.get(phase, [])
        phases[phase] = {
            **dict(counts),
            'seconds_p50': _quantile(seconds, 0.5),
            'seconds_p90': _quantile(seconds, 0.9),
            'seconds_max': max(seconds, default=None),
        }
    exported = exported_originals['handoff'] | exported_originals['full']
    waits = [float(w) for w in re.findall(r'UKV handoff export gate released: request=\d+ waited_s=([0-9.]+)', log)]
    return {
        'restores': dict(restores),
        'exports_queued': len(queued),
        'exports_queued_synthetic': sum(1 for request, _, _ in queued if request.startswith('ukv-export:')),
        'exports_done': len(done),
        'exports_skipped': sum(skipped.values()),
        'skip_reasons': dict(skipped.most_common()),
        'exports_covered_at_handoff': covered,
        'exported_tokens': sum(tokens for _, tokens, _ in queued),
        'export_seconds_mean': statistics.mean(done) if done else None,
        'export_seconds_max': max(done) if done else None,
        'phases': phases,
        # Committed restores whose original prompt had a handoff or full export queued.
        'export_coverage': len(committed & exported) / len(committed) if committed else None,
        'exported_originals': {phase: len(ids) for phase, ids in exported_originals.items()},
        'gate_waits': len(waits),
        'gate_wait_p50_s': _quantile(waits, 0.5),
        'gate_wait_p90_s': _quantile(waits, 0.9),
        'gate_wait_max_s': max(waits, default=None),
        'gate_expired': log.count('UKV handoff export gate expired'),
        'gate_slow': log.count('UKV handoff export still reading'),
        'handoff_dropped': log.count('Mooncake handoff export dropped'),
        'exports_incomplete': log.count('Mooncake export incomplete'),
    }


CHECKPOINT_LINE = re.compile(r'Mooncake checkpoint (queued|done|gave up|skipped|expired|summary): request=(\S+) (.*)$')


def _checkpoints(log: str) -> Dict[str, Any]:
    """Step writes of checkpoint tails (UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE)."""
    counts: Counter = Counter()
    seconds: List[float] = []
    segments = written = failed = 0
    for line in log.splitlines():
        match = CHECKPOINT_LINE.search(line)
        if match is None:
            continue
        kind, _, rest = match.groups()
        if kind == 'queued':
            attempt = int(re.search(r'attempt=(\d+)', rest).group(1))
            counts['queued' if attempt == 1 else 'retried'] += 1
            counts['pages'] += int(re.search(r'pages=(\d+)', rest).group(1)) if attempt == 1 else 0
        elif kind == 'done':
            counts['done'] += 1
            seconds.append(float(re.search(r'seconds=([0-9.]+)', rest).group(1)))
        elif kind == 'summary':
            counts['requests'] += 1
            segments += int(re.search(r'segments=(\d+)', rest).group(1))
            written += int(re.search(r'written=(\d+)', rest).group(1))
            failed += int(re.search(r'failed=(\d+)', rest).group(1))
        else:
            counts[kind.replace(' ', '_')] += 1
    # Handoff exports log the checkpoint tails they could not pin. With step
    # writes on, a dropped tail was usually already stored by its step write,
    # so this is no longer a loss metric.
    dropped = [int(d) for d in re.findall(r'Mooncake export queued: .*dropped_tails=(\d+) phase=handoff', log)]
    return {
        **dict(counts),
        'segments': segments,
        'written': written,
        'failed': failed,
        # Written / crossed, over requests whose summary was logged.
        'coverage': written / segments if segments else None,
        'seconds_p50': _quantile(seconds, 0.5),
        'seconds_p90': _quantile(seconds, 0.9),
        'seconds_max': max(seconds, default=None),
        'handoff_dropped_tails_total': sum(dropped),
        'handoff_exports_with_dropped_tails': sum(1 for d in dropped if d),
    }


def _store_usage(case: Path) -> Dict[str, Any]:
    path = case / 'store' / 'master.log'
    if not path.exists():
        return {}
    used, keys = [], []
    for line in path.open(errors='ignore'):
        match = re.search(r'Mem Storage: ([0-9.]+) ([KMGT]?B) / ([0-9.]+) ([KMGT]?B).*?Keys: (\d+)', line)
        if match:
            scale = {'B': 1, 'KB': 1e3, 'MB': 1e6, 'GB': 1e9, 'TB': 1e12}
            used.append(float(match.group(1)) * scale[match.group(2)])
            keys.append(int(match.group(5)))
            capacity = float(match.group(3)) * scale[match.group(4)]
    if not used:
        return {}
    return {'peak_gb': max(used) / 1e9, 'final_gb': used[-1] / 1e9, 'capacity_gb': capacity / 1e9, 'final_keys': keys[-1]}


def report(case: Path) -> Dict[str, Any]:
    status = json.loads((case / 'status.json').read_text()) if (case / 'status.json').exists() else {}
    log = (case / 'prefill.log').read_text(errors='ignore') if (case / 'prefill.log').exists() else ''
    result: Dict[str, Any] = {
        'case': case.name,
        'deployment': status.get('deployment'),
        'status': status.get('status'),
        'env_overrides': status.get('env_overrides'),
        'p_fatal_errors': len(re.findall(r'EngineCore encountered a fatal error', log)),
        'p_store_errors': len(re.findall(r'ERROR .*(?:[Mm]ooncake|kvpool|store)', log)),
    }
    result.update(_exports(log))
    result['checkpoints'] = _checkpoints(log)
    result['store'] = _store_usage(case)
    sampled = [json.loads(line) for line in open(case / 'metrics.jsonl') if line.strip()]
    sampled = [r for r in sampled if r['prefill']]
    window = _window(case)
    if window is not None:
        inside = [r for r in sampled if window['start'] <= r['wall'] < window['sent_end']]
        if len(inside) >= 2:
            result['send_window_tokens'] = _token_split(inside)
            result['send_window_store_ops'] = _operations(inside[0]['prefill'], inside[-1]['prefill'])
    if len(sampled) >= 2:
        result['whole_case_tokens'] = _token_split(sampled)
        result['whole_case_store_ops'] = _operations(sampled[0]['prefill'], sampled[-1]['prefill'])
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('cases', nargs='+')
    parser.add_argument('--json', default=None)
    args = parser.parse_args()
    results = [report(Path(c)) for c in args.cases]
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2), encoding='utf-8')
    for r in results:
        tokens = r.get('send_window_tokens', {})
        print(
            r['case'],
            f"status={r['status']}",
            f"fatal={r['p_fatal_errors']}",
            f"restores={r['restores']}",
            f"exports queued/done/skipped={r['exports_queued']}/{r['exports_done']}/{r['exports_skipped']}",
            f"skip={r['skip_reasons']}",
            f"store={r['store']}",
        )
        coverage = r['export_coverage']
        print(
            '  exports by phase:',
            {phase: {k: v for k, v in values.items() if v is not None} for phase, values in r['phases'].items()},
            f"covered_at_handoff={r['exports_covered_at_handoff']}",
            f"coverage={coverage:.1%}" if coverage is not None else 'coverage=—',
            f"originals={r['exported_originals']}",
        )
        if r['gate_waits']:
            print(
                '  gate:',
                f"waits={r['gate_waits']}",
                f"p50/p90/max={r['gate_wait_p50_s']:.3f}/{r['gate_wait_p90_s']:.3f}/{r['gate_wait_max_s']:.3f}s",
                f"expired={r['gate_expired']} slow={r['gate_slow']}",
                f"handoff_dropped={r['handoff_dropped']} incomplete={r['exports_incomplete']}",
            )
        ck = r['checkpoints']
        if ck.get('queued') or ck.get('requests'):
            coverage = ck['coverage']
            print(
                '  checkpoint step writes:',
                f"segments={ck['segments']} written={ck['written']} failed={ck['failed']}",
                f"coverage={coverage:.2%}" if coverage is not None else 'coverage=—',
                f"queued={ck.get('queued', 0)} retried={ck.get('retried', 0)} done={ck.get('done', 0)}",
                f"gave_up={ck.get('gave_up', 0)} skipped={ck.get('skipped', 0)} expired={ck.get('expired', 0)}",
                f"pages={ck.get('pages', 0)}",
                f"p50/p90/max={ck['seconds_p50']}/{ck['seconds_p90']}/{ck['seconds_max']}s",
            )
            print(
                '  handoff dropped_tails (step writes on: not a loss metric):',
                f"total={ck['handoff_dropped_tails_total']}",
                f"exports={ck['handoff_exports_with_dropped_tails']}",
            )
        if tokens:
            print(
                '  send window:',
                f"queries={tokens['queries']:.0f}",
                f"local={tokens['local_hits_ratio']:.1%}",
                f"store={tokens['store_hits_ratio']:.1%}",
                f"computed={tokens['computed_ratio']:.1%} ({tokens['computed_tok_s']:.0f} tok/s)",
            )
        for op, values in sorted(r.get('send_window_store_ops', {}).items()):
            mean = values.get('mean_ms')
            print(
                f'  {op}: calls={values.get("total", 0):.0f} keys={values.get("keys_total", 0):.0f}',
                f'GB={values.get("bytes_total", 0) / 1e9:.2f}',
                f'mean_ms={mean:.1f}' if mean is not None else 'mean_ms=—',
            )


if __name__ == '__main__':
    main()
