"""Summarize a ``bench_decode_staircase.py`` run: one row per plateau, i.e. per decode batch size on D.

Client-side numbers come from the per-chunk times in ``requests.jsonl`` restricted to each plateau's measurement
window; server-side numbers from the D ``/metrics`` snapshots the driver took at the two window edges, so both cover
the same interval. ``step_ms_server`` is running requests / generation rate, the definition used by the earlier
decode-bench reports.

The run is valid only if neither D nor P preempted a request between the driver's baseline (taken before the warm-up)
and the drain at the end. The other checks (P served the shared prefix from cache, D had no local prefix hit, D
drained) are reported next to it.

usage: analyze_decode_staircase.py RUN_DIR [--plot]
Writes ``summary.json`` and ``curve.csv``; ``--plot`` adds ``curve.png`` (needs matplotlib, e.g. the
``/dockerdata/pd_swe_perf_run2/.venv_perf`` interpreter).
"""

import argparse
import bisect
import csv
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

CSV_FIELDS = (
    'plateau',
    'batch',
    'server_running',
    'running_per_engine_max',
    'server_tok_s',
    'client_tok_s',
    'tok_s_per_request',
    'step_ms_server',
    'step_ms_client_median',
    'itl_ms_p50',
    'itl_ms_p90',
    'itl_ms_p99',
    'itl_ms_mean',
    'tokens_per_chunk',
    'context_mean',
    'context_max',
    'kv_usage_max',
    'kv_usage_mean',
    'waiting',
    'window_s',
)


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding='utf-8') if line.strip()]


def _json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def _mean(values: List[float]) -> Optional[float]:
    return statistics.mean(values) if values else None


def _quantile(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def _tokens_at(stream: Dict[str, Any], t: float) -> int:
    """Cumulative completion tokens the client had received from ``stream`` at time ``t``."""
    i = bisect.bisect_right(stream['times'], t) - 1
    return stream['tokens'][i] if i >= 0 else 0


def plateau_row(plateau: Dict[str, Any], streams: List[Dict[str, Any]], prompt_tokens: int) -> Dict[str, Any]:
    t0, t1 = plateau['window']
    span = t1 - t0
    active = [s for s in streams if s['times'] and s['times'][0] <= t0]
    tokens = 0
    chunks = 0
    step_ms: List[float] = []
    itl_ms: List[float] = []
    contexts: List[float] = []
    for stream in active:
        generated = _tokens_at(stream, t1) - _tokens_at(stream, t0)
        tokens += generated
        if generated > 0:
            step_ms.append(span / generated * 1000.0)
        contexts.append((stream['prompt_tokens'] or prompt_tokens) + _tokens_at(stream, (t0 + t1) / 2))
        times, counts = stream['times'], stream['tokens']
        lo, hi = bisect.bisect_left(times, t0), bisect.bisect_right(times, t1)
        for i in range(max(lo, 1), hi):
            if times[i - 1] < t0:
                continue
            chunks += 1
            # The frontend merges tokens into one chunk when it falls behind, so ITL is per token.
            itl_ms.append((times[i] - times[i - 1]) / (counts[i] - counts[i - 1]) * 1000.0)
    server = plateau['server']
    running_by_engine = server['running_by_engine']
    usage_by_engine = server['kv_usage_by_engine']
    running = sum(running_by_engine.values()) if running_by_engine else None
    server_tok_s = (
        server['generation_tokens_delta'] / server['span_s']
        if server.get('generation_tokens_delta') is not None and server['span_s'] > 0
        else None
    )
    return {
        'plateau': plateau['plateau'],
        'batch': len(active),
        'server_running': running,
        'running_per_engine_max': max(running_by_engine.values()) if running_by_engine else None,
        'running_by_engine': running_by_engine,
        'server_tok_s': server_tok_s,
        'client_tok_s': tokens / span if span > 0 else None,
        'tok_s_per_request': tokens / span / len(active) if span > 0 and active else None,
        'step_ms_server': running / server_tok_s * 1000.0 if running and server_tok_s else None,
        'step_ms_client_median': statistics.median(step_ms) if step_ms else None,
        'itl_ms_p50': _quantile(itl_ms, 0.5),
        'itl_ms_p90': _quantile(itl_ms, 0.9),
        'itl_ms_p99': _quantile(itl_ms, 0.99),
        'itl_ms_mean': _mean(itl_ms),
        'itl_samples': len(itl_ms),
        'tokens_per_chunk': tokens / chunks if chunks else None,
        'context_mean': _mean(contexts),
        'context_max': max(contexts) if contexts else None,
        'kv_usage_max': max(usage_by_engine.values()) if usage_by_engine else None,
        'kv_usage_mean': _mean(list(usage_by_engine.values())),
        'kv_usage_by_engine': usage_by_engine,
        'waiting': server.get('waiting'),
        'window_s': span,
        'next_group_predicted_kv_max': plateau.get('next_group_predicted_kv_max'),
    }


def _checks(run: Dict[str, Any], warmup: Dict[str, Any]) -> Dict[str, Any]:
    preemptions = run.get('preemptions') or {}
    invalid = []
    for role in ('decode', 'prefill'):
        count = preemptions.get(role)
        if count is None:
            invalid.append(f'{role} preemption counter unavailable')
        elif count > 0:
            invalid.append(f'{role} preempted {count:.0f} request(s)')
    prefix = warmup.get('checks') or {}
    return {
        'valid': not invalid,
        'invalid_reasons': invalid,
        'preemptions': preemptions,
        'p_prefix_hit_ok': prefix.get('p_prefix_hit_ok'),
        'p_local_compute_tokens': prefix.get('p_local_compute_tokens'),
        'd_no_local_hit_ok': prefix.get('d_no_local_hit_ok'),
        'd_local_cache_hit_tokens_whole_run': run.get('d_local_cache_hit_tokens'),
        'drained': run.get('drained'),
    }


def _plot(rows: List[Dict[str, Any]], path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib is not installed in this interpreter; skipping curve.png')
        return
    x = [row['batch'] for row in rows]
    fig, (throughput, latency) = plt.subplots(1, 2, figsize=(12, 4.5))
    throughput.plot(x, [row['server_tok_s'] for row in rows], 'o-', label='server (generation_tokens_total)')
    throughput.plot(x, [row['client_tok_s'] for row in rows], 'x--', label='client (streamed tokens)')
    throughput.set_xlabel('decode batch size (requests running on D)')
    throughput.set_ylabel('D output throughput (tok/s)')
    throughput.grid(alpha=0.3)
    throughput.legend()
    latency.plot(x, [row['itl_ms_p50'] for row in rows], 'o-', label='client ITL p50')
    latency.plot(x, [row['itl_ms_p90'] for row in rows], 's--', label='client ITL p90')
    latency.plot(x, [row['step_ms_server'] for row in rows], 'x:', label='server step (running / rate)')
    latency.set_xlabel('decode batch size (requests running on D)')
    latency.set_ylabel('ms')
    latency.grid(alpha=0.3)
    latency.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f'wrote {path}')


def _fmt(value: Optional[float], digits: int = 1) -> str:
    return '-' if value is None else f'{value:.{digits}f}'


def analyze(out: Path, plot: bool = False) -> Dict[str, Any]:
    """Write ``summary.json`` / ``curve.csv`` for the run in ``out`` and return the summary."""
    run = _json(out / 'run.json')
    warmup = _json(out / 'warmup.json')
    plateaus = _jsonl(out / 'plateaus.jsonl')
    streams = _jsonl(out / 'requests.jsonl')
    rows = [plateau_row(plateau, streams, run.get('prompt_tokens') or 0) for plateau in plateaus]
    summary = {
        **_checks(run, warmup),
        'stop_reason': run.get('stop_reason'),
        'engines': run.get('engines'),
        'group_size': run.get('group_size'),
        'prompt_tokens': run.get('prompt_tokens'),
        'requests_sent': len(streams),
        'max_batch': max((row['batch'] for row in rows), default=0),
        'warmup': {key: warmup.get(key) for key in ('cold', 'hit_check')},
        'curve': rows,
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (out / 'curve.csv').open('w', newline='', encoding='utf-8') as sink:
        writer = csv.DictWriter(sink, fieldnames=CSV_FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(
        f'{"batch":>5} {"run/eng":>7} {"srv tok/s":>9} {"step ms":>8} {"itl p50":>8} {"itl p90":>8} {"ctx K":>6} {"kv max":>6}'
    )
    for row in rows:
        print(
            f'{row["batch"]:>5} {_fmt(row["running_per_engine_max"], 0):>7} {_fmt(row["server_tok_s"], 0):>9} '
            f'{_fmt(row["step_ms_server"]):>8} {_fmt(row["itl_ms_p50"]):>8} {_fmt(row["itl_ms_p90"]):>8} '
            f'{_fmt((row["context_mean"] or 0) / 1000):>6} {_fmt(row["kv_usage_max"], 3):>6}'
        )
    verdict = 'VALID' if summary['valid'] else 'INVALID: ' + '; '.join(summary['invalid_reasons'])
    print(f'{verdict} (stop: {summary["stop_reason"]}, drained: {summary["drained"]})')
    if plot:
        _plot(rows, out / 'curve.png')
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    analyze(Path(args.run_dir), plot=args.plot)


if __name__ == '__main__':
    main()
