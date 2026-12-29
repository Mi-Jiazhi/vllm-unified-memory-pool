#!/usr/bin/env python3
"""Decompose P's "computed" prompt share (queries - local hits - store hits) per request.

Usage: decomp_diag.py RUN_DIR [--json OUT]
RUN_DIR holds diag/prefill_*.jsonl (diag3m/hooks/sitecustomize.py) and p64/<case>/.

For every profiling request started inside the send window (matched to its P
record by prompt length and time):
  P  prompt tokens            R  reusable = min(previous prompt of the conversation, P)
  N  new = P - R              C  hit at the first successful admission (local + store)
  W  prefill tokens actually scheduled on P
  metric  queries - local hits - store hits as the Prometheus counters add them
          (every admission attempt adds its queries and local hits; store hits
          are added per successful allocation)
metric = N + (R - C) + (W - (P - C)) + (metric - W):
  new, reuse miss (split into checkpoint tail / large miss), preemption recompute,
  counter inflation from failed admission attempts.
"""

import argparse
import bisect
import datetime as dt
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

CHECKPOINT = 4096
TZ = dt.timezone(dt.timedelta(hours=8))


def _load_diag(run: Path) -> list:
    records = []
    for path in glob.glob(str(run / 'diag' / 'prefill_*.jsonl')):
        records += [json.loads(line) for line in open(path) if line.strip()]
    return records


def _export_done_times(log: Path, year: int) -> dict:
    """request id -> wall time of its first 'Mooncake export done' (Unified KV)."""
    done = {}
    pattern = re.compile(r' (\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) .*Mooncake export done: request=(\S+)')
    for line in log.open(errors='ignore'):
        match = pattern.search(line)
        if match:
            month, day, hour, minute, second, rid = match.groups()
            wall = dt.datetime(year, int(month), int(day), int(hour), int(minute), int(second), tzinfo=TZ).timestamp()
            done.setdefault(rid, wall)
    return done


def _per_request(diag: dict) -> dict:
    admits = diag['admits']
    queries = diag['queries']
    first_admit = admits[0] if admits else None

    def local_hit_before(t):
        hits = [q[2] for q in queries if q[0] <= t + 1e-3]
        return hits[-1] if hits else 0

    c_first = (local_hit_before(first_admit[0]) + first_admit[1]) if first_admit else 0
    metric = sum(q[1] - q[2] for q in queries) - sum(a[1] for a in admits)
    return {
        'c_first': c_first,
        'local_first': local_hit_before(first_admit[0]) if first_admit else 0,
        'store_first': first_admit[1] if first_admit else 0,
        'admit_t': first_admit[0] if first_admit else None,
        'attempts': len(queries),
        'admissions': len(admits),
        'work': diag['work'],
        'metric': metric,
        'preemptions': diag.get('preemptions', 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--json')
    args = parser.parse_args()
    run = Path(args.run)
    case = Path(glob.glob(str(run / 'p*' / '*' / 'status.json'))[0]).parent
    profile = [json.loads(line) for line in open(glob.glob(str(case / 'perf_out' / '**' / 'profile_export.jsonl'), recursive=True)[0]) if line.strip()]
    logs = '\n'.join(Path(p).read_text(errors='ignore') for p in [case / 'client.log'] + glob.glob(str(case / 'perf_out' / '**' / 'aiperf.log'), recursive=True))
    window = re.search(r'PhaseRecordsStats\(phase=CreditPhase\.PROFILING.*?start_ns=(\d+), sent_end_ns=(\d+)', logs)
    w_start, w_end = int(window.group(1)) / 1e9, int(window.group(2)) / 1e9
    year = dt.datetime.fromtimestamp(w_start, TZ).year
    exports = _export_done_times(case / 'prefill.log', year)

    diag = _load_diag(run)
    by_prompt = defaultdict(list)
    for record in diag:
        by_prompt[record['prompt']].append(record)
    for items in by_prompt.values():
        items.sort(key=lambda r: r['first_seen'])

    conversations = defaultdict(list)
    for record in profile:
        prompt = (record['metrics'].get('usage_prompt_tokens') or {}).get('value')
        conversations[record['metadata']['conversation_id']].append(record | {'_prompt': int(prompt or 0)})

    totals = Counter()
    rows = []
    for turns in conversations.values():
        turns.sort(key=lambda r: (r['metadata'].get('turn_index', 0), r['metadata']['request_start_ns']))
        previous_prompt, previous_rid = 0, None
        for record in turns:
            prompt = record['_prompt']
            start = record['metadata']['request_start_ns'] / 1e9
            match = None
            for index, candidate in enumerate(by_prompt.get(prompt, [])):
                if candidate['first_seen'] >= start - 5:
                    match = by_prompt[prompt].pop(index)
                    break
            in_window = record['metadata'].get('benchmark_phase') == 'profiling' and w_start <= start < w_end
            if in_window and prompt and match is not None:
                info = _per_request(match)
                reusable = min(previous_prompt, prompt)
                new = prompt - reusable
                miss = reusable - info['c_first']
                ideal = prompt - info['c_first']
                preempt = info['work'] - ideal
                inflation = info['metric'] - info['work']
                row = {'rid': match['rid'], 'prompt': prompt, 'reusable': reusable, 'new': new, 'miss': miss,
                       'preempt': preempt, 'inflation': inflation, **info,
                       'first_turn': previous_prompt == 0}
                if miss > 0 and info['c_first'] > 0 and reusable - info['c_first'] < CHECKPOINT:
                    kind = 'tail'
                elif miss > 0:
                    kind = 'large'
                    if previous_rid and info['admit_t'] is not None:
                        done = exports.get(previous_rid)
                        kind = 'large_prev_export_pending' if done is None or done > info['admit_t'] else 'large_prev_exported'
                else:
                    kind = 'hit_or_better'
                row['miss_kind'] = kind
                rows.append(row)
                totals['requests'] += 1
                totals['prompt'] += prompt
                totals['new'] += new
                totals['new_first_turn'] += new if previous_prompt == 0 else 0
                totals[f'miss:{kind}'] += miss
                totals['preempt'] += preempt
                totals['inflation'] += inflation
                totals['metric'] += info['metric']
                totals['work'] += info['work']
                totals['failed_attempts'] += info['attempts'] - info['admissions']
                totals['preempted_requests'] += info['preemptions'] > 0
            elif in_window and prompt:
                totals['unmatched'] += 1
            previous_prompt = max(previous_prompt, prompt)
            if match is not None:
                previous_rid = match['rid']

    metric = totals['metric'] or 1
    print(f"{run.name}: window requests matched={totals['requests']} unmatched={totals['unmatched']} "
          f"prompt={totals['prompt'] / 1e6:.2f}M reconstructed metric-computed={totals['metric'] / 1e6:.2f}M "
          f"({100 * totals['metric'] / (totals['prompt'] + max(0, totals['metric'] - totals['work'])):.1f}% of reconstructed queries)")
    print(f"  actual prefill work W={totals['work'] / 1e6:.2f}M ({100 * totals['work'] / totals['prompt']:.1f}% of prompt)")
    for key in ('new', 'new_first_turn', 'miss:tail', 'miss:large_prev_export_pending', 'miss:large_prev_exported',
                'miss:large', 'miss:hit_or_better', 'preempt', 'inflation'):
        if key in totals:
            print(f"  {key:32s} {totals[key] / 1e6:8.2f}M  {100 * totals[key] / metric:6.1f}% of metric  "
                  f"{100 * totals[key] / totals['prompt']:6.1f}% of prompt")
    print(f"  failed admission attempts={totals['failed_attempts']} preempted requests={totals['preempted_requests']}")
    if args.json:
        Path(args.json).write_text(json.dumps({'totals': totals, 'rows': rows}, indent=1))


if __name__ == '__main__':
    main()
