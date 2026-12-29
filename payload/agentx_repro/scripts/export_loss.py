#!/usr/bin/env python3
"""Split a Unified KV store case's prefill demand by export outcome.

Usage: python3 export_loss.py CASE_DIR

Each P request is matched to its AIPerf record by prompt length (the restore
log's ``tokens=`` equals the server-side ``usage_prompt_tokens``). Within a
conversation, request ``i`` can reuse at most the longest prefix an earlier
request of the same conversation exported (or, with every export succeeding,
the previous prompt). The script reports, for profiling-phase requests:

- new tokens: prompt beyond the previous turn's prompt (no prefix cache helps);
- export loss: previous prompt minus the longest exported prefix, i.e. tokens
  recomputed only because an earlier turn's prefix never reached the store.
"""

import datetime as dt
import glob
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

TZ = dt.timezone(dt.timedelta(hours=8))
LINE = re.compile(r' (\d\d)-(\d\d) (\d\d:\d\d:\d\d) \[')


def _epoch(line: str, year: int) -> float | None:
    match = LINE.search(line)
    if match is None:
        return None
    month, day, clock = match.groups()
    hour, minute, second = map(int, clock.split(':'))
    return dt.datetime(year, int(month), int(day), hour, minute, second, tzinfo=TZ).timestamp()


def parse_prefill(path: Path, year: int) -> dict[str, dict]:
    requests: dict[str, dict] = defaultdict(dict)
    for line in path.open(errors='ignore'):
        if 'kind=restore request=' in line:
            m = re.search(r'kind=restore request=(\S+) status=(\w+) tokens=(\d+)', line)
            if m and m.group(2) in ('committed', 'rejected'):
                info = requests[m.group(1)]
                info['restore'] = m.group(2)
                info['tokens'] = int(m.group(3))
                info['restore_wall'] = _epoch(line, year)
        elif 'Mooncake export queued: request=' in line:
            # An original is exported by a handoff or a full (finalize)
            # export; logs without phase= predate handoff exports (= full).
            m = re.search(r'request=(\S+) export=\S+ tokens=(\d+)', line)
            if m and not m.group(1).startswith('ukv-export:'):
                phase = re.search(r' phase=(\w+)', line)
                info = requests[m.group(1)]
                info['exported'] = max(info.get('exported', 0), int(m.group(2)))
                info.setdefault('export_phase', phase.group(1) if phase else 'full')
        elif 'Mooncake export skipped: request=' in line:
            m = re.search(r'request=(\S+) tokens=\d+ reason=(\S+)', line)
            if m and m.group(2) != 'covered_at_handoff':
                requests[m.group(1)]['skipped'] = m.group(2)
    return requests


def decompose(case: Path) -> tuple[Counter, int, int, int]:
    """Return (totals, records, matched, conversations) for one case."""
    profile = glob.glob(str(case / 'perf_out' / '**' / 'profile_export.jsonl'), recursive=True)[0]
    records = [json.loads(line) for line in open(profile) if line.strip()]
    year = dt.datetime.fromtimestamp(records[0]['metadata']['request_start_ns'] / 1e9, TZ).year
    prefill = parse_prefill(case / 'prefill.log', year)

    by_tokens: dict[int, list[tuple[str, dict]]] = defaultdict(list)
    for request_id, info in prefill.items():
        if 'tokens' in info:
            by_tokens[info['tokens']].append((request_id, info))

    matched = 0
    rows = []
    for record in records:
        prompt = (record['metrics'].get('usage_prompt_tokens') or {}).get('value')
        start = record['metadata']['request_start_ns'] / 1e9
        outcome = None
        candidates = by_tokens.get(int(prompt)) if prompt else None
        if candidates:
            # The restore commits after the request finishes; take the earliest
            # unclaimed one that is not before the request started.
            candidates.sort(key=lambda item: item[1].get('restore_wall') or 0)
            for index, (request_id, info) in enumerate(candidates):
                if (info.get('restore_wall') or 0) >= start - 5:
                    outcome = info
                    candidates.pop(index)
                    matched += 1
                    break
        rows.append(
            {
                'conversation': record['metadata']['conversation_id'],
                'turn': record['metadata'].get('turn_index', 0),
                'phase': record['metadata'].get('benchmark_phase'),
                'start': start,
                'prompt': int(prompt) if prompt else None,
                'outcome': outcome,
            }
        )

    conversations: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        conversations[row['conversation']].append(row)

    totals = Counter()
    for turns in conversations.values():
        turns.sort(key=lambda row: (row['turn'], row['start']))
        best_export = 0
        previous_prompt = 0
        for row in turns:
            prompt = row['prompt'] or 0
            if row['phase'] == 'profiling' and prompt:
                reusable = min(previous_prompt, prompt)
                available = min(best_export, reusable)
                totals['requests'] += 1
                totals['prompt'] += prompt
                totals['new'] += prompt - reusable
                totals['export_loss'] += reusable - available
                totals['first_turn_requests'] += previous_prompt == 0
            outcome = row['outcome'] or {}
            if outcome.get('exported'):
                best_export = max(best_export, outcome['exported'])
            if row['phase'] == 'profiling' or row['outcome'] is not None:
                totals[f"outcome:{outcome.get('restore', 'unmatched')}:" + (
                    f"exported_{outcome['export_phase']}"
                    if outcome.get('exported')
                    else outcome.get('skipped', 'none')
                )] += 1
            previous_prompt = max(previous_prompt, prompt)
    return totals, len(records), matched, len(conversations)


def main() -> None:
    totals, num_records, matched, num_conversations = decompose(Path(sys.argv[1]))
    print(f'records={num_records} matched_to_P={matched} conversations={num_conversations}')
    print(
        f"profiling requests={totals['requests']} (first turn of a conversation: "
        f"{totals['first_turn_requests']}) prompt={totals['prompt'] / 1e6:.2f}M"
    )
    print(f"  new beyond previous turn: {totals['new'] / 1e6:.2f}M ({totals['new'] / totals['prompt']:.1%})")
    print(
        f"  lost to missing exports: {totals['export_loss'] / 1e6:.2f}M "
        f"({totals['export_loss'] / totals['prompt']:.1%})"
    )
    for key, value in sorted(totals.items()):
        if key.startswith('outcome:'):
            print(f'  {key[8:]}: {value}')


if __name__ == '__main__':
    main()
