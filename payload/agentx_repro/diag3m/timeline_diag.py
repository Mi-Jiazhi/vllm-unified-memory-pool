#!/usr/bin/env python3
"""Split the store-load phase of P requests into segments (diag3m/hooks2).

Usage: timeline_diag.py DIAG_DIR [DIAG_DIR_B] [--window START END]
DIAG_DIR holds sched_*.jsonl (EngineCore on A) and load_*.jsonl (A's workers);
DIAG_DIR_B the load_*.jsonl of B's workers. Times are wall-clock seconds.

Per request with a store hit (external tokens > 0 at its first admission):
  a admit -> enq          until get_finished hands the load to the receive threads
  b enq -> start          wait in the receive thread queue (slowest worker)
  c start -> end          the receive thread's _handle_request (slowest worker),
                          of which get = inside batch_get_into_multi_buffers
  d end -> reported       until get_finished returns it (slowest worker)
  e reported -> learned   last worker report -> scheduler sees finished_recving
  f learned -> promoted   scheduler moves it out of WAITING_FOR_REMOTE_KVS
  g promoted -> work      first prefill tokens scheduled after the load
  h work -> done          prefill compute until the prompt is complete
"""

import argparse
import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path


def _jsonl(paths):
    for path in paths:
        for line in open(path):
            if line.strip():
                yield json.loads(line)


def _q(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))] if values else float('nan')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('dirs', nargs='+')
    parser.add_argument('--window', nargs=2, type=float)
    args = parser.parse_args()
    sched, loads = {}, defaultdict(list)
    for d in args.dirs:
        for record in _jsonl(glob.glob(str(Path(d) / 'sched_*.jsonl'))):
            sched[record['rid']] = record
        for record in _jsonl(glob.glob(str(Path(d) / 'load_*.jsonl'))):
            loads[record['rid']].append(record)

    seg = defaultdict(list)
    worker_counts = defaultdict(int)
    get_share = []
    per_worker_handle = []
    for rid, s in sched.items():
        admits = s.get('admits') or []
        if not admits or admits[0][1] <= 0 or 'done' not in s:
            continue
        admit = admits[0][0]
        if args.window and not (args.window[0] <= admit < args.window[1]):
            continue
        ls = [l for l in loads.get(rid, []) if 'start' in l and 'end' in l]
        worker_counts[len(ls)] += 1
        if not ls:
            continue
        enq = min(l.get('enq', l['start']) for l in ls)
        start = max(l['start'] for l in ls)
        end = max(l['end'] for l in ls)
        reported = max(l.get('reported', l['end']) for l in ls)
        learned = s.get('learned')
        promoted = s.get('promoted')
        work = s.get('first_work')
        done = s['done']
        seg['a admit->enq'].append(enq - admit)
        seg['b enq->start (slowest worker)'].append(max(l['start'] - l.get('enq', l['start']) for l in ls))
        seg['c handle (slowest worker)'].append(max(l['end'] - l['start'] for l in ls))
        seg['c.get batch_get (slowest worker)'].append(max(l['get_s'] for l in ls))
        seg['d end->reported (slowest)'].append(max(l.get('reported', l['end']) - l['end'] for l in ls))
        if learned:
            seg['e reported->learned'].append(learned - reported)
        if learned and promoted:
            seg['f learned->promoted'].append(promoted - learned)
        if promoted and work:
            seg['g promoted->first work'].append(work - promoted)
        if work:
            seg['h first work->done'].append(done - work)
        seg['TOTAL admit->done'].append(done - admit)
        seg['  load phase admit->learned'].append((learned or reported) - admit)
        for l in ls:
            per_worker_handle.append((l['end'] - l['start'], l['get_s'], l['keys'], l['bytes'], l.get('get_calls', 0)))
            if l['end'] > l['start']:
                get_share.append(l['get_s'] / (l['end'] - l['start']))

    print(f'store-hit requests: {len(seg["TOTAL admit->done"])}; loads per request (workers): {dict(worker_counts)}')
    print(f'{"segment":36s} {"mean":>8s} {"p50":>8s} {"p90":>8s} {"max":>8s}  (seconds)')
    for name, values in seg.items():
        print(f'{name:36s} {statistics.mean(values):8.2f} {_q(values, .5):8.2f} {_q(values, .9):8.2f} {max(values):8.2f}')
    if per_worker_handle:
        handle = [h[0] for h in per_worker_handle]
        get = [h[1] for h in per_worker_handle]
        keys = [h[2] for h in per_worker_handle]
        nbytes = [h[3] for h in per_worker_handle]
        calls = [h[4] for h in per_worker_handle]
        print(f'per worker-load: handle mean {statistics.mean(handle):.2f}s, batch_get mean {statistics.mean(get):.2f}s '
              f'(share {statistics.mean(get_share):.0%}), keys mean {statistics.mean(keys):.0f}, '
              f'calls mean {statistics.mean(calls):.0f}, MB mean {statistics.mean(nbytes) / 1e6:.0f}, '
              f'non-get us/key {1e6 * (statistics.mean(handle) - statistics.mean(get)) / max(1, statistics.mean(keys)):.1f}')


if __name__ == '__main__':
    main()
