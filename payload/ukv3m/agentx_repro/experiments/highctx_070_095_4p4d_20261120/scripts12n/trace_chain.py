#!/usr/bin/env python3
"""Line up the store-load trace chain (VLLM_STORE_LOAD_TRACE=1) of the stuck requests.

Usage: trace_chain.py PREFILL_LOG [REQ_ID ...]
Without request ids, takes the stuck ones from the last sched_remote_kvs dump.
Per request: sched_wait_remote, alloc, meta_load, enqueue / done / report per
rank, agg_done, sched_recv_done (time and count).
"""

import collections
import re
import sys

STAMP = re.compile(r'(\d{2}-\d{2} \d{2}:\d{2}:\d{2})')
EVENTS = ('sched_wait_remote', 'alloc', 'alloc_without_spec', 'meta_load', 'enqueue', 'done',
          'report', 'agg_done', 'sched_recv_done')


def main() -> None:
    path = sys.argv[1]
    lines = open(path, errors='ignore').read().splitlines()
    wanted = set(sys.argv[2:])
    if not wanted:
        dumps = [i for i, line in enumerate(lines) if 'store-trace sched_remote_kvs' in line]
        if not dumps:
            raise SystemExit('no sched_remote_kvs dump')
        start = dumps[-1]
        print(lines[start][:300])
        for line in lines[start + 1:]:
            match = re.match(r'\s+(\S+) age=', line)
            if not match:
                break
            wanted.add(match.group(1))
            print('  ', line.strip()[:300])
    chain = {req: collections.defaultdict(list) for req in wanted}
    for line in lines:
        if 'store-trace' not in line:
            continue
        event = re.search(r'store-trace (\w+)', line).group(1)
        stamp = STAMP.search(line)
        stamp = stamp.group(1) if stamp else '?'
        rank = re.search(r'rank=(\d+)', line)
        for req in wanted:
            if req in line:
                chain[req][event].append((stamp, rank.group(1) if rank else ''))
    for req in sorted(wanted):
        print(f'== {req}')
        for event in EVENTS:
            hits = chain[req].get(event, [])
            if not hits:
                print(f'   {event:18s} -')
                continue
            ranks = sorted({r for _, r in hits if r}, key=int)
            print(f'   {event:18s} n={len(hits)} first={hits[0][0]} last={hits[-1][0]}'
                  + (f' ranks={ranks}' if ranks else ''))


if __name__ == '__main__':
    main()
