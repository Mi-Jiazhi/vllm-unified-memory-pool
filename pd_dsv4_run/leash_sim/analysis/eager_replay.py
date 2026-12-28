#!/usr/bin/env python3
"""Census replay: P's own demand if out-of-window chunk workspace were reclaimed
as soon as a chunk completes (instead of at the request's next allocation).

The in-flight workspace is bounded by the measured rate at full pipelines
(blocks per token over the last two scheduled steps, single running request).
"""

import bisect
import glob
import json
import re
import statistics as st
from pathlib import Path

DATA = Path('/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/agentx_3modes_20261031/data_staged_kv/census_after')
T = 80239
RATE = 14876 / 16384
STAGE = ('loading', 'loaded_unpromoted', 'loaded_waiting')


def q(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))]


def main():
    text = (DATA / 'profiling_window.txt').read_text()
    lo = int(re.search(r'start_ns=(\d+)', text).group(1)) / 1e9
    hi = int(re.search(r'sent_end_ns=(\d+)', text).group(1)) / 1e9
    census = sorted((json.loads(line) for f in glob.glob(str(DATA / 'hostA_stage0/census_*.jsonl'))
                     for line in open(f) if line.strip()), key=lambda r: r['t'])
    census = [c for c in census if lo <= c['t'] < hi]
    steps = sorted((json.loads(line) for f in glob.glob(str(DATA / 'hostA_stage0/step_*.jsonl'))
                    for line in open(f) if line.strip()), key=lambda r: r['t'])
    ts = [s['t'] for s in steps]
    cur = {'own': [], 'run': []}
    new = {'own': [], 'run': []}
    for c in census:
        blocks, n, tok = c['cats']['running']
        i = bisect.bisect_right(ts, c['t'])
        inflight = sum(s['tok'] for s in steps[max(0, i - 2):i])
        lr = tok * 5 / 256
        ws_new = min(blocks - lr, RATE * inflight) if n else blocks - lr
        held = sum(c['cats'][x][0] for x in STAGE) + c['cats']['finished_handoff'][0]
        for d, b in ((cur, blocks), (new, lr + ws_new)):
            d['run'].append(100 * b / T)
            d['own'].append(100 * (b + held) / T)
    for key, label in (('own', 'own demand total'), ('run', 'running')):
        for name, d in (('current', cur), ('eager', new)):
            v = d[key]
            print(f'{label:18s} {name:8s} mean {st.mean(v):5.1f} p50 {q(v, .5):5.1f} p90 {q(v, .9):5.1f} '
                  f'p99 {q(v, .99):5.1f} max {max(v):5.1f}')


if __name__ == '__main__':
    main()
