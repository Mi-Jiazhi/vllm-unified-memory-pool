#!/usr/bin/env python3
"""Summarize the P block census (diag_census hook) over the AIPerf send window.

Usage: census_report.py RUN_DIR
RUN_DIR holds diag/census_*.jsonl and p64/<case>/ with the AIPerf logs.
"""
import glob
import json
import re
import statistics
import sys
from pathlib import Path

ORDER = ('running', 'loading', 'loaded_unpromoted', 'loaded_waiting', 'finished_handoff',
         'finished_c4a', 'synthetic', 'other')

run = Path(sys.argv[1])
case = Path(glob.glob(str(run / 'p*' / '*' / 'status.json'))[0]).parent
logs = '\n'.join(Path(p).read_text(errors='ignore') for p in [case / 'client.log'] +
                 glob.glob(str(case / 'perf_out' / '**' / 'aiperf.log'), recursive=True))
m = re.search(r'PhaseRecordsStats\(phase=CreditPhase\.PROFILING.*?start_ns=(\d+), sent_end_ns=(\d+)', logs)
lo, hi = int(m.group(1)) / 1e9, int(m.group(2)) / 1e9
rows = []
for path in glob.glob(str(run / 'diag' / 'census_*.jsonl')):
    rows += [json.loads(line) for line in open(path) if line.strip()]
rows = sorted((r for r in rows if lo <= r['t'] < hi), key=lambda r: r['t'])
errors = []
for path in glob.glob(str(run / 'diag' / 'census_error_*.jsonl')):
    errors += [json.loads(line) for line in open(path) if line.strip()]
print(f'window {hi - lo:.0f}s samples {len(rows)} census errors {len(errors)}'
      f' cost mean {statistics.mean(r["cost_ms"] for r in rows):.0f}ms')
total = rows[0]['total']


def pct(values):
    values = sorted(values)
    return (100 * statistics.mean(values) / total, 100 * values[len(values) // 2] / total,
            100 * values[int(0.9 * len(values))] / total)


print(f'pool blocks {total}  usage(metric) mean {100 * statistics.mean(r["usage"] for r in rows):.1f}%')
print(f'{"holder":20s} {"mean%":>7s} {"p50%":>7s} {"p90%":>7s} {"reqs":>6s} {"prompt K":>9s}')
for name in ORDER:
    blocks = [r['cats'][name][0] for r in rows]
    reqs = statistics.mean(r['cats'][name][1] for r in rows)
    tokens = statistics.mean(r['cats'][name][2] for r in rows) / max(reqs, 1e-9) / 1e3 if reqs else 0
    print(f'{name:20s} {pct(blocks)[0]:7.1f} {pct(blocks)[1]:7.1f} {pct(blocks)[2]:7.1f} {reqs:6.1f} {tokens:9.1f}')
for key in ('pinned', 'free_cached'):
    print(f'{key:20s} {pct([r[key] for r in rows])[0]:7.1f} {pct([r[key] for r in rows])[1]:7.1f} {pct([r[key] for r in rows])[2]:7.1f}')
clean = [r['free'] - r['free_cached'] for r in rows]
print(f'{"free_clean":20s} {pct(clean)[0]:7.1f} {pct(clean)[1]:7.1f} {pct(clean)[2]:7.1f}')
q = {k: statistics.mean(r['q'][k] for r in rows) for k in rows[0]['q']}
print('queues', {k: round(v, 1) for k, v in q.items()})
