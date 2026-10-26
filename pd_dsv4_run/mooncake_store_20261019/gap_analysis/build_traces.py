"""Cache the dataset traces every listed case replays: /tmp/gap/traces.pkl.

Usage: python build_traces.py CASE [CASE ...]   (names from common.CASES)
"""
import pickle
import sys
from pathlib import Path

from common import CASES, records, resolve
from traces import load_needed

OUT = Path('/tmp/gap/traces.pkl')

traces = pickle.load(OUT.open('rb')) if OUT.exists() else {}
need = set()
for name in sys.argv[1:]:
    need |= {r['metadata']['source_trace_id'] for r in records(resolve(CASES[name]))}
need -= set(traces)
if need:
    traces.update(load_needed(need))
OUT.parent.mkdir(parents=True, exist_ok=True)
pickle.dump(traces, OUT.open('wb'))
print(f'traces cached: {len(traces)} (+{len(need)})')
