#!/usr/bin/env python3
"""Import one pulled Unified KV 4P4D run (mtp4p4d/pull_4p4d.sh) into data/ukv64/.

Writes summary_<tag>.json (analyze_4p4d.py's summary.json), steptime_<tag>.json
(step_time_12n.py's cells: per-D decode time per token, binned by running) and
meta_<tag>.json (per-stage KV token capacity of P and D from the engine logs).

The pair sampler keeps no generation-token counter, so the step time comes from
D's 10 s engine log lines inside the send window: each line's "Avg generation
throughput" over the interval and its "Running" count at log time; a bin's time
per token is sum(running) / sum(generation rate).

Usage: ukv_import_12n.py RUN_DIR [--out DATA_DIR]
"""

import argparse
import json
import re
import shutil
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from step_time_12n import BINS, _cells

HERE = Path(__file__).resolve().parent
ENGINE_LINE = re.compile(r'\(APIServer pid=\d+\) INFO (\d\d-\d\d \d\d:\d\d:\d\d) \[loggers\.py:\d+\] Engine 000: '
                         r'.*Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs')
CST = timezone(timedelta(hours=8))


def steptime(run: Path, start: float, end: float, interval: float = 10.0) -> dict:
    year = datetime.fromtimestamp(start, CST).year
    pooled = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    per_d = {}
    for case in sorted(run.glob('pair_*/p*/*/')):
        name = case.parents[1].name.removeprefix('pair_')
        acc = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
        for stamp, rate, running in ENGINE_LINE.findall((case / 'decode.log').read_text(errors='ignore')):
            wall = datetime.strptime(f'{year}-{stamp}', '%Y-%m-%d %H:%M:%S').replace(tzinfo=CST).timestamp()
            run_now, tokens = int(running), float(rate) * interval
            if not start <= wall <= end or run_now < 1 or tokens <= 0:
                continue
            for key in BINS:
                if key[0] <= run_now < key[1]:
                    for target in (acc[key], pooled[key]):
                        target[0] += run_now * interval
                        target[1] += tokens
                        target[3] += 1
        per_d[name] = _cells(acc)
    return {'case': run.name, 'per_d': per_d, 'pooled': _cells(pooled)}


def kv_tokens(run: Path) -> dict:
    out = {}
    for role in ('prefill', 'decode'):
        sizes = [int(m.replace(',', '')) for log in run.glob(f'pair_*/p*/*/{role}.log')
                 for m in re.findall(r'GPU KV cache size: ([\d,]+) tokens', log.read_text(errors='ignore'))]
        out[role] = min(sizes) if sizes else None
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--out', default=str(HERE.parent / 'data' / 'ukv64'))
    args = parser.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((run / 'summary.json').read_text())
    tag = summary['tag']
    shutil.copyfile(run / 'summary.json', out / f'summary_{tag}.json')
    window = summary['window']
    (out / f'steptime_{tag}.json').write_text(
        json.dumps([steptime(run, window['start'], window['sent_end'])], indent=2))
    (out / f'meta_{tag}.json').write_text(json.dumps({'kv_tokens': kv_tokens(run)}, indent=2))
    print('wrote', sorted(p.name for p in out.glob(f'*_{tag}.json')))


if __name__ == '__main__':
    main()
