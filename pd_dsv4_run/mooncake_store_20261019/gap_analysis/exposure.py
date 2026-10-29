import re, datetime as dt, statistics
from collections import defaultdict
from pathlib import Path

TZ = dt.timezone(dt.timedelta(hours=8))
RUNS = {
    'fix60': 'sweep_ringarena_t60_20261020_2221',
    'headsr1': 'sweep_headsr_t60_20261021_1214',
    'headsr2': 'sweep_headsr2_t60_20261021_1403',
    'headsr3': 'sweep_headsr3_t60_20261021_1730',
}
# Extra runs (cwd = /dockerdata/agentx_repro/runs): GAP_RUNS="name=sweep_dir,..."
import os
RUNS.update(dict(x.split('=', 1) for x in os.environ.get('GAP_RUNS', '').split(',') if x))


def line_epoch(line):
    m = re.search(r' (\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) \[', line)
    if m is None:
        return None
    mo, d, h, mi, s = (int(x) for x in m.groups())
    return dt.datetime(2026, mo, d, h, mi, s, tzinfo=TZ).timestamp()


for name, sweep in RUNS.items():
    case = Path(sweep) / 'ukv_store_p128/ukv_store_p128'
    handoff = {}
    committed = {}
    for line in open(case / 'prefill.log', errors='ignore'):
        if 'UKV producer handoff' in line:
            m = re.search(r'req=(chatcmpl-\S+)', line)
            t = line_epoch(line)
            if m and t:
                handoff.setdefault(m.group(1), t)
        elif 'kind=restore' in line and 'status=committed' in line:
            m = re.search(r'request=(chatcmpl-\S+)', line)
            t = line_epoch(line)
            if m and t:
                committed[m.group(1)] = t
    gaps = [
        committed[r] - handoff[r]
        for r in committed
        if r in handoff and committed[r] >= handoff[r]
    ]
    if gaps:
        gaps.sort()
        print(
            f"{name:9s} n={len(gaps):4d}  handoff->restore-commit  "
            f"p10={gaps[len(gaps)//10]:6.0f}s  p50={statistics.median(gaps):6.0f}s  "
            f"p90={gaps[int(.9*len(gaps))]:6.0f}s  max={max(gaps):6.0f}s"
        )
