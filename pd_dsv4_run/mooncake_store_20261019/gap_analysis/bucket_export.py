import re, datetime as dt, statistics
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


def profiling_window(case):
    txt = (case / 'client.log').read_text(errors='ignore')
    m = re.search(
        r'PhaseRecordsStats\(phase=CreditPhase\.PROFILING.*?start_ns=(\d+), sent_end_ns=(\d+)',
        txt,
    )
    return int(m.group(1)) / 1e9, int(m.group(2)) / 1e9


def line_epoch(line):
    m = re.search(r' (\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) \[', line)
    if m is None:
        return None
    mo, d, h, mi, s = (int(x) for x in m.groups())
    return dt.datetime(2026, mo, d, h, mi, s, tzinfo=TZ).timestamp()


print(f"{'run':9s} {'bucket':>12s} {'queued':>7s} {'skipped':>8s} {'ok%':>5s} {'pinned':>7s} {'dropped':>8s}")
for name, sweep in RUNS.items():
    case = Path(sweep) / 'ukv_store_p128/ukv_store_p128'
    start, end = profiling_window(case)
    # Per original request: exported if any (handoff or full) export queued,
    # bucketed by its first export event; a finalize skipped as
    # covered_at_handoff is no event.
    first = {}
    exports = {}
    for line in open(case / 'prefill.log', errors='ignore'):
        t = line_epoch(line)
        if t is None:
            continue
        m = re.search(r'export (queued|skipped): request=(chatcmpl\S+)', line)
        if m is None or 'reason=covered_at_handoff' in line:
            continue
        first.setdefault(m.group(2), t)
        if m.group(1) == 'queued' and m.group(2) not in exports:
            pinned = re.search(r'pinned_blocks=(\d+)', line)
            dropped = re.search(r'dropped_tails=(\d+)', line)
            exports[m.group(2)] = (
                int(pinned.group(1)), int(dropped.group(1)) if dropped else None
            )
    queued = [(first[r], *exports[r]) for r in exports]
    skipped = [t for r, t in first.items() if r not in exports]
    for a, b in ((0, 600), (600, 1200), (1200, 1800)):
        qb = [x for x in queued if start + a <= x[0] < start + b]
        sb = [x for x in skipped if start + a <= x < start + b]
        total = len(qb) + len(sb)
        drops = [x[2] for x in qb if x[2] is not None]
        pins = [x[1] for x in qb] or [0]
        print(
            f"{name:9s} {a:5d}-{b:<6d} {len(qb):7d} {len(sb):8d} "
            f"{(100 * len(qb) / total) if total else 0:4.0f}% "
            f"{statistics.mean(pins):7.0f} {(statistics.mean(drops) if drops else -1):8.0f}"
        )
    print()
