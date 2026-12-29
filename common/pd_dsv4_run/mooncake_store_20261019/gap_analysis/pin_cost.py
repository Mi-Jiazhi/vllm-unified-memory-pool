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


print(f"{'run':9s} {'bucket':>12s} {'exports':>8s} {'inflight_pk':>12s} {'block-seconds':>14s} {'P_KV_mean':>10s}")
for name, sweep in RUNS.items():
    case = Path(sweep) / 'ukv_store_p128/ukv_store_p128'
    start, end = profiling_window(case)
    spans = {}   # export_id -> [queued_t, pinned, done_t]
    order = []
    for line in open(case / 'prefill.log', errors='ignore'):
        t = line_epoch(line)
        if t is None:
            continue
        m = re.search(r'export queued: request=chatS?cmpl|export queued: request=chatcmpl', line)
        if 'export queued' in line:
            mid = re.search(r'export=(ukv-export:\S+) tokens=', line)
            pinned = re.search(r'pinned_blocks=(\d+)', line)
            if mid and pinned:
                spans[mid.group(1)] = [t, int(pinned.group(1)), None]
                order.append(mid.group(1))
        elif 'export done' in line:
            mid = re.search(r'export=(ukv-export:\S+) tokens=', line)
            if mid and mid.group(1) in spans:
                spans[mid.group(1)][2] = t

    # P KV usage 1Hz
    kv = []
    for line in open(case / 'metrics.jsonl'):
        import json
        r = json.loads(line)
        p = r['prefill']
        if not p:
            continue
        vals = [v for k, v in p.items() if k.startswith('vllm:kv_cache_usage_perc')]
        if vals:
            kv.append((r['wall'], vals[0]))

    for a, b in ((0, 600), (600, 1200), (1200, 1800)):
        lo, hi = start + a, start + b
        # exports overlapping this bucket
        bs = 0.0
        live = []
        for eid in order:
            t0, pinned, t1 = spans[eid]
            if t1 is None:
                t1 = t0 + 6.0
            ov = max(0.0, min(t1, hi) - max(t0, lo))
            if ov <= 0:
                continue
            bs += pinned * ov
            live.append((t0, t1, pinned))
        # concurrent pinned blocks sampled each 5s
        samples = []
        t = lo
        while t < hi:
            n = sum(p for t0, t1, p in live if t0 <= t <= t1)
            samples.append(n)
            t += 5
        kk = [v for w, v in kv if lo <= w < hi]
        print(
            f"{name:9s} {a:5d}-{b:<6d} {len(live):8d} "
            f"{(statistics.mean(samples) if samples else 0):12.0f} "
            f"{bs / 1e3:13.0f}k "
            f"{(100 * statistics.mean(kk) if kk else 0):9.1f}%"
        )
    print()
