#!/usr/bin/env python3
"""Diagnostics only: summarise diag_dstep output of one run.

Usage: analyze_dstep.py CASE_DIR DSTEP_DIR [DSTEP_DIR ...] [--long-ms 120] [--json OUT]

CASE_DIR is the AgentX case directory (perf_out/aiperf/profile_export_aiperf.json
gives the formal window: start_time + 1800 s). DSTEP_DIRs hold loop_*/rpc_*
files (A host and a copy of B's). Prints:
  * engine-core step period (gap between successive scheduling iterations):
    distribution and, for gaps >= --long-ms, the excess per loop segment
  * main-thread stacks most often sampled in long engine-core iterations
  * per worker: execute_model / sample_tokens call, idle (dequeue), PP wait
    and GPU span; stacks of long calls
  * what each worker was doing during the long engine-core gaps
"""

import argparse
import bisect
import collections
import datetime
import glob
import json
import os
import statistics


def pct(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def summary(values, scale=1e3):
    if not values:
        return {}
    return {'n': len(values), 'mean': round(statistics.fmean(values) * scale, 2),
            'p50': round(pct(values, 0.5) * scale, 2), 'p90': round(pct(values, 0.9) * scale, 2),
            'p99': round(pct(values, 0.99) * scale, 2), 'max': round(max(values) * scale, 2)}


def load(dirs, kind):
    by_file = {}
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, f'{kind}_*.jsonl'))):
            rows = []
            with open(path) as f:
                for line in f:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
            by_file[os.path.basename(path)[len(kind) + 1:-6]] = rows
    return by_file


def window(case_dir):
    path = os.path.join(case_dir, 'perf_out', 'aiperf', 'profile_export_aiperf.json')
    start = json.load(open(path))['start_time']
    t0 = datetime.datetime.fromisoformat(start).replace(
        tzinfo=datetime.timezone(datetime.timedelta(hours=8))).timestamp()
    return t0, t0 + 1800


def trim(stack, keep=7):
    frames = stack.split(';')
    return ' <- '.join(reversed(frames[-keep:]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('case_dir')
    parser.add_argument('dstep_dirs', nargs='+')
    parser.add_argument('--long-ms', type=float, default=120)
    parser.add_argument('--json')
    parser.add_argument('--t0', type=float, help='window start (epoch s), overrides AIPerf')
    parser.add_argument('--t1', type=float)
    args = parser.parse_args()
    long_s = args.long_ms / 1e3
    t0, t1 = (args.t0, args.t1) if args.t0 else window(args.case_dir)
    out = {'window': [t0, t1]}

    loops = load(args.dstep_dirs, 'loop')
    core_key = max(loops, key=lambda k: sum(1 for r in loops[k] if r.get('tok')), default=None)
    rows = [r for r in loops.get(core_key, ()) if t0 <= r['t'] <= t1]
    sched = [r for r in rows if r.get('tok')]
    gaps = []
    for prev, cur in zip(sched, sched[1:]):
        gaps.append((cur['t'] - prev['t'], prev, cur))
    out['engine_core'] = {'file': core_key, 'iterations': len(rows), 'scheduling_iterations': len(sched),
                          'step_period_ms': summary([g for g, _, _ in gaps]),
                          'batch': summary([r['nreq'] for r in sched], 1)}
    median_seg = collections.defaultdict(list)
    for r in rows:
        for label, (sec, _) in r['seg'].items():
            median_seg[label].append(sec)
    seg_mean = {k: round(sum(v) / max(1, len(gaps)) * 1e3, 3) for k, v in median_seg.items()}
    out['engine_core']['seg_ms_per_step'] = dict(sorted(seg_mean.items(), key=lambda kv: -kv[1])[:25])

    times = [r['t'] for r in rows]
    long_gaps = [(g, p, c) for g, p, c in gaps if g >= long_s]
    excess = collections.Counter()
    stacks = collections.Counter()
    late = 0
    for g, prev, cur in long_gaps:
        lo = bisect.bisect_left(times, prev['t'])
        hi = bisect.bisect_left(times, cur['t'])
        for r in rows[lo:hi]:
            late += r.get('late', 0)
            for label, (sec, _) in r['seg'].items():
                excess[label] += sec
            excess['in_queue'] += r.get('in_s', 0.0)
            for n, s in r.get('stacks', ()):
                stacks[trim(s)] += n
    out['engine_core']['long_gaps'] = {
        'count': len(long_gaps), 'share_of_window_ms_per_step': round(
            sum(g - statistics.median([x for x, _, _ in gaps]) for g, _, _ in long_gaps) / max(1, len(gaps)) * 1e3, 2),
        'seg_ms_per_long_gap': {k: round(v / max(1, len(long_gaps)) * 1e3, 1)
                                for k, v in excess.most_common(20)},
        'sampler_late': late,
        'top_stacks': [[n, s] for s, n in stacks.most_common(15)]}

    rpcs = load(args.dstep_dirs, 'rpc')
    workers = {}
    for key, recs in sorted(rpcs.items()):
        recs = [r for r in recs if t0 <= r['t'] <= t1]
        ex = [r for r in recs if r['m'] == 'execute_model' and r.get('tok')]
        if not ex:
            continue
        sm = [r for r in recs if r['m'] == 'sample_tokens']
        other = collections.Counter(r['m'] for r in recs if r['m'] not in ('execute_model', 'sample_tokens'))
        wstacks = collections.Counter()
        for r in recs:
            for n, s in r.get('stacks', ()):
                wstacks[trim(s)] += n
        segs = collections.Counter()
        for r in ex:
            for label, (sec, _) in r['seg'].items():
                segs[label] += sec
        workers[key] = {
            'execute_model_call_ms': summary([r['call_s'] for r in ex]),
            'execute_model_idle_ms': summary([r['idle_s'] for r in ex]),
            'execute_model_gpu_ms': summary([r['gpu_ms'] / 1e3 for r in ex if r.get('gpu_ms') is not None]),
            'pp_wait_ms': summary([r.get('pp_s', 0.0) for r in ex]),
            'sample_call_ms': summary([r['call_s'] for r in sm]),
            'sample_idle_ms': summary([r['idle_s'] for r in sm]),
            'long_calls': sum(1 for r in recs if r['call_s'] >= long_s),
            'long_idle': sum(1 for r in recs if r['idle_s'] >= long_s),
            'other_rpcs': dict(other.most_common(10)),
            'conn_ms_per_step': {k: round(v / len(ex) * 1e3, 3) for k, v in segs.most_common(8)},
            'top_stacks': [[n, s] for s, n in wstacks.most_common(8)]}
        # What was this worker doing during long engine-core gaps?
        spans = sorted((r['t'] - r['idle_s'], r['t'], r['t'] + r['call_s'], r['m']) for r in recs)
        starts = [s[1] for s in spans]
        during = collections.Counter()
        for g, prev, cur in long_gaps:
            a, b = prev['t'], cur['t']
            i = max(0, bisect.bisect_left(starts, a) - 1)
            while i < len(spans) and spans[i][0] < b:
                idle_lo, call_lo, call_hi, m = spans[i]
                during[f'idle_before_{m}'] += max(0.0, min(b, call_lo) - max(a, idle_lo))
                during[f'in_{m}'] += max(0.0, min(b, call_hi) - max(a, call_lo))
                i += 1
        workers[key]['during_long_gaps_ms'] = {k: round(v / max(1, len(long_gaps)) * 1e3, 1)
                                               for k, v in during.most_common(6)}
    out['workers'] = workers
    print(json.dumps(out, indent=1))
    if args.json:
        with open(args.json, 'w') as sink:
            json.dump(out, sink, indent=1)


if __name__ == '__main__':
    main()
