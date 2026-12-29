#!/usr/bin/env python3
"""Diagnostics only: condense diag_dstep runs into the JSON used by the Q2 report.

Usage: report_data_q2.py OUT.json NAME=RUN_DIR:T0:T1[:X0:X1] ...
RUN_DIR holds a/ (A-host dstep), b/ (B-host dstep) and
case/perf_out/aiperf/profile_export_aiperf.json. T0/T1 bound the window (epoch s);
X0/X1 optionally exclude an interval (D torch-profiler capture and export).
"""

import bisect
import collections
import glob
import json
import math
import os
import statistics
import sys

LONG_S = 0.12
QUANTILES = (0.5, 0.75, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999)


def rows_of(path, t0, t1, x0, x1):
    out = []
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if t0 <= r['t'] <= t1 and not (x0 <= r['t'] <= x1):
                out.append(r)
    return out


def core_file(d):
    best, count = None, -1
    for p in glob.glob(os.path.join(d, 'loop_*.jsonl')):
        n = sum(1 for line in open(p) if '"tok"' in line)
        if n > count:
            best, count = p, n
    return best


def classify(seg):
    if seg.get('sched._update_from_kv_xfer_finished', 0) > 0.05:
        return 'free'
    if seg.get('sched', 0) > 0.05:
        return 'schedule'
    if seg.get('wait', 0) > 0.05:
        return 'worker'
    return 'other'


def frames(stack):
    return stack.split(';')


def bucket_schedule(stack):
    fr = frames(stack)
    inner = fr[-1]
    if '_audit_fork_safety' in stack:
        return 'filelock 审计钩子'
    for f in reversed(fr):
        if 'residency.py' in f or f.startswith('<string>:__init__') or '_residency_key' in f:
            return 'residency 逐页记录创建'
        if 'allocate_external_computed_blocks:144' in f:
            return '逐页 page_frequency / last_access 初始化'
        if 'static_transfer.py' in f:
            return 'static warm 传输计划'
        if 'vllm/' in f:
            break
    if inner.startswith(('poll.py', 'socket.py')) or 'sched_yield' in inner:
        return '轮询 / I/O'
    return '其他'


def bucket_free(stack):
    fr = frames(stack)
    if '_audit_fork_safety' in stack:
        return 'filelock 审计钩子（id() 调用）'
    for f in reversed(fr):
        if 'pop_blocks_for_free:210' in f and any(f.endswith(f':{n}') for n in (2103, 2104, 2105, 2106)):
            return 'page_frequency 全量扫描'
        if 'discard_request' in f:
            return 'discard_request 全量扫描'
        if 'residency.py' in f or f.startswith('<string>:__init__'):
            return 'residency 逐页状态迁移'
        if 'block_pool.py:free_blocks' in f:
            return 'block_pool.free_blocks 逐块归还'
        if 'pop_blocks_for_free' in f:
            return 'pop_blocks_for_free 其他逐页循环'
        if 'vllm/' in f:
            break
    inner = fr[-1]
    if inner.startswith(('poll.py', 'socket.py')) or 'sched_yield' in inner:
        return '轮询 / I/O'
    return '其他'


def worker_tag(stacks):
    if not stacks:
        return '无采样'
    top = max(stacks, key=lambda x: x[0])[1]
    for key, lab in (('retire', '等 staging 分区退役'), ('_read_static_warm_blocks', 'NIXL 同步 warm 读'),
                     ('recv_object', '等上一级 PP 输出'), ('irecv', '等上一级 PP 输出'),
                     ('broadcast', 'PP 广播'), ('export_chrome', 'profiler 导出'),
                     ('prepare_unified_kv_archives', 'archive 准备'), ('get_finished', 'connector.get_finished')):
        if key in top:
            return lab
    return top.split(';')[-1].rsplit(':', 1)[0][-60:]


def analyze(name, run_dir, t0, t1, x0, x1):
    core = core_file(os.path.join(run_dir, 'a'))
    rows = rows_of(core, t0, t1, x0, x1)
    sched = [r for r in rows if r.get('tok')]
    times = [r['t'] for r in rows]
    gaps = []
    for a, b in zip(sched, sched[1:]):
        if a['t'] < x0 <= b['t']:
            continue
        lo, hi = bisect.bisect_left(times, a['t']), bisect.bisect_left(times, b['t'])
        seg = collections.Counter()
        for r in rows[lo:hi]:
            for k, (v, _) in r['seg'].items():
                seg[k] += v
        g = b['t'] - a['t']
        gaps.append({'t': a['t'], 'g': g, 'nreq': a.get('nreq', 0), 'seg': seg,
                     'cls': classify(seg) if g >= LONG_S else 'normal'})
    values = sorted(x['g'] for x in gaps)
    med = statistics.median(values)
    n = len(gaps)
    out = {'name': name, 'window': [t0, t1], 'excluded': [x0, x1] if x1 > x0 else None,
           'steps': n, 'median_ms': round(med * 1e3, 2), 'mean_ms': round(statistics.fmean(values) * 1e3, 2),
           'quantiles_ms': {str(q): round(values[min(n - 1, int(q * n))] * 1e3, 1) for q in QUANTILES},
           'max_ms': round(values[-1] * 1e3, 1),
           'batch_mean': round(statistics.fmean(x['nreq'] for x in gaps), 2)}
    # Histogram on log-spaced bins: share of steps and of wall time.
    edges = [0.02 * (10 ** (i / 10)) for i in range(0, 31)]  # 20 ms .. 20 s
    cnt = [0] * (len(edges) - 1)
    tim = [0.0] * (len(edges) - 1)
    for v in values:
        i = min(len(cnt) - 1, max(0, int(math.log10(max(v, 0.02) / 0.02) * 10)))
        cnt[i] += 1
        tim[i] += v
    total = sum(values)
    out['hist'] = {'edges_ms': [round(e * 1e3, 1) for e in edges], 'steps': [c / n for c in cnt],
                   'time': [t / total for t in tim]}
    # Long-step classes.
    cls = collections.defaultdict(lambda: [0, 0.0])
    for x in gaps:
        if x['cls'] != 'normal':
            cls[x['cls']][0] += 1
            cls[x['cls']][1] += x['g'] - med
    out['long'] = {k: {'count': v[0], 'excess_ms_per_step': round(v[1] / n * 1e3, 2)} for k, v in cls.items()}
    out['long_total'] = {'count': sum(v[0] for v in cls.values()),
                         'excess_ms_per_step': round(sum(v[1] for v in cls.values()) / n * 1e3, 2),
                         'share_steps': round(sum(v[0] for v in cls.values()) / n, 4)}
    # Per-minute timeline.
    tl = collections.defaultdict(lambda: {'n': 0, 'sum': 0.0, 'batch': 0.0, 'ex': collections.Counter()})
    for x in gaps:
        m = int((x['t'] - t0) // 60)
        b = tl[m]
        b['n'] += 1
        b['sum'] += x['g']
        b['batch'] += x['nreq']
        if x['cls'] != 'normal':
            b['ex'][x['cls']] += x['g'] - med
    out['timeline'] = [{'min': m, 'steps': b['n'], 'mean_ms': round(b['sum'] / b['n'] * 1e3, 1),
                        'batch': round(b['batch'] / b['n'], 1),
                        'excess': {k: round(v / b['n'] * 1e3, 2) for k, v in b['ex'].items()}}
                       for m, b in sorted(tl.items())]
    # Segment means per step.
    seg = collections.Counter()
    for r in rows:
        for k, (v, _) in r['seg'].items():
            seg[k] += v
    keep = ('wait', 'sched', 'update', 'sched._update_from_kv_xfer_finished', 'sched._free_request',
            'conn.build_connector_meta', 'rpc.execute_model', 'conn.update_state_after_alloc',
            'conn.request_finished_all_groups', 'flush', 'aborts', 'post')
    out['seg_ms_per_step'] = {k: round(seg[k] / n * 1e3, 3) for k in keep}
    # Slow schedule / free iterations and their stacks.
    for label, key, fn in (('schedule', 'sched', bucket_schedule),
                           ('free', 'sched._update_from_kv_xfer_finished', bucket_free)):
        durs, buckets, tot = [], collections.Counter(), 0
        for r in rows:
            v = r['seg'].get(key, [0])[0]
            if v <= 0.05:
                continue
            durs.append(v)
            for c, s in r.get('stacks', ()):
                buckets[fn(s)] += c
                tot += c
        durs.sort()
        out[f'slow_{label}'] = {
            'count': len(durs),
            'p50_ms': round(durs[len(durs) // 2] * 1e3) if durs else None,
            'p90_ms': round(durs[int(len(durs) * 0.9)] * 1e3) if durs else None,
            'max_ms': round(durs[-1] * 1e3) if durs else None,
            'stack_share': {k: round(v / tot, 4) for k, v in buckets.most_common()} if tot else {}}
    # Worker side during "worker" long steps.
    w0 = rows_of(sorted(glob.glob(os.path.join(run_dir, 'a', 'rpc_*.jsonl')))[0], t0, t1, x0, x1)
    w1 = rows_of(sorted(glob.glob(os.path.join(run_dir, 'b', 'rpc_*.jsonl')))[0], t0, t1, x0, x1)
    s0 = [r['t'] for r in w0]
    s1 = [r['t'] for r in w1]

    def longest(ws, starts, a, b):
        i = max(0, bisect.bisect_left(starts, a - 60) - 1)
        best = None
        while i < len(ws) and ws[i]['t'] <= b:
            r = ws[i]
            if r['t'] + r['call_s'] >= a and (best is None or r['call_s'] > best['call_s']):
                best = r
            i += 1
        return best

    pairs = collections.defaultdict(lambda: [0, 0.0])
    for x in gaps:
        if x['cls'] != 'worker':
            continue
        a, b = x['t'], x['t'] + x['g']
        l0, l1 = longest(w0, s0, a, b), longest(w1, s1, a, b)
        k0 = worker_tag(l0.get('stacks')) if l0 and l0['call_s'] > 0.1 else '第 0 级无长调用'
        k1 = worker_tag(l1.get('stacks')) if l1 and l1['call_s'] > 0.1 else '第 1 级无长调用'
        pairs[(k0, k1)][0] += 1
        pairs[(k0, k1)][1] += x['g'] - med
    out['worker_pairs'] = [{'pp0': k[0], 'pp1': k[1], 'count': v[0], 'excess_ms_per_step': round(v[1] / n * 1e3, 2)}
                           for k, v in sorted(pairs.items(), key=lambda kv: -kv[1][1])[:10]]
    # Worker per-call stats (pp0 rank 0, pp1 rank 0).
    out['workers'] = {}
    for label, ws in (('pp0', w0), ('pp1', w1)):
        ex = [r for r in ws if r['m'] == 'execute_model' and r.get('tok')]
        calls = sorted(r['call_s'] for r in ex)
        idles = sorted(r['idle_s'] for r in ex)
        out['workers'][label] = {
            'calls': len(ex), 'call_p50_ms': round(calls[len(calls) // 2] * 1e3, 1),
            'call_p99_ms': round(calls[int(len(calls) * 0.99)] * 1e3, 1),
            'idle_p99_ms': round(idles[int(len(idles) * 0.99)] * 1e3, 1),
            'long_calls': sum(1 for v in calls if v >= LONG_S)}
    top = sorted(gaps, key=lambda x: -x['g'])[:12]
    out['top_gaps'] = [{'t': x['t'], 'ms': round(x['g'] * 1e3), 'cls': x['cls'], 'batch': x['nreq'],
                        'seg': {k: round(v * 1e3) for k, v in x['seg'].most_common(3)}} for x in top]
    # AIPerf.
    p = os.path.join(run_dir, 'case', 'perf_out', 'aiperf', 'profile_export_aiperf.json')
    if os.path.exists(p):
        d = json.load(open(p))
        out['aiperf'] = {'tok_s': round(d['output_token_throughput']['avg'], 1),
                         'ttft_s': round(d['time_to_first_token']['avg'] / 1e3, 1),
                         'ttft_p90_s': round(d['time_to_first_token']['p90'] / 1e3, 1),
                         'itl_ms': round(d['inter_token_latency']['avg'], 1),
                         'itl_p90_ms': round(d['inter_token_latency']['p90'], 1),
                         'requests': d['request_count']['avg'],
                         'osl': round(d['output_sequence_length']['avg']),
                         'errors': sum(e['count'] for e in d['error_summary']),
                         'duration_s': round(d['benchmark_duration']['avg']),
                         'start': d['start_time']}
    return out


def main():
    out_path = sys.argv[1]
    result = {}
    for spec in sys.argv[2:]:
        name, rest = spec.split('=', 1)
        parts = rest.split(':')
        run_dir, t0, t1 = parts[0], float(parts[1]), float(parts[2])
        x0, x1 = (float(parts[3]), float(parts[4])) if len(parts) > 4 else (0.0, -1.0)
        result[name] = analyze(name, run_dir, t0, t1, x0, x1)
        print(name, json.dumps({k: result[name][k] for k in ('steps', 'median_ms', 'mean_ms', 'max_ms', 'long_total')}))
    with open(out_path, 'w') as sink:
        json.dump(result, sink, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
