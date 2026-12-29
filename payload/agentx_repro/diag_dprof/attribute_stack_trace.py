#!/usr/bin/env python3
"""Diagnostics only: attribute CPU-side events of a with_stack D trace to code.

Usage: attribute_stack_trace.py TRACE.pt.trace.json.gz [--frames 4] [--top 12]

For each target class of host event (syncs, aten::copy_, metadata ops, eager
kernel launches, graph launches) finds the enclosing python_function frames on
the same thread and aggregates calls and time per step by the innermost
--frames frames under vllm/. Steps = decode execute_context annotations (CPU).
"""

import argparse
import collections
import gzip
import json
import re

STEP = re.compile(r'execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)')
TARGETS = (
    ('sync', lambda e: e.get('cat') == 'cuda_runtime' and any(
        k in e['name'] for k in ('Synchronize', 'cudaMemcpy', 'cudaStreamWaitEvent'))
        and 'Async' not in e['name'] and 'StreamWaitEvent' not in e['name']),
    ('copy_', lambda e: e.get('cat') == 'cpu_op' and e['name'] in ('aten::copy_', 'aten::to', 'aten::_to_copy')),
    ('h2d_memcpy', lambda e: e.get('cat') == 'cuda_runtime' and 'MemcpyAsync' in e['name']),
    ('mla_meta', lambda e: e.get('cat') == 'cpu_op' and 'metadata' in e['name'].lower()),
    ('launch', lambda e: e.get('cat') == 'cuda_runtime' and ('LaunchKernel' in e['name'] or e['name'] == 'cuLaunchKernelEx')),
    ('graph', lambda e: e.get('cat') == 'cuda_runtime' and 'GraphLaunch' in e['name']),
)
PY = re.compile(r'^(.*?)\((\d+)\): (.*)$')


def short(name):
    m = PY.match(name)
    if not m:
        return name
    path, line, func = m.groups()
    i = path.rfind('vllm/')
    return f'{path[i + 5:] if i >= 0 else path.rsplit("/", 1)[-1]}:{func}:{line}', i >= 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('trace')
    parser.add_argument('--frames', type=int, default=4)
    parser.add_argument('--top', type=int, default=12)
    args = parser.parse_args()
    events = json.load(gzip.open(args.trace))['traceEvents']
    events = [e for e in events if e.get('ph') == 'X']
    cpu_steps = sorted((e['ts'], e['ts'] + e['dur'], e['tid']) for e in events
                       if e.get('cat') == 'user_annotation' and STEP.fullmatch(e.get('name', ''))
                       and int(STEP.fullmatch(e['name']).group(2)) == 0)
    if not cpu_steps:
        raise SystemExit('no decode steps')
    lo, hi = cpu_steps[0][0], cpu_steps[-1][1]
    main_tid = collections.Counter(t for _, _, t in cpu_steps).most_common(1)[0][0]
    n_steps = len(cpu_steps)
    by_tid = collections.defaultdict(list)
    for e in events:
        if lo <= e['ts'] <= hi and e.get('cat') in ('python_function', 'cpu_op', 'cuda_runtime'):
            by_tid[e['tid']].append(e)
    stats = {label: collections.defaultdict(lambda: [0, 0.0]) for label, _ in TARGETS}
    totals = {label: collections.Counter() for label, _ in TARGETS}
    for tid, evs in by_tid.items():
        thread = 'main' if tid == main_tid else f'tid{tid}'
        evs.sort(key=lambda e: (e['ts'], -e['dur']))
        stack = []
        for e in evs:
            while stack and stack[-1]['ts'] + stack[-1]['dur'] <= e['ts']:
                stack.pop()
            if e['cat'] == 'python_function':
                stack.append(e)
                continue
            for label, match in TARGETS:
                if not match(e):
                    continue
                frames = []
                for frame in reversed(stack):
                    name, in_vllm = short(frame['name']) if PY.match(frame['name']) else (frame['name'], False)
                    if in_vllm:
                        frames.append(name)
                        if len(frames) >= args.frames:
                            break
                key = (thread, e['name'][:40], ' <- '.join(frames) or '<no vllm frame>')
                slot = stats[label][key]
                slot[0] += 1
                slot[1] += e['dur']
                totals[label][thread] += 1
                break
            if e['cat'] == 'cpu_op':
                stack.append(e)
    print(f'{args.trace}: {n_steps} steps, main tid {main_tid}')
    for label, _ in TARGETS:
        rows = stats[label]
        calls = sum(v[0] for v in rows.values())
        dur = sum(v[1] for v in rows.values())
        print(f'\n== {label}: {calls / n_steps:.1f} calls/step, {dur / n_steps / 1e3:.3f} ms/step; '
              f'by thread {dict((k, round(v / n_steps, 1)) for k, v in totals[label].items())}')
        for (thread, name, frames), (c, d) in sorted(rows.items(), key=lambda kv: -kv[1][1])[:args.top]:
            print(f'  {c / n_steps:6.1f}/step {d / n_steps / 1e3:7.3f} ms  [{thread}] {name}\n        {frames}')


if __name__ == '__main__':
    main()
