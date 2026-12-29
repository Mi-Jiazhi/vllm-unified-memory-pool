"""Requests whose best reachable store hit is a checkpoint tail: what they got.

For each in-window request attributed alone to one 1 Hz interval (attrib.py
``multi == 1``), compares the reachable hit with replay boundaries only, with
the exporter's trailing-segment tails, and the measured local + store hit.
Reads /tmp/gap/decomp.pkl and attrib.pkl (run decomp.py first).

Usage: python tail_hits.py CASE [CASE ...] (env TAIL_SEGMENTS, default 2)
"""
import os
import pickle
import sys
from collections import Counter, defaultdict

from sim import BS, lcp
from sim2 import contained

SEGMENTS = int(os.environ.get('TAIL_SEGMENTS', '2'))
INTERVAL = 4096


def best_hits(rows):
    order = sorted([x for x in rows if x['sched_est'] is not None], key=lambda x: x['sched_est'])
    seen = defaultdict(list)
    out = {}
    for x in order:
        t = x['sched_est']
        replay, tail, source = 0, 0, None
        for y in seen[x['tree']]:
            exp = y['p'].get('exported')
            done = y['p'].get('export_done') or y['p'].get('export_queued')
            if not exp or done is None or done > t:
                continue
            lb = lcp(x['hash'], y['hash'])
            if contained(x, y, lb, exp):
                replay = max(replay, exp)
            else:
                cand = (min(lb * BS, exp) // INTERVAL) * INTERVAL
                if cand > y['prompt'] - SEGMENTS * INTERVAL and cand > tail:
                    tail, source = cand, y
        out[id(x)] = (replay, tail, source)
        seen[x['tree']].append(x)
    return out


data = pickle.load(open('/tmp/gap/decomp.pkl', 'rb'))
events = {name: ev for name, (_, ev) in pickle.load(open('/tmp/gap/attrib.pkl', 'rb')).items()}
for name in sys.argv[1:]:
    rows, win, res = data[name]
    in_window = {id(r['x']) for r in res if r['in_window']}
    hits = best_hits(rows)
    outcome = Counter()
    lost = 0
    for x in rows:
        if id(x) not in in_window or x.get('multi') != 1 or id(x) not in hits:
            continue
        replay, tail, source = hits[id(x)]
        cap = (x['prompt'] - 1) // 256 * 256
        if min(tail, cap) <= replay:
            continue
        got = (x.get('local') or 0) + (x.get('store') or 0)
        want = min(tail, cap)
        if got >= want - 256:
            kind = 'tail_hit'
        elif got >= replay - 256 and got > 0:
            kind = 'replay_only'
        else:
            kind = 'less'
        dropped = source['p'].get('dropped_tails') if source else None
        outcome[kind] += 1
        outcome[f'{kind}:exporter_phase={source["p"].get("export_phase")}'] += 1
        if kind != 'tail_hit':
            lost += want - got
    total = sum(v for k, v in outcome.items() if ':' not in k)
    print(f'{name}: tail-dependent single-attributed requests={total} lost_tokens={lost / 1e6:.2f}M')
    for key, value in sorted(outcome.items()):
        print(f'   {key}: {value}')
    # Per 1 Hz scheduling event (grouped requests included): the model's
    # reach of its members against the measured local + store hits.
    by_pid = {x['pid']: x for x in rows if x.get('pid')}
    sums = Counter()
    for ev in events[name]:
        members = [by_pid.get(pid) for pid in ev.get('members', ())]
        if not members or any(m is None or id(m) not in in_window for m in members):
            continue
        replay = tail = 0
        for m in members:
            r, t, _ = hits.get(id(m), (0, 0, None))
            cap = (m['prompt'] - 1) // 256 * 256
            replay += min(r, cap)
            tail += min(max(r, t), cap)
        key = 'tail_events' if tail > replay else 'replay_events'
        sums[f'{key}:n'] += 1
        sums[f'{key}:replay'] += replay
        sums[f'{key}:tail'] += tail
        sums[f'{key}:measured'] += ev['dh'] + ev['deh']
    for key in ('replay_events', 'tail_events'):
        if sums[f'{key}:n']:
            print(
                f"   {key}: n={sums[f'{key}:n']} model replay-only={sums[f'{key}:replay'] / 1e6:.2f}M "
                f"with tails={sums[f'{key}:tail'] / 1e6:.2f}M measured={sums[f'{key}:measured'] / 1e6:.2f}M"
            )
