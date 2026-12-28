#!/usr/bin/env python3
"""AgentX trace workload for the LEASH simulator.

Parses cc-traces-weka-062126-256k/traces.jsonl once into a compact cache:
per trace, the main turns and subagent chains with input / output tokens,
reusable prefix (longest common prefix of 64-token block hashes against every
earlier request of the same trace, i.e. what a store holding all earlier turns
can serve) and the recorded end-to-start think time.

Replay rules mirror AIPerf's agentic replay at the level the simulator needs:
main turns run in order after their think time; a subagent chain spawns after
the main turn that precedes it and its parent's first turn recorded after the
subagent ended waits for it (join); a lane that finishes its trace recycles to
a fresh trace from turn 0. Standard library only.
"""

import gzip
import json
import random
import sys
from pathlib import Path

BLOCK = 64
DEFAULT_TRACES = Path(
    '/dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/'
    'snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl')
CACHE = Path(__file__).resolve().parent / 'workload_cache.json.gz'


def _delay(req, prev):
    if req.get('think_time') is not None:
        return max(0.0, float(req['think_time']))
    if prev is None:
        return 0.0
    return max(0.0, req['t'] - (prev['t'] + (prev.get('api_time') or 0.0)))


def _parse_trace(trace):
    main = [r for r in trace['requests'] if r['type'] != 'subagent']
    subs = [r for r in trace['requests'] if r['type'] == 'subagent']
    timeline = [(r['t'], 0, i, r) for i, r in enumerate(main)]
    for k, sa in enumerate(subs):
        timeline += [(r['t'], 1 + k, i, r) for i, r in enumerate(sa['requests'])]
    timeline.sort(key=lambda x: (x[0], x[1], x[2]))
    prefixes = set()
    reuse = {}
    for _, chain, idx, r in timeline:
        h = 0
        lcp = 0
        matching = True
        for block in r['hash_ids']:
            h = hash((h, block))
            if matching and h in prefixes:
                lcp += 1
            else:
                matching = False
                prefixes.add(h)
        reuse[(chain, idx)] = min(lcp * BLOCK, r['in'])

    def row(r, chain, idx, prev):
        return [r['in'], max(1, r['out']), reuse[(chain, idx)], round(_delay(r, prev), 3)]

    out_main = [row(r, 0, i, main[i - 1] if i else None) for i, r in enumerate(main)]
    main_t = [round(r['t'], 3) for r in main]
    out_subs = []
    for k, sa in enumerate(subs):
        inner = sa['requests']
        if not inner:
            continue
        spawn_after = max((i for i, r in enumerate(main) if r['t'] <= sa['t']), default=-1)
        if spawn_after >= 0:
            p = main[spawn_after]
            spawn_delay = max(0.0, sa['t'] - (p['t'] + (p.get('api_time') or 0.0)))
        else:
            spawn_delay = max(0.0, sa['t'] - (main[0]['t'] if main else sa['t']))
        end = sa['t'] + (sa.get('duration_ms') or 0) / 1000.0
        join = next((i for i, r in enumerate(main) if r['t'] >= end - 1e-6 and i > spawn_after), None)
        reqs = [row(r, 1 + k, i, inner[i - 1] if i else None) for i, r in enumerate(inner)]
        reqs[0][3] = 0.0
        out_subs.append({'after': spawn_after, 'delay': round(spawn_delay, 3), 'join': join, 'reqs': reqs})
    return {'id': trace['id'], 'main': out_main, 't': main_t, 'subs': out_subs}


def build(traces=DEFAULT_TRACES, cache=CACHE):
    data = []
    with open(traces) as f:
        for line in f:
            if line.strip():
                parsed = _parse_trace(json.loads(line))
                if parsed['main']:
                    data.append(parsed)
    with gzip.open(cache, 'wt') as f:
        json.dump(data, f)
    return data


def load(cache=CACHE):
    if not cache.exists():
        return build(cache=cache)
    with gzip.open(cache, 'rt') as f:
        return json.load(f)


class TraceSampler:
    """Draws traces for lanes; the first draw of each lane starts mid-trace."""

    def __init__(self, traces, seed):
        self.traces = traces
        self.rng = random.Random(seed)

    def first(self):
        trace = self.rng.choice(self.traces)
        start_t = self.rng.uniform(trace['t'][0], trace['t'][-1])
        j0 = next((i for i, t in enumerate(trace['t']) if t >= start_t), len(trace['t']) - 1)
        return trace, j0, max(0.0, trace['t'][j0] - start_t)

    def recycle(self):
        return self.rng.choice(self.traces), 0, 0.0


def summarize(data):
    rows = [r for t in data for r in t['main']] + [r for t in data for s in t['subs'] for r in s['reqs']]
    tails = sorted(max(1, r[0] - r[2]) for r in rows)
    q = lambda p: tails[min(len(tails) - 1, int(p * len(tails)))]
    total_in = sum(r[0] for r in rows)
    print(f'traces {len(data)} requests {len(rows)} mean in {total_in / len(rows):.0f} '
          f'mean out {sum(r[1] for r in rows) / len(rows):.0f}')
    print(f'tail p10 {q(.1)} p50 {q(.5)} p90 {q(.9)} computed share {sum(tails) / total_in:.3f}')
    delays = sorted(r[3] for r in rows)
    dq = lambda p: delays[min(len(delays) - 1, int(p * len(delays)))]
    print(f'think time p50 {dq(.5):.1f}s p90 {dq(.9):.1f}s p99 {dq(.99):.1f}s')


if __name__ == '__main__':
    summarize(build(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TRACES))
