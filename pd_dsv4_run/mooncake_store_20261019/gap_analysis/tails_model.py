"""Store-reachable reuse if exports also carried window tails every R tokens.

Upper bound: an exported request is assumed to carry every tail (no
dropped_tails). Reads /tmp/gap/decomp.pkl (run decomp.py first).

Usage: python tails_model.py CASE [CASE ...]
"""
import pickle
import sys
from collections import defaultdict

from common import CASES, measured_reuse
from sim import BS, lcp
from sim2 import contained


def reachable(rows, res, tail_interval, all_exported, segments=None):
    """``segments``: tails only in the exporter's trailing segments (the
    export's UNIFIED_KV_STORE_EXPORT_TAIL_SEGMENTS); None keeps every tail."""
    order = sorted([x for x in rows if x['sched_est'] is not None], key=lambda x: x['sched_est'])
    by_id = {id(r['x']): r for r in res}
    seen = defaultdict(list)
    total = 0
    for x in order:
        t = x['sched_est']
        cap = (x['prompt'] - 1) // 256 * 256
        best = 0
        for y in seen[x['tree']]:
            if all_exported:
                exp, ok = y['prompt'] // 256 * 256, True
            else:
                exp = y['p'].get('exported')
                done = y['p'].get('export_done') or y['p'].get('export_queued')
                ok = bool(exp) and done is not None and done <= t
            if not ok:
                continue
            lb = lcp(x['hash'], y['hash'])
            if contained(x, y, lb, exp):
                best = max(best, exp)
            elif tail_interval:
                tail = (min(lb * BS, exp) // tail_interval) * tail_interval
                if segments is None or tail > y['prompt'] - segments * tail_interval:
                    best = max(best, tail)
        if by_id[id(x)]['in_window']:
            total += min(best, cap)
        seen[x['tree']].append(x)
    return total


if __name__ == '__main__':
    data = pickle.load(open('/tmp/gap/decomp.pkl', 'rb'))
    for name in sys.argv[1:]:
        rows, win, res = data[name]
        window_q = sum(r['prompt'] for r in res if r['in_window'])
        print(f"{name}: measured={measured_reuse(CASES[name]):.1%} "
              f"ideal={sum(r['ideal'] for r in res if r['in_window']) / window_q:.1%}")
        for interval, segments in ((0, None), (4096, 2), (4096, None)):
            for all_exported in (False, True):
                v = reachable(rows, res, interval, all_exported, segments) / window_q
                tag = (
                    'replay boundary only'
                    if not interval
                    else f'+ tails every {interval}'
                    + (f', last {segments} seg' if segments else '')
                )
                who = 'every request exported' if all_exported else 'actual exports'
                print(f"   {tag:30s} | {who:22s}: {v:.1%}")
