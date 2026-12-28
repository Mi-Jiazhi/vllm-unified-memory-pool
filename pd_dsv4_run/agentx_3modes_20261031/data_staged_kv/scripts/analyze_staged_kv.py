#!/usr/bin/env python3
"""Reproduce the numbers of PROPOSAL_P_staged_kv_budget.html from data_staged_kv/.

Usage: python analyze_staged_kv.py [DATA_DIR]   (default: this script's parent dir)
Writes DATA_DIR/derived.json and prints the tables. Standard library only.
The 31.5 s split comes from scripts/timeline_diag.py (see the HTML for the command).
"""

import collections
import glob
import json
import re
import statistics
import sys
from pathlib import Path

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
POOL_BLOCKS = 80239  # P stage-1 worker: num_blocks of the packed KV cache
BLOCKS_PER_TOKEN = 5 / 256  # long-range groups: 1 group-0 block + 4 C4A bundle blocks per 256 tokens
HOLDERS = ('running', 'loading', 'loaded_unpromoted', 'loaded_waiting', 'finished_handoff',
           'finished_c4a', 'synthetic', 'other')


def q(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))] if values else float('nan')


def window(path):
    text = Path(path).read_text()
    lo = int(re.search(r'start_ns=(\d+)', text).group(1)) / 1e9
    hi = int(re.search(r'sent_end_ns=(\d+)', text).group(1)) / 1e9
    return lo, hi


def pool_pct(tokens):
    return 100 * tokens * BLOCKS_PER_TOKEN / POOL_BLOCKS


def census(run):
    lo, hi = window(DATA / run / 'profiling_window.txt')
    rows = [json.loads(l) for f in glob.glob(str(DATA / run / 'hostA_stage0' / 'census_*.jsonl'))
            for l in open(f) if l.strip()]
    rows = sorted((r for r in rows if lo <= r['t'] < hi), key=lambda r: r['t'])
    total = rows[0]['total']
    pct = lambda v: 100 * v / total
    out = {'samples': len(rows), 'usage_mean': 100 * statistics.mean(r['usage'] for r in rows), 'holders': {}}
    for name in HOLDERS:
        b = [r['cats'][name][0] for r in rows]
        out['holders'][name] = {'mean_pct': pct(statistics.mean(b)), 'p90_pct': pct(q(b, .9)),
                                'reqs_mean': statistics.mean(r['cats'][name][1] for r in rows)}
    for key in ('pinned', 'free_cached'):
        b = [r[key] for r in rows]
        out['holders'][key] = {'mean_pct': pct(statistics.mean(b)), 'p90_pct': pct(q(b, .9))}
    clean = [r['free'] - r['free_cached'] for r in rows]
    out['holders']['free_clean'] = {'mean_pct': pct(statistics.mean(clean)), 'p50_pct': pct(q(clean, .5)),
                                    'p90_pct': pct(q(clean, .9))}

    # Contention: own demand vs lent pages vs headroom, per census sample.
    own_names = ('running', 'loading', 'loaded_unpromoted', 'loaded_waiting', 'finished_handoff')
    own = [pct(sum(r['cats'][n][0] for n in own_names)) for r in rows]
    lent = [pct(r['cats']['finished_c4a'][0]) for r in rows]
    free_all = [pct(r['free']) for r in rows]
    free_clean = [pct(r['free'] - r['free_cached']) for r in rows]
    thresholds = {'one main-session load (2.7%)': 2.7, 'two-request pair median (5.0%)': 5.0,
                  'one long cold prefill running (14%)': 14.0}
    cont = {'own_pct': {'mean': statistics.mean(own), 'p50': q(own, .5), 'p90': q(own, .9), 'max': max(own)},
            'lent_pct': {'mean': statistics.mean(lent), 'p50': q(lent, .5), 'p90': q(lent, .9), 'max': max(lent)},
            'free_incl_cache_pct': {'p10': q(free_all, .1), 'p50': q(free_all, .5)},
            'share_below': {}}
    for label, th in thresholds.items():
        cont['share_below'][label] = {
            'free_incl_cache': 100 * sum(f < th for f in free_all) / len(rows),
            'free_clean_only': 100 * sum(f < th for f in free_clean) / len(rows)}
    hi_lent = [i for i, v in enumerate(lent) if v >= 40]
    cont['when_lent_ge_40pct'] = {
        'share_of_samples': 100 * len(hi_lent) / len(rows),
        'free_incl_cache_mean': statistics.mean(free_all[i] for i in hi_lent) if hi_lent else None,
        'p_waiting_mean': statistics.mean(rows[i]['q']['waiting'] for i in hi_lent) if hi_lent else None}
    lo_lent = [i for i, v in enumerate(lent) if v < 25]
    cont['when_lent_lt_25pct'] = {
        'share_of_samples': 100 * len(lo_lent) / len(rows),
        'free_incl_cache_mean': statistics.mean(free_all[i] for i in lo_lent) if lo_lent else None,
        'p_waiting_mean': statistics.mean(rows[i]['q']['waiting'] for i in lo_lent) if lo_lent else None}
    out['contention'] = cont
    return out


def requests_by_kind():
    rows = json.loads((DATA / 'diag_1145' / 'decomp.json').read_text())['rows']
    prof = [json.loads(l) for l in open(DATA / 'diag_1145' / 'profile_export.jsonl') if l.strip()]
    by_prompt = collections.defaultdict(list)
    for p in prof:
        pt = (p['metrics'].get('usage_prompt_tokens') or {}).get('value')
        if pt:
            by_prompt[int(pt)].append(p)
    kinds = collections.defaultdict(list)
    seq = []
    for r in rows:
        cand = by_prompt.get(r['prompt'])
        if not cand:
            continue
        p = min(cand, key=lambda p: abs(p['metadata']['request_start_ns'] / 1e9 - (r['admit_t'] or 0)))
        kind = p['metadata']['source_kind'].replace('weka_', '')
        kinds[kind].append(r)
        if r['store_first'] > 0 and r['admit_t']:
            seq.append((r['admit_t'], kind, r['store_first']))
    out = {'kinds': {}, 'pairs': {}}
    n = sum(len(v) for v in kinds.values())
    for k, v in sorted(kinds.items()):
        store = [r['store_first'] / 1e3 for r in v]
        tails = [(r['prompt'] - r['c_first']) / 1e3 for r in v if r['store_first'] > 0]
        out['kinds'][k] = {'n': len(v), 'share_pct': 100 * len(v) / n,
                           'store_load_k': {'p10': q(store, .1), 'p50': q(store, .5), 'p90': q(store, .9), 'max': max(store)},
                           'store_load_p50_pool_pct': pool_pct(q(store, .5) * 1e3),
                           'tail_k': {'p10': q(tails, .1), 'p50': q(tails, .5), 'p90': q(tails, .9)},
                           'zero_store_pct': 100 * sum(s == 0 for s in store) / len(store)}
    seq.sort()
    pairs = collections.defaultdict(list)
    gaps = []
    for a, b in zip(seq, seq[1:]):
        pairs['+'.join(sorted([a[1], b[1]]))].append((a[2] + b[2]) / 1e3)
        gaps.append(b[0] - a[0])
    total_pairs = sum(len(v) for v in pairs.values())
    for k, v in sorted(pairs.items(), key=lambda kv: -len(kv[1])):
        out['pairs'][k] = {'share_pct': 100 * len(v) / total_pairs, 'prefix_k_p50': q(v, .5),
                           'pool_pct': [pool_pct(q(v, p) * 1e3) for p in (.1, .5, .9)]}
    best = (0, 0)
    for i in range(len(seq)):
        j, tot = i, 0
        while j < len(seq) and seq[j][0] - seq[i][0] <= 10:
            tot += seq[j][2]
            j += 1
        best = max(best, (j - i, tot))
    out['admission'] = {'store_hit_admissions': len(seq), 'gap_s_p50': q(gaps, .5), 'gap_s_p10': q(gaps, .1),
                        'max_in_10s': best[0], 'max_in_10s_prefix_k': best[1] / 1e3,
                        'max_in_10s_pool_pct': pool_pct(best[1])}
    return out


def read_time():
    rows = [json.loads(l) for d in ('hostA_stage0', 'hostB_stage1')
            for f in glob.glob(str(DATA / 'diag2_2141' / d / 'load_*.jsonl')) for l in open(f) if l.strip()]
    by = collections.defaultdict(list)
    for r in rows:
        by[r['rid']].append(r)
    reqs = [(max(x['end'] - x['start'] for x in v), v[0]['token_len'], max(x['reported'] - x['end'] for x in v))
            for v in by.values()]
    out = {}
    for lo, hi in ((0, 32e3), (32e3, 64e3), (64e3, 128e3), (128e3, 192e3), (192e3, 300e3)):
        g = [r for r in reqs if lo <= r[1] < hi]
        if g:
            out[f'{int(lo / 1e3)}-{int(hi / 1e3)}K'] = {
                'n': len(g), 'read_s_mean': statistics.mean(r[0] for r in g), 'read_s_max': max(r[0] for r in g),
                'read_to_reported_s_mean': statistics.mean(r[2] for r in g)}
    x = [r[1] for r in reqs]
    y = [r[0] for r in reqs]
    mx, my = statistics.mean(x), statistics.mean(y)
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)
    out['fit_read_s_per_100k_tokens'] = slope * 1e5
    return out


def main():
    derived = {'census_before_leakfix': census('census_before'), 'census_after_leakfix': census('census_after'),
               'requests': requests_by_kind(), 'read_time': read_time()}
    (DATA / 'derived.json').write_text(json.dumps(derived, indent=1, ensure_ascii=False))
    print(json.dumps(derived, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
