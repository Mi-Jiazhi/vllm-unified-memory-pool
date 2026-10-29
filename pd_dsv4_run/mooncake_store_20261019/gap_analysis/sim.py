"""Ideal vs Unified-KV-reachable prefix reuse on the exact request sequence of a case."""
import pickle, sys
from common import *
from traces import trace_request

BS = 64
SCHED_LAG = 10.0

def lcp(a, b):
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i

def prepare(name, tr):
    rows, _ = pickle.load(open('/tmp/gap/attrib.pkl', 'rb'))[name]
    # Requests that failed client-side (AIPerf errors) have no prompt length.
    rows = [x for x in rows if x['prompt'] is not None]
    case = resolve(CASES[name])
    recs = records(case)
    by_x = {}
    for r in recs:
        md = r['metadata']
        by_x[(md['request_start_ns'] / 1e9, md['conversation_id'], md.get('turn_index'))] = md
    for x in rows:
        md = by_x[(x['start'], x['conv'], x['turn'])]
        q = trace_request(tr[md['source_trace_id']], md)
        x['hash'] = q['hash_ids']
        x['tree'] = md.get('root_correlation_id') or md.get('x_correlation_id')
        x['parent'] = md.get('parent_correlation_id')
        h = x['p'].get('handoff')
        x['sched_est'] = max(x['start'], h - SCHED_LAG) if h else None
    return rows, window(case)

def simulate(rows, win, lag=SCHED_LAG):
    s, e, _ = win
    order = sorted([x for x in rows if x['sched_est'] is not None], key=lambda x: x['sched_est'])
    seen_tree = defaultdict(list)   # tree -> list of (sched, hash, conv, export_done, exported_tokens, row)
    res = []
    for x in order:
        t = x['sched_est']
        prompt = x['prompt']
        cap = prompt - 1
        best_tree = best_conv = best_other = 0
        best_store = best_store_conv = 0
        best_prev_any_exported = 0
        src = None
        for y in seen_tree[x['tree']]:
            l = lcp(x['hash'], y['hash']) * BS
            same = y['conv'] == x['conv']
            if l > best_tree:
                best_tree = l; src = 'conv' if same else 'tree'
            if same:
                best_conv = max(best_conv, l)
            else:
                best_other = max(best_other, l)
            exp = y['p'].get('exported')
            if exp:
                avail_t = y['p'].get('export_done') or y['p'].get('export_queued')
                if avail_t is not None and avail_t <= t:
                    best_store = max(best_store, min(l, exp))
                    if same: best_store_conv = max(best_store_conv, min(l, exp))
                best_prev_any_exported = max(best_prev_any_exported, min(l, exp))
        r = dict(x=x, t=t, prompt=prompt,
                 ideal=min(best_tree, cap), ideal_conv=min(best_conv, cap), ideal_other=min(best_other, cap),
                 store_avail=min(best_store, cap), store_avail_conv=min(best_store_conv, cap),
                 store_eventually=min(best_prev_any_exported, cap), src=src,
                 in_window=s <= t < e)
        res.append(r)
        seen_tree[x['tree']].append(x)
    return res

def summarize(name, res):
    W = [r for r in res if r['in_window']]
    Q = sum(r['prompt'] for r in W)
    f = lambda k: sum(r[k] for r in W) / Q
    print(f"{name}: requests in window={len(W)} Q={Q/1e6:.2f}M")
    print(f"  ideal (any earlier request in the same tree) = {f('ideal'):.1%}")
    print(f"     same conversation only                   = {f('ideal_conv'):.1%}")
    print(f"  store-reachable at schedule time             = {f('store_avail'):.1%}   (same conv only {f('store_avail_conv'):.1%})")
    print(f"  store-reachable if exports were instant      = {f('store_eventually'):.1%}")
    return W

if __name__ == '__main__':
    tr = pickle.load(open('/tmp/gap/traces.pkl', 'rb'))
    out = {}
    for name in sys.argv[1:]:
        rows, win = prepare(name, tr)
        res = simulate(rows, win)
        summarize(name, res)
        out[name] = (rows, win, res)
    pickle.dump(out, open('/tmp/gap/sim.pkl', 'wb'))
