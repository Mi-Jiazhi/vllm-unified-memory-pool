import pickle, sys
from common import *
from sim import lcp, BS
from sim2 import contained, MEASURED

def decompose(rows, win, res):
    s, e, _ = win
    order = sorted([x for x in rows if x['sched_est'] is not None], key=lambda x: x['sched_est'])
    seen = defaultdict(list)
    out = []
    by_id = {id(r['x']): r for r in res}
    for x in order:
        r = by_id[id(x)]
        cap = (x['prompt'] - 1) // 256 * 256
        b_all = b_conv_all = 0
        best_y_conv = None
        for y in seen[x['tree']]:
            lb = lcp(x['hash'], y['hash'])
            bnd = y['prompt'] // 256 * 256
            if contained(x, y, lb, bnd):
                b_all = max(b_all, bnd)
                if y['conv'] == x['conv']:
                    if bnd > b_conv_all:
                        b_conv_all, best_y_conv = bnd, y
        r['b_all'] = min(b_all, cap); r['b_conv_all'] = min(b_conv_all, cap); r['best_y_conv'] = best_y_conv
        seen[x['tree']].append(x)
    return res

def report(name, res, measured):
    W = [r for r in res if r['in_window']]
    Q = sum(r['prompt'] for r in W)
    S = lambda f: sum(f(r) for r in W) / Q
    ideal = S(lambda r: r['ideal'])
    nb_cross = S(lambda r: max(0, r['ideal'] - max(r['ideal_conv'], r['b_all'])))
    nb_conv = S(lambda r: max(0, max(r['ideal_conv'], r['b_all']) - r['b_all']) if r['ideal'] > r['b_all'] else 0)
    nb_total = S(lambda r: r['ideal'] - r['b_all'])
    export_fail = S(lambda r: r['b_all'] - r['store_inst'])
    timing = S(lambda r: r['store_inst'] - r['store'])
    store = S(lambda r: r['store'])
    print(f"{name}: ideal {ideal:.1%}")
    print(f"   - not on any earlier replay boundary (structural)  {nb_total:6.1%}   [cross-conversation share {nb_cross:.1%}, same-conversation divergence {nb_total - nb_cross:.1%}]")
    print(f"   - boundary exists but that request never exported  {export_fail:6.1%}")
    print(f"   - export finished after this request was scheduled {timing:6.1%}")
    print(f"   = store-reachable                                   {store:6.1%}")
    print(f"   - residual (measured {measured:.1%})                    {store - measured:6.1%}")

if __name__ == '__main__':
    d = pickle.load(open('/tmp/gap/sim2.pkl', 'rb'))
    out = {}
    for name in sys.argv[1:]:
        rows, win, res = d[name]
        res = decompose(rows, win, res)
        report(name, res, measured_reuse(CASES[name]))
        out[name] = (rows, win, res)
    pickle.dump(out, open('/tmp/gap/decomp.pkl', 'wb'))
