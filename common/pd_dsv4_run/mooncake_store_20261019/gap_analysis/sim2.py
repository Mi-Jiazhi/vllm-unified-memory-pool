"""Refined model: store hits only at exported replay boundaries fully contained in the new prompt."""
import pickle, sys
from common import *
from sim import lcp, BS

RET = 4096

def contained(x, y, l_blocks, exp):
    if l_blocks >= len(y['hash']):
        return True
    ovh = max(0, y['prompt'] - len(y['hash']) * BS)
    return l_blocks * BS + ovh >= exp

def simulate2(rows, win, avail_shift=0.0):
    s, e, _ = win
    order = sorted([x for x in rows if x['sched_est'] is not None], key=lambda x: x['sched_est'])
    seen = defaultdict(list)
    res = []
    for x in order:
        t = x['sched_est'] + avail_shift
        cap = (x['prompt'] - 1) // 256 * 256
        ideal = ideal_conv = 0
        store = store_inst = 0
        local_ub = 0
        prev_turn = None
        src_ideal = None
        for y in seen[x['tree']]:
            lb = lcp(x['hash'], y['hash'])
            l = lb * BS
            if l > ideal:
                ideal, src_ideal = l, ('conv' if y['conv'] == x['conv'] else 'tree')
            if y['conv'] == x['conv']:
                ideal_conv = max(ideal_conv, l)
                if prev_turn is None or y['turn'] > prev_turn['turn']:
                    prev_turn = y
            exp = y['p'].get('exported')
            if exp and contained(x, y, lb, exp):
                store_inst = max(store_inst, exp)
                done = y['p'].get('export_done') or y['p'].get('export_queued')
                if done is not None and done <= t:
                    store = max(store, exp)
            # local: boundary of y's full prompt if contained, else 4096-multiples within LCP
            lb_tok = y['prompt'] // 256 * 256 if lb >= len(y['hash']) else (l // RET) * RET
            local_ub = max(local_ub, lb_tok)
        r = dict(x=x, prompt=x['prompt'], in_window=s <= x['sched_est'] < e,
                 ideal=min(ideal, cap), ideal_conv=min(ideal_conv, cap),
                 store=min(store, cap), store_inst=min(store_inst, cap),
                 local_ub=min(local_ub, cap), src_ideal=src_ideal, prev=prev_turn)
        r['reach_ub'] = max(r['store'], r['local_ub'])
        res.append(r)
        seen[x['tree']].append(x)
    return res

def summary(name, res, measured=None):
    W = [r for r in res if r['in_window']]
    Q = sum(r['prompt'] for r in W)
    f = lambda k: sum(r[k] for r in W) / Q
    m = f'  measured={measured:.1%}' if measured else ''
    print(f"{name}: n={len(W)} Q={Q/1e6:.2f}M ideal={f('ideal'):.1%} (conv-only {f('ideal_conv'):.1%})  "
          f"store@sched={f('store'):.1%} store@instant={f('store_inst'):.1%}  local_ub={f('local_ub'):.1%}  max(store,local_ub)={f('reach_ub'):.1%}{m}")
    return W

MEASURED = {'fix60': 0.866, 'fix10': 0.838, 'store10': 0.794, 'store1t60': 0.795, 'off': 0.342}
if __name__ == '__main__':
    sims = pickle.load(open('/tmp/gap/sim.pkl', 'rb'))
    out = {}
    for name in sys.argv[1:]:
        rows, win, _ = sims[name]
        res = simulate2(rows, win)
        summary(name, res, measured_reuse(CASES[name]))
        out[name] = (rows, win, res)
    pickle.dump(out, open('/tmp/gap/sim2.pkl', 'wb'))
