#!/usr/bin/env python3
"""Without a ledger, how often a P has work but is memory-blocked, and why (state sampled every 2 s)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(sys.path[0])
import collections, statistics as st, json
import sim, workload
T = workload.load()
STATES = ['busy', 'admit_mem', 'admit_reserve', 'chunk_mem', 'ledger', 'loading', 'empty', 'other']

def run(tag, seeds=8, **kw):
    agg = collections.Counter(); n = 0
    comp = collections.defaultdict(list)
    outs = []
    for s in range(seeds):
        cfg = sim.Config(seed=s, **kw)
        S = sim.Sim(cfg, T).run()
        out = sim.summarize(S); outs.append(out)
        nodes = [x.name for x in S.lenders + S.frees]
        for row in S.samples:
            for name in nodes:
                x = row[name]; kind = name[0]
                agg[(kind, x['state'])] += 1
                if x['state'] in ('admit_mem', 'admit_reserve', 'chunk_mem', 'ledger'):
                    C = 80239
                    for k in ('lent', 'handoff', 'staged', 'run_lr', 'ws', 'cache'):
                        comp[(kind, k)].append(100 * x[k] / C)
    m = lambda k: st.mean(o[k] for o in outs)
    print(f'== {tag}: req/s {m("req_s"):.3f}  TTFT mean {m("ttft_mean"):.0f}s p90 {m("ttft_p90"):.0f}s  ITL p90 {m("itl_p90"):.1f}')
    for kind, label in (('L', 'lender P'), ('F', 'free P')):
        tot = sum(v for (k, s_), v in agg.items() if k == kind)
        if not tot: continue
        share = {s_: 100 * agg[(kind, s_)] / tot for s_ in STATES}
        blocked = sum(share[s_] for s_ in ('admit_mem', 'admit_reserve', 'chunk_mem', 'ledger'))
        print(f'  {label:8s} ' + ' '.join(f'{s_} {share[s_]:4.1f}%' for s_ in STATES) + f' | memory-blocked total {blocked:4.1f}%')
        if comp[(kind, 'lent')]:
            print(f'           pool when blocked: ' + ' '.join(f'{k} {st.mean(comp[(kind, k)]):4.1f}%' for k in ('lent', 'handoff', 'staged', 'run_lr', 'ws', 'cache')))
    names = [k for k in outs[0] if k.startswith('D')]
    print(f'  D decoding {st.mean(o[d]["active"] for o in outs for d in names):.1f}  D handoff queue {st.mean(o[d]["queue"] for o in outs for d in names):.1f}')
    for nm in [k for k in outs[0] if k[:1] in 'LF' and isinstance(outs[0][k], dict)][:1]:
        print(f'  {nm}: own p99 {st.mean(o[nm]["own_p99"] for o in outs):.1f}% lent mean {st.mean(o[nm]["lent"] for o in outs):.1f}% max {st.mean(o[nm]["lent_max"] for o in outs):.1f}%')

run('1P1D current (no ledger, lazy), AIPerf protocol p64', lenders=1, frees=0, lanes=64, ledger=False, reclaim='lazy', warmup_s=0, measure_s=1800, grace_s=600)
run('1P1D no ledger, eager, steady p64', lenders=1, frees=0, lanes=64, ledger=False)
for lanes in (128, 160):
    run(f'5P3D no ledger + lw, lazy, lanes {lanes}', lenders=3, frees=2, lanes=lanes, ledger=False, reclaim='lazy', policy='lw')
    run(f'5P3D no ledger + lw, eager, lanes {lanes}', lenders=3, frees=2, lanes=lanes, ledger=False, policy='lw')
    run(f'5P3D ledger 70% + lwg, lanes {lanes}', lenders=3, frees=2, lanes=lanes, ledger=True, lend_frac=0.7, policy='lwg')
    run(f'5P3D ledger 70% + LEASH(ftg 10), lanes {lanes}', lenders=3, frees=2, lanes=lanes, ledger=True, lend_frac=0.7, policy='ftg', theta=10.0)
