#!/usr/bin/env python3
"""Where redirected requests spend their time (5P3D, lend 75%): lender queue before the redirect, free-P queue after it, prefix load."""
import sys, statistics as st
sys.path.insert(0, '.')
import sim, workload
T = workload.load()
def q(v, p):
    v = sorted(v); return v[min(len(v) - 1, int(p * len(v)))] if v else float('nan')
def run(tag, seeds=8, **kw):
    red, oth, outs = [], [], []
    for s in range(seeds):
        S = sim.Sim(sim.Config(seed=s, lenders=3, frees=2, ledger=True, **kw), T).run()
        outs.append(sim.summarize(S))
        win = [r for r in S.done if S.cfg.warmup_s <= r.issue_t < S.end_t]
        red += [r for r in win if r.redirected]; oth += [r for r in win if not r.redirected]
    n = len(red) + len(oth)
    m = lambda k: st.mean(o[k] for o in outs)
    print(f'== {tag}: req/s {m("req_s"):.3f} TTFT p90 {m("ttft_p90"):.0f}s | redirected {100*len(red)/n:.1f}% of requests')
    if red:
        before = [r.t_redirect - r.issue_t for r in red]
        after_q = [r.t_admit - r.t_redirect for r in red]
        load = [r.t_first - r.t_admit for r in red if r.reuse]
        hit = sum(r.local_hit for r in red) / max(1, sum(r.reuse for r in red))
        print(f'   wasted wait at lender before redirect: mean {st.mean(before):.1f}s p50 {q(before,.5):.1f} p90 {q(before,.9):.1f} max {max(before):.0f}')
        print(f'   then queue at free P until admitted: mean {st.mean(after_q):.1f}s p90 {q(after_q,.9):.1f}; admit->first chunk (load) mean {st.mean(load):.1f}s; free-P local hit share {hit:.2f}')
        print(f'   TTFT redirected mean {st.mean(r.t_ftok-r.issue_t for r in red):.0f}s vs others {st.mean(r.t_ftok-r.issue_t for r in oth):.0f}s; '
              f'wasted wait share of redirected TTFT {st.mean(before)/st.mean(r.t_ftok-r.issue_t for r in red):.0%}')
for lanes in (128, 160):
    for pol, extra in (('lw', {}), ('lw', {'redirect_delay_s': 2.0}), ('lwg', {}), ('ftg', {'theta': 10.0})):
        tag = f'5P3D lend 75% lanes {lanes} {pol}' + (' +2s redirect RPC' if extra.get('redirect_delay_s') else '')
        run(tag, lanes=lanes, lend_frac=0.75, policy=pol, **extra)
