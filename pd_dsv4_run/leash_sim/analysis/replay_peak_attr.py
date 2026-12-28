#!/usr/bin/env python3
"""Replay attribution (diag2_2141): which requests make up the running long-range KV peaks on P."""
import os; os.chdir('/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/agentx_3modes_20261031/data_staged_kv')
import glob, json, statistics as st, collections
LO,HI=1793457553.988,1793459353.988
T=80239; LR=5/256; RTT=5.48
R=[json.loads(l) for f in glob.glob('diag2_2141/hostA_stage0/sched_*.jsonl') for l in open(f) if l.strip()]
R=[r for r in R if 'first_work' in r and 'done' in r and r['prompt']>64]
reqs=[]
for r in R:
    s=r['first_work']; e=r['done']+RTT
    if e<LO or s>HI: continue
    P=r['prompt']; w=min(r['work'],P); pre=P-w
    reqs.append(dict(rid=r['rid'],s=s,e=e,P=P,w=w,pre=pre,store=bool(r.get('learned')),c=r['done']-s))
print('requests in window',len(reqs))
# per-second curve; blocks grow linearly from (pre) to P over [s, done], then flat until e
def blocks(q,t):
    if t<q['s'] or t>=q['e']: return 0
    d=q['e']-RTT
    frac=1 if d<=q['s'] else min(1,(t-q['s'])/(d-q['s']))
    return (q['pre']+q['w']*frac)*LR
ts=[LO+i for i in range(int(HI-LO))]
curve=[]; who=[]
for t in ts:
    act=[(q,blocks(q,t)) for q in reqs if q['s']<=t<q['e']]
    curve.append(100*sum(b for _,b in act)/T); who.append(act)
cs=sorted(curve)
q_=lambda p:cs[min(len(cs)-1,int(p*len(cs)))]
print('running long-range curve: mean %.1f p30 %.1f p50 %.1f p90 %.1f p99 %.1f max %.1f'%(st.mean(curve),q_(.3),q_(.5),q_(.9),q_(.99),max(curve)))
thr=q_(.9)
peak=[i for i,v in enumerate(curve) if v>=thr]
print('peak threshold (p90) %.1f%%, peak seconds %d'%(thr,len(peak)))
def tb(w):
    for lim,name in ((1000,'<1K'),(3000,'1-3K'),(8000,'3-8K'),(16000,'8-16K')):
        if w<lim: return name
    return '>=16K'
def pb(p):
    for lim,name in ((50000,'<50K'),(100000,'50-100K'),(150000,'100-150K')):
        if p<lim: return name
    return '>=150K'
order=['<1K','1-3K','3-8K','8-16K','>=16K']
agg=collections.defaultdict(lambda: collections.Counter())
for q in reqs:
    k=tb(q['w']); agg[k]['n']+=1; agg[k]['work']+=q['w']; agg[k]['pre']+=q['pre']
for i,act in enumerate(who):
    for q,b in act:
        k=tb(q['w']); agg[k]['bs']+=b
        if i in set(peak): pass
pk=set(peak)
for i in peak:
    for q,b in who[i]:
        agg[tb(q['w'])]['bs_peak']+=b
N=len(reqs); W=sum(q['w'] for q in reqs); BS=sum(a['bs'] for a in agg.values()); BP=sum(a['bs_peak'] for a in agg.values())
print('\ntail bucket | req share | compute(tail tok) share | prefix median | running-LR block-sec share | share at peak (top10% sec) | dur median s')
for k in order:
    a=agg[k]; g=[q for q in reqs if tb(q['w'])==k]
    if not g: continue
    print(f"{k:6s} | {100*a['n']/N:5.1f}% | {100*a['work']/W:5.1f}% | {st.median(q['pre'] for q in g)/1e3:6.0f}K | {100*a['bs']/BS:5.1f}% | {100*a['bs_peak']/BP:5.1f}% | {st.median(q['e']-q['s'] for q in g):5.1f}")
# ratio prefix/tail
print('\nprefix/tail ratio buckets')
def rb(q):
    r=q['pre']/max(q['w'],1)
    for lim,name in ((5,'<5'),(20,'5-20'),(50,'20-50'),(100,'50-100')):
        if r<lim: return name
    return '>=100'
ag2=collections.defaultdict(collections.Counter)
for q in reqs: ag2[rb(q)]['n']+=1; ag2[rb(q)]['work']+=q['w']
for i,act in enumerate(who):
    for q,b in act:
        ag2[rb(q)]['bs']+=b
        if i in pk: ag2[rb(q)]['bp']+=b
for k in ['<5','5-20','20-50','50-100','>=100']:
    a=ag2[k]
    if a['n']: print(f"{k:7s} | req {100*a['n']/N:5.1f}% | compute {100*a['work']/W:5.1f}% | LR block-sec {100*a['bs']/BS:5.1f}% | at peak {100*a['bp']/BP:5.1f}%")
# composition of peak seconds
nn=[len(who[i]) for i in peak]; print('\npeak seconds: running reqs mean %.1f; non-peak mean %.1f'%(st.mean(nn),st.mean(len(who[i]) for i in range(len(who)) if i not in pk)))
json.dump(dict(curve=curve),open('/tmp/peak_curve.json','w'))
