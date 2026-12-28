#!/usr/bin/env python3
"""Static two-P routing replay (diag2_2141): lender own long-range demand under different routing rules."""
import os; os.chdir('/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/agentx_3modes_20261031/data_staged_kv')
import glob,json,statistics as st
LO,HI=1793457553.988,1793459353.988
T=80239; LR=5/256; RTT=5.48
R=[json.loads(l) for f in glob.glob('diag2_2141/hostA_stage0/sched_*.jsonl') for l in open(f) if l.strip()]
reqs=[]
for r in R:
    if 'first_work' not in r or 'done' not in r or r['prompt']<=64: continue
    P=r['prompt']; w=min(r['work'],P); pre=P-w
    ext=[a for a in r['admits'] if a[1]>0]
    hs=ext[0][0] if ext else None
    s=r['first_work']; e=r['done']+RTT
    if e<LO or (hs or s)>HI: continue
    reqs.append(dict(P=P,w=w,pre=pre,hs=hs,s=s,d=r['done'],e=e))
def curve(sel):
    out=[]
    for i in range(int(HI-LO)):
        t=LO+i; tot=0
        for q in sel:
            if q['hs'] is not None and q['hs']<=t<q['s']: tot+=q['pre']*LR
            elif q['s']<=t<q['e']:
                frac=1 if q['d']<=q['s'] else min(1,(t-q['s'])/(q['d']-q['s']))
                tot+=(q['pre']+q['w']*frac)*LR
        out.append(100*tot/T)
    return out
def stats(v):
    s=sorted(v); g=lambda p:s[min(len(s)-1,int(p*len(s)))]
    return f"mean {st.mean(v):5.1f} p50 {g(.5):5.1f} p90 {g(.9):5.1f} p99 {g(.99):5.1f} max {max(v):5.1f}"
W=sum(q['w'] for q in reqs)
ratio=lambda q:q['pre']/max(q['w'],1)
scen=[('all on P1 (today)',lambda q:False),
      ('route tail<3K',lambda q:q['w']<3000),
      ('route ratio>=50',lambda q:ratio(q)>=50),
      ('route ratio>=20',lambda q:ratio(q)>=20),
      ('route ratio>=5',lambda q:ratio(q)>=5)]
print('N requests',len(reqs))
for name,f in scen:
    p1=[q for q in reqs if not f(q)]; p2=[q for q in reqs if f(q)]
    c1=curve(p1)
    print(f"{name:20s} | to P2: req {100*len(p2)/len(reqs):5.1f}% compute {100*sum(q['w'] for q in p2)/W:5.1f}% | P1 own LR(run+held): {stats(c1)}")
# balanced: sort by ratio desc, route until P2 compute share reaches 50%
srt=sorted(reqs,key=ratio,reverse=True); acc=0; p2=set()
for q in srt:
    if acc>=0.5*W: break
    p2.add(id(q)); acc+=q['w']
p1=[q for q in reqs if id(q) not in p2]
thr=min(ratio(q) for q in reqs if id(q) in p2)
print(f"{'balanced 50/50':20s} | ratio cut {thr:.1f} to P2: req {100*len(p2)/len(reqs):5.1f}% compute {100*acc/W:5.1f}% | P1 own LR: {stats(curve(p1))}")
p2l=[q for q in reqs if id(q) in p2]
print(f"{'  (P2 side)':20s} | P2 own LR: {stats(curve(p2l))}")
# random 50/50 split for reference
import random; random.seed(0)
p1r=[q for q in reqs if random.random()<0.5]
print(f"{'random 50/50':20s} | P1 own LR: {stats(curve(p1r))}")
