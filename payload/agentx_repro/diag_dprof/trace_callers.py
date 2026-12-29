import gzip, json, re, sys, collections
pat = sys.argv[2]
ev = [e for e in json.load(gzip.open(sys.argv[1]))['traceEvents'] if e.get('ph') == 'X' and e.get('cat') in ('python_function','cpu_op','cuda_runtime')]
by = collections.defaultdict(list)
for e in ev: by[e['tid']].append(e)
agg = collections.Counter(); dur = collections.Counter()
def short(n):
    m = re.match(r'^(.*?)\((\d+)\): (.*)$', n)
    if not m: return n[:50]
    p,l,f = m.groups(); i=p.rfind('vllm/'); return f"{p[i+5:] if i>=0 else p.rsplit('/',1)[-1]}:{f}:{l}"
for tid, es in by.items():
    es.sort(key=lambda e:(e['ts'],-e['dur'])); st=[]
    for e in es:
        while st and st[-1]['ts']+st[-1]['dur'] <= e['ts']: st.pop()
        if pat in e['name']:
            fr = [short(x['name']) for x in reversed(st) if 'vllm/' in x['name']][:int(sys.argv[3])]
            k = ' <- '.join(fr); agg[k]+=1; dur[k]+=e['dur']
        st.append(e)
for k,c in agg.most_common(8): print(c, round(dur[k]/1e3,2),'ms total\n   ', k.replace(' <- ', '\n    <- '))
