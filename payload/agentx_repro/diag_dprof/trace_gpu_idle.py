import gzip, json, re, sys, collections
STEP = re.compile(r'execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)')
ev = [e for e in json.load(gzip.open(sys.argv[1]))['traceEvents'] if e.get('ph') == 'X']
steps = sorted((e['ts'], e['ts']+e['dur'], e['tid']) for e in ev if e.get('cat')=='user_annotation' and STEP.fullmatch(e.get('name','')) and int(STEP.fullmatch(e['name']).group(2))==0)
n = len(steps); main = collections.Counter(t for *_, t in steps).most_common(1)[0][0]
gsteps = sorted((e['ts'], e['ts']+e['dur']) for e in ev if e.get('cat')=='gpu_user_annotation' and STEP.fullmatch(e.get('name','')))
lo, hi = gsteps[0][0], max(b for _, b in gsteps)
ks = sorted((e['ts'], e['ts']+e['dur'], e['name']) for e in ev if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset') and lo <= e['ts'] <= hi)
gaps = []; end = ks[0][1]; prevname = ks[0][2]
for s, t, nm in ks[1:]:
    if s > end + 5: gaps.append((end, s, prevname, nm))
    if t > end: end, prevname = t, nm
mainev = sorted([e for e in ev if e['tid']==main and e.get('cat') in ('python_function','cpu_op','cuda_runtime')], key=lambda e:(e['ts'],-e['dur']))
starts = [e['ts'] for e in mainev]
import bisect
def short(nm):
    m = re.match(r'^(.*?)\((\d+)\): (.*)$', nm)
    if not m: return nm[:45]
    p,l,f = m.groups(); i=p.rfind('vllm/'); return f"{p[i+5:] if i>=0 else p.rsplit('/',1)[-1]}:{f}"
def active(t):
    # innermost main-thread events covering t (scan back limited)
    i = bisect.bisect_right(starts, t); cov=[]
    j = i-1; scanned=0
    while j >= 0 and scanned < 200000:
        e = mainev[j]
        if e['ts'] + e['dur'] >= t: cov.append(e)
        j -= 1; scanned += 1
        if len(cov) > 60: break
    cov.sort(key=lambda e: e['ts'])
    names = [short(e['name']) for e in cov if 'vllm/' in e['name'] or 'built-in' in e['name'] or e.get('cat')!='python_function']
    return ' > '.join(names[-3:]) if names else '<main thread idle/outside trace>'
agg = collections.Counter(); cnt = collections.Counter()
for a, b, pn, nn in gaps:
    k = active((a+b)/2)
    agg[k] += b-a; cnt[k] += 1
tot = sum(b-a for a,b,*_ in gaps)
print(f'GPU idle gaps >5us: {tot/n/1e3:.3f} ms/step over {n} steps')
for k,v in agg.most_common(15): print(f'  {v/n/1e3:7.3f} ms/step x{cnt[k]/n:5.1f}  main thread in: {k}')
