import gzip, json, re, sys, collections
STEP = re.compile(r'execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)')
ev = [e for e in json.load(gzip.open(sys.argv[1]))['traceEvents'] if e.get('ph') == 'X']
steps = sorted((e['ts'], e['ts']+e['dur'], e['tid']) for e in ev if e.get('cat')=='user_annotation' and STEP.fullmatch(e.get('name','')) and int(STEP.fullmatch(e['name']).group(2))==0)
lo, hi = steps[0][0], steps[-1][1]; n=len(steps)
main = collections.Counter(t for *_, t in steps).most_common(1)[0][0]
other = [e for e in ev if e['tid'] != main and lo <= e['ts'] <= hi]
print('other-thread tids:', collections.Counter(e['tid'] for e in other).most_common(5))
for tid,_ in collections.Counter(e['tid'] for e in other if e.get('cat')=='cuda_runtime').most_common(2):
    names = collections.Counter(); durs = collections.Counter()
    for e in other:
        if e['tid']==tid: names[(e.get('cat'), e['name'][:60])]+=1; durs[(e.get('cat'), e['name'][:60])]+=e['dur']
    print('tid',tid); [print(f'   {c/n:6.1f}/step {durs[k]/n/1e3:7.3f} ms', k) for k,c in names.most_common(12)]
ms = sorted([e for e in ev if e['tid']==main and lo<=e['ts']<=hi and e.get('cat') in ('python_function','cpu_op','cuda_runtime')], key=lambda e:(e['ts'],-e['dur']))
selft = collections.Counter(); cnt = collections.Counter(); stack=[]
def key(e):
    m = re.match(r'^(.*?)\((\d+)\): (.*)$', e['name'])
    if not m: return e['name'][:60]
    p,l,f = m.groups(); i=p.rfind('vllm/'); return f"{p[i+5:] if i>=0 else p.rsplit('/',1)[-1]}:{f}:{l}"
child = collections.Counter()
for e in ms:
    while stack and stack[-1]['ts']+stack[-1]['dur'] <= e['ts']: stack.pop()
    if stack: child[id(stack[-1])] += e['dur']
    stack.append(e)
for e in ms:
    s = e['dur'] - child[id(e)]
    selft[key(e)] += s; cnt[key(e)] += 1
print('\nmain thread: top self time per step (step mean %.2f ms)' % ((hi-lo)/n/1e3))
for k, v in selft.most_common(25): print(f'  {v/n/1e3:7.3f} ms  x{cnt[k]/n:6.1f}  {k}')
