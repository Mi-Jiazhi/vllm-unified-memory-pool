import gzip, json, re, sys, collections
STEP = re.compile(r'execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)')
def load(p):
    ev = json.load(gzip.open(p))['traceEvents']
    g = sorted((e['ts'], e['ts']+e['dur']) for e in ev if e.get('cat')=='gpu_user_annotation' and STEP.fullmatch(e.get('name','')) and int(STEP.fullmatch(e['name']).group(2))==0)
    n = len([e for e in ev if e.get('cat')=='user_annotation' and STEP.fullmatch(e.get('name','')) and int(STEP.fullmatch(e['name']).group(2))==0])
    lo, hi = g[0][0], max(b for _, b in g)
    t = collections.Counter(); c = collections.Counter()
    for e in ev:
        if e.get('cat') == 'kernel' and lo <= e['ts'] and e['ts']+e['dur'] <= hi:
            k = re.sub(r'<.*', '', e['name'])[:70]; t[k] += e['dur']; c[k] += 1
    return {k: (round(t[k]/n/1e3, 3), round(c[k]/n, 1)) for k in t}
runs = dict(a.split('=') for a in sys.argv[1:])
data = {k: load(v) for k, v in runs.items()}
keys = set().union(*data.values())
rows = []
for k in keys:
    v = {r: data[r].get(k, (0.0, 0.0)) for r in runs}
    rows.append((max(abs(v['m3'][0] - v['native'][0]), abs(v['g4'][0] - v['native'][0])), k, v))
rows.sort(reverse=True)
out = [{'kernel': k, **v} for _, k, v in rows[:20]]
out.append({'kernel': '合计（全部 kernel）', **{r: (round(sum(x[0] for x in data[r].values()), 3), round(sum(x[1] for x in data[r].values()), 1)) for r in runs}})
print(json.dumps(out))
