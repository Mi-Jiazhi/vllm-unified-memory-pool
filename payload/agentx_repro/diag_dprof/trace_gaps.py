import gzip, json, re, sys, collections
STEP = re.compile(r'execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)')
for p in sys.argv[1:]:
    ev = json.load(gzip.open(p))['traceEvents']
    g = sorted((e['ts'], e['ts']+e['dur']) for e in ev if e.get('cat')=='gpu_user_annotation' and STEP.fullmatch(e.get('name','')) and int(STEP.fullmatch(e['name']).group(2))==0)
    n = len([e for e in ev if e.get('cat')=='user_annotation' and STEP.fullmatch(e.get('name','')) and int(STEP.fullmatch(e['name']).group(2))==0])
    lo, hi = g[0][0], max(b for _, b in g)
    ks = sorted((e['ts'], e['ts']+e['dur'], re.sub(r'<.*|\(.*', '', e['name'])[:45]) for e in ev if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset') and lo <= e['ts'] <= hi)
    agg = collections.Counter(); cnt = collections.Counter(); end = ks[0][1]; prev = ks[0][2]; tot = 0
    for s, t, nm in ks[1:]:
        if s > end + 3:
            agg[(prev, nm)] += s - end; cnt[(prev, nm)] += 1; tot += s - end
        if t > end: end, prev = t, nm
    print(p.split('/')[1], f'gaps total {tot/n/1e3:.2f} ms/step')
    for k, v in agg.most_common(6): print(f'   {v/n/1e3:6.3f} ms x{cnt[k]/n:5.1f}  {k[0]} -> {k[1]}')
