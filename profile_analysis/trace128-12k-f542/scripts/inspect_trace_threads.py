import collections
import json
from pathlib import Path

root = Path('/tmp/trace128-12k-f542-analysis')
out = Path('/dockerdata/vllm-unified-memory-pool/profile_analysis/trace128-12k-f542/thread-evidence.txt')
base = 7648528932558.526
lines = []
def p(*args):
    lines.append(' '.join(str(x) for x in args))
for rank in range(4):
    events = json.loads((root/f'rank{rank}.json').read_text())['events']
    p('\nRANK',rank)
    for e in events:
        if e.get('ph')=='M' and e.get('name') in ('thread_name','thread_sort_index'):
            p(e)
    runtime = [e for e in events if e.get('cat') in ('cuda_runtime','cuda_driver') and e.get('ph')=='X']
    by_thread = collections.defaultdict(list)
    for e in runtime:by_thread[e['tid']].append(e)
    for tid, rows in by_thread.items():
        total=collections.Counter()
        count=collections.Counter()
        for e in rows:total[e['name']]+=e['dur'];count[e['name']]+=1
        p('THREAD',tid,'count',len(rows),'runtime sums ms',[(n,round(v/1000,3),count[n]) for n,v in total.most_common(10)])
    retires = sorted([e for e in events if e.get('cat')=='python_function' and ('<built-in method retire_native' in e['name'] or '<built-in method wait_staging_both_readers_done' in e['name'])],key=lambda e:e['ts'])
    p('RETIRE TOTAL count',len(retires),'duration_ms',sum(e['dur'] for e in retires)/1000)
    for e in sorted(retires,key=lambda e:e['dur'],reverse=True)[:15]:
        p('RETIRE',round((e['ts']-base)/1000,6),round(e['dur']/1000,6),'end',round((e['ts']+e['dur']-base)/1000,6),'args',e.get('args'))
    if rank==0:
        p('RANK0 CPU OPS BY BACKGROUND THREAD')
        for tid in by_thread:
            if tid==443974:continue
            cats=collections.Counter(e['name'] for e in events if e.get('cat')=='cpu_op' and e['tid']==tid)
            p(tid,cats.most_common(15))
        p('RANK0 RETIRE ALL',[(round((e['ts']-base)/1000,3),round(e['dur']/1000,3)) for e in retires])
out.write_text('\n'.join(lines)+'\n')
print(out)
