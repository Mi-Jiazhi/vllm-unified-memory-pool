import collections
import json
from pathlib import Path

dest=Path('/dockerdata/vllm-unified-memory-pool/profile_analysis/trace128-12k-f542')
events=json.loads(Path('/tmp/trace128-12k-f542-analysis/rank0.json').read_text())['events']
base=7648528932558.526
runtime=sorted([e for e in events if e.get('cat') in ('cuda_runtime','cuda_driver')],key=lambda e:e['ts'])
by_corr={e['args']['correlation']:e for e in runtime if 'correlation' in e.get('args',{})}
gpu=sorted([e for e in events if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset')],key=lambda e:e['ts'])
retires=sorted([e for e in events if e.get('cat')=='python_function' and '<built-in method retire_native' in e['name']],key=lambda e:e['ts'])
out=[]
def p(*items):out.append(' '.join(str(x) for x in items))
def show(e):
    p(f"{(e['ts']-base)/1000:11.6f} {e.get('dur',0)/1000:10.6f} {e.get('cat',''):15s} tid={str(e['tid']):12s} {e['name'][:200]}",e.get('args',{}))
for tid in (1682941504,2113931712):
    counts=collections.Counter()
    times=collections.Counter()
    streams=collections.Counter()
    for e in gpu:
        host=by_corr.get(e.get('args',{}).get('correlation'))
        if host and host['tid']==tid:
            counts[e['name']]+=1
            times[e['name']]+=e.get('dur',0)
            streams[e['tid']]+=1
    p('THREAD',tid,'GPU_STREAMS',streams)
    for n,c in counts.most_common():p('GPU',c,f'{times[n]/1000:.6f} ms',n)
    p('SAMPLE CPU/GPU pairs')
    for host in [e for e in runtime if e['tid']==tid][:14]:
        show(host)
        for e in gpu:
            if e.get('args',{}).get('correlation')==host['args']['correlation']:show(e)
windows=[(-36.378075,8.177118),(-112.376510,8.212717),(99.609959,10.477214),(120.056229,4.658190),(181.823217,3.965267),(215.109375,3.538036)]
for start,dur in windows:
    a=base+start*1000;b=a+dur*1000
    p('\nRETIRE WINDOW',start,dur,'end',start+dur)
    p('BACKGROUND RUNTIME OVERLAPS')
    for e in runtime:
        if e['tid'] in (1682941504,2113931712) and e['ts']<b+250 and e['ts']+e.get('dur',0)>a-250:
            if e['name']!='cudaEventQuery' or e.get('dur',0)>10:show(e)
    p('BACKGROUND GPU OVERLAPS')
    for e in gpu:
        host=by_corr.get(e.get('args',{}).get('correlation'))
        if host and host['tid'] in (1682941504,2113931712) and e['ts']<b+250 and e['ts']+e.get('dur',0)>a-250:show(e)
    p('MAIN ATTENTION AND REDUCE OVERLAPS')
    for e in gpu:
        if e['ts']<b+50 and e['ts']+e.get('dur',0)>a-50 and any(s in e['name'] for s in ('flash_fwd','ukv_wait_completion','cross_device_reduce')):show(e)
(dest/'thread-gpu-windows.txt').write_text('\n'.join(out)+'\n')
print(dest/'thread-gpu-windows.txt')
