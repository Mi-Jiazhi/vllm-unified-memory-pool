import collections
import json
from pathlib import Path

dest=Path('/dockerdata/vllm-unified-memory-pool/profile_analysis/trace128-12k-f542')
ev=json.loads(Path('/tmp/trace128-12k-f542-analysis/rank0.json').read_text())['events']
base=7648528932558.526
rt=sorted([e for e in ev if e.get('cat') in ('cuda_runtime','cuda_driver')],key=lambda e:e['ts'])
cor={e['args']['correlation']:e for e in rt if 'correlation' in e.get('args',{})}
gpu=sorted([e for e in ev if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset')],key=lambda e:e['ts'])
retires=sorted([e for e in ev if e.get('cat')=='python_function' and '<built-in method retire_native' in e['name']],key=lambda e:e['ts'])
out=[]
def p(*args):out.append(' '.join(str(a) for a in args))
counts=collections.Counter(e['name'] for e in ev if e.get('cat')=='python_function' and any(s in e['name'] for s in ('submit_prepared','submit_plan','submit_native','arm_native')))
p('SUBMISSION COUNTS',counts)
windows=[]
for start in [-36.378075,-112.376510,181.823217,215.109375]:
    r=min(retires,key=lambda e:abs((e['ts']-base)/1000-start))
    a=r['ts'];b=a+r['dur']
    p('\nRETIRE',f'{(a-base)/1000:.6f}',f'{r["dur"]/1000:.6f}','end',f'{(b-base)/1000:.6f}')
    row={'start_ms':(a-base)/1000,'duration_ms':r['dur']/1000,'end_ms':(b-base)/1000}
    for tid in (1682941504,2113931712):
        subset=[e for e in gpu if e['ts']<b and e['tid'] in (18847,409) and cor.get(e.get('args',{}).get('correlation'),{}).get('tid')==tid]
        last=max(subset,key=lambda e:e['ts']+e['dur'])
        p('LATEST GPU work launched by',tid,last['name'],'start',f'{(last["ts"]-base)/1000:.6f}','end',f'{(last["ts"]+last["dur"]-base)/1000:.6f}','to_return_ms',f'{(b-last["ts"]-last["dur"])/1000:.6f}')
        row[str(tid)+'_last_gpu_end_ms']=(last['ts']+last['dur']-base)/1000
    for e in gpu:
        host=cor.get(e.get('args',{}).get('correlation'),{})
        if host.get('tid')==2113931712 and 'ukv_writeback_copy_pages' in e['name'] and a-1000<e['ts']<b:
            p('COPY host_queue',f'{(host["ts"]-base)/1000:.6f}','gpu_start',f'{(e["ts"]-base)/1000:.6f}','gpu_duration_us',e['dur'],'queue_delay_ms',f'{(e["ts"]-host["ts"]-host["dur"])/1000:.6f}')
    for e in rt:
        if e['tid']==1682941504 and e['name']=='cudaEventSynchronize' and e['ts']<b and e['ts']+e['dur']>a:
            p('GROUP_SYNC',f'{(e["ts"]-base)/1000:.6f}',f'{e["dur"]/1000:.6f}','end',f'{(e["ts"]+e["dur"]-base)/1000:.6f}')
    windows.append(row)
(dest/'retire-summary.json').write_text(json.dumps(windows,indent=2))
(dest/'retire-summary.txt').write_text('\n'.join(out)+'\n')
print('\n'.join(out))
