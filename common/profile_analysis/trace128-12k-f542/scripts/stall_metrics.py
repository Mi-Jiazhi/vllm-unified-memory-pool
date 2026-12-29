import collections
import json
from pathlib import Path
root=Path('/tmp/trace128-12k-f542-analysis')
base=7648528932558.526
rows=[]
for rank in range(4):
    d=json.loads((root/f'rank{rank}.json').read_text())
    ev=d['events']
    steps=sorted([e for e in ev if e.get('cat')=='user_annotation' and 'ProfilerStep' in e['name']],key=lambda e:e['ts'])
    graph=next(e for e in sorted(ev,key=lambda e:e.get('ts',0)) if e.get('cat')=='cuda_runtime' and e['name']=='cudaGraphLaunch' and e['ts']>=steps[2]['ts'])
    target=next(e for e in sorted(ev,key=lambda e:e.get('ts',0)) if e.get('cat')=='kernel' and 'cross_device_reduce_2stage' in e['name'] and e['args'].get('correlation')==graph['args']['correlation'])
    prep=next(e for e in ev if e.get('cat')=='python_function' and 'prepare_unified_kv_writeback_step' in e['name'] and steps[2]['ts']<=e['ts']<graph['ts'])
    row={'rank':rank,'step_ms':(steps[2]['ts']-base)/1000,'prepare_start_ms':(prep['ts']-base)/1000,'prepare_dur_ms':prep['dur']/1000,'graph_start_ms':(graph['ts']-base)/1000,'graph_dur_ms':graph['dur']/1000,'reduce_start_ms':(target['ts']-base)/1000,'reduce_dur_ms':target['dur']/1000,'reduce_end_ms':(target['ts']+target['dur']-base)/1000}
    rows.append(row)
    print('\nRANK',rank,'THIRD STEP',row)
    print('prepare all steps',[(round((e['ts']-base)/1000,3),round(e['dur']/1000,3)) for e in ev if e.get('cat')=='python_function' and 'prepare_unified_kv_writeback_step' in e['name']])
    children=[e for e in ev if e.get('cat')=='python_function' and e.get('args',{}).get('Python parent id')==prep['args']['Python id']]
    print('direct children top durations',[(e['name'],e['dur']) for e in sorted(children,key=lambda e:e['dur'],reverse=True)[:8]])
    lambdas=[e for e in children if e['name']=='<string>(1): <lambda>']
    print('lambda calls',len(lambdas),'total_us',sum(e['dur'] for e in lambdas),'max_us',max(e['dur'] for e in lambdas))
    print('last prepare children',[(e['name'],e['ts']-base,e['dur']) for e in sorted(children,key=lambda e:e['ts'])[-28:]])
    if rank==1:
        stall=max(lambdas,key=lambda e:e['dur'])
        row.update(stall_start_ms=(stall['ts']-base)/1000,stall_dur_ms=stall['dur']/1000)
        print('stall precise',stall)
        print('stall children precise',[e for e in ev if e.get('cat')=='python_function' and e.get('args',{}).get('Python parent id')==stall['args']['Python id']])
        print('GPU events during stall',[ (e['cat'],e['name'],e['ts']-base,e['dur']) for e in ev if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset') and e['ts']<stall['ts']+stall['dur'] and e['ts']+e['dur']>stall['ts']])
        print('overhead',[e for e in ev if e.get('cat')=='overhead'])
    print('kernel count / total us',sum(e.get('cat')=='kernel' for e in ev),sum(e.get('dur',0) for e in ev if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset')))
    print('longest reductions',[(e['ts']-base,e['dur']) for e in sorted([e for e in ev if e.get('cat')=='kernel' and 'cross_device_reduce_2stage' in e['name']],key=lambda e:e['dur'],reverse=True)[:3]])
(root/'metrics.json').write_text(json.dumps(rows,indent=2))
