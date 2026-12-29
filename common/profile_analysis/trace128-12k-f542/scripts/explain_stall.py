import json
from pathlib import Path
root = Path('/tmp/trace128-12k-f542-analysis')
base = 7648528932558.526
for rank in range(4):
    data=json.loads((root/f'rank{rank}.json').read_text())
    events=data['events']
    def show(e):
        print(f"{(e['ts']-base)/1000:9.3f} {e.get('dur',0)/1000:9.3f} {e.get('cat',''):18s} {str(e.get('tid','')):8s} {e.get('name','')}")
    steps=sorted([e for e in events if e.get('cat')=='user_annotation' and 'ProfilerStep' in e['name']],key=lambda e:e['ts'])
    step=steps[2]
    main=step['tid']
    graph=next(e for e in sorted(events,key=lambda e:e.get('ts',0)) if e.get('cat')=='cuda_runtime' and e['name']=='cudaGraphLaunch' and e['ts']>=step['ts'])
    target=next(e for e in sorted(events,key=lambda e:e.get('ts',0)) if e.get('cat')=='kernel' and 'cross_device_reduce_2stage' in e['name'] and e['args'].get('correlation')==graph['args']['correlation'])
    print('\nRANK',rank,'THIRD STEP / FIRST GRAPH / FIRST REDUCE')
    for e in (step,graph,target):show(e)
    prep=[e for e in events if e.get('cat')=='python_function' and 'prepare_unified_kv_writeback_step' in e['name'] and step['ts']<=e['ts']<graph['ts']]
    for e in prep:show(e)
    if rank==1:
        stall=next(e for e in events if e.get('cat')=='python_function' and e['name']=='<string>(1): <lambda>' and base<e['ts']<base+90000 and e['dur']>60000)
        print('STALL ARGS',stall.get('args'))
        print('STALL ANCESTORS (narrow first)')
        ancestors=[e for e in events if e.get('cat')=='python_function' and e['tid']==main and e['ts']<=stall['ts'] and e['ts']+e.get('dur',0)>=stall['ts']+stall['dur']]
        for e in sorted(ancestors,key=lambda e:e['dur'])[:15]:show(e)
        print('STALL CHILDREN')
        children=[e for e in events if e.get('cat') in ('python_function','cpu_op','cuda_runtime','cuda_driver','overhead') and e['tid']==main and stall['ts']<=e['ts']<=stall['ts']+stall['dur']]
        for e in sorted(children,key=lambda e:e['ts']):show(e)
        print('EVENTS AT STALL BOUNDARIES')
        for e in sorted(events,key=lambda e:e.get('ts',0)):
            if e.get('cat') in ('python_function','cpu_op','cuda_runtime','cuda_driver','overhead') and e['tid']==main and ((stall['ts']-80<=e['ts']<=stall['ts']+80) or (stall['ts']+stall['dur']-80<=e['ts']<=stall['ts']+stall['dur']+80)):show(e)
        print('ALL THREAD EVENTS DURING STALL, duration >= 5ms')
        for e in events:
            if e.get('ph')=='X' and e.get('dur',0)>5000 and e['ts']<stall['ts']+stall['dur'] and e['ts']+e['dur']>stall['ts'] and e.get('cat')!='kernel':show(e)
