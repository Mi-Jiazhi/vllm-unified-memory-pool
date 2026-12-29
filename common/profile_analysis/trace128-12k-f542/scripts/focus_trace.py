import json
from pathlib import Path

root = Path('/tmp/trace128-12k-f542-analysis')
base = 7648528932558.526
for rank in range(4):
    d = json.loads((root / f'rank{rank}.json').read_text())
    ev = d['events']
    kernels = sorted([e for e in ev if e.get('cat')=='kernel'], key=lambda e:e['ts'])
    reduces = [e for e in kernels if 'cross_device_reduce_2stage' in e['name']]
    target = reduces[174]
    print('\nRANK',rank,'baseTime',d['meta']['baseTimeNanoseconds'],'target ordinal',174)
    def show(e):
        print(f"{(e['ts']-base)/1000:10.3f} {(e.get('dur',0))/1000:9.3f} {e.get('cat',''):20s} {str(e.get('tid','')):8s} {e.get('name','')[:220]}",e.get('args',{}) if e.get('cat') in ('cuda_runtime','cuda_driver') else '')
    for e in ev:
        if e.get('cat')=='user_annotation' and 'ProfilerStep' in e['name']:
            show(e)
    print('reduce targets')
    for e in reduces[172:178]: show(e)
    print('target preceding kernels')
    ix=kernels.index(target)
    for e in kernels[ix-6:ix+3]:show(e)
    print('runtime graph launches')
    for e in ev:
        if e.get('cat') in ('cuda_runtime','cuda_driver') and 0 < e['ts']-base < 90000 and ('Graph' in e['name'] or e.get('dur',0)>1000):show(e)
    print('long cpu/python events near stall')
    for e in sorted(ev,key=lambda e:e.get('ts',0)):
        if e.get('cat') in ('cpu_op','python_function') and e.get('dur',0)>10000 and e['ts']<base+90000 and e['ts']+e['dur']>base:show(e)
