import collections
import gzip
import json
from pathlib import Path

root = Path('/dockerdata/ukv-reap-20260921/trace128-12k-f542/engines/profile')
out = Path('/tmp/trace128-12k-f542-analysis')
out.mkdir(exist_ok=True)
for rank, path in enumerate(sorted(root.glob('*.json.gz'))):
    with gzip.open(path, 'rt') as f:
        data = json.load(f)
    events = data['traceEvents']
    cats = collections.Counter(e.get('cat') for e in events)
    kernels = sorted((e for e in events if e.get('cat') == 'kernel'), key=lambda e:e['ts'])
    reduces = [e for e in kernels if 'cross_device_reduce_2stage' in e['name']]
    steps = [e for e in events if 'ProfilerStep' in e.get('name','') and e.get('ph') == 'X']
    print('\nRANK', rank, path.name, 'metadata', {k:v for k,v in data.items() if k != 'traceEvents'})
    print('categories', cats, 'kernels', len(kernels), 'reduces', len(reduces))
    print('steps', steps)
    print('long reduces', sorted(reduces, key=lambda e:e['dur'], reverse=True)[:6])
    target = max(reduces, key=lambda e:e['dur'])
    ix = kernels.index(target)
    print('target preceding/following kernels', kernels[max(0,ix-12):ix+4])
    keep = [e for e in events if e.get('ph') in ('X','M','s','f')]
    (out / f'rank{rank}.json').write_text(json.dumps({'meta': {k:v for k,v in data.items() if k != 'traceEvents'},'events':keep}))
