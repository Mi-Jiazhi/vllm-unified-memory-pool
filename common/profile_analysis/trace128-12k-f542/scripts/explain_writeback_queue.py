import bisect
import collections
import json
from pathlib import Path

ROOT = Path('/dockerdata/vllm-unified-memory-pool/profile_analysis/trace128-12k-f542')
BASE = 7648528932558.526
events = json.loads(Path('/tmp/trace128-12k-f542-analysis/rank0.json').read_text())['events']
runtime = sorted((e for e in events if e.get('cat') in ('cuda_runtime', 'cuda_driver')), key=lambda e: e['ts'])
gpu = sorted((e for e in events if e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')), key=lambda e: e['ts'])
python = sorted((e for e in events if e.get('cat') == 'python_function'), key=lambda e: e['ts'])
corr = {e['args']['correlation']: e for e in runtime if 'correlation' in e.get('args', {})}
out = []

def emit(*values):
    out.append(' '.join(str(v) for v in values))

def show(e):
    args = {k: v for k, v in e.get('args', {}).items() if k in ('correlation', 'External id', 'stream', 'bytes', 'Python parent id', 'Python id')}
    emit(f"{(e['ts'] - BASE) / 1000:12.6f}", f"{e.get('dur', 0) / 1000:10.6f}", e.get('cat'), e.get('tid'), e['name'], args)

def host(e):
    return corr.get(e.get('args', {}).get('correlation'), {})

emit('CATEGORIES', collections.Counter(e.get('cat') for e in events))
copies = [e for e in gpu if 'ukv_writeback_copy_pages' in e['name'] and host(e).get('tid') == 2113931712]
delays = sorted((e['ts'] - host(e)['ts'] - host(e)['dur']) / 1000 for e in copies)
emit('COPY_COUNT', len(copies), 'QUEUE_MS_MIN_MEDIAN_MAX', delays[0], delays[len(delays)//2], delays[-1])
emit('COPY_QUEUE_GT_1MS', sum(d > 1 for d in delays), 'GT_3MS', sum(d > 3 for d in delays))
emit('COPY_GPU_US_MIN_MEDIAN_MAX', min(e['dur'] for e in copies), sorted(e['dur'] for e in copies)[len(copies)//2], max(e['dur'] for e in copies))
for e in events:
    if e.get('ph') == 'X' and e.get('cat') not in ('python_function', 'kernel', 'cuda_runtime', 'cuda_driver', 'gpu_memcpy', 'gpu_memset'):
        if any(s in e['name'].lower() for s in ('sync', 'wait', 'event')):
            show(e)

windows = [(-112.376510, 8.212717), (-36.378075, 8.177118), (181.823217, 3.965267), (215.109375, 3.538036)]
for start, duration in windows:
    end = BASE + (start + duration) * 1000
    emit('\nRETIRE_WINDOW', start, duration)
    targets = [e for e in copies if BASE + (start-1)*1000 < e['ts'] < end]
    for copy in targets:
        launch = host(copy)
        emit('TARGET_COPY'); show(launch); show(copy)
        emit('BACKGROUND_SUBMISSIONS_PRECEDING_COPY')
        for e in runtime:
            if e['tid'] == 2113931712 and launch['ts']-250 < e['ts'] < launch['ts']+launch['dur']+1:
                if e['name'] != 'cudaEventQuery': show(e)
        emit('MAIN_AND_GROUP_GPU_FINISH_NEAR_COPY')
        near = sorted((e for e in gpu if copy['ts']-200 < e['ts']+e.get('dur', 0) < copy['ts']+50), key=lambda e: e['ts']+e.get('dur', 0))
        for e in near: show(e)
        emit('GROUP_HOST_SYNCS_FINISH_BEFORE_SUBMISSION')
        syncs = [e for e in runtime if e['tid'] == 1682941504 and e['name'] == 'cudaEventSynchronize' and e['ts']+e['dur'] < launch['ts']]
        for e in sorted(syncs, key=lambda e:e['ts']+e['dur'])[-2:]: show(e)
        emit('MAIN_CPU_CALLS_AROUND_SUBMISSION_AND_GPU_START')
        for e in python:
            if any(s in e['name'] for s in ('arm_native', 'submit_prepared_writeback', 'submit_prepared_plan', 'cuda_graph.py', 'retire_native', 'flashmla.py')):
                if launch['ts']-1000 < e['ts'] < copy['ts']+50 and e.get('dur', 0) > 0:
                    show(e)
        emit('MAIN_GRAPH_LAUNCHES_EARLIER_THAN_SUBMISSION')
        graphs = [e for e in runtime if e['name'] == 'cudaGraphLaunch' and e['ts'] < launch['ts']]
        for graph in graphs[-3:]:
            show(graph)
            work = [e for e in gpu if e.get('args', {}).get('correlation') == graph.get('args', {}).get('correlation')]
            if work:
                show(work[0]); show(max(work, key=lambda e:e['ts']+e['dur']))

emit('\nMAIN_ARM_RECORDS')
arms = [e for e in python if '<built-in method arm_native' in e['name']]
for arm in arms[:24]:
    show(arm)
    for e in runtime:
        if e['tid'] == arm['tid'] and arm['ts'] <= e['ts'] <= arm['ts'] + arm['dur'] and e['name'] == 'cudaEventRecord': show(e)
emit('\nFIRST_30_COPY_SUBMISSIONS_AND_GROUP_SYNC_COMPLETIONS')
for copy in copies[:30]:
    launch = host(copy)
    syncs = [e for e in runtime if e['tid'] == 1682941504 and e['name'] == 'cudaEventSynchronize' and e['ts']+e['dur'] < launch['ts']]
    emit('COPY', (launch['ts']-BASE)/1000, 'GPU', (copy['ts']-BASE)/1000, 'QUEUE_MS', (copy['ts']-launch['ts']-launch['dur'])/1000,
         'LATEST_GROUP_SYNC_END', (max(syncs, key=lambda e:e['ts']+e['dur'])['ts'] + max(syncs, key=lambda e:e['ts']+e['dur'])['dur']-BASE)/1000 if syncs else None)
    show(copy)

emit('\nINFERRED_MAIN_EVENT_PREFIX_COMPLETION')
arm_records = []
for arm in arms:
    records = [e for e in runtime if e['tid'] == arm['tid'] and arm['ts'] <= e['ts'] <= arm['ts'] + arm['dur'] and e['name'] == 'cudaEventRecord']
    for record in records:
        preceding = [e for e in gpu if e['tid'] == 23 and host(e).get('tid') == arm['tid'] and host(e)['ts'] < record['ts']]
        if preceding:
            last = max(preceding, key=lambda e:e['ts']+e['dur'])
            arm_records.append((record, last))
for copy in copies:
    launch = host(copy)
    delay = (copy['ts']-launch['ts']-launch['dur'])/1000
    if delay < 1:
        continue
    earlier = [(record, last) for record, last in arm_records if record['ts'] < launch['ts'] and last['ts']+last['dur'] <= copy['ts']]
    if earlier:
        record, last = max(earlier, key=lambda pair:pair[1]['ts']+pair[1]['dur'])
        emit('COPY_HOST_MS', (launch['ts']-BASE)/1000, 'COPY_GPU_MS', (copy['ts']-BASE)/1000, 'QUEUE_MS', delay,
             'NEAREST_COMPLETED_ARM_HOST_MS', (record['ts']-BASE)/1000, 'MAIN_PREFIX_END_MS', (last['ts']+last['dur']-BASE)/1000,
             'GAP_TO_COPY_US', copy['ts']-last['ts']-last['dur'])
        show(last)
emit('\nEARLY_CPU_LAYERS_AND_GPU_GROUPING')
for e in python:
    if -155 < (e['ts']-BASE)/1000 < -130 and (e['name'].endswith(': forward_mqa') or '<built-in method submit_prepared_writeback' in e['name']):
        show(e)
for e in runtime:
    if e['tid'] == 1682941504 and e['name'] == 'cudaEventSynchronize' and -155 < (e['ts']-BASE)/1000 < -130:
        show(e)

emit('\nMAIN_EVENT_GRAPH_PREFIX_DETAIL')
for arm in arms:
    records = [e for e in runtime if e['tid'] == arm['tid'] and arm['ts'] <= e['ts'] <= arm['ts'] + arm['dur'] and e['name'] == 'cudaEventRecord']
    for record in records:
        if not (-44 < (record['ts']-BASE)/1000 < -36 or -119 < (record['ts']-BASE)/1000 < -112):
            continue
        show(record)
        preceding = [e for e in gpu if host(e).get('tid') == arm['tid'] and host(e)['ts'] < record['ts']]
        for last in sorted(preceding, key=lambda e:e['ts']+e['dur'])[-3:]:
            emit('PREFIX_GPU_END_MS', (last['ts']+last['dur']-BASE)/1000, 'NAME', last['name'][:120], 'HOST_TS_MS', (host(last)['ts']-BASE)/1000, 'STREAM', last['tid'])
        graphs = [e for e in runtime if e['tid'] == arm['tid'] and e['name'] == 'cudaGraphLaunch' and e['ts'] < record['ts']]
        if graphs:
            graph = graphs[-1]
            show(graph)
            work = [e for e in gpu if e.get('args', {}).get('correlation') == graph['args']['correlation']]
            if work:
                last = max(work, key=lambda e:e['ts']+e['dur'])
                emit('PREVIOUS_GRAPH_END_MS', (last['ts']+last['dur']-BASE)/1000)

path = ROOT / 'writeback-queue-evidence.txt'
path.write_text('\n'.join(out) + '\n')
print(path)
print('\n'.join(out[:5]))
