import json, sys
d=json.load(open(sys.argv[1]))
e=d['engine_core']; print(json.dumps({k:e[k] for k in ('iterations','scheduling_iterations','step_period_ms','batch')}))
print('seg ms/step', e['seg_ms_per_step'])
lg=e['long_gaps']; print('long gaps', lg['count'], 'excess ms/step', lg['share_of_window_ms_per_step'], 'late', lg['sampler_late'])
print('seg per long gap', lg['seg_ms_per_long_gap'])
for n,s in lg['top_stacks'][:int(sys.argv[2]) if len(sys.argv)>2 else 10]: print(n, s[:700])
for k,w in d['workers'].items():
    print(k, 'call', w['execute_model_call_ms'], 'idle', w['execute_model_idle_ms'], 'gpu', w['execute_model_gpu_ms'].get('mean'), 'pp', w['pp_wait_ms'].get('mean'), 'samp', w['sample_call_ms'].get('mean'), 'long', w['long_calls'], w['long_idle'], 'other', w['other_rpcs'], '\n   during', w['during_long_gaps_ms'], '\n   conn', w['conn_ms_per_step'])
    for n,s in w['top_stacks'][:3]: print('     ', n, s[:500])
