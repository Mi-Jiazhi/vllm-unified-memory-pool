#!/usr/bin/env python3
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

PAIRS = [('g1', '28.12.27.89'), ('g2', '28.12.25.24'), ('g3', '28.12.131.123'), ('g4', '28.12.129.138')]
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no', '-p', '36022']

WORKER_CODE = '''
import json, re, sys
from pathlib import Path
tag, g, t_start, t_end = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
d = Path(f'/dockerdata/ukv3m/agentx_repro/runs4p4d/{tag}/pair_{g}/p128/ukv_store_p128')
mfile = d / 'metrics.jsonl'
d_run, d_kv, p_wait = [], [], []
if mfile.exists():
    for line in mfile.open():
        if not line.strip():
            continue
        r = json.loads(line)
        w = r.get('wall', 0.0)
        if t_start <= w < t_end:
            pm, dm = r.get('prefill') or {}, r.get('decode') or {}
            if dm:
                d_run.append(sum(v for k, v in dm.items() if k.startswith('vllm:num_requests_running')))
                d_kv.append(sum(v for k, v in dm.items() if k.startswith('vllm:kv_cache_usage_perc')))
            if pm:
                p_wait.append(sum(v for k, v in pm.items() if k.startswith('vllm:num_requests_waiting_by_reason') and 'capacity' in k))
dlog = (d / 'decode.log').read_text(errors='ignore') if (d / 'decode.log').exists() else ''
sout = len(re.findall(r'UKV D host swap-out:', dlog))
sin = len(re.findall(r'UKV D host swap-in:', dlog))
pre = len(re.findall(r'ukv_preempted', dlog))
acc = [float(x) for x in re.findall(r'Mean acceptance length: ([0-9.]+)', dlog)]
print(json.dumps({
    'd_run': sum(d_run) / max(1, len(d_run)),
    'd_kv': sum(d_kv) / max(1, len(d_kv)),
    'p_wait': sum(p_wait) / max(1, len(p_wait)),
    'sout': sout,
    'sin': sin,
    'pre': pre,
    'acc': sum(acc) / max(1, len(acc)),
}))
'''


def inspect_ukv_run(tag: str, d_pairs: int) -> dict:
    run = Path('/dockerdata/ukv3m/agentx_repro/runs4p4d') / tag
    reqs = [json.loads(line) for line in (run / 'requests.jsonl').open() if line.strip()]
    errs = sum(1 for r in reqs if r.get('status', 200) != 200 or r.get('error'))
    client_txt = (run / 'client.log').read_text(errors='ignore')
    m = re.search(r'PhaseRecordsStats\(phase=CreditPhase\.PROFILING.*?start_ns=(\d+), sent_end_ns=(\d+)', client_txt)
    t0, te = (int(v) / 1e9 for v in m.groups())

    swap_out_tot = swap_in_tot = preempt_tot = 0
    d_runs, d_kvs, p_waits, acc_lens = [], [], [], []
    per_pair_swaps = {}
    for g, host in PAIRS[:d_pairs]:
        res = subprocess.run(
            SSH + [f'root@{host}', '/dockerdata/ukv3m/venv/bin/python', '-', tag, g, str(t0 + 900.0), str(te)],
            input=WORKER_CODE,
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(res.stdout.strip().splitlines()[-1])
        swap_out_tot += info['sout']
        swap_in_tot += info['sin']
        preempt_tot += info['pre']
        per_pair_swaps[g] = f"{info['sout']}/{info['sin']}"
        d_runs.append(info['d_run'])
        d_kvs.append(info['d_kv'])
        p_waits.append(info['p_wait'])
        acc_lens.append(info['acc'])

    return {
        'proxy_errors': errs,
        'd_run_total_900_1800': round(sum(d_runs), 2),
        'd_run_per_d': round(sum(d_runs) / d_pairs, 2),
        'd_kv_avg_pct': round(100.0 * sum(d_kvs) / d_pairs, 2),
        'p_wait_direct_sum': round(sum(p_waits), 2),
        'swap_out': swap_out_tot,
        'swap_in': swap_in_tot,
        'per_pair_swaps': per_pair_swaps,
        'ukv_preempted': preempt_tot,
        'mean_accept_len': round(sum(acc_lens) / len(acc_lens), 3),
    }


def inspect_pr53592_run(case_dir: Path) -> dict:
    client_txt = (case_dir / 'client.log').read_text(errors='ignore')
    m = re.search(r'PhaseRecordsStats\(phase=CreditPhase\.PROFILING.*?start_ns=(\d+), sent_end_ns=(\d+)', client_txt)
    t0, te = (int(v) / 1e9 for v in m.groups())
    mfile = case_dir / 'metrics.jsonl'
    d_runs, d_kvs, p_waits = [], [], []
    if mfile.exists():
        for line in mfile.open():
            if not line.strip():
                continue
            r = json.loads(line)
            w = r.get('wall', 0.0)
            if t0 + 900.0 <= w < te:
                insts = r.get('instances') or {}
                dr = dk = pw = 0.0
                d_cnt = 0
                for name, im in insts.items():
                    if not im:
                        continue
                    if name.startswith('d'):
                        dr += sum(v for k, v in im.items() if k.startswith('vllm:num_requests_running'))
                        dk += sum(v for k, v in im.items() if k.startswith('vllm:kv_cache_usage_perc'))
                        d_cnt += 1
                    elif name.startswith('p'):
                        pw += sum(v for k, v in im.items() if k.startswith('vllm:num_requests_waiting_by_reason') and 'capacity' in k)
                if d_cnt > 0:
                    d_runs.append(dr)
                    d_kvs.append(dk / d_cnt)
                    p_waits.append(pw)
    preempts = 0
    acc = []
    for lf in (case_dir / 'parts').glob('d*_r0.log'):
        txt = lf.read_text(errors='ignore')
        preempts += len(re.findall(r'preempt', txt, re.I))
        acc.extend(float(x) for x in re.findall(r'Mean acceptance length: ([0-9.]+)', txt))
    return {
        'd_run_total_900_1800': round(sum(d_runs) / max(1, len(d_runs)), 2),
        'd_run_per_d': round((sum(d_runs) / max(1, len(d_runs))) / 4.0, 2),
        'd_kv_avg_pct': round(100.0 * sum(d_kvs) / max(1, len(d_kvs)), 2),
        'p_wait_sum': round(sum(p_waits) / max(1, len(p_waits)), 2),
        'mean_accept_len': round(sum(acc) / max(1, len(acc)), 3),
    }


out = {}
for tag, dp in [
    ('ukvhg16_nixlspec_8nic_5p3d_p320_r2_20261117', 3),
    ('ukvhg16_nixlspec_8nic_5p3d_p384_20261117', 3),
    ('ukvhg16_nixlspec_8nic_4p4d_p320_20261117', 4),
    ('ukvhg16_nixlspec_8nic_4p4d_p384_20261117', 4),
]:
    out[tag] = inspect_ukv_run(tag, dp)

for c in ('pr53592_nixl_4p4d_base_p320', 'pr53592_nixl_4p4d_base_p384'):
    out[c] = inspect_pr53592_run(Path('/dockerdata/ukv3m/agentx_repro/runs12n/pr53592_nixl_4p4d_gate2_20261117') / c)

print(json.dumps(out, indent=2))
