import json, re, glob, datetime as dt
from pathlib import Path
from collections import defaultdict

TZ = dt.timezone(dt.timedelta(hours=8))
ROOT = Path('/dockerdata/agentx_repro/runs')
CASES = {
    'store10': ROOT / 'sweep_store_20261020_1152/ukv_store_p128',
    'store1t60': ROOT / 'sweep_store1t_t60_20261020_1802/ukv_store_p128',
    'fix10': ROOT / 'sweep_ringarena_20261020_2221/ukv_store_p128/ukv_store_p128',
    'fix60': ROOT / 'sweep_ringarena_t60_20261020_2221/ukv_store_p128/ukv_store_p128',
    'off': ROOT / 'sweep_store_20261020_1152/ukv_head_p128',
    'headsr1': ROOT / 'sweep_headsr_t60_20261021_1214/ukv_store_p128/ukv_store_p128',
    'headsr2': ROOT / 'sweep_headsr2_t60_20261021_1403/ukv_store_p128/ukv_store_p128',
    'headsr3': ROOT / 'sweep_headsr3_t60_20261021_1730/ukv_store_p128/ukv_store_p128',
}
# Extra cases: GAP_CASES="name=/abs/case_dir,name2=/abs/case_dir2"
import os as _os
for _item in filter(None, _os.environ.get('GAP_CASES', '').split(',')):
    _name, _path = _item.split('=', 1)
    CASES[_name] = Path(_path)
K = {
    'q': 'vllm:prefix_cache_queries_total',
    'h': 'vllm:prefix_cache_hits_total',
    'eq': 'vllm:external_prefix_cache_queries_total',
    'eh': 'vllm:external_prefix_cache_hits_total',
    'pre': 'vllm:num_preemptions_total',
    'wait_cap': 'vllm:num_requests_waiting_by_reason{engine="0",model_name="dsv4-flash",reason="capacity"}',
    'wait_def': 'vllm:num_requests_waiting_by_reason{engine="0",model_name="dsv4-flash",reason="deferred"}',
    'run': 'vllm:num_requests_running',
    'kv': 'vllm:kv_cache_usage_perc',
}

def resolve(case):
    p = Path(case)
    if (p / 'prefill.log').exists():
        return p
    sub = p / p.name
    return sub

def window(case):
    paths = [case / 'client.log'] + [Path(p) for p in glob.glob(str(case / 'perf_out' / '**' / 'aiperf.log'), recursive=True)]
    text = '\n'.join(p.read_text(errors='ignore') for p in paths if p.exists())
    m = re.search(r'PhaseRecordsStats\(phase=CreditPhase\.PROFILING.*?start_ns=(\d+), sent_end_ns=(\d+), requests_end_ns=(\d+)', text)
    s, e, r = (int(v) / 1e9 for v in m.groups())
    return s, e, r

def metric(p, prefix):
    return sum(v for k, v in p.items() if k.startswith(prefix))

def samples(case):
    out = []
    for line in open(case / 'metrics.jsonl'):
        if not line.strip():
            continue
        r = json.loads(line)
        p = r['prefill']
        if not p:
            continue
        out.append({'wall': r['wall'], **{k: metric(p, v) for k, v in K.items()}})
    return out

def measured_reuse(case):
    """(local + store hits) / queries over the profiling send window."""
    case = resolve(case)
    s, e, _ = window(case)
    inside = [x for x in samples(case) if s <= x['wall'] < e]
    a, b = inside[0], inside[-1]
    return (b['h'] - a['h'] + b['eh'] - a['eh']) / (b['q'] - a['q'])

def records(case):
    prof = glob.glob(str(case / 'perf_out' / '**' / 'profile_export.jsonl'), recursive=True)[0]
    return [json.loads(l) for l in open(prof) if l.strip()]

LINE = re.compile(r' (\d\d)-(\d\d) (\d\d:\d\d:\d\d) \[')
def epoch(line, year=2026):
    m = LINE.search(line)
    if not m:
        return None
    mo, d, c = m.groups()
    h, mi, s = map(int, c.split(':'))
    return dt.datetime(year, int(mo), int(d), h, mi, s, tzinfo=TZ).timestamp()
