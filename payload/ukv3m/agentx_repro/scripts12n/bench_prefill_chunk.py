#!/usr/bin/env python3
"""T0 of PLAN_agentx_pro_3modes_2node.md §4.5: serial prefill latency on P.

Requests go straight to P (no kv_transfer_params, max_tokens=1), so the
request time is the prefill time. Every prompt is fresh random token ids.
  warmup      16K / 64K / 128K once each (new chunk shapes JIT-compile TileLang
              kernels; not counted)
  cold        16K / 64K / 128K x 3
  warm_prefix a 65,536-token prefix (a multiple of the 4096 retention
              interval), then 3 x (prefix + 6,000 new tokens)
Also records P / D KV capacity from the startup logs. Writes chunk_bench.json
into CASE_DIR.
"""

import glob
import json
import os
import random
import re
import statistics
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
P_URL = os.environ['P_URL']
CASE = os.environ.get('CASE_DIR', '.')
RNG = random.Random(int(os.environ.get('BENCH_SEED', '1234')))


def _tokens(count: int) -> list:
    return [RNG.randrange(1000, 100000) for _ in range(count)]


def _prefill(tokens: list) -> dict:
    body = json.dumps({'model': 'dsv4-flash', 'prompt': tokens, 'max_tokens': 1, 'temperature': 0}).encode()
    request = urllib.request.Request(f'{P_URL}/v1/completions', data=body, headers={'Content-Type': 'application/json'})
    start = time.perf_counter()
    with OPENER.open(request, timeout=1800) as response:
        reply = json.loads(response.read())
    return {'seconds': time.perf_counter() - start, 'prompt_tokens': reply['usage']['prompt_tokens']}


def _hits() -> float:
    with OPENER.open(f'{P_URL}/metrics', timeout=10) as response:
        text = response.read().decode()
    return sum(float(line.rsplit(' ', 1)[1]) for line in text.splitlines()
               if line.startswith('vllm:prefix_cache_hits_total'))


def _startup(instance: str) -> dict:
    # Remote parts' logs are mirrored into CASE_DIR/parts while they run.
    paths = glob.glob(os.path.join(CASE, 'parts', f'{instance}_r*.log'))
    text = ''.join(open(path, errors='ignore').read() for path in paths)
    return {
        'kv_gib': sorted({float(v) for v in re.findall(r'Available KV cache memory: ([0-9.]+) GiB', text)}),
        'kv_tokens': sorted({int(v.replace(',', '')) for v in re.findall(r'GPU KV cache size: ([0-9,]+) tokens', text)}),
    }


def main() -> None:
    result = {'max_num_batched_tokens': os.environ.get('UKV_MAX_BATCHED_TOKENS', '8192'),
              'layout': os.environ.get('UKV_LAYOUT'), 'warmup': [], 'cold': {}, 'warm_prefix': {}}
    for length in (16384, 65536, 131072):
        result['warmup'].append({'tokens': length, **_prefill(_tokens(length))})
    for length in (16384, 65536, 131072):
        runs = [_prefill(_tokens(length))['seconds'] for _ in range(3)]
        result['cold'][str(length)] = {'runs_s': runs, 'median_s': statistics.median(runs),
                                       'range_pct': 100 * (max(runs) - min(runs)) / statistics.median(runs)}
    prefix = _tokens(65536)
    seed = _prefill(prefix)
    runs, hits = [], []
    for _ in range(3):
        before = _hits()
        runs.append(_prefill(prefix + _tokens(6000))['seconds'])
        hits.append(_hits() - before)
    result['warm_prefix'] = {'prefix_seed_s': seed['seconds'], 'runs_s': runs, 'median_s': statistics.median(runs),
                             'range_pct': 100 * (max(runs) - min(runs)) / statistics.median(runs),
                             'prefix_hit_tokens': hits}
    result['startup'] = {'prefill': _startup('p0'), 'decode': _startup('d0')}
    with open(os.path.join(CASE, 'chunk_bench.json'), 'w') as sink:
        json.dump(result, sink, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
