#!/usr/bin/env python3
"""Minimal prefill micro-probe against a live P instance (/v1/completions, max_tokens=1).

Tests:
1) Serial cold prefill: 16K, 64K, 128K (warmup 1x, cold 3x)
2) Serial prefix-reuse multi-turn: 64K seed, then 3 turns (+6K, +6K, +6K)
3) Concurrent prefill (pipeline-filled): concurrency=4 x 8 requests of 32K fresh tokens
   and concurrency=4 x 8 requests of (64K shared prefix + 6K fresh suffix)
"""
import concurrent.futures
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
MODEL = os.environ.get('SERVED_MODEL') or os.environ.get('MAIN_SERVED_MODEL', 'dsv4-flash')


def _tokens(rng: random.Random, count: int) -> list:
    return [rng.randrange(1000, 100000) for _ in range(count)]


def _prefill(tokens: list) -> dict:
    body = json.dumps({'model': MODEL, 'prompt': tokens, 'max_tokens': 1, 'temperature': 0}).encode()
    req = urllib.request.Request(f'{P_URL}/v1/completions', data=body, headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter()
    with OPENER.open(req, timeout=1800) as resp:
        reply = json.loads(resp.read())
    return {'seconds': time.perf_counter() - t0, 'prompt_tokens': reply['usage']['prompt_tokens']}


def _metrics() -> dict:
    with OPENER.open(f'{P_URL}/metrics', timeout=10) as resp:
        text = resp.read().decode()
    out = {}
    for line in text.splitlines():
        if line.startswith(('vllm:prefix_cache_hits_total', 'vllm:prefix_cache_queries_total',
                            'vllm:external_prefix_cache_hits_total', 'vllm:external_prefix_cache_queries_total')):
            k = line.split('{')[0].split(' ')[0]
            out[k] = out.get(k, 0.0) + float(line.rsplit(' ', 1)[1])
    return out


def main() -> None:
    rng = random.Random(int(os.environ.get('BENCH_SEED', '1234')))
    result = {'p_url': P_URL, 'warmup': [], 'cold': {}, 'warm_prefix': {}, 'multi_turn': [], 'concurrent': {}}

    # 1. Warmup + Serial Cold (exact same sequence as bench_prefill_chunk.py for comparability)
    for length in (16384, 65536, 131072):
        result['warmup'].append({'tokens': length, **_prefill(_tokens(rng, length))})
    for length in (16384, 65536, 131072):
        runs = [_prefill(_tokens(rng, length))['seconds'] for _ in range(3)]
        result['cold'][str(length)] = {
            'runs_s': runs,
            'median_s': statistics.median(runs),
            'range_pct': 100 * (max(runs) - min(runs)) / statistics.median(runs),
        }

    # 2. Warm prefix: 64K + 6K x 3
    prefix = _tokens(rng, 65536)
    seed = _prefill(prefix)
    runs = [_prefill(prefix + _tokens(rng, 6000))['seconds'] for _ in range(3)]
    result['warm_prefix'] = {
        'prefix_seed_s': seed['seconds'],
        'runs_s': runs,
        'median_s': statistics.median(runs),
        'range_pct': 100 * (max(runs) - min(runs)) / statistics.median(runs),
    }

    # 3. 4-turn growing conversation: 32K -> 40K -> 48K -> 56K -> 64K
    conv = _tokens(rng, 32768)
    for turn in range(5):
        if turn > 0:
            conv = conv + _tokens(rng, 8192)
        m0 = _metrics()
        r = _prefill(conv)
        m1 = _metrics()
        result['multi_turn'].append({
            'turn': turn,
            'tokens': len(conv),
            'seconds': r['seconds'],
            'gpu_hit_delta': m1.get('vllm:prefix_cache_hits_total', 0) - m0.get('vllm:prefix_cache_hits_total', 0),
            'ext_hit_delta': m1.get('vllm:external_prefix_cache_hits_total', 0) - m0.get('vllm:external_prefix_cache_hits_total', 0),
        })

    # 4. Concurrent pipeline-filled prefill: 8 requests of 32K tokens at concurrency 4 (= 32 full 8K chunks = 262,144 tokens)
    c_prompts = [_tokens(rng, 32768) for _ in range(8)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        latencies = [x['seconds'] for x in ex.map(_prefill, c_prompts)]
    wall = time.perf_counter() - t0
    total_tok = 8 * 32768
    result['concurrent']['c4_8x32k_cold'] = {
        'wall_s': wall,
        'tok_per_s': total_tok / wall,
        'latencies_s': latencies,
        'median_lat_s': statistics.median(latencies),
    }

    # 5. Concurrent warm prefix: 8 requests of (64K shared prefix + 8K unique suffix) at concurrency 4 (= 65,536 new tokens)
    shared = _tokens(rng, 65536)
    _prefill(shared)
    w_prompts = [shared + _tokens(rng, 8192) for _ in range(8)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        latencies = [x['seconds'] for x in ex.map(_prefill, w_prompts)]
    wall = time.perf_counter() - t0
    new_tok = 8 * 8192
    result['concurrent']['c4_8x_64k_plus_8k_warm'] = {
        'wall_s': wall,
        'new_tok_per_s': new_tok / wall,
        'latencies_s': latencies,
        'median_lat_s': statistics.median(latencies),
    }

    out_path = os.path.join(CASE, 'probe_prefill.json')
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
