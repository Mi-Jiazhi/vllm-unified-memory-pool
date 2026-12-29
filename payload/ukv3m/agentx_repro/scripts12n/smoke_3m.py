#!/usr/bin/env python3
"""Correctness and prefix-reuse smoke for one P/D deployment (run as a run_case_3m.py hook).

Checks, through the proxy (P prefill -> D decode):
  short_fact     a short question answered correctly
  long_recall    a ~9K-token record list, one record asked for; sent twice, the
                 second time P must reuse the prefix (local cache or store)
  store_hit      a ~20K-token prompt; then P's GPU prefix cache is reset and the
                 prompt resent: P must load the prefix from the Mooncake store
Writes smoke.json into CASE_DIR; exits 1 when a check fails.
"""

import json
import os
import random
import re
import sys
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROXY = os.environ['PROXY_URL']
P_URL = os.environ['P_URL']
MODEL = os.environ.get('MAIN_SERVED_MODEL', 'dsv4-flash')
COLORS = ['红色', '橙色', '黄色', '绿色', '青色', '蓝色', '紫色', '黑色', '白色', '灰色', '棕色', '粉色']


def _request(url: str, body: dict = None, timeout: float = 900.0):
    data = json.dumps(body).encode() if body is not None else None
    # The store-hit check resets P_URL's cache, so every check must run on that P.
    headers = {'Content-Type': 'application/json', 'X-PD-Route': os.environ.get('SMOKE_ROUTE', '0,0')}
    request = urllib.request.Request(url, data=data, headers=headers,
                                     method='POST' if data is not None else 'GET')
    with OPENER.open(request, timeout=timeout) as response:
        return response.read().decode()


def _metrics() -> dict:
    out = {}
    for line in _request(f'{P_URL}/metrics').splitlines():
        if line.startswith(('vllm:prefix_cache_queries_total', 'vllm:prefix_cache_hits_total',
                            'vllm:external_prefix_cache_queries_total', 'vllm:external_prefix_cache_hits_total',
                            'vllm:prompt_tokens_total')):
            name = line.split('{')[0].split(' ')[0]
            out[name] = out.get(name, 0.0) + float(line.rsplit(' ', 1)[1])
    return out


def _delta(before: dict, after: dict) -> dict:
    return {key.replace('vllm:', ''): after.get(key, 0.0) - before.get(key, 0.0) for key in after}


def _chat(content: str, max_tokens: int = 16384) -> dict:
    """Stream through the proxy; return the answer text and the usage."""
    body = {'model': MODEL, 'messages': [{'role': 'user', 'content': content}], 'max_tokens': max_tokens,
            'temperature': 0, 'stream': True, 'stream_options': {'include_usage': True}}
    start = time.time()
    raw = _request(f'{PROXY}/v1/chat/completions', body)
    text, reasoning, usage = '', '', None
    for line in raw.splitlines():
        if not line.startswith('data: ') or line == 'data: [DONE]':
            continue
        chunk = json.loads(line[6:])
        if chunk.get('usage'):
            usage = chunk['usage']
        for choice in chunk.get('choices', []):
            delta = choice.get('delta') or {}
            text += delta.get('content') or ''
            reasoning += delta.get('reasoning_content') or delta.get('reasoning') or ''
    return {'content': text.strip(), 'reasoning_chars': len(reasoning), 'usage': usage,
            'seconds': round(time.time() - start, 2)}


def _records(seed: int, count: int) -> tuple:
    rng = random.Random(seed)
    colors = [rng.choice(COLORS) for _ in range(count)]
    lines = [f'第{i}条记录：编号为{i}的箱子的颜色是{colors[i]}。' for i in range(count)]
    return '\n'.join(lines), colors


def main() -> None:
    results = {}
    failures = []

    results['short_fact'] = _chat('法国的首都是哪座城市？只回答城市名。')
    if not re.search(r'巴黎|Paris', results['short_fact']['content']):
        failures.append('short_fact')

    text, colors = _records(7, 600)
    question = f'{text}\n\n问题：第377条记录中箱子的颜色是什么？只回答颜色。'
    before = _metrics()
    first = _chat(question)
    second = _chat(question)
    results['long_recall'] = {'first': first, 'second': second, 'expected': colors[377]}
    after_first = _metrics()
    results['long_recall']['P_delta_total'] = _delta(before, after_first)
    for name, answer in (('first', first), ('second', second)):
        if colors[377] not in answer['content']:
            failures.append(f'long_recall_{name}')
    # Unified KV P restores a prefix only after D finishes, so the reuse may come from the store.
    reused = sum(results['long_recall']['P_delta_total'].get(key, 0)
                 for key in ('prefix_cache_hits_total', 'external_prefix_cache_hits_total'))
    if reused <= 0:
        failures.append('long_recall_no_reuse')

    text, colors = _records(11, 1400)
    question = f'{text}\n\n问题：第1001条记录中箱子的颜色是什么？只回答颜色。'
    base = _chat(question)
    # Store writes are asynchronous (Unified KV exports at finalize/restore).
    time.sleep(20)
    try:
        reset = _request(f'{P_URL}/reset_prefix_cache', {})
    except Exception as exc:
        reset = f'reset failed: {exc}'
        failures.append('store_hit_reset_failed')
    time.sleep(2)
    before = _metrics()
    again = _chat(question)
    delta = _delta(before, _metrics())
    prompt_tokens = (again.get('usage') or {}).get('prompt_tokens') or 0
    results['store_hit'] = {'first': base, 'again': again, 'expected': colors[1001], 'reset': reset[:200],
                            'P_delta': delta, 'prompt_tokens': prompt_tokens}
    if colors[1001] not in again['content']:
        failures.append('store_hit_answer')
    store_hits = delta.get('external_prefix_cache_hits_total', 0)
    if not prompt_tokens or store_hits < 0.5 * prompt_tokens:
        failures.append(f'store_hit_low({store_hits:.0f}/{prompt_tokens})')

    results['failures'] = failures
    path = os.path.join(os.environ.get('CASE_DIR', '.'), 'smoke.json')
    with open(path, 'w', encoding='utf-8') as sink:
        json.dump(results, sink, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in results.items()}, ensure_ascii=False)[:4000])
    print('FAILURES:', failures)
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
