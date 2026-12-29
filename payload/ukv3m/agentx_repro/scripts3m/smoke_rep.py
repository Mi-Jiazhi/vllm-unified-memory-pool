#!/usr/bin/env python3
"""Repeated store-hit recall trials for one P/D deployment (run as a run_case_3m.py hook).

Each trial builds its own ~21K-token record list (seed, asked record), sends it
once cold, resets P's GPU prefix cache, and resends it so P loads the prefix
from the Mooncake store. Both answers must name the asked record's color.

Env: SMOKE_TRIALS (default 10), SMOKE_RECORDS (default 1400).
Writes smoke_rep.json into CASE_DIR; exits 1 when any answer is wrong.
"""

import json
import os
import random
import sys
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROXY = os.environ['PROXY_URL']
P_URL = os.environ['P_URL']
MODEL = 'dsv4-flash'
COLORS = ['红色', '橙色', '黄色', '绿色', '青色', '蓝色', '紫色', '黑色', '白色', '灰色', '棕色', '粉色']


def _request(url: str, body: dict = None, timeout: float = 900.0) -> str:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'},
                                     method='POST' if data is not None else 'GET')
    with OPENER.open(request, timeout=timeout) as response:
        return response.read().decode()


def _store_hits() -> float:
    total = 0.0
    for line in _request(f'{P_URL}/metrics').splitlines():
        if line.startswith('vllm:external_prefix_cache_hits_total'):
            total += float(line.rsplit(' ', 1)[1])
    return total


def _chat(content: str) -> dict:
    body = {'model': MODEL, 'messages': [{'role': 'user', 'content': content}], 'max_tokens': 4096,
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
    return {'content': text.strip(), 'reasoning': reasoning[:600], 'usage': usage,
            'seconds': round(time.time() - start, 2)}


def main() -> None:
    trials = int(os.environ.get('SMOKE_TRIALS', '10'))
    count = int(os.environ.get('SMOKE_RECORDS', '1400'))
    results, failures = [], []
    for trial in range(trials):
        rng = random.Random(1000 + trial)
        colors = [rng.choice(COLORS) for _ in range(count)]
        asked = rng.randrange(count // 4, count - 10)
        text = '\n'.join(f'第{i}条记录：编号为{i}的箱子的颜色是{colors[i]}。' for i in range(count))
        question = f'{text}\n\n问题：第{asked}条记录中箱子的颜色是什么？只回答颜色。'
        first = _chat(question)
        time.sleep(20)
        _request(f'{P_URL}/reset_prefix_cache', {})
        time.sleep(2)
        before = _store_hits()
        again = _chat(question)
        hits = _store_hits() - before
        expected = colors[asked]
        neighbors = {k: colors[k] for k in range(asked - 2, asked + 3)}
        entry = {'trial': trial, 'asked': asked, 'expected': expected, 'neighbors': neighbors,
                 'first': first, 'again': again, 'store_hits': hits}
        for name, answer in (('first', first), ('again', again)):
            ok = expected in answer['content']
            entry[f'{name}_ok'] = ok
            if not ok:
                failures.append(f'trial{trial}_{name}')
        results.append(entry)
        print(f"trial {trial}: asked {asked} expected {expected} first={first['content']!r} "
              f"again={again['content']!r} store_hits={hits:.0f}", flush=True)
    summary = {'trials': trials, 'records': count,
               'first_wrong': sum(not r['first_ok'] for r in results),
               'again_wrong': sum(not r['again_ok'] for r in results)}
    path = os.path.join(os.environ.get('CASE_DIR', '.'), 'smoke_rep.json')
    with open(path, 'w', encoding='utf-8') as sink:
        json.dump({'summary': summary, 'trials': results, 'failures': failures}, sink,
                  ensure_ascii=False, indent=2)
    print('SUMMARY:', json.dumps(summary))
    print('FAILURES:', failures)
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
