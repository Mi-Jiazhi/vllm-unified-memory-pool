#!/usr/bin/env python3
"""DRAM-hit probe for P's Mooncake store loads (run as a run_case_3m.py hook).

PLAN_same_step_load_report_20261103 §5.2 (L1). Every round uses fresh prompts:

  A  P idle: seed a ~64K-token prefix X through the proxy (exported to the store
     at its handoff), wait, reset P's GPU prefix cache, then send X + 2K new
     tokens through the proxy (max_tokens 16, temperature 0).
  B  P busy: as A, but first send a cold prompt Y straight to P (four chunks, the
     last one partial so the probe can be admitted next to it) and the probe
     PROBE_B_DELAY_S later.

The prompt is a chat (non-thinking) asking for one record of a list that lies in
X, so the answer checks the loaded KV. After each probe the same prompt is sent
again without a reset (GPU hit) and the two outputs are compared.

Env (run_case_3m.py): PROXY_URL, P_URL, CASE_DIR. Optional: PROBE_ROUNDS (5),
PROBE_SCENARIOS (AB), PROBE_PREFIX_TOKENS (65536), PROBE_NEW_TOKENS (2048),
PROBE_COLD_TOKENS (28672), PROBE_B_DELAY_S (2.0), PROBE_EXPORT_WAIT_S (20),
PROBE_SEED (1103).
Writes CASE_DIR/probes.jsonl (one line per request) and CASE_DIR/probe.json;
exits 1 when a check fails.
"""

import json
import os
import random
import sys
import threading
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROXY = os.environ['PROXY_URL']
P_URL = os.environ['P_URL']
CASE_DIR = os.environ.get('CASE_DIR', '.')
MODEL = 'dsv4-flash'
COLORS = ['红色', '橙色', '黄色', '绿色', '青色', '蓝色', '紫色', '黑色', '白色', '灰色', '棕色', '粉色']
ROUNDS = int(os.environ.get('PROBE_ROUNDS', '5'))
SCENARIOS = os.environ.get('PROBE_SCENARIOS', 'AB')
PREFIX_TOKENS = int(os.environ.get('PROBE_PREFIX_TOKENS', '65536'))
NEW_TOKENS = int(os.environ.get('PROBE_NEW_TOKENS', '2048'))
COLD_TOKENS = int(os.environ.get('PROBE_COLD_TOKENS', '28672'))
B_DELAY_S = float(os.environ.get('PROBE_B_DELAY_S', '2.0'))
EXPORT_WAIT_S = float(os.environ.get('PROBE_EXPORT_WAIT_S', '20'))
SEED = int(os.environ.get('PROBE_SEED', '1103'))
LOG_PATTERNS = ('Failed to get Mooncake', 'load error', 'Load error', 'invalid block', 'UKV_FAULT',
                'connector faulted', 'Traceback')
_records_lock = threading.Lock()


def _request(url: str, body: dict = None, timeout: float = 1800.0) -> str:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'},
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


def _emit(record: dict) -> None:
    with _records_lock, open(os.path.join(CASE_DIR, 'probes.jsonl'), 'a', encoding='utf-8') as sink:
        sink.write(json.dumps(record, ensure_ascii=False) + '\n')


def _tokenize_chat(content: str) -> list:
    body = {'model': MODEL, 'messages': [{'role': 'user', 'content': content}], 'add_generation_prompt': True,
            'chat_template_kwargs': {'thinking': False}}
    return json.loads(_request(f'{P_URL}/tokenize', body))['tokens']


def _tokenize_text(text: str) -> list:
    return json.loads(_request(f'{P_URL}/tokenize', {'model': MODEL, 'prompt': text}))['tokens']


def _records(rng: random.Random, count: int) -> tuple:
    colors = [rng.choice(COLORS) for _ in range(count)]
    return [f'第{i}条记录：编号为{i}的箱子的颜色是{colors[i]}。' for i in range(count)], colors


def _chat_content(tag: str, lines: list, target: int) -> str:
    records = '\n'.join(lines)
    return (f'会话{tag}：以下是一批箱子的颜色记录。\n{records}\n\n'
            f'问题：第{target}条记录中箱子的颜色是什么？只回答颜色。')


def _tokens_per_record() -> float:
    lines, _ = _records(random.Random(0), 200)
    return len(_tokenize_text('\n'.join(lines))) / 200


def _build_probe(tag: str, rng: random.Random, per_record: float) -> dict:
    """Chat token ids; X is all but the last NEW_TOKENS and holds the asked record."""
    count = int((PREFIX_TOKENS + NEW_TOKENS) / per_record) + 20
    lines, colors = _records(rng, count)
    target = rng.randrange(count // 8, count // 2)
    tokens = _tokenize_chat(_chat_content(tag, lines, target))
    excess = len(tokens) - PREFIX_TOKENS - NEW_TOKENS
    if excess > 0:
        lines = lines[:count - int(excess / per_record)]
        tokens = _tokenize_chat(_chat_content(tag, lines, target))
    return {'tokens': tokens, 'num_prefix': len(tokens) - NEW_TOKENS, 'expected': colors[target],
            'target': target}


def _build_cold(tag: str, rng: random.Random) -> list:
    lines, _ = _records(rng, COLD_TOKENS // 10)
    tokens = _tokenize_text(f'冷请求{tag}：以下记录无需回答。\n' + '\n'.join(lines))
    assert len(tokens) >= COLD_TOKENS, (len(tokens), COLD_TOKENS)
    return tokens[:COLD_TOKENS]


def _stream(tokens: list, max_tokens: int) -> dict:
    """Completion through the proxy (P prefill -> D decode); times and text."""
    body = {'model': MODEL, 'prompt': tokens, 'max_tokens': max_tokens, 'temperature': 0, 'stream': True,
            'stream_options': {'include_usage': True}}
    data = json.dumps(body).encode()
    request = urllib.request.Request(f'{PROXY}/v1/completions', data=data,
                                     headers={'Content-Type': 'application/json'}, method='POST')
    t_send = time.time()
    t_first = None
    text, usage = '', None
    with OPENER.open(request, timeout=1800.0) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith('data: ') or line == 'data: [DONE]':
                continue
            chunk = json.loads(line[6:])
            if chunk.get('usage'):
                usage = chunk['usage']
            for choice in chunk.get('choices', []):
                piece = choice.get('text') or ''
                if piece and t_first is None:
                    t_first = time.time()
                text += piece
    t_done = time.time()
    return {'t_send': round(t_send, 4), 't_first': round(t_first, 4) if t_first else None,
            't_done': round(t_done, 4), 'ttft': round(t_first - t_send, 3) if t_first else None,
            'text': text, 'usage': usage}


def _direct_cold(tokens: list, out: dict) -> None:
    """Cold prompt straight to P (no handoff), so only P computes it."""
    body = {'model': MODEL, 'prompt': tokens, 'max_tokens': 1, 'temperature': 0}
    out['t_send'] = round(time.time(), 4)
    try:
        _request(f'{P_URL}/v1/completions', body)
    except Exception as exc:  # noqa: BLE001
        out['error'] = repr(exc)
    out['t_done'] = round(time.time(), 4)


def _seed_and_reset(scenario: str, index: int, probe: dict) -> None:
    seed = _stream(probe['tokens'][:probe['num_prefix']], 16)
    _emit({'scenario': scenario, 'round': index, 'kind': 'seed', 'n_prompt': probe['num_prefix'], **seed})
    time.sleep(EXPORT_WAIT_S)
    _request(f'{P_URL}/reset_prefix_cache', {})
    time.sleep(2)


def _probe(scenario: str, index: int, probe: dict, extra: dict) -> dict:
    before = _metrics()
    result = _stream(probe['tokens'], 16)
    result['P_delta'] = _delta(before, _metrics())
    result['answer_ok'] = probe['expected'] in result['text']
    record = {'scenario': scenario, 'round': index, 'kind': 'probe', 'n_prompt': len(probe['tokens']),
              'n_prefix': probe['num_prefix'], 'expected': probe['expected'], **extra, **result}
    _emit(record)
    time.sleep(3)
    before = _metrics()
    ref = _stream(probe['tokens'], 16)
    ref['P_delta'] = _delta(before, _metrics())
    ref['answer_ok'] = probe['expected'] in ref['text']
    _emit({'scenario': scenario, 'round': index, 'kind': 'ref', 'n_prompt': len(probe['tokens']), **ref})
    record['ref'] = ref
    record['same_as_ref'] = ref['text'] == result['text']
    return record


def run_round(scenario: str, index: int, rng: random.Random, per_record: float) -> dict:
    tag = f'{scenario}{index}-{rng.getrandbits(48):012x}'
    probe = _build_probe(tag, rng, per_record)
    _seed_and_reset(scenario, index, probe)
    if scenario == 'A':
        return _probe(scenario, index, probe, {})
    cold_tokens = _build_cold(tag, rng)
    cold: dict = {}
    thread = threading.Thread(target=_direct_cold, args=(cold_tokens, cold))
    thread.start()
    time.sleep(B_DELAY_S)
    record = _probe(scenario, index, probe, {'n_cold': len(cold_tokens)})
    thread.join()
    _emit({'scenario': scenario, 'round': index, 'kind': 'cold', 'n_prompt': len(cold_tokens), **cold})
    record['cold'] = cold
    return record


def _log_errors() -> dict:
    counts = {}
    path = os.path.join(CASE_DIR, 'prefill.log')
    if not os.path.exists(path):
        return {'missing': 1}
    with open(path, errors='ignore') as source:
        for line in source:
            for pattern in LOG_PATTERNS:
                if pattern in line:
                    counts[pattern] = counts.get(pattern, 0) + 1
    return counts


def main() -> None:
    rng = random.Random(SEED)
    per_record = _tokens_per_record()
    results, failures = [], []
    for scenario in SCENARIOS:
        for index in range(ROUNDS):
            record = run_round(scenario, index, rng, per_record)
            results.append(record)
            name = f'{scenario}{index}'
            store_hits = record['P_delta'].get('external_prefix_cache_hits_total', 0)
            local_hits = record['P_delta'].get('prefix_cache_hits_total', 0)
            if store_hits < 0.9 * record['n_prefix']:
                failures.append(f'{name}_no_dram_hit({store_hits:.0f}/{record["n_prefix"]}, local {local_hits:.0f})')
            if not record['answer_ok'] and record['ref']['answer_ok']:
                failures.append(f'{name}_answer')
            if record.get('cold', {}).get('error'):
                failures.append(f'{name}_cold_error')
            print(json.dumps({'probe': name, 'ttft': record['ttft'], 'store_hits': store_hits,
                              'local_hits': local_hits, 'answer_ok': record['answer_ok'],
                              'same_as_ref': record['same_as_ref'], 'text': record['text'][:40]},
                             ensure_ascii=False), flush=True)
    log_errors = _log_errors()
    if any(log_errors.values()):
        failures.append(f'log_errors({log_errors})')
    summary = {
        'failures': failures,
        'log_errors': log_errors,
        'answer_ok': sum(r['answer_ok'] for r in results),
        'ref_answer_ok': sum(r['ref']['answer_ok'] for r in results),
        'same_as_ref': sum(r['same_as_ref'] for r in results),
        'probes': len(results),
        'ttft': {s: [r['ttft'] for r in results if r['scenario'] == s] for s in SCENARIOS},
    }
    with open(os.path.join(CASE_DIR, 'probe.json'), 'w', encoding='utf-8') as sink:
        json.dump(summary, sink, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))
    print('FAILURES:', failures)
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
