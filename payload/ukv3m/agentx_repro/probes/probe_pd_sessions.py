#!/usr/bin/env python3
"""Minimal PD handoff + multi-turn session probe through the front proxy (/v1/completions).

Reproduces the closed-loop PD interaction (handoff + warm release + store export + store reload):
1) 8 concurrent 3-turn sessions (turn 0: 32K prompt + 256 gen; turn 1: +6K + 256 gen; turn 2: +6K + 256 gen)
   at concurrency 8 (4 per P in 2P2D, or 8 on 1P1D).
"""
import concurrent.futures
import json
import os
import random
import statistics
import time
import urllib.request
import uuid

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROXY_URL = os.environ['PROXY_URL']
CASE = os.environ.get('CASE_DIR', '.')
MODEL = os.environ.get('SERVED_MODEL') or os.environ.get('MAIN_SERVED_MODEL', 'dsv4-flash')


def _tokens(rng: random.Random, count: int) -> list:
    return [rng.randrange(1000, 100000) for _ in range(count)]


def _stream_completion(tokens: list, max_tokens: int, session_id: str) -> dict:
    body = json.dumps({
        'model': MODEL,
        'prompt': tokens,
        'max_tokens': max_tokens,
        'ignore_eos': True,
        'temperature': 0,
        'stream': True,
        'stream_options': {'include_usage': True},
    }).encode()
    headers = {
        'Content-Type': 'application/json',
        'x-dynamo-session-id': session_id,
        'x-correlation-id': session_id,
    }
    req = urllib.request.Request(f'{PROXY_URL}/v1/completions', data=body, headers=headers)
    t0 = time.perf_counter()
    ttft = None
    out_tokens = 0
    with OPENER.open(req, timeout=1800) as resp:
        for raw_line in resp:
            line = raw_line.decode('utf-8', errors='replace').strip()
            if not line.startswith('data: '):
                continue
            payload = line[6:]
            if payload == '[DONE]':
                break
            obj = json.loads(payload)
            choices = obj.get('choices') or []
            if choices and (choices[0].get('text') or ''):
                if ttft is None:
                    ttft = time.perf_counter() - t0
            usage = obj.get('usage')
            if usage and usage.get('completion_tokens'):
                out_tokens = usage['completion_tokens']
    total = time.perf_counter() - t0
    if ttft is None:
        ttft = total
    return {'ttft_s': ttft, 'total_s': total, 'decode_s': total - ttft, 'out_tokens': out_tokens}


def _run_session(idx: int) -> dict:
    rng = random.Random(9000 + idx)
    sid = f'sess-{idx:03d}-{uuid.uuid4().hex[:8]}'
    prompt = _tokens(rng, 32768)
    turns = []
    for t in range(3):
        if t > 0:
            # Append simulated assistant response + user follow-up (6144 tokens)
            prompt = prompt + _tokens(rng, 6144)
        res = _stream_completion(prompt, 256, sid)
        res['turn'] = t
        res['prompt_tokens'] = len(prompt)
        turns.append(res)
    return {'session_idx': idx, 'turns': turns}


def main() -> None:
    num_sessions = int(os.environ.get('PROBE_SESSIONS', '16'))
    concurrency = int(os.environ.get('PROBE_CONCURRENCY', '8'))
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        sessions = list(ex.map(_run_session, range(num_sessions)))
    wall = time.perf_counter() - t0
    all_turns = [t for s in sessions for t in s['turns']]
    t0_ttft = [s['turns'][0]['ttft_s'] for s in sessions]
    later_ttft = [t['ttft_s'] for s in sessions for t in s['turns'][1:]]
    total_out = sum(t['out_tokens'] for t in all_turns)
    summary = {
        'num_sessions': num_sessions,
        'concurrency': concurrency,
        'wall_s': wall,
        'output_tok_per_s': total_out / wall,
        'req_per_s': len(all_turns) / wall,
        'turn0_ttft_median_s': statistics.median(t0_ttft),
        'turn0_ttft_mean_s': statistics.mean(t0_ttft),
        'later_ttft_median_s': statistics.median(later_ttft),
        'later_ttft_mean_s': statistics.mean(later_ttft),
        'sessions': sessions,
    }
    out_path = os.path.join(CASE, 'probe_pd_sessions.json')
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != 'sessions'}, indent=2))


if __name__ == '__main__':
    main()
