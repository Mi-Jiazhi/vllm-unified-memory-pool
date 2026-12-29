#!/usr/bin/env python3
"""Microbenchmarks for the PP sampled-token broadcast A/B (V1 / V1 skip / V2).

prefill: per P, SESSIONS closed-loop sessions; each request is the session's
  PREFIX (cached after the first request) + a fresh SUFFIX, max_tokens 1, so
  every engine step is one request's final prefill chunk (the AgentX P shape).
  Reports new-token throughput over the measurement window, client-side and
  from the engine's local_compute prompt-token counter.
decode: per D and concurrency C, C unique PROMPT-token requests with
  MAX_TOKENS ignore_eos outputs launched together; reports aggregate decode
  tok/s and ITL over the window where all C are decoding.

All URLs run concurrently (one instance each); token-id prompts on
/v1/completions, so no tokenizer or reasoning parser is involved.
"""

import argparse
import asyncio
import json
import re
import time

import aiohttp
import numpy as np

MODEL = 'dsv4-flash'
VOCAB = (1000, 100000)
LOCAL_COMPUTE = re.compile(r'^vllm:prompt_tokens_by_source_total\{[^}]*source="local_compute"[^}]*\} ([0-9.e+]+)', re.M)
WAITING = re.compile(r'^vllm:num_requests_waiting\{[^}]*\} ([0-9.e+]+)', re.M)


def tokens(rng: np.random.Generator, n: int) -> list:
    return rng.integers(*VOCAB, size=n).tolist()


async def scrape(session: aiohttp.ClientSession, url: str, pattern: re.Pattern) -> float:
    async with session.get(f'{url}/metrics') as resp:
        return sum(float(v) for v in pattern.findall(await resp.text()))


async def complete(session: aiohttp.ClientSession, url: str, prompt: list, max_tokens: int) -> dict:
    body = {'model': MODEL, 'prompt': prompt, 'max_tokens': max_tokens, 'temperature': 0}
    async with session.post(f'{url}/v1/completions', json=body) as resp:
        resp.raise_for_status()
        return await resp.json()


async def prefill_one(session, url, args, seed):
    rng = np.random.default_rng(seed)
    prefixes = [tokens(rng, args.prefix) for _ in range(args.sessions)]
    t_warm = time.time()
    await asyncio.gather(*(complete(session, url, p + tokens(rng, args.suffix), 1) for p in prefixes))
    warmup_s = time.time() - t_warm
    done = []
    t0 = time.time()
    deadline = t0 + args.duration
    measure_from = t0 + args.skip

    async def loop(prefix):
        while time.time() < deadline:
            start = time.time()
            await complete(session, url, prefix + tokens(rng, args.suffix), 1)
            done.append((start, time.time()))

    async def sample_waiting(out):
        while time.time() < deadline:
            out.append(await scrape(session, url, WAITING))
            await asyncio.sleep(5)

    waiting = []
    lc0 = None

    async def mark_start():
        nonlocal lc0
        await asyncio.sleep(args.skip)
        lc0 = (time.time(), await scrape(session, url, LOCAL_COMPUTE))

    await asyncio.gather(*(loop(p) for p in prefixes), sample_waiting(waiting), mark_start())
    t1 = time.time()
    lc1 = await scrape(session, url, LOCAL_COMPUTE)
    in_window = [e for s, e in done if measure_from <= e <= deadline]
    window = deadline - measure_from
    lat = [e - s for s, e in done if measure_from <= e <= deadline]
    return {
        'url': url, 'warmup_s': round(warmup_s, 1), 'window_s': round(window, 1),
        'requests_in_window': len(in_window),
        'client_new_tok_s': round(len(in_window) * args.suffix / window, 1),
        'engine_local_compute_tok_s': round((lc1 - lc0[1]) / (t1 - lc0[0]), 1),
        'latency_mean_s': round(float(np.mean(lat)), 2) if lat else None,
        'waiting_mean': round(float(np.mean(waiting)), 1) if waiting else None,
    }


async def stream_one(session, url, prompt, max_tokens):
    body = {'model': MODEL, 'prompt': prompt, 'max_tokens': max_tokens, 'temperature': 0,
            'ignore_eos': True, 'stream': True,
            'stream_options': {'include_usage': True, 'continuous_usage_stats': True}}
    marks = []
    async with session.post(f'{url}/v1/completions', json=body) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith('data: ') or line == 'data: [DONE]':
                continue
            usage = json.loads(line[6:]).get('usage')
            if usage and usage.get('completion_tokens'):
                marks.append((time.time(), usage['completion_tokens']))
    return marks


def tokens_at(marks, t):
    n = 0
    for ts, k in marks:
        if ts > t:
            break
        n = k
    return n


async def decode_one(session, url, args, seed):
    rng = np.random.default_rng(seed)
    out = []
    for conc in args.concurrency:
        prompts = [tokens(rng, args.prompt) for _ in range(conc)]
        t_launch = time.time()
        runs = await asyncio.gather(*(stream_one(session, url, p, args.max_tokens) for p in prompts))
        # Window: every request past its first MIN_TOKENS outputs .. first finisher.
        t_a = max(next(ts for ts, k in m if k >= args.min_tokens) for m in runs)
        t_b = min(m[-1][0] for m in runs) - 1.0
        row = {'concurrency': conc, 'prefill_s': round(t_a - t_launch, 1), 'window_s': round(t_b - t_a, 1),
               'min_completion_tokens': min(m[-1][1] for m in runs)}
        if t_b - t_a >= 10:
            gen = sum(tokens_at(m, t_b) - tokens_at(m, t_a) for m in runs)
            row.update(decode_tok_s=round(gen / (t_b - t_a), 1), itl_ms=round(1000 * (t_b - t_a) * conc / gen, 1))
        out.append(row)
    return {'url': url, 'rounds': out}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('prefill', 'decode'))
    parser.add_argument('--url', action='append', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--label', default='')
    parser.add_argument('--sessions', type=int, default=12)
    parser.add_argument('--prefix', type=int, default=49152)
    parser.add_argument('--suffix', type=int, default=8192)
    parser.add_argument('--duration', type=float, default=180)
    parser.add_argument('--skip', type=float, default=20, help='seconds excluded at the window start')
    parser.add_argument('--concurrency', type=int, nargs='+', default=[32, 64])
    parser.add_argument('--prompt', type=int, default=2048)
    parser.add_argument('--max-tokens', type=int, default=3072)
    parser.add_argument('--min-tokens', type=int, default=16)
    args = parser.parse_args()
    timeout = aiohttp.ClientTimeout(total=7200)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as session:
        fn = prefill_one if args.mode == 'prefill' else decode_one
        results = await asyncio.gather(*(fn(session, u, args, 1000 + i) for i, u in enumerate(args.url)))
    record = {'mode': args.mode, 'label': args.label, 'args': vars(args), 'results': results}
    with open(args.out, 'w') as handle:
        json.dump(record, handle, indent=1)
    print(json.dumps(record['results']))


if __name__ == '__main__':
    asyncio.run(main())
