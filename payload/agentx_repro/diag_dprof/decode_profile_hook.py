#!/usr/bin/env python3
"""Diagnostics only: hold a steady decode batch on D, measure ITL, torch-profile D.

DPROF_N cold prompts of DPROF_PROMPT random tokens stream through the proxy
(ignore_eos, DPROF_MAX_TOKENS). Once D runs all of them, the client records
token arrival times for DPROF_ITL_S seconds, calls D's /start_profile (the
engine stops itself after UKV_D_PROFILER_ITERS steps), waits for the traces,
takes a second ITL window, then drops every stream. Writes decode_profile.json
into CASE_DIR.
"""

import glob
import json
import os
import random
import statistics
import threading
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROXY_URL = os.environ['PROXY_URL']
D_URL = os.environ['D_URL']
CASE = os.environ.get('CASE_DIR', '.')
N = int(os.environ.get('DPROF_N', '24'))
PROMPT = int(os.environ.get('DPROF_PROMPT', '65536'))
# Serial 64K prefills of the whole batch take ~11 min on P; the first request
# must still be decoding when the last one arrives.
MAX_TOKENS = int(os.environ.get('DPROF_MAX_TOKENS', '32768'))
ITL_S = float(os.environ.get('DPROF_ITL_S', '60'))
TRACE_DIR = os.environ.get('UKV_D_PROFILER_DIR', '')
RNG = random.Random(int(os.environ.get('DPROF_SEED', '4321')))

stop = threading.Event()
arrivals = [[] for _ in range(N)]
errors = []


def _stream(index: int, tokens: list) -> None:
    body = json.dumps({'model': 'dsv4-flash', 'prompt': tokens, 'max_tokens': MAX_TOKENS,
                       'temperature': 0, 'ignore_eos': True, 'stream': True}).encode()
    request = urllib.request.Request(f'{PROXY_URL}/v1/completions', data=body,
                                     headers={'Content-Type': 'application/json'})
    try:
        with OPENER.open(request, timeout=7200) as response:
            for line in response:
                if stop.is_set():
                    return
                if line.startswith(b'data: {'):
                    arrivals[index].append(time.monotonic())
    except Exception as e:  # noqa: BLE001
        if not stop.is_set():
            errors.append(f'{index}: {e!r}')


def _d_metric(name: str) -> float:
    with OPENER.open(f'{D_URL}/metrics', timeout=10) as response:
        text = response.read().decode()
    return sum(float(line.rsplit(' ', 1)[1]) for line in text.splitlines()
               if line.startswith(name + '{') or line.startswith(name + ' '))


def _post(path: str):
    request = urllib.request.Request(f'{D_URL}{path}', data=b'', method='POST')
    try:
        with OPENER.open(request, timeout=600) as response:
            return response.status
    except Exception as e:  # noqa: BLE001
        return repr(e)


def _itl_window(seconds: float) -> dict:
    start = time.monotonic()
    running = [_d_metric('vllm:num_requests_running')]
    time.sleep(seconds)
    end = time.monotonic()
    running.append(_d_metric('vllm:num_requests_running'))
    gaps = []
    for times in arrivals:
        inside = [t for t in times if start <= t <= end]
        gaps.extend(1e3 * (b - a) for a, b in zip(inside, inside[1:]))
    gaps.sort()
    pick = lambda q: gaps[min(len(gaps) - 1, int(q * len(gaps)))] if gaps else None  # noqa: E731
    return {'seconds': round(end - start, 1), 'd_running': running, 'intervals': len(gaps),
            'itl_ms_mean': round(statistics.mean(gaps), 2) if gaps else None,
            'itl_ms_p50': pick(0.5), 'itl_ms_p90': pick(0.9), 'itl_ms_p99': pick(0.99)}


def main() -> None:
    prompts = [[RNG.randrange(1000, 100000) for _ in range(PROMPT)] for _ in range(N)]
    threads = [threading.Thread(target=_stream, args=(i, prompts[i]), daemon=True)
               for i in range(N)]
    t0 = time.monotonic()
    for thread in threads:
        thread.start()
    result = {'n': N, 'prompt_tokens': PROMPT, 'max_tokens': MAX_TOKENS}
    deadline = t0 + 3600
    while _d_metric('vllm:num_requests_running') < N:
        done = sum(1 for thread in threads if not thread.is_alive())
        if time.monotonic() > deadline or errors or done:
            raise SystemExit(f'D never reached {N} running requests; finished={done} '
                             f'errors={errors[:3]}')
        time.sleep(2)
    result['all_running_after_s'] = round(time.monotonic() - t0, 1)
    time.sleep(10)
    result['itl_before'] = _itl_window(ITL_S)
    if TRACE_DIR:
        before = set(glob.glob(os.path.join(TRACE_DIR, '*')))
        result['start_profile'] = _post('/start_profile')
        time.sleep(30)
        result['stop_profile'] = _post('/stop_profile')
        for _ in range(120):
            new = set(glob.glob(os.path.join(TRACE_DIR, '*'))) - before
            if any(p.endswith('.json.gz') for p in new):
                break
            time.sleep(5)
        time.sleep(20)
        result['traces_a'] = sorted(set(glob.glob(os.path.join(TRACE_DIR, '*'))) - before)
    result['itl_after'] = _itl_window(ITL_S)
    result['tokens_per_request'] = [len(times) for times in arrivals]
    result['errors'] = errors
    stop.set()
    with open(os.path.join(CASE, 'decode_profile.json'), 'w') as sink:
        json.dump(result, sink, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != 'tokens_per_request'}, indent=2))


if __name__ == '__main__':
    main()
