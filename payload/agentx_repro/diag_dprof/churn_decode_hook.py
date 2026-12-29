#!/usr/bin/env python3
"""Diagnostics only: steady decode batch on D plus continuous request churn.

Reproduces, in ~20 minutes, the long D steps AgentX sees from long-context
requests entering and leaving D (admission, free, worker waits).

CHURN_STEADY cold prompts of CHURN_STEADY_PROMPT random tokens stream through
the proxy (ignore_eos, CHURN_STEADY_MAX_TOKENS) and hold D's base batch; their
token arrival times give the ITL. Once D runs all of them, CHURN_INFLIGHT
workers each keep one cold CHURN_PROMPT-token request in flight (max_tokens
uniform in [CHURN_MIN_TOK, CHURN_MAX_TOK], ignore_eos) and start the next as
soon as one ends, so admissions and frees happen continuously. After every
worker's first request reached D, the client measures CHURN_WINDOW_S seconds
(no profiling), then drops every stream. Writes churn.json into CASE_DIR; the
window is also given in epoch seconds for diag_dstep/analyze_dstep.py and
report_data_q2.py (--t0/--t1).
"""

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
STEADY = int(os.environ.get('CHURN_STEADY', '12'))
STEADY_PROMPT = int(os.environ.get('CHURN_STEADY_PROMPT', '32768'))
STEADY_MAX_TOKENS = int(os.environ.get('CHURN_STEADY_MAX_TOKENS', '32768'))
INFLIGHT = int(os.environ.get('CHURN_INFLIGHT', '4'))
PROMPT = int(os.environ.get('CHURN_PROMPT', '65536'))
MIN_TOK = int(os.environ.get('CHURN_MIN_TOK', '200'))
MAX_TOK = int(os.environ.get('CHURN_MAX_TOK', '1500'))
WINDOW_S = float(os.environ.get('CHURN_WINDOW_S', '600'))
SEED = int(os.environ.get('CHURN_SEED', '4321'))

stop = threading.Event()
steady_arrivals = [[] for _ in range(STEADY)]
churn_records = []
churn_lock = threading.Lock()
errors = []


def _prompt(rng: random.Random, length: int) -> list:
    return [rng.randrange(1000, 100000) for _ in range(length)]


def _stream(tokens: list, max_tokens: int, arrivals: list) -> None:
    body = json.dumps({'model': 'dsv4-flash', 'prompt': tokens, 'max_tokens': max_tokens,
                       'temperature': 0, 'ignore_eos': True, 'stream': True}).encode()
    request = urllib.request.Request(f'{PROXY_URL}/v1/completions', data=body,
                                     headers={'Content-Type': 'application/json'})
    with OPENER.open(request, timeout=7200) as response:
        for line in response:
            if stop.is_set():
                return
            if line.startswith(b'data: {'):
                arrivals.append(time.monotonic())


def _steady(index: int, tokens: list) -> None:
    try:
        _stream(tokens, STEADY_MAX_TOKENS, steady_arrivals[index])
    except Exception as e:  # noqa: BLE001
        if not stop.is_set():
            errors.append(f'steady {index}: {e!r}')
    if not stop.is_set():
        errors.append(f'steady {index} ended early after {len(steady_arrivals[index])} tokens')


def _churn(worker: int) -> None:
    serial = 0
    while not stop.is_set():
        rng = random.Random(SEED * 1000 + worker * 100003 + serial)
        tokens = _prompt(rng, PROMPT)
        max_tokens = rng.randint(MIN_TOK, MAX_TOK)
        record = {'worker': worker, 'serial': serial, 'max_tokens': max_tokens,
                  'start': time.monotonic(), 'arrivals': []}
        with churn_lock:
            churn_records.append(record)
        try:
            _stream(tokens, max_tokens, record['arrivals'])
        except Exception as e:  # noqa: BLE001
            if not stop.is_set():
                errors.append(f'churn {worker}/{serial}: {e!r}')
                time.sleep(5)
        record['end'] = time.monotonic()
        serial += 1


def _d_metric(name: str) -> float:
    with OPENER.open(f'{D_URL}/metrics', timeout=10) as response:
        text = response.read().decode()
    return sum(float(line.rsplit(' ', 1)[1]) for line in text.splitlines()
               if line.startswith(name + '{') or line.startswith(name + ' '))


def _gaps(series, lo: float, hi: float) -> list:
    gaps = []
    for times in series:
        inside = [t for t in times if lo <= t <= hi]
        gaps.extend(1e3 * (b - a) for a, b in zip(inside, inside[1:]))
    return sorted(gaps)


def _stats(gaps: list) -> dict:
    pick = lambda q: round(gaps[min(len(gaps) - 1, int(q * len(gaps)))], 2) if gaps else None  # noqa: E731
    return {'intervals': len(gaps),
            'itl_ms_mean': round(statistics.mean(gaps), 2) if gaps else None,
            'itl_ms_p50': pick(0.5), 'itl_ms_p90': pick(0.9), 'itl_ms_p99': pick(0.99),
            'itl_ms_p999': pick(0.999), 'itl_ms_max': round(gaps[-1], 2) if gaps else None,
            'ms_over_120_per_interval': round(sum(g - 120 for g in gaps if g >= 120) / len(gaps), 3)
            if gaps else None}


def main() -> None:
    rng = random.Random(SEED)
    steady_prompts = [_prompt(rng, STEADY_PROMPT) for _ in range(STEADY)]
    steady_threads = [threading.Thread(target=_steady, args=(i, steady_prompts[i]), daemon=True)
                      for i in range(STEADY)]
    t0 = time.monotonic()
    for thread in steady_threads:
        thread.start()
    result = {'steady': STEADY, 'steady_prompt': STEADY_PROMPT, 'inflight': INFLIGHT,
              'churn_prompt': PROMPT, 'churn_tokens': [MIN_TOK, MAX_TOK], 'window_s': WINDOW_S}
    deadline = t0 + 3600
    while _d_metric('vllm:num_requests_running') < STEADY:
        if time.monotonic() > deadline or errors:
            raise SystemExit(f'D never reached {STEADY} running requests; errors={errors[:3]}')
        time.sleep(2)
    result['steady_running_after_s'] = round(time.monotonic() - t0, 1)

    churn_threads = [threading.Thread(target=_churn, args=(w,), daemon=True) for w in range(INFLIGHT)]
    for thread in churn_threads:
        thread.start()
    while True:
        with churn_lock:
            reached = {r['worker'] for r in churn_records if r['arrivals']}
        if len(reached) >= INFLIGHT:
            break
        if time.monotonic() > deadline or errors:
            raise SystemExit(f'churn requests never reached D; errors={errors[:3]}')
        time.sleep(1)
    result['churn_warm_after_s'] = round(time.monotonic() - t0, 1)

    lo, lo_epoch = time.monotonic(), time.time()
    running = []
    while time.monotonic() - lo < WINDOW_S:
        try:
            running.append(_d_metric('vllm:num_requests_running'))
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5)
    hi, hi_epoch = time.monotonic(), time.time()
    with churn_lock:
        records = list(churn_records)
    stop.set()

    result['window_epoch'] = [round(lo_epoch, 3), round(hi_epoch, 3)]
    result['d_running'] = {'mean': round(statistics.mean(running), 2) if running else None,
                           'min': min(running, default=None), 'max': max(running, default=None)}
    result['steady_itl'] = _stats(_gaps(steady_arrivals, lo, hi))
    result['steady_itl_per_minute'] = [
        _stats(_gaps(steady_arrivals, a, min(hi, a + 60)))['itl_ms_mean']
        for a in [lo + 60 * i for i in range(int((hi - lo) // 60))]]
    first_in = [r['arrivals'][0] for r in records if r['arrivals'] and lo <= r['arrivals'][0] <= hi]
    ended_in = [r for r in records if r.get('end') is not None and lo <= r['end'] <= hi
                and len(r['arrivals']) >= r['max_tokens']]
    ttft = sorted(r['arrivals'][0] - r['start'] for r in records
                  if r['arrivals'] and lo <= r['arrivals'][0] <= hi)
    result['churn'] = {
        'started': len(records), 'admitted_in_window': len(first_in), 'finished_in_window': len(ended_in),
        'admissions_per_min': round(len(first_in) / (hi - lo) * 60, 2),
        'ttft_s_mean': round(statistics.mean(ttft), 2) if ttft else None,
        'ttft_s_max': round(ttft[-1], 2) if ttft else None,
        'itl': _stats(_gaps([r['arrivals'] for r in records], lo, hi))}
    result['steady_tokens'] = [len(times) for times in steady_arrivals]
    result['errors'] = errors
    with open(os.path.join(CASE, 'churn.json'), 'w') as sink:
        json.dump(result, sink, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != 'steady_tokens'}, indent=2))
    if errors:
        raise SystemExit(f'{len(errors)} errors: {errors[:3]}')


if __name__ == '__main__':
    main()
