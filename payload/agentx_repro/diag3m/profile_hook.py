#!/usr/bin/env python3
"""Torch-profile one cold 64K prefill on P (run as a run_case_3m.py hook).

Warmup: one cold 64K prompt through the proxy. Then POST P /start_profile, one
more cold 64K prompt (P's --profiler-config max_iterations stops after the
configured number of engine steps), POST /stop_profile. Writes CASE_DIR/profile.json.
"""

import json
import os
import random
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROXY, P_URL = os.environ['PROXY_URL'], os.environ['P_URL']
rng = random.Random(97)


def post(url, body=None, timeout=1800):
    data = json.dumps(body).encode() if body is not None else b''
    request = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'}, method='POST')
    with OPENER.open(request, timeout=timeout) as response:
        return response.read()


def cold(length):
    tokens = [rng.randrange(1000, 100000) for _ in range(length)]
    start = time.time()
    post(f'{PROXY}/v1/completions', {'model': 'dsv4-flash', 'prompt': tokens, 'max_tokens': 1, 'temperature': 0})
    return {'tokens': length, 'start': start, 'end': time.time()}


rows = {'warmup': cold(65536)}
post(f'{P_URL}/start_profile')
rows['profiled'] = cold(65536)
time.sleep(5)
try:
    post(f'{P_URL}/stop_profile', timeout=600)
except Exception as exc:  # already stopped by max_iterations
    rows['stop_profile'] = repr(exc)
time.sleep(60)  # traces are written asynchronously
with open(os.path.join(os.environ.get('CASE_DIR', '.'), 'profile.json'), 'w') as sink:
    json.dump(rows, sink, indent=1)
print(rows)
