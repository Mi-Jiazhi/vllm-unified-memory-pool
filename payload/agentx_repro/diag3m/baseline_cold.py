#!/usr/bin/env python3
"""Unloaded reference for the per-step timing run: serial cold prompts through
the proxy (P prefill + D handoff, max_tokens=1). Writes CASE_DIR/baseline.json
with each request's wall start / end, so the step records of this phase can be
separated from the AgentX ones."""

import json
import os
import random
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROXY = os.environ['PROXY_URL']
rng = random.Random(4321)
rows = []
for length in (65536, 65536, 65536, 131072, 131072):
    tokens = [rng.randrange(1000, 100000) for _ in range(length)]
    body = json.dumps({'model': 'dsv4-flash', 'prompt': tokens, 'max_tokens': 1, 'temperature': 0}).encode()
    request = urllib.request.Request(f'{PROXY}/v1/completions', data=body, headers={'Content-Type': 'application/json'})
    start = time.time()
    try:
        with OPENER.open(request, timeout=1800) as response:
            response.read()
        ok = True
    except Exception as exc:
        ok = repr(exc)
    rows.append({'tokens': length, 'start': start, 'end': time.time(), 'ok': ok})
    print(rows[-1], flush=True)
with open(os.path.join(os.environ.get('CASE_DIR', '.'), 'baseline.json'), 'w') as sink:
    json.dump(rows, sink, indent=1)
