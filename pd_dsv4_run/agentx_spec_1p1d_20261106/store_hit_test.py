#!/usr/bin/env python3
"""Does P's MooncakeStore tier hit? Run on a P host: store (store_spec.sh) +
one P (start_spec.sh prefill, knobs from the environment), then the same
~40K-token prompt three times: cold, again after /reset_prefix_cache (only
the store can serve it), and again without a reset (GPU prefix cache).
Prints the prefix-cache and store counter deltas of each step.

Usage: store_hit_test.py OUT_DIR MODEL_PATH
"""

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

out, model = Path(sys.argv[1]), sys.argv[2]
out.mkdir(parents=True, exist_ok=False)
scripts = Path(__file__).resolve().parent
host = subprocess.run("ifconfig bond1 | awk '/inet /{print $2}'", shell=True, capture_output=True,
                      text=True).stdout.strip()
env = dict(os.environ, GROUP_HOSTS=host, MODEL_PATH=model, INST_PORT=os.environ.get('INST_PORT', '8100'),
           INST_BOOTSTRAP_PORT='8998', VLLM_PYTHON='/dockerdata/.vllm_main/bin/python')
url = f"http://127.0.0.1:{env['INST_PORT']}"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
WANTED = ('vllm:prefix_cache_queries_total', 'vllm:prefix_cache_hits_total',
          'vllm:external_prefix_cache_queries_total', 'vllm:external_prefix_cache_hits_total',
          'vllm:mooncake_store_operation_keys_total', 'vllm:prompt_tokens_total')


def metrics() -> dict:
    with opener.open(f'{url}/metrics', timeout=10) as r:
        text = r.read().decode()
    vals = {}
    for line in text.splitlines():
        if line.startswith(WANTED):
            name, _, value = line.rpartition(' ')
            name = name.replace('{engine="0",model_name="dsv4-pro"', '{').replace('{,', '{').replace('{}', '')
            vals[name] = float(value)
    return vals


def post(path: str, body: dict | None = None) -> None:
    req = urllib.request.Request(f'{url}{path}', data=json.dumps(body or {}).encode(),
                                 headers={'Content-Type': 'application/json'})
    with opener.open(req, timeout=1200) as r:
        r.read()


subprocess.run(['bash', str(scripts / 'store_spec.sh'), '--stop'], env=env, check=True)
subprocess.run(['bash', str(scripts / 'store_spec.sh'), str(out / 'store'), '200 GB'], env=env, check=True)
log = (out / 'p0.log').open('w')
p = subprocess.Popen(['bash', str(scripts / 'start_spec.sh'), 'prefill'], env=env, stdout=log,
                     stderr=subprocess.STDOUT, start_new_session=True)
try:
    for _ in range(240):
        try:
            with opener.open(f'{url}/health', timeout=2) as r:
                if r.status == 200:
                    break
        except OSError:
            pass
        if p.poll() is not None:
            raise SystemExit(f'P exited: {p.returncode}')
        time.sleep(5)
    prompt = ' '.join(f'item{i} is followed by item{i + 1};' for i in range(4000))
    body = {'model': 'dsv4-pro', 'prompt': prompt, 'max_tokens': 1, 'temperature': 0}
    for step in ('cold', 'after_reset', 'gpu_warm'):
        if step == 'after_reset':
            time.sleep(10)  # let the store's async save finish
            post('/reset_prefix_cache')
        before = metrics()
        t = time.time()
        post('/v1/completions', body)
        after = metrics()
        delta = {k: round(after.get(k, 0) - before.get(k, 0)) for k in after if after.get(k, 0) != before.get(k, 0)}
        print(f'{step}: {time.time() - t:.1f} s {json.dumps(delta, sort_keys=True)}', flush=True)
finally:
    os.killpg(p.pid, 15)
    p.wait(timeout=120)
    subprocess.run(['bash', str(scripts / 'store_spec.sh'), '--stop'], env=env, check=False)
