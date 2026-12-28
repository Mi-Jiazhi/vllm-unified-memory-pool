#!/usr/bin/env python3
"""GPU prefix-cache hit of one P with and without MTP (PLAN §7.2), run on the P host.

For each config (SPEC_METHOD:RETENTION) start one TP8 P (start_spec.sh prefill,
P_STORE=0, the debug tree with VLLM_DEBUG_PREFIX_HIT=1), send token-id prompts
with max_tokens=1 and record the prefix-cache counter deltas of every request:

  replay   A (38,001 tokens) cold, then A again (no reset in between)
  chain    a 20,000-token prompt grown by 3,001 tokens per turn, five turns,
           as an AgentX session (each turn is the previous prompt + new tokens)

Writes OUT_DIR/<config>/{p0.log,result.json}; prints one line per request.
Usage: prefix_hit_probe.py OUT_DIR CONFIG [CONFIG ...]   e.g. none:2048 mtp:2048
"""

import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MODEL = ('/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/'
         'b5968e9190ef611bbf34a7229255be88a0e937c1')
HERE = Path(__file__).resolve().parent
URL = 'http://127.0.0.1:8100'
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
WANTED = ('vllm:prefix_cache_queries_total', 'vllm:prefix_cache_hits_total', 'vllm:prompt_tokens_total')


def metrics() -> dict:
    with OPENER.open(f'{URL}/metrics', timeout=10) as r:
        text = r.read().decode()
    out = {}
    for line in text.splitlines():
        if line.startswith(WANTED):
            name = line.split('{')[0].split(' ')[0]
            out[name] = out.get(name, 0.0) + float(line.rsplit(' ', 1)[1])
    return out


def send(tokens: list) -> dict:
    before = metrics()
    body = json.dumps({'model': 'dsv4-pro', 'prompt': tokens, 'max_tokens': 1, 'temperature': 0}).encode()
    req = urllib.request.Request(f'{URL}/v1/completions', data=body, headers={'Content-Type': 'application/json'})
    t = time.time()
    with OPENER.open(req, timeout=1800) as r:
        r.read()
    seconds = time.time() - t
    after = metrics()
    d = {k.replace('vllm:', '').replace('_total', ''): after.get(k, 0) - before.get(k, 0) for k in WANTED}
    return {'tokens': len(tokens), 'seconds': round(seconds, 2), **{k: int(v) for k, v in d.items()}}


def run_config(out: Path, spec: str, retention: int) -> dict:
    case = out / f'{spec}_r{retention}'
    case.mkdir(parents=True, exist_ok=False)
    host = subprocess.run("ifconfig bond1 | awk '/inet /{print $2}'", shell=True, capture_output=True,
                          text=True).stdout.strip()
    env = dict(os.environ, MODEL_PATH=MODEL, INST_PORT='8100', INST_BOOTSTRAP_PORT='8998', GROUP_HOSTS=host,
               P_STORE='0', RETENTION=str(retention), SPEC_METHOD=spec, SPEC_K='2',
               MAIN_TREE='/dockerdata/vllm_main_ab_dbg', VLLM_DEBUG_PREFIX_HIT='1')
    log = (case / 'p0.log').open('w')
    p = subprocess.Popen(['bash', str(HERE / 'start_spec.sh'), 'prefill'], env=env, stdout=log,
                         stderr=subprocess.STDOUT, start_new_session=True)
    result = {'spec': spec, 'retention': retention, 'steps': []}
    try:
        for _ in range(360):
            try:
                with OPENER.open(f'{URL}/health', timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            if p.poll() is not None:
                raise RuntimeError(f'P exited: {p.returncode}')
            time.sleep(5)
        rng = random.Random(7)
        a = [rng.randrange(1000, 100000) for _ in range(38001)]
        steps = [('replay_cold', a), ('replay_again', a)]
        chain = [rng.randrange(1000, 100000) for _ in range(20000)]
        for turn in range(5):
            steps.append((f'chain_{turn}', list(chain)))
            chain += [rng.randrange(1000, 100000) for _ in range(3001)]
        for name, tokens in steps:
            row = {'step': name, **send(tokens)}
            result['steps'].append(row)
            print(f'{spec}:{retention} {json.dumps(row)}', flush=True)
    finally:
        os.killpg(p.pid, 15)
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)
            p.wait()
        log.close()
    (case / 'result.json').write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    out = Path(sys.argv[1])
    for config in sys.argv[2:]:
        spec, retention = config.split(':')
        try:
            run_config(out, spec, int(retention))
        except Exception as exc:  # one bad config (e.g. invalid retention) must not stop the rest
            print(f'{config} failed: {exc}', flush=True)
        time.sleep(20)


if __name__ == '__main__':
    main()
