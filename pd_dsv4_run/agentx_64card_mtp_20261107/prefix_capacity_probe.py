#!/usr/bin/env python3
"""How many prefix tokens a P's GPU cache keeps (PLAN §7.3), run on the P host:
send S distinct LEN-token prompts once each (cold, max_tokens=1), then replay
them newest first. The replay hits show which prefixes survived eviction; their
sum is the cache's effective prefix capacity under LRU.

Writes OUT_DIR/<spec>_r<retention>_cap/{p0.log,result.json}.
Usage: prefix_capacity_probe.py OUT_DIR SPEC RETENTION S LEN
"""

import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

from prefix_hit_probe import HERE, MODEL, OPENER, URL, send


def main() -> None:
    out = Path(sys.argv[1])
    spec, retention, sessions, length = sys.argv[2], *map(int, sys.argv[3:6])
    case = out / f'{spec}_r{retention}_cap'
    case.mkdir(parents=True, exist_ok=False)
    host = subprocess.run("ifconfig bond1 | awk '/inet /{print $2}'", shell=True, capture_output=True,
                          text=True).stdout.strip()
    env = dict(os.environ, MODEL_PATH=MODEL, INST_PORT='8100', INST_BOOTSTRAP_PORT='8998', GROUP_HOSTS=host,
               P_STORE='0', RETENTION=str(retention), SPEC_METHOD=spec, SPEC_K='2',
               MAIN_TREE='/dockerdata/vllm_main_ab_dbg')
    log = (case / 'p0.log').open('w')
    p = subprocess.Popen(['bash', str(HERE / 'start_spec.sh'), 'prefill'], env=env, stdout=log,
                         stderr=subprocess.STDOUT, start_new_session=True)
    # SIGTERM must still reach the finally below and stop P's own session.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    result = {'spec': spec, 'retention': retention, 'sessions': sessions, 'length': length, 'cold': [], 'replay': []}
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
        rng = random.Random(13)
        prompts = [[rng.randrange(1000, 100000) for _ in range(length)] for _ in range(sessions)]
        for i, tokens in enumerate(prompts):
            row = {'session': i, **send(tokens)}
            result['cold'].append(row)
            print(f'{spec}:{retention} cold {json.dumps(row)}', flush=True)
        for i in reversed(range(sessions)):
            row = {'session': i, **send(prompts[i])}
            result['replay'].append(row)
            print(f'{spec}:{retention} replay {json.dumps(row)}', flush=True)
        result['replay_hit_tokens'] = sum(r['prefix_cache_hits'] for r in result['replay'])
        print(f'{spec}:{retention} replay hits {result["replay_hit_tokens"]}', flush=True)
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        log.close()
        (case / 'result.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
