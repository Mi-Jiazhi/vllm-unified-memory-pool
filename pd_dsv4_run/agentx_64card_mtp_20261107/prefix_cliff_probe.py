#!/usr/bin/env python3
"""LRU-capacity side of PLAN §7.3, run on the P host: N sessions take turns
round-robin (each turn = the session's previous prompt + GROW new tokens), so
a session's prefix must survive N - 1 other prefills to hit. With a working
set between the KV capacity of a P without (870K tokens) and with MTP (768K),
the plain P should keep every prefix and the MTP P should thrash.

Writes OUT_DIR/<spec>_r<retention>_n<N>/{p0.log,result.json}.
Usage: prefix_cliff_probe.py OUT_DIR SPEC RETENTION N FIRST_LEN GROW ROUNDS
"""

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

from prefix_hit_probe import HERE, MODEL, OPENER, URL, send


def main() -> None:
    out = Path(sys.argv[1])
    spec, retention, n, first, grow, rounds = sys.argv[2], *map(int, sys.argv[3:8])
    case = out / f'{spec}_r{retention}_n{n}'
    case.mkdir(parents=True, exist_ok=False)
    host = subprocess.run("ifconfig bond1 | awk '/inet /{print $2}'", shell=True, capture_output=True,
                          text=True).stdout.strip()
    env = dict(os.environ, MODEL_PATH=MODEL, INST_PORT='8100', INST_BOOTSTRAP_PORT='8998', GROUP_HOSTS=host,
               P_STORE='0', RETENTION=str(retention), SPEC_METHOD=spec, SPEC_K='2',
               MAIN_TREE='/dockerdata/vllm_main_ab_dbg')
    log = (case / 'p0.log').open('w')
    p = subprocess.Popen(['bash', str(HERE / 'start_spec.sh'), 'prefill'], env=env, stdout=log,
                         stderr=subprocess.STDOUT, start_new_session=True)
    result = {'spec': spec, 'retention': retention, 'sessions': n, 'first_len': first, 'grow': grow, 'turns': []}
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
        rng = random.Random(11)
        sessions = [[rng.randrange(1000, 100000) for _ in range(first)] for _ in range(n)]
        for rnd in range(rounds):
            for s, tokens in enumerate(sessions):
                row = {'round': rnd, 'session': s, **send(tokens)}
                result['turns'].append(row)
                print(f'{spec}:{retention} {json.dumps(row)}', flush=True)
                tokens += [rng.randrange(1000, 100000) for _ in range(grow)]
    finally:
        os.killpg(p.pid, 15)
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)
            p.wait()
        log.close()
        (case / 'result.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
