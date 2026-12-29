#!/usr/bin/env python3
"""D-preemption resubmit check on one pair (run on the pair's A host).

Brings the pair up (pair_up.sh, tree / mode env as run_pairs.py), starts the
resubmitting front proxy (ukv_pair_proxy_rs.py), and sends a fixed set of
greedy streaming chat requests (long synthetic contexts, thinking high,
return_token_ids) PASSES times at CONCURRENCY. Writes RUN_ROOT/TAG/out_<pass>.jsonl
(per request: index, token ids, reasoning, content, finish / stop reason, usage)
and the proxy's request log / output, then stops the pair.

Usage: dfix_e2e.py --tag T --pair NAME:A:B --tree dfix1 --mode-env ENV
                   [--requests 24] [--concurrency 1] [--max-tokens 600] [--passes 1]
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_pairs as rp  # noqa: E402

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
COLORS = ['红色', '橙色', '黄色', '绿色', '青色', '蓝色', '紫色', '黑色', '白色', '灰色']


def prompt(index: int) -> str:
    rng = random.Random(1000 + index)
    n = rng.choice([600, 1200, 2400])
    rows = [f'记录 {i:05d}: 颜色 {rng.choice(COLORS)}, 数量 {rng.randint(1, 999)}, '
            f'城市编码 {rng.randint(100000, 999999)}' for i in range(n)]
    target = rng.randrange(n)
    if index % 3 == 0:
        question = f'记录 {target:05d} 的颜色和数量分别是什么？只回答这两项。'
    elif index % 3 == 1:
        question = '请用三段话总结以上记录中颜色和数量的分布规律，每段至少四句话。'
    else:
        question = f'从记录 {target:05d} 开始依次列出之后的十条记录的颜色，并说明哪种颜色出现最多。'
    return f'以下是第 {index} 组数据。\n' + '\n'.join(rows) + '\n\n' + question


def chat(url: str, index: int, max_tokens: int) -> dict:
    body = {'model': rp.SERVED_MODEL, 'messages': [{'role': 'user', 'content': prompt(index)}],
            'max_tokens': max_tokens, 'temperature': 0, 'stream': True, 'return_token_ids': True,
            'stream_options': {'include_usage': True}}
    request = urllib.request.Request(
        f'{url}/v1/chat/completions', data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', 'X-Correlation-ID': f'dfix-{index}'})
    out = {'index': index, 'token_ids': [], 'reasoning': '', 'content': '', 'chunks': 0, 'start': time.time()}
    with OPENER.open(request, timeout=3600) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith('data: ') or line == 'data: [DONE]':
                continue
            chunk = json.loads(line[6:])
            out['chunks'] += 1
            if chunk.get('usage'):
                out['usage'] = chunk['usage']
            for choice in chunk.get('choices') or []:
                out['token_ids'] += choice.get('token_ids') or []
                delta = choice.get('delta') or {}
                out['reasoning'] += delta.get('reasoning') or delta.get('reasoning_content') or ''
                out['content'] += delta.get('content') or ''
                if choice.get('finish_reason'):
                    out['finish_reason'] = choice['finish_reason']
                    out['stop_reason'] = choice.get('stop_reason')
    out['end'] = time.time()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', required=True)
    parser.add_argument('--pair', required=True, help='NAME:A:B')
    parser.add_argument('--tree', required=True)
    parser.add_argument('--mode-env', required=True)
    parser.add_argument('--front-port', type=int, default=8310)
    parser.add_argument('--requests', type=int, default=24)
    parser.add_argument('--concurrency', type=int, default=1)
    parser.add_argument('--max-tokens', type=int, default=600)
    parser.add_argument('--passes', type=int, default=1)
    args = parser.parse_args()
    name, a, b = args.pair.split(':')
    rp.PAIRS = ((name, a, b),)
    run = Path(rp.RUN_ROOT) / args.tag
    run.mkdir(parents=True, exist_ok=False)
    status = {'tag': args.tag, 'args': vars(args), 'start_wall': time.time()}
    front = None
    try:
        busy = [h for h in (a, b) if not rp.idle_gpus(h)]
        if busy:
            raise RuntimeError(f'GPUs busy on {busy}')
        d = rp.pair_dir(args.tag, name)
        rp.ssh(a, f'mkdir -p {d} && cd {rp.SCRIPTS} && (UKV_TREE_NAME={args.tree} '
                  f'UKV_MODE_ENV={args.mode_env} setsid nohup bash pair_up.sh pair_{name}.env {d} '
                  f'{d}/STOP > {d}.out 2>&1 < /dev/null &)')
        deadline = time.monotonic() + 3600
        while (state := rp.pair_state(args.tag, name, a)) != 'ready':
            if state in ('failed', 'done') or time.monotonic() > deadline:
                raise RuntimeError(f'pair {name} {state}')
            time.sleep(20)
        rp.log(f'pair {name} READY')
        env = dict(os.environ, HF_HUB_OFFLINE='1', no_proxy=f'127.0.0.1,localhost,{a}',
                   NO_PROXY=f'127.0.0.1,localhost,{a}')
        for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
            env.pop(key, None)
        front = subprocess.Popen(
            [rp.VLLM_PY, f'{rp.SCRIPTS}/ukv_pair_proxy_rs.py', '--host', '127.0.0.1',
             '--port', str(args.front_port), '--prefiller-hosts', a, '--prefiller-ports', str(rp.P_PORT),
             '--decoder-hosts', a, '--decoder-ports', str(rp.D_PORT), '--pair-decode',
             '--inject-thinking-high', '--request-log', str(run / 'requests.jsonl')],
            stdout=(run / 'front_proxy.log').open('w'), stderr=subprocess.STDOUT, env=env,
            start_new_session=True)
        url = f'http://127.0.0.1:{args.front_port}'
        for _ in range(60):
            if rp.healthy(f'{url}/healthcheck'):
                break
            time.sleep(2)
        for p in range(args.passes):
            with ThreadPoolExecutor(args.concurrency) as pool, (run / f'out_{p}.jsonl').open('w') as sink:
                for result in pool.map(lambda i: chat(url, i, args.max_tokens), range(args.requests)):
                    sink.write(json.dumps(result, ensure_ascii=False) + '\n')
                    sink.flush()
            rp.log(f'pass {p} done')
        status['status'] = 'completed'
    except BaseException as exc:
        status['status'] = f'failed: {type(exc).__name__}: {exc}'
        rp.log(status['status'])
    finally:
        if front is not None:
            front.terminate()
            front.wait(timeout=60)
        rp.stop_pairs(args.tag)
        status['pair_end_states'] = rp.wait_pairs_done(args.tag)
        status['end_wall'] = time.time()
        (run / 'status.json').write_text(json.dumps(status, indent=2))
        rp.log(f'end {status["status"]}')


if __name__ == '__main__':
    main()
