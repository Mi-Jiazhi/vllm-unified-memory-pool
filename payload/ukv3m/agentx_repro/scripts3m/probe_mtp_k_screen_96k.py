#!/usr/bin/env python3
"""96K long-context staircase probe for MTP k screening (runs 4 pairs in parallel)."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

AGX = '/dockerdata/ukv3m/agentx_repro'
SCRIPTS = f'{AGX}/scripts3m'
RUN_ROOT = f'{AGX}/runs4p4d'
MODEL = 'dsv4-flash'
SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
COLORS = ['红色', '橙色', '黄色', '绿色', '青色', '蓝色', '紫色', '黑色', '白色', '灰色']


def log(tag: str, msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} [{tag}] {msg}', flush=True)


def ssh(host: str, cmd: str, timeout: float = 120.0) -> str:
    res = subprocess.run(SSH + [f'root@{host}', cmd], capture_output=True, text=True, timeout=timeout)
    return res.stdout


def http_req(url: str, body: dict | None = None, headers: dict | None = None, timeout: float = 900.0) -> str:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={'Content-Type': 'application/json', **(headers or {})},
        method='POST' if body is not None else 'GET',
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def port_open(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=2).close()
        return True
    except OSError:
        return False


def pair_state(host_a: str, d: str) -> str:
    return ssh(
        host_a,
        f'if ls {d}/FAILED_* >/dev/null 2>&1; then echo failed; '
        f'elif grep -q "all done" {d}/orchestrator.log 2>/dev/null; then echo done; '
        f'elif ls {d}/p*/*/READY >/dev/null 2>&1; then echo ready; '
        f'else echo starting; fi',
    ).strip() or 'unreachable'


def build_shared_prefix(rng: random.Random, length: int, p0_url: str) -> list[int]:
    lines = [f'共享前缀记录{i}：编号{i}箱子的颜色是{rng.choice(COLORS)}。' for i in range(6000)]
    toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {'model': MODEL, 'messages': [{'role': 'user', 'content': '\n'.join(lines)}], 'add_generation_prompt': False},
    ))['tokens']
    while len(toks) < length:
        toks = toks + toks[4:]
    return toks[:length]


def build_suffix(tag_id: str, rng: random.Random, need: int, p0_url: str) -> list[int]:
    lines = [f'尾段{tag_id}-{i}:{rng.choice(COLORS)}' for i in range(60)]
    q = f'\n问题：请详细逐步推导并分析记录集合{tag_id}中的规律与统计特征。'
    toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {
            'model': MODEL,
            'messages': [{'role': 'user', 'content': ' '.join(lines) + q}],
            'add_generation_prompt': True,
            'chat_template_kwargs': {'thinking': True},
        },
    ))['tokens'][1:]
    while len(toks) < need:
        toks = toks[:32] + toks
    return toks[-need:]


def stream_completion(
    proxy_url: str,
    tokens: list[int],
    max_tokens: int,
    temperature: float,
    on_first: threading.Event,
    stop_ev: threading.Event,
) -> dict:
    body = {
        'model': MODEL,
        'prompt': tokens,
        'max_tokens': max_tokens,
        'temperature': temperature,
        'ignore_eos': True,
        'stream': True,
    }
    req = urllib.request.Request(
        f'{proxy_url}/v1/completions',
        data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', 'X-PD-Route': '0,0'},
        method='POST',
    )
    t0 = time.monotonic()
    t_first = None
    chunks = 0
    try:
        with OPENER.open(req, timeout=900.0) as resp:
            for raw in resp:
                if stop_ev.is_set():
                    break
                line = raw.decode().strip()
                if not line.startswith('data: ') or line == 'data: [DONE]':
                    continue
                chunk = json.loads(line[6:])
                for choice in chunk.get('choices', []):
                    if choice.get('text'):
                        now = time.monotonic()
                        if t_first is None:
                            t_first = now
                            on_first.set()
                        chunks += 1
    except Exception:
        if not stop_ev.is_set():
            raise
    t_end = time.monotonic()
    return {
        'ttft_s': round((t_first or t_end) - t0, 3),
        'decode_s': round(t_end - (t_first or t_end), 3),
        'chunks': chunks,
    }


POS_RE = re.compile(r'^vllm:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position="(\d+)"[^}]*\}\s+([0-9.eE+-]+)')


def parse_metrics(d0_url: str) -> dict:
    out: dict = {'pos': {}}
    for line in http_req(f'{d0_url}/metrics').splitlines():
        if line.startswith('#') or not line.strip():
            continue
        m = POS_RE.match(line)
        if m:
            pos = int(m.group(1))
            out['pos'][pos] = out['pos'].get(pos, 0.0) + float(m.group(2))
            continue
        for key in (
            'vllm:generation_tokens_total',
            'vllm:spec_decode_num_drafts_total',
            'vllm:spec_decode_num_accepted_tokens_total',
            'vllm:num_requests_running',
            'vllm:kv_cache_usage_perc',
        ):
            if line.startswith(key):
                try:
                    out[key] = out.get(key, 0.0) + float(line.split()[-1])
                except ValueError:
                    pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--host-a', required=True)
    ap.add_argument('--host-b', required=True)
    ap.add_argument('--pair-name', required=True)
    ap.add_argument('--front-port', type=int, required=True)
    ap.add_argument('--tree', default='hg16')
    ap.add_argument('--vllm-py', default='/dockerdata/ukv3m/venv_hk0118/bin/python')
    ap.add_argument('--pair-env', required=True)
    ap.add_argument('--mode-env', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--prefix-tokens', type=int, default=96000)
    ap.add_argument('--levels', default='24,48,64,84')
    ap.add_argument('--window-s', type=float, default=10.0)
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--temperature', type=float, default=0.6)
    args = ap.parse_args()

    run_dir = Path(RUN_ROOT) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    d1 = f'{run_dir}/pair_{args.pair_name}'

    for h in (args.host_a, args.host_b):
        ssh(h, f'/tmp/killvllm.sh >/dev/null 2>&1 || true; pkill -f "[m]ooncake_client|[m]ooncake_master|[u]kv_pair_proxy|[r]un_case_3m|[p]air_up" 2>/dev/null || true; rm -rf {d1}')
    time.sleep(2)

    ssh(
        args.host_a,
        f'mkdir -p {d1} && cd {SCRIPTS} && (UKV_TREE_NAME={args.tree} '
        f'UKV_MODE_ENV={args.mode_env} setsid nohup bash pair_up.sh {args.pair_env} {d1} {d1}/STOP > {d1}.out 2>&1 < /dev/null &)',
    )

    log(args.tag, f'Waiting for {args.pair_name} ({args.mode_env}) on {args.host_a}+{args.host_b} to reach READY...')
    deadline = time.monotonic() + 1800
    while True:
        st = pair_state(args.host_a, d1)
        if st in ('failed', 'done'):
            tail = ssh(args.host_a, f'tail -n 40 {d1}/orchestrator.log {d1}/p*/*/decode.log {d1}/p*/*/decode_b.log 2>/dev/null || true')
            raise RuntimeError(f'Pair {args.pair_name} failed ({st}):\n{tail}')
        if st == 'ready':
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f'Timed out waiting for {args.pair_name}')
        time.sleep(10)
    log(args.tag, f'{args.pair_name} is READY (smoke_3m passed)!')

    kv_info = ssh(
        args.host_a,
        f'grep -E "Available KV cache memory|GPU KV cache size|max_cudagraph_capture_size" {d1}/p*/*/decode.log {d1}/p*/*/decode_b.log 2>/dev/null | head -n 12 || true',
    ).strip()

    front_cmd = [
        args.vllm_py, f'{SCRIPTS}/ukv_pair_proxy_rs.py',
        '--host', '0.0.0.0', '--port', str(args.front_port),
        '--prefiller-hosts', args.host_a, '--prefiller-ports', '8100',
        '--decoder-hosts', args.host_a, '--decoder-ports', '8200',
        '--decode-token-soft-cap', '10000000',
        '--pair-decode', '--forward-prompt-token-ids',
    ]
    env = dict(
        os.environ,
        HF_HUB_OFFLINE='1',
        no_proxy=f'127.0.0.1,localhost,{args.host_a}',
        NO_PROXY=f'127.0.0.1,localhost,{args.host_a}',
    )
    front_log = (run_dir / 'front_proxy.log').open('w', buffering=1)
    front = subprocess.Popen(front_cmd, stdout=front_log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    for _ in range(30):
        if port_open('127.0.0.1', args.front_port):
            break
        time.sleep(1)

    proxy_url = f'http://127.0.0.1:{args.front_port}'
    p0_url = f'http://{args.host_a}:8100'
    d0_url = f'http://{args.host_a}:8200'

    try:
        rng = random.Random(42)
        shared_prefix = build_shared_prefix(rng, args.prefix_tokens, p0_url)
        log(args.tag, f'Warming {len(shared_prefix)}-token shared prefix into P APC & Store...')
        ev_w, st_w = threading.Event(), threading.Event()
        stream_completion(proxy_url, shared_prefix + build_suffix('WARM', rng, 256, p0_url), 32, 0.0, ev_w, st_w)

        results = {'tag': args.tag, 'mode_env': args.mode_env, 'prefix_tokens': len(shared_prefix), 'kv_info': kv_info, 'levels': {}}
        for conc in [int(x) for x in args.levels.split(',') if x.strip()]:
            log(args.tag, f'=== Running conc={conc} x {len(shared_prefix) + 256} tokens ===')
            prompts = [shared_prefix + build_suffix(f'C{conc}-{i}', rng, 256, p0_url) for i in range(conc)]
            evs = [threading.Event() for _ in range(conc)]
            stop_ev = threading.Event()
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [
                    pool.submit(stream_completion, proxy_url, p, args.max_tokens, args.temperature, evs[i], stop_ev)
                    for i, p in enumerate(prompts)
                ]
                for _ in range(1800):
                    if sum(e.is_set() for e in evs) >= conc:
                        break
                    time.sleep(0.1)
                arrived = sum(e.is_set() for e in evs)
                log(args.tag, f'  [conc={conc}] {arrived}/{conc} streams reached decode; stabilizing 3.0s...')
                time.sleep(3.0)
                m0 = parse_metrics(d0_url)
                t0 = time.monotonic()
                time.sleep(args.window_s)
                m1 = parse_metrics(d0_url)
                t1 = time.monotonic()
                stop_ev.set()
                for f in futs:
                    try:
                        f.result(timeout=60)
                    except Exception:
                        pass

            for _ in range(100):
                if parse_metrics(d0_url).get('vllm:num_requests_running', 0) == 0:
                    break
                time.sleep(0.3)

            dt = max(1e-6, t1 - t0)
            gen = m1.get('vllm:generation_tokens_total', 0.0) - m0.get('vllm:generation_tokens_total', 0.0)
            drafts = m1.get('vllm:spec_decode_num_drafts_total', 0.0) - m0.get('vllm:spec_decode_num_drafts_total', 0.0)
            acc = m1.get('vllm:spec_decode_num_accepted_tokens_total', 0.0) - m0.get('vllm:spec_decode_num_accepted_tokens_total', 0.0)
            acc_len = (1.0 + acc / drafts) if drafts > 0 else 1.0
            pos_rates = []
            if drafts > 0:
                for p_idx in sorted(m1['pos'].keys()):
                    dp = m1['pos'].get(p_idx, 0.0) - m0['pos'].get(p_idx, 0.0)
                    pos_rates.append(round(dp / drafts, 4))
            gen_tps = gen / dt
            d_run = 0.5 * (m0.get('vllm:num_requests_running', 0.0) + m1.get('vllm:num_requests_running', 0.0))
            steady_itl_ms = (1000.0 * d_run / gen_tps) if gen_tps > 0 else 0.0
            rec = {
                'conc': conc,
                'd_running': round(d_run, 1),
                'steady_gen_tok_s': round(gen_tps, 1),
                'proj_3d_tok_s': round(3.0 * gen_tps, 1),
                'steady_itl_ms': round(steady_itl_ms, 2),
                'steady_ms_per_verify_step': round(steady_itl_ms * acc_len, 2),
                'mean_accept_len': round(acc_len, 3),
                'pos_accept_rates': pos_rates,
                'kv_usage_steady': round(m1.get('vllm:kv_cache_usage_perc', 0.0), 4),
            }
            results['levels'][f'd{conc}'] = rec
            log(args.tag, f'  [conc={conc}] {rec}')

        (run_dir / 'summary.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
        log(args.tag, f'Saved summary to {run_dir / "summary.json"}')
    finally:
        front.terminate()
        front_log.close()
        ssh(args.host_a, f'touch {d1}/STOP >/dev/null 2>&1 || true')
        time.sleep(3)
        for h in (args.host_a, args.host_b):
            ssh(h, '/tmp/killvllm.sh >/dev/null 2>&1 || true; pkill -f "[m]ooncake_client|[m]ooncake_master|[u]kv_pair_proxy|[r]un_case_3m|[p]air_up" 2>/dev/null || true')


if __name__ == '__main__':
    main()
