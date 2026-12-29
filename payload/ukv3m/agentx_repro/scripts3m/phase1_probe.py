#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

AGX = '/dockerdata/ukv3m/agentx_repro'
SCRIPTS = f'{AGX}/scripts3m'
RUN_ROOT = f'{AGX}/runs4p4d'
G1_A = '28.12.27.89'
G1_B = '28.12.130.156'
MODEL = 'dsv4-flash'
FRONT_PORT = 8315
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR', '-p', '36022']
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
COLORS = ['红色', '橙色', '黄色', '绿色', '青色', '蓝色', '紫色', '黑色', '白色', '灰色']


def log(msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {msg}', flush=True)


def ssh(host: str, cmd: str, timeout: float = 120.0) -> str:
    res = subprocess.run(SSH + [f'root@{host}', cmd], capture_output=True, text=True, timeout=timeout)
    return res.stdout


def http_req(url: str, body: dict | None = None, headers: dict | None = None, timeout: float = 900.0, force_post: bool = False) -> str:
    data = json.dumps(body).encode() if body is not None else (b'' if force_post else None)
    req = urllib.request.Request(
        url, data=data,
        headers={'Content-Type': 'application/json', **(headers or {})},
        method='POST' if (body is not None or force_post) else 'GET',
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def port_open(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=2).close()
        return True
    except OSError:
        return False


def pair_state(d: str) -> str:
    return ssh(
        G1_A,
        f'if ls {d}/FAILED_* >/dev/null 2>&1; then echo failed; '
        f'elif grep -q "all done" {d}/orchestrator.log 2>/dev/null; then echo done; '
        f'elif ls {d}/p*/*/READY >/dev/null 2>&1; then echo ready; '
        f'else echo starting; fi',
    ).strip() or 'unreachable'


def build_prompt(tag_id: str, rng: random.Random, length: int, p0_url: str) -> list[int]:
    lines = [f'会话{tag_id}：第{i}条记录的颜色是{rng.choice(COLORS)}。' for i in range(4200)]
    q = f'\n\n问题：第3500条记录的颜色是什么？'
    full = json.loads(http_req(
        f'{p0_url}/tokenize',
        {
            'model': MODEL,
            'messages': [{'role': 'user', 'content': '\n'.join(lines) + q}],
            'add_generation_prompt': True,
            'chat_template_kwargs': {'thinking': False},
        },
    ))['tokens']
    if len(full) >= length:
        return full[:length - 20] + full[-20:]
    # pad by repeating middle
    pad = full[10:len(full) - 20]
    while len(full) < length:
        full = full[:10] + pad + full[10:]
    return full[:length - 20] + full[-20:]


def stream_completion(proxy_url: str, tokens: list[int], max_tokens: int, temperature: float, on_first: threading.Event) -> dict:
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
    step_ts: list[float] = []
    text = ''
    with OPENER.open(req, timeout=900.0) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith('data: ') or line == 'data: [DONE]':
                continue
            chunk = json.loads(line[6:])
            for choice in chunk.get('choices', []):
                piece = choice.get('text') or ''
                if piece:
                    now = time.monotonic()
                    if t_first is None:
                        t_first = now
                        on_first.set()
                    else:
                        step_ts.append(now)
                    text += piece
    t_end = time.monotonic()
    return {
        'ttft_s': round((t_first or t_end) - t0, 3),
        'decode_s': round(t_end - (t_first or t_end), 3),
        'chunks': len(step_ts) + (1 if t_first is not None else 0),
        'text_len': len(text),
    }


def parse_metrics(d0_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in http_req(f'{d0_url}/metrics').splitlines():
        if line.startswith('#') or not line.strip():
            continue
        for key in (
            'vllm:generation_tokens_total',
            'vllm:spec_decode_num_drafts_total',
            'vllm:spec_decode_num_accepted_tokens_total',
            'vllm:spec_decode_num_draft_tokens_total',
            'vllm:num_requests_running',
            'vllm:kv_cache_usage_perc',
        ):
            if line.startswith(key):
                parts = line.split()
                try:
                    out[key] = out.get(key, 0.0) + float(parts[-1])
                except ValueError:
                    pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree', default='hg15')
    ap.add_argument('--vllm-py', default='/dockerdata/ukv3m/venv/bin/python')
    ap.add_argument('--mode-env', default='common_phase1_prof_hg15.env')
    ap.add_argument('--pair-env', default='pair_g1.env')
    ap.add_argument('--tag', default='phase1_prof_hg15')
    ap.add_argument('--levels', default='24,64')
    ap.add_argument('--max-tokens', type=int, default=1024)
    ap.add_argument('--temperature', type=float, default=0.6)
    ap.add_argument('--extra-d-env', default='')
    ap.add_argument('--skip-prof', action='store_true')
    args = ap.parse_args()

    run_dir = Path(RUN_ROOT) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    d1 = f'{run_dir}/pair_g1'
    prof_dir = run_dir / 'd0_profile'
    prof_dir.mkdir(parents=True, exist_ok=True)
    for f in prof_dir.glob('*.json*'):
        f.unlink()

    # Clean up any leftover processes
    for h in (G1_A, G1_B):
        ssh(h, '/tmp/killvllm.sh >/dev/null 2>&1 || true')
    time.sleep(2)

    extra_env = f'UKV_D_EXTRA_ENV="{args.extra_d_env}" ' if args.extra_d_env else ''
    ssh(
        G1_A,
        f'mkdir -p {d1} && cd {SCRIPTS} && ({extra_env}UKV_TREE_NAME={args.tree} '
        f'UKV_MODE_ENV={args.mode_env} AGX_STORE_POOL="16 GB" AGX_STORE_DEVICES="mlx5_bond_1" AGX_STORE_POOL="16 GB" AGX_STORE_DEVICES="mlx5_bond_1" setsid nohup bash pair_up.sh {args.pair_env} {d1} {d1}/STOP > {d1}.out 2>&1 < /dev/null &)',
    )

    log(f'Waiting for g1 ({args.tree}) to reach READY...')
    deadline = time.monotonic() + 1800
    while True:
        st = pair_state(d1)
        if st in ('failed', 'done'):
            raise RuntimeError(f'Pair failed during startup: {st}')
        if st == 'ready':
            break
        if time.monotonic() > deadline:
            raise TimeoutError('Timed out waiting for READY')
        time.sleep(10)
    log('g1 is READY!')

    front_cmd = [
        args.vllm_py, f'{SCRIPTS}/ukv_pair_proxy_rs.py',
        '--host', '0.0.0.0', '--port', str(FRONT_PORT),
        '--prefiller-hosts', G1_A, '--prefiller-ports', '8100',
        '--decoder-hosts', G1_A, '--decoder-ports', '8200',
        '--decode-token-soft-cap', '5000000',
        '--pair-decode', '--forward-prompt-token-ids',
    ]
    env = dict(os.environ, HF_HUB_OFFLINE='1', no_proxy=f'127.0.0.1,localhost,{G1_A}', NO_PROXY=f'127.0.0.1,localhost,{G1_A}')
    front_log = (run_dir / 'front_proxy.log').open('w', buffering=1)
    front = subprocess.Popen(front_cmd, stdout=front_log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    for _ in range(30):
        if port_open('127.0.0.1', FRONT_PORT):
            break
        time.sleep(1)

    proxy_url = f'http://127.0.0.1:{FRONT_PORT}'
    p0_url = f'http://{G1_A}:8100'
    d0_url = f'http://{G1_A}:8200'

    try:
        log('Warming NIXL handshake...')
        ev_w = threading.Event()
        stream_completion(proxy_url, build_prompt('WARM', random.Random(1), 1024, p0_url), 16, 0.0, ev_w)

        levels = [int(x) for x in args.levels.split(',') if x.strip()]
        results = {}
        rng = random.Random(42)
        for conc in levels:
            log(f'=== Building {conc} x 32K prompts ===')
            prompts = [build_prompt(f'C{conc}-{i}', rng, 32768, p0_url) for i in range(conc)]
            evs = [threading.Event() for _ in range(conc)]
            m_before = parse_metrics(d0_url)
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [pool.submit(stream_completion, proxy_url, p, args.max_tokens, args.temperature, evs[i]) for i, p in enumerate(prompts)]
                # Wait until at least 85% have entered decode
                target_ready = max(1, int(conc * 0.85))
                for _ in range(300):
                    if sum(e.is_set() for e in evs) >= target_ready:
                        break
                    time.sleep(0.2)
                time.sleep(4.0)
                m_steady0 = parse_metrics(d0_url)
                t_steady0 = time.monotonic()
                if not args.skip_prof:
                    log(f'  [conc={conc}] Capturing torch.profiler (1.0s)...')
                    http_req(f'{d0_url}/start_profile', force_post=True)
                    time.sleep(1.0)
                    http_req(f'{d0_url}/stop_profile', force_post=True)
                else:
                    time.sleep(3.0)
                m_steady1 = parse_metrics(d0_url)
                t_steady1 = time.monotonic()
                outs = [f.result() for f in futs]
            m_after = parse_metrics(d0_url)

            if not args.skip_prof:
                time.sleep(2.0)
                sub = run_dir / f'trace_d{conc}'
                sub.mkdir(exist_ok=True)
                for tf in list(prof_dir.glob('*.json*')):
                    shutil.move(str(tf), str(sub / tf.name))

            dt_steady = max(1e-6, t_steady1 - t_steady0)
            gen_steady = m_steady1.get('vllm:generation_tokens_total', 0) - m_steady0.get('vllm:generation_tokens_total', 0)
            drafts_tot = m_after.get('vllm:spec_decode_num_drafts_total', 0) - m_before.get('vllm:spec_decode_num_drafts_total', 0)
            acc_tot = m_after.get('vllm:spec_decode_num_accepted_tokens_total', 0) - m_before.get('vllm:spec_decode_num_accepted_tokens_total', 0)
            mean_accept_len = (1.0 + acc_tot / drafts_tot) if drafts_tot > 0 else 1.0
            mean_decode_s = sum(o['decode_s'] for o in outs) / len(outs)
            mean_tpot_ms = 1000.0 * mean_decode_s / max(1, args.max_tokens - 1)
            results[f'd{conc}'] = {
                'conc': conc,
                'steady_window_s': round(dt_steady, 3),
                'steady_gen_tok_s': round(gen_steady / dt_steady, 1),
                'mean_decode_s': round(mean_decode_s, 3),
                'mean_tpot_ms': round(mean_tpot_ms, 2),
                'mean_accept_len': round(mean_accept_len, 3),
                'kv_usage_steady': round(m_steady1.get('vllm:kv_cache_usage_perc', 0.0), 4),
            }
            log(f'  [conc={conc}] {results[f"d{conc}"]}')

        (run_dir / 'summary.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
        log(f'Saved summary to {run_dir / "summary.json"}')
    finally:
        front.terminate()
        ssh(G1_A, f'touch {d1}/STOP >/dev/null 2>&1 || true')
        time.sleep(3)
        for h in (G1_A, G1_B):
            ssh(h, '/tmp/killvllm.sh >/dev/null 2>&1 || true')


if __name__ == '__main__':
    main()
