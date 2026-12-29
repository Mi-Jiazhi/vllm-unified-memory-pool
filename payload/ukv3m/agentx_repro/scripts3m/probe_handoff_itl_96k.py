#!/usr/bin/env python3
"""96K fixed-batch decode ITL probe comparing Quiet vs Continuous-Handoff contention.

Phases per concurrency level (e.g. conc=48 or conc=56):
  1) Launch `conc` steady-state 96K decode streams (shared 96K prefix + 256 unique suffix,
     max_tokens=4096, ignore_eos=True) and wait until all `conc` streams enter decode.
  2) Phase A (Quiet Decode, 12s): P0 is idle, no NIXL handoffs. Measure steady_itl_ms.
  3) Phase B (With Continuous 96K Handoffs, 20s): Keep the `conc` steady streams running,
     while `handoff_workers` background threads continuously submit short 96K requests
     (95,744 shared prefix + 512 unique suffix, max_tokens=16) through the P->D proxy,
     triggering realistic ~1.5-2.0 req/s P prefill + NIXL static warm handoff + D admission!
     Measure steady_itl_ms and client-side per-chunk ITL p50/p90/p99 of the steady streams.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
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
    lines = [f'尾段{tag_id}-{i}:{rng.choice(COLORS)}' for i in range(80)]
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


def stream_steady(
    proxy_url: str,
    tokens: list[int],
    max_tokens: int,
    temperature: float,
    on_first: threading.Event,
    stop_ev: threading.Event,
    ts_list: list[tuple[float, int]],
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
                    txt = choice.get('text')
                    if txt:
                        now = time.monotonic()
                        if t_first is None:
                            t_first = now
                            on_first.set()
                        ts_list.append((now, 1))
                        chunks += 1
    except Exception:
        if not stop_ev.is_set():
            raise
    t_end = time.monotonic()
    return {'ttft_s': round((t_first or t_end) - t0, 3), 'chunks': chunks}


def run_short_handoff_worker(
    worker_id: int,
    proxy_url: str,
    handoff_prompts: list[list[int]],
    stop_bg: threading.Event,
    counter: list[int],
    lock: threading.Lock,
) -> None:
    idx = worker_id
    n = len(handoff_prompts)
    while not stop_bg.is_set():
        prompt = handoff_prompts[idx % n]
        idx += 4
        body = {
            'model': MODEL,
            'prompt': prompt,
            'max_tokens': 12,
            'temperature': 0.6,
            'ignore_eos': True,
            'stream': True,
        }
        req = urllib.request.Request(
            f'{proxy_url}/v1/completions',
            data=json.dumps(body).encode(),
            headers={'Content-Type': 'application/json', 'X-PD-Route': '0,0'},
            method='POST',
        )
        try:
            with OPENER.open(req, timeout=300.0) as resp:
                for raw in resp:
                    if stop_bg.is_set():
                        break
            with lock:
                counter[0] += 1
        except Exception:
            if stop_bg.is_set():
                break
            time.sleep(0.1)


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
            'vllm:num_requests_waiting',
            'vllm:kv_cache_usage_perc',
        ):
            if line.startswith(key):
                try:
                    out[key] = out.get(key, 0.0) + float(line.split()[-1])
                except ValueError:
                    pass
    return out


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def compute_window_stats(
    m0: dict,
    m1: dict,
    t0: float,
    t1: float,
    all_ts: list[list[tuple[float, int]]],
    acc_len_override: float | None = None,
) -> dict:
    dt = max(1e-6, t1 - t0)
    gen = m1.get('vllm:generation_tokens_total', 0.0) - m0.get('vllm:generation_tokens_total', 0.0)
    drafts = m1.get('vllm:spec_decode_num_drafts_total', 0.0) - m0.get('vllm:spec_decode_num_drafts_total', 0.0)
    acc = m1.get('vllm:spec_decode_num_accepted_tokens_total', 0.0) - m0.get('vllm:spec_decode_num_accepted_tokens_total', 0.0)
    acc_len = (1.0 + acc / drafts) if drafts > 0 else (acc_len_override or 1.0)
    gen_tps = gen / dt
    d_run = 0.5 * (m0.get('vllm:num_requests_running', 0.0) + m1.get('vllm:num_requests_running', 0.0))
    d_wait = 0.5 * (m0.get('vllm:num_requests_waiting', 0.0) + m1.get('vllm:num_requests_waiting', 0.0))
    server_itl_ms = (1000.0 * d_run / gen_tps) if gen_tps > 0 else 0.0

    # Client-side step intervals on the steady-state streams inside [t0, t1]
    step_ms: list[float] = []
    steady_stream_rates: list[float] = []
    for ts_list in all_ts:
        in_win = [ts for ts, _ in ts_list if t0 <= ts <= t1]
        if len(in_win) >= 2:
            for a, b in zip(in_win[:-1], in_win[1:]):
                step_ms.append((b - a) * 1000.0)
            # Each streamed chunk in MTP corresponds to ~1 chunk per token or per step depending on detokenizer;
            # compute per-stream chunk interval divided by (chunks_per_step) or use exact stream duration / tok count:
            steady_stream_rates.append((len(in_win) - 1) / max(1e-6, in_win[-1] - in_win[0]))

    # Note: OpenAI streaming emits 1 SSE event per generated token!
    # In MTP (k=2, accept_len ~ 2.34), 2-3 tokens from the same verify step arrive back-to-back (~0.05ms apart)
    # and the real step boundary has interval ~ verify_step_ms (~80-115ms).
    # Mean ITL across all tokens of a steady stream = 1000 / mean_tok_per_sec_per_stream!
    mean_stream_tps = sum(steady_stream_rates) / len(steady_stream_rates) if steady_stream_rates else 0.0
    steady_stream_itl_ms = (1000.0 / mean_stream_tps) if mean_stream_tps > 0 else 0.0
    # Filter step_ms > 5.0ms to inspect verify-step intervals (p50 / p90 / p99 of actual GPU steps!)
    verify_gaps = [x for x in step_ms if x > 5.0]

    return {
        'd_running': round(d_run, 2),
        'd_waiting': round(d_wait, 2),
        'server_gen_tok_s': round(gen_tps, 1),
        'server_itl_ms': round(server_itl_ms, 2),
        'steady_stream_itl_ms': round(steady_stream_itl_ms, 2),
        'verify_step_p50_ms': round(percentile(verify_gaps, 0.50), 2),
        'verify_step_p90_ms': round(percentile(verify_gaps, 0.90), 2),
        'verify_step_p99_ms': round(percentile(verify_gaps, 0.99), 2),
        'mean_accept_len': round(acc_len, 3),
        'kv_usage': round(m1.get('vllm:kv_cache_usage_perc', 0.0), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--host-a', required=True)
    ap.add_argument('--host-b', required=True)
    ap.add_argument('--pair-name', required=True)
    ap.add_argument('--front-port', type=int, default=8315)
    ap.add_argument('--tree', default='hg16')
    ap.add_argument('--vllm-py', default='/dockerdata/ukv3m/venv_hk0118/bin/python')
    ap.add_argument('--pair-env', required=True)
    ap.add_argument('--mode-env', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--prefix-tokens', type=int, default=96000)
    ap.add_argument('--levels', default='48')
    ap.add_argument('--handoff-workers', type=int, default=4)
    ap.add_argument('--quiet-s', type=float, default=12.0)
    ap.add_argument('--handoff-s', type=float, default=20.0)
    ap.add_argument('--max-tokens', type=int, default=8192)
    ap.add_argument('--temperature', type=float, default=0.6)
    args = ap.parse_args()

    run_dir = Path(RUN_ROOT) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    d1 = f'{run_dir}/pair_{args.pair_name}'

    for h in (args.host_a, args.host_b):
        ssh(h, f'/tmp/killvllm.sh >/dev/null 2>&1 || true; pkill -f "[m]ooncake_client|[m]ooncake_master|[u]kv_pair_proxy|[r]un_case_3m|[p]air_up" 2>/dev/null || true; rm -rf {d1}')
    time.sleep(3)

    ssh(
        args.host_a,
        f'mkdir -p {d1} && cd {SCRIPTS} && (UKV_TREE_NAME={args.tree} '
        f'UKV_MODE_ENV={args.mode_env} setsid nohup bash pair_up.sh {args.pair_env} {d1} {d1}/STOP > {d1}.out 2>&1 < /dev/null &)',
    )

    log(args.tag, f'Waiting for {args.pair_name} ({args.tree} / {args.mode_env}) on {args.host_a}+{args.host_b} to reach READY...')
    deadline = time.monotonic() + 1800
    while True:
        st = pair_state(args.host_a, d1)
        if st in ('failed', 'done'):
            tail = ssh(args.host_a, f'tail -n 45 {d1}/orchestrator.log {d1}/p*/*/decode.log {d1}/p*/*/decode_b.log 2>/dev/null || true')
            raise RuntimeError(f'Pair {args.pair_name} failed ({st}):\n{tail}')
        if st == 'ready':
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f'Timed out waiting for {args.pair_name}')
        time.sleep(10)
    log(args.tag, f'{args.pair_name} is READY!')

    front_cmd = [
        args.vllm_py, f'{SCRIPTS}/ukv_pair_proxy_rs.py',
        '--host', '0.0.0.0', '--port', str(args.front_port),
        '--prefiller-hosts', args.host_a, '--prefiller-ports', '8100',
        '--decoder-hosts', args.host_a, '--decoder-ports', '8200',
        '--decode-token-soft-cap', '15000000',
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
        stream_steady(proxy_url, shared_prefix + build_suffix('WARM', rng, 256, p0_url), 32, 0.0, ev_w, st_w, [])

        # Pre-build 48 distinct 96K handoff prompts (94,976 shared + 1,280 unique tail -> ~0.35s P compute + full 96K NIXL handoff!)
        log(args.tag, 'Pre-tokenizing 48 background 96K handoff prompts...')
        bg_base = shared_prefix[: args.prefix_tokens - 1024]
        handoff_prompts = [bg_base + build_suffix(f'BG-{i}', rng, 1280, p0_url) for i in range(48)]

        results = {'tag': args.tag, 'tree': args.tree, 'mode_env': args.mode_env, 'levels': {}}
        for conc in [int(x) for x in args.levels.split(',') if x.strip()]:
            log(args.tag, f'=== Level conc={conc} steady streams (+ {args.handoff_workers} handoff workers) ===')
            prompts = [shared_prefix + build_suffix(f'S{conc}-{i}', rng, 256, p0_url) for i in range(conc)]
            evs = [threading.Event() for _ in range(conc)]
            stop_ev = threading.Event()
            all_ts: list[list[tuple[float, int]]] = [[] for _ in range(conc)]

            with concurrent.futures.ThreadPoolExecutor(max_workers=conc + args.handoff_workers + 4) as pool:
                futs = [
                    pool.submit(stream_steady, proxy_url, p, args.max_tokens, args.temperature, evs[i], stop_ev, all_ts[i])
                    for i, p in enumerate(prompts)
                ]
                for _ in range(1800):
                    if sum(e.is_set() for e in evs) >= conc:
                        break
                    time.sleep(0.1)
                arrived = sum(e.is_set() for e in evs)
                log(args.tag, f'  [{conc}] {arrived}/{conc} steady streams decoding; stabilizing 3.0s...')
                time.sleep(3.0)

                # Phase A: Quiet Decode (no handoffs)
                m_q0 = parse_metrics(d0_url)
                t_q0 = time.monotonic()
                time.sleep(args.quiet_s)
                m_q1 = parse_metrics(d0_url)
                t_q1 = time.monotonic()
                quiet_stats = compute_window_stats(m_q0, m_q1, t_q0, t_q1, all_ts)
                log(args.tag, f'  [{conc} QUIET  ] {quiet_stats}')

                # Phase B: Continuous 96K Handoffs!
                stop_bg = threading.Event()
                bg_counter = [0]
                bg_lock = threading.Lock()
                bg_futs = [
                    pool.submit(run_short_handoff_worker, w, proxy_url, handoff_prompts, stop_bg, bg_counter, bg_lock)
                    for w in range(args.handoff_workers)
                ]
                time.sleep(3.0)  # Let handoff pipeline reach steady flow
                c0 = bg_counter[0]
                m_h0 = parse_metrics(d0_url)
                t_h0 = time.monotonic()
                time.sleep(args.handoff_s)
                m_h1 = parse_metrics(d0_url)
                t_h1 = time.monotonic()
                c1 = bg_counter[0]

                stop_bg.set()
                stop_ev.set()
                for bf in bg_futs:
                    try:
                        bf.result(timeout=60)
                    except Exception:
                        pass
                for f in futs:
                    try:
                        f.result(timeout=60)
                    except Exception:
                        pass

                handoff_stats = compute_window_stats(m_h0, m_h1, t_h0, t_h1, all_ts)
                handoff_stats['handoffs_completed'] = c1 - c0
                handoff_stats['handoff_rate_req_s'] = round((c1 - c0) / max(1e-6, t_h1 - t_h0), 2)
                handoff_stats['delta_steady_itl_ms'] = round(
                    handoff_stats['steady_stream_itl_ms'] - quiet_stats['steady_stream_itl_ms'], 2
                )
                handoff_stats['delta_pct'] = round(
                    100.0 * (handoff_stats['steady_stream_itl_ms'] / max(1e-6, quiet_stats['steady_stream_itl_ms']) - 1.0),
                    2,
                )
                log(args.tag, f'  [{conc} HANDOFF] {handoff_stats}')
                results['levels'][f'd{conc}'] = {'quiet': quiet_stats, 'handoff': handoff_stats}

            for _ in range(100):
                if parse_metrics(d0_url).get('vllm:num_requests_running', 0) == 0:
                    break
                time.sleep(0.3)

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
