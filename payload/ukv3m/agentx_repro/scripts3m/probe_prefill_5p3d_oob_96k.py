#!/usr/bin/env python3
"""Deterministic 32-GPU 3P1D (1 co-located P+D pair + 1 helper 2xP pair) probe.

Reproduces the 5P3D co-located Prefill + OOB zero-token import contention in ~7
minutes total wall time (120s steady high-concurrency prefill + import wave),
and extracts the 4 hard metrics from PLAN_ukv_hg18_prefill_5p3d_oob_drain:
  1) P0 effective compute throughput (vllm:prompt_tokens_total - hit tokens)/dt
     and vLLM Avg prompt throughput;
  2) P0 EngineCore >=2s and >=3s stall seconds & count;
  3) P0 export_queued -> swap_packed_slots p50 / p90 (overall & on OOB import steps);
  4) VLLM_ENGINE_STEP_TRACE update>flush mean / slow10% ms.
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
MOONCAKE_DIR = '/dockerdata/ukv3m/venv_hk0118/lib/python3.12/site-packages/mooncake'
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


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return round(s[idx], 2)


def build_shared_text(rng: random.Random, approx_tokens: int, p0_url: str) -> str:
    lines = [f'共享前缀记录{i}：编号{i}箱子的颜色是{rng.choice(COLORS)}，状态正常。' for i in range(6500)]
    base = '\n'.join(lines)
    toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {'model': MODEL, 'messages': [{'role': 'user', 'content': base}], 'add_generation_prompt': False},
    ))['tokens']
    ratio = approx_tokens / max(1, len(toks))
    need_lines = max(100, int(len(lines) * ratio))
    while len(lines) < need_lines:
        lines.extend(lines[: min(need_lines - len(lines), len(lines))])
    return '\n'.join(lines[:need_lines])


def parse_prom(url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in http_req(f'{url}/metrics', timeout=15.0).splitlines():
        if line.startswith('#') or not line.strip():
            continue
        for key in (
            'vllm:prompt_tokens_total',
            'vllm:prefix_cache_queries_total',
            'vllm:prefix_cache_hits_total',
            'vllm:external_prefix_cache_queries_total',
            'vllm:external_prefix_cache_hits_total',
            'vllm:generation_tokens_total',
            'vllm:num_requests_running',
            'vllm:num_requests_waiting',
            'vllm:kv_cache_usage_perc',
        ):
            if line.startswith(key + '{') or line.startswith(key + ' '):
                try:
                    out[key] = out.get(key, 0.0) + float(line.split()[-1])
                except ValueError:
                    pass
    return out


def analyze_p0_prefill_log(log_text: str) -> dict:
    export_q: dict[str, int] = {}
    swap_ts: dict[str, int] = {}
    zero_imp_wall_ts: list[float] = []
    engine_step_lines: list[str] = []
    prompt_tput_samples: list[float] = []

    re_exp = re.compile(r'Mooncake export queued: request=(\S+).*?export_ts_ns=(\d+)')
    re_swp = re.compile(r'UKV C4A swap_packed_slots: request=(\S+).*?swap_ts_ns=(\d+)')
    re_tput = re.compile(r'Avg prompt throughput:\s*([0-9.]+)\s*tokens/s')
    re_wall = re.compile(r'\b(\d{2}):(\d{2}):(\d{2})\b')

    last_ec_sec: int | None = None
    stalls_ge_2s = 0
    stalls_ge_3s = 0
    stall_sec_sum = 0

    for line in log_text.splitlines():
        m = re_exp.search(line)
        if m:
            export_q[m.group(1)] = int(m.group(2))
        m = re_swp.search(line)
        if m:
            swap_ts[m.group(1)] = int(m.group(2))
        m = re_tput.search(line)
        if m:
            val = float(m.group(1))
            if val > 100.0:
                prompt_tput_samples.append(val)
        if 'engine-step' in line or 'turnaround' in line:
            engine_step_lines.append(line.strip())
        if 'UKV zero-token import completed:' in line:
            mw = re_wall.search(line)
            if mw:
                zero_imp_wall_ts.append(int(mw.group(1)) * 3600 + int(mw.group(2)) * 60 + int(mw.group(3)))
        if 'EngineCore' in line:
            mw = re_wall.search(line)
            if mw:
                sec = int(mw.group(1)) * 3600 + int(mw.group(2)) * 60 + int(mw.group(3))
                if last_ec_sec is not None:
                    gap = sec - last_ec_sec
                    if 2 <= gap <= 30:
                        stalls_ge_2s += 1
                        stall_sec_sum += gap
                        if gap >= 3:
                            stalls_ge_3s += 1
                last_ec_sec = sec

    exp_to_swap_ms = [
        (swap_ts[r] - eq) / 1e6
        for r, eq in export_q.items()
        if r in swap_ts and swap_ts[r] >= eq
    ]

    upd_flush_vals: list[float] = []
    for sl in engine_step_lines:
        for m in re.finditer(r'update>flush=([0-9.]+)', sl):
            upd_flush_vals.append(float(m.group(1)))

    return {
        'zero_token_imports_completed': len(zero_imp_wall_ts),
        'c4a_exports_paired': len(exp_to_swap_ms),
        'export_q_to_swap_p50_ms': percentile(exp_to_swap_ms, 0.50),
        'export_q_to_swap_p90_ms': percentile(exp_to_swap_ms, 0.90),
        'export_q_to_swap_max_ms': round(max(exp_to_swap_ms), 2) if exp_to_swap_ms else 0.0,
        'update_to_flush_ms_samples': upd_flush_vals,
        'update_to_flush_mean_ms': round(sum(upd_flush_vals) / len(upd_flush_vals), 3) if upd_flush_vals else 0.0,
        'ec_log_gaps_ge_2s_count': stalls_ge_2s,
        'ec_log_gaps_ge_3s_count': stalls_ge_3s,
        'ec_log_gaps_ge_2s_sum_s': stall_sec_sum,
        'avg_logged_prompt_tok_s': round(sum(prompt_tput_samples) / len(prompt_tput_samples), 1) if prompt_tput_samples else 0.0,
        'engine_step_trace_tail': engine_step_lines[-6:],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--tree', required=True)
    ap.add_argument('--mode-env', required=True)
    ap.add_argument('--main-pair', required=True, help='NAME:HOST_A:HOST_B:PAIR_ENV')
    ap.add_argument('--helper-pair', required=True, help='NAME:HOST_A:HOST_B:PAIR_ENV')
    ap.add_argument('--store-host', required=True)
    ap.add_argument('--store-port', type=int, default=50061)
    ap.add_argument('--store-metrics-port', type=int, default=19003)
    ap.add_argument('--front-port', type=int, default=8321)
    ap.add_argument('--concurrency', type=int, default=32)
    ap.add_argument('--duration-s', type=float, default=120.0)
    ap.add_argument('--shared-tokens', type=int, default=90000)
    ap.add_argument('--helper-hop-overhead-tokens', type=int, default=0)
    ap.add_argument('--helper-max-compute-inflight', type=int, default=10)
    ap.add_argument('--vllm-py', default='/dockerdata/ukv3m/venv_hk0118/bin/python')
    args = ap.parse_args()

    m_name, m_a, m_b, m_env = args.main_pair.split(':')
    h_name, h_a, h_b, h_env = args.helper_pair.split(':')
    all_hosts = [m_a, m_b, h_a, h_b]

    run_dir = Path(RUN_ROOT) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    d_m = f'{run_dir}/pair_{m_name}'
    d_h = f'{run_dir}/pair_{h_name}'

    for h in all_hosts:
        ssh(h, f'/tmp/killvllm.sh >/dev/null 2>&1 || true; pkill -f "[m]ooncake_client|[u]kv_pair_proxy|[r]un_case_3m|[p]air_up" 2>/dev/null || true; rm -rf {d_m} {d_h}')
    ssh(args.store_host, f'pkill -f "mooncake_master.*--rpc_port {args.store_port}" 2>/dev/null || true')
    time.sleep(3)

    # Start shared Mooncake Master on store_host:store_port
    ssh(
        args.store_host,
        f'mkdir -p {run_dir} && (setsid nohup {MOONCAKE_DIR}/mooncake_master '
        f'--rpc_address {args.store_host} --rpc_port {args.store_port} '
        f'--metrics_port {args.store_metrics_port} > {run_dir}/store_master.log 2>&1 < /dev/null &)',
    )
    for _ in range(30):
        if port_open(args.store_host, args.store_port):
            break
        time.sleep(1)
    else:
        raise RuntimeError(f'mooncake_master failed on {args.store_host}:{args.store_port}')

    shared_env = f'AGX_SHARED_STORE={args.store_host}:{args.store_port}'
    ssh(
        m_a,
        f'mkdir -p {d_m} && cd {SCRIPTS} && ({shared_env} UKV_TREE_NAME={args.tree} '
        f'UKV_MODE_ENV={args.mode_env} setsid nohup bash pair_up.sh {m_env} {d_m} {d_m}/STOP > {d_m}.out 2>&1 < /dev/null &)',
    )
    ssh(
        h_a,
        f'mkdir -p {d_h} && cd {SCRIPTS} && ({shared_env} UKV_TREE_NAME={args.tree} '
        f'UKV_MODE_ENV={args.mode_env} setsid nohup bash pair_up_2p.sh {h_env} {d_h} {d_h}/STOP > {d_h}.out 2>&1 < /dev/null &)',
    )

    log(args.tag, f'Waiting for main={m_name} ({m_a}) + helper={h_name} ({h_a}) on tree={args.tree}...')
    deadline = time.monotonic() + 1800
    while True:
        sm = pair_state(m_a, d_m)
        sh = pair_state(h_a, d_h)
        if sm in ('failed', 'done') or sh in ('failed', 'done'):
            tail_m = ssh(m_a, f'tail -n 35 {d_m}/orchestrator.log {d_m}/p*/*/prefill.log 2>/dev/null || true')
            tail_h = ssh(h_a, f'tail -n 35 {d_h}/orchestrator.log {d_h}/p*/*/prefill_a.log 2>/dev/null || true')
            raise RuntimeError(f'3P1D failed ({sm=}, {sh=}):\n{tail_m}\n---\n{tail_h}')
        if sm == 'ready' and sh == 'ready':
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f'Timeout waiting for READY ({sm=}, {sh=})')
        time.sleep(10)
    log(args.tag, f'Both pairs READY! Launching ukv_pair_proxy_rs.py on :{args.front_port}...')

    front_cmd = [
        args.vllm_py, f'{SCRIPTS}/ukv_pair_proxy_rs.py',
        '--host', '0.0.0.0', '--port', str(args.front_port),
        '--prefiller-hosts', m_a, '--prefiller-ports', '8100',
        '--decoder-hosts', m_a, '--decoder-ports', '8200',
        '--helper-prefiller-hosts', h_a, h_a, '--helper-prefiller-ports', '8100', '8101',
        '--helper-min-tokens', '2048',
        '--helper-hop-overhead-tokens', str(args.helper_hop_overhead_tokens),
        '--helper-max-compute-inflight', str(args.helper_max_compute_inflight),
        '--helper-max-lease-inflight', '36',
        '--helper-mode', 'import',
        '--token-aware-least-loaded',
        '--decode-token-soft-cap', '5000000',
        '--handoff-inflight-soft-cap', '12',
        '--pair-decode',
        '--inject-thinking-high',
        '--request-log', str(run_dir / 'requests.jsonl'),
    ]
    env = dict(
        os.environ,
        HF_HUB_OFFLINE='1',
        no_proxy=','.join(['127.0.0.1', 'localhost', m_a, h_a]),
        NO_PROXY=','.join(['127.0.0.1', 'localhost', m_a, h_a]),
    )
    front_log = (run_dir / 'front_proxy.log').open('w', buffering=1)
    front = subprocess.Popen(front_cmd, stdout=front_log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    for _ in range(30):
        if port_open('127.0.0.1', args.front_port):
            break
        time.sleep(1)

    proxy_url = f'http://127.0.0.1:{args.front_port}'
    p0_url = f'http://{m_a}:8100'
    hp0_url = f'http://{h_a}:8100'
    hp1_url = f'http://{h_a}:8101'
    d0_url = f'http://{m_a}:8200'

    try:
        # Pair & helper warmup checks (establishes NIXL handshakes)
        http_req(f'{proxy_url}/v1/completions', {'model': MODEL, 'prompt': 'Warmup direct.', 'max_tokens': 8, 'temperature': 0}, {'X-PD-Route': '0,0'})
        for hi in (0, 1):
            http_req(
                f'{proxy_url}/v1/chat/completions',
                {'model': MODEL, 'messages': [{'role': 'user', 'content': f'Helper {hi} check. ' * 80}], 'max_tokens': 8, 'temperature': 0},
                {'X-PD-Route': f'h{hi}:0,0'},
            )

        rng = random.Random(1234)
        shared_text = build_shared_text(rng, args.shared_tokens, p0_url)
        log(args.tag, f'Warming ~{args.shared_tokens}-token shared prefix into Mooncake Store...')
        http_req(
            f'{proxy_url}/v1/chat/completions',
            {'model': MODEL, 'messages': [{'role': 'user', 'content': shared_text + '\n请简短确认收到。'}], 'max_tokens': 16, 'temperature': 0.0},
        )
        time.sleep(2.0)

        # Pre-build 96 distinct prompts (~90K shared + ~6K unique suffix)
        suffixes = []
        for idx in range(96):
            tail = ' '.join(f'样本{idx}-{j}:{rng.choice(COLORS)}-{rng.randint(1000,9999)}' for j in range(950))
            suffixes.append(f'\n{tail}\n请总结规律{idx}：')

        stop_ev = threading.Event()
        completed = [0]
        errors = [0]
        latencies: list[float] = []
        lock = threading.Lock()

        def worker_fn(wid: int) -> None:
            seq = wid
            while not stop_ev.is_set():
                content = shared_text + suffixes[seq % len(suffixes)] + f' (run={seq})'
                seq += args.concurrency
                body = {
                    'model': MODEL,
                    'messages': [{'role': 'user', 'content': content}],
                    'max_tokens': 16,
                    'temperature': 0.6,
                    'ignore_eos': True,
                    'stream': True,
                }
                req = urllib.request.Request(
                    f'{proxy_url}/v1/chat/completions',
                    data=json.dumps(body).encode(),
                    headers={'Content-Type': 'application/json', 'X-Correlation-ID': f'sess-{wid}-{seq}'},
                    method='POST',
                )
                t_req = time.monotonic()
                try:
                    with OPENER.open(req, timeout=600.0) as resp:
                        for _ in resp:
                            if stop_ev.is_set():
                                break
                    if not stop_ev.is_set():
                        with lock:
                            completed[0] += 1
                            latencies.append(time.monotonic() - t_req)
                except Exception:
                    if not stop_ev.is_set():
                        with lock:
                            errors[0] += 1
                    time.sleep(0.2)

        log(args.tag, f'Starting {args.concurrency} concurrent 96K (90K shared + 6K unique) streams for {args.duration_s}s...')
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [pool.submit(worker_fn, w) for w in range(args.concurrency)]
            # Warmup 20s so pipeline & helper imports reach full steady saturation
            time.sleep(20.0)
            m_p0_0 = parse_prom(p0_url)
            m_hp0_0 = parse_prom(hp0_url)
            m_hp1_0 = parse_prom(hp1_url)
            with lock:
                c0 = completed[0]
                e0 = errors[0]
            t0 = time.monotonic()

            p0_idle_samples = 0
            total_samples = 0
            measure_s = max(20.0, args.duration_s - 20.0)
            end_mono = t0 + measure_s
            while time.monotonic() < end_mono:
                time.sleep(2.0)
                try:
                    pm = parse_prom(p0_url)
                    total_samples += 1
                    if pm.get('vllm:num_requests_running', 0) == 0 and pm.get('vllm:num_requests_waiting', 0) == 0:
                        p0_idle_samples += 1
                except Exception:
                    pass

            m_p0_1 = parse_prom(p0_url)
            m_hp0_1 = parse_prom(hp0_url)
            m_hp1_1 = parse_prom(hp1_url)
            t1 = time.monotonic()
            with lock:
                c1 = completed[0]
                e1 = errors[0]

            stop_ev.set()
            for f in futs:
                try:
                    f.result(timeout=30)
                except Exception:
                    pass

        dt = max(1e-6, t1 - t0)

        def computed_rate(a: dict, b: dict) -> float:
            ext_q = b.get('vllm:external_prefix_cache_queries_total', 0.0) - a.get('vllm:external_prefix_cache_queries_total', 0.0)
            ext_h = b.get('vllm:external_prefix_cache_hits_total', 0.0) - a.get('vllm:external_prefix_cache_hits_total', 0.0)
            if ext_q > 0:
                return round(max(0.0, ext_q - ext_h) / dt, 1)
            tot = b.get('vllm:prompt_tokens_total', 0.0) - a.get('vllm:prompt_tokens_total', 0.0)
            loc = b.get('vllm:prefix_cache_hits_total', 0.0) - a.get('vllm:prefix_cache_hits_total', 0.0)
            return round(max(0.0, tot - loc - ext_h) / dt, 1)

        p0_log_txt = ssh(m_a, f'cat {d_m}/p*/*/prefill.log 2>/dev/null || true', timeout=120.0)
        log_stats = analyze_p0_prefill_log(p0_log_txt)

        summary = {
            'tag': args.tag,
            'tree': args.tree,
            'mode_env': args.mode_env,
            'measure_window_s': round(dt, 2),
            'completed_in_window': c1 - c0,
            'qps_in_window': round((c1 - c0) / dt, 2),
            'errors_in_window': e1 - e0,
            'e2e_p50_s': percentile(latencies, 0.50),
            'p0_computed_prompt_tok_s': computed_rate(m_p0_0, m_p0_1),
            'hp0_computed_prompt_tok_s': computed_rate(m_hp0_0, m_hp0_1),
            'hp1_computed_prompt_tok_s': computed_rate(m_hp1_0, m_hp1_1),
            'p0_idle_ratio_pct': round(100.0 * p0_idle_samples / max(1, total_samples), 2),
            **log_stats,
        }
        (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
        log(args.tag, f'SUMMARY: {json.dumps(summary, ensure_ascii=False)}')
    finally:
        front.terminate()
        front_log.close()
        ssh(m_a, f'touch {d_m}/STOP >/dev/null 2>&1 || true')
        ssh(h_a, f'touch {d_h}/STOP >/dev/null 2>&1 || true')
        time.sleep(3)
        for h in all_hosts:
            ssh(h, '/tmp/killvllm.sh >/dev/null 2>&1 || true; pkill -f "[m]ooncake_client|[u]kv_pair_proxy|[r]un_case_3m|[p]air_up" 2>/dev/null || true')
        ssh(args.store_host, f'pkill -f "mooncake_master.*--rpc_port {args.store_port}" 2>/dev/null || true')


if __name__ == '__main__':
    main()
