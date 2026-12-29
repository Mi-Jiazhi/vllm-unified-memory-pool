#!/usr/bin/env python3
"""Run mc_proxy + kv_sampler_12n + AIPerf AgentX against ALREADY-HEALTHY 2P2D DP8 endpoints."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import resource
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

AGX = '/dockerdata/ukv3m/agentx_repro'
CLIENT_PY = f'{AGX}/aiperf-venv/bin/python'
SC12N = f'{AGX}/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n'
SERVED_MODEL = 'mistral-large-4'
TOKENIZER = 'mistralai/Mistral-Large-4-1T-A52B'

SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR',
    '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def log(msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {msg}', flush=True)


def ssh(host: str, cmd: str, timeout: float = 180.0) -> str:
    res = subprocess.run(SSH + [f'root@{host}', cmd], capture_output=True, text=True, timeout=timeout)
    return res.stdout


def healthy(url: str, timeout: float = 3.0) -> bool:
    try:
        with OPENER.open(url, timeout=timeout) as resp:
            return resp.status == 200
    except OSError:
        return False


def post_json(url: str, body: dict, headers: dict, timeout: float = 600.0) -> str:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', **headers}, method='POST',
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def cleanup_host(host: str) -> None:
    cmd = (
        '/tmp/killvllm.sh >/dev/null 2>&1 || true; '
        'ps -eo pid=,args= | awk -v me=$$ '
        "'{pid=$1; $1=\"\"; a=$0; "
        'if (pid != me && (a ~ /mooncake_client|mooncake_master/)) print pid}\' '
        '| xargs -r kill -9 2>/dev/null || true'
    )
    ssh(host, cmd, timeout=90)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--sys-tag', choices=('base_dp8', 'hisparse_dp8'), required=True)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--dataset-dir', required=True)
    ap.add_argument('--p-hosts', nargs='+', required=True)
    ap.add_argument('--d-hosts', nargs='+', required=True)
    ap.add_argument('--proxy-port', type=int, required=True)
    ap.add_argument('--max-model-len', type=int, default=786432)
    ap.add_argument('--max-context-length', type=int, default=750000)
    ap.add_argument('--parallel', type=int, required=True)
    ap.add_argument('--duration', type=int, default=1800)
    ap.add_argument('--grace', type=float, default=600.0)
    ap.add_argument('--host-pool-gib-per-dp', type=int, default=64)
    ap.add_argument('--spec-method', default='dspark')
    ap.add_argument('--spec-k', type=int, default=3)
    ap.add_argument('--teardown-after', action='store_true')
    args = ap.parse_args()

    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))

    case_dir = Path(args.run_dir)
    (case_dir / 'parts').mkdir(parents=True, exist_ok=True)
    (case_dir / 'store').mkdir(parents=True, exist_ok=True)
    all_hosts = list(args.p_hosts) + list(args.d_hosts)
    no_proxy_str = ','.join(['127.0.0.1', 'localhost'] + all_hosts)

    instances = []
    for i, h in enumerate(args.p_hosts):
        instances.append({
            'name': f'p{i}', 'role': 'prefill', 'tp': 1, 'pp': 1, 'dp': 8,
            'hosts': [h], 'gpus': '0,1,2,3,4,5,6,7', 'port': 8100 + i, 'bootstrap_port': 8998 + i,
        })
    for i, h in enumerate(args.d_hosts):
        instances.append({
            'name': f'd{i}', 'role': 'decode', 'tp': 1, 'pp': 1, 'dp': 8,
            'hosts': [h], 'gpus': '0,1,2,3,4,5,6,7', 'port': 8200 + i, 'bootstrap_port': 8998,
        })

    status = {
        'group': args.sys_tag, 'model': SERVED_MODEL,
        'max_model_len': args.max_model_len, 'max_context_length': args.max_context_length,
        'parallel': args.parallel, 'duration': args.duration, 'grace': args.grace,
        'p_util': 0.97, 'd_util': 0.97, 'd_watermark': 0.05,
        'host_pool_gib_per_dp': args.host_pool_gib_per_dp if args.sys_tag == 'hisparse_dp8' else 0,
        'spec_method': args.spec_method, 'spec_k': args.spec_k,
        'dataset_dir': args.dataset_dir, 'instances': instances,
        'case_start_wall': time.time(), 'start_wall': time.time(), 'status': 'starting',
        'reused_live_servers': True,
    }

    def save_status() -> None:
        (case_dir / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')

    save_status()
    proxy_proc = sampler_proc = client_proc = None
    try:
        endpoints = (
            [(f'p{i}', f'http://{h}:{8100 + i}/health') for i, h in enumerate(args.p_hosts)]
            + [(f'd{i}', f'http://{h}:{8200 + i}/health') for i, h in enumerate(args.d_hosts)]
        )
        up = {k: healthy(u) for k, u in endpoints}
        if not all(up.values()):
            raise RuntimeError(f'Not all live endpoints are healthy: {up}')
        log(f'All {len(endpoints)} live endpoints verified HEALTHY!')

        env = os.environ.copy()
        for k in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
            env.pop(k, None)
        env['no_proxy'] = no_proxy_str
        env['NO_PROXY'] = no_proxy_str
        env['HF_HUB_OFFLINE'] = '1'
        env['TRANSFORMERS_OFFLINE'] = '1'

        proxy_cmd = [
            CLIENT_PY, f'{SC12N}/mc_proxy.py',
            '--host', '127.0.0.1', '--port', str(args.proxy_port),
            '--prefiller-hosts', *args.p_hosts,
            '--prefiller-ports', *[str(8100 + i) for i in range(len(args.p_hosts))],
            '--prefiller-bootstrap-ports', *[str(8998 + i) for i in range(len(args.p_hosts))],
            '--prefiller-dp-size', '8',
            '--decoder-hosts', *args.d_hosts,
            '--decoder-ports', *[str(8200 + i) for i in range(len(args.d_hosts))],
            '--prefill-routing', 'session', '--decode-routing', 'least_loaded',
            '--pd-protocol', 'mooncake',
            '--request-log', str(case_dir / 'requests.jsonl.qa'),
            '--handoff-log', str(case_dir / 'handoff.jsonl.qa'),
        ]
        proxy_log_fp = (case_dir / 'proxy.log').open('w', buffering=1)
        proxy_proc = subprocess.Popen(
            proxy_cmd, stdout=proxy_log_fp, stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )
        for _ in range(30):
            if healthy(f'http://127.0.0.1:{args.proxy_port}/healthcheck'):
                break
            time.sleep(1)
        else:
            raise RuntimeError('mc_proxy did not become healthy')

        log('Running quick QA handshake (19 * 27 = 513)...')
        for pi in range(len(args.p_hosts)):
            for di in range(len(args.d_hosts)):
                out = post_json(
                    f'http://127.0.0.1:{args.proxy_port}/v1/chat/completions',
                    {
                        'model': SERVED_MODEL,
                        'messages': [{'role': 'user', 'content': 'Compute 19 * 27. Output only the integer.'}],
                        'max_tokens': 32, 'temperature': 0.0,
                    },
                    {'X-Force-Prefill-Idx': str(pi * 8), 'X-Force-Decode-Idx': str(di)},
                )
                txt = json.loads(out)['choices'][0]['message'].get('content') or ''
                assert '513' in txt, f'QA failed on P{pi}->D{di}: {txt!r}'
                log(f'  QA route P{pi}:0 -> D{di} PASS (513)')

        proxy_proc.terminate()
        proxy_proc.wait(timeout=15)
        proxy_cmd[-3] = str(case_dir / 'requests.jsonl')
        proxy_cmd[-1] = str(case_dir / 'handoff.jsonl')
        proxy_proc = subprocess.Popen(
            proxy_cmd, stdout=proxy_log_fp, stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )
        for _ in range(30):
            if healthy(f'http://127.0.0.1:{args.proxy_port}/healthcheck'):
                break
            time.sleep(1)

        local_ips = set(subprocess.check_output(['hostname', '-I'], text=True).split())
        local_ip = next(iter(local_ips), '127.0.0.1')
        sampler_cmd = [
            CLIENT_PY, f'{SC12N}/kv_sampler_12n.py',
            '--local-ip', local_ip, '--interval', '1.0', '--duration', '14400.0',
            '--output', str(case_dir / 'metrics.jsonl'),
        ]
        for inst in instances:
            sampler_cmd.extend(['--instance', f"{inst['name']}={inst['role']}@{inst['hosts'][0]}:{inst['port']}"])
        for h in all_hosts:
            if h not in local_ips:
                sampler_cmd.extend(['--remote-gpu-ssh', f"{h}={' '.join(SSH)} root@{h}"])
        sampler_log_fp = (case_dir / 'sampler.log').open('w', buffering=1)
        sampler_proc = subprocess.Popen(
            sampler_cmd, stdout=sampler_log_fp, stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )

        aiperf_cmd = [
            CLIENT_PY, '-m', 'aiperf', 'profile',
            '--scenario', 'inferencex-agentx-mvp',
            '--url', f'http://127.0.0.1:{args.proxy_port}',
            '--endpoint-type', 'chat', '--model', SERVED_MODEL,
            '--concurrency', str(args.parallel),
            '--benchmark-duration', str(float(args.duration)),
            '--random-seed', '42', '--use-server-token-count',
            '--artifact-dir', str(case_dir / 'perf_out' / 'aiperf'),
            '--ui', 'simple', '--tokenizer', TOKENIZER,
            '--request-timeout-seconds', '10800',
            '--benchmark-grace-period', str(args.grace),
            '--max-context-length', str(args.max_context_length),
            '--num-dataset-entries', str(args.parallel),
            '--hf-weka-dataset', args.dataset_dir,
            '--unsafe-override', '--burst-phase-starts',
        ]
        status['command'] = aiperf_cmd
        status['client_start_wall'] = time.time()
        status['status'] = 'running'
        save_status()

        aiperf_log = case_dir / 'perf_out' / 'aiperf' / 'logs' / 'aiperf.log'
        with (case_dir / 'client.log').open('w', buffering=1) as client_log:
            client_proc = subprocess.Popen(
                aiperf_cmd, cwd=case_dir, stdout=client_log, stderr=subprocess.STDOUT,
                env=env, start_new_session=True,
            )
            tick = 0
            while client_proc.poll() is None:
                time.sleep(15)
                tick += 1
                if tick % 2 == 0:
                    elapsed = time.time() - status['client_start_wall']
                    n_req = sum(1 for _ in open(case_dir / 'requests.jsonl')) if (case_dir / 'requests.jsonl').exists() else 0
                    log(f'  [{args.sys_tag} P={args.parallel} t={elapsed:6.0f}s] requests_dispatched={n_req}')
                if aiperf_log.exists() and 'entered FAILED state' in aiperf_log.read_text(errors='ignore'):
                    raise RuntimeError('AIPerf record processor entered FAILED state')

        status['client_end_wall'] = time.time()
        status['client_returncode'] = client_proc.returncode
        if client_proc.returncode != 0:
            raise RuntimeError(f'AIPerf exited with code {client_proc.returncode}')
        status['status'] = 'completed'
        log(f'=== [{args.sys_tag} P={args.parallel}] BENCHMARK COMPLETED SUCCESSFULLY ===')
    except BaseException as exc:
        status['status'] = 'failed'
        status['error'] = f'{type(exc).__name__}: {exc}'
        log(f'FAILED: {status["error"]}')
    finally:
        for proc in (client_proc, sampler_proc, proxy_proc):
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                    proc.wait(timeout=30)
                except Exception:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass
        for i, h in enumerate(args.p_hosts):
            out = ssh(h, f'cat $(ls -td /tmp/m4_dp8_* | head -1)/p{i}_r0.log 2>/dev/null || true', timeout=120)
            (case_dir / 'parts' / f'p{i}_r0.log').write_text(out, encoding='utf-8')
        for i, h in enumerate(args.d_hosts):
            out = ssh(h, f'cat $(ls -td /tmp/m4_dp8_* | head -1)/d{i}_r0.log 2>/dev/null || true', timeout=120)
            (case_dir / 'parts' / f'd{i}_r0.log').write_text(out, encoding='utf-8')
        if args.teardown_after:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_hosts)) as ex:
                list(ex.map(cleanup_host, all_hosts))
        status['end_wall'] = time.time()
        save_status()
        log(f'END [{args.sys_tag} P={args.parallel}] status={status["status"]}')
        if status['status'] != 'completed':
            sys.exit(1)


if __name__ == '__main__':
    main()
