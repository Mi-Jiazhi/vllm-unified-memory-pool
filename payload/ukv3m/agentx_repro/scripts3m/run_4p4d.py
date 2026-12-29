#!/usr/bin/env python3
"""64-card Unified KV + MTP 4P4D AgentX run, driven from the head host.

Four host pairs each run one mode-3 P/D deployment (P and D PP2 x TP4, stage k on
host k, Unified KV peer fetch within the pair) through pair_up.sh: store, MPS,
engines, pair proxy, smoke_3m.py, then pair_hold.sh samples the pair and holds it
until this script touches its STOP file. Once every pair is READY, a front proxy
on this host (ukv_pair_proxy.py --sticky-prefill --pair-decode) pins each AgentX
session to one pair, and one AIPerf client runs `inferencex-agentx-mvp` against
it with the 12-node report's settings (seed 42, thinking high, window + 600 s
grace, request timeout 10,800 s, session headers from the correlation id).

Usage: run_4p4d.py --tag TAG --parallel 128 --duration 1800 [--tree ppbmtp2]
                   [--mode-env common_nomtp.env]
Writes RUN_ROOT/TAG/ here and RUN_ROOT/TAG/pair_<name>/ on each pair's A host.
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

AGX = '/dockerdata/ukv3m/agentx_repro'
SCRIPTS = f'{AGX}/scripts3m'
RUN_ROOT = f'{AGX}/runs4p4d'
CLIENT_PY = f'{AGX}/aiperf-venv/bin/python'
VLLM_PY = '/dockerdata/ukv3m/venv/bin/python'
DATASET_DIR = ('/dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/'
               'snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740')
TOKENIZER = 'sgl-project/DeepSeek-V4-Flash-FP8'
SERVED_MODEL = 'dsv4-flash'
PAIRS = (  # name, A (stage 0, API servers), B
    ('pa', '28.12.129.54', '28.12.128.59'),
    ('pc', '28.12.129.189', '28.12.24.137'),
    ('pd', '28.12.128.93', '28.12.130.4'),
    ('pe', '28.12.25.175', '28.12.25.81'),
)
P_PORT, D_PORT, FRONT_PORT = 8100, 8200, 8300
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=/dev/null',
       '-o', 'LogLevel=ERROR', '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30', '-p', '36022']


def log(message: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {message}', flush=True)


def ssh(host: str, command: str, timeout: float = 120.0) -> str:
    result = subprocess.run(SSH + [f'root@{host}', command], capture_output=True, text=True, timeout=timeout)
    return result.stdout


def healthy(url: str, timeout: float = 3.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as response:
            return response.status == 200
    except OSError:
        return False


def post(url: str, body: dict, headers: dict, timeout: float = 900.0) -> str:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json', **headers})
    with opener.open(request, timeout=timeout) as response:
        return response.read().decode()


def pair_dir(tag: str, name: str) -> str:
    return f'{RUN_ROOT}/{tag}/pair_{name}'


def pair_state(tag: str, name: str, a: str) -> str:
    d = pair_dir(tag, name)
    return ssh(a, f'if ls {d}/FAILED_* >/dev/null 2>&1; then echo failed; '
                  f'elif grep -q "all done" {d}/orchestrator.log 2>/dev/null; then echo done; '
                  f'elif ls {d}/p*/*/READY >/dev/null 2>&1; then echo ready; '
                  f'else echo starting; fi').strip() or 'unreachable'


def idle_gpus(host: str) -> bool:
    used = ssh(host, 'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits').split()
    return len(used) == 8 and all(float(v) < 2048 for v in used)


def stop_pairs(tag: str) -> None:
    for name, a, _ in PAIRS:
        ssh(a, f'mkdir -p {pair_dir(tag, name)} && touch {pair_dir(tag, name)}/STOP')


def wait_pairs_done(tag: str, timeout: float = 900.0) -> dict:
    deadline = time.monotonic() + timeout
    states = {}
    while time.monotonic() < deadline:
        states = {name: pair_state(tag, name, a) for name, a, _ in PAIRS}
        if all(s in ('done', 'failed') for s in states.values()):
            break
        time.sleep(15)
    return states


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', required=True)
    parser.add_argument('--parallel', type=int, default=128)
    parser.add_argument('--duration', type=int, default=1800)
    parser.add_argument('--grace', type=float, default=600.0)
    parser.add_argument('--tree', default='ppbmtp2')
    # Deployment config sourced by run_3m_mtp.sh after common.env.
    parser.add_argument('--mode-env', default='common_mtp.env')
    parser.add_argument('--ready-timeout', type=float, default=3600.0)
    args = parser.parse_args()

    run = Path(RUN_ROOT) / args.tag
    run.mkdir(parents=True, exist_ok=False)
    status = {'tag': args.tag, 'parallel': args.parallel, 'duration': args.duration, 'tree': args.tree,
              'mode_env': args.mode_env, 'pairs': PAIRS, 'start_wall': time.time(), 'status': 'starting'}

    def save() -> None:
        (run / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')

    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt('SIGTERM')))
    front = client = None
    started = False
    try:
        busy = [h for _, a, b in PAIRS for h in (a, b) if not idle_gpus(h)]
        if busy:
            raise RuntimeError(f'GPUs busy on {busy}')
        started = True
        for name, a, _ in PAIRS:
            d = pair_dir(args.tag, name)
            ssh(a, f'mkdir -p {d} && cd {SCRIPTS} && (UKV_TREE_NAME={args.tree} UKV_MODE_ENV={args.mode_env} '
                   f'setsid nohup bash pair_up.sh pair_{name}.env {d} {d}/STOP > {d}.out 2>&1 < /dev/null &)')
        log('pairs launched')
        deadline = time.monotonic() + args.ready_timeout
        while True:
            states = {name: pair_state(args.tag, name, a) for name, a, _ in PAIRS}
            status['pair_states'] = states
            if any(s in ('failed', 'done') for s in states.values()):
                raise RuntimeError(f'a pair failed before READY: {states}')
            if all(s == 'ready' for s in states.values()):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f'pairs not READY: {states}')
            time.sleep(20)
        status['ready_wall'] = time.time()
        log(f'all pairs READY after {status["ready_wall"] - status["start_wall"]:.0f} s')

        a_hosts = [a for _, a, _ in PAIRS]
        front_cmd = [VLLM_PY, f'{SCRIPTS}/ukv_pair_proxy.py', '--host', '0.0.0.0', '--port', str(FRONT_PORT),
                     '--prefiller-hosts', *a_hosts, '--prefiller-ports', *[str(P_PORT)] * len(a_hosts),
                     '--decoder-hosts', *a_hosts, '--decoder-ports', *[str(D_PORT)] * len(a_hosts),
                     '--sticky-prefill', '--pair-decode', '--inject-thinking-high',
                     '--request-log', str(run / 'requests.jsonl')]
        env = dict(os.environ, HF_HUB_OFFLINE='1', HF_HOME='/dockerdata/.cache/huggingface',
                   AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID='true',
                   no_proxy=','.join(['127.0.0.1', 'localhost'] + a_hosts),
                   NO_PROXY=','.join(['127.0.0.1', 'localhost'] + a_hosts))
        for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
            env.pop(key, None)
        front_log = (run / 'front_proxy.log').open('w', buffering=1)
        front = subprocess.Popen(front_cmd, stdout=front_log, stderr=subprocess.STDOUT, env=env,
                                 start_new_session=True)
        for _ in range(60):
            if healthy(f'http://127.0.0.1:{FRONT_PORT}/healthcheck'):
                break
            time.sleep(2)
        else:
            raise RuntimeError('front proxy did not become ready')
        # One routed request per pair end to end; logged apart from the benchmark.
        for i, (name, _, _) in enumerate(PAIRS):
            post(f'http://127.0.0.1:{FRONT_PORT}/v1/completions',
                 {'model': SERVED_MODEL, 'prompt': f'Front proxy check for pair {name}.', 'max_tokens': 16,
                  'temperature': 0}, {'X-PD-Route': f'{i},{i}'})
        if (run / 'requests.jsonl').exists():
            (run / 'requests.jsonl').rename(run / 'requests_check.jsonl')
        log('front proxy checked on every pair')

        command = [
            CLIENT_PY, '-m', 'aiperf', 'profile',
            '--scenario', 'inferencex-agentx-mvp',
            '--url', f'http://127.0.0.1:{FRONT_PORT}',
            '--endpoint-type', 'chat',
            '--model', SERVED_MODEL,
            '--concurrency', str(args.parallel),
            '--benchmark-duration', str(float(args.duration)),
            '--random-seed', '42',
            '--use-server-token-count',
            '--artifact-dir', str(run / 'perf_out' / 'aiperf'),
            '--ui', 'simple',
            '--tokenizer', TOKENIZER,
            '--request-timeout-seconds', '10800',
            '--benchmark-grace-period', str(args.grace),
            '--max-context-length', '262144',
            '--num-dataset-entries', str(args.parallel),
            '--hf-weka-dataset', DATASET_DIR,
            '--unsafe-override',
        ]
        status['command'] = command
        status['client_start_wall'] = time.time()
        status['status'] = 'running'
        save()
        aiperf_log = run / 'perf_out' / 'aiperf' / 'logs' / 'aiperf.log'
        with (run / 'client.log').open('w', buffering=1) as client_log:
            client = subprocess.Popen(command, cwd=run, stdout=client_log, stderr=subprocess.STDOUT, env=env,
                                      start_new_session=True)
            checks = 0
            while client.poll() is None:
                time.sleep(30)
                if aiperf_log.exists() and 'entered FAILED state' in aiperf_log.read_text(errors='ignore'):
                    raise RuntimeError('AIPerf record processor failed; no records will be exported')
                checks += 1
                if checks % 4 == 0:
                    states = {name: pair_state(args.tag, name, a) for name, a, _ in PAIRS}
                    if any(s != 'ready' for s in states.values()):
                        raise RuntimeError(f'a pair left READY during the run: {states}')
        status['client_end_wall'] = time.time()
        status['client_returncode'] = client.returncode
        if client.returncode != 0:
            raise RuntimeError(f'AIPerf client exited with {client.returncode}')
        status['status'] = 'completed'
    except BaseException as exc:
        status['status'] = 'failed'
        status['error'] = f'{type(exc).__name__}: {exc}'
        log(status['error'])
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for process in (client, front):
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
        if started:
            stop_pairs(args.tag)
            status['pair_end_states'] = wait_pairs_done(args.tag)
        status['end_wall'] = time.time()
        save()
        log(f'end {status["status"]} pairs={status.get("pair_end_states")}')


if __name__ == '__main__':
    main()
