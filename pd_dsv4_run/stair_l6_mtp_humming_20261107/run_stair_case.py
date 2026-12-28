#!/usr/bin/env python3
"""Run the decode staircase of 2026-10-29 (bench_decode_staircase.py, group 4,
up to 256 running) on a 1P1D pair; runs on the P host next to run_spec_case.py.

GPU-idle check on both hosts -> P and D (start_spec.sh, knobs from the
environment) -> reference proxy (mc_proxy.py) -> staircase driver -> teardown,
D's log copied next to P's.
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path

from run_spec_case import (P_BOOTSTRAP, P_PORT, PASS_PREFIXES, PROXY_PORT, Part, _gpus_free, _healthy, _interrupt,
                           _ssh, _start, _stop)


def run(args: argparse.Namespace) -> None:
    scripts = Path(args.scripts_dir).resolve()
    case = Path(args.run_root).resolve() / args.label
    (case / 'parts').mkdir(parents=True, exist_ok=False)
    hosts = [args.p_host, args.d_host]
    no_proxy = ','.join(['127.0.0.1', 'localhost'] + hosts)
    env = dict(os.environ)
    env.update({'MODEL_PATH': args.model_path, 'GROUP_HOSTS': ' '.join(hosts), 'HF_HUB_OFFLINE': '1',
                'VLLM_NO_USAGE_STATS': '1', 'no_proxy': no_proxy, 'NO_PROXY': no_proxy})
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        env.pop(key, None)
    p = Part('prefill', args.p_host, args.p_port, case)
    d = Part('decode', args.d_host, 8200, case)
    helpers, sinks, started = [], [], []
    follower = None
    status = {
        'label': args.label, 'p_host': args.p_host, 'd_host': args.d_host, 'model_path': args.model_path,
        'max_running': args.max_running, 'status': 'starting',
        'env_overrides': {k: env[k] for k in sorted(env) if k.startswith(PASS_PREFIXES)},
        'case_start_wall': time.time(),
    }

    def save() -> None:
        (case / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')

    try:
        if not _gpus_free(hosts):
            raise RuntimeError('GPUs not idle before the case')
        for part in (p, d):
            started.append(part)
            part.start(env, scripts)
        follower = subprocess.Popen(
            ['bash', '-c', f'{shlex.join(_ssh(d.host))} "tail -n +1 -F {d.parts}/d0.log" '
                           f"| awk '{{print; fflush()}}' > {d.parts}/d0.log"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        deadline = time.monotonic() + 1800
        while not (_healthy(f'{p.url}/health') and _healthy(f'{d.url}/health')):
            if time.monotonic() > deadline:
                raise TimeoutError('instances did not become healthy in 1800 s')
            for part in (p, d):
                if not part.alive():
                    raise RuntimeError(f'{part.tag} exited during startup')
            time.sleep(10)
        status['services_ready_wall'] = time.time()
        save()

        proxy, sink = _start([
            args.vllm_python, str(scripts / 'mc_proxy.py'), '--port', str(PROXY_PORT),
            '--prefiller-hosts', p.host, '--prefiller-ports', str(p.port),
            '--prefiller-bootstrap-ports', str(P_BOOTSTRAP),
            '--decoder-hosts', d.host, '--decoder-ports', str(d.port),
            '--prefill-routing', 'session', '--decode-routing', 'least_loaded',
            '--request-log', str(case / 'requests.jsonl'),
        ], case / 'proxy.log', env, case)
        helpers.append(proxy)
        sinks.append(sink)
        deadline = time.monotonic() + 300
        while not _healthy(f'http://127.0.0.1:{PROXY_PORT}/healthcheck'):
            if proxy.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError('proxy did not become ready')
            time.sleep(2)

        command = [
            args.vllm_python, str(scripts / 'bench_decode_staircase.py'),
            '--url', f'http://127.0.0.1:{PROXY_PORT}', '--model', 'dsv4-pro',
            '--decode-metrics', f'{d.url}/metrics', '--prefill-metrics', f'{p.url}/metrics',
            '--group-size', str(args.group_size), '--max-seconds', '3600',
            '--out', str(case / 'staircase'), '--max-running', str(args.max_running),
            '--max-tokens', str(args.max_tokens),
        ]
        if args.profile_at:
            command += ['--profile-at', args.profile_at, '--profile-hold', str(args.profile_hold)]
        status['command'] = command
        status['client_start_wall'] = time.time()
        save()
        with (case / 'client.log').open('w', buffering=1) as client_log:
            client = subprocess.Popen(command, cwd=scripts, stdout=client_log, stderr=subprocess.STDOUT, env=env,
                                      start_new_session=True)
            helpers.append(client)
            while client.poll() is None:
                time.sleep(10)
                if not d.alive() or not p.alive():
                    raise RuntimeError('an instance exited during the run')
        status['client_end_wall'] = time.time()
        status['client_returncode'] = client.returncode
        if client.returncode != 0:
            raise RuntimeError(f'staircase driver exited with {client.returncode}')
        status['status'] = 'completed'
    except BaseException as exc:
        status['status'] = 'failed'
        status['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        save()
        for process in reversed(helpers):
            _stop(process)
        for stopper in [part.stop() for part in started]:
            try:
                stopper.wait(timeout=150)
            except subprocess.TimeoutExpired:
                stopper.kill()
        if follower is not None:
            try:
                os.killpg(follower.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        subprocess.run(f'{shlex.join(_ssh(d.host))} "tar -C {d.parts} -cf - ." | tar -C {d.parts} -xf -',
                       shell=True, check=False)
        for sink in sinks:
            sink.close()
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline and not _gpus_free(hosts):
            time.sleep(5)
        status['teardown_end_wall'] = time.time()
        save()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--p-host', required=True)
    parser.add_argument('--p-port', type=int, default=P_PORT)
    parser.add_argument('--d-host', required=True)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--group-size', type=int, default=4)
    parser.add_argument('--max-running', type=int, default=256)
    parser.add_argument('--max-tokens', type=int, default=32768)
    parser.add_argument('--profile-at', default='', help='batch sizes for D torch traces, e.g. 64,68 (D_PROFILER_DIR)')
    parser.add_argument('--profile-hold', type=float, default=60.0)
    parser.add_argument('--scripts-dir', default=str(Path(__file__).resolve().parent))
    parser.add_argument('--vllm-python', default='/dockerdata/.vllm_main/bin/python')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, _interrupt)
    run(args)


if __name__ == '__main__':
    main()
