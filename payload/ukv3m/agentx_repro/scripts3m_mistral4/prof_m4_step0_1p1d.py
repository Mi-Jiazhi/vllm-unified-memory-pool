#!/usr/bin/env python3
"""Step-0 1P1D fixed-bs (128K, DSpark k=3) ITL & torch.profiler diagnostic for Mistral-Large-4.

Compares on identical 128K unique prompts at matched bs = 2, 4, 8:
  - mode=ukv    (PP2xTP4, UnifiedKV opt_v1, configurable --ratio and --nvls-leader-only)
  - mode=nonukv (PP2xTP4, vanilla vLLM UNIFIED_KV=0)

Captures 15s clean decode ITL + exact accept_len + 2.0s torch.profiler (PP0 & PP1, with_stack=False)
at --profile-bs levels (default 4,8) and rsyncs traces locally.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
import numpy as np

sys.path.insert(0, '/dockerdata/ukv3m/agentx_repro/scripts3m')
sys.path.insert(0, '/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4')

import run_4p4d_glm51_dp4 as glm_run
import run_4p4d_mistral4_dp4 as m4_run
import run_2p2d_nonukv_pp2dp4_pp2tp4 as nonukv_run

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
VLLM_PY = '/dockerdata/ukv3m/venv_hk0118/bin/python'
SCRIPTS = '/dockerdata/ukv3m/agentx_repro/scripts3m'
SC12N = '/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n'


def log(tag: str, msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} [{tag}] {msg}', flush=True)


def http_post_empty(url: str, timeout: float = 60.0) -> tuple[int, str]:
    req = urllib.request.Request(url, data=b'', method='POST')
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode('utf-8', 'replace')


def get_d_metrics(host_a: str) -> dict:
    try:
        with OPENER.open(f'http://{host_a}:8200/metrics', timeout=5.0) as resp:
            txt = resp.read().decode('utf-8', 'replace')
    except Exception:
        return {}
    out = {}
    for key in (
        'vllm:kv_cache_usage_perc',
        'vllm:num_requests_running',
        'vllm:num_requests_waiting',
        'vllm:generation_tokens_total',
        'vllm:spec_decode_num_drafts_total',
        'vllm:spec_decode_num_accepted_tokens_total',
    ):
        m = re.search(rf'^{re.escape(key)}(?:\{{[^}}]*\}})?\s+([0-9eE.+\-]+)', txt, re.M)
        if m:
            out[key] = float(m.group(1))
    return out


def build_prompts(host_a: str, n: int, prompt_len: int) -> list[str]:
    """Build n unique ~prompt_len-token prompts using the server's /tokenize endpoint."""
    base_para = (
        "In distributed large language model serving, disaggregated prefill and decode stages "
        "exhibit fundamentally distinct compute-to-memory-bandwidth ratios across context lengths. "
        "Sparse attention indexers select top-k relevant key-value pages per token while mixture-of-experts "
        "layers stream routed expert weights from high-bandwidth memory across tensor and pipeline stages. "
    )
    # Probe token count of 100 copies
    probe = base_para * 100
    body = json.dumps({'model': 'mistral-large-4', 'prompt': probe}).encode()
    req = urllib.request.Request(
        f'http://{host_a}:8100/tokenize', data=body,
        headers={'Content-Type': 'application/json'},
    )
    with OPENER.open(req, timeout=60.0) as resp:
        tok_100 = json.loads(resp.read().decode())['count']
    reps = max(10, int(prompt_len * 100 / max(tok_100, 1)))
    body_text = base_para * reps
    prompts = []
    for i in range(n):
        rng = random.Random(1000 + i)
        uniq = ' '.join(f'seg{i}_k{j}_{rng.randint(1000,9999)}' for j in range(64))
        prompts.append(f'Session header {uniq}.\n\n{body_text}\n\nSummarize the architectural principles above in detail:')
    # Verify actual token count of prompt 0
    vbody = json.dumps({'model': 'mistral-large-4', 'prompt': prompts[0]}).encode()
    vreq = urllib.request.Request(
        f'http://{host_a}:8100/tokenize', data=vbody,
        headers={'Content-Type': 'application/json'},
    )
    with OPENER.open(vreq, timeout=120.0) as resp:
        actual = json.loads(resp.read().decode())['count']
    log('PROMPTS', f'Built {n} unique prompts, actual prompt0 tokens={actual} (target={prompt_len})')
    return prompts


def run_handshake(front_port: int, n_routes: int = 8) -> None:
    for i in range(n_routes):
        payload = json.dumps({
            'model': 'mistral-large-4',
            'messages': [{'role': 'user', 'content': f'Compute 19 * 27 (probe {i}). Answer with only the integer.'}],
            'max_tokens': 16,
            'temperature': 0.0,
            'stream': False,
        }).encode()
        req = urllib.request.Request(
            f'http://127.0.0.1:{front_port}/v1/chat/completions',
            data=payload,
            headers={'Content-Type': 'application/json', 'x-session-id': f'warmup-{i}'},
        )
        with OPENER.open(req, timeout=180.0) as resp:
            data = json.loads(resp.read().decode())
            txt = data['choices'][0]['message'].get('content', '').strip()
        log('WARMUP', f'  probe {i+1}/{n_routes}: {txt[:40]!r}')


def measure_fixed_bs(
    tag: str,
    front_port: int,
    host_a: str,
    host_b: str,
    bs: int,
    prompts: list[str],
    stabilize_s: float,
    measure_s: float,
    do_profile: bool,
    profile_s: float,
    remote_prof_dir: str,
    local_trace_dir: Path,
) -> dict:
    stop_evt = threading.Event()
    first_tok_events = [threading.Event() for _ in range(bs)]
    chunk_times: list[list[float]] = [[] for _ in range(bs)]
    errors: list[str] = []

    def worker(idx: int) -> None:
        conn = http.client.HTTPConnection('127.0.0.1', front_port, timeout=600)
        payload = json.dumps({
            'model': 'mistral-large-4',
            'messages': [{'role': 'user', 'content': prompts[idx]}],
            'max_tokens': 16384,
            'ignore_eos': True,
            'temperature': 0.6,
            'stream': True,
        })
        try:
            conn.request(
                'POST', '/v1/chat/completions', body=payload,
                headers={'Content-Type': 'application/json', 'x-session-id': f'bs{bs}-req{idx}'},
            )
            resp = conn.getresponse()
            if resp.status != 200:
                errors.append(f'req{idx} status={resp.status} body={resp.read(200)!r}')
                first_tok_events[idx].set()
                return
            while not stop_evt.is_set():
                line = resp.fp.readline()
                if not line:
                    break
                if not line.startswith(b'data: '):
                    continue
                if line.strip() == b'data: [DONE]':
                    break
                now = time.perf_counter()
                try:
                    obj = json.loads(line[6:])
                    delta = obj['choices'][0].get('delta', {})
                    if delta.get('content') is not None or delta.get('reasoning_content') is not None:
                        if not first_tok_events[idx].is_set():
                            first_tok_events[idx].set()
                        chunk_times[idx].append(now)
                except Exception:
                    pass
        except Exception as e:
            if not stop_evt.is_set():
                errors.append(f'req{idx} exc={e!r}')
            first_tok_events[idx].set()
        finally:
            try:
                conn.close()
            except Exception:
                pass

    log(tag, f'=== Launching bs={bs} concurrent 128K streams ===')
    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(bs)]
    for th in threads:
        th.start()
        time.sleep(0.15)

    for i, ev in enumerate(first_tok_events):
        if not ev.wait(timeout=600.0):
            errors.append(f'req{i} first_tok timeout')
    prefill_wall = time.perf_counter() - t0
    log(tag, f'  bs={bs}: all {bs} streams entered decode in {prefill_wall:.1f}s (errors={len(errors)})')
    if errors:
        stop_evt.set()
        return {'bs': bs, 'status': 'error', 'errors': errors}

    time.sleep(stabilize_s)
    m0 = get_d_metrics(host_a)
    win_start = time.perf_counter()
    time.sleep(measure_s)
    win_end = time.perf_counter()
    m1 = get_d_metrics(host_a)

    # Compute per-chunk ITL inside clean [win_start, win_end]
    itls_ms = []
    tot_chunks = 0
    for ts in chunk_times:
        in_win = [t for t in ts if win_start <= t <= win_end]
        tot_chunks += max(len(in_win) - 1, 0)
        for a, b in zip(in_win, in_win[1:]):
            itls_ms.append((b - a) * 1000.0)

    d_gen = (m1.get('vllm:generation_tokens_total', 0.0) - m0.get('vllm:generation_tokens_total', 0.0)) / max(win_end - win_start, 1e-6)
    d_drafts = m1.get('vllm:spec_decode_num_drafts_total', 0.0) - m0.get('vllm:spec_decode_num_drafts_total', 0.0)
    d_acc = m1.get('vllm:spec_decode_num_accepted_tokens_total', 0.0) - m0.get('vllm:spec_decode_num_accepted_tokens_total', 0.0)
    accept_len = (1.0 + d_acc / d_drafts) if d_drafts > 0 else 0.0
    itl_arr = np.array(itls_ms) if itls_ms else np.array([0.0])
    # Also compute exact decode step period = (d_gen / bs)^-1 * accept_len
    eff_itl_ms = (bs / d_gen * 1000.0) if d_gen > 0 else 0.0
    step_ms = eff_itl_ms * accept_len if accept_len > 0 else 0.0
    res = {
        'bs': bs,
        'status': 'ok',
        'prefill_wall_s': round(prefill_wall, 2),
        'd_gen_tok_s': round(d_gen, 2),
        'eff_itl_ms': round(eff_itl_ms, 3),
        'client_itl_mean_ms': round(float(itl_arr.mean()), 3),
        'client_itl_p50_ms': round(float(np.median(itl_arr)), 3),
        'client_itl_p90_ms': round(float(np.percentile(itl_arr, 90)), 3),
        'accept_len': round(accept_len, 3),
        'est_step_ms': round(step_ms, 3),
        'd_kv_pct': round(m1.get('vllm:kv_cache_usage_perc', 0.0) * 100.0, 2),
        'd_running': m1.get('vllm:num_requests_running', 0.0),
        'd_waiting': m1.get('vllm:num_requests_waiting', 0.0),
        'n_itl_samples': len(itls_ms),
    }
    log(tag, f'  bs={bs} CLEAN: gen={res["d_gen_tok_s"]} tok/s | eff_ITL={res["eff_itl_ms"]:.2f}ms | client_ITL(mean/p50/p90)={res["client_itl_mean_ms"]:.2f}/{res["client_itl_p50_ms"]:.2f}/{res["client_itl_p90_ms"]:.2f}ms | acc={res["accept_len"]:.3f} | step={res["est_step_ms"]:.2f}ms | D_kv={res["d_kv_pct"]}%')

    if do_profile:
        log(tag, f'  bs={bs}: capturing {profile_s}s torch.profiler...')
        for h in (host_a, host_b):
            glm_run.ssh(h, f'rm -rf {remote_prof_dir}/*.json* 2>/dev/null || true')
        st1, _ = http_post_empty(f'http://{host_a}:8200/start_profile')
        time.sleep(profile_s)
        st2, _ = http_post_empty(f'http://{host_a}:8200/stop_profile')
        log(tag, f'  bs={bs}: /start_profile={st1} /stop_profile={st2}, waiting 8s for gzip flush...')
        time.sleep(8.0)

    stop_evt.set()
    for th in threads:
        th.join(timeout=15.0)
    # Wait for D to drain requests before next bs
    for _ in range(30):
        m = get_d_metrics(host_a)
        if m.get('vllm:num_requests_running', 0) == 0 and m.get('vllm:num_requests_waiting', 0) == 0:
            break
        time.sleep(1.0)

    if do_profile:
        bs_dir = local_trace_dir / f'bs{bs}'
        for stage, h in (('pp0', host_a), ('pp1', host_b)):
            dst = bs_dir / stage
            dst.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ['scp', '-P', '36022', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
                 f'root@{h}:{remote_prof_dir}/*', f'{dst}/'],
                check=False,
            )
        files = sorted(str(p.relative_to(bs_dir)) for p in bs_dir.rglob('*.json*'))
        res['trace_files'] = files
        log(tag, f'  bs={bs}: fetched {len(files)} trace files -> {files[:4]}')

    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['ukv', 'nonukv'])
    ap.add_argument('--tag', required=True)
    ap.add_argument('--host-a', required=True)
    ap.add_argument('--host-b', required=True)
    ap.add_argument('--front-port', type=int, required=True)
    ap.add_argument('--ratio', type=float, default=0.12)
    ap.add_argument('--nvls-leader-only', type=int, default=0)
    ap.add_argument('--extra-d-env', default='')
    ap.add_argument('--prompt-len', type=int, default=128000)
    ap.add_argument('--bs-list', default='2,4,8')
    ap.add_argument('--profile-bs', default='4,8')
    ap.add_argument('--stabilize-s', type=float, default=6.0)
    ap.add_argument('--measure-s', type=float, default=15.0)
    ap.add_argument('--profile-s', type=float, default=2.0)
    ap.add_argument('--out-root', default='/dockerdata/ukv3m/agentx_repro/runs12n/m4_step0_prof_20261203')
    args = ap.parse_args()

    run_dir = Path(args.out_root) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    remote_prof_dir = f'/tmp/prof_m4_{args.tag}'
    all_hosts = [args.host_a, args.host_b]
    bs_list = [int(x) for x in args.bs_list.split(',')]
    prof_bs = {int(x) for x in args.profile_bs.split(',') if x.strip()}

    front = None
    try:
        log(args.tag, f'=== Cleaning {all_hosts} ===')
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            list(ex.map(glm_run.cleanup_host, all_hosts))
        for h in all_hosts:
            glm_run.ssh(h, f'rm -rf {remote_prof_dir} && mkdir -p {remote_prof_dir}')

        if args.mode == 'ukv':
            log(args.tag, '=== Starting MPS & MooncakeStore (UKV mode) ===')
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                list(ex.map(glm_run.start_mps_host, all_hosts))
            glm_run.start_shared_master(args.host_a, str(run_dir), lease_ttl=60000)
            glm_run.setup_pair_store('p1', args.host_a, args.host_b, args.host_a, str(run_dir), pool_gb=300, pool_all_hosts=True)
            os.environ['MISTRAL_MAX_MODEL_LEN'] = '786432'
            os.environ['MISTRAL_CSA_PAGE_SIZE'] = '16'
            m4_run.launch_pair_mistral4(
                name='p1', host_a=args.host_a, host_b=args.host_b, all_hosts=all_hosts,
                run_dir=str(run_dir), ratio=args.ratio, tb_slots=1024,
                p_util=0.88, d_util=0.90, d_watermark=0.05,
                staging_max_decode_rows=96, p_chunk=2048,
                sync_bq=1, pp_max_pending_sends=2, pp_async_metadata=1,
                enable_mtp=True, mtp_k=3, producer_sjf=1, producer_sjf_aging_tok_s=512.0,
                c4a_permute=0, ws_mult=2, warm_read_chunk=2048, warm_max_inflight=2,
                hg18_decode_opts=1, max_new_reqs_per_decode_step=4,
                persistent_ctas=4, nvls=True, nvls_leader_only=bool(args.nvls_leader_only),
                pp_part='35,37', numa_pin=True,
                extra_p_env='UNIFIED_KV_DYNAMIC_PREFILL_CHUNK=1 UNIFIED_KV_DYNAMIC_CHUNK_MAX=8192 UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=8 UNIFIED_KV_STORE_LOOKUP_THREADS=8 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512',
                extra_d_env=f'UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1 VLLM_DSPARK_CUDAGRAPH=1 {args.extra_d_env}'.strip(),
                d_profiler_dir=remote_prof_dir,
            )
        else:
            log(args.tag, '=== Starting MooncakeStore & Non-UKV PP2xTP4 ===')
            spec = nonukv_run.MODEL_SPECS['mistral4']
            nonukv_run.start_shared_master(args.host_a, 50061, str(run_dir), lease_ttl=60000)
            nonukv_run.setup_pair_store('p1', args.host_a, args.host_b, args.host_a, 50061, str(run_dir), pool_gb=300)
            nonukv_run.launch_pair(
                spec=spec, name='p1', host_a=args.host_a, host_b=args.host_b, all_hosts=all_hosts,
                run_dir=str(run_dir), p_util=0.88, d_util=0.90, d_watermark=0.05,
                p_chunk=2048, numa_pin=True, d_profiler_dir=remote_prof_dir,
            )

        # Wait for all 5 endpoints (4 P + 1 D) on host_a
        urls = [f'http://{args.host_a}:{8100 + r}/health' for r in range(4)] + [f'http://{args.host_a}:8200/health']
        log(args.tag, 'Waiting for 5 endpoints to report /health...')
        t_wait = time.time()
        while time.time() - t_wait < 900:
            up = sum(1 for u in urls if glm_run.healthy(u))
            if up == len(urls):
                log(args.tag, f'All 5 endpoints HEALTHY in {time.time() - t_wait:.0f}s!')
                break
            time.sleep(10)
        else:
            raise RuntimeError('Endpoints did not become healthy within 900s')

        # Start front proxy
        env = dict(os.environ, HF_HUB_OFFLINE='1', HF_HOME='/dockerdata/.cache/huggingface',
                   no_proxy=','.join(['127.0.0.1', 'localhost'] + all_hosts),
                   NO_PROXY=','.join(['127.0.0.1', 'localhost'] + all_hosts))
        for k in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
            env.pop(k, None)

        p_hosts = [args.host_a] * 4
        p_ports = ['8100', '8101', '8102', '8103']
        if args.mode == 'ukv':
            front_cmd = [
                VLLM_PY, f'{SCRIPTS}/ukv_pair_proxy_rs.py',
                '--host', '0.0.0.0', '--port', str(args.front_port),
                '--prefiller-hosts', *p_hosts, '--prefiller-ports', *p_ports,
                '--decoder-hosts', args.host_a, '--decoder-ports', '8200',
                '--prefillers-per-decoder', '4', '--pair-decode',
                '--token-aware-least-loaded', '--sticky-prefill',
                '--decode-token-soft-cap', '2400000',
                '--dp-kv-token-soft-cap', '1150000',
                '--handoff-inflight-soft-cap', '10',
                '--live-soft-caps-only', '--forward-prompt-token-ids',
                '--request-log', str(run_dir / 'requests.jsonl'),
            ]
        else:
            front_cmd = [
                VLLM_PY, f'{SC12N}/mc_proxy.py',
                '--host', '0.0.0.0', '--port', str(args.front_port),
                '--prefiller-hosts', *p_hosts, '--prefiller-ports', *p_ports,
                '--decoder-hosts', args.host_a, '--decoder-ports', '8200',
                '--pd-protocol', 'nixl', '--prefiller-dp-size', '1',
                '--prefill-routing', 'session', '--decode-routing', 'least_loaded',
                '--request-log', str(run_dir / 'requests.jsonl'),
                '--handoff-log', str(run_dir / 'handoff.jsonl'),
            ]

        front_log = (run_dir / 'front_proxy.log').open('w', buffering=1)
        front = subprocess.Popen(front_cmd, stdout=front_log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        for _ in range(40):
            if glm_run.healthy(f'http://127.0.0.1:{args.front_port}/healthcheck'):
                break
            time.sleep(1.5)
        else:
            raise RuntimeError('Front proxy did not become ready')

        log(args.tag, 'Running 8-probe P->D warmup handshake...')
        run_handshake(args.front_port, n_routes=8)

        prompts = build_prompts(args.host_a, max(bs_list), args.prompt_len)
        results = []
        for bs in bs_list:
            r = measure_fixed_bs(
                tag=args.tag, front_port=args.front_port, host_a=args.host_a, host_b=args.host_b,
                bs=bs, prompts=prompts, stabilize_s=args.stabilize_s, measure_s=args.measure_s,
                do_profile=(bs in prof_bs), profile_s=args.profile_s,
                remote_prof_dir=remote_prof_dir, local_trace_dir=run_dir / 'traces',
            )
            results.append(r)

        summary = {
            'tag': args.tag, 'mode': args.mode, 'ratio': args.ratio,
            'nvls_leader_only': args.nvls_leader_only, 'prompt_len': args.prompt_len,
            'hosts': all_hosts, 'results': results,
        }
        (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        log(args.tag, f'=== DONE! Saved {run_dir / "summary.json"} ===')
    finally:
        if front is not None:
            try:
                os.killpg(os.getpgid(front.pid), signal.SIGTERM)
            except Exception:
                pass
        log(args.tag, f'=== Cleaning up {all_hosts} ===')
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            list(ex.map(glm_run.cleanup_host, all_hosts))


if __name__ == '__main__':
    main()
