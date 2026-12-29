#!/usr/bin/env python3
"""1P1D Mistral-Large-4-1T-A52B-NVFP4 (512K, DSpark k=3, bs=8) 4-System Decode Breakdown + torch.profiler.

Supports all 4 configurations with strict parity to the paper's 2P2D Mistral-4 evaluation:
  - ukv          : UnifiedKV (PP2xTP4, ratio=0.12, NVLS, BSI, IPC warm pull, DSpark k=3)
  - nonukv       : vLLM (PP2xTP4, UNIFIED_KV=0, NixlConnector, DSpark k=3)
  - base_dp8     : vLLM (PP1xDP8+EP8, V2 runner, BLHNC, MooncakeConnector, DSpark k=3)
  - hisparse_dp8 : HiSparse (PP1xDP8+EP8, V2 runner, BLHNC, 64 GiB/rank host pool, DSpark k=3)

Captures clean steady-state Decode metrics (ITL, throughput, accept_len, D_run, D_wait, D_kv)
and 2.0s torch.profiler traces (with_stack=False, use_gzip=True) across all Decode hosts/ranks.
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

os.environ.setdefault('MISTRAL_MAX_MODEL_LEN', '786432')
os.environ.setdefault('MISTRAL_CSA_PAGE_SIZE', '16')

sys.path.insert(0, '/dockerdata/ukv3m/agentx_repro/scripts3m')
sys.path.insert(0, '/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4')

import run_4p4d_glm51_dp4 as glm_run
import run_4p4d_mistral4_dp4 as m4_run
import run_2p2d_nonukv_pp2dp4_pp2tp4 as nonukv_run

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
VLLM_PY_UKV = '/dockerdata/ukv3m/venv_hk0118/bin/python'
VLLM_PY_DP8 = '/dockerdata/.vllm_qwen38_hs/bin/python'
SCRIPTS = '/dockerdata/ukv3m/agentx_repro/scripts3m'
SC12N = '/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n'
MODEL_PATH = '/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4'
SERVED_MODEL = 'mistral-large-4'
MISTRAL_FLAGS = (
    f'--served-model-name {SERVED_MODEL} --language-model-only '
    '--tokenizer-mode mistral --config-format mistral --load-format mistral'
)
DEVS_8NIC = (
    'mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,'
    'mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8'
)


def log(tag: str, msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} [{tag}] {msg}', flush=True)


def http_post(url: str, payload: dict | None = None, timeout: float = 120.0) -> tuple[int, str]:
    data = json.dumps(payload).encode() if payload is not None else b''
    headers = {'Content-Type': 'application/json'} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method='POST')
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode('utf-8', 'replace')


def get_d_metrics(d_host: str, d_port: int = 8200) -> dict:
    try:
        with OPENER.open(f'http://{d_host}:{d_port}/metrics', timeout=5.0) as resp:
            txt = resp.read().decode('utf-8', 'replace')
    except Exception:
        return {}
    out: dict[str, float] = {}
    sum_keys = (
        'vllm:num_requests_running',
        'vllm:num_requests_waiting',
        'vllm:generation_tokens_total',
        'vllm:spec_decode_num_drafts_total',
        'vllm:spec_decode_num_accepted_tokens_total',
        'vllm:num_preemptions_total',
    )
    for key in sum_keys:
        vals = [float(m.group(1)) for m in re.finditer(rf'^{re.escape(key)}(?:\{{[^}}]*\}})?\s+([0-9eE.+\-]+)', txt, re.M)]
        if vals:
            out[key] = sum(vals)
    kv_vals = [float(m.group(1)) for m in re.finditer(r'^vllm:kv_cache_usage_perc(?:\{[^}]*\})?\s+([0-9eE.+\-]+)', txt, re.M)]
    if kv_vals:
        out['kv_mean'] = float(np.mean(kv_vals))
        out['kv_max'] = float(np.max(kv_vals))
    return out


def build_prompts(p_host: str, p_port: int, n: int, prompt_len: int) -> list[str]:
    base_para = (
        "In distributed large language model serving, disaggregated prefill and decode stages "
        "exhibit fundamentally distinct compute-to-memory-bandwidth ratios across context lengths. "
        "Sparse attention indexers select top-k relevant key-value pages per token while mixture-of-experts "
        "layers stream routed expert weights from high-bandwidth memory across tensor and pipeline stages. "
    )
    probe = base_para * 100
    body = json.dumps({'model': SERVED_MODEL, 'prompt': probe}).encode()
    req = urllib.request.Request(
        f'http://{p_host}:{p_port}/tokenize', data=body,
        headers={'Content-Type': 'application/json'},
    )
    with OPENER.open(req, timeout=120.0) as resp:
        tok_100 = json.loads(resp.read().decode())['count']
    reps = max(10, int(prompt_len * 100 / max(tok_100, 1)))
    body_text = base_para * reps
    prompts = []
    for i in range(n):
        rng = random.Random(2000 + i)
        uniq = ' '.join(f'seg{i}_k{j}_{rng.randint(1000, 9999)}' for j in range(64))
        prompts.append(f'Session header {uniq}.\n\n{body_text}\n\nSummarize the architectural principles above in detail:')
    vbody = json.dumps({'model': SERVED_MODEL, 'prompt': prompts[0]}).encode()
    vreq = urllib.request.Request(
        f'http://{p_host}:{p_port}/tokenize', data=vbody,
        headers={'Content-Type': 'application/json'},
    )
    with OPENER.open(vreq, timeout=180.0) as resp:
        actual = json.loads(resp.read().decode())['count']
    log('PROMPTS', f'Built {n} unique prompts, actual prompt0 tokens={actual} (target={prompt_len})')
    return prompts


def run_handshake(front_port: int, n_routes: int = 8) -> None:
    for i in range(n_routes):
        payload = json.dumps({
            'model': SERVED_MODEL,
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


def launch_dp8_1p1d(
    sys_tag: str,
    p_host: str,
    d_host: str,
    remote_log_root: str,
    remote_prof_dir: str,
    p_util: float,
    d_util: float,
    d_watermark: float,
    host_pool_gib_per_dp: int,
) -> None:
    all_hosts = [p_host, d_host]
    no_proxy_str = ','.join(['127.0.0.1', 'localhost'] + all_hosts)
    common_env = (
        'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        'VLLM_PORT VLLM_PP_LAYER_PARTITION VLLM_PREFIX_CACHE_RETENTION_INTERVAL '
        'VLLM_HUMMING_INPUT_QUANT_CONFIG MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP; '
        'ulimit -l unlimited 2>/dev/null || true; '
        f'export no_proxy="{no_proxy_str}" NO_PROXY="{no_proxy_str}"; '
        'export PYTHONPATH="/dockerdata/vllm_qwen38_hisparse"; '
        'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 '
        'VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_KV_CACHE_LAYOUT=BLHNC '
        'VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_DEEP_GEMM_WARMUP=relax '
        'VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 VLLM_USE_V2_MODEL_RUNNER=1 '
        'VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048 VLLM_HUMMING_MOE_GEMM_TYPE=indexed '
        'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 '
        'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=7200 VLLM_MOONCAKE_CONNECTOR_TIMEOUT=3600;'
    )
    spec_flag = '--moe-backend humming --speculative-config \'{"method":"dspark","num_speculative_tokens":3}\' '

    # P node (PP1 x DP8+EP8, MooncakeConnector producer only)
    p_kv = json.dumps({
        'kv_connector': 'MooncakeConnector',
        'kv_role': 'kv_producer',
        'kv_connector_extra_config': {
            'mooncake_protocol': 'rdma',
            'device_name': DEVS_8NIC,
        },
    }, separators=(',', ':'))
    log(sys_tag, f'Launching P (DEP8, max_len=786432, u={p_util}, dspark k=3) on {p_host}:8100')
    glm_run.ssh(
        p_host,
        f'{common_env} export VLLM_HOST_IP="{p_host}" VLLM_MOONCAKE_BOOTSTRAP_PORT=8998; '
        f'(setsid nohup {VLLM_PY_DP8} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" {MISTRAL_FLAGS} '
        f'--tensor-parallel-size 1 --pipeline-parallel-size 1 '
        f'--data-parallel-size 8 --data-parallel-size-local 8 '
        f'--data-parallel-address "{p_host}" --data-parallel-rpc-port 29550 '
        f'--enable-expert-parallel --api-server-count 1 --port 8100 '
        f'--kv-cache-dtype fp8_ds_mla --max-model-len 655360 '
        f'--max-num-batched-tokens 2048 --max-num-seqs 32 '
        f'--enable-chunked-prefill --no-enable-prefix-caching --enforce-eager '
        f'--no-async-scheduling --no-enable-extensible-kv-cache '
        f'--gpu-memory-utilization {p_util} '
        f'--attention-config \'{{"sparse_mla_prefill_workspace_factor":2}}\' '
        f'{spec_flag} '
        f'--seed 42 --no-enable-log-requests --host 0.0.0.0 '
        f'--kv-transfer-config \'{p_kv}\' '
        f'> {remote_log_root}/p0_r0.log 2>&1 < /dev/null &)',
    )

    # D node (PP1 x DP8+EP8, Base DP8 vs HiSparse DP8)
    d_comp = json.dumps({
        'mode': 0,
        'cudagraph_mode': 'FULL_DECODE_ONLY',
        'decode_cudagraph_capture_request_sizes': [1, 2, 3, 4, 6, 8, 12, 16, 24, 32],
    }, separators=(',', ':'))
    prof_cfg = json.dumps({
        'profiler': 'torch',
        'torch_profiler_dir': remote_prof_dir,
        'torch_profiler_with_stack': False,
        'torch_profiler_use_gzip': True,
    }, separators=(',', ':'))

    if sys_tag == 'hisparse_dp8':
        d_kv = json.dumps({
            'kv_connector': 'MultiConnector',
            'kv_role': 'kv_both',
            'kv_buffer_device': 'cuda',
            'kv_load_failure_policy': 'fail',
            'kv_connector_extra_config': {
                'connectors': [
                    {
                        'kv_connector': 'MooncakeConnector',
                        'kv_role': 'kv_consumer',
                        'kv_connector_extra_config': {
                            'mooncake_protocol': 'rdma',
                            'device_name': DEVS_8NIC,
                        },
                    },
                    {
                        'kv_connector': 'HiSparseConnector',
                        'kv_role': 'kv_both',
                        'kv_connector_extra_config': {
                            'host_pool_gib': host_pool_gib_per_dp,
                        },
                    },
                ],
            },
        }, separators=(',', ':'))
        d_attn = "--attention-config '{\"hisparse_config\":{}}'"
        d_compact = 'timeout 45 sh -c "echo 1 > /proc/sys/vm/compact_memory" 2>/dev/null || true;'
    else:
        d_kv = json.dumps({
            'kv_connector': 'MooncakeConnector',
            'kv_role': 'kv_consumer',
            'kv_connector_extra_config': {
                'mooncake_protocol': 'rdma',
                'device_name': DEVS_8NIC,
            },
        }, separators=(',', ':'))
        d_attn = ''
        d_compact = ''

    log(sys_tag, f'Launching D ({sys_tag}, DEP8, max_len=786432, u={d_util}, dspark k=3, prof={remote_prof_dir}) on {d_host}:8200')
    glm_run.ssh(
        d_host,
        f'{d_compact} {common_env} export VLLM_HOST_IP="{d_host}" VLLM_MOONCAKE_BOOTSTRAP_PORT=8998; '
        f'(setsid nohup {VLLM_PY_DP8} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" {MISTRAL_FLAGS} '
        f'--tensor-parallel-size 1 --pipeline-parallel-size 1 '
        f'--data-parallel-size 8 --data-parallel-size-local 8 '
        f'--data-parallel-address "{d_host}" --data-parallel-rpc-port 29650 '
        f'--enable-expert-parallel --api-server-count 1 --port 8200 '
        f'--kv-cache-dtype fp8_ds_mla --max-model-len 786432 '
        f'--max-num-batched-tokens 2048 --max-num-seqs 32 '
        f'--enable-chunked-prefill --no-enable-prefix-caching --no-enable-extensible-kv-cache '
        f'--gpu-memory-utilization {d_util} --watermark {d_watermark} '
        f'{d_attn} {spec_flag} '
        f'--compilation-config \'{d_comp}\' '
        f'--profiler-config \'{prof_cfg}\' '
        f'--seed 42 --no-enable-log-requests --host 0.0.0.0 '
        f'--kv-transfer-config \'{d_kv}\' '
        f'> {remote_log_root}/d0_r0.log 2>&1 < /dev/null &)',
    )


def measure_and_profile(
    tag: str,
    mode: str,
    front_port: int,
    d_host: str,
    trace_hosts: list[tuple[str, str]],
    bs: int,
    prompts: list[str],
    stabilize_s: float,
    measure_s: float,
    profile_s: float,
    remote_prof_dir: str,
    local_trace_dir: Path,
    prefill_timeout_s: float = 1500.0,
) -> dict:
    stop_evt = threading.Event()
    first_tok_events = [threading.Event() for _ in range(bs)]
    chunk_times: list[list[float]] = [[] for _ in range(bs)]
    errors: list[str] = []

    def worker(idx: int) -> None:
        conn = http.client.HTTPConnection('127.0.0.1', front_port, timeout=1800)
        payload = json.dumps({
            'model': SERVED_MODEL,
            'messages': [{'role': 'user', 'content': prompts[idx]}],
            'max_tokens': 131072,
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

    log(tag, f'=== Launching bs={bs} concurrent 512K streams ===')
    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(bs)]
    for th in threads:
        th.start()
        time.sleep(0.4)

    # Wait for all bs streams to enter decode, OR detect hard D-side KV capacity cap (e.g. nonukv PP2xTP4 at 512K)
    cap_since = None
    capacity_capped = False
    while time.perf_counter() - t0 < prefill_timeout_s:
        n_ready = sum(1 for ev in first_tok_events if ev.is_set())
        m = get_d_metrics(d_host)
        d_run = m.get('vllm:num_requests_running', 0.0)
        d_wait = m.get('vllm:num_requests_waiting', 0.0)
        kv_max = m.get('kv_max', 0.0)
        if n_ready >= bs and d_run >= bs:
            break
        # Capacity cap detection: some streams are decoding, D has waiting queue or >=85% KV, and n_ready stopped advancing
        if n_ready > 0 and n_ready < bs and (d_wait > 0 or kv_max >= 0.85):
            if cap_since is None:
                cap_since = time.perf_counter()
                log(tag, f'  bs={bs}: potential D capacity cap at ready={n_ready}/{bs}, d_run={d_run}, d_wait={d_wait}, kv_max={kv_max*100:.1f}%')
            elif time.perf_counter() - cap_since >= 60.0:
                capacity_capped = True
                log(tag, f'  bs={bs}: CONFIRMED D capacity cap at d_run={d_run}, d_wait={d_wait}, kv_max={kv_max*100:.1f}% — proceeding to measure & profile!')
                break
        else:
            cap_since = None
        if int(time.perf_counter() - t0) % 30 == 0:
            log(tag, f'  waiting prefill t={time.perf_counter()-t0:.0f}s: ready={n_ready}/{bs}, d_run={d_run:.0f}, d_wait={d_wait:.0f}, kv_mean={m.get("kv_mean",0)*100:.1f}%, kv_max={kv_max*100:.1f}%')
        time.sleep(2.0)

    prefill_wall = time.perf_counter() - t0
    n_ready = sum(1 for ev in first_tok_events if ev.is_set())
    log(tag, f'  bs={bs}: entered decode ({n_ready}/{bs} ready, cap={capacity_capped}) in {prefill_wall:.1f}s (errors={len(errors)})')
    if n_ready == 0 or errors:
        stop_evt.set()
        return {'bs': bs, 'status': 'error', 'n_ready': n_ready, 'errors': errors}

    time.sleep(stabilize_s)
    m0 = get_d_metrics(d_host)
    win_start = time.perf_counter()
    time.sleep(measure_s)
    win_end = time.perf_counter()
    m1 = get_d_metrics(d_host)

    itls_ms = []
    for ts in chunk_times:
        in_win = [t for t in ts if win_start <= t <= win_end]
        for a, b in zip(in_win, in_win[1:]):
            itls_ms.append((b - a) * 1000.0)

    dur = max(win_end - win_start, 1e-6)
    d_gen = (m1.get('vllm:generation_tokens_total', 0.0) - m0.get('vllm:generation_tokens_total', 0.0)) / dur
    d_drafts = m1.get('vllm:spec_decode_num_drafts_total', 0.0) - m0.get('vllm:spec_decode_num_drafts_total', 0.0)
    d_acc = m1.get('vllm:spec_decode_num_accepted_tokens_total', 0.0) - m0.get('vllm:spec_decode_num_accepted_tokens_total', 0.0)
    d_pre = m1.get('vllm:num_preemptions_total', 0.0) - m0.get('vllm:num_preemptions_total', 0.0)
    accept_len = (1.0 + d_acc / d_drafts) if d_drafts > 0 else 0.0
    actual_bs = m1.get('vllm:num_requests_running', float(n_ready))
    eff_itl_ms = (actual_bs / d_gen * 1000.0) if (d_gen > 0 and actual_bs > 0) else 0.0
    step_ms = eff_itl_ms * accept_len if accept_len > 0 else 0.0
    itl_arr = np.array(itls_ms) if itls_ms else np.array([0.0])

    res = {
        'target_bs': bs,
        'actual_d_running': actual_bs,
        'd_waiting': m1.get('vllm:num_requests_waiting', 0.0),
        'capacity_capped': capacity_capped,
        'status': 'ok',
        'prefill_wall_s': round(prefill_wall, 2),
        'd_gen_tok_s': round(d_gen, 2),
        'eff_itl_ms': round(eff_itl_ms, 3),
        'client_itl_mean_ms': round(float(itl_arr.mean()), 3),
        'client_itl_p50_ms': round(float(np.median(itl_arr)), 3),
        'client_itl_p90_ms': round(float(np.percentile(itl_arr, 90)), 3),
        'accept_len': round(accept_len, 3),
        'est_step_ms': round(step_ms, 3),
        'd_kv_mean_pct': round(m1.get('kv_mean', 0.0) * 100.0, 2),
        'd_kv_max_pct': round(m1.get('kv_max', 0.0) * 100.0, 2),
        'preemptions_in_win': d_pre,
        'n_itl_samples': len(itls_ms),
    }
    log(
        tag,
        f'  CLEAN bs={bs} (d_run={actual_bs:.0f}, d_wait={res["d_waiting"]:.0f}): '
        f'gen={res["d_gen_tok_s"]} tok/s | eff_ITL={res["eff_itl_ms"]:.2f}ms | '
        f'client_ITL(p50/p90)={res["client_itl_p50_ms"]:.2f}/{res["client_itl_p90_ms"]:.2f}ms | '
        f'acc={res["accept_len"]:.3f} | step={res["est_step_ms"]:.2f}ms | '
        f'D_kv(mean/max)={res["d_kv_mean_pct"]}%/{res["d_kv_max_pct"]}%',
    )

    # Capture torch.profiler while exact steady batch is decoding
    log(tag, f'  Capturing {profile_s}s torch.profiler on {d_host}:8200...')
    for _, h in trace_hosts:
        glm_run.ssh(h, f'rm -rf {remote_prof_dir}/*.json* 2>/dev/null || true')
    start_payload = {'profile_prefix': f'bs{bs}'} if mode in ('base_dp8', 'hisparse_dp8') else None
    st1, _ = http_post(f'http://{d_host}:8200/start_profile', start_payload)
    time.sleep(profile_s)
    st2, _ = http_post(f'http://{d_host}:8200/stop_profile', {} if start_payload is not None else None)
    log(tag, f'  /start_profile={st1} /stop_profile={st2}, waiting 12s for gzip flush...')
    time.sleep(12.0)

    stop_evt.set()
    for th in threads:
        th.join(timeout=20.0)

    bs_dir = local_trace_dir / f'bs{bs}'
    for stage, h in trace_hosts:
        dst = bs_dir / stage
        dst.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ['scp', '-P', '36022', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
             f'root@{h}:{remote_prof_dir}/*', f'{dst}/'],
            check=False,
        )
    files = sorted(str(p.relative_to(bs_dir)) for p in bs_dir.rglob('*.json*'))
    res['trace_files'] = files
    log(tag, f'  Fetched {len(files)} trace files -> {files[:6]}')
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['ukv', 'nonukv', 'base_dp8', 'hisparse_dp8'])
    ap.add_argument('--tag', required=True)
    ap.add_argument('--host-a', required=True, help='PP0/P host (UKV/nonUKV) or P host (DP8)')
    ap.add_argument('--host-b', required=True, help='PP1/D host (UKV/nonUKV) or D host (DP8)')
    ap.add_argument('--front-port', type=int, required=True)
    ap.add_argument('--prompt-len', type=int, default=524288)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--ratio', type=float, default=0.12)
    ap.add_argument('--extra-d-env', default='')
    ap.add_argument('--stabilize-s', type=float, default=8.0)
    ap.add_argument('--measure-s', type=float, default=20.0)
    ap.add_argument('--profile-s', type=float, default=2.0)
    ap.add_argument('--skip-launch', action='store_true')
    ap.add_argument('--out-root', default='/dockerdata/ukv3m/agentx_repro/runs12n/m4_512k_4sys_prof_20261203')
    args = ap.parse_args()

    run_dir = Path(args.out_root) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    remote_prof_dir = f'/tmp/prof_m4_512k_{args.tag}'
    remote_log_root = f'/tmp/logs_m4_512k_{args.tag}'
    all_hosts = [args.host_a, args.host_b]

    front = None
    try:
        if not args.skip_launch:
            log(args.tag, f'=== Cleaning {all_hosts} ===')
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                list(ex.map(glm_run.cleanup_host, all_hosts))
            for h in all_hosts:
                glm_run.ssh(h, f'rm -rf {remote_prof_dir} {remote_log_root} && mkdir -p {remote_prof_dir} {remote_log_root}')

        if args.mode == 'ukv':
            if not args.skip_launch:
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
                    persistent_ctas=4, nvls=True, nvls_leader_only=False,
                    pp_part='35,37', numa_pin=True,
                    extra_p_env='UNIFIED_KV_DYNAMIC_PREFILL_CHUNK=1 UNIFIED_KV_DYNAMIC_CHUNK_MAX=8192 UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=8 UNIFIED_KV_STORE_LOOKUP_THREADS=8 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512',
                    extra_d_env=f'UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1 VLLM_DSPARK_CUDAGRAPH=1 {args.extra_d_env}'.strip(),
                    d_profiler_dir=remote_prof_dir,
                )
            health_urls = [f'http://{args.host_a}:{8100 + r}/health' for r in range(4)] + [f'http://{args.host_a}:8200/health']
            p_tok_host, d_host = args.host_a, args.host_a
            trace_hosts = [('pp0', args.host_a), ('pp1', args.host_b)]

        elif args.mode == 'nonukv':
            if not args.skip_launch:
                spec = nonukv_run.MODEL_SPECS['mistral4']
                nonukv_run.start_shared_master(args.host_a, 50061, str(run_dir), lease_ttl=60000)
                nonukv_run.setup_pair_store('p1', args.host_a, args.host_b, args.host_a, 50061, str(run_dir), pool_gb=300)
                nonukv_run.launch_pair(
                    spec=spec, name='p1', host_a=args.host_a, host_b=args.host_b, all_hosts=all_hosts,
                    run_dir=str(run_dir), p_util=0.88, d_util=0.90, d_watermark=0.05,
                    p_chunk=4096, numa_pin=True, d_profiler_dir=remote_prof_dir,
                )
            health_urls = [f'http://{args.host_a}:{8100 + r}/health' for r in range(4)] + [f'http://{args.host_a}:8200/health']
            p_tok_host, d_host = args.host_a, args.host_a
            trace_hosts = [('pp0', args.host_a), ('pp1', args.host_b)]

        else:  # base_dp8 or hisparse_dp8
            if not args.skip_launch:
                launch_dp8_1p1d(
                    sys_tag=args.mode, p_host=args.host_a, d_host=args.host_b,
                    remote_log_root=remote_log_root, remote_prof_dir=remote_prof_dir,
                    p_util=0.97, d_util=0.97, d_watermark=0.05, host_pool_gib_per_dp=64,
                )
            health_urls = [f'http://{args.host_a}:8100/health', f'http://{args.host_b}:8200/health']
            p_tok_host, d_host = args.host_a, args.host_b
            trace_hosts = [('dp8', args.host_b)]

        log(args.tag, f'Waiting for {len(health_urls)} endpoints to report /health...')
        t_wait = time.time()
        while time.time() - t_wait < 1200:
            up = sum(1 for u in health_urls if glm_run.healthy(u))
            if up == len(health_urls):
                log(args.tag, f'All {len(health_urls)} endpoints HEALTHY in {time.time() - t_wait:.0f}s!')
                break
            time.sleep(10)
        else:
            raise RuntimeError(f'Endpoints did not become healthy within 1200s')

        env = dict(
            os.environ,
            HF_HUB_OFFLINE='1',
            HF_HOME='/dockerdata/.cache/huggingface',
            no_proxy=','.join(['127.0.0.1', 'localhost'] + all_hosts),
            NO_PROXY=','.join(['127.0.0.1', 'localhost'] + all_hosts),
        )
        for k in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
            env.pop(k, None)

        if args.mode == 'ukv':
            front_cmd = [
                VLLM_PY_UKV, f'{SCRIPTS}/ukv_pair_proxy_rs.py',
                '--host', '0.0.0.0', '--port', str(args.front_port),
                '--prefiller-hosts', *[args.host_a] * 4,
                '--prefiller-ports', '8100', '8101', '8102', '8103',
                '--decoder-hosts', args.host_a, '--decoder-ports', '8200',
                '--prefillers-per-decoder', '4', '--pair-decode',
                '--token-aware-least-loaded', '--sticky-prefill',
                '--decode-token-soft-cap', '6000000',
                '--dp-kv-token-soft-cap', '1400000',
                '--handoff-inflight-soft-cap', '16',
                '--live-soft-caps-only', '--forward-prompt-token-ids',
                '--request-log', str(run_dir / 'requests.jsonl'),
            ]
        elif args.mode == 'nonukv':
            front_cmd = [
                VLLM_PY_UKV, f'{SC12N}/mc_proxy.py',
                '--host', '0.0.0.0', '--port', str(args.front_port),
                '--prefiller-hosts', *[args.host_a] * 4,
                '--prefiller-ports', '8100', '8101', '8102', '8103',
                '--decoder-hosts', args.host_a, '--decoder-ports', '8200',
                '--pd-protocol', 'nixl', '--prefiller-dp-size', '1',
                '--prefill-routing', 'session', '--decode-routing', 'least_loaded',
                '--request-log', str(run_dir / 'requests.jsonl'),
                '--handoff-log', str(run_dir / 'handoff.jsonl'),
            ]
        else:
            front_cmd = [
                VLLM_PY_UKV, f'{SC12N}/mc_proxy.py',
                '--host', '0.0.0.0', '--port', str(args.front_port),
                '--prefiller-hosts', args.host_a, '--prefiller-ports', '8100',
                '--decoder-hosts', args.host_b, '--decoder-ports', '8200',
                '--pd-protocol', 'mooncake', '--prefiller-dp-size', '8',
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

        prompts = build_prompts(p_tok_host, 8100, args.bs, args.prompt_len)
        res = measure_and_profile(
            tag=args.tag, mode=args.mode, front_port=args.front_port,
            d_host=d_host, trace_hosts=trace_hosts, bs=args.bs, prompts=prompts,
            stabilize_s=args.stabilize_s, measure_s=args.measure_s, profile_s=args.profile_s,
            remote_prof_dir=remote_prof_dir, local_trace_dir=run_dir / 'traces',
        )

        # Pull D server logs for diagnostics (e.g. KV capacity, HiSparse hit rate)
        for stage, h in trace_hosts:
            subprocess.run(
                ['scp', '-P', '36022', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
                 f'root@{h}:{remote_log_root}/*', f'{run_dir}/'],
                check=False,
            )

        summary = {
            'tag': args.tag,
            'mode': args.mode,
            'prompt_len': args.prompt_len,
            'bs': args.bs,
            'hosts': all_hosts,
            'result': res,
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
