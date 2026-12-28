#!/usr/bin/env python3
"""Fixed-BS 1P1D decode ITL + torch.profiler benchmark for Mistral-Large-4-1T-A52B-NVFP4.

Single-node 8xH20-3e (sm_90a, Humming NVFP4 MoE) 1P1D over MooncakeConnector (8-NIC RDMA):
  - Prefill (1 node, 8 GPUs):  DEP8 (DP8+EP8, TP1) or TP8
  - Decode base3_pp1_tp8:      1 node, 8 GPUs, PP1xTP8 (no offload, single-node NVLink)
  - Decode hisparse_pp1_tp8:   1 node, 8 GPUs, PP1xTP8 + HiSparseConnector (256 GiB shared host pool)
  - Decode base3_dp8:          1 node, 8 GPUs, PP1x(DP8+EP8, TP1) (no offload)
  - Decode hisparse_dp8:       1 node, 8 GPUs, PP1x(DP8+EP8, TP1) + HiSparseConnector (64 GiB/rank = 512 GiB host pool)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

MODEL_PATH = '/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4'
MODEL = 'mistral-large-4'
PY_BIN = '/dockerdata/.vllm_qwen38_hs/bin/python'
PROXY_SCRIPT = (
    '/dockerdata/ukv3m/agentx_repro/'
    'experiments/glm51_hisparse_4p4d_dp8ep8_20261122/scripts12n/mc_proxy.py'
)
LOCAL_RUN_ROOT = Path('/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mistral4_nvfp4_runs')
REMOTE_RUN_ROOT = '/dockerdata/mistral4_nvfp4_runs'

SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
COLORS = ['红色', '橙色', '黄色', '绿色', '青色', '蓝色', '紫色', '黑色', '白色', '灰色']
DEVS_8NIC = (
    'mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,'
    'mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8'
)


def log(tag: str, msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} [{tag}] {msg}', flush=True)


def ssh(host: str, cmd: str, timeout: float = 180.0) -> str:
    res = subprocess.run(
        SSH + [f'root@{host}', cmd], capture_output=True, text=True, timeout=timeout
    )
    if res.returncode != 0 and res.stderr:
        log('ssh', f'{host} rc={res.returncode}: {res.stderr.strip()[:400]}')
    return res.stdout


def http_req(
    url: str,
    body: dict | None = None,
    headers: dict | None = None,
    timeout: float = 1800.0,
) -> str:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={'Content-Type': 'application/json', **(headers or {})},
        method='POST' if body is not None else 'GET',
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def http_post_empty(url: str, timeout: float = 300.0) -> str:
    req = urllib.request.Request(url, data=b'', method='POST')
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def port_open(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=2).close()
        return True
    except OSError:
        return False


def wait_http_health(url: str, timeout_s: float = 2400.0, tag: str = '') -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            http_req(f'{url}/health', timeout=5.0)
            return
        except Exception:
            time.sleep(5)
    raise TimeoutError(f'[{tag}] Timed out waiting for {url}/health')


def cleanup_hosts(hosts: list[str]) -> None:
    cmd = (
        '/tmp/killvllm.sh >/dev/null 2>&1 || true; '
        'rm -f /dev/shm/hisparse_* /dev/shm/ukv_* 2>/dev/null || true'
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(hosts))) as ex:
        list(ex.map(lambda h: ssh(h, cmd, timeout=90), hosts))


def _common_env(all_hosts: list[str], bootstrap_port: int = 8998) -> str:
    no_proxy = ','.join(['127.0.0.1', 'localhost', *all_hosts])
    return (
        'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        'VLLM_PORT VLLM_PP_LAYER_PARTITION VLLM_PREFIX_CACHE_RETENTION_INTERVAL '
        'MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP; '
        'ulimit -l unlimited 2>/dev/null || true; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 '
        'VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_KV_CACHE_LAYOUT=BLHNC '
        'VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 '
        'VLLM_DEEP_GEMM_WARMUP=relax '
        'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 '
        f'VLLM_MOONCAKE_BOOTSTRAP_PORT={bootstrap_port} '
        'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800 '
        'VLLM_MOONCAKE_CONNECTOR_TIMEOUT=120; '
    )


def launch_prefill_8g(
    p_host: str,
    all_hosts: list[str],
    remote_log_dir: str,
    p_mode: str = 'dep8',
    port: int = 8100,
    bootstrap_port: int = 8998,
    dp_rpc_port: int = 29550,
    gpu_util: float = 0.93,
) -> str:
    p_kv = json.dumps(
        {
            'kv_connector': 'MooncakeConnector',
            'kv_role': 'kv_producer',
            'kv_connector_extra_config': {
                'mooncake_protocol': 'rdma',
                'device_name': DEVS_8NIC,
            },
        },
        separators=(',', ':'),
    )
    attn_cfg = json.dumps({'sparse_mla_prefill_workspace_factor': 2}, separators=(',', ':'))

    if p_mode == 'dep8':
        par_flags = (
            f'--tensor-parallel-size 1 --data-parallel-size 8 --data-parallel-size-local 8 '
            f'--data-parallel-address {p_host} --data-parallel-rpc-port {dp_rpc_port} '
            f'--enable-expert-parallel --api-server-count 1'
        )
    else:
        par_flags = '--tensor-parallel-size 8'

    env = _common_env(all_hosts, bootstrap_port=bootstrap_port)
    cmd = (
        f'mkdir -p {remote_log_dir} && {env}'
        f'export VLLM_HOST_IP="{p_host}"; '
        f'(setsid nohup {PY_BIN} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
        f'--served-model-name {MODEL} --language-model-only '
        f'--tokenizer-mode mistral --config-format mistral --load-format mistral '
        f'{par_flags} --port {port} '
        f'--kv-cache-dtype fp8_ds_mla --max-model-len 202752 '
        f'--max-num-batched-tokens 4096 --max-num-seqs 128 '
        f'--enable-chunked-prefill --enable-prefix-caching --enforce-eager '
        f'--no-enable-extensible-kv-cache '
        f'--no-async-scheduling --gpu-memory-utilization {gpu_util} '
        f"--attention-config '{attn_cfg}' "
        f'--seed 42 --no-enable-log-requests --host 0.0.0.0 '
        f"--kv-transfer-config '{p_kv}' "
        f'> {remote_log_dir}/prefill.log 2>&1 < /dev/null &)'
    )
    ssh(p_host, cmd)
    return f'http://{p_host}:{port}'


def launch_decode_8g(
    d_host: str,
    all_hosts: list[str],
    mode: str,
    remote_log_dir: str,
    prof_dir: str,
    port: int = 8200,
    bootstrap_port: int = 8998,
    dp_rpc_port: int = 29650,
    gpu_util: float = 0.93,
    host_pool_gib: int = 256,
    host_pool_gib_per_dp: int = 64,
) -> str:
    is_hs = mode.startswith('hisparse')
    is_dp8 = mode.endswith('_dp8')
    effective_pool_gib = host_pool_gib_per_dp if is_dp8 else host_pool_gib

    mc_consumer = {
        'kv_connector': 'MooncakeConnector',
        'kv_role': 'kv_consumer',
        'kv_connector_extra_config': {
            'mooncake_protocol': 'rdma',
            'device_name': DEVS_8NIC,
        },
    }
    if is_hs:
        attn_cfg = json.dumps({'hisparse_config': {}}, separators=(',', ':'))
        d_kv = json.dumps(
            {
                'kv_connector': 'MultiConnector',
                'kv_role': 'kv_both',
                'kv_buffer_device': 'cuda',
                'kv_load_failure_policy': 'fail',
                'kv_connector_extra_config': {
                    'connectors': [
                        mc_consumer,
                        {
                            'kv_connector': 'HiSparseConnector',
                            'kv_role': 'kv_both',
                            'kv_connector_extra_config': {
                                'host_pool_gib': effective_pool_gib,
                            },
                        },
                    ]
                },
            },
            separators=(',', ':'),
        )
    else:
        attn_cfg = ''
        d_kv = json.dumps(mc_consumer, separators=(',', ':'))

    cg_sizes = (
        [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 64]
        if is_dp8
        else [1, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 80]
    )
    d_comp = json.dumps(
        {
            'mode': 0,
            'cudagraph_mode': 'FULL_DECODE_ONLY',
            'decode_cudagraph_capture_request_sizes': cg_sizes,
        },
        separators=(',', ':'),
    )
    prof_cfg = json.dumps(
        {
            'profiler': 'torch',
            'torch_profiler_dir': prof_dir,
            'torch_profiler_with_stack': True,
            'torch_profiler_use_gzip': True,
        },
        separators=(',', ':'),
    )
    attn_flag = f"--attention-config '{attn_cfg}' " if attn_cfg else ''
    if is_dp8:
        par_flags = (
            f'--tensor-parallel-size 1 --pipeline-parallel-size 1 '
            f'--data-parallel-size 8 --data-parallel-size-local 8 '
            f'--data-parallel-address {d_host} --data-parallel-rpc-port {dp_rpc_port} '
            f'--enable-expert-parallel --api-server-count 1'
        )
    else:
        par_flags = '--tensor-parallel-size 8 --pipeline-parallel-size 1'

    compact_cmd = (
        'timeout 30 sh -c "echo 1 > /proc/sys/vm/compact_memory" 2>/dev/null || true; '
        if is_hs
        else ''
    )
    env = _common_env(all_hosts, bootstrap_port=bootstrap_port)
    cmd = (
        f'mkdir -p {remote_log_dir} {prof_dir} && {compact_cmd}{env}'
        f'export VLLM_HOST_IP="{d_host}"; '
        f'(setsid nohup {PY_BIN} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
        f'--served-model-name {MODEL} --language-model-only '
        f'--tokenizer-mode mistral --config-format mistral --load-format mistral '
        f'{par_flags} '
        f'--port {port} '
        f'--kv-cache-dtype fp8_ds_mla --max-model-len 202752 '
        f'--max-num-batched-tokens 2048 --max-num-seqs 256 '
        f'--enable-chunked-prefill --no-enable-prefix-caching '
        f'--no-enable-extensible-kv-cache '
        f'--gpu-memory-utilization {gpu_util} --watermark 0.05 '
        f'{attn_flag}'
        f"--compilation-config '{d_comp}' "
        f"--profiler-config '{prof_cfg}' "
        f'--seed 42 --no-enable-log-requests --host 0.0.0.0 '
        f"--kv-transfer-config '{d_kv}' "
        f'> {remote_log_dir}/decode.log 2>&1 < /dev/null &)'
    )
    ssh(d_host, cmd)
    return f'http://{d_host}:{port}'


def build_base_body(rng: random.Random, length: int, p0_url: str) -> list[int]:
    lines = [
        f'通用背景数据记录{i}：编号{i}样本的标签属性为{rng.choice(COLORS)}，数值权重{(i * 17) % 97}。'
        for i in range(6000)
    ]
    toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {
            'model': MODEL,
            'messages': [{'role': 'user', 'content': '\n'.join(lines)}],
            'add_generation_prompt': False,
        },
    ))['tokens']
    while len(toks) < length:
        toks = toks + toks[4:]
    return toks[:length]


def build_unique_prompt(
    idx: int, rng: random.Random, base_body: list[int], total_len: int, p0_url: str
) -> list[int]:
    head_txt = (
        f'独立请求标识REQ-{idx:04d}-SEED-{rng.randint(100000, 999999)}：'
        + ' '.join(f'特征{k}={rng.choice(COLORS)}{(idx * 31 + k) % 100}' for k in range(24))
    )
    head_toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {'model': MODEL, 'messages': [{'role': 'user', 'content': head_txt}], 'add_generation_prompt': False},
    ))['tokens']
    tail_txt = (
        f'\n针对独立编号REQ-{idx:04d}，请结合上述全部记录逐步展开极其详尽的深度推导、对比分析与长篇技术总结。'
    )
    tail_toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {
            'model': MODEL,
            'messages': [{'role': 'user', 'content': tail_txt}],
            'add_generation_prompt': True,
        },
    ))['tokens'][1:]
    body_need = max(0, total_len - len(head_toks) - len(tail_toks))
    return (head_toks + base_body[:body_need] + tail_toks)[:total_len]


def stream_req(
    proxy_url: str,
    tokens: list[int],
    max_tokens: int,
    temperature: float,
    on_first: threading.Event,
    stop_ev: threading.Event,
    ts_list: list[float],
    err_list: list[str],
) -> None:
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
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    try:
        with OPENER.open(req, timeout=2400.0) as resp:
            for raw in resp:
                if stop_ev.is_set():
                    break
                line = raw.decode(errors='ignore').strip()
                if not line.startswith('data: ') or line == 'data: [DONE]':
                    continue
                chunk = json.loads(line[6:])
                for choice in chunk.get('choices', []):
                    txt = choice.get('text')
                    if txt:
                        now = time.monotonic()
                        if not on_first.is_set():
                            on_first.set()
                        ts_list.append(now)
    except Exception as e:
        if not stop_ev.is_set():
            err_list.append(f'{type(e).__name__}: {e}')


def parse_metrics(url: str) -> dict:
    out: dict = {}
    gauge_vals: dict[str, list[float]] = {}
    gauge_keys = {
        'vllm:kv_cache_usage_perc',
        'vllm:hisparse_host_cache_usage_perc',
    }
    for line in http_req(f'{url}/metrics', timeout=30.0).splitlines():
        if line.startswith('#') or not line.strip():
            continue
        for key in (
            'vllm:generation_tokens_total',
            'vllm:prompt_tokens_total',
            'vllm:num_requests_running',
            'vllm:num_requests_waiting',
            'vllm:kv_cache_usage_perc',
            'vllm:num_preemptions_total',
            'vllm:hisparse_cache_hits_total',
            'vllm:hisparse_cache_misses_total',
            'vllm:hisparse_host_to_device_bytes_total',
            'vllm:hisparse_host_cache_usage_perc',
            'vllm:hisparse_pending_page_transfers',
        ):
            if line.startswith(key + '{') or line.startswith(key + ' '):
                try:
                    val = float(line.split()[-1])
                    if key in gauge_keys:
                        gauge_vals.setdefault(key, []).append(val)
                    else:
                        out[key] = out.get(key, 0.0) + val
                except ValueError:
                    pass
    for k, vals in gauge_vals.items():
        out[k] = sum(vals) / len(vals)
        out[k + '_max'] = max(vals)
    return out


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def compute_stats(
    m0: dict,
    m1: dict,
    p0_m: dict,
    p1_m: dict,
    t0: float,
    t1: float,
    all_ts: list[list[float]],
    is_dp8: bool = False,
) -> dict:
    dt = max(1e-6, t1 - t0)
    gen = m1.get('vllm:generation_tokens_total', 0.0) - m0.get('vllm:generation_tokens_total', 0.0)
    gen_tps = gen / dt
    d_run = 0.5 * (m0.get('vllm:num_requests_running', 0.0) + m1.get('vllm:num_requests_running', 0.0))
    d_wait = 0.5 * (m0.get('vllm:num_requests_waiting', 0.0) + m1.get('vllm:num_requests_waiting', 0.0))
    preempt = m1.get('vllm:num_preemptions_total', 0.0) - m0.get('vllm:num_preemptions_total', 0.0)
    itl_mean_ms = (1000.0 * d_run / gen_tps) if gen_tps > 0 else 0.0

    step_gaps: list[float] = []
    for ts_list in all_ts:
        in_win = [t for t in ts_list if t0 <= t <= t1]
        if len(in_win) >= 2:
            for a, b in zip(in_win[:-1], in_win[1:]):
                gap_ms = (b - a) * 1000.0
                if gap_ms > 2.0:
                    step_gaps.append(gap_ms)

    out = {
        'd_running': round(d_run, 2),
        'd_waiting': round(d_wait, 2),
        'd_kv_usage': round(m1.get('vllm:kv_cache_usage_perc', 0.0), 4),
        'd_kv_usage_max': round(m1.get('vllm:kv_cache_usage_perc_max', m1.get('vllm:kv_cache_usage_perc', 0.0)), 4),
        'p_kv_usage': round(p1_m.get('vllm:kv_cache_usage_perc', 0.0), 4),
        'preemptions_in_win': int(round(preempt)),
        'server_gen_tok_s': round(gen_tps, 1),
        'itl_mean_ms': round(itl_mean_ms, 2),
        'itl_p50_ms': round(percentile(step_gaps, 0.50), 2),
        'itl_p90_ms': round(percentile(step_gaps, 0.90), 2),
        'itl_p99_ms': round(percentile(step_gaps, 0.99), 2),
        'window_s': round(dt, 2),
    }

    hs_hits = m1.get('vllm:hisparse_cache_hits_total', 0.0) - m0.get('vllm:hisparse_cache_hits_total', 0.0)
    hs_misses = m1.get('vllm:hisparse_cache_misses_total', 0.0) - m0.get('vllm:hisparse_cache_misses_total', 0.0)
    hs_h2d_bytes = (
        m1.get('vllm:hisparse_host_to_device_bytes_total', 0.0)
        - m0.get('vllm:hisparse_host_to_device_bytes_total', 0.0)
    )
    if (hs_hits + hs_misses) > 0:
        out['hisparse_hit_rate'] = round(hs_hits / (hs_hits + hs_misses), 4)
        out['hisparse_hits_delta'] = int(round(hs_hits))
        out['hisparse_misses_delta'] = int(round(hs_misses))
        out['hisparse_h2d_metric_gb_s'] = round(hs_h2d_bytes / dt / 1e9, 2)
        tp_mult = 1.0 if is_dp8 else 8.0
        out['hisparse_h2d_8card_est_gb_s'] = round((hs_misses * 656.0 * tp_mult) / dt / 1e9, 2)
        out['hisparse_host_kv_usage'] = round(m1.get('vllm:hisparse_host_cache_usage_perc', 0.0), 4)
        out['hisparse_host_kv_usage_max'] = round(
            m1.get('vllm:hisparse_host_cache_usage_perc_max', m1.get('vllm:hisparse_host_cache_usage_perc', 0.0)),
            4,
        )
    return out


def run_sanity(tag: str, p0_url: str, proxy_url: str, run_dir: Path) -> None:
    log(tag, 'Running quick 1P1D Sanity Check (short prompt) vs standalone P0...')
    toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {
            'model': MODEL,
            'messages': [{'role': 'user', 'content': 'Explain quicksort in two sentences.'}],
            'add_generation_prompt': True,
        },
    ))['tokens']
    body = {'model': MODEL, 'prompt': toks, 'max_tokens': 48, 'temperature': 0.0, 'stream': False}
    ref = json.loads(http_req(f'{p0_url}/v1/completions', body, timeout=300.0))['choices'][0]['text']
    pd = json.loads(http_req(f'{proxy_url}/v1/completions', body, timeout=300.0))['choices'][0]['text']
    res = {'exact_match': ref == pd, 'ref': ref[:180], 'pd': pd[:180]}
    log(tag, f'  Sanity result: {json.dumps(res, ensure_ascii=False)}')
    (run_dir / 'sanity.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--mode',
        required=True,
        choices=['base3_pp1_tp8', 'hisparse_pp1_tp8', 'base3_dp8', 'hisparse_dp8'],
    )
    ap.add_argument('--p-host', required=True)
    ap.add_argument('--d-host', required=True)
    ap.add_argument('--p-mode', default='dep8', choices=['dep8', 'tp8'])
    ap.add_argument('--proxy-port', type=int, required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--prompt-len', type=int, default=72000)
    ap.add_argument('--levels', default='4,8,12,16,20,24,32,40,48,64')
    ap.add_argument('--measure-s', type=float, default=20.0)
    ap.add_argument('--profile-s', type=float, default=1.2)
    ap.add_argument('--profile-bs-list', default='12,16,24,32,48,64')
    ap.add_argument('--no-profile', action='store_true')
    ap.add_argument('--max-tokens', type=int, default=60000)
    ap.add_argument('--temperature', type=float, default=0.6)
    ap.add_argument('--host-pool-gib', type=int, default=256)
    ap.add_argument('--host-pool-gib-per-dp', type=int, default=64)
    ap.add_argument('--d-gpu-util', type=float, default=0.93)
    ap.add_argument('--p-gpu-util', type=float, default=0.93)
    ap.add_argument('--skip-p-launch', action='store_true')
    ap.add_argument('--skip-d-launch', action='store_true')
    ap.add_argument('--no-cleanup', action='store_true')
    args = ap.parse_args()

    p_host = args.p_host.strip()
    d_host = args.d_host.strip()
    all_hosts = [p_host, d_host]
    run_dir = LOCAL_RUN_ROOT / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    remote_log_dir = f'{REMOTE_RUN_ROOT}/{args.tag}'
    prof_dir = f'{remote_log_dir}/torch_profile'
    levels = [int(x) for x in args.levels.split(',') if x.strip()]
    profile_bs_set = {int(x) for x in args.profile_bs_list.split(',') if x.strip()}

    p0_url = f'http://{p_host}:8100'
    d0_url = f'http://{d_host}:8200'

    to_clean = []
    if not args.skip_p_launch:
        to_clean.append(p_host)
    if not args.skip_d_launch:
        to_clean.append(d_host)
    if to_clean:
        log(args.tag, f'Cleaning hosts: {to_clean}...')
        cleanup_hosts(to_clean)
        time.sleep(3)
    if not args.skip_p_launch:
        log(args.tag, f'Launching P ({args.p_mode}) on {p_host}...')
        launch_prefill_8g(p_host, all_hosts, remote_log_dir, p_mode=args.p_mode, gpu_util=args.p_gpu_util)
    if not args.skip_d_launch:
        log(args.tag, f'Launching D ({args.mode}) on {d_host}...')
        launch_decode_8g(
            d_host, all_hosts, args.mode, remote_log_dir, prof_dir,
            gpu_util=args.d_gpu_util,
            host_pool_gib=args.host_pool_gib,
            host_pool_gib_per_dp=args.host_pool_gib_per_dp,
        )

    front = None
    front_log = None
    try:
        log(args.tag, f'Waiting for P ({p0_url}) and D ({d0_url}) health...')
        wait_http_health(p0_url, 2400, args.tag)
        wait_http_health(d0_url, 2400, args.tag)
        log(args.tag, f'P and D READY! Starting mc_proxy (--pd-protocol mooncake) on :{args.proxy_port}...')

        front_cmd = [
            PY_BIN, PROXY_SCRIPT,
            '--port', str(args.proxy_port),
            '--prefiller-hosts', p_host, '--prefiller-ports', '8100',
            '--decoder-hosts', d_host, '--decoder-ports', '8200',
            '--prefiller-bootstrap-ports', '8998',
            '--prefill-routing', 'round_robin', '--decode-routing', 'least_loaded',
            '--pd-protocol', 'mooncake',
        ]
        if args.p_mode == 'dep8':
            front_cmd += ['--prefiller-dp-size', '8']
        no_proxy = ','.join(['127.0.0.1', 'localhost', *all_hosts])
        env = dict(os.environ, HF_HUB_OFFLINE='1', no_proxy=no_proxy, NO_PROXY=no_proxy)
        front_log = (run_dir / 'proxy.log').open('w', buffering=1)
        front = subprocess.Popen(
            front_cmd, stdout=front_log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        for _ in range(60):
            if port_open('127.0.0.1', args.proxy_port):
                break
            time.sleep(1)
        proxy_url = f'http://127.0.0.1:{args.proxy_port}'
        for _ in range(60):
            try:
                http_req(f'{proxy_url}/healthcheck', timeout=5.0)
                break
            except Exception:
                time.sleep(1)

        run_sanity(args.tag, p0_url, proxy_url, run_dir)

        rng = random.Random(42)
        log(args.tag, f'Tokenizing {max(levels)} unique {args.prompt_len}-token prompts...')
        base_body = build_base_body(rng, args.prompt_len, p0_url)
        prompts = [build_unique_prompt(i, rng, base_body, args.prompt_len, p0_url) for i in range(max(levels))]

        results = {
            'tag': args.tag,
            'mode': args.mode,
            'p_mode': args.p_mode,
            'p_host': p_host,
            'd_host': d_host,
            'model_path': MODEL_PATH,
            'prompt_len': args.prompt_len,
            'host_pool_gib': (
                args.host_pool_gib_per_dp
                if args.mode == 'hisparse_dp8'
                else (args.host_pool_gib if args.mode.startswith('hisparse') else None)
            ),
            'levels': {},
        }

        for bs in levels:
            log(args.tag, f'=== Target bs={bs} (prompt_len={args.prompt_len}) ===')
            evs = [threading.Event() for _ in range(bs)]
            stop_ev = threading.Event()
            all_ts: list[list[float]] = [[] for _ in range(bs)]
            errs: list[str] = []

            with concurrent.futures.ThreadPoolExecutor(max_workers=bs + 4) as pool:
                futs = [
                    pool.submit(
                        stream_req, proxy_url, prompts[i], args.max_tokens, args.temperature,
                        evs[i], stop_ev, all_ts[i], errs,
                    )
                    for i in range(bs)
                ]

                stable_cap_s = 0.0
                last_run = -1
                capacity_capped = False
                t_submit = time.monotonic()
                last_prog = t_submit
                wait_deadline = t_submit + 1800.0
                while time.monotonic() < wait_deadline:
                    arrived = sum(e.is_set() for e in evs)
                    try:
                        m = parse_metrics(d0_url)
                        pm = parse_metrics(p0_url)
                    except Exception:
                        time.sleep(2)
                        continue
                    d_run = int(round(m.get('vllm:num_requests_running', 0.0)))
                    d_wait = int(round(m.get('vllm:num_requests_waiting', 0.0)))
                    p_run = int(round(pm.get('vllm:num_requests_running', 0.0)))
                    p_wait = int(round(pm.get('vllm:num_requests_waiting', 0.0)))
                    d_kv = m.get('vllm:kv_cache_usage_perc', 0.0)
                    hs_kv = m.get('vllm:hisparse_host_cache_usage_perc', 0.0)
                    p_kv = pm.get('vllm:kv_cache_usage_perc', 0.0)

                    now = time.monotonic()
                    if now - last_prog >= 15.0:
                        log(
                            args.tag,
                            f'  [bs={bs} +{now - t_submit:.0f}s] arrived={arrived}/{bs} '
                            f'D(run={d_run},wait={d_wait},kv={d_kv:.3f},hs={hs_kv:.3f}) '
                            f'P(run={p_run},wait={p_wait},kv={p_kv:.3f}) errs={len(errs)}',
                        )
                        last_prog = now

                    if arrived >= bs and d_run >= bs and d_wait == 0:
                        log(
                            args.tag,
                            f'  [bs={bs}] Full batch active in {now - t_submit:.1f}s: '
                            f'd_run={d_run}, d_kv={d_kv:.3f}, hs_kv={hs_kv:.3f}',
                        )
                        break

                    if d_wait > 0 and (d_run + d_wait) >= bs and p_run == 0 and p_wait == 0:
                        if d_run == last_run:
                            stable_cap_s += 1.0
                        else:
                            stable_cap_s = 0.0
                            last_run = d_run
                        if stable_cap_s >= 20.0:
                            capacity_capped = True
                            log(
                                args.tag,
                                f'  [bs={bs}] Capacity cap reached: d_run={d_run}, d_wait={d_wait}, '
                                f'd_kv={d_kv:.3f}, hs_kv={hs_kv:.3f}',
                            )
                            break
                    else:
                        stable_cap_s = 0.0
                        last_run = d_run
                    time.sleep(1.0)

                log(args.tag, f'  [bs={bs}] Stabilizing 5.0s before clean {args.measure_s}s ITL window...')
                time.sleep(5.0)
                m0 = parse_metrics(d0_url)
                p0_m = parse_metrics(p0_url)
                t0 = time.monotonic()
                time.sleep(args.measure_s)
                m1 = parse_metrics(d0_url)
                p1_m = parse_metrics(p0_url)
                t1 = time.monotonic()
                stats = compute_stats(
                    m0, m1, p0_m, p1_m, t0, t1, all_ts,
                    is_dp8=args.mode.endswith('_dp8'),
                )
                stats['target_bs'] = bs
                stats['capacity_capped'] = capacity_capped
                stats['client_errors'] = len(errs)
                if errs:
                    stats['sample_error'] = errs[0]
                log(args.tag, f'  [bs={bs}] CLEAN METRICS: {stats}')

                if (not args.no_profile) and stats['d_running'] > 0 and (bs in profile_bs_set or capacity_capped):
                    try:
                        log(args.tag, f'  [bs={bs}] Capturing torch.profiler for {args.profile_s}s...')
                        http_post_empty(f'{d0_url}/start_profile')
                        time.sleep(args.profile_s)
                        http_post_empty(f'{d0_url}/stop_profile')
                        time.sleep(6.0)
                        prof_sub = f'{prof_dir}/{args.tag}_bs{bs}'
                        ssh(
                            d_host,
                            f'mkdir -p {prof_sub} && '
                            f'find {prof_dir} -maxdepth 1 -type f '
                            f'\\( -name "*.pt.trace.json*" -o -name "*.json.gz" \\) '
                            f'-exec mv {{}} {prof_sub}/ \\;',
                            timeout=60,
                        )
                        n_files = int(ssh(d_host, f'ls -1 {prof_sub} 2>/dev/null | wc -l').strip() or '0')
                        stats['torch_profile_dir'] = prof_sub
                        stats['torch_profile_files'] = n_files
                        log(args.tag, f'  [bs={bs}] Saved {n_files} trace files to {prof_sub}')
                    except Exception as pe:
                        log(args.tag, f'  [bs={bs}] WARNING torch.profiler failed: {pe}')
                        stats['torch_profile_error'] = str(pe)

                stop_ev.set()
                for f in futs:
                    try:
                        f.result(timeout=60)
                    except Exception:
                        pass

                results['levels'][f'bs{bs}'] = stats
                (run_dir / 'summary.json').write_text(
                    json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8'
                )

            # Drain D before next bs
            for _ in range(180):
                try:
                    md = parse_metrics(d0_url)
                    if md.get('vllm:num_requests_running', 0) == 0 and md.get('vllm:num_requests_waiting', 0) == 0:
                        break
                except Exception:
                    break
                time.sleep(0.5)

            if capacity_capped or stats['preemptions_in_win'] > 0:
                log(args.tag, f'Stopping sweep after bs={bs} (capacity_capped={capacity_capped})')
                break

        log(args.tag, f'ALL DONE! Summary written to {run_dir / "summary.json"}')
    finally:
        if front is not None:
            front.terminate()
        if front_log is not None:
            front_log.close()
        if not args.no_cleanup and not args.skip_d_launch:
            cleanup_hosts([d_host] if args.skip_p_launch else all_hosts)


if __name__ == '__main__':
    main()
