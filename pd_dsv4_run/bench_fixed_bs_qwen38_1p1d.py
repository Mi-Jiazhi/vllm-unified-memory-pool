#!/usr/bin/env python3
"""Phase 0 Fixed-BS 1P1D decode ITL + torch.profiler benchmark for Qwen3.8-Flash-Next.

Compares upstream-vllm/main + PR #68281 on QSA:
  - non_hisparse: P (TEP8, NixlConnector producer) -> D (TEP8, NixlConnector consumer)
  - hisparse:     P (TEP8, NixlConnector producer) -> D (TEP8, MultiConnector[NixlConnector, HiSparseConnector])
Supports FP8 and BF16 KV cache dtypes, PLE CPU offload toggle, sanity check vs standalone ref,
and multi-bs torch.profiler capture.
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

MODEL_PATH = (
    '/dockerdata/.cache/huggingface/hub/'
    'models--Qwen--Qwen3.8-Flash-Next/snapshots/'
    '812d96e10a0dd82b69d749e68693698cf6c36daa'
)
MODEL = 'qwen3.8-flash-next'
PY_BIN = '/dockerdata/.vllm_qwen38_hs/bin/python'
VLLM_TREE = '/dockerdata/vllm_qwen38_hisparse'
PROXY_SCRIPT = '/dockerdata/ukv3m/agentx_repro/scripts12n/mc_proxy.py'
LOCAL_RUN_ROOT = Path('/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/qwen38_phase0_runs')
REMOTE_RUN_ROOT = '/dockerdata/qwen38_phase0_runs'

SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
COLORS = ['红色', '橙色', '黄色', '绿色', '青色', '蓝色', '紫色', '黑色', '白色', '灰色']
UCX_8NIC = (
    'mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,'
    'mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1'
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


def wait_http_health(url: str, timeout_s: float = 1800.0, tag: str = '') -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            http_req(f'{url}/health', timeout=5.0)
            return
        except Exception:
            time.sleep(5)
    raise TimeoutError(f'[{tag}] Timed out waiting for {url}/health')


def cleanup_host(host: str) -> None:
    cmd = (
        '/tmp/killvllm.sh >/dev/null 2>&1 || true; '
        'rm -f /dev/shm/hisparse_* /dev/shm/ukv_* 2>/dev/null || true'
    )
    ssh(host, cmd, timeout=90)


def _common_env(no_proxy_hosts: list[str]) -> str:
    no_proxy = ','.join(['127.0.0.1', 'localhost', *no_proxy_hosts])
    return (
        'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        'VLLM_PORT VLLM_PP_LAYER_PARTITION VLLM_PREFIX_CACHE_RETENTION_INTERVAL; '
        'ulimit -l unlimited 2>/dev/null || true; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 '
        'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 '
        'VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_KV_CACHE_LAYOUT=BLNHC '
        'VLLM_SSM_CONV_STATE_LAYOUT=DS '
        'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 '
        f'NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all '
        f'UCX_NET_DEVICES={UCX_8NIC}; '
    )


def launch_prefill(
    host_a: str,
    peer_hosts: list[str],
    kv_cache_dtype: str,
    remote_log_dir: str,
    port: int = 8100,
    side_port: int = 5559,
    gpu_util: float = 0.90,
    num_spec_tokens: int = 0,
) -> str:
    env = _common_env([host_a, *peer_hosts])
    attn_cfg = json.dumps({'indexer_kv_dtype': 'bf16'}, separators=(',', ':'))
    p_kv = json.dumps(
        {'kv_connector': 'NixlConnector', 'kv_role': 'kv_producer'},
        separators=(',', ':'),
    )
    spec_flag = ''
    if num_spec_tokens > 0:
        spec_cfg = json.dumps(
            {'method': 'mtp', 'num_speculative_tokens': num_spec_tokens},
            separators=(',', ':'),
        )
        spec_flag = f"--speculative-config '{spec_cfg}' "
    cmd = (
        f'mkdir -p {remote_log_dir} && {env}'
        f'export VLLM_HOST_IP="{host_a}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
        f'VLLM_NIXL_SIDE_CHANNEL_PORT={side_port}; '
        f'(setsid nohup {PY_BIN} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
        f'--served-model-name {MODEL} '
        f'--tensor-parallel-size 8 --enable-expert-parallel '
        f'--dtype bfloat16 --kv-cache-dtype {kv_cache_dtype} '
        f"--attention-config '{attn_cfg}' "
        f'{spec_flag}'
        f'--max-model-len 262144 --max-num-batched-tokens 8192 --max-num-seqs 128 '
        f'--enable-chunked-prefill --enable-prefix-caching --enforce-eager '
        f'--gpu-memory-utilization {gpu_util} --distributed-executor-backend mp '
        f'--seed 42 --no-enable-log-requests --host 0.0.0.0 --port {port} '
        f"--kv-transfer-config '{p_kv}' "
        f'> {remote_log_dir}/prefill.log 2>&1 < /dev/null &)'
    )
    ssh(host_a, cmd)
    return f'http://{host_a}:{port}'


def launch_decode(
    host_b: str,
    peer_hosts: list[str],
    mode: str,
    kv_cache_dtype: str,
    remote_log_dir: str,
    prof_dir: str,
    port: int = 8200,
    side_port: int = 5659,
    gpu_util: float = 0.93,
    host_pool_gib: int = 256,
    ple_cpu_offload: bool = True,
    num_spec_tokens: int = 0,
) -> str:
    env = _common_env([host_b, *peer_hosts])
    is_hs = (mode == 'hisparse')
    if is_hs:
        attn_cfg = json.dumps(
            {'indexer_kv_dtype': 'bf16', 'hisparse_config': {}},
            separators=(',', ':'),
        )
        d_kv = json.dumps(
            {
                'kv_connector': 'MultiConnector',
                'kv_role': 'kv_both',
                'kv_buffer_device': 'cuda',
                'kv_load_failure_policy': 'fail',
                'kv_connector_extra_config': {
                    'connectors': [
                        {'kv_connector': 'NixlConnector', 'kv_role': 'kv_consumer'},
                        {
                            'kv_connector': 'HiSparseConnector',
                            'kv_role': 'kv_both',
                            'kv_connector_extra_config': {'host_pool_gib': host_pool_gib},
                        },
                    ]
                },
            },
            separators=(',', ':'),
        )
        compact_cmd = ''
    else:
        attn_cfg = json.dumps({'indexer_kv_dtype': 'bf16'}, separators=(',', ':'))
        d_kv = json.dumps(
            {'kv_connector': 'NixlConnector', 'kv_role': 'kv_consumer'},
            separators=(',', ':'),
        )
        compact_cmd = ''

    engram_flag = ''
    if not ple_cpu_offload:
        engram_flag = "--engram-config '{\"cpu_offload\":false}' "

    spec_flag = ''
    if num_spec_tokens > 0:
        spec_cfg = json.dumps(
            {'method': 'mtp', 'num_speculative_tokens': num_spec_tokens},
            separators=(',', ':'),
        )
        spec_flag = f"--speculative-config '{spec_cfg}' "

    d_comp = json.dumps(
        {
            'mode': 0,
            'cudagraph_mode': 'FULL_DECODE_ONLY',
            'decode_cudagraph_capture_request_sizes': [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128],
            'max_decode_cudagraph_capture_tokens': 1024,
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
    cmd = (
        f'mkdir -p {remote_log_dir} {prof_dir} && {compact_cmd}{env}'
        f'export VLLM_HOST_IP="{host_b}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_b}" '
        f'VLLM_NIXL_SIDE_CHANNEL_PORT={side_port}; '
        f'(setsid nohup {PY_BIN} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
        f'--served-model-name {MODEL} '
        f'--tensor-parallel-size 8 --enable-expert-parallel '
        f'--dtype bfloat16 --kv-cache-dtype {kv_cache_dtype} '
        f"--attention-config '{attn_cfg}' "
        f'{engram_flag}'
        f'{spec_flag}'
        f'--max-model-len 262144 --max-num-batched-tokens 2048 --max-num-seqs 256 '
        f'--enable-chunked-prefill --no-enable-prefix-caching '
        f'--gpu-memory-utilization {gpu_util} --watermark 0.05 '
        f'--distributed-executor-backend mp '
        f"--compilation-config '{d_comp}' "
        f"--profiler-config '{prof_cfg}' "
        f'--seed 42 --no-enable-log-requests --host 0.0.0.0 --port {port} '
        f"--kv-transfer-config '{d_kv}' "
        f'> {remote_log_dir}/decode.log 2>&1 < /dev/null &)'
    )
    ssh(host_b, cmd)
    return f'http://{host_b}:{port}'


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
    for line in http_req(f'{url}/metrics', timeout=30.0).splitlines():
        if line.startswith('#') or not line.strip():
            continue
        for key in (
            'vllm:generation_tokens_total',
            'vllm:prompt_tokens_total',
            'vllm:spec_decode_num_drafts_total',
            'vllm:spec_decode_num_accepted_tokens_total',
            'vllm:num_requests_running',
            'vllm:num_requests_waiting',
            'vllm:kv_cache_usage_perc',
            'vllm:num_preemptions_total',
            'vllm:hisparse_cache_hits_total',
            'vllm:hisparse_cache_misses_total',
            'vllm:hisparse_host_to_device_bytes_total',
            'vllm:hisparse_host_cache_usage_perc',
            'vllm:hisparse_pending_page_transfers',
            'vllm:nixl_num_failed_transfers_total',
            'vllm:nixl_num_failed_notifications_total',
        ):
            if line.startswith(key + '{') or line.startswith(key + ' '):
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


def compute_stats(
    m0: dict,
    m1: dict,
    p0_m: dict,
    p1_m: dict,
    t0: float,
    t1: float,
    all_ts: list[list[float]],
    kv_cache_dtype: str,
) -> dict:
    dt = max(1e-6, t1 - t0)
    gen = m1.get('vllm:generation_tokens_total', 0.0) - m0.get('vllm:generation_tokens_total', 0.0)
    drafts = m1.get('vllm:spec_decode_num_drafts_total', 0.0) - m0.get('vllm:spec_decode_num_drafts_total', 0.0)
    acc = m1.get('vllm:spec_decode_num_accepted_tokens_total', 0.0) - m0.get('vllm:spec_decode_num_accepted_tokens_total', 0.0)
    acc_len = (1.0 + acc / drafts) if drafts > 0 else 1.0
    gen_tps = gen / dt
    d_run = 0.5 * (m0.get('vllm:num_requests_running', 0.0) + m1.get('vllm:num_requests_running', 0.0))
    d_wait = 0.5 * (m0.get('vllm:num_requests_waiting', 0.0) + m1.get('vllm:num_requests_waiting', 0.0))
    preempt = m1.get('vllm:num_preemptions_total', 0.0) - m0.get('vllm:num_preemptions_total', 0.0)
    itl_mean_ms = (1000.0 * d_run / gen_tps) if gen_tps > 0 else 0.0
    verify_step_mean_ms = itl_mean_ms * acc_len

    step_gaps: list[float] = []
    for ts_list in all_ts:
        in_win = [t for t in ts_list if t0 <= t <= t1]
        if len(in_win) >= 2:
            for a, b in zip(in_win[:-1], in_win[1:]):
                gap_ms = (b - a) * 1000.0
                if gap_ms > 2.0:
                    step_gaps.append(gap_ms)

    vs_p50 = percentile(step_gaps, 0.50)
    vs_p90 = percentile(step_gaps, 0.90)
    vs_p99 = percentile(step_gaps, 0.99)

    bytes_per_row_rank = 512.0 if kv_cache_dtype == 'fp8' else 1024.0

    out = {
        'd_running': round(d_run, 2),
        'd_waiting': round(d_wait, 2),
        'd_kv_usage': round(m1.get('vllm:kv_cache_usage_perc', 0.0), 4),
        'p_kv_usage': round(p1_m.get('vllm:kv_cache_usage_perc', 0.0), 4),
        'p_kv_usage_start': round(p0_m.get('vllm:kv_cache_usage_perc', 0.0), 4),
        'preemptions_in_win': int(round(preempt)),
        'server_gen_tok_s': round(gen_tps, 1),
        'mean_accept_len': round(acc_len, 3),
        'verify_step_mean_ms': round(verify_step_mean_ms, 2),
        'verify_step_p50_ms': round(vs_p50, 2),
        'verify_step_p90_ms': round(vs_p90, 2),
        'verify_step_p99_ms': round(vs_p99, 2),
        'itl_mean_ms': round(itl_mean_ms, 2),
        'itl_p50_ms': round(vs_p50 / max(1e-6, acc_len), 2),
        'itl_p90_ms': round(vs_p90 / max(1e-6, acc_len), 2),
        'itl_p99_ms': round(vs_p99 / max(1e-6, acc_len), 2),
        'window_s': round(dt, 2),
        'nixl_failed_transfers': int(round(
            m1.get('vllm:nixl_num_failed_transfers_total', 0.0)
            - m0.get('vllm:nixl_num_failed_transfers_total', 0.0)
        )),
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
        out['hisparse_h2d_8card_est_gb_s'] = round((hs_misses * bytes_per_row_rank * 8.0) / dt / 1e9, 2)
        out['hisparse_host_kv_usage'] = round(m1.get('vllm:hisparse_host_cache_usage_perc', 0.0), 4)

    return out


def run_sanity_check(
    tag: str,
    p0_url: str,
    d0_url: str,
    proxy_url: str,
    ref_url: str,
    run_dir: Path,
) -> dict:
    log(tag, 'Running Sanity Check (short prompt + 16K prompt) vs standalone reference...')
    rng = random.Random(123)
    short_prompt = json.loads(http_req(
        f'{p0_url}/tokenize',
        {
            'model': MODEL,
            'messages': [{'role': 'user', 'content': '请用三句话简要介绍快速排序算法的核心思想和时间复杂度。'}],
            'add_generation_prompt': True,
        },
    ))['tokens']
    base_16k = build_base_body(rng, 16384, p0_url)
    long_prompt = build_unique_prompt(999, rng, base_16k, 16384, p0_url)

    cases = [('short', short_prompt), ('16k', long_prompt)]
    report: dict = {'cases': {}}
    for name, toks in cases:
        m_before = parse_metrics(d0_url)
        req_body = {
            'model': MODEL,
            'prompt': toks,
            'max_tokens': 64,
            'temperature': 0.0,
            'logprobs': 1,
            'stream': False,
        }
        ref_resp = json.loads(http_req(f'{ref_url}/v1/completions', req_body, timeout=600.0))
        pd_resp = json.loads(http_req(f'{proxy_url}/v1/completions', req_body, timeout=600.0))
        m_after = parse_metrics(d0_url)

        ref_text = ref_resp['choices'][0]['text']
        pd_text = pd_resp['choices'][0]['text']
        ref_lps = ref_resp['choices'][0].get('logprobs', {}).get('token_logprobs', [])
        pd_lps = pd_resp['choices'][0].get('logprobs', {}).get('token_logprobs', [])
        lp_diffs = [
            abs(a - b) for a, b in zip(ref_lps, pd_lps)
            if a is not None and b is not None
        ]
        ref_toks = ref_resp['choices'][0].get('logprobs', {}).get('tokens', [])
        pd_toks = pd_resp['choices'][0].get('logprobs', {}).get('tokens', [])
        tok_match = sum(a == b for a, b in zip(ref_toks, pd_toks))

        case_res = {
            'prompt_tokens': len(toks),
            'exact_text_match': ref_text == pd_text,
            'token_match': f'{tok_match}/{max(len(ref_toks), len(pd_toks))}',
            'max_abs_logprob_diff': round(max(lp_diffs), 6) if lp_diffs else None,
            'mean_abs_logprob_diff': round(sum(lp_diffs) / len(lp_diffs), 6) if lp_diffs else None,
            'ref_text_head': ref_text[:200],
            'pd_text_head': pd_text[:200],
            'nixl_failed_transfers_delta': int(round(
                m_after.get('vllm:nixl_num_failed_transfers_total', 0.0)
                - m_before.get('vllm:nixl_num_failed_transfers_total', 0.0)
            )),
            'hisparse_hits_delta': int(round(
                m_after.get('vllm:hisparse_cache_hits_total', 0.0)
                - m_before.get('vllm:hisparse_cache_hits_total', 0.0)
            )),
            'hisparse_misses_delta': int(round(
                m_after.get('vllm:hisparse_cache_misses_total', 0.0)
                - m_before.get('vllm:hisparse_cache_misses_total', 0.0)
            )),
            'hisparse_h2d_bytes_delta': int(round(
                m_after.get('vllm:hisparse_host_to_device_bytes_total', 0.0)
                - m_before.get('vllm:hisparse_host_to_device_bytes_total', 0.0)
            )),
            'hisparse_host_kv_usage': round(m_after.get('vllm:hisparse_host_cache_usage_perc', 0.0), 6),
        }
        report['cases'][name] = case_res
        log(tag, f'  Sanity [{name}]: {json.dumps(case_res, ensure_ascii=False)}')

    (run_dir / 'sanity.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['non_hisparse', 'hisparse'])
    ap.add_argument('--kv-cache-dtype', default='fp8', choices=['fp8', 'bfloat16'])
    ap.add_argument('--host-a', required=True, help='Prefill host IP')
    ap.add_argument('--host-b', required=True, help='Decode host IP')
    ap.add_argument('--p-port', type=int, default=8100)
    ap.add_argument('--d-port', type=int, default=8200)
    ap.add_argument('--proxy-port', type=int, required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--prompt-len', type=int, default=200000)
    ap.add_argument('--levels', default='8,16,24,32,48,56,64')
    ap.add_argument('--measure-s', type=float, default=20.0)
    ap.add_argument('--profile-s', type=float, default=1.2)
    ap.add_argument('--profile-bs-list', default='32,64')
    ap.add_argument('--no-profile', action='store_true')
    ap.add_argument('--max-tokens', type=int, default=60000)
    ap.add_argument('--temperature', type=float, default=0.6)
    ap.add_argument('--host-pool-gib', type=int, default=320)
    ap.add_argument('--d-gpu-util', type=float, default=0.93)
    ap.add_argument('--p-gpu-util', type=float, default=0.90)
    ap.add_argument('--no-ple-cpu-offload', action='store_true')
    ap.add_argument('--num-spec-tokens', type=int, default=0)
    ap.add_argument('--skip-launch-p', action='store_true')
    ap.add_argument('--skip-launch-d', action='store_true')
    ap.add_argument('--no-cleanup', action='store_true')
    ap.add_argument('--sanity-only', action='store_true')
    ap.add_argument('--ref-url', default='', help='Standalone reference URL for sanity check')
    ap.add_argument('--prof-dir', default='', help='Override remote torch_profiler_dir (when reusing an existing D server)')
    args = ap.parse_args()

    run_dir = LOCAL_RUN_ROOT / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    remote_log_dir = f'{REMOTE_RUN_ROOT}/{args.tag}'
    prof_dir = args.prof_dir or f'{remote_log_dir}/torch_profile'
    levels = [int(x) for x in args.levels.split(',') if x.strip()]
    profile_bs_set = {int(x) for x in args.profile_bs_list.split(',') if x.strip()}

    p0_url = f'http://{args.host_a}:{args.p_port}'
    d0_url = f'http://{args.host_b}:{args.d_port}'

    if not args.skip_launch_p:
        log(args.tag, f'Cleaning & launching Prefill on {args.host_a} ({args.kv_cache_dtype})...')
        cleanup_host(args.host_a)
        time.sleep(3)
        launch_prefill(
            args.host_a, [args.host_b], args.kv_cache_dtype, remote_log_dir,
            port=args.p_port, gpu_util=args.p_gpu_util,
            num_spec_tokens=args.num_spec_tokens,
        )

    if not args.skip_launch_d:
        log(args.tag, f'Cleaning & launching Decode ({args.mode}, {args.kv_cache_dtype}, mtp={args.num_spec_tokens}) on {args.host_b}...')
        cleanup_host(args.host_b)
        time.sleep(3)
        launch_decode(
            args.host_b, [args.host_a], args.mode, args.kv_cache_dtype,
            remote_log_dir, prof_dir, port=args.d_port,
            gpu_util=args.d_gpu_util, host_pool_gib=args.host_pool_gib,
            ple_cpu_offload=(not args.no_ple_cpu_offload),
            num_spec_tokens=args.num_spec_tokens,
        )

    front = None
    front_log = None
    try:
        log(args.tag, f'Waiting for P0 ({p0_url}) and D0 ({d0_url}) health...')
        wait_http_health(p0_url, 1800, args.tag)
        wait_http_health(d0_url, 1800, args.tag)
        log(args.tag, f'P0 and D0 are READY! Starting mc_proxy on :{args.proxy_port}...')

        front_cmd = [
            PY_BIN, PROXY_SCRIPT,
            '--port', str(args.proxy_port),
            '--prefiller-hosts', args.host_a, '--prefiller-ports', str(args.p_port),
            '--decoder-hosts', args.host_b, '--decoder-ports', str(args.d_port),
            '--prefiller-bootstrap-ports', '8998',
            '--prefill-routing', 'session', '--decode-routing', 'least_loaded',
            '--pd-protocol', 'nixl',
        ]
        env = dict(
            os.environ,
            HF_HUB_OFFLINE='1',
            no_proxy=f'127.0.0.1,localhost,{args.host_a},{args.host_b}',
            NO_PROXY=f'127.0.0.1,localhost,{args.host_a},{args.host_b}',
        )
        front_log = (run_dir / 'proxy.log').open('w', buffering=1)
        front = subprocess.Popen(
            front_cmd, stdout=front_log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        for _ in range(30):
            if port_open('127.0.0.1', args.proxy_port):
                break
            time.sleep(1)
        else:
            raise RuntimeError(f'mc_proxy failed to bind :{args.proxy_port}')
        proxy_url = f'http://127.0.0.1:{args.proxy_port}'
        # Wait for proxy healthcheck
        for _ in range(30):
            try:
                http_req(f'{proxy_url}/healthcheck', timeout=5.0)
                break
            except Exception:
                time.sleep(1)

        if args.ref_url:
            run_sanity_check(args.tag, p0_url, d0_url, proxy_url, args.ref_url, run_dir)
            if args.sanity_only:
                return

        rng = random.Random(42)
        log(args.tag, f'Tokenizing {max(levels)} unique {args.prompt_len}-token prompts...')
        base_body = build_base_body(rng, args.prompt_len, p0_url)
        prompts = [
            build_unique_prompt(i, rng, base_body, args.prompt_len, p0_url)
            for i in range(max(levels))
        ]

        results = {
            'tag': args.tag,
            'mode': args.mode,
            'kv_cache_dtype': args.kv_cache_dtype,
            'ple_cpu_offload': not args.no_ple_cpu_offload,
            'host_pool_gib': args.host_pool_gib if args.mode == 'hisparse' else None,
            'host_a': args.host_a,
            'host_b': args.host_b,
            'prompt_len': args.prompt_len,
            'ignore_eos': True,
            'temperature': args.temperature,
            'levels': {},
        }

        for bs in levels:
            log(args.tag, f'=== Target bs={bs} (prompt_len={args.prompt_len}, dtype={args.kv_cache_dtype}) ===')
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
                wait_deadline = time.monotonic() + 2400.0
                t_submit = time.monotonic()
                last_prog = t_submit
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
                    p_kv = pm.get('vllm:kv_cache_usage_perc', 0.0)
                    hs_kv = m.get('vllm:hisparse_host_cache_usage_perc', 0.0)

                    now = time.monotonic()
                    if now - last_prog >= 20.0:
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
                            f'd_run={d_run}, d_kv={d_kv:.3f}, hs_kv={hs_kv:.3f}, p_kv={p_kv:.3f}',
                        )
                        break

                    # Only declare capacity cap if D is waiting (and P is idle or D has all bs queued),
                    # OR if D's running count stopped growing while D has waiting requests.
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
                                f'arrived={arrived}, d_kv={d_kv:.3f}, hs_kv={hs_kv:.3f}',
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
                stats = compute_stats(m0, m1, p0_m, p1_m, t0, t1, all_ts, args.kv_cache_dtype)
                stats['target_bs'] = bs
                stats['capacity_capped'] = capacity_capped
                stats['client_errors'] = len(errs)
                if errs:
                    stats['sample_error'] = errs[0]
                log(args.tag, f'  [bs={bs}] CLEAN METRICS: {stats}')

                should_profile = (not args.no_profile) and (
                    bs in profile_bs_set or capacity_capped
                )
                if stats['d_running'] > 0 and should_profile:
                    try:
                        log(args.tag, f'  [bs={bs}] Capturing torch.profiler for {args.profile_s}s...')
                        http_post_empty(f'{d0_url}/start_profile')
                        time.sleep(args.profile_s)
                        http_post_empty(f'{d0_url}/stop_profile')
                        time.sleep(6.0)
                        prof_sub = f'{prof_dir}/{args.tag}_bs{bs}'
                        ssh(
                            args.host_b,
                            f'mkdir -p {prof_sub} && '
                            f'find {prof_dir} -maxdepth 1 -type f '
                            f'\\( -name "*.pt.trace.json*" -o -name "*.json.gz" \\) '
                            f'-exec mv {{}} {prof_sub}/ \\;',
                            timeout=60,
                        )
                        n_files = int(
                            ssh(args.host_b, f'ls -1 {prof_sub} 2>/dev/null | wc -l').strip() or '0'
                        )
                        stats['torch_profile_dir'] = prof_sub
                        stats['torch_profile_files'] = n_files
                        log(args.tag, f'  [bs={bs}] Saved {n_files} torch.profiler trace file(s) to {prof_sub}')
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
                log(
                    args.tag,
                    f'Stopping sweep after bs={bs} (capacity_capped={capacity_capped}, '
                    f'preemptions={stats["preemptions_in_win"]})',
                )
                break

        log(args.tag, f'ALL DONE! Summary written to {run_dir / "summary.json"}')
    finally:
        if front is not None:
            front.terminate()
        if front_log is not None:
            front_log.close()
        if not args.no_cleanup:
            if not args.skip_launch_p:
                cleanup_host(args.host_a)
            if not args.skip_launch_d:
                cleanup_host(args.host_b)


if __name__ == '__main__':
    main()
