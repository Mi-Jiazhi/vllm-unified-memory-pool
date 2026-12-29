#!/usr/bin/env python3
"""Prefill-only TP8 vs DP8 (+EP8) Base3 Benchmark across Input Lengths (8K..128K).

Runs on a single 8-GPU H20-3e host (no Decode engine, no KV transfer, no prefix caching)
using the exact Base3 runtime (kc1_glm_p16_dp4, UNIFIED_KV=0, humming 0.1.18, fp8_ds_mla,
No-MTP, --enforce-eager, --max-num-batched-tokens 8192).

Sweeps input lengths L in {8192, 16384, 32768, 65536, 98304, 131072} at:
  - bs=1  (single-request prefill latency / TTFT)
  - bs=8  (1 req/GPU under DP8 vs 8-way batch under TP8)
  - bs=16 (2 reqs/GPU under DP8 vs 16-way batch under TP8; saturated throughput)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import subprocess
import time
import urllib.request
from pathlib import Path

AGX = '/dockerdata/ukv3m/agentx_repro'
VLLM_PY = '/dockerdata/ukv3m/venv_hk0118/bin/python'
BASE3_TREE = f'{AGX}/trees/kc1_glm_p16_dp4:{AGX}/trees/kc1_glm_p16_dp4_ext'

MODELS = {
    'dsv32': {
        'path': '/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V3.2/snapshots/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6',
        'served': 'deepseek-v3.2',
        'max_len': 163840,
        'extra_flags': '--reasoning-parser deepseek_v3 --tokenizer-mode deepseek_v32',
    },
    'glm51': {
        'path': '/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db',
        'served': 'glm-5.1',
        'max_len': 202752,
        'extra_flags': '--reasoning-parser glm45',
    },
}

SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR',
    '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
COLORS = ['红色', '橙色', '黄色', '绿色', '青色', '蓝色', '紫色', '黑色', '白色', '灰色']


def log(tag: str, msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} [{tag}] {msg}', flush=True)


def ssh(host: str, cmd: str, timeout: float = 180.0) -> str:
    res = subprocess.run(
        SSH + [f'root@{host}', cmd], capture_output=True, text=True, timeout=timeout
    )
    return res.stdout


def http_req(url: str, body: dict | None = None, timeout: float = 1800.0) -> str:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={'Content-Type': 'application/json'},
        method='POST' if body is not None else 'GET',
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def wait_health(url: str, timeout_s: float = 2400.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            http_req(f'{url}/health', timeout=5.0)
            return
        except Exception:
            time.sleep(5)
    raise TimeoutError(f'Timed out waiting for {url}/health')


def cleanup_host(host: str) -> None:
    ssh(
        host,
        '/tmp/killvllm.sh >/dev/null 2>&1 || true; '
        'rm -rf /tmp/ukv-mps /tmp/ukv-mps-dp* /dev/shm/ukv_* /dev/shm/hisparse_* 2>/dev/null || true',
        timeout=90,
    )
    time.sleep(3)


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def build_base_body(rng: random.Random, length: int, url: str, served: str) -> list[int]:
    lines = [
        f'通用背景数据记录{i}：编号{i}样本的标签属性为{rng.choice(COLORS)}，数值权重{(i * 17) % 97}。'
        for i in range(6000)
    ]
    toks = json.loads(http_req(
        f'{url}/tokenize',
        {'model': served, 'messages': [{'role': 'user', 'content': '\n'.join(lines)}], 'add_generation_prompt': False},
    ))['tokens']
    while len(toks) < length:
        toks = toks + toks[4:]
    return toks[:length]


def build_unique_prompt(
    idx: int, rng: random.Random, base_body: list[int], total_len: int, url: str, served: str
) -> list[int]:
    head_txt = (
        f'预填充测点REQ-{idx:04d}-L{total_len}-SEED-{rng.randint(100000, 999999)}：'
        + ' '.join(f'特征{k}={rng.choice(COLORS)}{(idx * 31 + k) % 100}' for k in range(24))
    )
    head_toks = json.loads(http_req(
        f'{url}/tokenize',
        {'model': served, 'messages': [{'role': 'user', 'content': head_txt}], 'add_generation_prompt': False},
    ))['tokens']
    tail_txt = f'\n针对编号REQ-{idx:04d}请给出简短结论。'
    tail_toks = json.loads(http_req(
        f'{url}/tokenize',
        {'model': served, 'messages': [{'role': 'user', 'content': tail_txt}], 'add_generation_prompt': True},
    ))['tokens'][1:]
    body_need = max(0, total_len - len(head_toks) - len(tail_toks))
    return (head_toks + base_body[:body_need] + tail_toks)[:total_len]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['dsv32', 'glm51'])
    ap.add_argument('--parallel', required=True, choices=['tp8', 'dp8'])
    ap.add_argument('--host', required=True)
    ap.add_argument('--port', type=int, default=8100)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--run-root', required=True)
    ap.add_argument('--lengths', default='8192,16384,32768,65536,98304,131072')
    ap.add_argument('--batch-sizes', default='1,8,16')
    ap.add_argument('--gpu-util', type=float, default=0.94)
    ap.add_argument('--p-chunk', type=int, default=8192)
    args = ap.parse_args()

    mcfg = MODELS[args.model]
    served = mcfg['served']
    lengths = [int(x) for x in args.lengths.split(',') if x.strip()]
    batch_sizes = [int(x) for x in args.batch_sizes.split(',') if x.strip()]
    run_dir = Path(args.run_root) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    remote_log_dir = f'/tmp/prefill_base3_{args.tag}'

    log(args.tag, f'Cleaning {args.host}...')
    cleanup_host(args.host)
    ssh(args.host, f'rm -rf {remote_log_dir} && mkdir -p {remote_log_dir}')

    try:
        no_proxy = f'127.0.0.1,localhost,{args.host}'
        par_flags = (
            '--tensor-parallel-size 8'
            if args.parallel == 'tp8'
            else '--tensor-parallel-size 1 --data-parallel-size 8 --data-parallel-size-local 8 '
                 '--api-server-count 1 --enable-expert-parallel --no-async-scheduling'
        )
        cmd = (
            f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
            f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_KV_CACHE_LAYOUT VLLM_PREFIX_CACHE_RETENTION_INTERVAL '
            f'CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; '
            f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
            f'export PYTHONPATH="{BASE3_TREE}"; '
            f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
            f'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 '
            f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
            f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 '
            f'VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax '
            f'VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
            f'VLLM_HUMMING_MOE_GEMM_TYPE=auto '
            f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
            f'UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 '
            f'VLLM_HOST_IP="{args.host}"; '
            f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{mcfg["path"]}" '
            f'--served-model-name {served} --trust-remote-code {mcfg["extra_flags"]} '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len {mcfg["max_len"]} '
            f'--max-num-batched-tokens {args.p_chunk} --enable-chunked-prefill '
            f'--no-enable-prefix-caching --gpu-memory-utilization {args.gpu_util} '
            f'--max-num-seqs 128 --enforce-eager --seed 42 --no-enable-log-requests '
            f'--host 0.0.0.0 --port {args.port} --moe-backend humming {par_flags} '
            f'> {remote_log_dir}/prefill.log 2>&1 < /dev/null &); sleep 1'
        )
        log(args.tag, f'Launching Base3 Prefill-only model={args.model} parallel={args.parallel} on {args.host}:{args.port}...')
        ssh(args.host, cmd)

        url = f'http://{args.host}:{args.port}'
        wait_health(url, 2400)
        caps = ssh(
            args.host,
            f'grep -h -E "Available KV cache memory|GPU KV cache size|Model loading took" {remote_log_dir}/prefill.log | head -n 20 || true',
        ).strip().splitlines()
        log(args.tag, f'Endpoint READY! Capacities: {caps}')

        # Warmup 8 short requests so all DP8 ranks / JIT kernels are warm
        log(args.tag, 'Running 8 short warmup requests...')
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as wp:
            list(wp.map(
                lambda i: http_req(
                    f'{url}/v1/completions',
                    {'model': served, 'prompt': f'Warmup request {i}: 1+1=', 'max_tokens': 1, 'temperature': 0.0},
                    timeout=300.0,
                ),
                range(8),
            ))

        rng = random.Random(20261126)
        base_body = build_base_body(rng, max(lengths), url, served)

        results = {
            'tag': args.tag,
            'model': args.model,
            'parallel': args.parallel,
            'host': args.host,
            'p_chunk': args.p_chunk,
            'gpu_util': args.gpu_util,
            'capacities': caps,
            'measurements': {},
        }

        req_seq = 0
        for L in lengths:
            results['measurements'][f'L{L}'] = {}
            for bs in batch_sizes:
                # For bs=1, run 3 sequential repeats and take median/mean for clean single-req latency
                repeats = 3 if bs == 1 else 1
                rep_stats = []
                for rep in range(repeats):
                    prompts = []
                    for _ in range(bs):
                        prompts.append(build_unique_prompt(req_seq, rng, base_body, L, url, served))
                        req_seq += 1

                    def _one(toks: list[int]) -> tuple[float, int]:
                        t0 = time.monotonic()
                        resp = json.loads(http_req(
                            f'{url}/v1/completions',
                            {'model': served, 'prompt': toks, 'max_tokens': 1, 'temperature': 0.0, 'stream': False},
                            timeout=1800.0,
                        ))
                        dt = time.monotonic() - t0
                        ptok = int((resp.get('usage') or {}).get('prompt_tokens', len(toks)))
                        return dt, ptok

                    t_batch0 = time.monotonic()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as pool:
                        outs = list(pool.map(_one, prompts))
                    batch_wall = time.monotonic() - t_batch0
                    lats = [x[0] for x in outs]
                    tot_toks = sum(x[1] for x in outs)
                    rep_stats.append({
                        'batch_wall_s': round(batch_wall, 4),
                        'total_prompt_tokens': tot_toks,
                        'eff_prefill_tok_s': round(tot_toks / batch_wall, 1),
                        'ttft_mean_s': round(sum(lats) / len(lats), 4),
                        'ttft_p50_s': round(percentile(lats, 0.50), 4),
                        'ttft_p90_s': round(percentile(lats, 0.90), 4),
                        'ttft_max_s': round(max(lats), 4),
                    })
                if repeats == 1:
                    st = rep_stats[0]
                else:
                    walls = [r['batch_wall_s'] for r in rep_stats]
                    tpss = [r['eff_prefill_tok_s'] for r in rep_stats]
                    st = {
                        'repeats': repeats,
                        'batch_wall_s': round(sum(walls) / len(walls), 4),
                        'batch_wall_p50_s': round(percentile(walls, 0.50), 4),
                        'eff_prefill_tok_s': round(sum(tpss) / len(tpss), 1),
                        'eff_prefill_tok_s_p50': round(percentile(tpss, 0.50), 1),
                        'raw_repeats': rep_stats,
                    }
                results['measurements'][f'L{L}'][f'bs{bs}'] = st
                log(args.tag, f'  [L={L:6d} bs={bs:2d}] wall={st["batch_wall_s"]:7.3f}s eff_tok/s={st["eff_prefill_tok_s"]:9.1f}')
                (run_dir / 'summary.json').write_text(
                    json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8'
                )

        log(args.tag, f'ALL DONE! Summary -> {run_dir / "summary.json"}')
    finally:
        cleanup_host(args.host)


if __name__ == '__main__':
    main()
