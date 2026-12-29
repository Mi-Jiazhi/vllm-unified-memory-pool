#!/usr/bin/env python3
"""Gate 2 verification: bare P = PP2 x (DP4 + EP4) with humming 0.1.18 (UNIFIED_KV=0).

Verifies on two 8-GPU hosts (host_a = PP0 DP0..3 on GPUs 0..3, host_b = PP1 DP0..3 on GPUs 0..3):
  1. Startup topology: 4 DP replicas x PP2 x TP1 with EP4 (all-to-all across 4 DP ranks per PP stage).
     Uses 4 coordinated per-DP processes (dp_rank=0..3) each spanning host_a (PP0, GPU dp_rank)
     and host_b (PP1, GPU dp_rank) via external DP LB, or tests native multi-engine DP launch.
  2. Total deduplicated KV cache capacity across all 4 DP replicas (~2.8M - 3.0M tokens).
  3. Accuracy smoke: short QA + 10K long-context recall, verifying grouped_contiguous + 64 local experts.
  4. Concurrent prefill throughput: 4 x (8 x 32K) cold prefill + 4 x (64K prefix + 6K suffix) continuation.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

AGX = '/dockerdata/ukv3m/agentx_repro'
RUN_ROOT = f'{AGX}/runs4p4d/glm51_gates_20261121'
MODEL_PATH = (
    '/dockerdata/.cache/huggingface/hub/'
    'models--zai-org--GLM-5.1-FP8/snapshots/'
    'f396cf805182f4ca10fa675e1a99815b3ca384db'
)
MODEL = 'glm-5.1'
PY = '/dockerdata/ukv3m/venv_hk0118/bin/python'
TREE = f'{AGX}/trees/kc1_glm_p16_dp4:{AGX}/trees/kc1_glm_p16_p10_hk0118_ext'
SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
COLORS = ['红色', '橙色', '黄色', '绿色', '青色', '蓝色', '紫色', '黑色', '白色', '灰色']


def log(msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} [P8_p_dp4ep4] {msg}', flush=True)


def ssh(host: str, cmd: str, timeout: float = 120.0) -> str:
    res = subprocess.run(
        SSH + [f'root@{host}', cmd], capture_output=True, text=True, timeout=timeout
    )
    return res.stdout


def http_req(url: str, body: dict | None = None, timeout: float = 900.0) -> str:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url, data=data, headers={'Content-Type': 'application/json'},
        method='POST' if body is not None else 'GET',
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def wait_health(url: str, timeout_s: float = 1800.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            http_req(f'{url}/health', timeout=5.0)
            return
        except Exception:
            time.sleep(5)
    raise TimeoutError(f'Timed out waiting for {url}/health')


def cleanup(host_a: str, host_b: str) -> None:
    cmd = '/tmp/killvllm.sh >/dev/null 2>&1 || true; rm -f /dev/shm/ukv_* 2>/dev/null || true'
    for h in (host_a, host_b):
        ssh(h, cmd, timeout=90)
    time.sleep(4)


def launch_dp4_pp2_per_rank(
    host_a: str, host_b: str, run_dir: str, use_mtp: bool = True
) -> list[str]:
    """Launch 4 coordinated DP replicas (dp_rank=0..3), each spanning host_a (PP0) + host_b (PP1).

    Each dp_rank r uses:
      - host_a: GPU r (--device-ids r), node-rank 0, API port 8100 + r, master-port 29510 + r
      - host_b: GPU r (--device-ids r), node-rank 1, --headless, master-port 29510 + r
      - Shared DP address host_a, dp-rpc-port 29550, dp-size 4, dp-size-local 1, dp-rank r,
        --data-parallel-external-lb --enable-expert-parallel.
    """
    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_KV_CACHE_LAYOUT VLLM_PREFIX_CACHE_RETENTION_INTERVAL; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{TREE}"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 '
        f'VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 '
        f'UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 '
        f'VLLM_PP_LAYER_PARTITION=41,37 VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS=4 '
        f'VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 '
        f'VLLM_DP_MASTER_IP="{host_a}" VLLM_DP_MASTER_PORT=29560; '
    )
    spec_cfg = '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}'

    for h in (host_a, host_b):
        ssh(h, f'mkdir -p {run_dir}')

    urls = []
    for r in range(4):
        port = 8100 + r
        mport = 29510  # All 8 workers across 4 DP x 2 PP MUST share one master_port for torch.distributed world_size=8!
        urls.append(f'http://{host_a}:{port}')
        for node_rank, h in ((0, host_a), (1, host_b)):
            global_node_rank = r * 2 + node_rank
            node_flags = f'--port {port}' if node_rank == 0 else '--headless'
            # Prefill-only P does not need MTP decode spec verification (avoid MTP draft bug on DP+PP);
            # wait: check --speculative-config: in P/D UKV, P DOES run MTP head only if D uses MTP so MTP layer KV cache is populated!
            # We test both: first check if --no-spec or fixing MTP DP+PP is needed. Here pass --no-spec for bare P capacity/prefill throughput or test MTP separately.
            spec_flag = f"--speculative-config '{spec_cfg}' " if use_mtp else ''
            cmd = (
                f'{common_env} export VLLM_HOST_IP="{h}"; '
                f'(setsid nohup {PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
                f'--served-model-name {MODEL} --trust-remote-code --reasoning-parser glm45 '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len 202752 '
                f'--max-num-batched-tokens 8192 --enable-chunked-prefill '
                f'--enable-prefix-caching --gpu-memory-utilization 0.90 --max-num-seqs 128 '
                f'--enforce-eager --no-async-scheduling --seed 42 --no-enable-log-requests '
                f'--host 0.0.0.0 {node_flags} '
                f'--pipeline-parallel-size 2 --tensor-parallel-size 1 '
                f'--data-parallel-size 4 --data-parallel-size-local 1 '
                f'--data-parallel-rank {r} '
                f'--data-parallel-address {host_a} --data-parallel-rpc-port 29550 '
                f'--enable-expert-parallel --moe-backend humming '
                f'--distributed-executor-backend mp '
                f'--nnodes 8 --node-rank {global_node_rank} '
                f'--master-addr {host_a} --master-port {mport} '
                f'--device-ids {r} '
                f'{spec_flag}'
                f'> {run_dir}/dp{r}_pp{node_rank}.log 2>&1 < /dev/null &)'
            )
            ssh(h, cmd)
            log(f'Launched dp{r}_pp{node_rank} on {h} (GPU {r}, nnodes=8, node_rank={global_node_rank}, mport={mport})')
    return urls


def parse_startup_logs(host_a: str, host_b: str, run_dir: str) -> dict:
    info: dict = {'replicas': {}, 'total_kv_tokens': 0, 'total_kv_gib': 0.0}
    for r in range(4):
        txt_a = ssh(host_a, f'cat {run_dir}/dp{r}_pp0.log 2>/dev/null || true')
        txt_b = ssh(host_b, f'cat {run_dir}/dp{r}_pp1.log 2>/dev/null || true')
        txt = txt_a + '\n' + txt_b
        kv_mem = re.findall(r'Available KV cache memory:\s*([0-9.]+)\s*GiB', txt)
        kv_tok = re.findall(r'GPU KV cache size:\s*([0-9,]+)\s*tokens', txt)
        gemm = re.findall(r'Using\s+(\S+)\s+gemm\s+for\s+humming\s+moe', txt, re.I)
        n_exp = re.findall(r'num_local_experts[=:\s]+(\d+)', txt)
        sms = re.findall(r'Humming MoE grids use[^\n]+', txt)
        toks = int(kv_tok[-1].replace(',', '')) if kv_tok else 0
        mem = float(kv_mem[-1]) if kv_mem else 0.0
        info['replicas'][f'dp{r}'] = {
            'kv_mem_gib': mem,
            'kv_tokens': toks,
            'humming_gemm': gemm[-1] if gemm else '',
            'num_local_experts': n_exp[-1] if n_exp else '',
            'humming_sms': sms[-1] if sms else '',
        }
        info['total_kv_tokens'] += toks
        info['total_kv_gib'] = round(info['total_kv_gib'] + mem, 2)
    return info


def run_accuracy_smoke(urls: list[str]) -> dict:
    res: dict = {'short_qa': {}, 'recall_10k': {}}
    for r, u in enumerate(urls):
        out = json.loads(http_req(
            f'{u}/v1/chat/completions',
            {
                'model': MODEL,
                'messages': [{'role': 'user', 'content': 'What is 17 * 23? Answer with just the number.'}],
                'max_tokens': 128,
                'temperature': 0.0,
            },
            timeout=300.0,
        ))
        msg = out['choices'][0]['message']
        content = (msg.get('content') or '') + ' ' + (msg.get('reasoning_content') or msg.get('reasoning') or '')
        res['short_qa'][f'dp{r}'] = {'ok': '391' in content, 'text': (msg.get('content') or '')[:200]}

    # 10K needle recall across all 4 DP replicas in parallel
    def _recall(r: int) -> tuple[str, dict]:
        u = urls[r]
        needle = f'SECRET-CODE-DP{r}-{7391 + r * 111}'
        filler = '\n'.join(
            f'Record {i}: value is {(i * 19) % 100}, color is {COLORS[i % len(COLORS)]}.'
            for i in range(420)
        )
        prompt = (
            f'{filler}\nIMPORTANT KEY: {needle}\n{filler}\n'
            f'What is the IMPORTANT KEY mentioned above? Reply with ONLY the exact key string.'
        )
        out = json.loads(http_req(
            f'{u}/v1/chat/completions',
            {
                'model': MODEL,
                'messages': [{'role': 'user', 'content': prompt}],
                'max_tokens': 256,
                'temperature': 0.0,
            },
            timeout=600.0,
        ))
        msg = out['choices'][0]['message']
        content = (msg.get('content') or '')
        all_txt = content + ' ' + (msg.get('reasoning_content') or msg.get('reasoning') or '')
        return f'dp{r}', {
            'ok': needle in all_txt,
            'needle': needle,
            'prompt_tokens': out.get('usage', {}).get('prompt_tokens', 0),
            'content': content[:200],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for k, v in pool.map(_recall, range(4)):
            res['recall_10k'][k] = v
    return res


def run_prefill_bench(urls: list[str]) -> dict:
    rng = random.Random(123)
    base_lines = [
        f'预填充吞吐测试背景条目{i}：颜色={rng.choice(COLORS)}，特征值={(i * 29) % 101}。'
        for i in range(6000)
    ]
    base_toks = json.loads(http_req(
        f'{urls[0]}/tokenize',
        {'model': MODEL, 'messages': [{'role': 'user', 'content': '\n'.join(base_lines)}], 'add_generation_prompt': False},
    ))['tokens']
    while len(base_toks) < 72000:
        base_toks = base_toks + base_toks[4:]

    def _make_toks(seed_tag: str, length: int) -> list[int]:
        hd = json.loads(http_req(
            f'{urls[0]}/tokenize',
            {'model': MODEL, 'messages': [{'role': 'user', 'content': f'UNIQUE-{seed_tag}-{rng.randint(1, 9999999)} ' * 8}], 'add_generation_prompt': False},
        ))['tokens']
        return (hd + base_toks)[:length]

    # Test A: 4 replicas x 8 x 32K cold prefill (1,048,576 total tokens)
    cold_prompts = [[_make_toks(f'cold-r{r}-i{i}', 32768) for i in range(8)] for r in range(4)]
    log('Running Bench A: 4 replicas x (8 x 32K) cold prefill...')
    t0 = time.monotonic()

    def _run_cold_replica(r: int) -> int:
        tot = 0
        for toks in cold_prompts[r]:
            out = json.loads(http_req(
                f'{urls[r]}/v1/completions',
                {'model': MODEL, 'prompt': toks, 'max_tokens': 1, 'temperature': 0.0},
                timeout=900.0,
            ))
            tot += out.get('usage', {}).get('prompt_tokens', len(toks))
        return tot

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        cold_toks = sum(pool.map(_run_cold_replica, range(4)))
    cold_dt = time.monotonic() - t0
    cold_tps = cold_toks / cold_dt
    log(f'Bench A done: {cold_toks} tokens in {cold_dt:.2f}s -> {cold_tps:.1f} tok/s')

    # Test B: 4 replicas x (64K prefix warmup -> 4 x 6K continuation suffixes)
    log('Running Bench B: 4 replicas x (64K prefix + 4 x 6K continuation)...')
    prefixes = [_make_toks(f'pfx-r{r}', 65536) for r in range(4)]

    def _warm_pfx(r: int) -> None:
        http_req(
            f'{urls[r]}/v1/completions',
            {'model': MODEL, 'prompt': prefixes[r], 'max_tokens': 1, 'temperature': 0.0},
            timeout=900.0,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_warm_pfx, range(4)))

    suffixes = [[_make_toks(f'sfx-r{r}-j{j}', 6144) for j in range(4)] for r in range(4)]
    t1 = time.monotonic()

    def _run_cont_replica(r: int) -> int:
        new_tot = 0
        for sfx in suffixes[r]:
            http_req(
                f'{urls[r]}/v1/completions',
                {'model': MODEL, 'prompt': prefixes[r] + sfx, 'max_tokens': 1, 'temperature': 0.0},
                timeout=900.0,
            )
            new_tot += len(sfx)
        return new_tot

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        cont_new_toks = sum(pool.map(_run_cont_replica, range(4)))
    cont_dt = time.monotonic() - t1
    cont_tps = cont_new_toks / cont_dt
    log(f'Bench B done: {cont_new_toks} new suffix tokens (with 64K cached prefix) in {cont_dt:.2f}s -> {cont_tps:.1f} tok/s')

    return {
        'cold_4x8x32k': {
            'total_tokens': cold_toks,
            'elapsed_s': round(cold_dt, 2),
            'prefill_tok_s': round(cold_tps, 1),
        },
        'cont_4x_64k_plus_4x6k': {
            'new_tokens': cont_new_toks,
            'elapsed_s': round(cont_dt, 2),
            'new_tok_s': round(cont_tps, 1),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--host-a', default='28.12.129.189')
    ap.add_argument('--host-b', default='28.12.24.101')
    ap.add_argument('--tag', default='P8_p_dp4ep4')
    ap.add_argument('--no-mtp', action='store_true')
    args = ap.parse_args()

    run_dir = Path(RUN_ROOT) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    log(f'Cleaning {args.host_a} and {args.host_b}...')
    cleanup(args.host_a, args.host_b)

    try:
        urls = launch_dp4_pp2_per_rank(args.host_a, args.host_b, str(run_dir), use_mtp=not args.no_mtp)
        log(f'Waiting for all 4 DP replicas to become healthy: {urls}')
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(wait_health, urls))
        log('All 4 DP replicas are HEALTHY!')

        startup = parse_startup_logs(args.host_a, args.host_b, str(run_dir))
        log(f'Startup summary: {json.dumps(startup, ensure_ascii=False)}')

        smoke = run_accuracy_smoke(urls)
        log(f'Accuracy smoke: {json.dumps(smoke, ensure_ascii=False)}')

        bench = run_prefill_bench(urls)
        log(f'Prefill bench: {json.dumps(bench, ensure_ascii=False)}')

        summary = {
            'tag': args.tag,
            'host_a': args.host_a,
            'host_b': args.host_b,
            'startup': startup,
            'smoke': smoke,
            'prefill_bench': bench,
        }
        (run_dir / 'summary.json').write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8'
        )
        log(f'ALL DONE! Written {run_dir / "summary.json"}')
    finally:
        cleanup(args.host_a, args.host_b)


if __name__ == '__main__':
    main()
