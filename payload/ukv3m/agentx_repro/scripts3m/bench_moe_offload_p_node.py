#!/usr/bin/env python3
"""Single-node (8x H20-3e) P-only MoE Offloading Benchmark for GLM-5.1-FP8.

Topology on 1 single 8-GPU node:
  PP2 x (DP attention 4 + EP4), VLLM_PP_LAYER_PARTITION=40,38
  - PP0 (layers 0..39):  GPUs 0,1,2,3 (DP0..3, ports 8100..8103, NUMA 0)
  - PP1 (layers 40..77): GPUs 4,5,6,7 (DP0..3, headless,      NUMA 1)

Modes supported:
  - baseline:  no offloading, chunk 8192
  - prefetch:  --offload-backend prefetch --offload-group-size G --offload-num-in-group K
               --offload-prefetch-step S --offload-params w13_weight w2_weight
  - uva:       --offload-backend uva --cpu-offload-gb GB --cpu-offload-params w13_weight w2_weight

Fixed-input benchmark:
  - Prefix caching disabled (--no-enable-prefix-caching) so every repeated run with
    the identical fixed token sequence computes 100% of prompt tokens deterministically.
  - Warmup: bs=4 x 8192 tokens + correctness QA check ("Compute 19 * 27" -> "513").
  - Fixed prompt tests (exact integer multiples of chunk 8192):
      1. L=16384 (2 chunks), bs=4 (1 req/DP), 2 repeats
      2. L=73728 (9 chunks = 72Ki tokens), bs=4 (1 req/DP), 2 repeats
      3. L=73728 (9 chunks = 72Ki tokens), bs=8 (2 reqs/DP, saturates PP2), 2 repeats
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

AGX = '/dockerdata/ukv3m/agentx_repro'
VLLM_PY = '/dockerdata/ukv3m/venv_hk0118/bin/python'
TREE = f'{AGX}/trees/kc1_glm_p16_dp4:{AGX}/trees/kc1_glm_p16_dp4_ext'
MODEL_PATH = (
    '/dockerdata/.cache/huggingface/hub/'
    'models--zai-org--GLM-5.1-FP8/snapshots/'
    'f396cf805182f4ca10fa675e1a99815b3ca384db'
)
SERVED_MODEL = 'glm-5.1'
RUN_ROOT = f'{AGX}/runs4p4d/glm51_moe_offload_p_node_20261124'

SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR',
    '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def log(tag: str, msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} [{tag}] {msg}', flush=True)


def ssh(host: str, cmd: str, timeout: float = 180.0) -> str:
    res = subprocess.run(
        SSH + [f'root@{host}', cmd], capture_output=True, text=True, timeout=timeout
    )
    return res.stdout


def http_req(
    url: str,
    body: dict | None = None,
    timeout: float = 1800.0,
) -> str:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={'Content-Type': 'application/json'} if data is not None else {},
        method='POST' if body is not None else 'GET',
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def healthy(url: str, timeout: float = 3.0) -> bool:
    try:
        with OPENER.open(f'{url}/health', timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def cleanup_host(host: str) -> None:
    cmd = (
        '/tmp/killvllm.sh >/dev/null 2>&1 || true; '
        'ps -eo pid=,args= | awk -v me=$$ '
        "'{pid=$1; $1=\"\"; a=$0; "
        'if (pid != me && (a ~ /vllm\\.entrypoints|VLLM::|EngineCore|APIServer/)) print pid}\' '
        '| xargs -r kill -9 2>/dev/null || true; '
        'sleep 2'
    )
    ssh(host, cmd, timeout=90)


def parse_metrics(url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        text = http_req(f'{url}/metrics', None, timeout=10.0)
        for line in text.splitlines():
            if line.startswith('#') or not line.strip():
                continue
            for key in (
                'vllm:num_requests_running',
                'vllm:num_requests_waiting',
                'vllm:prompt_tokens_total',
                'vllm:kv_cache_usage_perc',
            ):
                if line.startswith(key):
                    parts = line.rsplit(' ', 1)
                    if len(parts) == 2:
                        try:
                            out[key] = float(parts[1])
                        except ValueError:
                            pass
    except Exception:
        pass
    return out


def drain_endpoints(urls: list[str]) -> None:
    for _ in range(120):
        busy = 0
        for u in urls:
            m = parse_metrics(u)
            busy += int(round(m.get('vllm:num_requests_running', 0.0)))
            busy += int(round(m.get('vllm:num_requests_waiting', 0.0)))
        if busy == 0:
            return
        time.sleep(0.5)


def build_fixed_prompt_tokens(length: int, sample_url: str) -> list[int]:
    """Build a deterministic fixed prompt of exact token length using the server's /tokenize."""
    # Rich natural-language corpus repeated deterministically so token distribution
    # & MoE expert routing mirror real prefill workloads (not degenerate repeated 1-token).
    paragraphs = [
        (
            "In distributed large language model inference systems, prefill and decode "
            "exhibit fundamentally distinct arithmetic intensity profiles. Prefill processes "
            "thousands of input tokens simultaneously, making linear projections and Mixture-of-Experts "
            "feed-forward blocks compute-bound on modern Hopper tensor cores, whereas attention "
            "over long contexts scales quadratically or sub-quadratically with sparse indexing. "
        ),
        (
            "Pipeline parallelism partitions transformer layers across stages to reduce per-device "
            "weight memory, while data-parallel attention paired with expert parallelism distributes "
            "routed experts across ranks via all-to-all or all-gather/reduce-scatter collectives. "
            "When high-bandwidth memory is constrained by massive MoE parameter footprints, "
            "offloading a fraction of expert weights to host DRAM over PCIe Gen5 creates a direct "
            "trade-off between reclaimed KV-cache capacity and PCIe transfer overhead. "
        ),
        (
            "Asynchronous double-buffered prefetching attempts to hide host-to-device DMA latency "
            "behind the execution of resident layers on the compute stream, using static GPU "
            "staging buffers and CUDA event synchronization. By contrast, Unified Virtual Addressing "
            "maps pinned host memory directly into the GPU virtual address space for zero-copy "
            "fine-grained reads, eliminating staging buffers at the cost of kernel-stall sensitivity "
            "to PCIe bandwidth and latency during expert GEMM execution. "
        ),
        (
            "Empirical characterization across varying offload budgets from 10 GB to 30 GB per GPU "
            "reveals the exact crossover where transfer time exceeds resident-layer compute time, "
            "as well as NUMA locality effects on dual-socket servers where PCIe host bridges "
            "connect four accelerators per socket to local DDR5 memory channels. "
        ),
    ]
    rng = random.Random(20261124)
    chunks = []
    for i in range(400):
        p = paragraphs[i % len(paragraphs)]
        chunks.append(f"[Section {i:04d}, seed={rng.randint(10000, 99999)}] {p}\n")
    base_text = ''.join(chunks)
    resp = json.loads(http_req(
        f'{sample_url}/tokenize',
        {'model': SERVED_MODEL, 'prompt': base_text},
        timeout=120.0,
    ))
    toks: list[int] = list(resp['tokens'])
    assert len(toks) > 1024, f'Unexpectedly short tokenized base: {len(toks)}'
    out: list[int] = []
    while len(out) < length:
        out.extend(toks)
    return out[:length]


def one_prefill_req(url: str, tokens: list[int]) -> tuple[float, int, str | None]:
    body = {
        'model': SERVED_MODEL,
        'prompt': tokens,
        'max_tokens': 1,
        'temperature': 0.0,
        'ignore_eos': True,
        'stream': False,
    }
    t0 = time.monotonic()
    try:
        resp = json.loads(http_req(f'{url}/v1/completions', body, timeout=1800.0))
        dt = time.monotonic() - t0
        if 'choices' not in resp or not resp['choices']:
            return dt, 0, f'no choices: {str(resp)[:200]}'
        ptoks = int(resp.get('usage', {}).get('prompt_tokens', len(tokens)))
        return dt, ptoks, None
    except Exception as e:
        return time.monotonic() - t0, 0, f'{type(e).__name__}: {e}'


def run_batch(urls: list[str], tokens: list[int], bs: int) -> dict:
    lats: list[float] = [0.0] * bs
    ptoks: list[int] = [0] * bs
    errors: list[str] = []

    def worker(i: int) -> None:
        u = urls[i % len(urls)]
        dt, pt, err = one_prefill_req(u, tokens)
        lats[i] = dt
        ptoks[i] = pt
        if err is not None:
            errors.append(f'req{i}: {err}')

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as pool:
        futs = [pool.submit(worker, i) for i in range(bs)]
        for f in futs:
            f.result()
    wall_s = time.monotonic() - t0
    total_prompt_tokens = sum(ptoks) if sum(ptoks) > 0 else bs * len(tokens)
    eff_tps = total_prompt_tokens / max(1e-6, wall_s)
    ok_lats = sorted(x for x in lats if x > 0)
    return {
        'bs': bs,
        'prompt_len': len(tokens),
        'total_prompt_tokens': total_prompt_tokens,
        'batch_wall_s': round(wall_s, 4),
        'ttft_mean_s': round(sum(ok_lats) / max(1, len(ok_lats)), 4),
        'ttft_min_s': round(ok_lats[0], 4) if ok_lats else 0.0,
        'ttft_max_s': round(ok_lats[-1], 4) if ok_lats else 0.0,
        'eff_prefill_tok_s': round(eff_tps, 1),
        'ms_per_chunk_8192': round(
            wall_s * 1000.0 / (total_prompt_tokens / (4.0 * 8192.0)), 2
        ),
        'errors': errors,
    }


def extract_log_stats(log_text: str) -> dict:
    stats: dict = {}
    m = re.search(r'Model loading took ([0-9.]+) GiB memory and ([0-9.]+) seconds', log_text)
    if m:
        stats['model_load_gib'] = float(m.group(1))
        stats['model_load_s'] = float(m.group(2))
    m = re.search(r'Available KV cache memory: ([0-9.]+) GiB', log_text)
    if m:
        stats['avail_kv_gib'] = float(m.group(1))
    m = re.search(r'GPU KV cache size: ([0-9,]+) tokens', log_text)
    if m:
        stats['kv_cache_tokens'] = int(m.group(1).replace(',', ''))
    m = re.search(
        r'\[PrefetchOffloader\] Initialized (\d+) modules\. '
        r'Total GPU memory saved: ([0-9.]+) GB, '
        r'Static buffer pool: ([0-9.]+) GB',
        log_text,
    )
    if m:
        stats['prefetch_offloaded_layers'] = int(m.group(1))
        stats['prefetch_gross_saved_gb'] = float(m.group(2))
        stats['prefetch_buffer_pool_gb'] = float(m.group(3))
        stats['prefetch_net_saved_gb'] = round(float(m.group(2)) - float(m.group(3)), 4)
    m = re.search(r'Total CPU offloaded parameters: ([0-9.]+) GiB', log_text)
    if m:
        stats['uva_offloaded_gib'] = float(m.group(1))
        stats['uva_offloaded_gb'] = round(float(m.group(1)) * (1024**3) / 1e9, 4)
    return stats


def launch_p_node(
    host: str,
    remote_log_dir: str,
    p_chunk: int,
    p_util: float,
    pp_partition: str,
    offload_flags: str,
    use_numactl: bool,
    tag: str,
) -> list[str]:
    no_proxy = f'127.0.0.1,localhost,{host}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_KV_CACHE_LAYOUT '
        f'VLLM_PREFIX_CACHE_RETENTION_INTERVAL CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{TREE}"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        f'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 '
        f'VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 '
        f'VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 '
        f'VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS=0 '
        f'VLLM_PP_LAYER_PARTITION={pp_partition} VLLM_PP_EXTRA_INFLIGHT_BATCHES=0 '
        f'VLLM_PP_ASYNC_METADATA=1 VLLM_DP_PP_SYNC_BATCH_QUEUE=1 '
        f'VLLM_PP_MAX_PENDING_SENDS=2 '
        f'VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
        f'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 '
        f'UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 '
        f'SPARSE_ATTN_INDEXER_DECODE_GRAPH=0 '
        f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False '
        f'VLLM_HOST_IP="{host}" '
        f'VLLM_DP_MASTER_IP="{host}" VLLM_DP_MASTER_PORT=29560; '
    )
    ssh(host, f'mkdir -p {remote_log_dir}')
    p_urls = []
    for r in range(4):
        port = 8100 + r
        p_urls.append(f'http://{host}:{port}')
        for pp_rank in (0, 1):
            dev_id = r if pp_rank == 0 else (r + 4)
            numa_node = 0 if pp_rank == 0 else 1
            global_node_rank = r * 2 + pp_rank
            node_flags = f'--port {port}' if pp_rank == 0 else '--headless'
            numa_prefix = (
                f'numactl --cpunodebind={numa_node} --membind={numa_node} '
                if use_numactl
                else ''
            )
            cmd = (
                f'{common_env}'
                f'(setsid nohup {numa_prefix}{VLLM_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
                f'--served-model-name {SERVED_MODEL} --trust-remote-code --reasoning-parser glm45 '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len 202752 '
                f'--max-num-batched-tokens {p_chunk} --enable-chunked-prefill '
                f'--no-enable-prefix-caching --gpu-memory-utilization {p_util} --max-num-seqs 128 '
                f'--enforce-eager --no-async-scheduling --seed 42 --no-enable-log-requests '
                f'--host 0.0.0.0 {node_flags} '
                f'--pipeline-parallel-size 2 --tensor-parallel-size 1 '
                f'--data-parallel-size 4 --data-parallel-size-local 1 '
                f'--data-parallel-rank {r} '
                f'--data-parallel-address {host} --data-parallel-rpc-port 29550 '
                f'--enable-expert-parallel --moe-backend humming '
                f'--distributed-executor-backend mp '
                f'--nnodes 8 --node-rank {global_node_rank} '
                f'--master-addr {host} --master-port 29510 '
                f'--device-ids {dev_id} '
                f'{offload_flags} '
                f'> {remote_log_dir}/prefill_dp{r}_pp{pp_rank}.log 2>&1 < /dev/null &)'
            )
            ssh(host, cmd)
        time.sleep(0.5)
    log(tag, f'Launched 1-node 8-GPU P (PP2x(DP4+EP4)) on {host} | offload={offload_flags or "NONE"}')
    return p_urls


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--mode', required=True, choices=['baseline', 'prefetch', 'uva'])
    ap.add_argument('--p-chunk', type=int, default=8192)
    ap.add_argument('--p-util', type=float, default=0.88)
    ap.add_argument('--pp-partition', default='40,38')
    ap.add_argument('--offload-group-size', type=int, default=0)
    ap.add_argument('--offload-num-in-group', type=int, default=1)
    ap.add_argument('--offload-prefetch-step', type=int, default=1)
    ap.add_argument('--cpu-offload-gb', type=float, default=0.0)
    ap.add_argument('--offload-params', default='w13_weight,w2_weight')
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--no-numactl', action='store_true')
    ap.add_argument('--skip-cleanup', action='store_true')
    ap.add_argument('--run-root', default=RUN_ROOT)
    args = ap.parse_args()

    params_list = [p.strip() for p in args.offload_params.split(',') if p.strip()]
    params_str = ' '.join(params_list)
    if args.mode == 'baseline':
        offload_flags = ''
    elif args.mode == 'prefetch':
        assert args.offload_group_size > 0
        offload_flags = (
            f'--offload-backend prefetch '
            f'--offload-group-size {args.offload_group_size} '
            f'--offload-num-in-group {args.offload_num_in_group} '
            f'--offload-prefetch-step {args.offload_prefetch_step} '
            f'--offload-params {params_str}'
        )
    else:
        assert args.cpu_offload_gb > 0
        offload_flags = (
            f'--offload-backend uva '
            f'--cpu-offload-gb {args.cpu_offload_gb} '
            f'--cpu-offload-params {params_str}'
        )

    run_dir = Path(args.run_root) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    remote_log_dir = f'/tmp/moe_offload_bench_{args.tag}/logs'

    summary: dict = {
        'tag': args.tag,
        'host': args.host,
        'mode': args.mode,
        'p_chunk': args.p_chunk,
        'p_util': args.p_util,
        'pp_partition': args.pp_partition,
        'use_numactl': not args.no_numactl,
        'offload_flags': offload_flags,
        'offload_group_size': args.offload_group_size,
        'offload_num_in_group': args.offload_num_in_group,
        'offload_prefetch_step': args.offload_prefetch_step,
        'cpu_offload_gb': args.cpu_offload_gb,
        'status': 'starting',
        'tests': {},
    }

    def save() -> None:
        (run_dir / 'summary.json').write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8'
        )

    save()
    try:
        log(args.tag, f'Cleaning {args.host}...')
        cleanup_host(args.host)
        ssh(args.host, f'rm -rf /tmp/moe_offload_bench_{args.tag} && mkdir -p {remote_log_dir}')

        t_start = time.monotonic()
        p_urls = launch_p_node(
            host=args.host,
            remote_log_dir=remote_log_dir,
            p_chunk=args.p_chunk,
            p_util=args.p_util,
            pp_partition=args.pp_partition,
            offload_flags=offload_flags,
            use_numactl=not args.no_numactl,
            tag=args.tag,
        )

        # Wait for all 4 DP endpoints to become healthy
        deadline = time.monotonic() + 900.0
        while True:
            up = [healthy(u) for u in p_urls]
            if all(up):
                break
            # Check if any process crashed early
            ps_cnt = ssh(args.host, 'pgrep -fc "vllm.entrypoints.cli.main" || true').strip()
            if ps_cnt == '0' and time.monotonic() - t_start > 20.0:
                raise RuntimeError('All vLLM processes exited before becoming healthy!')
            if time.monotonic() > deadline:
                raise TimeoutError(f'Endpoints did not become healthy: up={up}')
            log(args.tag, f'  health: {sum(up)}/4 up ({time.monotonic() - t_start:.0f}s)')
            time.sleep(10)

        summary['startup_s'] = round(time.monotonic() - t_start, 2)
        log(args.tag, f'All 4 DP endpoints HEALTHY in {summary["startup_s"]}s!')

        # Capture startup memory & offload stats from logs
        pp0_log = ssh(args.host, f'cat {remote_log_dir}/prefill_dp0_pp0.log', timeout=60)
        pp1_log = ssh(args.host, f'cat {remote_log_dir}/prefill_dp0_pp1.log', timeout=60)
        summary['pp0_stats'] = extract_log_stats(pp0_log)
        summary['pp1_stats'] = extract_log_stats(pp1_log)
        gpu_mem = ssh(
            args.host,
            'nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits',
        ).strip()
        summary['gpu_mem_mib'] = gpu_mem.splitlines()
        log(args.tag, f'PP0 stats: {summary["pp0_stats"]}')
        log(args.tag, f'PP1 stats: {summary["pp1_stats"]}')
        save()

        # 1. Accuracy sanity check on DP0
        log(args.tag, 'Running accuracy sanity check (19 * 27 = 513)...')
        qa_resp = json.loads(http_req(
            f'{p_urls[0]}/v1/chat/completions',
            {
                'model': SERVED_MODEL,
                'messages': [{'role': 'user', 'content': 'Compute 19 * 27. Reply with just the number.'}],
                'max_tokens': 256,
                'temperature': 0.0,
            },
            timeout=600.0,
        ))
        msg = qa_resp['choices'][0]['message']
        txt = (msg.get('content') or '') + (msg.get('reasoning') or '') + (msg.get('reasoning_content') or '')
        qa_ok = '513' in txt
        summary['qa_ok'] = qa_ok
        summary['qa_snippet'] = txt[:200]
        log(args.tag, f'QA check ok={qa_ok}: {txt[:100]!r}')
        if not qa_ok:
            raise RuntimeError(f'Accuracy check failed: {txt[:200]!r}')
        drain_endpoints(p_urls)

        # 2. Build deterministic fixed prompts (exact multiples of chunk 8192)
        tok_8k = build_fixed_prompt_tokens(8192, p_urls[0])
        tok_16k = build_fixed_prompt_tokens(16384, p_urls[0])
        tok_72k = build_fixed_prompt_tokens(73728, p_urls[0])

        # 3. Kernel/JIT warmup (bs=4 x 8192)
        log(args.tag, 'Warmup: bs=4 x 8192...')
        w_st = run_batch(p_urls, tok_8k, bs=4)
        summary['warmup_8k_bs4'] = w_st
        log(args.tag, f'  warmup: {w_st}')
        if w_st['errors']:
            raise RuntimeError(f'Warmup errors: {w_st["errors"]}')
        drain_endpoints(p_urls)
        save()

        # 4. Formal fixed-input tests
        test_specs = [
            ('fixed_8k_bs4', tok_8k, 4),
            ('fixed_16k_bs4', tok_16k, 4),
            ('fixed_72k_bs4', tok_72k, 4),
            ('fixed_72k_bs8', tok_72k, 8),
        ]
        for name, toks, bs in test_specs:
            runs = []
            for rep in range(args.repeats):
                log(args.tag, f'[{name}] rep {rep + 1}/{args.repeats} (L={len(toks)}, bs={bs})...')
                st = run_batch(p_urls, toks, bs=bs)
                runs.append(st)
                log(args.tag, f'  [{name} rep {rep + 1}] {st}')
                drain_endpoints(p_urls)
                if st['errors']:
                    raise RuntimeError(f'{name} errors: {st["errors"]}')
            avg_wall = sum(r['batch_wall_s'] for r in runs) / len(runs)
            avg_tps = sum(r['eff_prefill_tok_s'] for r in runs) / len(runs)
            avg_ms_chunk = sum(r['ms_per_chunk_8192'] for r in runs) / len(runs)
            summary['tests'][name] = {
                'prompt_len': len(toks),
                'bs': bs,
                'avg_batch_wall_s': round(avg_wall, 4),
                'avg_eff_prefill_tok_s': round(avg_tps, 1),
                'avg_ms_per_chunk_8192': round(avg_ms_chunk, 2),
                'runs': runs,
            }
            save()

        summary['status'] = 'completed'
        log(args.tag, '=== COMPLETED SUCCESSFULLY ===')
    except BaseException as exc:
        summary['status'] = 'failed'
        summary['error'] = f'{type(exc).__name__}: {exc}'
        log(args.tag, f'FAILED: {summary["error"]}')
    finally:
        # Pull logs for inspection
        try:
            local_logs = run_dir / 'logs'
            local_logs.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    'scp', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
                    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR',
                    '-P', '36022',
                    f'root@{args.host}:{remote_log_dir}/prefill_dp0_pp0.log',
                    f'root@{args.host}:{remote_log_dir}/prefill_dp0_pp1.log',
                    str(local_logs) + '/',
                ],
                capture_output=True, timeout=60,
            )
        except Exception:
            pass
        if not args.skip_cleanup:
            cleanup_host(args.host)
        save()


if __name__ == '__main__':
    main()
