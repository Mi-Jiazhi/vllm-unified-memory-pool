#!/usr/bin/env python3
"""Unified 4-arm GLM-5.1-FP8 (78L, No-MTP) Fixed-BS Decode Benchmark on HiSparse Tree.

All 4 arms run from the unified `hisparse_pp_pull_tp_idx` tree (with TP-sharded
DSA Indexer + Hopper NVLS P2P AllGather migrated from `wt-ukv-glm51-dp4`):
  1. baseline_tp8:     P=PP1xTP8       -> D=PP1xTP8       (nostore, u=0.93, TP-Split Indexer ON)
  2. baseline_dp8_ep8: P=PP1x(DP8+EP8) -> D=PP1x(DP8+EP8) (nostore, u=0.93)
  3. hisparse_tp8:     P=PP2xTP4 BLHNC -> D=PP1xTP8       (HiSparse 256G, u=0.93, TP-Split Indexer ON)
  4. hisparse_dp8_ep8: P=PP1x(DP8+EP8) -> D=PP1x(DP8+EP8) (HiSparse 64G/rank=512G, u=0.93)

Workload matches REPORT_dp_decode_curve_round1_20261126.md:
  - 72,000-token unique cold prompts, No-MTP, humming 0.1.18, fp8_ds_mla
  - D --watermark 0.05, ignore_eos=True, temperature=0.6
  - 5s stabilize + 20s clean measurement window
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

AGX = '/dockerdata/ukv3m/agentx_repro'
SCRIPTS12N = f'{AGX}/scripts12n'
HS_PY = '/dockerdata/.vllm_hisparse/bin/python'
HS_TREE = f'{AGX}/trees/hisparse_pp_pull_tp_idx:{AGX}/trees/hisparse_pp_pull_tp_idx_ext'
HSRT = '/dockerdata/hisparse_run'
MODEL_PATH = (
    '/dockerdata/.cache/huggingface/hub/'
    'models--zai-org--GLM-5.1-FP8/snapshots/'
    'f396cf805182f4ca10fa675e1a99815b3ca384db'
)
SERVED = 'glm-5.1'
MAX_LEN = 202752

SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR',
    '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
COLORS = ['红色', '橙色', '黄色', '绿色', '青色', '蓝色', '紫色', '黑色', '白色', '灰色']
DEVS_8NIC = (
    'mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,'
    'mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8'
)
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
    return res.stdout


def http_req(
    url: str,
    body: dict | None = None,
    headers: dict | None = None,
    timeout: float = 900.0,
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


def cleanup_hosts(host_a: str, host_b: str) -> None:
    cmd = (
        '/tmp/killvllm.sh >/dev/null 2>&1 || true; '
        'ps -eo pid=,args= | awk -v me=$$ -v ha="' + host_a + '" -v hb="' + host_b + '" '
        '\'{pid=$1; $1=""; a=$0; '
        'if (pid != me && (a ~ /mooncake_client|mooncake_master/ '
        '|| ((a ~ /mc_proxy/) && (index(a, ha) > 0 || index(a, hb) > 0)))) print pid}\' '
        '| xargs -r kill -9 2>/dev/null || true; '
        'rm -rf /tmp/tp_idx_nvls_ag_* /dev/shm/hisparse_* 2>/dev/null || true'
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(lambda h: ssh(h, cmd, timeout=90), (host_a, host_b)))
    time.sleep(3)


def start_mooncake_store(
    host_a: str,
    host_b: str,
    remote_log_dir: str,
    pool_gb: int,
    tag: str,
) -> None:
    mc_dir = ssh(
        host_a,
        f'{HS_PY} -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))"',
    ).strip()
    if not mc_dir:
        raise RuntimeError(f'Cannot locate mooncake dir on {host_a}')
    cfg_path = '/tmp/mooncake_12n.json'
    for h in (host_a, host_b):
        cfg = json.dumps({
            'mode': 'standalone-store',
            'metadata_server': 'P2PHANDSHAKE',
            'master_server_address': f'{host_a}:50051',
            'local_hostname': h,
            'global_segment_size': 0,
            'local_buffer_size': '2GB',
            'protocol': 'rdma',
            'device_name': DEVS_8NIC,
            'enable_offload': False,
        }, indent=2)
        ssh(h, f"mkdir -p {remote_log_dir}/store && cat > {cfg_path} <<'EOF'\n{cfg}\nEOF")

    ssh(
        host_a,
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; '
        f'(setsid nohup {mc_dir}/mooncake_master --rpc_address {host_a} --rpc_port 50051 '
        f'--default_kv_lease_ttl 60000 '
        f'> {remote_log_dir}/store/mc_master.log 2>&1 < /dev/null &); sleep 1',
    )
    for _ in range(60):
        if port_open(host_a, 50051):
            break
        time.sleep(1)
    else:
        raise RuntimeError(f'mooncake_master did not start on {host_a}:50051')

    ssh(
        host_a,
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY MC_MAX_MR_SIZE; '
        f'(setsid nohup {mc_dir}/mooncake_client '
        f'--host {host_a} --port 50052 --master_server_address {host_a}:50051 '
        f'--metadata_server P2PHANDSHAKE --protocol rdma '
        f'--device_names {DEVS_8NIC} --global_segment_size "{pool_gb} GB" '
        f'> {remote_log_dir}/store/mc_client.log 2>&1 < /dev/null &); sleep 1',
    )
    for _ in range(600):
        if port_open(host_a, 50052):
            log(tag, f'MooncakeStore ({pool_gb}GB) READY on {host_a}:50052')
            time.sleep(3)
            return
        time.sleep(1)
    raise RuntimeError(f'mooncake_client did not start on {host_a}:50052')


def launch_arm(
    arm: str,
    host_a: str,
    host_b: str,
    remote_log_dir: str,
    tag: str,
    d_util: float = 0.93,
    tp_split_indexer: bool = True,
    num_layers: int = 78,
    pool_gb_override: int = 0,
) -> tuple[str, str]:
    is_dp = arm.endswith('dp8_ep8')
    is_hs = arm.startswith('hisparse_')
    pool_gb = pool_gb_override if pool_gb_override > 0 else (128 if num_layers < 78 else (600 if is_dp else 320))
    start_mooncake_store(host_a, host_b, remote_log_dir, pool_gb=pool_gb, tag=tag)

    hf_override_flag = ''
    if num_layers < 78:
        ov = json.dumps(
            {
                'num_hidden_layers': num_layers,
                'num_nextn_predict_layers': 79 - num_layers,
                'indexer_types': ['full'] * num_layers,
                'layer_types': ['indexed_attention'] * num_layers,
                'mlp_layer_types': ['dense'] * min(3, num_layers) + ['sparse'] * max(0, num_layers - 3),
            },
            separators=(',', ':'),
        )
        hf_override_flag = f"--hf-overrides '{ov}' "

    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT '
        f'VLLM_PREFIX_CACHE_RETENTION_INTERVAL VLLM_PORT '
        f'VLLM_INDEXER_TP_DECODE_BATCH_SPLIT VLLM_INDEXER_TP_DECODE_P2P_ALLGATHER; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{HS_TREE}"; '
        f'export LD_LIBRARY_PATH="{HSRT}/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"; '
        f'export PATH="{HSRT}/gccshim:$PATH"; '
        f'export DG_JIT_CACHE_DIR="{HSRT}/dg_cache" DG_CACHE_DIR="{HSRT}/dg_cache"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 '
        f'VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 '
        f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824 '
        f'VLLM_USE_V2_MODEL_RUNNER=1 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all '
        f'UCX_NET_DEVICES={UCX_8NIC}; '
    )

    p_kv = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":'
        '{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},'
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'
    )

    # --- Prefill (host_a) ---
    if is_dp:
        # P = PP1 x (DP8 + EP8), u=0.93 (leaves headroom on host_a)
        p_layout = 'VLLM_KV_CACHE_LAYOUT=BLHNC ' if is_hs else ''
        p_attn_cfg = '{"sparse_mla_prefill_workspace_factor":2}'
        p_cmd = (
            f'mkdir -p {remote_log_dir} && {common_env}'
            f'export VLLM_HOST_IP="{host_a}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
            f'VLLM_NIXL_SIDE_CHANNEL_PORT=5559 {p_layout}'
            f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_DP_PP_SYNC_BATCH_QUEUE=1; '
            f'(setsid nohup {HS_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
            f'--served-model-name {SERVED} --trust-remote-code --reasoning-parser glm45 {hf_override_flag}'
            f'--kv-cache-dtype fp8_ds_mla --max-model-len {MAX_LEN} --enable-chunked-prefill '
            f'--tensor-parallel-size 1 --data-parallel-size 8 --data-parallel-size-local 8 '
            f'--api-server-count 1 --enable-expert-parallel --no-async-scheduling '
            f'--seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8100 '
            f'--max-num-batched-tokens 4096 --enable-prefix-caching --gpu-memory-utilization 0.93 '
            f'--max-num-seqs 128 --enforce-eager --moe-backend humming '
            f'--attention-config \'{p_attn_cfg}\' '
            f'--kv-transfer-config \'{p_kv}\' '
            f'> {remote_log_dir}/prefill.log 2>&1 < /dev/null &)'
        )
    elif is_hs:
        # HiSparse TP8: P = single-host PP2xTP4 + 41,37 + BLHNC
        p_cmd = (
            f'mkdir -p {remote_log_dir} && {common_env}'
            f'export VLLM_HOST_IP="{host_a}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
            f'VLLM_NIXL_SIDE_CHANNEL_PORT=5559 VLLM_PP_LAYER_PARTITION=41,37 '
            f'VLLM_KV_CACHE_LAYOUT=BLHNC VLLM_HUMMING_MOE_GEMM_TYPE=indexed; '
            f'(setsid nohup {HS_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
            f'--served-model-name {SERVED} --trust-remote-code --reasoning-parser glm45 '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len {MAX_LEN} --enable-chunked-prefill '
            f'--tensor-parallel-size 4 --pipeline-parallel-size 2 --distributed-executor-backend mp '
            f'--seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8100 '
            f'--max-num-batched-tokens 8192 --enable-prefix-caching --gpu-memory-utilization 0.90 '
            f'--max-num-seqs 128 --enforce-eager --moe-backend humming '
            f'--kv-transfer-config \'{p_kv}\' '
            f'> {remote_log_dir}/prefill.log 2>&1 < /dev/null &)'
        )
    else:
        # Baseline TP8: P = single-host PP1xTP8
        p_cmd = (
            f'mkdir -p {remote_log_dir} && {common_env}'
            f'export VLLM_HOST_IP="{host_a}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
            f'VLLM_NIXL_SIDE_CHANNEL_PORT=5559 VLLM_PORT=20000 VLLM_HUMMING_MOE_GEMM_TYPE=indexed; '
            f'(setsid nohup {HS_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
            f'--served-model-name {SERVED} --trust-remote-code --reasoning-parser glm45 {hf_override_flag}'
            f'--kv-cache-dtype fp8_ds_mla --max-model-len {MAX_LEN} --enable-chunked-prefill '
            f'--tensor-parallel-size 8 --seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8100 '
            f'--max-num-batched-tokens 8192 --enable-prefix-caching --gpu-memory-utilization 0.90 '
            f'--max-num-seqs 128 --enforce-eager --moe-backend humming '
            f'--kv-transfer-config \'{p_kv}\' '
            f'> {remote_log_dir}/prefill.log 2>&1 < /dev/null &)'
        )
    ssh(host_a, p_cmd)

    # --- Decode (host_b) ---
    if is_hs:
        hs_gib = 64 if is_dp else 256
        d_kv = json.dumps({
            'kv_connector': 'MultiConnector',
            'kv_role': 'kv_consumer',
            'kv_connector_extra_config': {
                'connectors': [
                    {'kv_connector': 'NixlConnector', 'kv_role': 'kv_consumer'},
                    {
                        'kv_connector': 'HiSparseConnector',
                        'kv_role': 'kv_both',
                        'kv_connector_extra_config': {'host_pool_gib': hs_gib},
                    },
                ],
            },
        }, separators=(',', ':'))
        compact_cmd = 'echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true; '
    else:
        d_kv = json.dumps({
            'kv_connector': 'MultiConnector',
            'kv_role': 'kv_consumer',
            'kv_connector_extra_config': {
                'connectors': [
                    {'kv_connector': 'NixlConnector', 'kv_role': 'kv_consumer'},
                ],
            },
        }, separators=(',', ':'))
        compact_cmd = ''

    if is_dp:
        cg_sizes = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 64]
        d_par_flags = (
            '--tensor-parallel-size 1 --data-parallel-size 8 --data-parallel-size-local 8 '
            '--api-server-count 1 --enable-expert-parallel'
        )
        d_split_env = ''
        d_port_env = ''
    else:
        cg_sizes = [1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 34, 35, 36, 38, 40, 48, 56, 64, 80]
        d_par_flags = '--tensor-parallel-size 8'
        d_split_env = (
            'VLLM_INDEXER_TP_DECODE_BATCH_SPLIT=1 VLLM_INDEXER_TP_DECODE_P2P_ALLGATHER=1 '
            if tp_split_indexer
            else 'VLLM_INDEXER_TP_DECODE_BATCH_SPLIT=0 '
        )
        d_port_env = 'VLLM_PORT=30000 '

    d_comp = json.dumps({
        'mode': 0,
        'cudagraph_mode': 'FULL_DECODE_ONLY',
        'cudagraph_capture_sizes': cg_sizes,
    }, separators=(',', ':'))

    d_cmd = (
        f'mkdir -p {remote_log_dir} && {compact_cmd}{common_env}'
        f'export VLLM_HOST_IP="{host_b}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_b}" '
        f'VLLM_NIXL_SIDE_CHANNEL_PORT=5659 {d_port_env}'
        f'VLLM_HUMMING_MOE_GEMM_TYPE=indexed {d_split_env}; '
        f'(setsid nohup {HS_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
        f'--served-model-name {SERVED} --trust-remote-code --reasoning-parser glm45 {hf_override_flag}'
        f'--kv-cache-dtype fp8_ds_mla --max-model-len {MAX_LEN} --enable-chunked-prefill '
        f'{d_par_flags} --seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8200 '
        f'--enable-prefix-caching --max-num-batched-tokens 2048 --max-num-seqs 256 '
        f'--gpu-memory-utilization {d_util} --watermark 0.05 --moe-backend humming '
        f'--distributed-executor-backend mp --compilation-config \'{d_comp}\' '
        f'--kv-transfer-config \'{d_kv}\' '
        f'> {remote_log_dir}/decode.log 2>&1 < /dev/null &)'
    )
    ssh(host_b, d_cmd)
    return f'http://{host_a}:8100', f'http://{host_b}:8200'


def parse_metrics(url: str) -> dict:
    out: dict = {
        'vllm:generation_tokens_total': 0.0,
        'vllm:num_requests_running': 0.0,
        'vllm:num_requests_waiting': 0.0,
        'vllm:num_preemptions_total': 0.0,
        'vllm:hisparse_cache_hits_total': 0.0,
        'vllm:hisparse_cache_misses_total': 0.0,
        'vllm:hisparse_host_to_device_bytes_total': 0.0,
        'kv_samples': [],
        'hs_host_samples': [],
    }
    text = http_req(f'{url}/metrics', timeout=30.0)
    for line in text.splitlines():
        if line.startswith('#') or not line.strip():
            continue
        for key in (
            'vllm:generation_tokens_total',
            'vllm:num_requests_running',
            'vllm:num_requests_waiting',
            'vllm:num_preemptions_total',
            'vllm:hisparse_cache_hits_total',
            'vllm:hisparse_cache_misses_total',
            'vllm:hisparse_host_to_device_bytes_total',
        ):
            if line.startswith(key + '{') or line.startswith(key + ' '):
                try:
                    out[key] += float(line.split()[-1])
                except ValueError:
                    pass
        if line.startswith('vllm:kv_cache_usage_perc{') or line.startswith('vllm:kv_cache_usage_perc '):
            try:
                out['kv_samples'].append(float(line.split()[-1]))
            except ValueError:
                pass
        if line.startswith('vllm:hisparse_host_cache_usage_perc{') or line.startswith('vllm:hisparse_host_cache_usage_perc '):
            try:
                out['hs_host_samples'].append(float(line.split()[-1]))
            except ValueError:
                pass
    kvs = out['kv_samples']
    out['kv_mean'] = sum(kvs) / len(kvs) if kvs else 0.0
    out['kv_max'] = max(kvs) if kvs else 0.0
    hss = out['hs_host_samples']
    out['hs_host_mean'] = sum(hss) / len(hss) if hss else 0.0
    return out


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def build_base_body(rng: random.Random, length: int, p0_url: str) -> list[int]:
    lines = [
        f'通用背景数据记录{i}：编号{i}样本的标签属性为{rng.choice(COLORS)}，数值权重{(i * 17) % 97}。'
        for i in range(6000)
    ]
    toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {'model': SERVED, 'messages': [{'role': 'user', 'content': '\n'.join(lines)}], 'add_generation_prompt': False},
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
        {'model': SERVED, 'messages': [{'role': 'user', 'content': head_txt}], 'add_generation_prompt': False},
    ))['tokens']
    tail_txt = (
        f'\n针对独立编号REQ-{idx:04d}，请结合上述全部记录逐步展开极其详尽的深度推导、对比分析与长篇技术总结。'
    )
    tail_toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {'model': SERVED, 'messages': [{'role': 'user', 'content': tail_txt}], 'add_generation_prompt': True},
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
        'model': SERVED,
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
        with OPENER.open(req, timeout=1800.0) as resp:
            for raw in resp:
                if stop_ev.is_set():
                    break
                line = raw.decode(errors='ignore').strip()
                if not line.startswith('data: ') or line == 'data: [DONE]':
                    continue
                chunk = json.loads(line[6:])
                for choice in chunk.get('choices', []):
                    if choice.get('text'):
                        now = time.monotonic()
                        if not on_first.is_set():
                            on_first.set()
                        ts_list.append(now)
    except Exception as e:
        if not stop_ev.is_set():
            err_list.append(f'{type(e).__name__}: {e}')


def run_qa_and_needle(proxy_url: str, tag: str) -> None:
    # 1) Short QA (bs=1)
    resp = json.loads(http_req(
        f'{proxy_url}/v1/chat/completions',
        {
            'model': SERVED,
            'messages': [{'role': 'user', 'content': 'Compute 19 * 27. Reply with just the number.'}],
            'max_tokens': 256,
            'temperature': 0.0,
            'stream': False,
        },
        timeout=300.0,
    ))
    msg = resp['choices'][0]['message']
    txt = (msg.get('content') or '') + (msg.get('reasoning') or '') + (msg.get('reasoning_content') or '')
    assert '513' in txt, f'Short QA failed: {txt[:200]!r}'
    log(tag, 'QA bs=1 PASS (513 verified)')

    # 2) Concurrent 4-way 10K needle check (exercises bs>=2 TP-Split Indexer!)
    rng_acc = random.Random(20261130)
    def _one_needle(i: int) -> None:
        code = f'TPIDX-{i}-{rng_acc.randint(10000, 99999)}'
        filler = [f'第{j}条记录：状态={COLORS[j % len(COLORS)]}，数值={(j * 13 + i) % 89}。' for j in range(420)]
        prompt = (
            '\n'.join(filler[:210] + [f'重要密钥：本段文本的唯一验证码是 {code} 。'] + filler[210:])
            + '\n请问文本中提到的唯一验证码是什么？只回答验证码。'
        )
        r = json.loads(http_req(
            f'{proxy_url}/v1/chat/completions',
            {
                'model': SERVED,
                'messages': [{'role': 'user', 'content': prompt}],
                'max_tokens': 512,
                'temperature': 0.0,
                'stream': False,
            },
            timeout=300.0,
        ))
        m = r['choices'][0]['message']
        t = (m.get('content') or '') + (m.get('reasoning') or '') + (m.get('reasoning_content') or '')
        assert code in t, f'10K needle #{i} FAILED: expected {code}, got {t[:250]!r}'

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_one_needle, range(4)))
    log(tag, 'Concurrent 4-way 10K needle PASS (TP-Split Indexer verified)')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--arm', required=True,
        choices=['baseline_tp8', 'baseline_dp8_ep8', 'hisparse_tp8', 'hisparse_dp8_ep8'],
    )
    ap.add_argument('--host-a', required=True)
    ap.add_argument('--host-b', required=True)
    ap.add_argument('--proxy-port', type=int, required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--run-root', required=True)
    ap.add_argument('--prompt-len', type=int, default=72000)
    ap.add_argument('--levels', required=True)
    ap.add_argument('--measure-s', type=float, default=20.0)
    ap.add_argument('--max-tokens', type=int, default=32768)
    ap.add_argument('--temperature', type=float, default=0.6)
    ap.add_argument('--d-util', type=float, default=0.93)
    ap.add_argument('--no-tp-split', action='store_true')
    ap.add_argument('--num-layers', type=int, default=78)
    ap.add_argument('--pool-gb', type=int, default=0)
    args = ap.parse_args()

    run_dir = Path(args.run_root) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    remote_log_dir = f'/tmp/glm51_unified_{args.tag}/logs'
    levels = [int(x) for x in args.levels.split(',') if x.strip()]

    log(args.tag, f'Cleaning {args.host_a} and {args.host_b}...')
    cleanup_hosts(args.host_a, args.host_b)
    for h in (args.host_a, args.host_b):
        ssh(h, f'rm -rf /tmp/glm51_unified_{args.tag} && mkdir -p {remote_log_dir}')

    front = None
    front_log = None
    try:
        log(args.tag, f'Launching arm={args.arm} (tp_split={not args.no_tp_split}, num_layers={args.num_layers}) on P={args.host_a}, D={args.host_b}...')
        p_url, d_url = launch_arm(
            args.arm, args.host_a, args.host_b, remote_log_dir, args.tag,
            d_util=args.d_util, tp_split_indexer=not args.no_tp_split,
            num_layers=args.num_layers, pool_gb_override=args.pool_gb,
        )

        log(args.tag, f'Waiting for P ({p_url}) and D ({d_url}) health...')
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda u: wait_http_health(u, 2400, args.tag), [p_url, d_url]))
        log(args.tag, f'P & D READY! Inspecting startup capacities & NVLS/P2P indexer logs...')

        caps = {}
        for h in sorted(set([args.host_a, args.host_b])):
            caps[h] = ssh(
                h,
                f'grep -h -E "Available KV cache memory|GPU KV cache size|Model loading took|HiSparse HMA|HiSparse steady-state|TP Decode Batch-Split Indexer" {remote_log_dir}/*.log 2>/dev/null | head -n 50 || true',
            ).strip().splitlines()
        log(args.tag, f'Startup info: {caps}')

        front_cmd = [
            HS_PY, f'{SCRIPTS12N}/mc_proxy.py',
            '--port', str(args.proxy_port),
            '--prefiller-hosts', args.host_a, '--prefiller-ports', '8100',
            '--decoder-hosts', args.host_b, '--decoder-ports', '8200',
            '--prefiller-bootstrap-ports', '8998',
            '--prefill-routing', 'round_robin', '--decode-routing', 'least_loaded',
            '--pd-protocol', 'nixl',
        ]
        env = dict(
            os.environ,
            HF_HUB_OFFLINE='1',
            no_proxy=f'127.0.0.1,localhost,{args.host_a},{args.host_b}',
            NO_PROXY=f'127.0.0.1,localhost,{args.host_a},{args.host_b}',
        )
        for k in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
            env.pop(k, None)
        front_log = (run_dir / 'proxy.log').open('w', buffering=1)
        front = subprocess.Popen(
            front_cmd, stdout=front_log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        for _ in range(60):
            if port_open('127.0.0.1', args.proxy_port):
                break
            time.sleep(1)
        else:
            raise RuntimeError(f'Proxy failed to bind :{args.proxy_port}')
        proxy_url = f'http://127.0.0.1:{args.proxy_port}'

        if args.num_layers >= 78:
            run_qa_and_needle(proxy_url, args.tag)
        else:
            # Truncated-layer warmup handshake (skip accuracy assert on truncated model)
            http_req(
                f'{proxy_url}/v1/completions',
                {'model': SERVED, 'prompt': 'Hello world', 'max_tokens': 16, 'temperature': 0.6, 'ignore_eos': True, 'stream': False},
                timeout=300.0,
            )
            log(args.tag, f'Truncated ({args.num_layers}L) warmup handshake OK')

        rng = random.Random(20261126)
        max_bs = max(levels)
        log(args.tag, f'Tokenizing {max_bs} unique {args.prompt_len}-token prompts...')
        base_body = build_base_body(rng, args.prompt_len, p_url)
        prompts = [
            build_unique_prompt(i, rng, base_body, args.prompt_len, p_url)
            for i in range(max_bs)
        ]

        results = {
            'tag': args.tag,
            'model': 'glm51',
            'arm': args.arm,
            'num_layers': args.num_layers,
            'tp_split_indexer': (not args.no_tp_split) and (not args.arm.endswith('dp8_ep8')),
            'host_a': args.host_a,
            'host_b': args.host_b,
            'prompt_len': args.prompt_len,
            'ignore_eos': True,
            'temperature': args.temperature,
            'd_util': args.d_util,
            'capacities': caps,
            'levels': {},
        }

        warmed_cnt = 0
        def _prewarm_one(toks: list[int]) -> None:
            http_req(
                f'{p_url}/v1/completions',
                {'model': SERVED, 'prompt': toks, 'max_tokens': 1, 'temperature': 0.0, 'stream': False},
                timeout=900.0,
            )

        for bs in levels:
            if bs > warmed_cnt:
                log(args.tag, f'  Pre-warming prompts[{warmed_cnt}:{bs}] into P MooncakeStore...')
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as wpool:
                    list(wpool.map(_prewarm_one, prompts[warmed_cnt:bs]))
                warmed_cnt = bs
                log(args.tag, f'  Pre-warmed {warmed_cnt} prompts.')

            log(args.tag, f'=== Target bs={bs} (prompt_len={args.prompt_len}, ignore_eos=True) ===')
            evs = [threading.Event() for _ in range(bs)]
            stop_ev = threading.Event()
            all_ts: list[list[float]] = [[] for _ in range(bs)]
            errs: list[str] = []

            with concurrent.futures.ThreadPoolExecutor(max_workers=bs + 8) as pool:
                futs = [
                    pool.submit(
                        stream_req, proxy_url, prompts[i], args.max_tokens,
                        args.temperature, evs[i], stop_ev, all_ts[i], errs,
                    )
                    for i in range(bs)
                ]

                stable_cap_s = 0.0
                last_run = -1
                capacity_capped = False
                wait_deadline = time.monotonic() + 1800.0
                while time.monotonic() < wait_deadline:
                    arrived = sum(e.is_set() for e in evs)
                    try:
                        dm = parse_metrics(d_url)
                        pm = parse_metrics(p_url)
                    except Exception:
                        time.sleep(2)
                        continue
                    d_run = int(round(dm['vllm:num_requests_running']))
                    d_wait = int(round(dm['vllm:num_requests_waiting']))
                    p_wait = int(round(pm['vllm:num_requests_waiting']))
                    d_kv_mean, d_kv_max = dm['kv_mean'], dm['kv_max']
                    p_kv_max = pm['kv_max']
                    if arrived >= bs and d_run >= bs and d_wait == 0:
                        log(args.tag, f'  [bs={bs}] Full batch active: d_run={d_run}, d_kv={d_kv_mean:.3f} (max={d_kv_max:.3f}), p_kv_max={p_kv_max:.3f}')
                        break
                    if d_run > 0 and (d_kv_max >= 0.78 or p_kv_max >= 0.94) and (
                        (d_wait > 0 and (d_run + d_wait + p_wait) >= bs) or (p_wait > 0 and p_kv_max >= 0.94)
                    ):
                        if d_run == last_run:
                            stable_cap_s += 1.0
                        else:
                            stable_cap_s = 0.0
                            last_run = d_run
                        if stable_cap_s >= 25.0:
                            capacity_capped = True
                            log(
                                args.tag,
                                f'  [bs={bs}] Capacity cap reached: d_run={d_run}, d_wait={d_wait}, '
                                f'p_wait={p_wait}, arrived={arrived}, d_kv_mean={d_kv_mean:.3f}, '
                                f'd_kv_max={d_kv_max:.3f}, p_kv_max={p_kv_max:.3f}',
                            )
                            break
                    else:
                        stable_cap_s = 0.0
                        last_run = d_run
                    time.sleep(1.0)

                log(args.tag, f'  [bs={bs}] Stabilizing 5.0s before clean {args.measure_s}s ITL window...')
                time.sleep(5.0)

                m0 = parse_metrics(d_url)
                t0 = time.monotonic()
                time.sleep(args.measure_s)
                m1 = parse_metrics(d_url)
                t1 = time.monotonic()
                pm1 = parse_metrics(p_url)

                dt = max(1e-6, t1 - t0)
                gen = m1['vllm:generation_tokens_total'] - m0['vllm:generation_tokens_total']
                gen_tps = gen / dt
                d_run_avg = 0.5 * (m0['vllm:num_requests_running'] + m1['vllm:num_requests_running'])
                d_wait_avg = 0.5 * (m0['vllm:num_requests_waiting'] + m1['vllm:num_requests_waiting'])
                preempt = m1['vllm:num_preemptions_total'] - m0['vllm:num_preemptions_total']
                itl_mean_ms = (1000.0 * d_run_avg / gen_tps) if gen_tps > 0 else 0.0

                step_gaps = []
                for ts_list in all_ts:
                    in_win = [t for t in ts_list if t0 <= t <= t1]
                    for a, b_t in zip(in_win[:-1], in_win[1:]):
                        gap_ms = (b_t - a) * 1000.0
                        if gap_ms > 5.0:
                            step_gaps.append(gap_ms)

                stats = {
                    'd_running': round(d_run_avg, 2),
                    'd_waiting': round(d_wait_avg, 2),
                    'd_kv_usage': round(m1['kv_mean'], 4),
                    'd_kv_usage_max': round(m1['kv_max'], 4),
                    'd_kv_samples': [round(x, 4) for x in m1['kv_samples']],
                    'p_kv_usage_mean': round(pm1['kv_mean'], 4),
                    'p_kv_usage_max': round(pm1['kv_max'], 4),
                    'preemptions_in_win': int(round(preempt)),
                    'server_gen_tok_s': round(gen_tps, 1),
                    'itl_mean_ms': round(itl_mean_ms, 2),
                    'itl_p50_ms': round(percentile(step_gaps, 0.50), 2),
                    'itl_p90_ms': round(percentile(step_gaps, 0.90), 2),
                    'itl_p99_ms': round(percentile(step_gaps, 0.99), 2),
                    'window_s': round(dt, 2),
                    'target_bs': bs,
                    'capacity_capped': capacity_capped,
                    'client_errors': len(errs),
                }
                hs_hits = m1['vllm:hisparse_cache_hits_total'] - m0['vllm:hisparse_cache_hits_total']
                hs_misses = m1['vllm:hisparse_cache_misses_total'] - m0['vllm:hisparse_cache_misses_total']
                if (hs_hits + hs_misses) > 0:
                    stats['hisparse_hit_rate'] = round(hs_hits / (hs_hits + hs_misses), 4)
                    stats['hisparse_host_kv_usage'] = round(m1['hs_host_mean'], 4)
                log(args.tag, f'  [bs={bs}] CLEAN METRICS: {stats}')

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
            for _ in range(120):
                try:
                    md = parse_metrics(d_url)
                    if md['vllm:num_requests_running'] == 0 and md['vllm:num_requests_waiting'] == 0:
                        break
                except Exception:
                    break
                time.sleep(0.5)

            if capacity_capped or stats['preemptions_in_win'] > 0:
                log(args.tag, f'Stopping sweep after bs={bs} (capacity_capped={capacity_capped}, preemptions={stats["preemptions_in_win"]})')
                break

        log(args.tag, f'ALL DONE! Summary written to {run_dir / "summary.json"}')
    finally:
        if front is not None:
            front.terminate()
        if front_log is not None:
            front_log.close()
        cleanup_hosts(args.host_a, args.host_b)


if __name__ == '__main__':
    main()
