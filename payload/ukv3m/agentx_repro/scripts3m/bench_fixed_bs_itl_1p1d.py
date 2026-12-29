#!/usr/bin/env python3
"""Fixed-BS (8/16/32/48/64) offline 1P1D decode ITL + torch.profiler benchmark.

Compares Baseline 3 (Non-UKV E8m PP2xTP4), HiSparse (u90 & u93 PP1xTP8),
Baseline 2 (PR #53592 PP1xTP8), and UKV hg18 (PP2xTP4) under identical
96K unique-prompt contexts with ignore_eos=True.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

AGX = '/dockerdata/ukv3m/agentx_repro'
SCRIPTS3M = f'{AGX}/scripts3m'
SCRIPTS12N = f'{AGX}/scripts12n'
RUN_ROOT = f'{AGX}/runs4p4d'
MODEL_PATH = (
    '/dockerdata/.cache/huggingface/hub/'
    'models--deepseek-ai--DeepSeek-V4-Pro/snapshots/'
    'b5968e9190ef611bbf34a7229255be88a0e937c1'
)
MODEL = 'dsv4-flash'
SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
COLORS = ['红色', '橙色', '黄色', '绿色', '青色', '蓝色', '紫色', '黑色', '白色', '灰色']


def log(tag: str, msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} [{tag}] {msg}', flush=True)


def ssh(host: str, cmd: str, timeout: float = 180.0) -> str:
    res = subprocess.run(
        SSH + [f'root@{host}', cmd], capture_output=True, text=True, timeout=timeout
    )
    if res.returncode != 0 and res.stderr.strip():
        pass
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


def http_post_empty(url: str, timeout: float = 120.0) -> str:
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


def cleanup_hosts(host_a: str, host_b: str) -> None:
    cmd = (
        '/tmp/killvllm.sh >/dev/null 2>&1 || true; '
        'pkill -9 -f "vllm.entrypoints|VLLM::EngineCore|mooncake_client|mooncake_master|'
        'ukv_pair_proxy|mc_proxy|run_case_3m|pair_up|pair_hold" 2>/dev/null || true; '
        'rm -f /dev/shm/hisparse_* /dev/shm/ukv_* 2>/dev/null || true'
    )
    for h in (host_a, host_b):
        ssh(h, cmd, timeout=60)
    time.sleep(4)


def start_mooncake_store(host_a: str, host_b: str, py_bin: str, log_dir: str, pool_gb: int = 128) -> None:
    """Start standalone Mooncake Store on host_a and write /tmp/mooncake_12n.json on both hosts."""
    mc_dir = ssh(
        host_a,
        f'{py_bin} -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))"',
    ).strip()
    if not mc_dir:
        raise RuntimeError(f'Cannot find mooncake dir on {host_a} using {py_bin}')
    devs = 'mlx5_bond_1'
    for h in (host_a, host_b):
        cfg = json.dumps({
            'mode': 'standalone-store',
            'metadata_server': 'P2PHANDSHAKE',
            'master_server_address': f'{host_a}:50051',
            'local_hostname': h,
            'global_segment_size': 0,
            'local_buffer_size': '2GB',
            'protocol': 'rdma',
            'device_name': devs,
            'enable_offload': False,
        }, indent=2)
        ssh(h, f"cat > /tmp/mooncake_12n.json <<'EOF'\n{cfg}\nEOF")

    ssh(
        host_a,
        f'mkdir -p {log_dir} && '
        f'(setsid {mc_dir}/mooncake_master --rpc_address {host_a} --rpc_port 50051 '
        f'> {log_dir}/mc_master.log 2>&1 < /dev/null &)',
    )
    for _ in range(60):
        if port_open(host_a, 50051):
            break
        time.sleep(1)
    else:
        raise RuntimeError(f'mooncake_master did not start on {host_a}:50051')

    ssh(
        host_a,
        f'(MC_MAX_MR_SIZE=1073741824 setsid {mc_dir}/mooncake_client '
        f'--host {host_a} --port 50052 --master_server_address {host_a}:50051 '
        f'--metadata_server P2PHANDSHAKE --protocol rdma '
        f'--device_names {devs} --global_segment_size "{pool_gb} GB" '
        f'> {log_dir}/mc_client.log 2>&1 < /dev/null &)',
    )
    for _ in range(360):
        if port_open(host_a, 50052):
            break
        time.sleep(1)
    else:
        raise RuntimeError(f'mooncake_client did not start on {host_a}:50052')
    time.sleep(5)


def launch_hisparse_or_base2(
    mode: str,
    host_a: str,
    host_b: str,
    run_dir: str,
    prof_dir: str,
    d_gpu_util: float,
) -> tuple[str, str, list[str]]:
    """Launch 1P1D PP1xTP8 on PR #53592 tree: P on host_a, D on host_b."""
    py = '/dockerdata/.vllm_hisparse/bin/python'
    tree = '/dockerdata/.vllm_hisparse/lib/python3.12/site-packages'
    hsrt = '/dockerdata/hisparse_run'
    start_mooncake_store(host_a, host_b, py, f'{run_dir}/store', pool_gb=180)

    is_hs = mode.startswith('hisparse')
    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{tree}"; '
        f'export LD_LIBRARY_PATH="{hsrt}/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"; '
        f'export PATH="{hsrt}/gccshim:$PATH"; '
        f'export DG_JIT_CACHE_DIR="{hsrt}/dg_cache" DG_CACHE_DIR="{hsrt}/dg_cache"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 '
        f'VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 '
        f'NCCL_SOCKET_IFNAME=bond1 NCCL_IB_GID_INDEX=3 VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 '
        f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824 '
        f'VLLM_USE_V2_MODEL_RUNNER=1 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_HUMMING_MOE_GEMM_TYPE=indexed '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all '
        f'UCX_NET_DEVICES=mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,'
        f'mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1; '
    )

    p_kv = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":'
        '{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},'
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'
    )
    spec_cfg = '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}'

    p_cmd = (
        f'mkdir -p {run_dir} && {common_env}'
        f'export VLLM_HOST_IP="{host_a}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
        f'VLLM_NIXL_SIDE_CHANNEL_PORT=5559 VLLM_PORT=20000; '
        f'setsid {py} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
        f'--served-model-name {MODEL} --trust-remote-code --reasoning-parser deepseek_v4 '
        f'--kv-cache-dtype fp8_ds_mla --max-model-len 262144 --enable-chunked-prefill '
        f'--tensor-parallel-size 8 --seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8100 '
        f'--speculative-config \'{spec_cfg}\' --prefix-cache-retention-interval 2048 '
        f'--max-num-batched-tokens 8192 --enable-prefix-caching --gpu-memory-utilization 0.90 '
        f'--max-num-seqs 128 --enforce-eager --moe-backend humming '
        f'--kv-transfer-config \'{p_kv}\' '
        f'> {run_dir}/prefill.log 2>&1 < /dev/null &'
    )
    ssh(host_a, p_cmd)

    if is_hs:
        d_kv = (
            '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":'
            '{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_consumer"},'
            '{"kv_connector":"HiSparseConnector","kv_role":"kv_both",'
            '"kv_connector_extra_config":{"host_pool_gib":256}}]}}'
        )
        wm_flag = '--watermark 0.08'
        compact_cmd = 'echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true; '
    else:
        d_kv = (
            '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":'
            '{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_consumer"},'
            '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_consumer"}]}}'
        )
        wm_flag = ''
        compact_cmd = ''

    d_comp = (
        '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY",'
        '"cudagraph_capture_sizes":[3,12,24,48,96,192,288,384,480,576,672,768]}'
    )
    prof_cfg = json.dumps({
        'profiler': 'torch',
        'torch_profiler_dir': prof_dir,
        'torch_profiler_with_stack': True,
        'torch_profiler_use_gzip': True,
    }, separators=(',', ':'))

    d_cmd = (
        f'mkdir -p {run_dir} {prof_dir} && {compact_cmd}{common_env}'
        f'export VLLM_HOST_IP="{host_b}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_b}" '
        f'VLLM_NIXL_SIDE_CHANNEL_PORT=5659 VLLM_PORT=30000; '
        f'setsid {py} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
        f'--served-model-name {MODEL} --trust-remote-code --reasoning-parser deepseek_v4 '
        f'--kv-cache-dtype fp8_ds_mla --max-model-len 262144 --enable-chunked-prefill '
        f'--tensor-parallel-size 8 --seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8200 '
        f'--speculative-config \'{spec_cfg}\' --prefix-cache-retention-interval 2048 '
        f'--enable-prefix-caching --max-num-batched-tokens 2048 '
        f'--attention-config \'{{"backend":"FLASHMLA_SPARSE_DSV4"}}\' --moe-backend humming '
        f'--gpu-memory-utilization {d_gpu_util} --max-num-seqs 256 {wm_flag} '
        f'--distributed-executor-backend mp --compilation-config \'{d_comp}\' '
        f'--profiler-config \'{prof_cfg}\' '
        f'--kv-transfer-config \'{d_kv}\' '
        f'> {run_dir}/decode.log 2>&1 < /dev/null &'
    )
    ssh(host_b, d_cmd)
    return f'http://{host_a}:8100', f'http://{host_b}:8200', [host_b]


def launch_baseline3(
    host_a: str,
    host_b: str,
    run_dir: str,
    prof_dir: str,
    py: str = '/dockerdata/ukv3m/venv_hk0118/bin/python',
    tree_name: str = 'hg15',
) -> tuple[str, str, list[str]]:
    """Launch 1P1D Baseline 3 (Non-UKV E8m PP2xTP4 co-located on host_a+host_b)."""
    tree = f'{AGX}/trees/{tree_name}:{AGX}/trees/hg15_ext'
    start_mooncake_store(host_a, host_b, py, f'{run_dir}/store', pool_gb=180)

    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{tree}"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 '
        f'VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 '
        f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824 '
        f'VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048 '
        f'VLLM_HUMMING_MOE_GEMM_TYPE=indexed '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 '
        f'UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 '
        f'NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all '
        f'UCX_NET_DEVICES=mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,'
        f'mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1; '
    )
    spec_cfg = '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}'
    p_kv = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":'
        '{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},'
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'
    )
    d_kv = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":'
        '{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_consumer"},'
        '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_consumer"}]}}'
    )
    d_comp = (
        '{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE",'
        '"cudagraph_capture_sizes":[3,6,12,24,36,48,72,96,120,144,168,192,240,288]}'
    )
    prof_cfg = json.dumps({
        'profiler': 'torch',
        'torch_profiler_dir': prof_dir,
        'torch_profiler_with_stack': True,
        'torch_profiler_use_gzip': True,
    }, separators=(',', ':'))

    for rank, h in ((0, host_a), (1, host_b)):
        p_node = '--port 8100' if rank == 0 else '--headless'
        d_node = '--port 8200' if rank == 0 else '--headless'
        p_cmd = (
            f'mkdir -p {run_dir} {prof_dir} && {common_env}'
            f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
            f'VLLM_NIXL_SIDE_CHANNEL_PORT=5559; '
            f'setsid {py} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
            f'--served-model-name {MODEL} --trust-remote-code --reasoning-parser deepseek_v4 '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len 262144 --enable-chunked-prefill '
            f'--tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 0,1,2,3 '
            f'--distributed-executor-backend mp --nnodes 2 --node-rank {rank} '
            f'--master-addr {host_a} --master-port 29500 {p_node} '
            f'--seed 42 --no-enable-log-requests --host 0.0.0.0 '
            f'--speculative-config \'{spec_cfg}\' '
            f'--max-num-batched-tokens 8192 --enable-prefix-caching --gpu-memory-utilization 0.90 '
            f'--max-num-seqs 128 --enforce-eager --moe-backend humming '
            f'--kv-transfer-config \'{p_kv}\' '
            f'> {run_dir}/prefill_r{rank}.log 2>&1 < /dev/null &'
        )
        d_cmd = (
            f'mkdir -p {run_dir} {prof_dir} && {common_env}'
            f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
            f'VLLM_NIXL_SIDE_CHANNEL_PORT=5659 '
            f'VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1; '
            f'setsid {py} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
            f'--served-model-name {MODEL} --trust-remote-code --reasoning-parser deepseek_v4 '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len 262144 --enable-chunked-prefill '
            f'--tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 4,5,6,7 '
            f'--distributed-executor-backend mp --nnodes 2 --node-rank {rank} '
            f'--master-addr {host_a} --master-port 29600 {d_node} '
            f'--seed 42 --no-enable-log-requests --host 0.0.0.0 '
            f'--speculative-config \'{spec_cfg}\' --enable-prefix-caching '
            f'--max-num-batched-tokens 2048 --max-num-seqs 256 --gpu-memory-utilization 0.90 '
            f'--attention-config \'{{"backend":"FLASHMLA_SPARSE_DSV4"}}\' --moe-backend humming '
            f'--compilation-config \'{d_comp}\' '
            f'--profiler-config \'{prof_cfg}\' '
            f'--kv-transfer-config \'{d_kv}\' '
            f'> {run_dir}/decode_r{rank}.log 2>&1 < /dev/null &'
        )
        ssh(h, p_cmd)
        ssh(h, d_cmd)
    return f'http://{host_a}:8100', f'http://{host_a}:8200', [host_a, host_b]


def launch_ukv_hg18(
    host_a: str,
    host_b: str,
    pair_env: str,
    run_dir: str,
    prof_dir: str,
    tag: str,
    ukv_tree: str = 'hg18',
) -> tuple[str, str, list[str]]:
    """Launch 1P1D UKV via pair_up.sh with --profiler-config appended to D."""
    d1 = f'{run_dir}/pair_ukv'
    prof_cfg = json.dumps({
        'profiler': 'torch',
        'torch_profiler_dir': prof_dir,
        'torch_profiler_with_stack': True,
        'torch_profiler_use_gzip': True,
    }, separators=(',', ':'))
    prof_cfg_esc = prof_cfg.replace('"', '\\"')
    mode_env_name = f'common_bench_hg18_prof_{tag}.env'
    mode_env_path = f'{SCRIPTS3M}/{mode_env_name}'
    base_mode_env = (
        'common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp_v3_nixlspec_8nic_hg20.env'
        if ukv_tree == 'hg20'
        else 'common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp_v3_nixlspec_8nic_hg18.env'
    )
    mode_content = (
        f'source "{SCRIPTS3M}/{base_mode_env}"\n'
        f'export AGX_STORE_POOL="180 GB"\n'
        f'export UKV_D_EXTRA_ARGS="${{UKV_D_EXTRA_ARGS:-}} --profiler-config {prof_cfg_esc}"\n'
    )
    for h in (host_a, host_b):
        ssh(h, f'mkdir -p {run_dir} {prof_dir}')
    ssh(host_a, f"cat > {mode_env_path} <<'EOF'\n{mode_content}EOF")
    ssh(
        host_a,
        f'rm -rf {d1} && mkdir -p {d1} && cd {SCRIPTS3M} && '
        f'(UKV_TREE_NAME={ukv_tree} UKV_MODE_ENV={mode_env_name} setsid nohup bash pair_up.sh '
        f'{pair_env} {d1} {d1}/STOP > {d1}.out 2>&1 < /dev/null &)',
    )
    deadline = time.monotonic() + 1800
    while True:
        st = ssh(
            host_a,
            f'if ls {d1}/FAILED_* >/dev/null 2>&1; then echo failed; '
            f'elif grep -q "all done" {d1}/orchestrator.log 2>/dev/null; then echo done; '
            f'elif ls {d1}/p*/*/READY >/dev/null 2>&1; then echo ready; '
            f'else echo starting; fi',
        ).strip()
        if st in ('failed', 'done'):
            tail = ssh(
                host_a,
                f'tail -n 45 {d1}/orchestrator.log {d1}/p*/*/decode.log {d1}/p*/*/decode_b.log 2>/dev/null || true',
            )
            raise RuntimeError(f'[{tag}] UKV pair failed ({st}):\n{tail}')
        if st == 'ready':
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f'[{tag}] Timed out waiting for UKV pair READY')
        time.sleep(10)
    return f'http://{host_a}:8100', f'http://{host_a}:8200', [host_a, host_b]


def build_base_body(rng: random.Random, length: int, p0_url: str) -> list[int]:
    lines = [f'通用背景数据记录{i}：编号{i}样本的标签属性为{rng.choice(COLORS)}，数值权重{(i * 17) % 97}。' for i in range(6000)]
    toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {'model': MODEL, 'messages': [{'role': 'user', 'content': '\n'.join(lines)}], 'add_generation_prompt': False},
    ))['tokens']
    while len(toks) < length:
        toks = toks + toks[4:]
    return toks[:length]


def build_unique_prompt(idx: int, rng: random.Random, base_body: list[int], total_len: int, p0_url: str) -> list[int]:
    """Unique first 128 tokens (prevents D-side prefix cache collapse) + shared body + unique tail."""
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
            'chat_template_kwargs': {'thinking': True},
        },
    ))['tokens'][1:]
    body_need = max(0, total_len - len(head_toks) - len(tail_toks))
    return (head_toks + base_body[:body_need] + tail_toks)[:total_len]


def stream_req(
    proxy_url: str,
    tokens: list[int],
    max_tokens: int,
    temperature: float,
    use_ukv_route: bool,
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
    headers = {'Content-Type': 'application/json'}
    if use_ukv_route:
        headers['X-PD-Route'] = '0,0'
    req = urllib.request.Request(
        f'{proxy_url}/v1/completions',
        data=json.dumps(body).encode(),
        headers=headers,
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
                    txt = choice.get('text')
                    if txt:
                        now = time.monotonic()
                        if not on_first.is_set():
                            on_first.set()
                        ts_list.append(now)
    except Exception as e:
        if not stop_ev.is_set():
            err_list.append(f'{type(e).__name__}: {e}')


POS_RE = re.compile(r'^vllm:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position="(\d+)"[^}]*\}\s+([0-9.eE+-]+)')


def parse_metrics(d0_url: str) -> dict:
    out: dict = {'pos': {}}
    for line in http_req(f'{d0_url}/metrics', timeout=30.0).splitlines():
        if line.startswith('#') or not line.strip():
            continue
        m = POS_RE.match(line)
        if m:
            pos = int(m.group(1))
            out['pos'][pos] = out['pos'].get(pos, 0.0) + float(m.group(2))
            continue
        for key in (
            'vllm:generation_tokens_total',
            'vllm:spec_decode_num_drafts_total',
            'vllm:spec_decode_num_accepted_tokens_total',
            'vllm:num_requests_running',
            'vllm:num_requests_waiting',
            'vllm:kv_cache_usage_perc',
            'vllm:num_preemptions_total',
        ):
            if line.startswith(key):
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


def compute_stats(m0: dict, m1: dict, t0: float, t1: float, all_ts: list[list[float]]) -> dict:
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

    step_gaps: list[float] = []
    for ts_list in all_ts:
        in_win = [t for t in ts_list if t0 <= t <= t1]
        if len(in_win) >= 2:
            for a, b in zip(in_win[:-1], in_win[1:]):
                gap_ms = (b - a) * 1000.0
                if gap_ms > 5.0:
                    step_gaps.append(gap_ms)

    vs_p50 = percentile(step_gaps, 0.50)
    vs_p90 = percentile(step_gaps, 0.90)
    vs_p99 = percentile(step_gaps, 0.99)
    return {
        'd_running': round(d_run, 2),
        'd_waiting': round(d_wait, 2),
        'kv_usage': round(m1.get('vllm:kv_cache_usage_perc', 0.0), 4),
        'preemptions_in_win': int(round(preempt)),
        'server_gen_tok_s': round(gen_tps, 1),
        'itl_mean_ms': round(itl_mean_ms, 2),
        'mean_accept_len': round(acc_len, 3),
        'verify_step_p50_ms': round(vs_p50, 2),
        'verify_step_p90_ms': round(vs_p90, 2),
        'verify_step_p99_ms': round(vs_p99, 2),
        'est_token_itl_p50_ms': round(vs_p50 / max(1e-6, acc_len), 2),
        'est_token_itl_p90_ms': round(vs_p90 / max(1e-6, acc_len), 2),
        'est_token_itl_p99_ms': round(vs_p99 / max(1e-6, acc_len), 2),
        'window_s': round(dt, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['baseline3', 'hisparse_u90', 'hisparse_u93', 'baseline2', 'ukv_hg18'])
    ap.add_argument('--host-a', required=True)
    ap.add_argument('--host-b', required=True)
    ap.add_argument('--pair-env', default='')
    ap.add_argument('--proxy-port', type=int, required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--prompt-len', type=int, default=96000)
    ap.add_argument('--levels', default='8,16,32,48,64')
    ap.add_argument('--measure-s', type=float, default=20.0)
    ap.add_argument('--profile-s', type=float, default=1.2)
    ap.add_argument('--profile-bs', type=int, default=32)
    ap.add_argument('--ukv-tree', default='hg18')
    ap.add_argument('--base3-tree', default='hg15')
    ap.add_argument('--max-tokens', type=int, default=32768)
    ap.add_argument('--temperature', type=float, default=0.6)
    ap.add_argument('--skip-launch', action='store_true')
    args = ap.parse_args()

    run_dir = Path(RUN_ROOT) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    prof_dir = str(run_dir / 'torch_profile')
    levels = [int(x) for x in args.levels.split(',') if x.strip()]

    if not args.skip_launch:
        log(args.tag, f'Cleaning {args.host_a} and {args.host_b}...')
        cleanup_hosts(args.host_a, args.host_b)

    front = None
    front_log = None
    try:
        if args.mode == 'ukv_hg18':
            if not args.skip_launch:
                log(args.tag, f'Launching mode={args.mode} (tree={args.ukv_tree}) on {args.host_a} + {args.host_b}...')
                p0_url, d0_url, d_hosts = launch_ukv_hg18(
                    args.host_a, args.host_b, args.pair_env, str(run_dir), prof_dir, args.tag, ukv_tree=args.ukv_tree
                )
            else:
                p0_url, d0_url, d_hosts = f'http://{args.host_a}:8100', f'http://{args.host_a}:8200', [args.host_a, args.host_b]
                log(args.tag, f'Waiting for existing UKV hg18 P0={p0_url} and D0={d0_url} health...')
                wait_http_health(p0_url, 1800, args.tag)
                wait_http_health(d0_url, 1800, args.tag)
            front_cmd = [
                '/dockerdata/ukv3m/venv_hk0118/bin/python', f'{SCRIPTS3M}/ukv_pair_proxy_rs.py',
                '--host', '0.0.0.0', '--port', str(args.proxy_port),
                '--prefiller-hosts', args.host_a, '--prefiller-ports', '8100',
                '--decoder-hosts', args.host_a, '--decoder-ports', '8200',
                '--decode-token-soft-cap', '15000000',
                '--pair-decode', '--forward-prompt-token-ids',
            ]
            use_ukv_route = True
        elif args.mode == 'baseline3':
            if not args.skip_launch:
                log(args.tag, f'Launching mode={args.mode} (tree={args.base3_tree}) on {args.host_a} + {args.host_b}...')
                p0_url, d0_url, d_hosts = launch_baseline3(
                    args.host_a, args.host_b, str(run_dir), prof_dir, tree_name=args.base3_tree
                )
            else:
                p0_url, d0_url, d_hosts = f'http://{args.host_a}:8100', f'http://{args.host_a}:8200', [args.host_a, args.host_b]
            log(args.tag, 'Waiting for Baseline 3 P0 and D0 health...')
            wait_http_health(p0_url, 1800, args.tag)
            wait_http_health(d0_url, 1800, args.tag)
            front_cmd = [
                '/dockerdata/ukv3m/venv/bin/python', f'{SCRIPTS12N}/mc_proxy.py',
                '--port', str(args.proxy_port),
                '--prefiller-hosts', args.host_a, '--prefiller-ports', '8100',
                '--decoder-hosts', args.host_a, '--decoder-ports', '8200',
                '--prefiller-bootstrap-ports', '8998',
                '--prefill-routing', 'session', '--decode-routing', 'least_loaded',
                '--pd-protocol', 'nixl',
            ]
            use_ukv_route = False
        else:
            d_util = 0.93 if args.mode == 'hisparse_u93' else 0.90
            if not args.skip_launch:
                log(args.tag, f'Launching mode={args.mode} on {args.host_a} + {args.host_b}...')
                p0_url, d0_url, d_hosts = launch_hisparse_or_base2(
                    args.mode, args.host_a, args.host_b, str(run_dir), prof_dir, d_util
                )
            else:
                p0_url, d0_url, d_hosts = f'http://{args.host_a}:8100', f'http://{args.host_b}:8200', [args.host_b]
            log(args.tag, f'Waiting for {args.mode} P0 ({args.host_a}) and D0 ({args.host_b}) health...')
            wait_http_health(p0_url, 1800, args.tag)
            wait_http_health(d0_url, 1800, args.tag)
            front_cmd = [
                '/dockerdata/.vllm_hisparse/bin/python', f'{SCRIPTS12N}/mc_proxy.py',
                '--port', str(args.proxy_port),
                '--prefiller-hosts', args.host_a, '--prefiller-ports', '8100',
                '--decoder-hosts', args.host_b, '--decoder-ports', '8200',
                '--prefiller-bootstrap-ports', '8998',
                '--prefill-routing', 'session', '--decode-routing', 'least_loaded',
                '--pd-protocol', 'nixl',
            ]
            use_ukv_route = False

        log(args.tag, f'P0={p0_url}, D0={d0_url} are READY! Starting proxy on :{args.proxy_port}...')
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
        proxy_url = f'http://127.0.0.1:{args.proxy_port}'

        rng = random.Random(42)
        log(args.tag, f'Tokenizing {max(levels)} unique {args.prompt_len}-token prompts...')
        base_body = build_base_body(rng, args.prompt_len, p0_url)
        prompts = [build_unique_prompt(i, rng, base_body, args.prompt_len, p0_url) for i in range(max(levels))]

        results = {
            'tag': args.tag,
            'mode': args.mode,
            'host_a': args.host_a,
            'host_b': args.host_b,
            'd_hosts': d_hosts,
            'prompt_len': args.prompt_len,
            'ignore_eos': True,
            'temperature': args.temperature,
            'levels': {},
        }

        warmed_cnt = 0
        profiled_once = False

        def _prewarm_one(toks: list[int]) -> None:
            http_req(
                f'{p0_url}/v1/completions',
                {'model': MODEL, 'prompt': toks, 'max_tokens': 1, 'temperature': 0.0, 'stream': False},
                timeout=600.0,
            )

        for bs in levels:
            if bs > warmed_cnt:
                log(args.tag, f'  Pre-warming prompts[{warmed_cnt}:{bs}] into P0 Mooncake Store...')
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as wpool:
                    list(wpool.map(_prewarm_one, prompts[warmed_cnt:bs]))
                warmed_cnt = bs
                log(args.tag, f'  Pre-warmed {warmed_cnt} prompts into P0 Mooncake Store.')

            log(args.tag, f'=== Target bs={bs} (prompt_len={args.prompt_len}, ignore_eos=True) ===')
            evs = [threading.Event() for _ in range(bs)]
            stop_ev = threading.Event()
            all_ts: list[list[float]] = [[] for _ in range(bs)]
            errs: list[str] = []

            with concurrent.futures.ThreadPoolExecutor(max_workers=bs + 4) as pool:
                futs = [
                    pool.submit(
                        stream_req, proxy_url, prompts[i], args.max_tokens, args.temperature,
                        use_ukv_route, evs[i], stop_ev, all_ts[i], errs,
                    )
                    for i in range(bs)
                ]

                # Wait until all bs requests enter decode OR D hits capacity cap (d_waiting > 0 & stable for 15s)
                stable_cap_s = 0.0
                last_run = -1
                capacity_capped = False
                wait_deadline = time.monotonic() + 1200.0
                while time.monotonic() < wait_deadline:
                    arrived = sum(e.is_set() for e in evs)
                    try:
                        m = parse_metrics(d0_url)
                    except Exception:
                        time.sleep(2)
                        continue
                    d_run = int(round(m.get('vllm:num_requests_running', 0.0)))
                    d_wait = int(round(m.get('vllm:num_requests_waiting', 0.0)))
                    kv_u = m.get('vllm:kv_cache_usage_perc', 0.0)
                    if arrived >= bs and d_run >= bs and d_wait == 0:
                        log(args.tag, f'  [bs={bs}] Full batch active: d_run={d_run}, kv={kv_u:.3f}')
                        break
                    if d_wait > 0 and (d_run + d_wait) >= bs:
                        if d_run == last_run:
                            stable_cap_s += 1.0
                        else:
                            stable_cap_s = 0.0
                            last_run = d_run
                        if stable_cap_s >= 15.0:
                            capacity_capped = True
                            log(
                                args.tag,
                                f'  [bs={bs}] Capacity cap reached: d_run={d_run}, d_wait={d_wait}, '
                                f'arrived={arrived}, kv={kv_u:.3f}',
                            )
                            break
                    else:
                        stable_cap_s = 0.0
                        last_run = d_run
                    time.sleep(1.0)

                log(args.tag, f'  [bs={bs}] Stabilizing 5.0s before clean ITL window...')
                time.sleep(5.0)

                m0 = parse_metrics(d0_url)
                t0 = time.monotonic()
                time.sleep(args.measure_s)
                m1 = parse_metrics(d0_url)
                t1 = time.monotonic()
                stats = compute_stats(m0, m1, t0, t1, all_ts)
                stats['target_bs'] = bs
                stats['capacity_capped'] = capacity_capped
                stats['client_errors'] = len(errs)
                log(args.tag, f'  [bs={bs}] CLEAN METRICS: {stats}')

                # Capture torch.profiler timeline ONCE per server (avoid PyTorch/CUPTI 2nd-stop crash!)
                should_profile = (not profiled_once) and (bs == args.profile_bs or capacity_capped or bs == levels[-1])
                if stats['d_running'] > 0 and should_profile:
                    profiled_once = True
                    try:
                        log(args.tag, f'  [bs={bs}] Capturing torch.profiler for {args.profile_s}s...')
                        http_post_empty(f'{d0_url}/start_profile')
                        time.sleep(args.profile_s)
                        http_post_empty(f'{d0_url}/stop_profile')
                        time.sleep(5.0)
                        for dh in d_hosts:
                            ssh(
                                dh,
                                f'mkdir -p {prof_dir}/bs{bs} && '
                                f'find {prof_dir} -maxdepth 1 -type f \\( -name "*.pt.trace.json*" -o -name "*.json.gz" \\) '
                                f'-exec mv {{}} {prof_dir}/bs{bs}/ \\;',
                                timeout=60,
                            )
                        n_files = sum(
                            int(ssh(dh, f'ls -1 {prof_dir}/bs{bs} 2>/dev/null | wc -l').strip() or '0')
                            for dh in d_hosts
                        )
                        stats['torch_profile_dir'] = f'{prof_dir}/bs{bs}'
                        stats['torch_profile_files'] = n_files
                        log(args.tag, f'  [bs={bs}] Saved {n_files} torch.profiler trace file(s) to {prof_dir}/bs{bs}')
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
            for _ in range(120):
                try:
                    md = parse_metrics(d0_url)
                    if md.get('vllm:num_requests_running', 0) == 0 and md.get('vllm:num_requests_waiting', 0) == 0:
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
        if args.mode == 'ukv_hg18':
            ssh(args.host_a, f'touch {run_dir}/pair_ukv/STOP >/dev/null 2>&1 || true')
            time.sleep(3)
        cleanup_hosts(args.host_a, args.host_b)


if __name__ == '__main__':
    main()
