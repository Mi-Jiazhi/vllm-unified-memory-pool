#!/usr/bin/env python3
"""Fixed-BS 1P1D ITL sweep + torch.profiler benchmark on Cluster 2 (GLM-5.1-FP8 No-MTP).

Compares:
  - base2_tp8:      N6 Baseline (PP1xTP8, V2 Runner, FULL_DECODE_ONLY, u=0.93, nostore D)
  - base3_pp2:      Bridge Control (PP2xTP4, V1 Runner, UNIFIED_KV=0, 40,38, u=0.90, nostore D)
  - ukv_tier1_hg18: Latest UKV DP4+EP4 -> PP2xTP4 Tier 1 + hg18 (40,38, C4A=1, r=0.20, u_d=0.90)

All arms use identical workload:
  - prompt_len = 72000 (unique first ~128 tokens per request to prevent D prefix collapse)
  - ignore_eos = True, temperature = 0.6, max_tokens = 32768
  - 5s stabilize + 20s clean measurement window (NO profiler active)
  - Single torch.profiler capture at --profile-bs (default with_stack=False to avoid PP2 bubble distortion)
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
RUN_ROOT = f'{AGX}/runs4p4d/dsv32_1p1d_gate_20261124'
MODEL_PATH = (
    '/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V3.2/snapshots/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6'
)
MODEL = 'deepseek-v3.2'
VLLM_PY = '/dockerdata/ukv3m/venv_hk0118/bin/python'
HS_PY = '/dockerdata/.vllm_hisparse/bin/python'
UKV_TREE = f'{AGX}/diag_smcut:{AGX}/trees/kc1_glm_p16_dp4:{AGX}/trees/kc1_glm_p16_dp4_ext'
BASE3_TREE = f'{AGX}/trees/kc1_glm_p16_dp4:{AGX}/trees/kc1_glm_p16_dp4_ext'
HS_TREE = f'{AGX}/trees/hisparse_pp_pull'
HSRT = '/dockerdata/hisparse_run'

SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR',
    '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30', '-p', '36022',
]
SSH_OPT_STR = (
    '-o BatchMode=yes -o StrictHostKeyChecking=no '
    '-o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022'
)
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


def rsync_from(host: str, remote_path: str, local_dir: Path, timeout: float = 300.0) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    src = remote_path.rstrip('/') + '/*'
    subprocess.run(
        [
            'scp', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
            '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR',
            '-P', '36022', f'root@{host}:{src}', str(local_dir) + '/',
        ],
        capture_output=True, text=True, timeout=timeout,
    )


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


def http_post_empty(url: str, timeout: float = 180.0) -> str:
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


def cleanup_hosts(host_a: str, host_b: str) -> None:
    cmd = (
        '/tmp/killvllm.sh >/dev/null 2>&1 || true; '
        'ps -eo pid=,args= | awk -v me=$$ -v ha="' + host_a + '" -v hb="' + host_b + '" '
        '\'{pid=$1; $1=""; a=$0; '
        'if (pid != me && (a ~ /mooncake_client|mooncake_master|nvidia-cuda-mps|unified_kv_mps_worker/ '
        '|| ((a ~ /ukv_pair_proxy|mc_proxy/) && (index(a, ha) > 0 || index(a, hb) > 0)))) print pid}\' '
        '| xargs -r kill -9 2>/dev/null || true; '
        'rm -rf /tmp/ukv-mps /tmp/ukv-mps-dp* /tmp/ukv_nvls_* /dev/shm/ukv_* /dev/shm/hisparse_* 2>/dev/null || true'
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(lambda h: ssh(h, cmd, timeout=90), (host_a, host_b)))
    time.sleep(3)


def start_mps_host(host: str) -> None:
    mps_cmd = (
        'for r in 0 1 2 3; do '
        '  export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp$r/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp$r/log; '
        '  rm -rf /tmp/ukv-mps-dp$r; mkdir -p /tmp/ukv-mps-dp$r/pipe /tmp/ukv-mps-dp$r/log; '
        '  (setsid nvidia-cuda-mps-control -d < /dev/null > /dev/null 2>&1 &); '
        'done; '
        'for _ in 1 2 3 4 5 6 7 8 9 10; do '
        '  ok=1; for r in 0 1 2 3; do [ -e /tmp/ukv-mps-dp$r/pipe/control ] || ok=0; done; '
        '  [ "$ok" = 1 ] && { echo "MPS_OK"; exit 0; }; sleep 1; '
        'done; echo "MPS_TIMEOUT"; exit 1'
    )
    out = ssh(host, mps_cmd, timeout=45).strip()
    if 'MPS_OK' not in out:
        raise RuntimeError(f'start_mps_host({host}) failed: {out!r}')


def start_mooncake_store(
    host_a: str,
    host_b: str,
    py_bin: str,
    remote_log_dir: str,
    cfg_path: str,
    rpc_port: int = 50051,
    pool_gb: int = 256,
    tag: str = '',
) -> None:
    mc_dir = ssh(
        host_a,
        f'{py_bin} -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))"',
    ).strip()
    if not mc_dir:
        raise RuntimeError(f'Cannot find mooncake dir on {host_a} using {py_bin}')
    for h in (host_a, host_b):
        cfg = json.dumps({
            'mode': 'standalone-store',
            'metadata_server': 'P2PHANDSHAKE',
            'master_server_address': f'{host_a}:{rpc_port}',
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
        f'(setsid nohup {mc_dir}/mooncake_master --rpc_address {host_a} --rpc_port {rpc_port} '
        f'--default_kv_lease_ttl 60000 '
        f'> {remote_log_dir}/store/mc_master.log 2>&1 < /dev/null &)',
    )
    for _ in range(60):
        if port_open(host_a, rpc_port):
            break
        time.sleep(1)
    else:
        raise RuntimeError(f'mooncake_master did not start on {host_a}:{rpc_port}')

    pool_port = int(ssh(
        host_a,
        f'{py_bin} -c "'
        f'import socket\n'
        f'for p in range(50052, 50060):\n'
        f'  s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n'
        f'  try:\n'
        f'    s.bind((\'{host_a}\', p)); s.close(); print(p); break\n'
        f'  except OSError:\n'
        f'    s.close()\n'
        f'"',
    ).strip() or '50052')
    ssh(
        host_a,
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; '
        f'export MC_MAX_MR_SIZE=1073741824; '
        f'(setsid nohup {mc_dir}/mooncake_client '
        f'--host {host_a} --port {pool_port} --master_server_address {host_a}:{rpc_port} '
        f'--metadata_server P2PHANDSHAKE --protocol rdma '
        f'--device_names {DEVS_8NIC} --global_segment_size "{pool_gb} GB" '
        f'> {remote_log_dir}/store/mc_client.log 2>&1 < /dev/null &)',
    )
    for _ in range(600):
        if port_open(host_a, pool_port):
            log(tag, f'MooncakeStore ({pool_gb}GB) READY on {host_a}:{pool_port}')
            time.sleep(3)
            return
        time.sleep(1)
    raise RuntimeError(f'mooncake_client did not start on {host_a}:{pool_port}')


def make_prof_cfg(remote_prof_dir: str, with_stack: bool) -> str:
    return json.dumps({
        'profiler': 'torch',
        'torch_profiler_dir': remote_prof_dir,
        'torch_profiler_with_stack': with_stack,
        'torch_profiler_use_gzip': True,
    }, separators=(',', ':'))


def launch_base2_tp8(
    host_a: str,
    host_b: str,
    remote_log_dir: str,
    remote_prof_dir: str,
    with_stack: bool,
    tag: str,
    model_path: str = MODEL_PATH,
    mem_util: float = 0.0,
) -> tuple[list[str], str, list[str]]:
    """Exact N6 Base2 TP8 No-MTP (u=0.93, V2 Runner, FULL_DECODE_ONLY, nostore D)."""
    p_u = mem_util if mem_util > 0 else 0.90
    d_u = mem_util if mem_util > 0 else 0.93
    pool_gb = 64 if mem_util > 0 else 96
    start_mooncake_store(
        host_a, host_b, HS_PY, remote_log_dir, '/tmp/mooncake_12n.json',
        rpc_port=50051, pool_gb=pool_gb, tag=tag,
    )
    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT '
        f'VLLM_PREFIX_CACHE_RETENTION_INTERVAL; '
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
        f'VLLM_HUMMING_MOE_GEMM_TYPE=indexed '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all '
        f'UCX_NET_DEVICES={UCX_8NIC}; '
    )
    p_kv = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":'
        '{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},'
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'
    )
    d_kv = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":'
        '{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}]}}'
    )
    d_comp = json.dumps({
        'mode': 0,
        'cudagraph_mode': 'FULL_DECODE_ONLY',
        'cudagraph_capture_sizes': [1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40, 48, 64],
    }, separators=(',', ':'))
    prof_cfg = make_prof_cfg(remote_prof_dir, with_stack)

    p_cmd = (
        f'mkdir -p {remote_log_dir} && {common_env}'
        f'export VLLM_HOST_IP="{host_a}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
        f'VLLM_NIXL_SIDE_CHANNEL_PORT=5559 VLLM_PORT=20000; '
        f'(setsid nohup {HS_PY} -m vllm.entrypoints.cli.main serve "{model_path}" '
        f'--served-model-name {MODEL} --trust-remote-code --reasoning-parser deepseek_v3 --tokenizer-mode deepseek_v32 '
        f'--kv-cache-dtype fp8_ds_mla --max-model-len 163840 --enable-chunked-prefill '
        f'--tensor-parallel-size 8 --seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8100 '
        f'--max-num-batched-tokens 8192 --enable-prefix-caching --gpu-memory-utilization {p_u} '
        f'--max-num-seqs 128 --enforce-eager --moe-backend humming '
        f'--kv-transfer-config \'{p_kv}\' '
        f'> {remote_log_dir}/prefill.log 2>&1 < /dev/null &)'
    )
    d_cmd = (
        f'mkdir -p {remote_log_dir} {remote_prof_dir} && {common_env}'
        f'export VLLM_HOST_IP="{host_b}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_b}" '
        f'VLLM_NIXL_SIDE_CHANNEL_PORT=5659 VLLM_PORT=30000; '
        f'(setsid nohup {HS_PY} -m vllm.entrypoints.cli.main serve "{model_path}" '
        f'--served-model-name {MODEL} --trust-remote-code --reasoning-parser deepseek_v3 --tokenizer-mode deepseek_v32 '
        f'--kv-cache-dtype fp8_ds_mla --max-model-len 163840 --enable-chunked-prefill '
        f'--tensor-parallel-size 8 --seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8200 '
        f'--enable-prefix-caching --max-num-batched-tokens 2048 --moe-backend humming '
        f'--gpu-memory-utilization {d_u} --max-num-seqs 256 --watermark 0.05 '
        f'--distributed-executor-backend mp --compilation-config \'{d_comp}\' '
        f'--profiler-config \'{prof_cfg}\' '
        f'--kv-transfer-config \'{d_kv}\' '
        f'> {remote_log_dir}/decode.log 2>&1 < /dev/null &)'
    )
    ssh(host_a, p_cmd)
    ssh(host_b, d_cmd)
    return [f'http://{host_a}:8100'], f'http://{host_b}:8200', [host_b]


def launch_base3_pp2(
    host_a: str,
    host_b: str,
    remote_log_dir: str,
    remote_prof_dir: str,
    with_stack: bool,
    tag: str,
    model_path: str = MODEL_PATH,
    pp_partition: str = '31,30',
    mem_util: float = 0.0,
    extra_d_env: str = '',
    mtp: int = 0,
    served_model: str = MODEL,
    max_model_len: int = 163840,
    model_flags: str = '--reasoning-parser deepseek_v3 --tokenizer-mode deepseek_v32',
    d_max_cg_override: int = 0,
) -> tuple[list[str], str, list[str]]:
    """PP2xTP4 bridge control on kc1_glm_p16_dp4 with UNIFIED_KV=0 (+ optional BSI/MTP)."""
    u = mem_util if mem_util > 0 else 0.90
    pool_gb = 64 if mem_util > 0 else 256
    spec_flag = (
        f'--speculative-config \'{{"method":"mtp","num_speculative_tokens":{mtp},"draft_sample_method":"probabilistic"}}\' '
        if mtp > 0
        else ''
    )
    start_mooncake_store(
        host_a, host_b, VLLM_PY, remote_log_dir, '/tmp/mooncake_12n.json',
        rpc_port=50051, pool_gb=pool_gb, tag=tag,
    )
    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_PREFIX_CACHE_RETENTION_INTERVAL; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{BASE3_TREE}"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        f'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 '
        f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824 '
        f'VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax '
        f'VLLM_PP_LAYER_PARTITION={pp_partition} VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
        f'VLLM_HUMMING_MOE_GEMM_TYPE=indexed '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 '
        f'UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 '
        f'NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all '
        f'UCX_NET_DEVICES={UCX_8NIC}; '
    )
    p_kv = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":'
        '{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},'
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'
    )
    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
    d_max_cg = max(64, d_max_cg_override, 64 * (mtp + 1) if mtp > 0 else 64)
    cg_sizes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64]
    for sz in (72, 80, 88, 96, 112, 128):
        if sz <= d_max_cg:
            cg_sizes.append(sz)
    d_comp = json.dumps({
        'cudagraph_mode': 'FULL_AND_PIECEWISE',
        'cudagraph_capture_sizes': cg_sizes,
        'max_cudagraph_capture_size': max(cg_sizes),
    }, separators=(',', ':'))
    prof_cfg = make_prof_cfg(remote_prof_dir, with_stack)

    for rank, h in ((0, host_a), (1, host_b)):
        p_node = '--port 8100' if rank == 0 else '--headless'
        d_node = '--port 8200' if rank == 0 else '--headless'
        p_cmd = (
            f'mkdir -p {remote_log_dir} {remote_prof_dir} && {common_env}'
            f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
            f'VLLM_NIXL_SIDE_CHANNEL_PORT=5559; '
            f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{model_path}" '
            f'--served-model-name {served_model} --trust-remote-code {model_flags} '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len {max_model_len} --enable-chunked-prefill '
            f'{spec_flag}'
            f'--tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 0,1,2,3 '
            f'--distributed-executor-backend mp --nnodes 2 --node-rank {rank} '
            f'--master-addr {host_a} --master-port 29500 {p_node} '
            f'--seed 42 --no-enable-log-requests --host 0.0.0.0 '
            f'--max-num-batched-tokens 8192 --enable-prefix-caching --gpu-memory-utilization {u} '
            f'--max-num-seqs 128 --enforce-eager --moe-backend humming '
            f'--kv-transfer-config \'{p_kv}\' '
            f'> {remote_log_dir}/prefill_pp{rank}.log 2>&1 < /dev/null &)'
        )
        d_cmd = (
            f'mkdir -p {remote_log_dir} {remote_prof_dir} && {common_env}'
            f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
            f'VLLM_NIXL_SIDE_CHANNEL_PORT=5659 '
            f'VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1 {extra_d_env}; '
            f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{model_path}" '
            f'--served-model-name {served_model} --trust-remote-code {model_flags} '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len {max_model_len} --enable-chunked-prefill '
            f'{spec_flag}'
            f'--tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 4,5,6,7 '
            f'--distributed-executor-backend mp --nnodes 2 --node-rank {rank} '
            f'--master-addr {host_a} --master-port 29600 {d_node} '
            f'--seed 42 --no-enable-log-requests --host 0.0.0.0 '
            f'--enable-prefix-caching --max-num-batched-tokens 2048 --max-num-seqs 256 '
            f'--gpu-memory-utilization {u} --watermark 0.05 --moe-backend humming '
            f'--compilation-config \'{d_comp}\' '
            f'--profiler-config \'{prof_cfg}\' '
            f'--kv-transfer-config \'{d_kv}\' '
            f'> {remote_log_dir}/decode_pp{rank}.log 2>&1 < /dev/null &)'
        )
        ssh(h, p_cmd)
        ssh(h, d_cmd)
    return [f'http://{host_a}:8100'], f'http://{host_a}:8200', [host_a, host_b]


def launch_ukv_tier1_hg18(
    host_a: str,
    host_b: str,
    remote_log_dir: str,
    remote_prof_dir: str,
    with_stack: bool,
    tag: str,
    ratio: float = 0.20,
    p_util: float = 0.94,
    d_util: float = 0.90,
    p0p1: bool = False,
    persistent_ctas: int = 1,
    model_path: str = MODEL_PATH,
    pp_partition: str = '31,30',
    mem_util: float = 0.0,
    extra_d_env: str = '',
    nvls: bool = False,
    smcut_reserve: int = -1,
    smcut_cublas_factor: int = 2,
    extra_p_env: str = '',
    d_watermark: float = 0.05,
    nvls_leader_only: bool = False,
    staging_max_decode_rows: int = 64,
    d_max_cg_override: int = 0,
    mtp: int = 0,
    served_model: str = MODEL,
    max_model_len: int = 163840,
    model_flags: str = '--reasoning-parser deepseek_v3 --tokenizer-mode deepseek_v32',
) -> tuple[list[str], str, list[str]]:
    """Exact UKV DP4+EP4 -> PP2xTP4 Tier 1 + hg18 (+ optional P0/P1 / NVLS / BSI / MTP)."""
    spec_flag = (
        f'--speculative-config \'{{"method":"mtp","num_speculative_tokens":{mtp},"draft_sample_method":"probabilistic"}}\' '
        if mtp > 0
        else ''
    )
    if mem_util > 0:
        p_util = mem_util
        d_util = mem_util
    pool_gb = 64 if mem_util > 0 else 384
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(start_mps_host, (host_a, host_b)))
    start_mooncake_store(
        host_a, host_b, VLLM_PY, remote_log_dir, '/tmp/mooncake_dp4.json',
        rpc_port=50061, pool_gb=pool_gb, tag=tag,
    )

    if smcut_reserve >= 0:
        p_reserved_sms = smcut_reserve
    elif nvls:
        p_reserved_sms = max(4, persistent_ctas)
    else:
        p_reserved_sms = max(4, 4 * persistent_ctas)
    nvls_env = (
        f'UNIFIED_KV_NVLS_MULTICAST=1 UNIFIED_KV_NVLS_CTAS={persistent_ctas} '
        f'UNIFIED_KV_NVLS_GATHER_GRACE_US=100 '
        f'UNIFIED_KV_NVLS_LEADER_ONLY={1 if nvls_leader_only else 0} '
        if nvls
        else 'UNIFIED_KV_NVLS_MULTICAST=0 UNIFIED_KV_NVLS_LEADER_ONLY=0 '
    )
    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_KV_CACHE_LAYOUT VLLM_PREFIX_CACHE_RETENTION_INTERVAL; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{UKV_TREE}"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        f'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 '
        f'VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 '
        f'VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'VLLM_PP_LAYER_PARTITION={pp_partition} VLLM_PP_EXTRA_INFLIGHT_BATCHES=1 VLLM_PP_ASYNC_METADATA=1 '
        f'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 '
        f'NIXL_BACKEND=UCX UCX_NET_DEVICES=bond1 '
        f'UNIFIED_KV=1 UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16 UNIFIED_KV_RESIDENT_PAGE_RATIO={ratio} '
        f'UNIFIED_KV_WARM_POLICY=score_topk UNIFIED_KV_WARM_PAGE_BUDGET=0 UNIFIED_KV_REQUIRE_HANDOFF=1 '
        f'UNIFIED_KV_CONSERVE_POOL=1 UNIFIED_KV_PEER_FETCH=1 UNIFIED_KV_PEER_FETCH_ROW_ENGINE=auto '
        f'UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=1 '
        f'UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK=1 UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1 '
        f'UNIFIED_KV_STORE_SKIP_LOADED_PREFIX=1 UNIFIED_KV_FIT_CHUNKS_TO_KV=1 '
        f'UNIFIED_KV_PERSISTENT_CTAS={persistent_ctas} UNIFIED_KV_ROW_METADATA_MAX_BYTES=125829120 '
        f'{nvls_env}'
        f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False; '
    )

    p_urls = []
    for r in range(4):
        port = 8100 + r
        side_port = 5559 + r
        ctrl_port = 29650 + r * 4
        cmd_port = 29651 + r * 4
        lookup_port = 11 + r
        p_urls.append(f'http://{host_a}:{port}')
        p_kv = json.dumps({
            'kv_connector': 'MultiConnector',
            'kv_role': 'kv_producer',
            'kv_connector_extra_config': {
                'connectors': [
                    {'kv_connector': 'NixlConnector', 'kv_role': 'kv_producer'},
                    {
                        'kv_connector': 'MooncakeStoreConnector',
                        'kv_role': 'kv_both',
                        'kv_connector_extra_config': {
                            'save_on_finalize': True,
                            'lookup_rpc_port': lookup_port,
                        },
                    },
                ],
            },
        }, separators=(',', ':'))
        for node_rank, h in ((0, host_a), (1, host_b)):
            global_node_rank = r * 2 + node_rank
            node_flags = f'--port {port}' if node_rank == 0 else '--headless'
            p_cmd = (
                f'mkdir -p {remote_log_dir} {remote_prof_dir} && {common_env}'
                f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
                f'VLLM_NIXL_SIDE_CHANNEL_PORT={side_port} '
                f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_dp4.json MC_MAX_MR_SIZE=1073741824 '
                f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS={p_reserved_sms} SMCUT_RESERVE={p_reserved_sms} SMCUT_CUBLAS_FACTOR={smcut_cublas_factor} {extra_p_env} '
                f'VLLM_DP_MASTER_IP="{host_a}" VLLM_DP_MASTER_PORT=29560 '
                f'VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
                f'UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=1 UNIFIED_KV_STORE_EXPORT=1 '
                f'UNIFIED_KV_PRODUCER_C4A_PERMUTE=1 UNIFIED_KV_C4A_PERMUTE_KEYS=evict '
                f'UNIFIED_KV_CTRL_CHANNEL=1 UNIFIED_KV_CTRL_PORT={ctrl_port} UNIFIED_KV_CMD_PORT={cmd_port} '
                f'UNIFIED_KV_ASYNC_STEP_REPORT=1 VLLM_ENGINE_SCHEDULE_AHEAD=0 '
                f'VLLM_PP_EXTRA_INFLIGHT_BATCHES=0 '
                f'UNIFIED_KV_DRAIN_BEFORE_SCHEDULE=0 '
                f'UNIFIED_KV_LOAD_LOOKAHEAD_STEPS=4 '
                f'UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE=1 '
                f'UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS=1024 '
                f'UNIFIED_KV_LATE_RECV_POLL=1 '
                f'UNIFIED_KV_STORE_LOOKUP_PREFETCH=1 '
                f'VLLM_MOONCAKE_LOAD_RECV_THREADS=4 '
                f'UNIFIED_KV_POST_DISPATCH=promote_keys,restore_keys,frees,swap_block_keys,evict_c4a_keys '
                f'UNIFIED_KV_PRODUCER_SJF=1 UNIFIED_KV_PRODUCER_SJF_AGING_TOK_S=4096.0 '
                f'VLLM_DP_PP_SYNC_BATCH_QUEUE=1 VLLM_PP_MAX_PENDING_SENDS=2 '
                f'SPARSE_ATTN_INDEXER_DECODE_GRAPH=0; '
                f'export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp{r}/pipe '
                f'CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp{r}/log; '
                f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{model_path}" '
                f'--served-model-name {served_model} --trust-remote-code {model_flags} '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len {max_model_len} '
                f'{spec_flag}'
                f'--max-num-batched-tokens 4096 --enable-chunked-prefill '
                f'--enable-prefix-caching --gpu-memory-utilization {p_util} --max-num-seqs 128 '
                f'--enforce-eager --no-async-scheduling --seed 42 --no-enable-log-requests '
                f'--host 0.0.0.0 {node_flags} '
                f'--pipeline-parallel-size 2 --tensor-parallel-size 1 '
                f'--data-parallel-size 4 --data-parallel-size-local 1 '
                f'--data-parallel-rank {r} '
                f'--data-parallel-address {host_a} --data-parallel-rpc-port 29550 '
                f'--enable-expert-parallel --moe-backend humming '
                f'--distributed-executor-backend mp '
                f'--nnodes 8 --node-rank {global_node_rank} '
                f'--master-addr {host_a} --master-port 29510 '
                f'--device-ids {r} '
                f'--kv-transfer-config \'{p_kv}\' '
                f'> {remote_log_dir}/prefill_dp{r}_pp{node_rank}.log 2>&1 < /dev/null &)'
            )
            ssh(h, p_cmd)
        time.sleep(1.0)

    eff_cg_cap = max(d_max_cg_override, 64 * (mtp + 1) if mtp > 0 else 64)
    if eff_cg_cap > 64:
        cg_sizes = list(range(1, 45)) + [48, 52, 56, 60, 64]
        for sz in (72, 80, 88, 96, 112, 128):
            if sz <= eff_cg_cap:
                cg_sizes.append(sz)
        d_max_cg = max(cg_sizes)
    else:
        cg_sizes = (
            list(range(1, 37)) + [40, 44, 48, 52, 56, 60, 64]
            if p0p1
            else [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64]
        )
        d_max_cg = 64
    d_comp = json.dumps({
        'cudagraph_mode': 'FULL_AND_PIECEWISE',
        'cudagraph_capture_sizes': cg_sizes,
        'max_cudagraph_capture_size': d_max_cg,
    }, separators=(',', ':'))
    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"num_threads":0,"enable_prog_thread":false}}'
    prof_cfg = make_prof_cfg(remote_prof_dir, with_stack)
    p0p1_d_env = (
        'UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=1 '
        'UNIFIED_KV_PP_STACKED_BLOCK_TABLE_SHADOW=1 '
        'UNIFIED_KV_TOKEN_ROWS_MULTI_CTA=1 '
        if p0p1
        else 'UNIFIED_KV_PP_BLOCK_TABLE_SHADOW=0 UNIFIED_KV_PP_STACKED_BLOCK_TABLE_SHADOW=0 UNIFIED_KV_TOKEN_ROWS_MULTI_CTA=0 '
    )
    for node_rank, h in ((0, host_a), (1, host_b)):
        node_flags = '--port 8200' if node_rank == 0 else '--headless'
        d_cmd = (
            f'mkdir -p {remote_log_dir} {remote_prof_dir} && {common_env}'
            f'unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; '
            f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
            f'VLLM_NIXL_SIDE_CHANNEL_PORT=5659 '
            f'VLLM_HUMMING_MOE_GEMM_TYPE=indexed VLLM_HUMMING_MOE_RESERVED_SMS=0 SMCUT_RESERVE=0 '
            f'UNIFIED_KV_ROLE=consumer UNIFIED_KV_PAGE_PLACEMENT=worker '
            f'UNIFIED_KV_PRODUCER_APC=0 UNIFIED_KV_PREFIX_CACHE_RATIO=0 '
            f'UNIFIED_KV_CTRL_CHANNEL=0 UNIFIED_KV_CTRL_PORT=0 UNIFIED_KV_CMD_PORT=0 '
            f'UNIFIED_KV_POLL_NOTIFS_WHILE_BUSY=0 UNIFIED_KV_ASYNC_STEP_REPORT=0 VLLM_ENGINE_SCHEDULE_AHEAD=0 '
            f'VLLM_V1_PP_DECODE_CADENCE=1 VLLM_LAYOUT_GRAPH_MAX_LAYOUTS=24 '
            f'UNIFIED_KV_STAGING_ADDRESSING=token UNIFIED_KV_EVICTION_POLICY=hot '
            f'UNIFIED_KV_TOKEN_BUFFER_SLOTS=1024 '
            f'UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1 UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT=0 '
            f'UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=42 '
            f'UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=192 UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=7680 '
            f'UNIFIED_KV_STAGING_MAX_DECODE_ROWS={staging_max_decode_rows} UNIFIED_KV_STAGING_PARTITIONS=12 '
            f'UNIFIED_KV_FULL_CUDAGRAPH_DECODE=1 UNIFIED_KV_MLA_GRAPH_FRONT=1 '
            f'UNIFIED_KV_TOKEN_FUSED_PUBLISH=1 UNIFIED_KV_NIXL_COALESCE_REGIONS=1 '
            f'VLLM_NIXL_ENABLE_PROG_THREAD=0 '
            f'UNIFIED_KV_NIXL_BG_PULL_THREAD=1 UNIFIED_KV_WARM_WHOLE_FRAME_GROUPS=0 '
            f'UNIFIED_KV_WARM_FRAME_CHUNK=256 '
            f'UNIFIED_KV_WARM_READ_CHUNK=2048 '
            f'UNIFIED_KV_WARM_MAX_INFLIGHT_HANDLES=2 '
            f'UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=1 '
            f'UNIFIED_KV_NIXL_BG_BUILD_DESCS=1 '
            f'UNIFIED_KV_MAX_NEW_REQS_PER_DECODE_STEP=2 '
            f'UNIFIED_KV_NIXL_NONBLOCK_NOTIF_POLL=1 '
            f'{p0p1_d_env} {extra_d_env}; '
            f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{model_path}" '
            f'--served-model-name {served_model} --trust-remote-code {model_flags} '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len {max_model_len} '
            f'{spec_flag}'
            f'--max-num-batched-tokens 2048 --enable-chunked-prefill '
            f'--no-enable-prefix-caching --gpu-memory-utilization {d_util} '
            f'--max-num-seqs 128 --watermark {d_watermark} --seed 42 --no-enable-log-requests '
            f'--host 0.0.0.0 {node_flags} '
            f'--pipeline-parallel-size 2 --tensor-parallel-size 4 '
            f'--distributed-executor-backend mp '
            f'--nnodes 2 --node-rank {node_rank} '
            f'--master-addr {host_a} --master-port 29710 '
            f'--device-ids 4,5,6,7 --moe-backend humming '
            f'--compilation-config \'{d_comp}\' '
            f'--profiler-config \'{prof_cfg}\' '
            f'--kv-transfer-config \'{d_kv}\' '
            f'> {remote_log_dir}/decode_pp{node_rank}.log 2>&1 < /dev/null &)'
        )
        ssh(h, d_cmd)
    return p_urls, f'http://{host_a}:8200', [host_a, host_b]


def build_base_body(rng: random.Random, length: int, p0_url: str) -> list[int]:
    lines = [
        f'通用背景数据记录{i}：编号{i}样本的标签属性为{rng.choice(COLORS)}，数值权重{(i * 17) % 97}。'
        for i in range(6000)
    ]
    toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {'model': MODEL, 'messages': [{'role': 'user', 'content': '\n'.join(lines)}], 'add_generation_prompt': False},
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
        {'model': MODEL, 'messages': [{'role': 'user', 'content': tail_txt}], 'add_generation_prompt': True},
    ))['tokens'][1:]
    body_need = max(0, total_len - len(head_toks) - len(tail_toks))
    return (head_toks + base_body[:body_need] + tail_toks)[:total_len]


def stream_req(
    proxy_url: str,
    tokens: list[int],
    max_tokens: int,
    temperature: float,
    route_header: str | None,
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
    if route_header is not None:
        headers['X-PD-Route'] = route_header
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
                    if choice.get('text'):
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
            'vllm:num_requests_running',
            'vllm:num_requests_waiting',
            'vllm:kv_cache_usage_perc',
            'vllm:num_preemptions_total',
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
    p_kvs: list[float],
    t0: float,
    t1: float,
    all_ts: list[list[float]],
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
                if gap_ms > 5.0:
                    step_gaps.append(gap_ms)

    return {
        'd_running': round(d_run, 2),
        'd_waiting': round(d_wait, 2),
        'd_kv_usage': round(m1.get('vllm:kv_cache_usage_perc', 0.0), 4),
        'p_kv_usages': [round(x, 4) for x in p_kvs],
        'p_kv_usage_mean': round(sum(p_kvs) / max(1, len(p_kvs)), 4),
        'preemptions_in_win': int(round(preempt)),
        'server_gen_tok_s': round(gen_tps, 1),
        'itl_mean_ms': round(itl_mean_ms, 2),
        'itl_p50_ms': round(percentile(step_gaps, 0.50), 2),
        'itl_p90_ms': round(percentile(step_gaps, 0.90), 2),
        'itl_p99_ms': round(percentile(step_gaps, 0.99), 2),
        'window_s': round(dt, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['base2_tp8', 'base3_pp2', 'ukv_tier1_hg18'])
    ap.add_argument('--host-a', required=True)
    ap.add_argument('--host-b', required=True)
    ap.add_argument('--proxy-port', type=int, required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--prompt-len', type=int, default=72000)
    ap.add_argument('--levels', default='2,4,6,8')
    ap.add_argument('--measure-s', type=float, default=20.0)
    ap.add_argument('--profile-s', type=float, default=1.5)
    ap.add_argument('--profile-bs', type=int, default=8)
    ap.add_argument('--with-stack', action='store_true')
    ap.add_argument('--no-profile', action='store_true')
    ap.add_argument('--max-tokens', type=int, default=32768)
    ap.add_argument('--temperature', type=float, default=0.6)
    ap.add_argument('--skip-initial-cleanup', action='store_true')
    ap.add_argument('--p0p1', action='store_true')
    ap.add_argument('--persistent-ctas', type=int, default=1)
    ap.add_argument('--accuracy-check', action='store_true')
    ap.add_argument('--model-path', default=MODEL_PATH)
    ap.add_argument('--pp-partition', default='31,30')
    ap.add_argument('--run-root', default=RUN_ROOT)
    ap.add_argument('--mem-util', type=float, default=0.0)
    ap.add_argument('--skip-qa-assert', action='store_true')
    ap.add_argument('--extra-d-env', default='')
    ap.add_argument('--extra-p-env', default='')
    ap.add_argument('--nvls', action='store_true')
    ap.add_argument('--nvls-leader-only', action='store_true')
    ap.add_argument('--smcut-reserve', type=int, default=-1)
    ap.add_argument('--smcut-cublas-factor', type=int, default=2)
    ap.add_argument('--ratio', type=float, default=0.20)
    ap.add_argument('--p-util', type=float, default=0.94)
    ap.add_argument('--d-util', type=float, default=0.90)
    ap.add_argument('--d-watermark', type=float, default=0.05)
    ap.add_argument('--staging-max-decode-rows', type=int, default=64)
    ap.add_argument('--d-max-cg', type=int, default=0)
    ap.add_argument('--mtp', type=int, default=0)
    ap.add_argument('--profile-levels', default='')
    ap.add_argument('--model-family', default='dsv32', choices=['dsv32', 'glm51'])
    args = ap.parse_args()

    global MODEL
    if args.model_family == 'glm51':
        MODEL = 'glm-5.1'
        if args.model_path == MODEL_PATH:
            args.model_path = (
                '/dockerdata/.cache/huggingface/hub/'
                'models--zai-org--GLM-5.1-FP8/snapshots/'
                'f396cf805182f4ca10fa675e1a99815b3ca384db'
            )
        if args.pp_partition == '31,30':
            args.pp_partition = '40,38'
        max_model_len = 202752
        model_flags = '--reasoning-parser glm45'
    else:
        MODEL = 'deepseek-v3.2'
        max_model_len = 163840
        model_flags = '--reasoning-parser deepseek_v3 --tokenizer-mode deepseek_v32'

    profile_levels = (
        {int(x) for x in args.profile_levels.split(',') if x.strip()}
        if args.profile_levels.strip()
        else {args.profile_bs}
    )

    run_dir = Path(args.run_root) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    remote_log_dir = f'/tmp/c2_bench_{args.tag}/logs'
    remote_prof_dir = f'/tmp/c2_bench_{args.tag}/torch_profile'
    levels = [int(x) for x in args.levels.split(',') if x.strip()]

    if not args.skip_initial_cleanup:
        log(args.tag, f'Cleaning {args.host_a} and {args.host_b}...')
        cleanup_hosts(args.host_a, args.host_b)

    for h in (args.host_a, args.host_b):
        ssh(h, f'rm -rf /tmp/c2_bench_{args.tag} && mkdir -p {remote_log_dir} {remote_prof_dir}')

    front = None
    front_log = None
    d_hosts: list[str] = []
    try:
        log(args.tag, f'Launching mode={args.mode} (with_stack={args.with_stack}) on {args.host_a} + {args.host_b}...')
        if args.mode == 'base2_tp8':
            p_urls, d0_url, d_hosts = launch_base2_tp8(
                args.host_a, args.host_b, remote_log_dir, remote_prof_dir, args.with_stack, args.tag,
                model_path=args.model_path, mem_util=args.mem_util,
            )
            front_cmd = [
                HS_PY, f'{SCRIPTS12N}/mc_proxy.py',
                '--port', str(args.proxy_port),
                '--prefiller-hosts', args.host_a, '--prefiller-ports', '8100',
                '--decoder-hosts', args.host_b, '--decoder-ports', '8200',
                '--prefiller-bootstrap-ports', '8998',
                '--prefill-routing', 'session', '--decode-routing', 'least_loaded',
                '--pd-protocol', 'nixl',
            ]
        elif args.mode == 'base3_pp2':
            p_urls, d0_url, d_hosts = launch_base3_pp2(
                args.host_a, args.host_b, remote_log_dir, remote_prof_dir, args.with_stack, args.tag,
                model_path=args.model_path, pp_partition=args.pp_partition, mem_util=args.mem_util,
                extra_d_env=args.extra_d_env, mtp=args.mtp, served_model=MODEL,
                max_model_len=max_model_len, model_flags=model_flags,
                d_max_cg_override=args.d_max_cg,
            )
            front_cmd = [
                VLLM_PY, f'{SCRIPTS12N}/mc_proxy.py',
                '--port', str(args.proxy_port),
                '--prefiller-hosts', args.host_a, '--prefiller-ports', '8100',
                '--decoder-hosts', args.host_a, '--decoder-ports', '8200',
                '--prefiller-bootstrap-ports', '8998',
                '--prefill-routing', 'session', '--decode-routing', 'least_loaded',
                '--pd-protocol', 'nixl',
            ]
        else:
            p_urls, d0_url, d_hosts = launch_ukv_tier1_hg18(
                args.host_a, args.host_b, remote_log_dir, remote_prof_dir, args.with_stack, args.tag,
                ratio=args.ratio, p_util=args.p_util, d_util=args.d_util,
                p0p1=args.p0p1, persistent_ctas=args.persistent_ctas,
                model_path=args.model_path, pp_partition=args.pp_partition, mem_util=args.mem_util,
                extra_d_env=args.extra_d_env,
                nvls=args.nvls, smcut_reserve=args.smcut_reserve,
                smcut_cublas_factor=args.smcut_cublas_factor,
                extra_p_env=args.extra_p_env,
                d_watermark=args.d_watermark,
                nvls_leader_only=args.nvls_leader_only,
                staging_max_decode_rows=args.staging_max_decode_rows,
                d_max_cg_override=args.d_max_cg,
                mtp=args.mtp, served_model=MODEL,
                max_model_len=max_model_len, model_flags=model_flags,
            )
            front_cmd = [
                VLLM_PY, f'{SCRIPTS3M}/ukv_pair_proxy_rs.py',
                '--host', '0.0.0.0', '--port', str(args.proxy_port),
                '--prefiller-hosts', args.host_a, args.host_a, args.host_a, args.host_a,
                '--prefiller-ports', '8100', '8101', '8102', '8103',
                '--decoder-hosts', args.host_a, '--decoder-ports', '8200',
                '--prefillers-per-decoder', '4',
                '--pair-decode', '--token-aware-least-loaded',
                '--decode-token-soft-cap', '15000000',
                '--dp-kv-token-soft-cap', '5000000',
                '--forward-prompt-token-ids',
            ]

        log(args.tag, f'Waiting for P ({p_urls}) and D ({d0_url}) health...')
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(p_urls) + 1) as pool:
            list(pool.map(lambda u: wait_http_health(u, 2400, args.tag), p_urls + [d0_url]))
        log(args.tag, f'All endpoints READY! Starting proxy on :{args.proxy_port}...')

        # Record P & D startup KV capacities
        caps = {}
        for h in sorted(set([args.host_a, args.host_b])):
            caps[h] = ssh(
                h,
                f'grep -h -E "Available KV cache memory|GPU KV cache size|Unified KV producer C4A|CUDA graph capturing" {remote_log_dir}/*.log 2>/dev/null | head -n 40 || true',
            ).strip().splitlines()
        log(args.tag, f'Startup capacities: {caps}')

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

        if args.mode == 'ukv_tier1_hg18':
            log(args.tag, 'Running 4-DP short warmup handshake (initializes all 16 persistent TMA peer-fetch engines)...')
            for r in range(len(p_urls)):
                resp = json.loads(http_req(
                    f'{proxy_url}/v1/chat/completions',
                    {
                        'model': MODEL,
                        'messages': [{'role': 'user', 'content': 'Compute 19 * 27. Reply with just the number.'}],
                        'max_tokens': 256,
                        'temperature': 0.0,
                        'stream': False,
                    },
                    {'X-PD-Route': f'{r},0'},
                    timeout=300.0,
                ))
                msg = resp['choices'][0]['message']
                txt = (msg.get('content') or '') + (msg.get('reasoning') or '') + (msg.get('reasoning_content') or '')
                if not args.skip_qa_assert:
                    assert '513' in txt, f'Short QA failed on dp{r}: {txt[:200]!r}'
                log(args.tag, f'  dp{r} -> D handshake OK (qa_checked={not args.skip_qa_assert})')
            if args.accuracy_check:
                log(args.tag, 'Running 4-DP 10K needle recall accuracy check...')
                rng_acc = random.Random(2026)
                for r in range(len(p_urls)):
                    code = f'UKV-P0P1-{r}-{rng_acc.randint(10000, 99999)}'
                    filler = [f'第{i}条记录：状态={COLORS[i % len(COLORS)]}，数值={(i * 13) % 89}。' for i in range(420)]
                    prompt = '\n'.join(filler[:210] + [f'重要密钥：本段文本的唯一验证码是 {code} 。'] + filler[210:]) + '\n请问文本中提到的唯一验证码是什么？只回答验证码。'
                    resp = json.loads(http_req(
                        f'{proxy_url}/v1/chat/completions',
                        {
                            'model': MODEL,
                            'messages': [{'role': 'user', 'content': prompt}],
                            'max_tokens': 512,
                            'temperature': 0.0,
                            'stream': False,
                        },
                        {'X-PD-Route': f'{r},0'},
                        timeout=300.0,
                    ))
                    msg = resp['choices'][0]['message']
                    txt = (msg.get('content') or '') + (msg.get('reasoning') or '') + (msg.get('reasoning_content') or '')
                    assert code in txt, f'10K needle FAILED on dp{r}: expected {code}, got {txt[:250]!r}'
                    log(args.tag, f'  dp{r} 10K needle ({code}) PASS')

                log(args.tag, 'Running concurrent bs=4 10K needle recall accuracy check (exercises Batch-Split Indexer)...')
                def _run_concurrent_needle(idx: int) -> str:
                    code = f'UKV-BSI-{idx}-{10000 + idx * 1731}'
                    filler = [f'第{i}条记录：状态={COLORS[(i + idx) % len(COLORS)]}，数值={(i * 13 + idx) % 89}。' for i in range(420)]
                    prompt = '\n'.join(filler[:210] + [f'重要密钥：本段文本的唯一验证码是 {code} 。'] + filler[210:]) + '\n请问文本中提到的唯一验证码是什么？只回答验证码。'
                    resp = json.loads(http_req(
                        f'{proxy_url}/v1/chat/completions',
                        {
                            'model': MODEL,
                            'messages': [{'role': 'user', 'content': prompt}],
                            'max_tokens': 512,
                            'temperature': 0.0,
                            'stream': False,
                        },
                        {'X-PD-Route': f'{idx % len(p_urls)},0'},
                        timeout=300.0,
                    ))
                    msg = resp['choices'][0]['message']
                    txt = (msg.get('content') or '') + (msg.get('reasoning') or '') + (msg.get('reasoning_content') or '')
                    assert code in txt, f'Concurrent 10K needle FAILED on req {idx}: expected {code}, got {txt[:250]!r}'
                    return code
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as npool:
                    codes = list(npool.map(_run_concurrent_needle, range(4)))
                log(args.tag, f'  Concurrent bs=4 10K needles PASS: {codes}')

        rng = random.Random(42)
        log(args.tag, f'Tokenizing {max(levels)} unique {args.prompt_len}-token prompts...')
        base_body = build_base_body(rng, args.prompt_len, p_urls[0])
        prompts = [
            build_unique_prompt(i, rng, base_body, args.prompt_len, p_urls[0])
            for i in range(max(levels))
        ]

        results = {
            'tag': args.tag,
            'mode': args.mode,
            'host_a': args.host_a,
            'host_b': args.host_b,
            'd_hosts': d_hosts,
            'prompt_len': args.prompt_len,
            'ignore_eos': True,
            'temperature': args.temperature,
            'with_stack': args.with_stack,
            'profile_bs': args.profile_bs,
            'capacities': caps,
            'levels': {},
        }

        warmed_cnt = 0
        profiled_once = False
        n_p = len(p_urls)

        def _prewarm_idx(idx: int) -> None:
            pu = p_urls[idx % n_p]
            http_req(
                f'{pu}/v1/completions',
                {'model': MODEL, 'prompt': prompts[idx], 'max_tokens': 1, 'temperature': 0.0, 'stream': False},
                timeout=900.0,
            )

        for bs in levels:
            if bs > warmed_cnt:
                log(args.tag, f'  Pre-warming prompts[{warmed_cnt}:{bs}] into P Mooncake Store ({n_p} P replicas)...')
                with concurrent.futures.ThreadPoolExecutor(max_workers=max(4, n_p * 2)) as wpool:
                    list(wpool.map(_prewarm_idx, range(warmed_cnt, bs)))
                warmed_cnt = bs
                log(args.tag, f'  Pre-warmed {warmed_cnt} prompts.')

            log(args.tag, f'=== Target bs={bs} (prompt_len={args.prompt_len}, ignore_eos=True) ===')
            evs = [threading.Event() for _ in range(bs)]
            stop_ev = threading.Event()
            all_ts: list[list[float]] = [[] for _ in range(bs)]
            errs: list[str] = []

            with concurrent.futures.ThreadPoolExecutor(max_workers=bs + 4) as pool:
                futs = []
                for i in range(bs):
                    rh = f'{i % n_p},0' if args.mode == 'ukv_tier1_hg18' else None
                    futs.append(
                        pool.submit(
                            stream_req, proxy_url, prompts[i], args.max_tokens, args.temperature,
                            rh, evs[i], stop_ev, all_ts[i], errs,
                        )
                    )

                stable_cap_s = 0.0
                last_run = -1
                capacity_capped = False
                wait_deadline = time.monotonic() + 1500.0
                while time.monotonic() < wait_deadline:
                    arrived = sum(e.is_set() for e in evs)
                    try:
                        m = parse_metrics(d0_url)
                        pms = [parse_metrics(u) for u in p_urls]
                    except Exception:
                        time.sleep(2)
                        continue
                    d_run = int(round(m.get('vllm:num_requests_running', 0.0)))
                    d_wait = int(round(m.get('vllm:num_requests_waiting', 0.0)))
                    p_wait = sum(int(round(pm.get('vllm:num_requests_waiting', 0.0))) for pm in pms)
                    d_kv = m.get('vllm:kv_cache_usage_perc', 0.0)
                    p_kv_max = max(pm.get('vllm:kv_cache_usage_perc', 0.0) for pm in pms)
                    if arrived >= bs and d_run >= bs and d_wait == 0:
                        log(args.tag, f'  [bs={bs}] Full batch active: d_run={d_run}, d_kv={d_kv:.3f}, p_kv_max={p_kv_max:.3f}')
                        break
                    if d_run > 0 and (d_kv >= 0.80 or p_kv_max >= 0.95) and (
                        (d_wait > 0 and (d_run + d_wait) >= bs) or (p_wait > 0 and p_kv_max >= 0.95)
                    ):
                        if d_run == last_run:
                            stable_cap_s += 1.0
                        else:
                            stable_cap_s = 0.0
                            last_run = d_run
                        if stable_cap_s >= 30.0:
                            capacity_capped = True
                            log(
                                args.tag,
                                f'  [bs={bs}] Capacity cap reached: d_run={d_run}, d_wait={d_wait}, '
                                f'p_wait={p_wait}, arrived={arrived}, d_kv={d_kv:.3f}, p_kv_max={p_kv_max:.3f}',
                            )
                            break
                    else:
                        stable_cap_s = 0.0
                        last_run = d_run
                    time.sleep(1.0)

                log(args.tag, f'  [bs={bs}] Stabilizing 5.0s before clean {args.measure_s}s ITL window...')
                time.sleep(5.0)

                m0 = parse_metrics(d0_url)
                t0 = time.monotonic()
                time.sleep(args.measure_s)
                m1 = parse_metrics(d0_url)
                t1 = time.monotonic()
                p_kvs = [parse_metrics(u).get('vllm:kv_cache_usage_perc', 0.0) for u in p_urls]
                stats = compute_stats(m0, m1, p_kvs, t0, t1, all_ts)
                stats['target_bs'] = bs
                stats['capacity_capped'] = capacity_capped
                stats['client_errors'] = len(errs)
                log(args.tag, f'  [bs={bs}] CLEAN METRICS: {stats}')

                should_profile = (not args.no_profile) and (
                    bs in profile_levels
                    or (not profiled_once and (capacity_capped or bs == levels[-1]))
                )
                if stats['d_running'] > 0 and should_profile:
                    profiled_once = True
                    try:
                        log(args.tag, f'  [bs={bs}] Capturing torch.profiler for {args.profile_s}s (with_stack={args.with_stack})...')
                        for dh in d_hosts:
                            ssh(dh, f'rm -rf {remote_prof_dir}/* 2>/dev/null || true')
                        http_post_empty(f'{d0_url}/start_profile')
                        time.sleep(args.profile_s)
                        http_post_empty(f'{d0_url}/stop_profile')
                        time.sleep(8.0)
                        local_prof_bs = run_dir / 'torch_profile' / f'bs{bs}'
                        n_files = 0
                        for dh in d_hosts:
                            dest = local_prof_bs / dh
                            rsync_from(dh, f'{remote_prof_dir}/', dest)
                            cnt = len(list(dest.glob('*.json*')))
                            n_files += cnt
                            log(args.tag, f'    pulled {cnt} trace file(s) from {dh} -> {dest}')
                        stats['torch_profile_dir'] = str(local_prof_bs)
                        stats['torch_profile_files'] = n_files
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
                log(
                    args.tag,
                    f'Stopping sweep after bs={bs} (capacity_capped={capacity_capped}, '
                    f'preemptions={stats["preemptions_in_win"]})',
                )
                break

        log(args.tag, f'ALL DONE! Summary written to {run_dir / "summary.json"}')
    finally:
        # Pull server logs before cleanup
        for h in sorted(set([args.host_a, args.host_b])):
            try:
                rsync_from(h, f'{remote_log_dir}/', run_dir / 'logs' / h)
            except Exception:
                pass
        if front is not None:
            front.terminate()
        if front_log is not None:
            front_log.close()
        cleanup_hosts(args.host_a, args.host_b)


if __name__ == '__main__':
    main()
