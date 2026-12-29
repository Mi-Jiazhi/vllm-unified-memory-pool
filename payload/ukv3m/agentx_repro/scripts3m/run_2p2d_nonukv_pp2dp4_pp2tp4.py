#!/usr/bin/env python3
"""32-card (2P2D) Non-UKV Ablation Benchmark: P = PP2x(DP4+EP4) -> D = PP2xTP4 (UNIFIED_KV=0).

Exact same parallelism topology as UKV TP4 (each 2-node pair has 4 DPxPP2 Prefill
replicas on GPUs 0..3 and 1 PP2xTP4 Decode engine on GPUs 4..7), but with Unified KV
disabled (UNIFIED_KV=0, no NVLS peer fetch, no MPS, no SM reservation, full KV cache
in Decode HBM via standard NixlConnector over 8-NIC RoCE UCX, shared 4x600GB RDMA
MooncakeStore L3 on Prefill, mc_proxy.py --pd-protocol nixl with session-sticky P
and global least-loaded D routing).

Supports models: dsv32, glm51, mistral4.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import resource
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

AGX = '/dockerdata/ukv3m/agentx_repro'
SC12N = f'{AGX}/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n'
CLIENT_PY = f'{AGX}/aiperf-venv/bin/python'
VLLM_PY = '/dockerdata/ukv3m/venv_hk0118/bin/python'
DEVS_8NIC = (
    'mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,'
    'mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8'
)
UCX_8NIC = (
    'mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,'
    'mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1'
)
SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR',
    '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

MODEL_SPECS = {
    'dsv32': {
        'model_path': '/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V3.2/snapshots/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6',
        'served_model': 'deepseek-v3.2',
        'tokenizer': 'deepseek-ai/DeepSeek-V3.2',
        'dataset_dir': f'{AGX}/datasets/cc-traces-weka-062126-160k-win-isl135k',
        'tree': f'{AGX}/trees/kc1_glm_p16_dp4:{AGX}/trees/kc1_glm_p16_dp4_ext',
        'max_model_len': 163840,
        'max_context_length': 160000,
        'pp_partition': '31,30',
        'model_flags': '--trust-remote-code --reasoning-parser deepseek_v3 --tokenizer-mode deepseek_v32',
        'humming_quant_env': 'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{"dtype":"float8e4m3","group_size":0}\'',
        'spec_cfg': {'method': 'mtp', 'num_speculative_tokens': 1, 'draft_sample_method': 'probabilistic'},
        'd_comp_sizes': list(range(1, 45)) + [48, 52, 56, 60, 64, 72, 80, 88, 96, 112, 128],
        'd_max_cg': 128,
        'p_util': 0.94,
        'd_util': 0.93,
        'd_watermark': 0.02,
        'p_chunk': 2048,
        'd_prefix_cache': True,
        'p_extra_env': '',
        'd_extra_env': '',
    },
    'glm51': {
        'model_path': '/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db',
        'served_model': 'glm-5.1',
        'tokenizer': 'zai-org/GLM-5.1-FP8',
        'dataset_dir': f'{AGX}/datasets/cc-traces-weka-062126-196k-clip-isl149k',
        'tree': f'{AGX}/trees/kc1_glm_p16_dp4:{AGX}/trees/kc1_glm_p16_dp4_ext',
        'max_model_len': 202752,
        'max_context_length': 196000,
        'pp_partition': '40,38',
        'model_flags': '--trust-remote-code --reasoning-parser glm45',
        'humming_quant_env': 'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{"dtype":"float8e4m3","group_size":0}\'',
        'spec_cfg': {'method': 'mtp', 'num_speculative_tokens': 1, 'draft_sample_method': 'probabilistic'},
        'd_comp_sizes': list(range(1, 45)) + [48, 52, 56, 60, 64, 72, 80, 88, 96, 112, 128],
        'd_max_cg': 128,
        'p_util': 0.94,
        'd_util': 0.93,
        'd_watermark': 0.02,
        'p_chunk': 2048,
        'd_prefix_cache': True,
        'p_extra_env': '',
        'd_extra_env': '',
    },
    'mistral4': {
        'model_path': '/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4',
        'served_model': 'mistral-large-4',
        'tokenizer': 'mistralai/Mistral-Large-4-1T-A52B',
        'dataset_dir': f'{AGX}/datasets/cc-traces-weka-062126-750k-win-isl512k',
        'tree': f'{AGX}/trees/kc1_mistral4_p16_dp4_786k:{AGX}/trees/kc1_mistral4_p16_dp4_786k_ext',
        'max_model_len': 786432,
        'max_context_length': 750000,
        'pp_partition': '35,37',
        'model_flags': '--tokenizer-mode mistral --config-format mistral --load-format mistral --language-model-only',
        'humming_quant_env': '',
        'spec_cfg': {'method': 'dspark', 'num_speculative_tokens': 3},
        'd_comp_sizes': [4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 80, 96, 128],
        'd_max_cg': 128,
        'p_util': 0.88,
        'd_util': 0.90,
        'd_watermark': 0.05,
        'p_chunk': 2048,
        'd_prefix_cache': False,
        'p_extra_env': 'VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256',
        'd_extra_env': 'VLLM_DSPARK_CUDAGRAPH=1 VLLM_PP_TOKEN_RING_MODE=deferred VLLM_TAIL_LOGITS_GRAPH=0',
    },
}


def log(msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {msg}', flush=True)


def ssh(host: str, cmd: str, timeout: float = 180.0) -> str:
    res = subprocess.run(
        SSH + [f'root@{host}', cmd], capture_output=True, text=True, timeout=timeout
    )
    return res.stdout


def healthy(url: str, timeout: float = 3.0) -> bool:
    try:
        with OPENER.open(url, timeout=timeout) as resp:
            return resp.status == 200
    except OSError:
        return False


def post(url: str, body: dict, headers: dict, timeout: float = 900.0) -> str:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', **headers},
        method='POST',
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def port_open(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=2).close()
        return True
    except OSError:
        return False


def cleanup_host(host: str) -> None:
    cmd = (
        '/tmp/killvllm.sh >/dev/null 2>&1 || true; '
        'ps -eo pid=,args= | awk -v me=$$ '
        "'{pid=$1; $1=\"\"; a=$0; "
        'if (pid != me && (a ~ /mooncake_client|mooncake_master|nvidia-cuda-mps|unified_kv_mps_worker/)) print pid}\' '
        '| xargs -r kill -9 2>/dev/null || true; '
        'rm -rf /tmp/ukv-mps /tmp/ukv-mps-dp* /tmp/ukv_nvls_* /dev/shm/ukv_* 2>/dev/null || true'
    )
    ssh(host, cmd, timeout=90)


def kill_port_owner(host: str, port: int) -> None:
    """Kill any process (stale mc_proxy) still listening on `port` so the new proxy can bind.

    A proxy started with start_new_session survives its orchestrator being killed, which then
    makes the next run's bind fail while its /healthcheck still answers from the stale process.
    """
    cmd = (
        f'pids=$(ps -eo pid=,args= | awk -v me=$$ -v p={port} '
        f"'{{pid=$1; $1=\"\"; a=$0; "
        f'if (pid != me && a ~ /[m]c_proxy[.]py/ && a ~ ("[ ]" p "[ ]")) print pid}}\'); '
        f'[ -n "$pids" ] && kill -9 $pids 2>/dev/null; '
        f'sleep 1; echo done'
    )
    ssh(host, cmd, timeout=60)


def kill_port_owner_local(port: int) -> None:
    """Same as kill_port_owner but for this orchestrator host, where the front proxy binds."""
    subprocess.run(
        ['bash', '-c',
         f'pids=$(ps -eo pid=,args= | awk -v me=$$ -v p={port} '
         f"'{{pid=$1; $1=\"\"; a=$0; "
         f'if (pid != me && a ~ /[m]c_proxy[.]py/ && a ~ ("[ ]" p "[ ]")) print pid}}\'); '
         f'[ -n "$pids" ] && kill -9 $pids 2>/dev/null; sleep 1; true'],
        check=False, timeout=60,
    )


def start_shared_master(master_host: str, master_port: int, run_dir: str, lease_ttl: int) -> None:
    mc_dir = ssh(
        master_host,
        f'{VLLM_PY} -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))"',
    ).strip()
    ssh(master_host, f'mkdir -p {run_dir}/store')
    ssh(
        master_host,
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; '
        f'(setsid nohup {mc_dir}/mooncake_master '
        f'--rpc_address {master_host} --rpc_port {master_port} '
        f'--metrics_port 19003 --default_kv_lease_ttl {lease_ttl} '
        f'> {run_dir}/store/master.log 2>&1 < /dev/null &)',
    )
    for _ in range(60):
        if port_open(master_host, master_port):
            log(f'shared mooncake_master READY on {master_host}:{master_port} (lease_ttl={lease_ttl}ms)')
            return
        time.sleep(1)
    raise RuntimeError(f'mooncake_master failed to start on {master_host}:{master_port}')


def _start_pool_owner(
    name: str,
    host: str,
    mc_dir: str,
    master_host: str,
    master_port: int,
    run_dir: str,
    pool_gb: int,
    log_name: str,
) -> None:
    pool_port = int(ssh(
        host,
        f'{VLLM_PY} -c "'
        f'import socket\n'
        f'for p in range(19552, 19560):\n'
        f'  s = socket.socket()\n'
        f'  s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n'
        f'  try:\n'
        f'    s.bind((\'{host}\', p))\n'
        f'    s.close()\n'
        f'    print(p)\n'
        f'    break\n'
        f'  except OSError:\n'
        f'    s.close()\n'
        f'"',
    ).strip() or '19552')
    ssh(
        host,
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; '
        f'export MC_MAX_MR_SIZE=1073741824; '
        f'(setsid nohup {mc_dir}/mooncake_client '
        f'--host {host} --port {pool_port} '
        f'--master_server_address {master_host}:{master_port} '
        f'--metadata_server P2PHANDSHAKE --protocol rdma '
        f'--device_names {DEVS_8NIC} --global_segment_size "{pool_gb} GB" '
        f'> {run_dir}/pair_{name}/store/{log_name} 2>&1 < /dev/null &)',
    )
    time.sleep(5)
    # 600 GB of per-NIC RDMA MR registration is slow (2-3 min idle, longer when the other
    # clusters are already saturating the same bonds), so allow a generous window.
    for _ in range(900):
        if port_open(host, pool_port):
            log(f'[{name}] mooncake_client pool ({pool_gb}GB) READY on {host}:{pool_port}')
            return
        time.sleep(2)
    raise RuntimeError(f'[{name}] mooncake_client failed on {host}:{pool_port}')


def setup_pair_store(
    name: str,
    host_a: str,
    host_b: str,
    master_host: str,
    master_port: int,
    run_dir: str,
    pool_gb: int,
) -> None:
    mc_dir = ssh(
        host_a,
        f'{VLLM_PY} -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))"',
    ).strip()
    for h in (host_a, host_b):
        cfg = json.dumps({
            'mode': 'standalone-store',
            'metadata_server': 'P2PHANDSHAKE',
            'master_server_address': f'{master_host}:{master_port}',
            'local_hostname': h,
            'global_segment_size': 0,
            'local_buffer_size': '2GB',
            'protocol': 'rdma',
            'device_name': DEVS_8NIC,
            'enable_offload': False,
        }, indent=2)
        ssh(h, f"mkdir -p {run_dir}/pair_{name}/store && cat > /tmp/mooncake_nonukv_dp4.json <<'EOF'\n{cfg}\nEOF")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [
            ex.submit(_start_pool_owner, name, host_a, mc_dir, master_host, master_port, run_dir, pool_gb, f'client_{host_a}.log'),
            ex.submit(_start_pool_owner, name, host_b, mc_dir, master_host, master_port, run_dir, pool_gb, f'client_{host_b}.log'),
        ]
        for f in futs:
            f.result()


def launch_pair(
    spec: dict,
    name: str,
    host_a: str,
    host_b: str,
    all_hosts: list[str],
    run_dir: str,
    p_util: float,
    d_util: float,
    d_watermark: float,
    p_chunk: int,
    numa_pin: bool = True,
    d_profiler_dir: str = '',
) -> None:
    pdir = f'{run_dir}/pair_{name}'
    no_proxy = ','.join(['127.0.0.1', 'localhost'] + all_hosts)
    quant_env = spec['humming_quant_env']
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT '
        f'VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_PREFIX_CACHE_RETENTION_INTERVAL '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG '
        f'CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{spec["tree"]}"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        f'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 '
        f'VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 '
        f'VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax '
        f'VLLM_PP_LAYER_PARTITION={spec["pp_partition"]} '
        f'VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
        f'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 '
        f'{quant_env} '
        f'UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 '
        f'NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all '
        f'UCX_NET_DEVICES={UCX_8NIC} '
        f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False; '
    )
    spec_flag = (
        f"--speculative-config '{json.dumps(spec['spec_cfg'], separators=(',', ':'))}' "
        if spec.get('spec_cfg')
        else ''
    )
    # Prefill keeps the drafter: the speculative draft layers carry their own KV, and only the
    # prefill builds the prompt's draft KV that decode then extends. Omitting it silently
    # degrades every completion (measured: 16/16 warm routes returned wrong content).
    p_spec_flag = spec_flag
    p_numa_prefix = 'numactl --cpunodebind=0 --preferred=0 ' if numa_pin else ''
    d_numa_prefix = 'numactl --cpunodebind=1 --preferred=1 ' if numa_pin else ''

    # 1. Launch 4 DP Prefill replicas (PP2 x TP1 + DP4 + EP4) on GPUs 0..3
    for r in range(4):
        port = 8100 + r
        side_port = 5559 + r
        lookup_port = 11 + r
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
                f'mkdir -p {pdir} && {common_env}'
                f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
                f'VLLM_NIXL_SIDE_CHANNEL_PORT={side_port} '
                f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_nonukv_dp4.json MC_MAX_MR_SIZE=1073741824 '
                f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_HUMMING_MOE_RESERVED_SMS=0 '
                f'VLLM_DP_MASTER_IP="{host_a}" VLLM_DP_MASTER_PORT=29560 '
                f'VLLM_PP_EXTRA_INFLIGHT_BATCHES=0 VLLM_PP_ASYNC_METADATA=1 '
                f'VLLM_DP_PP_SYNC_BATCH_QUEUE=1 VLLM_PP_MAX_PENDING_SENDS=2 '
                f'SPARSE_ATTN_INDEXER_DECODE_GRAPH=0 {spec["p_extra_env"]}; '
                f'(setsid nohup {p_numa_prefix}{VLLM_PY} -m vllm.entrypoints.cli.main serve "{spec["model_path"]}" '
                f'--served-model-name {spec["served_model"]} {spec["model_flags"]} '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len {spec["max_model_len"]} '
                f'--max-num-batched-tokens {p_chunk} --enable-chunked-prefill '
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
                f'{p_spec_flag}'
                f'--kv-transfer-config \'{p_kv}\' '
                f'> {pdir}/prefill_dp{r}_pp{node_rank}.log 2>&1 < /dev/null &)'
            )
            ssh(h, p_cmd)
        time.sleep(1.0)

    # 2. Launch 1 Decode engine (PP2 x TP4) on GPUs 4..7 (pure HBM, NO UKV)
    d_comp = json.dumps({
        'cudagraph_mode': 'FULL_AND_PIECEWISE',
        'cudagraph_capture_sizes': spec['d_comp_sizes'],
        'max_cudagraph_capture_size': spec['d_max_cg'],
    }, separators=(',', ':'))
    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
    d_prefix_flag = '--enable-prefix-caching' if spec['d_prefix_cache'] else '--no-enable-prefix-caching'
    d_prof_flag = (
        f"--profiler-config '{json.dumps({'profiler': 'torch', 'torch_profiler_dir': d_profiler_dir, 'torch_profiler_with_stack': False, 'torch_profiler_use_gzip': True}, separators=(',', ':'))}' "
        if d_profiler_dir
        else ''
    )
    for node_rank, h in ((0, host_a), (1, host_b)):
        if d_profiler_dir:
            ssh(h, f'mkdir -p {d_profiler_dir}')
        node_flags = '--port 8200' if node_rank == 0 else '--headless'
        d_cmd = (
            f'mkdir -p {pdir} && {common_env}'
            f'export VLLM_HOST_IP="{h}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
            f'VLLM_NIXL_SIDE_CHANNEL_PORT=5659 '
            f'VLLM_HUMMING_MOE_GEMM_TYPE=indexed VLLM_HUMMING_MOE_RESERVED_SMS=0 '
            f'VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1 '
            f'VLLM_PP_EXTRA_INFLIGHT_BATCHES=1 {spec["d_extra_env"]}; '
            f'(setsid nohup {d_numa_prefix}{VLLM_PY} -m vllm.entrypoints.cli.main serve "{spec["model_path"]}" '
            f'--served-model-name {spec["served_model"]} {spec["model_flags"]} '
            f'--kv-cache-dtype fp8_ds_mla --max-model-len {spec["max_model_len"]} '
            f'--max-num-batched-tokens 2048 --enable-chunked-prefill '
            f'{d_prefix_flag} --gpu-memory-utilization {d_util} '
            f'--max-num-seqs 256 --watermark {d_watermark} --seed 42 --no-enable-log-requests '
            f'--host 0.0.0.0 {node_flags} '
            f'--pipeline-parallel-size 2 --tensor-parallel-size 4 '
            f'--distributed-executor-backend mp '
            f'--nnodes 2 --node-rank {node_rank} '
            f'--master-addr {host_a} --master-port 29710 '
            f'--device-ids 4,5,6,7 --moe-backend humming '
            f'{spec_flag}'
            f'--compilation-config \'{d_comp}\' '
            f'{d_prof_flag}'
            f'--kv-transfer-config \'{d_kv}\' '
            f'> {pdir}/decode_pp{node_rank}.log 2>&1 < /dev/null &)'
        )
        ssh(h, d_cmd)
    log(f'[{name}] Launched Non-UKV 4xP (PP2xDP4+EP4) + 1xD (PP2xTP4) on {host_a} + {host_b}')


def parse_metrics_snapshot(url: str) -> dict:
    out: dict = {}
    try:
        with OPENER.open(f'{url}/metrics', timeout=5.0) as resp:
            text = resp.read().decode()
        for line in text.splitlines():
            if line.startswith('#') or not line.strip():
                continue
            for key in (
                'vllm:generation_tokens_total',
                'vllm:prompt_tokens_total',
                'vllm:num_requests_running',
                'vllm:num_requests_waiting',
                'vllm:kv_cache_usage_perc',
                'vllm:num_preemptions_total',
                'vllm:spec_decode_num_accepted_tokens_total',
                'vllm:spec_decode_num_draft_tokens_total',
                'vllm:spec_decode_num_drafts_total',
                'vllm:prefix_cache_queries_total',
                'vllm:prefix_cache_hits_total',
                'vllm:external_prefix_cache_queries_total',
                'vllm:external_prefix_cache_hits_total',
            ):
                if line.startswith(key):
                    parts = line.rsplit(' ', 1)
                    if len(parts) == 2:
                        try:
                            out[key] = out.get(key, 0.0) + float(parts[1])
                        except ValueError:
                            pass
    except Exception:
        pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=('dsv32', 'glm51', 'mistral4'), required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--run-root', required=True)
    ap.add_argument('--pairs', nargs='+', required=True, help='e.g. p1:hostA:hostB p2:hostC:hostD')
    ap.add_argument('--parallel', type=int, default=32)
    ap.add_argument('--duration', type=int, default=1800)
    ap.add_argument('--grace', type=float, default=600.0)
    ap.add_argument('--front-port', type=int, default=8360)
    ap.add_argument('--master-port', type=int, default=50061)
    ap.add_argument('--pool-gb', type=int, default=600)
    ap.add_argument('--lease-ttl', type=int, default=60000)
    ap.add_argument('--p-util', type=float, default=None)
    ap.add_argument('--d-util', type=float, default=None)
    ap.add_argument('--d-watermark', type=float, default=None)
    ap.add_argument('--p-chunk', type=int, default=None)
    ap.add_argument('--no-numa-pin', action='store_true')
    ap.add_argument('--skip-cleanup', action='store_true')
    ap.add_argument(
        '--dataset-dir',
        default=None,
        help='Override the per-model default dataset (e.g. a TraceLab corpus).',
    )
    ap.add_argument(
        '--max-context-length',
        type=int,
        default=None,
        help='Override the per-model default client max context length.',
    )
    args = ap.parse_args()

    spec = MODEL_SPECS[args.model]
    # TraceLab (and any other corpus) can reuse this launcher by overriding the
    # dataset/context; everything else (topology, spec decoding, buckets) stays
    # identical to the AgentX runs the paper baseline came from.
    if args.dataset_dir is not None:
        spec = dict(spec, dataset_dir=args.dataset_dir)
    if args.max_context_length is not None:
        spec = dict(spec, max_context_length=args.max_context_length)
    p_util = args.p_util if args.p_util is not None else spec['p_util']
    d_util = args.d_util if args.d_util is not None else spec['d_util']
    d_watermark = args.d_watermark if args.d_watermark is not None else spec['d_watermark']
    p_chunk = args.p_chunk if args.p_chunk is not None else spec['p_chunk']

    pairs = tuple(tuple(p.split(':')) for p in args.pairs)
    all_hosts = [h for _, a, b in pairs for h in (a, b)]
    master_host = pairs[0][1]

    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))

    run = Path(args.run_root) / args.tag
    run.mkdir(parents=True, exist_ok=True)
    status = {
        'tag': args.tag,
        'group': 'nonukv_pp2dp4_pp2tp4',
        'model': spec['served_model'],
        'model_key': args.model,
        'max_model_len': spec['max_model_len'],
        'max_context_length': spec['max_context_length'],
        'parallel': args.parallel,
        'duration': args.duration,
        'grace': args.grace,
        'p_util': p_util,
        'd_util': d_util,
        'd_watermark': d_watermark,
        'p_chunk': p_chunk,
        'pp_partition': spec['pp_partition'],
        'pool_gb': args.pool_gb,
        'pairs': pairs,
        'start_wall': time.time(),
        'status': 'starting',
    }

    def save_status() -> None:
        (run / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')

    save_status()
    signal.signal(
        signal.SIGTERM,
        lambda s, f: (_ for _ in ()).throw(KeyboardInterrupt('SIGTERM')),
    )
    front = client = None
    try:
        log(f'=== [{args.model} Non-UKV PP2xDP4 -> PP2xTP4] Cleaning {len(all_hosts)} hosts ===')
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_hosts)) as ex:
            list(ex.map(cleanup_host, all_hosts))
        # Kill any stale proxy still holding this host's front port from a previous aborted run,
        # and verify the port is genuinely free before proceeding (a silent reuse would make the
        # health check pass against a dead run's proxy, hanging every later warm request).
        kill_port_owner_local(args.front_port)
        for _ in range(15):
            if not port_open('127.0.0.1', args.front_port):
                break
            time.sleep(2)
        else:
            raise RuntimeError(f'front port {args.front_port} still occupied on this host')
        time.sleep(3)

        log(f'=== Starting shared Mooncake master on {master_host}:{args.master_port} ===')
        start_shared_master(master_host, args.master_port, str(run), args.lease_ttl)

        log(f'=== Starting {len(all_hosts)} x {args.pool_gb}GB RDMA MooncakeStore pools ===')
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(pairs)) as ex:
            futs = [
                ex.submit(setup_pair_store, name, a, b, master_host, args.master_port, str(run), args.pool_gb)
                for name, a, b in pairs
            ]
            for f in futs:
                f.result()

        log(f'=== Launching {len(pairs)} Non-UKV pairs (4xP PP2xDP4+EP4 + 1xD PP2xTP4) ===')
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(pairs)) as ex:
            futs = [
                ex.submit(
                    launch_pair,
                    spec, name, a, b, all_hosts, str(run),
                    p_util, d_util, d_watermark, p_chunk,
                    not args.no_numa_pin,
                )
                for name, a, b in pairs
            ]
            for f in futs:
                f.result()

        endpoints = []
        for name, a, _ in pairs:
            for r in range(4):
                endpoints.append((f'{name}_p_dp{r}', f'http://{a}:{8100 + r}/health'))
            endpoints.append((f'{name}_d', f'http://{a}:8200/health'))
        log(f'Waiting for {len(endpoints)} endpoints to report /health...')
        deadline = time.monotonic() + 1200.0
        while True:
            up = {k: healthy(u) for k, u in endpoints}
            n_up = sum(up.values())
            if n_up == len(endpoints):
                break
            if time.monotonic() > deadline:
                down = [k for k, v in up.items() if not v]
                raise TimeoutError(f'Endpoints did not become healthy: {down}')
            log(f'  health: {n_up}/{len(endpoints)} up')
            time.sleep(15)
        status['ready_wall'] = time.time()
        log(f'All {len(endpoints)} endpoints HEALTHY in {status["ready_wall"] - status["start_wall"]:.0f}s!')

        # Launch mc_proxy.py (--pd-protocol nixl, 8 P -> 2 D, session-sticky P, least-loaded D)
        # Interleave pairs (p1:8100, p2:8100, p1:8101, p2:8101, ...) so low P (e.g. P=4) uses both pairs!
        p_hosts = [a for r in range(4) for _, a, _ in pairs]
        p_ports = [str(8100 + r) for r in range(4) for _ in pairs]
        d_hosts = [a for _, a, _ in pairs]
        d_ports = ['8200' for _ in pairs]
        front_cmd = [
            VLLM_PY, f'{SC12N}/mc_proxy.py',
            '--host', '0.0.0.0', '--port', str(args.front_port),
            '--prefiller-hosts', *p_hosts,
            '--prefiller-ports', *p_ports,
            '--decoder-hosts', *d_hosts,
            '--decoder-ports', *d_ports,
            '--pd-protocol', 'nixl',
            '--prefiller-dp-size', '1',
            '--prefill-routing', 'session',
            '--decode-routing', 'least_loaded',
            '--request-log', str(run / 'requests.jsonl'),
            '--handoff-log', str(run / 'handoff.jsonl'),
        ]
        env = dict(
            os.environ,
            HF_HUB_OFFLINE='1',
            HF_HOME='/dockerdata/.cache/huggingface',
            AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID='true',
            AIPERF_DATASET_MMAP_BASE_PATH=f'{AGX}/aiperf_mmap_cache',
            no_proxy=','.join(['127.0.0.1', 'localhost'] + all_hosts),
            NO_PROXY=','.join(['127.0.0.1', 'localhost'] + all_hosts),
        )
        for k in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
            env.pop(k, None)
        front_log = (run / 'front_proxy.log').open('w', buffering=1)
        front = subprocess.Popen(
            front_cmd, stdout=front_log, stderr=subprocess.STDOUT,
            env=env, start_new_session=True,
        )
        for _ in range(60):
            if healthy(f'http://127.0.0.1:{args.front_port}/healthcheck'):
                break
            time.sleep(2)
        else:
            raise RuntimeError('mc_proxy did not become ready')
        if front.poll() is not None:
            raise RuntimeError(
                f'mc_proxy exited immediately (rc={front.returncode}); '
                f'see {run}/front_proxy.log (likely a port bind conflict)'
            )

        # Pre-warm & verify ALL (8 P x 2 D = 16) NIXL routes (19 * 27 = 513)
        n_p = len(p_hosts)
        n_d = len(d_hosts)
        log(f'Pre-warming & verifying all {n_p} P x {n_d} D = {n_p * n_d} NIXL routes (19 * 27 = 513)...')

        def _warm_d(d_idx: int) -> list[tuple[int, int, bool]]:
            res = []
            for p_idx in range(n_p):
                out = json.loads(post(
                    f'http://127.0.0.1:{args.front_port}/v1/chat/completions',
                    {
                        'model': spec['served_model'],
                        'messages': [{'role': 'user', 'content': 'Compute 19 * 27. Reply with just the number.'}],
                        'max_tokens': 256,
                        'temperature': 0.0,
                    },
                    {'X-PD-Route': f'{p_idx},{d_idx}'},
                ))
                msg = out['choices'][0]['message']
                txt = (
                    (msg.get('content') or '')
                    + (msg.get('reasoning') or '')
                    + (msg.get('reasoning_content') or '')
                )
                ok = '513' in txt
                res.append((p_idx, d_idx, ok))
                log(f'  route P{p_idx} -> D{d_idx}: ok={ok}')
            return res

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_d) as ex:
            warm_res = list(ex.map(_warm_d, range(n_d)))
        if not all(ok for grp in warm_res for _, _, ok in grp):
            raise RuntimeError(f'Pre-warm accuracy check failed: {warm_res}')
        for fn in ('requests.jsonl', 'handoff.jsonl'):
            p = run / fn
            if p.exists():
                p.rename(run / fn.replace('.jsonl', '_check.jsonl'))
        log(f'All {n_p * n_d}/{n_p * n_d} Non-UKV P->D NIXL routes READY & verified (513)!')

        if args.duration <= 0:
            status['status'] = 'smoke_passed'
            log('=== SMOKE TEST PASSED (duration=0) ===')
            return

        # Launch AIPerf AgentX MVP formal benchmark
        aiperf_cmd = [
            CLIENT_PY, '-m', 'aiperf', 'profile',
            '--scenario', 'inferencex-agentx-mvp',
            '--url', f'http://127.0.0.1:{args.front_port}',
            '--endpoint-type', 'chat',
            '--model', spec['served_model'],
            '--concurrency', str(args.parallel),
            '--benchmark-duration', str(float(args.duration)),
            '--random-seed', '42',
            '--use-server-token-count',
            '--artifact-dir', str(run / 'perf_out' / 'aiperf'),
            '--ui', 'simple',
            '--tokenizer', spec['tokenizer'],
            '--request-timeout-seconds', '10800',
            '--benchmark-grace-period', str(args.grace),
            '--max-context-length', str(spec['max_context_length']),
            '--num-dataset-entries', str(args.parallel),
            '--hf-weka-dataset', spec['dataset_dir'],
            '--unsafe-override',
            '--burst-phase-starts',
        ]
        status['command'] = aiperf_cmd
        status['client_start_wall'] = time.time()
        status['status'] = 'running'
        save_status()

        metrics_fp = (run / 'metrics_timeline.jsonl').open('w', buffering=1)
        aiperf_log = run / 'perf_out' / 'aiperf' / 'logs' / 'aiperf.log'
        with (run / 'client.log').open('w', buffering=1) as client_log:
            client = subprocess.Popen(
                aiperf_cmd, cwd=run, stdout=client_log, stderr=subprocess.STDOUT,
                env=env, start_new_session=True,
            )
            prev_gen = None
            prev_t = None
            tick = 0
            while client.poll() is None:
                time.sleep(10)
                tick += 1
                now = time.time()
                snap = {'t': round(now - status['client_start_wall'], 1), 'wall': now, 'd': {}, 'p': {}, 'p_metrics': {}}
                tot_gen = 0.0
                tot_d_run = 0.0
                tot_d_wait = 0.0
                tot_d_preempt = 0.0
                d_kvs = []
                p_kvs = []
                for name, a, _ in pairs:
                    dm = parse_metrics_snapshot(f'http://{a}:8200')
                    snap['d'][name] = dm
                    tot_gen += dm.get('vllm:generation_tokens_total', 0.0)
                    tot_d_run += dm.get('vllm:num_requests_running', 0.0)
                    tot_d_wait += dm.get('vllm:num_requests_waiting', 0.0)
                    tot_d_preempt += dm.get('vllm:num_preemptions_total', 0.0)
                    d_kvs.append(round(dm.get('vllm:kv_cache_usage_perc', 0.0), 3))
                    pk = []
                    pm_list = []
                    for r in range(4):
                        pm = parse_metrics_snapshot(f'http://{a}:{8100 + r}')
                        pm_list.append(pm)
                        pk.append(round(pm.get('vllm:kv_cache_usage_perc', 0.0), 3))
                    snap['p'][name] = pk
                    snap['p_metrics'][name] = pm_list
                    p_kvs.append(round(sum(pk) / 4.0, 3))
                inst_tps = 0.0
                if prev_gen is not None and prev_t is not None and now > prev_t:
                    inst_tps = (tot_gen - prev_gen) / (now - prev_t)
                prev_gen, prev_t = tot_gen, now
                d_kv_spread = (max(d_kvs) - min(d_kvs)) if d_kvs else 0.0
                snap['agg_gen_tok_s'] = round(inst_tps, 1)
                snap['agg_d_running'] = round(tot_d_run, 1)
                snap['agg_d_waiting'] = round(tot_d_wait, 1)
                snap['agg_preemptions'] = int(tot_d_preempt)
                snap['d_kv_spread'] = round(d_kv_spread, 3)
                metrics_fp.write(json.dumps(snap) + '\n')
                if tick % 3 == 0:
                    log(
                        f'  [t={snap["t"]:6.0f}s] {len(pairs)}D gen={inst_tps:7.1f} tok/s | '
                        f'D_run={tot_d_run:4.0f} D_wait={tot_d_wait:3.0f} preempt={int(tot_d_preempt)} | '
                        f'D_kv={d_kvs} | P_kv_avg={p_kvs}'
                    )
                if aiperf_log.exists() and 'entered FAILED state' in aiperf_log.read_text(errors='ignore'):
                    raise RuntimeError('AIPerf record processor entered FAILED state')

        metrics_fp.close()
        status['client_end_wall'] = time.time()
        status['client_returncode'] = client.returncode
        if client.returncode != 0:
            raise RuntimeError(f'AIPerf exited with code {client.returncode}')
        if aiperf_log.exists() and 'aborting run early' in aiperf_log.read_text(errors='ignore'):
            raise RuntimeError('AIPerf aborted early')
        status['status'] = 'completed'
        log(f'=== [{args.model} Non-UKV PP2xDP4 -> PP2xTP4 P{args.parallel}] COMPLETED ===')
    except BaseException as exc:
        status['status'] = 'failed'
        status['error'] = f'{type(exc).__name__}: {exc}'
        log(f'FAILED: {status["error"]}')
        raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for proc in (client, front):
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                    proc.wait(timeout=60)
                except Exception:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass
        local_ips = set(subprocess.run(['hostname', '-I'], capture_output=True, text=True).stdout.split())
        for h in sorted(set(all_hosts) - local_ips):
            try:
                cmd = (
                    f"{' '.join(SSH)} root@{h} "
                    f"\"[ -d {run} ] && tar -C {run} -cf - .\" | tar -C {run} -xf -"
                )
                subprocess.run(cmd, shell=True, check=False, timeout=120)
            except Exception:
                pass
        if not args.skip_cleanup:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_hosts)) as ex:
                list(ex.map(cleanup_host, all_hosts))
        status['end_wall'] = time.time()
        save_status()


if __name__ == '__main__':
    main()
