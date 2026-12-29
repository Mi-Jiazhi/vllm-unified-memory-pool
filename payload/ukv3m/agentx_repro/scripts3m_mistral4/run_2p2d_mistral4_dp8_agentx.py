#!/usr/bin/env python3
"""End-to-end 1P1D / 2P2D AgentX benchmark orchestrator for Mistral-Large-4-1T-A52B-NVFP4
Base DP8 and HiSparse DP8 (strict 1-bit parity, 100% analyze_12n.py compatible).

Architecture:
  - Shared RDMA MooncakeStore L3 across all hosts (e.g. 4 x 600 GB = 2.4 TB, 8 NICs, lease_ttl=60000ms)
  - P nodes: single-node PP1 x (DP8+EP8, TP1), BLHNC, MultiConnector[MooncakeStoreConnector, MooncakeConnector(producer)]
  - D nodes: single-node PP1 x (DP8+EP8, TP1), BLHNC, FULL_DECODE_ONLY
      * base_dp8:     MooncakeConnector(consumer)
      * hisparse_dp8: MultiConnector[MooncakeConnector(consumer), HiSparseConnector(host_pool_gib=64)] + --attention-config '{"hisparse_config":{}}'
  - Proxy: mc_proxy.py (--pd-protocol mooncake --prefiller-dp-size 8 --prefill-routing session --decode-routing least_loaded)
  - Telemetry: kv_sampler_12n.py (1 Hz /metrics + GPU utilization -> metrics.jsonl)
  - Client: AIPerf inferencex-agentx-mvp (--burst-phase-starts, --use-server-token-count)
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
import sys
import time
import urllib.request
from pathlib import Path

AGX = '/dockerdata/ukv3m/agentx_repro'
SC12N = f'{AGX}/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n'
CLIENT_PY = f'{AGX}/aiperf-venv/bin/python'
PY_BIN = '/dockerdata/.vllm_qwen38_hs/bin/python'
PROXY_SCRIPT = f'{SC12N}/mc_proxy.py'
SAMPLER_SCRIPT = f'{SC12N}/kv_sampler_12n.py'

MODEL_PATH = '/dockerdata/models/Mistral-Large-4-1T-A52B-NVFP4'
SERVED_MODEL = 'mistral-large-4'
TOKENIZER = 'mistralai/Mistral-Large-4-1T-A52B'
MISTRAL_FLAGS = (
    f'--served-model-name {SERVED_MODEL} --language-model-only '
    '--tokenizer-mode mistral --config-format mistral --load-format mistral'
)
DEVS_8NIC = (
    'mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,'
    'mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8'
)
SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR',
    '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def log(msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {msg}', flush=True)


def ssh(host: str, cmd: str, timeout: float = 180.0) -> str:
    res = subprocess.run(
        SSH + [f'root@{host}', cmd], capture_output=True, text=True, timeout=timeout
    )
    if res.returncode != 0 and res.stderr.strip():
        log(f'  [ssh {host} rc={res.returncode}] {res.stderr.strip()[:400]}')
    return res.stdout


def healthy(url: str, timeout: float = 3.0) -> bool:
    try:
        with OPENER.open(url, timeout=timeout) as resp:
            return resp.status == 200
    except OSError:
        return False


def port_open(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=2).close()
        return True
    except OSError:
        return False


def post_json(url: str, body: dict, headers: dict, timeout: float = 600.0) -> str:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', **headers},
        method='POST',
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def cleanup_host(host: str, remote_log_root: str) -> None:
    cmd = (
        '/tmp/killvllm.sh >/dev/null 2>&1 || true; '
        'ps -eo pid=,args= | awk -v me=$$ '
        "'{pid=$1; $1=\"\"; a=$0; "
        'if (pid != me && (a ~ /mooncake_client|mooncake_master|nvidia-cuda-mps/)) print pid}\' '
        '| xargs -r kill -9 2>/dev/null || true; '
        f'rm -rf /tmp/ukv-mps* /dev/shm/hisparse_* /dev/shm/ukv_* {remote_log_root}; '
        'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true'
    )
    ssh(host, cmd, timeout=120)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--sys-tag', choices=('base_dp8', 'hisparse_dp8'), required=True)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--dataset-dir', required=True)
    ap.add_argument('--p-hosts', nargs='+', required=True)
    ap.add_argument('--d-hosts', nargs='+', required=True)
    ap.add_argument('--proxy-port', type=int, default=8195)
    ap.add_argument('--store-master-port', type=int, default=50055)
    ap.add_argument('--store-shard-gb', type=int, default=600)
    ap.add_argument('--lease-ttl', type=int, default=60000)
    ap.add_argument('--max-model-len', type=int, default=786432)
    ap.add_argument('--max-context-length', type=int, default=750000)
    ap.add_argument('--parallel', type=int, default=32)
    ap.add_argument('--duration', type=int, default=1800)
    ap.add_argument('--grace', type=float, default=600.0)
    ap.add_argument('--p-util', type=float, default=0.95)
    ap.add_argument('--d-util', type=float, default=0.93)
    ap.add_argument('--d-watermark', type=float, default=0.05)
    ap.add_argument('--p-chunk', type=int, default=4096)
    ap.add_argument('--d-chunk', type=int, default=2048)
    ap.add_argument('--host-pool-gib-per-dp', type=int, default=64)
    ap.add_argument('--spec-method', choices=('none', 'dspark', 'mtp'), default='none')
    ap.add_argument('--spec-k', type=int, default=3)
    ap.add_argument('--runner-branch', choices=('v2_upstream', 'ukv_v1'), default='v2_upstream')
    ap.add_argument('--skip-cleanup', action='store_true')
    args = ap.parse_args()

    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))

    case_dir = Path(args.run_dir)
    (case_dir / 'parts').mkdir(parents=True, exist_ok=True)
    (case_dir / 'store').mkdir(parents=True, exist_ok=True)
    remote_log_root = f'/tmp/m4_dp8_{case_dir.name}_{int(time.time())}'

    all_hosts = list(args.p_hosts) + list(args.d_hosts)
    no_proxy_str = ','.join(['127.0.0.1', 'localhost'] + all_hosts)

    instances = []
    for i, h in enumerate(args.p_hosts):
        instances.append({
            'name': f'p{i}',
            'role': 'prefill',
            'tp': 1,
            'pp': 1,
            'dp': 8,
            'hosts': [h],
            'gpus': '0,1,2,3,4,5,6,7',
            'port': 8100 + i,
            'bootstrap_port': 8998 + i,
        })
    for i, h in enumerate(args.d_hosts):
        instances.append({
            'name': f'd{i}',
            'role': 'decode',
            'tp': 1,
            'pp': 1,
            'dp': 8,
            'hosts': [h],
            'gpus': '0,1,2,3,4,5,6,7',
            'port': 8200 + i,
            'bootstrap_port': 8998,
        })

    status = {
        'group': args.sys_tag,
        'model': SERVED_MODEL,
        'max_model_len': args.max_model_len,
        'max_context_length': args.max_context_length,
        'parallel': args.parallel,
        'duration': args.duration,
        'grace': args.grace,
        'p_util': args.p_util,
        'd_util': args.d_util,
        'd_watermark': args.d_watermark,
        'host_pool_gib_per_dp': args.host_pool_gib_per_dp if args.sys_tag == 'hisparse_dp8' else 0,
        'spec_method': args.spec_method,
        'spec_k': args.spec_k if args.spec_method != 'none' else 0,
        'dataset_dir': args.dataset_dir,
        'instances': instances,
        'case_start_wall': time.time(),
        'start_wall': time.time(),
        'status': 'starting',
    }

    def save_status() -> None:
        (case_dir / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')

    save_status()
    signal.signal(
        signal.SIGTERM,
        lambda s, f: (_ for _ in ()).throw(KeyboardInterrupt('SIGTERM')),
    )

    proxy_proc = sampler_proc = client_proc = None
    try:
        log(f'=== [{args.sys_tag}] Cleaning {len(all_hosts)} hosts: {all_hosts} ===')
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_hosts)) as ex:
            list(ex.map(lambda h: cleanup_host(h, remote_log_root), all_hosts))
        for h in all_hosts:
            ssh(h, f'mkdir -p {remote_log_root}')
        time.sleep(3)

        # 1. Start shared MooncakeStore L3 across all hosts
        is_ukv_v1 = args.runner_branch == 'ukv_v1'
        py_bin = '/dockerdata/ukv3m/venv_hk0118/bin/python' if is_ukv_v1 else PY_BIN
        master_ip = args.p_hosts[0]
        mc_dir = ssh(
            master_ip,
            f"{py_bin} -c 'import mooncake, os; print(os.path.dirname(mooncake.__file__))'",
        ).strip()
        if not mc_dir:
            raise RuntimeError(f'Could not locate mooncake package on {master_ip}')
        log(f'=== Starting shared MooncakeStore L3 on {master_ip}:{args.store_master_port} ({len(all_hosts)}x{args.store_shard_gb}GB) ===')
        for h in all_hosts:
            mc_cfg = json.dumps({
                'mode': 'standalone-store',
                'metadata_server': 'P2PHANDSHAKE',
                'master_server_address': f'{master_ip}:{args.store_master_port}',
                'local_hostname': h,
                'global_segment_size': 0,
                'local_buffer_size': '4GB',
                'protocol': 'rdma',
                'device_name': DEVS_8NIC,
                'enable_offload': False,
            }, indent=2)
            ssh(h, f"cat > /tmp/mooncake_mistral4_dp8.json <<'EOF'\n{mc_cfg}\nEOF")

        ssh(
            master_ip,
            f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; '
            f'(setsid nohup {mc_dir}/mooncake_master --rpc_address {master_ip} '
            f'--rpc_port {args.store_master_port} --default_kv_lease_ttl {args.lease_ttl} '
            f'> {remote_log_root}/mc_master.log 2>&1 < /dev/null &)',
        )
        for _ in range(30):
            if port_open(master_ip, args.store_master_port):
                break
            time.sleep(1)
        else:
            raise RuntimeError('mooncake_master failed to bind')

        def _start_mc_client(idx_host: tuple[int, str]) -> None:
            idx, h = idx_host
            p = 19552 + idx
            ssh(
                h,
                f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY MC_MAX_MR_SIZE; '
                f'(setsid nohup {mc_dir}/mooncake_client --host {h} --port {p} '
                f'--master_server_address {master_ip}:{args.store_master_port} '
                f'--metadata_server P2PHANDSHAKE --protocol rdma --device_names {DEVS_8NIC} '
                f"--global_segment_size '{args.store_shard_gb} GB' "
                f'> {remote_log_root}/mc_client_{idx}.log 2>&1 < /dev/null &)',
            )
            time.sleep(5)
            for _ in range(300):
                if port_open(h, p):
                    log(f'  mooncake_client ({args.store_shard_gb}GB) READY on {h}:{p}')
                    return
                time.sleep(2)
            raise RuntimeError(f'mooncake_client failed to bind on {h}:{p}')

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_hosts)) as ex:
            list(ex.map(_start_mc_client, enumerate(all_hosts)))
        log('MooncakeStore L3 pools READY!')

        use_spec = args.spec_method != 'none'
        spec_flag = (
            f'--moe-backend humming '
            f'--speculative-config \'{{"method":"{args.spec_method}","num_speculative_tokens":{args.spec_k}}}\' '
            if use_spec
            else ''
        )
        if is_ukv_v1:
            ukv_tree = f'{AGX}/trees/kc1_mistral4_p16_dp4_786k:{AGX}/trees/kc1_mistral4_p16_dp4_786k_ext'
            spec_env = 'VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048 ' if use_spec else ''
            common_env = (
                'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
                'VLLM_PORT VLLM_PP_LAYER_PARTITION VLLM_PREFIX_CACHE_RETENTION_INTERVAL '
                'VLLM_USE_V2_MODEL_RUNNER VLLM_KV_CACHE_LAYOUT VLLM_HUMMING_INPUT_QUANT_CONFIG '
                'MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP; '
                'ulimit -l unlimited 2>/dev/null || true; '
                f'export no_proxy="{no_proxy_str}" NO_PROXY="{no_proxy_str}"; '
                f'export PYTHONPATH="{ukv_tree}"; '
                'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
                'VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 '
                'VLLM_ENGINE_READY_TIMEOUT_S=3600 '
                'VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_DEEP_GEMM_WARMUP=relax '
                'VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 '
                'VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 '
                'VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256 '
                'VLLM_HUMMING_MOE_GEMM_TYPE=indexed '
                'VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
                'VLLM_TAIL_LOGITS_GRAPH=0 '
                'UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 '
                f'{spec_env}'
                'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
                'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 '
                'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=7200 VLLM_MOONCAKE_CONNECTOR_TIMEOUT=3600 '
                'MOONCAKE_CONFIG_PATH=/tmp/mooncake_mistral4_dp8.json MC_MAX_MR_SIZE=1073741824;'
            )
        else:
            spec_env = (
                'VLLM_USE_V2_MODEL_RUNNER=1 VLLM_PREFIX_CACHE_RETENTION_INTERVAL=2048 '
                if use_spec
                else ''
            )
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
                'VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
                f'{spec_env}'
                'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
                'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 '
                'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=7200 VLLM_MOONCAKE_CONNECTOR_TIMEOUT=3600 '
                'MOONCAKE_CONFIG_PATH=/tmp/mooncake_mistral4_dp8.json MC_MAX_MR_SIZE=1073741824;'
            )

        # 2. Launch P nodes (PP1 x DP8+EP8)
        p_kv = json.dumps({
            'kv_connector': 'MultiConnector',
            'kv_role': 'kv_both',
            'kv_connector_extra_config': {
                'connectors': [
                    {'kv_connector': 'MooncakeStoreConnector', 'kv_role': 'kv_both'},
                    {
                        'kv_connector': 'MooncakeConnector',
                        'kv_role': 'kv_producer',
                        'kv_connector_extra_config': {
                            'mooncake_protocol': 'rdma',
                            'device_name': DEVS_8NIC,
                        },
                    },
                ],
            },
        }, separators=(',', ':'))

        p_moe_env = 'VLLM_HUMMING_MOE_GEMM_TYPE=indexed ' if use_spec else ''
        p_ws_factor = 2
        p_max_seqs = 32 if use_spec else 128
        p_v2_only_flags = (
            ''
            if is_ukv_v1
            else (
                '--no-enable-extensible-kv-cache '
                f'--attention-config \'{{"sparse_mla_prefill_workspace_factor":{p_ws_factor}}}\' '
            )
        )
        for i, h in enumerate(args.p_hosts):
            pport = 8100 + i
            bport = 8998 + i
            log(f'Launching P{i} (DEP8, branch={args.runner_branch}, max_len={args.max_model_len}, u={args.p_util}, spec={args.spec_method}) on {h}:{pport}')
            ssh(
                h,
                f'{common_env} export VLLM_HOST_IP="{h}" VLLM_MOONCAKE_BOOTSTRAP_PORT={bport} {p_moe_env}; '
                f'(setsid nohup {py_bin} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" {MISTRAL_FLAGS} '
                f'--tensor-parallel-size 1 --pipeline-parallel-size 1 '
                f'--data-parallel-size 8 --data-parallel-size-local 8 '
                f'--data-parallel-address "{h}" --data-parallel-rpc-port 29550 '
                f'--enable-expert-parallel --api-server-count 1 --port {pport} '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len {args.max_model_len} '
                f'--max-num-batched-tokens {args.p_chunk} --max-num-seqs {p_max_seqs} '
                f'--enable-chunked-prefill --enable-prefix-caching --enforce-eager '
                f'--no-async-scheduling '
                f'--gpu-memory-utilization {args.p_util} '
                f'{p_v2_only_flags}'
                f'{spec_flag}'
                f'--seed 42 --no-enable-log-requests --host 0.0.0.0 '
                f'--kv-transfer-config \'{p_kv}\' '
                f'> {remote_log_root}/p{i}_r0.log 2>&1 < /dev/null &)',
            )

        # 3. Launch D nodes (PP1 x DP8+EP8): Base DP8 vs HiSparse DP8 (strict 1-bit parity)
        if is_ukv_v1:
            d_comp_sizes = (
                [4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 80, 96, 128]
                if use_spec
                else [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 64]
            )
            d_comp = json.dumps({
                'mode': 0,
                'cudagraph_mode': 'FULL_DECODE_ONLY',
                'cudagraph_capture_sizes': d_comp_sizes,
                'max_cudagraph_capture_size': max(d_comp_sizes),
            }, separators=(',', ':'))
        else:
            d_cg_sizes = (
                [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
                if use_spec
                else [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 64]
            )
            d_comp = json.dumps({
                'mode': 0,
                'cudagraph_mode': 'FULL_DECODE_ONLY',
                'decode_cudagraph_capture_request_sizes': d_cg_sizes,
            }, separators=(',', ':'))

        if args.sys_tag == 'hisparse_dp8':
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
                                'host_pool_gib': args.host_pool_gib_per_dp,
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

        d_moe_env = 'VLLM_HUMMING_MOE_GEMM_TYPE=indexed ' if use_spec else ''
        d_max_seqs = 32 if use_spec else 256
        d_v2_only_flags = '' if is_ukv_v1 else '--no-enable-extensible-kv-cache '
        for i, h in enumerate(args.d_hosts):
            dport = 8200 + i
            log(f'Launching D{i} ({args.sys_tag}, branch={args.runner_branch}, DEP8, max_len={args.max_model_len}, u={args.d_util}, spec={args.spec_method}) on {h}:{dport}')
            ssh(
                h,
                f'{d_compact} {common_env} export VLLM_HOST_IP="{h}" VLLM_MOONCAKE_BOOTSTRAP_PORT=8998 {d_moe_env}; '
                f'(setsid nohup {py_bin} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" {MISTRAL_FLAGS} '
                f'--tensor-parallel-size 1 --pipeline-parallel-size 1 '
                f'--data-parallel-size 8 --data-parallel-size-local 8 '
                f'--data-parallel-address "{h}" --data-parallel-rpc-port 29650 '
                f'--enable-expert-parallel --api-server-count 1 --port {dport} '
                f'--kv-cache-dtype fp8_ds_mla --max-model-len {args.max_model_len} '
                f'--max-num-batched-tokens {args.d_chunk} --max-num-seqs {d_max_seqs} '
                f'--enable-chunked-prefill --no-enable-prefix-caching '
                f'{d_v2_only_flags}'
                f'--gpu-memory-utilization {args.d_util} --watermark {args.d_watermark} '
                f'{d_attn} '
                f'{spec_flag}'
                f'--compilation-config \'{d_comp}\' '
                f'--seed 42 --no-enable-log-requests --host 0.0.0.0 '
                f'--kv-transfer-config \'{d_kv}\' '
                f'> {remote_log_root}/d{i}_r0.log 2>&1 < /dev/null &)',
                timeout=180,
            )

        # 4. Wait for all P and D health endpoints
        endpoints = (
            [(f'p{i}', f'http://{h}:{8100 + i}/health') for i, h in enumerate(args.p_hosts)]
            + [(f'd{i}', f'http://{h}:{8200 + i}/health') for i, h in enumerate(args.d_hosts)]
        )
        log(f'Waiting for {len(endpoints)} P/D endpoints to report /health...')
        deadline = time.monotonic() + 1200.0
        while True:
            up = {k: healthy(u) for k, u in endpoints}
            n_up = sum(up.values())
            if n_up == len(endpoints):
                break
            if time.monotonic() > deadline:
                down = [k for k, v in up.items() if not v]
                raise TimeoutError(f'Endpoints did not become healthy: {down}')
            log(f'  health: {n_up}/{len(endpoints)} up ({up})')
            time.sleep(15)
        status['ready_wall'] = time.time()
        log(f'All {len(endpoints)} endpoints HEALTHY in {status["ready_wall"] - status["start_wall"]:.0f}s!')

        # 5. Start mc_proxy with request_log and handoff_log
        p_ports = [str(8100 + i) for i in range(len(args.p_hosts))]
        b_ports = [str(8998 + i) for i in range(len(args.p_hosts))]
        d_ports = [str(8200 + i) for i in range(len(args.d_hosts))]
        proxy_cmd = [
            CLIENT_PY, PROXY_SCRIPT,
            '--host', '127.0.0.1',
            '--port', str(args.proxy_port),
            '--prefiller-hosts', *args.p_hosts,
            '--prefiller-ports', *p_ports,
            '--prefiller-bootstrap-ports', *b_ports,
            '--prefiller-dp-size', '8',
            '--decoder-hosts', *args.d_hosts,
            '--decoder-ports', *d_ports,
            '--prefill-routing', 'session',
            '--decode-routing', 'least_loaded',
            '--pd-protocol', 'mooncake',
            '--request-log', str(case_dir / 'requests.jsonl'),
            '--handoff-log', str(case_dir / 'handoff.jsonl'),
        ]
        env = dict(
            os.environ,
            HF_HUB_OFFLINE='1',
            HF_HOME='/dockerdata/.cache/huggingface',
            AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID='true',
            AIPERF_DATASET_MMAP_BASE_PATH=f'{AGX}/aiperf_mmap_cache',
            no_proxy=no_proxy_str,
            NO_PROXY=no_proxy_str,
            PYTHONPATH=SC12N,
        )
        for k in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
            env.pop(k, None)

        proxy_log_fp = (case_dir / 'proxy.log').open('w', buffering=1)
        proxy_proc = subprocess.Popen(
            proxy_cmd, stdout=proxy_log_fp, stderr=subprocess.STDOUT,
            env=env, start_new_session=True,
        )
        for _ in range(60):
            if healthy(f'http://127.0.0.1:{args.proxy_port}/healthcheck'):
                break
            time.sleep(1)
        else:
            raise RuntimeError('mc_proxy failed to start')

        # 6. Cross-route QA handshake (19 * 27 = 513)
        log('Running cross-route QA handshake (19 * 27 = 513)...')
        for p in range(len(args.p_hosts)):
            for d in range(len(args.d_hosts)):
                out = json.loads(post_json(
                    f'http://127.0.0.1:{args.proxy_port}/v1/chat/completions',
                    {
                        'model': SERVED_MODEL,
                        'messages': [{'role': 'user', 'content': 'Compute 19 * 27. Reply with just the number.'}],
                        'max_tokens': 256,
                        'temperature': 0.0,
                    },
                    {'X-PD-Route': f'{p}:0,{d}'},
                ))
                msg = out['choices'][0]['message']
                txt = (msg.get('content') or '') + (msg.get('reasoning') or '') + (msg.get('reasoning_content') or '')
                if '513' not in txt:
                    raise RuntimeError(f'QA failed on route P{p}:0 -> D{d}: {txt[:200]!r}')
                log(f'  QA route P{p}:0 -> D{d} PASS (513)')

        for fn in ('requests.jsonl', 'handoff.jsonl'):
            fp = case_dir / fn
            if fp.exists():
                fp.rename(case_dir / f'{fn}.qa')

        # 7. Start 1 Hz sampler (metrics.jsonl)
        local_ips = set(subprocess.run(['hostname', '-I'], capture_output=True, text=True).stdout.split())
        local_ip = next((h for h in all_hosts if h in local_ips), '127.0.0.1')
        sampler_cmd = [
            CLIENT_PY, SAMPLER_SCRIPT,
            '--local-ip', local_ip,
            '--interval', '1.0',
            '--duration', '14400.0',
            '--output', str(case_dir / 'metrics.jsonl'),
        ]
        for inst in instances:
            sampler_cmd.extend(['--instance', f"{inst['name']}={inst['role']}@{inst['hosts'][0]}:{inst['port']}"])
        for h in all_hosts:
            if h not in local_ips:
                sampler_cmd.extend(['--remote-gpu-ssh', f"{h}={' '.join(SSH)} root@{h}"])
        sampler_log_fp = (case_dir / 'sampler.log').open('w', buffering=1)
        sampler_proc = subprocess.Popen(
            sampler_cmd, stdout=sampler_log_fp, stderr=subprocess.STDOUT,
            env=env, start_new_session=True,
        )

        # 8. Launch AIPerf AgentX MVP benchmark
        aiperf_cmd = [
            CLIENT_PY, '-m', 'aiperf', 'profile',
            '--scenario', 'inferencex-agentx-mvp',
            '--url', f'http://127.0.0.1:{args.proxy_port}',
            '--endpoint-type', 'chat',
            '--model', SERVED_MODEL,
            '--concurrency', str(args.parallel),
            '--benchmark-duration', str(float(args.duration)),
            '--random-seed', '42',
            '--use-server-token-count',
            '--artifact-dir', str(case_dir / 'perf_out' / 'aiperf'),
            '--ui', 'simple',
            '--tokenizer', TOKENIZER,
            '--request-timeout-seconds', '10800',
            '--benchmark-grace-period', str(args.grace),
            '--max-context-length', str(args.max_context_length),
            '--num-dataset-entries', str(args.parallel),
            '--hf-weka-dataset', args.dataset_dir,
            '--unsafe-override',
            '--burst-phase-starts',
        ]
        status['command'] = aiperf_cmd
        status['client_start_wall'] = time.time()
        status['status'] = 'running'
        save_status()

        aiperf_log = case_dir / 'perf_out' / 'aiperf' / 'logs' / 'aiperf.log'
        with (case_dir / 'client.log').open('w', buffering=1) as client_log:
            client_proc = subprocess.Popen(
                aiperf_cmd, cwd=case_dir, stdout=client_log, stderr=subprocess.STDOUT,
                env=env, start_new_session=True,
            )
            tick = 0
            while client_proc.poll() is None:
                time.sleep(15)
                tick += 1
                if tick % 2 == 0:
                    elapsed = time.time() - status['client_start_wall']
                    n_req = sum(1 for _ in open(case_dir / 'requests.jsonl')) if (case_dir / 'requests.jsonl').exists() else 0
                    log(f'  [{args.sys_tag} t={elapsed:6.0f}s] requests_dispatched={n_req}')
                if aiperf_log.exists() and 'entered FAILED state' in aiperf_log.read_text(errors='ignore'):
                    raise RuntimeError('AIPerf record processor entered FAILED state')

        status['client_end_wall'] = time.time()
        status['client_returncode'] = client_proc.returncode
        if client_proc.returncode != 0:
            raise RuntimeError(f'AIPerf exited with code {client_proc.returncode}')
        if aiperf_log.exists() and 'aborting run early' in aiperf_log.read_text(errors='ignore'):
            raise RuntimeError('AIPerf aborted early')
        status['status'] = 'completed'
        log(f'=== [{args.sys_tag}] BENCHMARK COMPLETED SUCCESSFULLY ===')
    except BaseException as exc:
        status['status'] = 'failed'
        status['error'] = f'{type(exc).__name__}: {exc}'
        log(f'FAILED: {status["error"]}')
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for proc in (client_proc, sampler_proc, proxy_proc):
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                    proc.wait(timeout=30)
                except Exception:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass

        # Collect remote part & store logs before teardown
        for i, h in enumerate(args.p_hosts):
            out = ssh(h, f'cat {remote_log_root}/p{i}_r0.log 2>/dev/null || true', timeout=120)
            (case_dir / 'parts' / f'p{i}_r0.log').write_text(out, encoding='utf-8')
        for i, h in enumerate(args.d_hosts):
            out = ssh(h, f'cat {remote_log_root}/d{i}_r0.log 2>/dev/null || true', timeout=120)
            (case_dir / 'parts' / f'd{i}_r0.log').write_text(out, encoding='utf-8')
        master_out = ssh(args.p_hosts[0], f'cat {remote_log_root}/mc_master.log 2>/dev/null || true', timeout=60)
        (case_dir / 'store' / 'master.log').write_text(master_out, encoding='utf-8')
        for idx, h in enumerate(all_hosts):
            cout = ssh(h, f'cat {remote_log_root}/mc_client_{idx}.log 2>/dev/null || true', timeout=60)
            (case_dir / 'store' / f'client_{idx}_{h}.log').write_text(cout, encoding='utf-8')

        if not args.skip_cleanup:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_hosts)) as ex:
                list(ex.map(lambda h: cleanup_host(h, remote_log_root), all_hosts))
        status['end_wall'] = time.time()
        save_status()
        log(f'END [{args.sys_tag}] status={status["status"]}')
        if status['status'] != 'completed':
            sys.exit(1)


if __name__ == '__main__':
    main()
