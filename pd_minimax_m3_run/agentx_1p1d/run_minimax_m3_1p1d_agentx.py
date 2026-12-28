#!/usr/bin/env python3
"""Unified 1P1D (2 nodes, 16x H20-3e) MiniMax-M3 AgentX benchmark driver.

Supports apples-to-apples pure PD baseline comparison between vLLM and SGLang
(plus SGLang HiSparse via --mode hisparse) using the exact same:
  - Model: MiniMaxAI/MiniMax-M3 (BF16, No-MTP, context_len=202752, page/block=128)
  - Topology:
      * --topo tp8    : P = TP8+EP8 (PP1), D = TP8+EP8 (PP1)  [default, SGLang validated]
      * --topo dp2tp4 : P = DP2+TP4+EP8 (PP1, attn_tp=4), D = DP2+TP4+EP8 (PP1, attn_tp=4)
  - Shared RDMA MooncakeStore L3 pool on P host (450 GB across mlx5_bond_1..8, lease=60s)
    (disable with --no-store for pure GPU-only PD ablation)
  - Workload: AIPerf inferencex-agentx-mvp on semianalysisai/cc-traces-weka-062126-256k
    (--max-context-length 200000, --random-seed 42, --burst-phase-starts,
     --benchmark-duration 1800s, --benchmark-grace-period 600s)

Examples:
  # 1) vLLM pure PD baseline (1P1D, TP8+EP8, P+MooncakeStore, P32):
  /dockerdata/ukv3m/venv_hk0118/bin/python -u \\
    pd_minimax_m3_run/agentx_1p1d/run_minimax_m3_1p1d_agentx.py \\
    --engine vllm --mode baseline --topo tp8 \\
    --p-host <P_IP> --d-host <D_IP> --parallel 32 \\
    --tag m3_1p1d_vllm_base_tp8_p32

  # 2) SGLang pure PD baseline (1P1D, TP8+EP8, P+HiCache MooncakeStore, P32):
  /dockerdata/ukv3m/venv_hk0118/bin/python -u \\
    pd_minimax_m3_run/agentx_1p1d/run_minimax_m3_1p1d_agentx.py \\
    --engine sglang --mode baseline --topo tp8 \\
    --p-host <P_IP> --d-host <D_IP> --parallel 32 \\
    --tag m3_1p1d_sglang_base_tp8_p32

  # 3) SGLang HiSparse (1P1D, TP8+EP8, D HiSparse host offload, P32/P64):
  /dockerdata/ukv3m/venv_hk0118/bin/python -u \\
    pd_minimax_m3_run/agentx_1p1d/run_minimax_m3_1p1d_agentx.py \\
    --engine sglang --mode hisparse --topo tp8 \\
    --p-host <P_IP> --d-host <D_IP> --parallel 64 \\
    --tag m3_1p1d_sglang_hisparse_tp8_p64
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

AGX = "/dockerdata/ukv3m/agentx_repro"
SCRIPTS3M = f"{AGX}/scripts3m"
CLIENT_PY = f"{AGX}/aiperf-venv/bin/python"
VLLM_PY = "/dockerdata/ukv3m/venv_hk0118/bin/python"
VLLM_TREE = "/dockerdata/wt-ukv-glm51-dp4"
SGLANG_PY = "/dockerdata/sglang/.venv/bin/python"
SGL_ROUTER = "/dockerdata/sglang/.venv/bin/sgl-router"
RUN_ROOT = "/dockerdata/ukv3m/agentx_repro/runs_minimax_m3_1p1d"

DATASET_DIR = (
    "/dockerdata/.cache/huggingface/hub/"
    "datasets--semianalysisai--cc-traces-weka-062126-256k/"
    "snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740"
)
SERVED_MODEL = "minimax-m3"
DEVS_8NIC = (
    "mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,"
    "mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"
)
UCX_8NIC = (
    "mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,"
    "mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1"
)
MASTER_PORT = 50065
P_PORT = 8100
D_PORT = 8200
BOOTSTRAP_PORT = 8998
NIXL_P_SIDE_PORT = 5559
NIXL_D_SIDE_PORT = 5659

SSH = [
    "ssh",
    "-o", "BatchMode=yes",
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "LogLevel=ERROR",
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=30",
    "-p", "36022",
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def log(msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {msg}', flush=True)


def ssh(host: str, cmd: str, timeout: float = 180.0, check: bool = False) -> str:
    res = subprocess.run(
        SSH + [f"root@{host}", cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if check and res.returncode != 0:
        raise RuntimeError(
            f"ssh({host}) exited {res.returncode}: stdout={res.stdout[-400:]!r} "
            f"stderr={res.stderr[-400:]!r}"
        )
    return res.stdout


def healthy(url: str, timeout: float = 3.0) -> bool:
    try:
        with OPENER.open(url, timeout=timeout) as resp:
            return resp.status == 200
    except OSError:
        return False


def post_json(url: str, body: dict, headers: dict | None = None, timeout: float = 900.0) -> str:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def port_open(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=2).close()
        return True
    except OSError:
        return False


def resolve_model_path(host: str, explicit_path: str | None) -> str:
    if explicit_path:
        return explicit_path
    out = ssh(
        host,
        "du -sbL /dockerdata/.cache/huggingface/hub/models--MiniMaxAI--MiniMax-M3/snapshots/* 2>/dev/null "
        "| awk '$1 > 700000000000 {print $2}' | head -n 1",
    ).strip()
    if not out:
        raise RuntimeError(
            f"MiniMax-M3 weights (~796GB) not found on {host}. "
            "Run sync_minimax_m3_env.sh --sync-model first."
        )
    return out


def cleanup_host(host: str) -> None:
    cmd = (
        "ps -eo pid=,args= | awk -v me=$$ "
        "'{pid=$1; $1=\"\"; a=$0; "
        "if (pid != me && (a ~ /vllm\\.entrypoints|VLLM::|sglang\\.launch_server|sglang::|sgl-router|mooncake_client|mooncake_master|ukv_pair_proxy/)) print pid}' "
        "| xargs -r kill -9 2>/dev/null || true; "
        "rm -f /tmp/mooncake_m3_1p1d.json /tmp/sglang_mooncake_m3_1p1d.json 2>/dev/null || true"
    )
    ssh(host, cmd, timeout=60)


def start_mooncake_store(
    p_host: str,
    run_dir: str,
    pool_gb: int,
    lease_ttl: int,
    engine_py: str,
) -> int:
    mc_dir = ssh(
        p_host,
        f'{engine_py} -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))"',
        check=True,
    ).strip()
    ssh(p_host, f"mkdir -p {run_dir}/store")
    ssh(
        p_host,
        f"unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; "
        f"(setsid nohup {mc_dir}/mooncake_master "
        f"--rpc_address {p_host} --rpc_port {MASTER_PORT} "
        f"--metrics_port 19005 --default_kv_lease_ttl {lease_ttl} "
        f"> {run_dir}/store/master.log 2>&1 < /dev/null &)",
    )
    for _ in range(60):
        if port_open(p_host, MASTER_PORT):
            log(f"mooncake_master READY on {p_host}:{MASTER_PORT} (lease_ttl={lease_ttl}ms)")
            break
        time.sleep(1)
    else:
        raise RuntimeError(f"mooncake_master failed to start on {p_host}:{MASTER_PORT}")

    pool_port = int(
        ssh(
            p_host,
            f'{engine_py} -c "'
            "import socket\n"
            "for p in range(50070, 50085):\n"
            "  s = socket.socket()\n"
            "  s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
            f"  try: s.bind(('{p_host}', p)); s.close(); print(p); break\n"
            "  except OSError: s.close()\n"
            '"',
        ).strip()
        or "50070"
    )
    ssh(
        p_host,
        f"unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; "
        f"export MC_MAX_MR_SIZE=1073741824; "
        f"(setsid nohup {mc_dir}/mooncake_client "
        f"--host {p_host} --port {pool_port} "
        f"--master_server_address {p_host}:{MASTER_PORT} "
        f"--metadata_server P2PHANDSHAKE --protocol rdma "
        f'--device_names {DEVS_8NIC} --global_segment_size "{pool_gb} GB" '
        f"> {run_dir}/store/client.log 2>&1 < /dev/null &)",
    )
    time.sleep(5)
    for _ in range(180):
        if port_open(p_host, pool_port):
            log(f"mooncake_client pool ({pool_gb} GB) READY on {p_host}:{pool_port}")
            return pool_port
        time.sleep(2)
    raise RuntimeError(f"mooncake_client pool failed to start on {p_host}:{pool_port}")


def write_mooncake_configs(p_host: str, d_host: str, engine: str) -> None:
    if engine == "vllm":
        cfg = json.dumps(
            {
                "mode": "standalone-store",
                "metadata_server": "P2PHANDSHAKE",
                "master_server_address": f"{p_host}:{MASTER_PORT}",
                "local_hostname": p_host,
                "global_segment_size": 0,
                "local_buffer_size": "2GB",
                "protocol": "rdma",
                "device_name": DEVS_8NIC,
                "enable_offload": False,
            },
            indent=2,
        )
        ssh(p_host, f"cat > /tmp/mooncake_m3_1p1d.json <<'EOF'\n{cfg}\nEOF")
    else:
        cfg = json.dumps(
            {
                "local_hostname": p_host,
                "metadata_server": "P2PHANDSHAKE",
                "master_server_address": f"{p_host}:{MASTER_PORT}",
                "global_segment_size": 0,
                "local_buffer_size": 2 * 1024 * 1024 * 1024,
                "protocol": "rdma",
                "device_name": DEVS_8NIC,
                "standalone_storage": False,
                "check_server": False,
            },
            indent=2,
        )
        ssh(p_host, f"cat > /tmp/sglang_mooncake_m3_1p1d.json <<'EOF'\n{cfg}\nEOF")


def launch_vllm_1p1d(args: argparse.Namespace, p_model: str, d_model: str, run_dir: str) -> None:
    no_proxy = f"127.0.0.1,localhost,{args.p_host},{args.d_host}"
    base_env = (
        "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY "
        "CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY VLLM_USE_V2_MODEL_RUNNER "
        "VLLM_PORT VLLM_KV_CACHE_LAYOUT VLLM_PREFIX_CACHE_RETENTION_INTERVAL; "
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{VLLM_TREE}"; '
        "export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
        "VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 "
        "VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1 "
        "VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 VLLM_DEEP_GEMM_WARMUP=skip "
        "FLASHINFER_USE_CUDA_NORM=1 "
        "NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond "
        "NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 "
        "NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all "
        f"UCX_NET_DEVICES={UCX_8NIC} "
        "UNIFIED_KV=0 UNIFIED_KV_PEER_FETCH=0 UNIFIED_KV_CONSERVE_POOL=0 "
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False; "
    )

    if args.topo == "tp8":
        par_flags = "--tensor-parallel-size 8 --enable-expert-parallel"
    elif args.topo == "dp2tp4":
        par_flags = "--tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel"
    else:
        raise ValueError(f"Unsupported topo: {args.topo}")

    lm_only = "--language-model-only" if args.vllm_language_model_only else ""
    parser_flags = (
        "--reasoning-parser minimax_m3 --tool-call-parser minimax_m3 --enable-auto-tool-choice"
    )
    common_flags = (
        f"--served-model-name {SERVED_MODEL} --trust-remote-code {lm_only} "
        f"{parser_flags} --block-size 128 --kv-cache-dtype auto "
        f"--attention-config '{{\"indexer_kv_dtype\":\"bf16\"}}' "
        f"--moe-backend triton --max-model-len {args.max_model_len} "
        f"--enable-chunked-prefill --seed 42 --no-enable-log-requests "
        f"--host 0.0.0.0 {par_flags} "
    )

    if args.with_store:
        p_kv = json.dumps(
            {
                "kv_connector": "MultiConnector",
                "kv_role": "kv_producer",
                "kv_connector_extra_config": {
                    "connectors": [
                        {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                        {
                            "kv_connector": "MooncakeStoreConnector",
                            "kv_role": "kv_both",
                            "kv_connector_extra_config": {"save_on_finalize": True},
                        },
                    ]
                },
            },
            separators=(",", ":"),
        )
        p_store_env = (
            "export MOONCAKE_CONFIG_PATH=/tmp/mooncake_m3_1p1d.json "
            "MC_MAX_MR_SIZE=1073741824 VLLM_MOONCAKE_LOAD_RECV_THREADS=4; "
        )
    else:
        p_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
        p_store_env = ""

    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
    d_cg_sizes = list(range(1, 33)) + [36, 40, 44, 48, 56, 64]
    d_comp = json.dumps(
        {
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": d_cg_sizes,
            "max_cudagraph_capture_size": 64,
        },
        separators=(",", ":"),
    )

    ssh(args.p_host, f"mkdir -p {run_dir}")
    ssh(args.d_host, f"mkdir -p {run_dir}")

    p_cmd = (
        f"{base_env}{p_store_env}"
        f'export VLLM_HOST_IP="{args.p_host}" '
        f'VLLM_NIXL_SIDE_CHANNEL_HOST="{args.p_host}" '
        f"VLLM_NIXL_SIDE_CHANNEL_PORT={NIXL_P_SIDE_PORT}; "
        f"(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve \"{p_model}\" "
        f"{common_flags} --port {P_PORT} "
        f"--max-num-batched-tokens {args.p_chunk} --max-num-seqs {args.max_num_seqs} "
        f"--gpu-memory-utilization {args.p_util} --enable-prefix-caching "
        f"--enforce-eager "
        f"--kv-transfer-config '{p_kv}' "
        f"> {run_dir}/prefill.log 2>&1 < /dev/null &)"
    )
    d_cmd = (
        f"{base_env}"
        f'export VLLM_HOST_IP="{args.d_host}" '
        f'VLLM_NIXL_SIDE_CHANNEL_HOST="{args.d_host}" '
        f"VLLM_NIXL_SIDE_CHANNEL_PORT={NIXL_D_SIDE_PORT} "
        f"VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0; "
        f"(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve \"{d_model}\" "
        f"{common_flags} --port {D_PORT} "
        f"--max-num-batched-tokens {args.d_chunk} --max-num-seqs {args.max_num_seqs} "
        f"--gpu-memory-utilization {args.d_util} --no-enable-prefix-caching "
        f"--compilation-config '{d_comp}' "
        f"--kv-transfer-config '{d_kv}' "
        f"> {run_dir}/decode.log 2>&1 < /dev/null &)"
    )
    ssh(args.p_host, p_cmd)
    ssh(args.d_host, d_cmd)
    log(
        f"[vLLM {args.mode} {args.topo}] Launched P on {args.p_host}:{P_PORT} "
        f"+ D on {args.d_host}:{D_PORT} (store={args.with_store})"
    )


def launch_sglang_1p1d(args: argparse.Namespace, p_model: str, d_model: str, run_dir: str) -> None:
    no_proxy = f"127.0.0.1,localhost,{args.p_host},{args.d_host}"
    base_env = (
        "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY "
        "CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; "
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        "export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
        "PYTHONHASHSEED=0 "
        "NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond "
        "NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 "
        "MC_MAX_MR_SIZE=1073741824 "
        "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3600 "
        "SGLANG_DISAGGREGATION_WAITING_TIMEOUT=3600 "
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False; "
    )

    if args.topo == "tp8":
        par_flags = "--tp-size 8 --ep-size 8"
        metrics_flags = "--enable-metrics"
    elif args.topo == "dp2tp4":
        par_flags = "--tp-size 8 --attn-dp-size 2 --ep-size 8"
        metrics_flags = "--enable-metrics --enable-metrics-for-all-schedulers"
    else:
        raise ValueError(f"Unsupported topo: {args.topo}")

    attn_backend = "triton" if args.mode == "hisparse" else args.sgl_attn_backend
    common_flags = (
        f"--served-model-name {SERVED_MODEL} --trust-remote-code "
        f"--reasoning-parser auto --tool-call-parser auto "
        f"{par_flags} --page-size 128 --context-length {args.max_model_len} "
        f"--attention-backend {attn_backend} --moe-runner-backend triton "
        f"--disaggregation-transfer-backend {args.sgl_pd_backend} "
        f"--disaggregation-ib-device {DEVS_8NIC} "
        f"--max-running-requests {args.max_num_seqs} "
        f"{metrics_flags} --host 0.0.0.0 "
    )

    if args.with_store:
        p_store_env = (
            "export SGLANG_HICACHE_MOONCAKE_CONFIG_PATH=/tmp/sglang_mooncake_m3_1p1d.json "
            "SGLANG_HICACHE_MOONCAKE_REUSE_TE=1; "
        )
        p_hicache_flags = (
            "--enable-hierarchical-cache "
            "--hicache-storage-backend mooncake "
            f"--hicache-write-policy {args.sgl_hicache_write_policy} "
            f"--hicache-ratio {args.sgl_hicache_ratio} "
            "--hicache-storage-prefetch-policy timeout "
        )
    else:
        p_store_env = ""
        p_hicache_flags = ""

    if args.mode == "hisparse":
        hs_cfg = json.dumps(
            {
                "device_buffer_size": args.hisparse_device_buffer_size,
                "host_to_device_ratio": args.hisparse_host_to_device_ratio,
            },
            separators=(",", ":"),
        )
        d_extra_flags = (
            "--mm-attention-backend triton_attn "
            "--disable-prefill-cuda-graph "
            "--enable-hisparse "
            f"--hisparse-config '{hs_cfg}' "
            f"--num-reserved-decode-tokens {args.hisparse_reserved_decode_tokens} "
        )
    else:
        d_extra_flags = ""

    ssh(args.p_host, f"mkdir -p {run_dir}")
    ssh(args.d_host, f"mkdir -p {run_dir}")

    p_cmd = (
        f"{base_env}{p_store_env}"
        f"(setsid nohup {SGLANG_PY} -m sglang.launch_server "
        f'--model-path "{p_model}" {common_flags} '
        f"--port {P_PORT} --disaggregation-mode prefill "
        f"--disaggregation-bootstrap-port {BOOTSTRAP_PORT} "
        f"--chunked-prefill-size {args.p_chunk} "
        f"--mem-fraction-static {args.p_util} "
        f"--disable-decode-cuda-graph --disable-prefill-cuda-graph "
        f"{p_hicache_flags}"
        f"> {run_dir}/prefill.log 2>&1 < /dev/null &)"
    )
    d_cmd = (
        f"{base_env}"
        f"(setsid nohup {SGLANG_PY} -m sglang.launch_server "
        f'--model-path "{d_model}" {common_flags} '
        f"--port {D_PORT} --disaggregation-mode decode "
        f"--mem-fraction-static {args.d_util} "
        f"--disable-radix-cache "
        f"--cuda-graph-max-bs-decode 64 "
        f"{d_extra_flags}"
        f"> {run_dir}/decode.log 2>&1 < /dev/null &)"
    )
    ssh(args.p_host, p_cmd)
    ssh(args.d_host, d_cmd)
    log(
        f"[SGLang {args.mode} {args.topo}] Launched P on {args.p_host}:{P_PORT} "
        f"+ D on {args.d_host}:{D_PORT} (attn={attn_backend}, pd={args.sgl_pd_backend}, store={args.with_store})"
    )


def extract_kv_capacity_from_logs(host: str, log_path: str, engine: str) -> dict:
    info: dict = {}
    text = ssh(host, f"head -n 600 '{log_path}' 2>/dev/null || true")
    if engine == "vllm":
        m = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", text)
        if m:
            info["kv_tokens"] = int(m.group(1).replace(",", ""))
        m2 = re.search(r"Available KV cache memory:\s*([\d.]+)\s*GiB", text)
        if m2:
            info["kv_gib"] = float(m2.group(1))
    else:
        m = re.search(r"KV Cache is allocated\.\s*#tokens:\s*([\d,]+)", text)
        if m:
            info["kv_tokens"] = int(m.group(1).replace(",", ""))
        m2 = re.search(r"K size:\s*([\d.]+)\s*GB,\s*V size:\s*([\d.]+)\s*GB", text)
        if m2:
            info["kv_gib"] = round(float(m2.group(1)) + float(m2.group(2)), 2)
    return info


def parse_metrics_snapshot(url: str, engine: str) -> dict:
    raw: dict[str, float] = {}
    try:
        with OPENER.open(f"{url}/metrics", timeout=5.0) as resp:
            text = resp.read().decode()
        if engine == "vllm":
            keys = (
                "vllm:generation_tokens_total",
                "vllm:prompt_tokens_total",
                "vllm:num_requests_running",
                "vllm:num_requests_waiting",
                "vllm:kv_cache_usage_perc",
                "vllm:num_preemptions_total",
                "vllm:prefix_cache_hits_total",
                "vllm:prefix_cache_queries_total",
            )
            for line in text.splitlines():
                if not line or line.startswith("#"):
                    continue
                for k in keys:
                    if line.startswith(k):
                        parts = line.rsplit(" ", 1)
                        if len(parts) == 2:
                            try:
                                raw[k] = raw.get(k, 0.0) + float(parts[1])
                            except ValueError:
                                pass
            return {
                "gen_tokens_total": raw.get("vllm:generation_tokens_total", 0.0),
                "prompt_tokens_total": raw.get("vllm:prompt_tokens_total", 0.0),
                "running": raw.get("vllm:num_requests_running", 0.0),
                "waiting": raw.get("vllm:num_requests_waiting", 0.0),
                "kv_usage": raw.get("vllm:kv_cache_usage_perc", 0.0),
                "preemptions": raw.get("vllm:num_preemptions_total", 0.0),
                "cache_hit_rate": (
                    raw.get("vllm:prefix_cache_hits_total", 0.0)
                    / max(raw.get("vllm:prefix_cache_queries_total", 0.0), 1.0)
                ),
            }
        else:
            sum_keys = (
                "sglang:generation_tokens_total",
                "sglang:prompt_tokens_total",
                "sglang:num_running_reqs",
                "sglang:num_queue_reqs",
                "sglang:num_retracted_requests_total",
                "sglang:gen_throughput",
            )
            avg_keys = (
                "sglang:token_usage",
                "sglang:cache_hit_rate",
            )
            counts: dict[str, int] = {}
            for line in text.splitlines():
                if not line or line.startswith("#"):
                    continue
                for k in sum_keys + avg_keys:
                    if line.startswith(k):
                        parts = line.rsplit(" ", 1)
                        if len(parts) == 2:
                            try:
                                raw[k] = raw.get(k, 0.0) + float(parts[1])
                                counts[k] = counts.get(k, 0) + 1
                            except ValueError:
                                pass
            return {
                "gen_tokens_total": raw.get("sglang:generation_tokens_total", 0.0),
                "prompt_tokens_total": raw.get("sglang:prompt_tokens_total", 0.0),
                "running": raw.get("sglang:num_running_reqs", 0.0),
                "waiting": raw.get("sglang:num_queue_reqs", 0.0),
                "kv_usage": (
                    raw.get("sglang:token_usage", 0.0)
                    / max(counts.get("sglang:token_usage", 1), 1)
                ),
                "preemptions": raw.get("sglang:num_retracted_requests_total", 0.0),
                "cache_hit_rate": (
                    raw.get("sglang:cache_hit_rate", 0.0)
                    / max(counts.get("sglang:cache_hit_rate", 1), 1)
                ),
            }
    except Exception:
        return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--engine", choices=("vllm", "sglang"), required=True)
    ap.add_argument("--mode", choices=("baseline", "hisparse"), default="baseline")
    ap.add_argument("--topo", choices=("tp8", "dp2tp4"), default="tp8")
    ap.add_argument("--p-host", required=True)
    ap.add_argument("--d-host", required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--parallel", type=int, default=32)
    ap.add_argument("--duration", type=int, default=1800)
    ap.add_argument("--grace", type=float, default=600.0)
    ap.add_argument("--max-model-len", type=int, default=202752)
    ap.add_argument("--max-context-length", type=int, default=200000)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--p-chunk", type=int, default=4096)
    ap.add_argument("--d-chunk", type=int, default=2048)
    ap.add_argument("--p-util", type=float, default=0.90)
    ap.add_argument("--d-util", type=float, default=0.90)
    ap.add_argument("--front-port", type=int, default=8310)
    ap.add_argument("--pool-gb", type=int, default=450)
    ap.add_argument("--lease-ttl", type=int, default=60000)
    ap.add_argument("--with-store", action="store_true", default=True)
    ap.add_argument("--no-store", dest="with_store", action="store_false")
    # Engine-specific tuning knobs
    ap.add_argument("--vllm-language-model-only", action="store_true", default=False,
                    help="Skip vision tower in vLLM (default False to match SGLang's memory footprint)")
    ap.add_argument("--sgl-attn-backend", choices=("triton", "fa3"), default="triton")
    ap.add_argument("--sgl-pd-backend", choices=("mooncake", "nixl"), default="mooncake")
    ap.add_argument("--sgl-hicache-ratio", type=float, default=2.0)
    ap.add_argument("--sgl-hicache-write-policy", default="write_through")
    ap.add_argument("--hisparse-device-buffer-size", type=int, default=4096)
    ap.add_argument("--hisparse-host-to-device-ratio", type=int, default=4)
    ap.add_argument("--hisparse-reserved-decode-tokens", type=int, default=2048)
    ap.add_argument("--skip-cleanup", action="store_true")
    args = ap.parse_args()

    if args.engine == "vllm" and args.mode == "hisparse":
        raise SystemExit("vLLM does not support HiSparse on MiniMax-M3; use --engine sglang --mode hisparse")

    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))

    run = Path(RUN_ROOT) / args.tag
    run.mkdir(parents=True, exist_ok=True)
    all_hosts = list(dict.fromkeys([args.p_host, args.d_host]))

    p_model = resolve_model_path(args.p_host, args.model_path)
    d_model = resolve_model_path(args.d_host, args.model_path)
    # Use local tokenizer path for AIPerf (on driver host)
    local_tok = resolve_model_path("127.0.0.1", args.model_path) if os.path.isdir("/dockerdata/.cache/huggingface/hub/models--MiniMaxAI--MiniMax-M3") else p_model

    status: dict = {
        "tag": args.tag,
        "engine": args.engine,
        "mode": args.mode,
        "topo": args.topo,
        "p_host": args.p_host,
        "d_host": args.d_host,
        "p_model": p_model,
        "d_model": d_model,
        "parallel": args.parallel,
        "duration": args.duration,
        "grace": args.grace,
        "p_util": args.p_util,
        "d_util": args.d_util,
        "p_chunk": args.p_chunk,
        "with_store": args.with_store,
        "sgl_attn_backend": args.sgl_attn_backend if args.engine == "sglang" else None,
        "sgl_pd_backend": args.sgl_pd_backend if args.engine == "sglang" else "nixl",
        "start_wall": time.time(),
        "status": "starting",
    }

    def save_status() -> None:
        (run / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    signal.signal(
        signal.SIGTERM,
        lambda s, f: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")),
    )
    front = client = None
    try:
        log(f"=== Cleaning hosts {all_hosts} ===")
        for h in all_hosts:
            cleanup_host(h)
        time.sleep(2)

        if args.with_store:
            engine_py = VLLM_PY if args.engine == "vllm" else SGLANG_PY
            log(f"=== Starting shared RDMA MooncakeStore ({args.pool_gb} GB) on {args.p_host} ===")
            start_mooncake_store(args.p_host, str(run), args.pool_gb, args.lease_ttl, engine_py)
            write_mooncake_configs(args.p_host, args.d_host, args.engine)

        if args.engine == "vllm":
            launch_vllm_1p1d(args, p_model, d_model, str(run))
        else:
            launch_sglang_1p1d(args, p_model, d_model, str(run))

        p_health = f"http://{args.p_host}:{P_PORT}/health"
        d_health = f"http://{args.d_host}:{D_PORT}/health"
        log("Waiting for P and D endpoints to report /health ...")
        deadline = time.monotonic() + 1800.0
        while True:
            p_ok = healthy(p_health)
            d_ok = healthy(d_health)
            if p_ok and d_ok:
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"Servers not healthy: P={p_ok} D={d_ok}")
            log(f"  health: P={p_ok} D={d_ok}")
            time.sleep(15)

        status["ready_wall"] = time.time()
        status["p_kv_cap"] = extract_kv_capacity_from_logs(args.p_host, f"{run}/prefill.log", args.engine)
        status["d_kv_cap"] = extract_kv_capacity_from_logs(args.d_host, f"{run}/decode.log", args.engine)
        save_status()
        log(
            f"P & D HEALTHY in {status['ready_wall'] - status['start_wall']:.0f}s! "
            f"P_kv_cap={status['p_kv_cap']} D_kv_cap={status['d_kv_cap']}"
        )

        # Launch front proxy / router
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            HF_HOME="/dockerdata/.cache/huggingface",
            AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID="true",
            AIPERF_DATASET_MMAP_BASE_PATH=f"{AGX}/aiperf_mmap_cache",
            no_proxy=",".join(["127.0.0.1", "localhost"] + all_hosts),
            NO_PROXY=",".join(["127.0.0.1", "localhost"] + all_hosts),
        )
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            env.pop(k, None)

        if args.engine == "vllm":
            front_cmd = [
                VLLM_PY, f"{SCRIPTS3M}/ukv_pair_proxy_rs.py",
                "--host", "0.0.0.0", "--port", str(args.front_port),
                "--prefiller-hosts", args.p_host,
                "--prefiller-ports", str(P_PORT),
                "--decoder-hosts", args.d_host,
                "--decoder-ports", str(D_PORT),
                "--prefillers-per-decoder", "1",
                "--no-require-unified-kv-handoff",
                "--ukv-max-resubmits", "0",
                "--request-log", str(run / "requests.jsonl"),
            ]
            router_ready_url = f"http://127.0.0.1:{args.front_port}/healthcheck"
        else:
            front_cmd = [
                SGL_ROUTER,
                "--model-id", SERVED_MODEL,
                "--no-tokenizer",
                "--worker-urls", f"http://{args.p_host}:{P_PORT}", f"http://{args.d_host}:{D_PORT}",
                "--policy", "round_robin",
                "--request-timeout-secs", "10800",
                "--stream-idle-timeout-secs", "1800",
                "--stale-request-timeout-secs", "10800",
                "--disable-circuit-breaker",
                "--host", "0.0.0.0",
                "--port", str(args.front_port),
            ]
            if args.topo == "dp2tp4":
                front_cmd.extend(["--dp-aware", "--dp-rank-policy", "least_in_flight"])
            router_ready_url = f"http://127.0.0.1:{args.front_port}/readyz"

        front_log = (run / "front_proxy.log").open("w", buffering=1)
        front = subprocess.Popen(
            front_cmd,
            stdout=front_log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        for _ in range(60):
            if healthy(router_ready_url):
                break
            time.sleep(2)
        else:
            raise RuntimeError(f"Front router failed readiness check: {router_ready_url}")
        log(f"Front router READY on 127.0.0.1:{args.front_port}")

        # Pre-flight accuracy & PD transfer smoke check
        log("Running pre-flight PD smoke accuracy check (19 * 27 = 513) ...")
        smoke_out = json.loads(
            post_json(
                f"http://127.0.0.1:{args.front_port}/v1/chat/completions",
                {
                    "model": SERVED_MODEL,
                    "messages": [
                        {"role": "user", "content": "Compute 19 * 27. Reply with just the number."}
                    ],
                    "max_tokens": 512,
                    "temperature": 0.0,
                },
            )
        )
        msg = smoke_out["choices"][0]["message"]
        txt = (msg.get("content") or "") + (msg.get("reasoning") or "") + (msg.get("reasoning_content") or "")
        if "513" not in txt:
            raise RuntimeError(f"Pre-flight accuracy check failed! response={txt[:300]!r}")
        if (run / "requests.jsonl").exists():
            (run / "requests.jsonl").rename(run / "requests_check.jsonl")
        log(f"Pre-flight smoke PASSED! usage={smoke_out.get('usage')}")

        # Launch AIPerf AgentX benchmark (same workload & parameters as GLM-5.1 report)
        aiperf_cmd = [
            CLIENT_PY, "-m", "aiperf", "profile",
            "--scenario", "inferencex-agentx-mvp",
            "--url", f"http://127.0.0.1:{args.front_port}",
            "--endpoint-type", "chat",
            "--model", SERVED_MODEL,
            "--concurrency", str(args.parallel),
            "--benchmark-duration", str(float(args.duration)),
            "--random-seed", "42",
            "--use-server-token-count",
            "--artifact-dir", str(run / "perf_out" / "aiperf"),
            "--ui", "simple",
            "--tokenizer", local_tok,
            "--request-timeout-seconds", "10800",
            "--benchmark-grace-period", str(args.grace),
            "--max-context-length", str(args.max_context_length),
            "--num-dataset-entries", str(args.parallel),
            "--hf-weka-dataset", DATASET_DIR,
            "--unsafe-override",
            "--burst-phase-starts",
        ]
        status["command"] = aiperf_cmd
        status["client_start_wall"] = time.time()
        status["status"] = "running"
        save_status()

        metrics_fp = (run / "metrics_timeline.jsonl").open("w", buffering=1)
        aiperf_log = run / "perf_out" / "aiperf" / "logs" / "aiperf.log"
        with (run / "client.log").open("w", buffering=1) as client_log:
            client = subprocess.Popen(
                aiperf_cmd,
                cwd=run,
                stdout=client_log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            prev_gen = None
            prev_t = None
            while client.poll() is None:
                time.sleep(30)
                now = time.time()
                pm = parse_metrics_snapshot(f"http://{args.p_host}:{P_PORT}", args.engine)
                dm = parse_metrics_snapshot(f"http://{args.d_host}:{D_PORT}", args.engine)
                gen_tot = dm.get("gen_tokens_total", 0.0)
                inst_tps = 0.0
                if prev_gen is not None and prev_t is not None and now > prev_t:
                    inst_tps = max(0.0, (gen_tot - prev_gen) / (now - prev_t))
                prev_gen, prev_t = gen_tot, now
                snap = {
                    "t": round(now - status["client_start_wall"], 1),
                    "wall": now,
                    "p": pm,
                    "d": dm,
                    "agg_gen_tok_s": round(inst_tps, 1),
                    "agg_d_running": round(dm.get("running", 0.0), 1),
                    "agg_d_waiting": round(dm.get("waiting", 0.0), 1),
                    "agg_p_running": round(pm.get("running", 0.0), 1),
                    "agg_p_waiting": round(pm.get("waiting", 0.0), 1),
                    "agg_preemptions": int(dm.get("preemptions", 0.0)),
                    "d_kv": round(dm.get("kv_usage", 0.0), 4),
                    "p_kv": round(pm.get("kv_usage", 0.0), 4),
                    "p_hit_rate": round(pm.get("cache_hit_rate", 0.0), 4),
                }
                metrics_fp.write(json.dumps(snap) + "\n")
                log(
                    f"  [t={snap['t']:6.0f}s] D gen={inst_tps:7.1f} tok/s | "
                    f"D_run={snap['agg_d_running']:4.0f} D_wait={snap['agg_d_waiting']:3.0f} "
                    f"preempt={snap['agg_preemptions']} | "
                    f"D_kv={snap['d_kv']*100:5.1f}% P_kv={snap['p_kv']*100:5.1f}% "
                    f"P_hit={snap['p_hit_rate']*100:5.1f}%"
                )
                if aiperf_log.exists() and "entered FAILED state" in aiperf_log.read_text(errors="ignore"):
                    raise RuntimeError("AIPerf record processor entered FAILED state")

        metrics_fp.close()
        status["client_end_wall"] = time.time()
        status["client_returncode"] = client.returncode
        if client.returncode != 0:
            raise RuntimeError(f"AIPerf exited with code {client.returncode}")
        if aiperf_log.exists() and "aborting run early" in aiperf_log.read_text(errors="ignore"):
            raise RuntimeError("AIPerf aborted early")
        status["status"] = "completed"
        log("=== 1P1D MiniMax-M3 AgentX BENCHMARK COMPLETED SUCCESSFULLY ===")
    except BaseException as exc:
        status["status"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        log(f"FAILED: {status['error']}")
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for proc in (client, front):
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                    proc.wait(timeout=30)
                except Exception:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass
        if not args.skip_cleanup:
            for h in all_hosts:
                try:
                    cleanup_host(h)
                except Exception:
                    pass
        status["end_wall"] = time.time()
        save_status()
        log(f"END status={status['status']}")


if __name__ == "__main__":
    main()
