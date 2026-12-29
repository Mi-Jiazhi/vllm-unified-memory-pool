#!/usr/bin/env python3
"""Two-round 64-GPU (4 x 1P1D PP2xTP4) GLM-5.1 149K cache policy & ratio ablation.

Measures unified-definition 78-layer Miss Rate via MissRecorder across 8 arms:
  Round 1 (Policy + TokenBuffer Size Sweep at r=12%):
    - A1_lru_r12_tb0   : r=0.12, eviction=lru, staging=page,  tokbuf=0
    - A2_hot_r12_tb0   : r=0.12, eviction=hot, staging=token, tokbuf=0
    - A3_hot_r12_tb256 : r=0.12, eviction=hot, staging=token, tokbuf=256
    - A4_hot_r12_tb512 : r=0.12, eviction=hot, staging=token, tokbuf=512
  Round 2 (Anchor + Resident Ratio Sweep at Hot + tokbuf=1024):
    - A5_hot_r12_tb1024: r=0.12, eviction=hot, staging=token, tokbuf=1024
    - A6_hot_r20_tb1024: r=0.20, eviction=hot, staging=token, tokbuf=1024
    - A7_hot_r30_tb1024: r=0.30, eviction=hot, staging=token, tokbuf=1024
    - A8_hot_r40_tb1024: r=0.40, eviction=hot, staging=token, tokbuf=1024
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

AGX = "/dockerdata/ukv3m/agentx_repro"
RUN_ROOT = Path(f"{AGX}/runs4p4d/glm51_cache_ablation_20261204")
PROMPTS_FILE = RUN_ROOT / "prompts_149k.json"
VLLM_PY = "/dockerdata/ukv3m/venv_hk0118/bin/python"
PROXY_SCRIPT = f"{AGX}/scripts3m/ukv_pair_proxy_rs.py"
MODEL_PATH = (
    "/dockerdata/.cache/huggingface/hub/"
    "models--zai-org--GLM-5.1-FP8/snapshots/"
    "f396cf805182f4ca10fa675e1a99815b3ca384db"
)
SERVED_MODEL = "glm-5.1"
TREE_PYTHONPATH = (
    f"{AGX}/diag_smcut:"
    f"{AGX}/trees/kc1_glm_p16_dp4:"
    f"{AGX}/trees/kc1_glm_p16_dp4_ext"
)

SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "LogLevel=ERROR",
]
SSH = ["ssh", *SSH_OPTS, "-p", "36022"]
SCP = ["scp", *SSH_OPTS, "-P", "36022", "-r"]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PAIRS = [
    ("pair0", "28.12.130.156", "28.12.26.167", 18600),
    ("pair1", "28.12.25.181", "28.12.129.138", 18601),
    ("pair2", "28.12.25.175", "28.12.25.81", 18602),
    ("pair3", "28.12.128.166", "28.12.131.87", 18603),
]


@dataclass(frozen=True)
class ArmSpec:
    name: str
    round_id: int
    pair_idx: int
    ratio: float
    eviction_policy: str
    staging_addressing: str
    token_buffer_slots: int
    conserve_pool: bool = True
    hot_decay: float = 0.7
    hot_threshold_mode: str = "relative"
    hot_threshold: float = 1.5
    hot_max_swaps: int = 4


ARMS = [
    # Round 1: Policy ablation + TokenBuffer size sweep at r=12%
    ArmSpec("A1_lru_r12_tb0",    1, 0, 0.12, "lru", "page",  0),
    ArmSpec("A2_hot_r12_tb0",    1, 1, 0.12, "hot", "token", 0),
    ArmSpec("A3_hot_r12_tb256",  1, 2, 0.12, "hot", "token", 256),
    ArmSpec("A4_hot_r12_tb512",  1, 3, 0.12, "hot", "token", 512),
    # Round 2: Anchor + Resident ratio sweep at Hot + tokbuf=1024
    ArmSpec("A5_hot_r12_tb1024", 2, 0, 0.12, "hot", "token", 1024),
    ArmSpec("A6_hot_r20_tb1024", 2, 1, 0.20, "hot", "token", 1024),
    ArmSpec("A7_hot_r30_tb1024", 2, 2, 0.30, "hot", "token", 1024),
    ArmSpec("A8_hot_r40_tb1024", 2, 3, 0.40, "hot", "token", 1024),
    # Round 3: Static warm pages (no heat scoring, no page replacement, sparse fetch only)
    ArmSpec("A0_static_r12_tb0",    3, 0, 0.12, "lru", "page", 0,    conserve_pool=False),
    ArmSpec("A9_static_r12_tb1024", 3, 1, 0.12, "lru", "page", 1024, conserve_pool=False),
    # Round 4: Real r=10% measurement for clean 10%/20%/30%/40% ratio sweep
    ArmSpec("A5b_hot_r10_tb1024",   4, 0, 0.10, "hot", "token", 1024),
]

RECORD_STEPS = 200
BS = 4
MAX_TOKENS = 1500


def log(tag: str, msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} [{tag}] {msg}", flush=True)


def ssh(host: str, cmd: str, timeout: float = 180.0, check: bool = False) -> str:
    res = subprocess.run(
        SSH + [f"root@{host}", cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if check and res.returncode != 0:
        raise RuntimeError(f"ssh {host} rc={res.returncode}: {res.stderr.strip()}")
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
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST" if body is not None else "GET",
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def wait_health(url: str, tag: str, host_a: str, host_b: str, log_dir: str, timeout_s: float = 1800.0) -> None:
    deadline = time.monotonic() + timeout_s
    t0 = time.monotonic()
    while time.monotonic() < deadline:
        try:
            http_req(f"{url}/health", timeout=5.0)
            log(tag, f"HEALTHY {url} in {time.monotonic() - t0:.1f}s")
            return
        except Exception:
            time.sleep(5)
    # Dump tails on timeout
    tail_a = ssh(host_a, f"tail -n 40 {log_dir}/*.log 2>/dev/null || true", timeout=30)
    tail_b = ssh(host_b, f"tail -n 40 {log_dir}/*.log 2>/dev/null || true", timeout=30)
    raise TimeoutError(f"[{tag}] Timeout waiting for {url}/health\n--- host_a ---\n{tail_a}\n--- host_b ---\n{tail_b}")


def cleanup_pair(host_a: str, host_b: str, proxy_port: int, tag: str) -> None:
    log(tag, f"Cleaning up {host_a} + {host_b} (proxy :{proxy_port})")
    # Kill only our local proxy on proxy_port
    subprocess.run(
        f"ps -eo pid=,args= | awk -v p='--port {proxy_port}' 'index($0, \"ukv_pair_proxy_rs.py\") > 0 && index($0, p) > 0 {{print $1}}' | xargs -r kill -9 2>/dev/null || true",
        shell=True,
    )
    remote_cmd = (
        "/tmp/killvllm.sh >/dev/null 2>&1 || true; "
        "if [ -d /tmp/ukv-mps-ablation/pipe ]; then "
        "  echo quit | CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-ablation/pipe nvidia-cuda-mps-control >/dev/null 2>&1 || true; "
        "fi; "
        "rm -rf /tmp/ukv-mps-ablation /dev/shm/ukv_* 2>/dev/null || true"
    )
    for h in (host_a, host_b):
        ssh(h, remote_cmd, timeout=90)
    time.sleep(3)


def start_mps(host: str) -> None:
    cmd = (
        "rm -rf /tmp/ukv-mps-ablation && mkdir -p /tmp/ukv-mps-ablation/pipe /tmp/ukv-mps-ablation/log && "
        "export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-ablation/pipe "
        "CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-ablation/log && "
        "(setsid nvidia-cuda-mps-control -d </dev/null >/dev/null 2>&1 &)"
    )
    ssh(host, cmd, timeout=30, check=True)


def common_env_str(host_a: str, host_b: str, this_host: str, arm: ArmSpec) -> str:
    no_proxy = f"127.0.0.1,localhost,{host_a},{host_b}"
    return (
        "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY "
        "VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_KV_CACHE_LAYOUT VLLM_PREFIX_CACHE_RETENTION_INTERVAL; "
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{TREE_PYTHONPATH}"; '
        "export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
        "VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 "
        "VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1; "
        "export NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond "
        "NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0; "
        "export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 VLLM_USE_DEEP_GEMM=1 "
        "VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax; "
        "export VLLM_HUMMING_MOE_GEMM_TYPE=indexed "
        'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{"dtype":"float8e4m3","group_size":0}\'; '
        "export VLLM_PP_LAYER_PARTITION=40,38 VLLM_PP_EXTRA_INFLIGHT_BATCHES=0 "
        "VLLM_PP_ASYNC_METADATA=0 VLLM_V1_PP_DECODE_CADENCE=0; "
        "export NIXL_BACKEND=UCX UCX_NET_DEVICES=bond1; "
        f"export VLLM_HOST_IP={this_host}; "
        f"export UNIFIED_KV=1 UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16 "
        f"UNIFIED_KV_RESIDENT_PAGE_RATIO={arm.ratio} "
        "UNIFIED_KV_WARM_POLICY=score_topk UNIFIED_KV_WARM_PAGE_BUDGET=0 "
        f"UNIFIED_KV_REQUIRE_HANDOFF=1 UNIFIED_KV_CONSERVE_POOL={1 if arm.conserve_pool else 0} "
        "UNIFIED_KV_PEER_FETCH=1 UNIFIED_KV_PEER_FETCH_ROW_ENGINE=auto "
        "UNIFIED_KV_NVLS_MULTICAST=0 UNIFIED_KV_APC_RESTORE=0 "
        "UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=0 "
        "UNIFIED_KV_ROW_METADATA_MAX_BYTES=125829120 "
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False; "
    )


def launch_engines(arm: ArmSpec, host_a: str, host_b: str, remote_rec_dir: str, remote_log_dir: str) -> None:
    tag = arm.name
    for h in (host_a, host_b):
        ssh(h, f"rm -rf {remote_rec_dir} {remote_log_dir} && mkdir -p {remote_rec_dir} {remote_log_dir}", check=True)
        start_mps(h)
    time.sleep(2)

    p_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'

    for node_rank, h in ((0, host_a), (1, host_b)):
        # Producer (PP2xTP4, GPUs 0..3)
        p_head_flag = "--port 8100" if node_rank == 0 else "--headless"
        p_env = (
            common_env_str(host_a, host_b, h, arm)
            + f"export VLLM_NIXL_SIDE_CHANNEL_HOST={host_a} VLLM_NIXL_SIDE_CHANNEL_PORT=5559; "
            + "export VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2; "
            + "export UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=0 "
            + "UNIFIED_KV_STORE_EXPORT=0 UNIFIED_KV_PRODUCER_C4A_PERMUTE=0; "
            + "export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-ablation/pipe "
            + "CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-ablation/log; "
        )
        p_cmd = (
            f"{p_env}"
            f"(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve {MODEL_PATH} "
            f"--served-model-name {SERVED_MODEL} --trust-remote-code --reasoning-parser glm45 "
            f"--kv-cache-dtype fp8_ds_mla --max-model-len 202752 "
            f"--max-num-batched-tokens 8192 --enable-chunked-prefill "
            f"--no-enable-prefix-caching --gpu-memory-utilization 0.92 --max-num-seqs 16 "
            f"--enforce-eager --no-async-scheduling --seed 42 --no-enable-log-requests "
            f"--host 0.0.0.0 {p_head_flag} "
            f"--tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 0,1,2,3 "
            f"--distributed-executor-backend mp --nnodes 2 --node-rank {node_rank} "
            f"--master-addr {host_a} --master-port 29510 --moe-backend humming "
            f"--kv-transfer-config '{p_kv}' "
            f"> {remote_log_dir}/prefill_pp{node_rank}.log 2>&1 < /dev/null &)"
        )
        ssh(h, p_cmd, check=True)

        # Consumer (PP2xTP4, GPUs 4..7)
        d_head_flag = "--port 8200" if node_rank == 0 else "--headless"
        d_env = (
            common_env_str(host_a, host_b, h, arm)
            + "unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; "
            + f"export VLLM_NIXL_SIDE_CHANNEL_HOST={host_a} VLLM_NIXL_SIDE_CHANNEL_PORT=5659; "
            + "export UNIFIED_KV_ROLE=consumer UNIFIED_KV_PAGE_PLACEMENT=worker "
            + "UNIFIED_KV_PRODUCER_APC=0 UNIFIED_KV_PREFIX_CACHE_RATIO=0; "
            + f"export UNIFIED_KV_EVICTION_POLICY={arm.eviction_policy} "
            + f"UNIFIED_KV_STAGING_ADDRESSING={arm.staging_addressing} "
            + f"UNIFIED_KV_TOKEN_BUFFER_SLOTS={arm.token_buffer_slots} "
            + "UNIFIED_KV_TOKEN_BUFFER_POLICY=lru UNIFIED_KV_TOKEN_BUFFER_FILL=inline; "
            + f"export UNIFIED_KV_HOT_DECAY={arm.hot_decay} "
            + f"UNIFIED_KV_HOT_THRESHOLD_MODE={arm.hot_threshold_mode} "
            + f"UNIFIED_KV_HOT_THRESHOLD={arm.hot_threshold} "
            + f"UNIFIED_KV_HOT_MAX_SWAPS={arm.hot_max_swaps}; "
            + "export UNIFIED_KV_STAGING_MAX_DECODE_ROWS=8 UNIFIED_KV_STAGING_PARTITIONS=8; "
            + "export UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=42 "
            + "UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=512 "
            + "UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=21504; "
            + "export UNIFIED_KV_FULL_CUDAGRAPH_DECODE=0 UNIFIED_KV_MLA_SEGMENT_GRAPH=0 "
            + "UNIFIED_KV_MLA_GRAPH_FRONT=0 UNIFIED_KV_FULL_STEP_GRAPH=0 "
            + "UNIFIED_KV_DEFER_KV_CACHE_UPDATE=0 UNIFIED_KV_HOIST_TOKBUF_JOIN=0 "
            + "UNIFIED_KV_TOPK_DPM_PDL=0 UNIFIED_KV_MLA_OVERLAP_Q_ABSORB=0 "
            + "UNIFIED_KV_INDEXER_BATCH_SPLIT=0 UNIFIED_KV_MLA_BATCH_SPLIT=0 "
            + "UNIFIED_KV_IPC_WARM_PULL=0; "
            + f"export UNIFIED_KV_MISS_RECORD_DIR={remote_rec_dir} "
            + f"UNIFIED_KV_MISS_RECORD_STEPS={RECORD_STEPS} "
            + f"UNIFIED_KV_MISS_RECORD_MIN_BS={BS} "
            + f"UNIFIED_KV_MISS_RECORD_MAX_ROWS={BS} "
            + "UNIFIED_KV_MISS_RECORD_WINDOWS=1; "
        )
        d_cmd = (
            f"{d_env}"
            f"(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve {MODEL_PATH} "
            f"--served-model-name {SERVED_MODEL} --trust-remote-code --reasoning-parser glm45 "
            f"--kv-cache-dtype fp8_ds_mla --max-model-len 202752 "
            f"--max-num-batched-tokens 2048 --enable-chunked-prefill "
            f"--no-enable-prefix-caching --gpu-memory-utilization 0.90 --max-num-seqs 16 "
            f"--watermark 0.02 --enforce-eager --seed 42 --no-enable-log-requests "
            f"--host 0.0.0.0 {d_head_flag} "
            f"--tensor-parallel-size 4 --pipeline-parallel-size 2 --device-ids 4,5,6,7 "
            f"--distributed-executor-backend mp --nnodes 2 --node-rank {node_rank} "
            f"--master-addr {host_a} --master-port 29710 --moe-backend humming "
            f"--kv-transfer-config '{d_kv}' "
            f"> {remote_log_dir}/decode_pp{node_rank}.log 2>&1 < /dev/null &)"
        )
        ssh(h, d_cmd, check=True)

    log(tag, f"Launched P+D on {host_a} (PP0) + {host_b} (PP1), waiting for health...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_p = ex.submit(wait_health, f"http://{host_a}:8100", f"{tag}:P", host_a, host_b, remote_log_dir)
        f_d = ex.submit(wait_health, f"http://{host_a}:8200", f"{tag}:D", host_a, host_b, remote_log_dir)
        f_p.result()
        f_d.result()


def start_proxy(host_a: str, proxy_port: int, log_path: Path, tag: str) -> subprocess.Popen:
    subprocess.run(
        f"ps -eo pid=,args= | awk -v p='--port {proxy_port}' 'index($0, \"ukv_pair_proxy_rs.py\") > 0 && index($0, p) > 0 {{print $1}}' | xargs -r kill -9 2>/dev/null || true",
        shell=True,
    )
    time.sleep(0.5)
    cmd = [
        VLLM_PY, PROXY_SCRIPT,
        "--host", "127.0.0.1",
        "--port", str(proxy_port),
        "--prefiller-hosts", host_a,
        "--prefiller-ports", "8100",
        "--decoder-hosts", host_a,
        "--decoder-ports", "8200",
        "--prefillers-per-decoder", "1",
        "--pair-decode",
        "--forward-prompt-token-ids",
    ]
    fh = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"[{tag}] Proxy exited early with rc={proc.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", proxy_port), timeout=1.0):
                pass
            time.sleep(1.0)
            log(tag, f"Proxy ready on 127.0.0.1:{proxy_port}")
            return proc
        except OSError:
            time.sleep(0.5)
    proc.kill()
    raise TimeoutError(f"[{tag}] Proxy did not become healthy on :{proxy_port}")


def run_completion(proxy_url: str, body: dict, stop_ev: threading.Event, out_list: list, idx: int) -> None:
    req = urllib.request.Request(
        f"{proxy_url}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-PD-Route": "0,0"},
        method="POST",
    )
    tokens_seen = 0
    t0 = time.monotonic()
    first_t = None
    try:
        with OPENER.open(req, timeout=2400.0) as resp:
            for raw in resp:
                if stop_ev.is_set():
                    break
                line = raw.decode(errors="ignore").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                for ch in chunk.get("choices", []):
                    if ch.get("text"):
                        if first_t is None:
                            first_t = time.monotonic() - t0
                        tokens_seen += 1
        out_list[idx] = {"ok": True, "tokens": tokens_seen, "ttft_s": first_t, "elapsed_s": time.monotonic() - t0}
    except Exception as exc:
        if stop_ev.is_set():
            out_list[idx] = {"ok": True, "stopped_early": True, "tokens": tokens_seen, "ttft_s": first_t}
        else:
            out_list[idx] = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tokens": tokens_seen}


def analyze_arm_dir(arm_dir: Path, arm: ArmSpec) -> dict[str, Any]:
    """Compute strict unified-definition 78-layer Miss Rate from rank0 (PP0) + rank4 (PP1)."""
    rank_stats: dict[str, Any] = {}
    tot_valid = 0
    tot_nonres = 0
    tot_remote = 0
    tot_tb_remote = 0
    tot_tb_hits = 0
    tot_tb_ins = 0
    tot_tb_evict = 0
    tot_tb_drop = 0
    # Per-step curves across both ranks
    step_valid = np.zeros(RECORD_STEPS, dtype=np.int64)
    step_nonres = np.zeros(RECORD_STEPS, dtype=np.int64)
    step_remote = np.zeros(RECORD_STEPS, dtype=np.int64)

    for rname in ("rank0", "rank4"):
        rdir = arm_dir / rname
        meta = json.loads((rdir / "meta.json").read_text())
        topk = np.load(rdir / "topk.npy")           # [S, L, R, K]
        remote = np.load(rdir / "remote.npy")       # [S, L, R, K]
        nonres = np.load(rdir / "nonresident.npy")  # [S, L, R, K]
        steps_info = meta["steps"]
        S = len(steps_info)
        L = topk.shape[1]
        r_valid = 0
        r_nonres = 0
        r_remote = 0
        for s in range(S):
            rows = int(steps_info[s]["rows"])
            tk = topk[s, :, :rows, :]
            vm = tk >= 0
            nv = int(vm.sum())
            nnr = int((nonres[s, :, :rows, :].astype(bool) & vm).sum())
            nrm = int((remote[s, :, :rows, :].astype(bool) & vm).sum())
            r_valid += nv
            r_nonres += nnr
            r_remote += nrm
            if s < RECORD_STEPS:
                step_valid[s] += nv
                step_nonres[s] += nnr
                step_remote[s] += nrm
        tb = meta.get("token_buffer")
        if tb and tb.get("totals"):
            t = tb["totals"]
            tot_tb_remote += int(t.get("remote_tokens", 0))
            tot_tb_hits += int(t.get("hits", 0))
            tot_tb_ins += int(t.get("inserts", 0))
            tot_tb_evict += int(t.get("evictions", 0))
            tot_tb_drop += int(t.get("dropped", 0))
        rank_stats[rname] = {
            "num_layers": L,
            "steps": S,
            "valid_tokens": r_valid,
            "nonresident_tokens": r_nonres,
            "remote_tokens": r_remote,
            "warm_page_miss_rate": r_nonres / r_valid if r_valid else 0.0,
            "e2e_miss_rate": r_remote / r_valid if r_valid else 0.0,
            "native_records": (meta.get("native") or {}).get("records"),
            "token_buffer_hit_rate": tb.get("hit_rate") if tb else None,
        }
        tot_valid += r_valid
        tot_nonres += r_nonres
        tot_remote += r_remote

    # Steady-state second half (steps 100..199) as well as full 0..199
    ss_v = int(step_valid[RECORD_STEPS // 2 :].sum())
    ss_nr = int(step_nonres[RECORD_STEPS // 2 :].sum())
    ss_rm = int(step_remote[RECORD_STEPS // 2 :].sum())

    summary = {
        "arm": arm.name,
        "round": arm.round_id,
        "ratio": arm.ratio,
        "eviction_policy": arm.eviction_policy,
        "staging_addressing": arm.staging_addressing,
        "token_buffer_slots": arm.token_buffer_slots,
        "total_layers": sum(v["num_layers"] for v in rank_stats.values()),
        "total_valid_lookups": tot_valid,
        "warm_page_miss_rate_full": tot_nonres / tot_valid if tot_valid else 0.0,
        "e2e_miss_rate_full": tot_remote / tot_valid if tot_valid else 0.0,
        "tb_hit_rate_from_masks": (
            (tot_nonres - tot_remote) / tot_nonres if tot_nonres else 0.0
        ),
        "warm_page_miss_rate_steady_h2": ss_nr / ss_v if ss_v else 0.0,
        "e2e_miss_rate_steady_h2": ss_rm / ss_v if ss_v else 0.0,
        "tb_hit_rate_steady_h2": (
            (ss_nr - ss_rm) / ss_nr if ss_nr else 0.0
        ),
        "tb_totals": {
            "remote_tokens": tot_tb_remote,
            "hits": tot_tb_hits,
            "hit_rate": tot_tb_hits / tot_tb_remote if tot_tb_remote else None,
            "inserts": tot_tb_ins,
            "evictions": tot_tb_evict,
            "dropped": tot_tb_drop,
        },
        "ranks": rank_stats,
    }
    (arm_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _is_healthy_now(host_a: str) -> bool:
    for port in (8100, 8200):
        try:
            http_req(f"http://{host_a}:{port}/health", timeout=3.0)
        except Exception:
            return False
    return True


def run_single_arm(arm: ArmSpec, prompts: list[dict], reuse_round1: bool = False) -> dict[str, Any]:
    pair_name, host_a, host_b, proxy_port = PAIRS[arm.pair_idx]
    tag = f"{arm.name}@{pair_name}"
    arm_dir = RUN_ROOT / arm.name
    arm_dir.mkdir(parents=True, exist_ok=True)
    remote_rec_dir = f"/tmp/ukv_ablation_rec/{arm.name}"
    remote_log_dir = f"/tmp/ukv_ablation_log/{arm.name}"
    proxy_proc = None

    try:
        if reuse_round1 and arm.round_id == 1 and _is_healthy_now(host_a):
            log(tag, f"Reusing already-healthy P+D engines on {host_a}+{host_b}")
        else:
            cleanup_pair(host_a, host_b, proxy_port, tag)
            launch_engines(arm, host_a, host_b, remote_rec_dir, remote_log_dir)
        proxy_proc = start_proxy(host_a, proxy_port, arm_dir / "proxy.log", tag)
        proxy_url = f"http://127.0.0.1:{proxy_port}"

        # 1) Warmup / PeerFetch negotiation sanity request (19*27=513)
        log(tag, "Sending warmup / handshake request...")
        warm_resp = json.loads(
            http_req(
                f"{proxy_url}/v1/completions",
                {
                    "model": SERVED_MODEL,
                    "prompt": "Compute 19 * 27 step by step. Answer:",
                    "max_tokens": 16,
                    "temperature": 0.0,
                },
                headers={"X-PD-Route": "0,0"},
                timeout=300.0,
            )
        )
        warm_txt = warm_resp["choices"][0]["text"].strip().replace("\n", " ")[:80]
        log(tag, f"Warmup OK: {warm_txt!r}")

        # 2) Submit all 4 real 149K LongBench-v2 prompts concurrently
        log(tag, f"Launching {BS} x 149K prompts (temperature=0, max_tokens={MAX_TOKENS})...")
        stop_ev = threading.Event()
        req_results: list[Any] = [None] * BS
        threads = []
        for idx in range(BS):
            body = {
                "model": SERVED_MODEL,
                "prompt": prompts[idx]["token_ids"],
                "max_tokens": MAX_TOKENS,
                "temperature": 0.0,
                "ignore_eos": True,
                "stream": True,
            }
            t = threading.Thread(
                target=run_completion,
                args=(proxy_url, body, stop_ev, req_results, idx),
                daemon=True,
            )
            t.start()
            threads.append(t)

        # 3) Poll until BOTH rank0 (host_a) and rank4 (host_b) finish writing meta.json
        poll_deadline = time.monotonic() + 1800.0
        r0_done = False
        r4_done = False
        t_start = time.monotonic()
        while time.monotonic() < poll_deadline:
            if not r0_done:
                out = ssh(host_a, f"test -f {remote_rec_dir}/rank0/meta.json && echo YES || echo NO", timeout=20).strip()
                if out == "YES":
                    r0_done = True
                    log(tag, f"rank0 (PP0) dump complete at +{time.monotonic() - t_start:.1f}s")
            if not r4_done:
                out = ssh(host_b, f"test -f {remote_rec_dir}/rank4/meta.json && echo YES || echo NO", timeout=20).strip()
                if out == "YES":
                    r4_done = True
                    log(tag, f"rank4 (PP1) dump complete at +{time.monotonic() - t_start:.1f}s")
            if r0_done and r4_done:
                break
            # Fail fast if all client threads died before recording completed
            if all(not t.is_alive() for t in threads):
                log(tag, f"WARNING: all client threads exited before dump! results={req_results}")
                # Wait briefly in case dump thread is settling (3s settle + write)
                time.sleep(15)
                out0 = ssh(host_a, f"test -f {remote_rec_dir}/rank0/meta.json && echo YES || echo NO", timeout=20).strip()
                out4 = ssh(host_b, f"test -f {remote_rec_dir}/rank4/meta.json && echo YES || echo NO", timeout=20).strip()
                r0_done = (out0 == "YES")
                r4_done = (out4 == "YES")
                break
            time.sleep(5)

        stop_ev.set()
        for t in threads:
            t.join(timeout=10)

        # Copy decode/prefill logs for diagnostics
        for h, suf in ((host_a, "pp0"), (host_b, "pp1")):
            subprocess.run(
                SCP + [f"root@{h}:{remote_log_dir}/prefill_{suf}.log", str(arm_dir / f"prefill_{suf}.log")],
                capture_output=True,
            )
            subprocess.run(
                SCP + [f"root@{h}:{remote_log_dir}/decode_{suf}.log", str(arm_dir / f"decode_{suf}.log")],
                capture_output=True,
            )

        if not (r0_done and r4_done):
            raise RuntimeError(
                f"[{tag}] Missing MissRecorder dump (r0={r0_done}, r4={r4_done}), req_results={req_results}"
            )

        # 4) Collect rank0 and rank4 artifacts
        log(tag, "Copying rank0 + rank4 recordings to controller...")
        for h, rname in ((host_a, "rank0"), (host_b, "rank4")):
            dst = arm_dir / rname
            if dst.exists():
                subprocess.run(["rm", "-rf", str(dst)], check=True)
            res = subprocess.run(SCP + [f"root@{h}:{remote_rec_dir}/{rname}", str(dst)], capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"[{tag}] scp {h}:{rname} failed: {res.stderr}")

        summary = analyze_arm_dir(arm_dir, arm)
        log(
            tag,
            f"DONE: warm_miss={summary['warm_page_miss_rate_full']*100:.2f}% "
            f"(h2={summary['warm_page_miss_rate_steady_h2']*100:.2f}%) | "
            f"tb_hit={summary['tb_hit_rate_from_masks']*100:.2f}% | "
            f"e2e_miss={summary['e2e_miss_rate_full']*100:.2f}% "
            f"(h2={summary['e2e_miss_rate_steady_h2']*100:.2f}%)",
        )
        return summary
    finally:
        if proxy_proc is not None:
            try:
                proxy_proc.terminate()
                proxy_proc.wait(timeout=5)
            except Exception:
                proxy_proc.kill()
        cleanup_pair(host_a, host_b, proxy_port, tag)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", default="1,2", help="Comma-separated rounds to run (e.g. 1,2)")
    parser.add_argument("--arms", default="", help="Optional comma-separated arm names subset")
    parser.add_argument("--reuse-round1", action="store_true", help="Reuse already-healthy Round 1 engines")
    args = parser.parse_args()

    rounds = {int(x.strip()) for x in args.rounds.split(",") if x.strip()}
    arm_filter = {x.strip() for x in args.arms.split(",") if x.strip()}

    prompts = json.loads(PROMPTS_FILE.read_text())
    assert len(prompts) >= BS, f"Need {BS} prompts, found {len(prompts)}"
    log("MAIN", f"Loaded {len(prompts)} real 149K LongBench-v2 prompts from {PROMPTS_FILE}")

    all_summaries: dict[str, Any] = {}
    summary_file = RUN_ROOT / "all_summaries.json"
    if summary_file.exists():
        try:
            all_summaries = json.loads(summary_file.read_text())
        except Exception:
            pass

    for r in sorted(rounds):
        round_arms = [
            a for a in ARMS
            if a.round_id == r and (not arm_filter or a.name in arm_filter)
        ]
        if not round_arms:
            continue
        log("MAIN", f"========== Starting Round {r} ({len(round_arms)} arms in parallel) ==========")
        for a in round_arms:
            log("MAIN", f"  {a.name}: pair={PAIRS[a.pair_idx][0]} ({PAIRS[a.pair_idx][1]}+{PAIRS[a.pair_idx][2]}) ratio={a.ratio} evict={a.eviction_policy} staging={a.staging_addressing} tb={a.token_buffer_slots}")
        t_r = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(round_arms)) as ex:
            futs = {ex.submit(run_single_arm, a, prompts, args.reuse_round1): a for a in round_arms}
            for fut in concurrent.futures.as_completed(futs):
                arm = futs[fut]
                try:
                    res = fut.result()
                    all_summaries[arm.name] = res
                    summary_file.write_text(json.dumps(all_summaries, indent=2))
                except Exception as exc:
                    log("MAIN", f"ERROR in {arm.name}: {exc}")
                    all_summaries[arm.name] = {"arm": arm.name, "error": str(exc)}
                    summary_file.write_text(json.dumps(all_summaries, indent=2))
        log("MAIN", f"========== Finished Round {r} in {time.monotonic() - t_r:.1f}s ==========")

    log("MAIN", "=== Final Ablation Summary ===")
    for a in ARMS:
        s = all_summaries.get(a.name)
        if not s:
            continue
        if "error" in s:
            log("MAIN", f"  {a.name}: FAILED - {s['error']}")
        else:
            log(
                "MAIN",
                f"  {a.name:20s} | r={a.ratio:.2f} {a.eviction_policy:3s} tb={a.token_buffer_slots:4d} | "
                f"warm_miss={s['warm_page_miss_rate_full']*100:5.2f}% (h2 {s['warm_page_miss_rate_steady_h2']*100:5.2f}%) | "
                f"tb_hit={s['tb_hit_rate_from_masks']*100:5.2f}% | "
                f"e2e_miss={s['e2e_miss_rate_full']*100:5.2f}% (h2 {s['e2e_miss_rate_steady_h2']*100:5.2f}%)",
            )


if __name__ == "__main__":
    main()
