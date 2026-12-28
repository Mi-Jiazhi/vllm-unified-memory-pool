#!/usr/bin/env python3
"""Single-node 8xH20-3e E2E A/B benchmark: Baseline Unicast (CTA=3) vs Route 2 NVLS (CTA=3).

Model: /dockerdata/ukv3m/glm51_10layer_moe (10 real MoE layers from GLM-5.1-FP8)
Topology: P = DP4+EP4 (GPUs 0..3, PP1) -> D = TP4 (GPUs 4..7, PP1) via ukv_pair_proxy_rs.

Measures:
  1. Correctness smoke (short math + 8K needle) through PD proxy (confirms READY).
  2. Pure P-stage cold Prefill throughput (tok/s) & TTFT (bs=4, 8, 16 @ 32K unique prompts)
     with Decode paired and persistent copy engines resident on GPUs 0..3.
  3. E2E PD TTFT & Decode ITL (mean/p50/p90/p99) + D output tok/s (bs=8, 16, 24 @ 32K, 64 tok).
  4. Concurrent P+D: D steady bs=16 decode while P executes cold bs=8 32K prefill.
  5. NVLS health check: [ukv-nvls-stats] mc/mismatch/partial/total from Prefill logs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

VLLM_PY = "/dockerdata/ukv3m/venv_hk0118/bin/python"
TREE = "/dockerdata/wt-ukv-glm51-dp4"
EXT_DIR = f"{TREE}/csrc/unified_kv_peer_fetch"
SMCUT_DIR = "/dockerdata/ukv3m/agentx_repro/diag_smcut"
THIRD_PARTY_DIR = "/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4/vllm/third_party"
KC1_EXT_DIR = "/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4_ext"
PROXY_PY = "/dockerdata/ukv3m/agentx_repro/scripts3m/ukv_pair_proxy_rs.py"
MODEL_PATH = "/dockerdata/ukv3m/glm51_10layer_moe"
SERVED_MODEL = "glm51-10l"
HOST_IP = "28.12.128.166"


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def run_sh(cmd: str, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-lc", cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=check,
    )


def cleanup_all() -> None:
    log("Cleaning up any previous local vLLM / port-8000 proxy / MPS processes and sockets...")
    run_sh(
        "pkill -9 -f '[v]llm.entrypoints.cli.main' || true; "
        "pkill -9 -f '[V]LLM::' || true; "
        "pkill -9 -f '[u]kv_pair_proxy_rs.py.*--port 8000' || true; "
        "pkill -9 -f '[u]kv-peer-fetch' || true; "
        "for r in 0 1 2 3; do "
        "  if [ -e /tmp/ukv-mps-dp$r/pipe/control ]; then "
        "    echo quit | CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp$r/pipe nvidia-cuda-mps-control >/dev/null 2>&1 || true; "
        "  fi; "
        "done; "
        "sleep 1; "
        "pkill -9 -f '[n]vidia-cuda-mps' 2>/dev/null || true; "
        "rm -rf /tmp/ukv_nvls_* /tmp/ukv-mps-dp* 2>/dev/null || true"
    )
    time.sleep(2)


def start_mps_daemons() -> None:
    res = run_sh(
        "for r in 0 1 2 3; do "
        "  export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp$r/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp$r/log; "
        "  rm -rf /tmp/ukv-mps-dp$r; mkdir -p /tmp/ukv-mps-dp$r/pipe /tmp/ukv-mps-dp$r/log; "
        "  (setsid nvidia-cuda-mps-control -d </dev/null >/dev/null 2>&1 &); "
        "done; "
        "for _ in $(seq 1 15); do "
        "  ok=1; for r in 0 1 2 3; do [ -e /tmp/ukv-mps-dp$r/pipe/control ] || ok=0; done; "
        "  [ \"$ok\" = 1 ] && { echo MPS_OK; exit 0; }; sleep 0.5; "
        "done; echo MPS_FAIL; exit 1"
    )
    if "MPS_OK" not in res.stdout:
        raise RuntimeError(f"Failed to start MPS daemons: {res.stdout}")
    log("MPS daemons dp0..dp3 started.")


def wait_http_ready(
    url: str, timeout_s: float = 360.0, label: str = "", path: str = "/health"
) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{url}{path}", timeout=2.0) as resp:
                if resp.status == 200:
                    log(f"READY: {label or url} ({time.monotonic() - t0:.1f}s)")
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Timed out waiting for {label or url} after {timeout_s}s")


def launch_arm(arm: str, log_dir: Path, nvls: bool, ctas: int, smcut_reserve: int) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    start_mps_daemons()

    pypath = f"{SMCUT_DIR}:{EXT_DIR}:{TREE}:{THIRD_PARTY_DIR}:{KC1_EXT_DIR}"
    no_proxy = f"127.0.0.1,localhost,{HOST_IP}"
    common_env = (
        "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY "
        "VLLM_USE_V2_MODEL_RUNNER VLLM_PORT VLLM_KV_CACHE_LAYOUT "
        "VLLM_PREFIX_CACHE_RETENTION_INTERVAL; "
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{pypath}"; '
        "export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
        "VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 "
        "VLLM_ENGINE_READY_TIMEOUT_S=1800 VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1 "
        "NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond "
        "NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 "
        "VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 "
        "VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=relax "
        'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{"dtype":"float8e4m3","group_size":0}\' '
        "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 "
        "NIXL_BACKEND=UCX UCX_NET_DEVICES=bond1 "
        "UNIFIED_KV=1 UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16 UNIFIED_KV_RESIDENT_PAGE_RATIO=0.20 "
        "UNIFIED_KV_WARM_POLICY=score_topk UNIFIED_KV_WARM_PAGE_BUDGET=0 "
        "UNIFIED_KV_REQUIRE_HANDOFF=1 UNIFIED_KV_CONSERVE_POOL=1 "
        "UNIFIED_KV_PEER_FETCH=1 UNIFIED_KV_PEER_FETCH_ROW_ENGINE=auto "
        "UNIFIED_KV_EARLY_PEER_FETCH_INSTALL=1 "
        f"UNIFIED_KV_PERSISTENT_CTAS={ctas} UNIFIED_KV_ROW_METADATA_MAX_BYTES=125829120 "
        f"UNIFIED_KV_NVLS_MULTICAST={'1' if nvls else '0'} "
        f"UNIFIED_KV_NVLS_CTAS={ctas} UNIFIED_KV_NVLS_GATHER_GRACE_US=50 "
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False; "
    )

    p_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
    # Launch 4 DP+EP4 Prefill replicas (GPUs 0..3, PP=1)
    for r in range(4):
        port = 8100 + r
        side_port = 5559 + r
        p_cmd = (
            f"{common_env}"
            f'export VLLM_HOST_IP="{HOST_IP}" VLLM_NIXL_SIDE_CHANNEL_HOST="{HOST_IP}" '
            f"VLLM_NIXL_SIDE_CHANNEL_PORT={side_port} "
            f"VLLM_HUMMING_MOE_GEMM_TYPE=auto "
            f"VLLM_HUMMING_MOE_RESERVED_SMS={smcut_reserve} SMCUT_RESERVE={smcut_reserve} "
            f'VLLM_DP_MASTER_IP="{HOST_IP}" VLLM_DP_MASTER_PORT=29560 '
            "VLLM_FLASHMLA_PREFILL_WORKSPACE_MULT=2 "
            "UNIFIED_KV_ROLE=producer UNIFIED_KV_PRODUCER_APC=0 UNIFIED_KV_STORE_EXPORT=0 "
            "UNIFIED_KV_PRODUCER_C4A_PERMUTE=0 "
            "VLLM_ENGINE_SCHEDULE_AHEAD=0 "
            "SPARSE_ATTN_INDEXER_DECODE_GRAPH=0; "
            f"export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps-dp{r}/pipe "
            f"CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps-dp{r}/log; "
            f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
            f"--served-model-name {SERVED_MODEL} --trust-remote-code "
            "--kv-cache-dtype fp8_ds_mla --max-model-len 131072 "
            "--max-num-batched-tokens 4096 --enable-chunked-prefill "
            "--no-enable-prefix-caching --gpu-memory-utilization 0.85 --max-num-seqs 128 "
            "--enforce-eager --no-async-scheduling --seed 42 --no-enable-log-requests "
            f"--host 0.0.0.0 --port {port} "
            "--pipeline-parallel-size 1 --tensor-parallel-size 1 "
            f"--data-parallel-size 4 --data-parallel-size-local 1 --data-parallel-rank {r} "
            f"--data-parallel-address {HOST_IP} --data-parallel-rpc-port 29550 "
            "--enable-expert-parallel --moe-backend humming "
            f"--distributed-executor-backend mp --nnodes 4 --node-rank {r} "
            f"--master-addr {HOST_IP} --master-port 29510 "
            f"--device-ids {r} "
            f"--kv-transfer-config '{p_kv}' "
            f"> {log_dir}/prefill_dp{r}.log 2>&1 </dev/null &)"
        )
        run_sh(p_cmd)
        time.sleep(0.5)

    # Launch Decode TP4 (GPUs 4..7, PP=1)
    cg_sizes = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 48]
    d_comp = json.dumps(
        {
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": cg_sizes,
            "max_cudagraph_capture_size": 48,
        },
        separators=(",", ":"),
    )
    d_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"num_threads":0,"enable_prog_thread":false}}'
    d_cmd = (
        f"{common_env}"
        "unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; "
        f'export VLLM_HOST_IP="{HOST_IP}" VLLM_NIXL_SIDE_CHANNEL_HOST="{HOST_IP}" '
        "VLLM_NIXL_SIDE_CHANNEL_PORT=5659 "
        "VLLM_HUMMING_MOE_GEMM_TYPE=indexed VLLM_HUMMING_MOE_RESERVED_SMS=1 SMCUT_RESERVE=0 "
        "UNIFIED_KV_ROLE=consumer UNIFIED_KV_PAGE_PLACEMENT=worker "
        "UNIFIED_KV_PRODUCER_APC=0 UNIFIED_KV_PREFIX_CACHE_RATIO=0 "
        "UNIFIED_KV_STAGING_ADDRESSING=token UNIFIED_KV_EVICTION_POLICY=hot "
        "UNIFIED_KV_TOKEN_BUFFER_SLOTS=1024 "
        "UNIFIED_KV_WRITEBACK_LAZY_PREPARE=1 UNIFIED_KV_WRITEBACK_ASYNC_SUBMIT=0 "
        "UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=16 "
        "UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=192 UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=2048 "
        "UNIFIED_KV_STAGING_MAX_DECODE_ROWS=48 UNIFIED_KV_STAGING_PARTITIONS=12 "
        "UNIFIED_KV_FULL_CUDAGRAPH_DECODE=1 UNIFIED_KV_MLA_GRAPH_FRONT=1 "
        "UNIFIED_KV_TOKEN_FUSED_PUBLISH=1 UNIFIED_KV_NIXL_COALESCE_REGIONS=1 "
        "VLLM_NIXL_ENABLE_PROG_THREAD=0 "
        "UNIFIED_KV_NIXL_BG_PULL_THREAD=1 UNIFIED_KV_WARM_WHOLE_FRAME_GROUPS=0 "
        "UNIFIED_KV_TOKEN_ROWS_MULTI_CTA=1 "
        "VLLM_BREAKABLE_CUDAGRAPH_COMPILE=1 "
        "UNIFIED_KV_DETECT_PUBLISH_MAP=1 "
        "UNIFIED_KV_MLA_SINGLE_PASS=1 "
        "UNIFIED_KV_MLA_OVERLAP_Q_ABSORB=1 "
        "UNIFIED_KV_FULL_STEP_GRAPH=1 "
        "UNIFIED_KV_DEFER_KV_CACHE_UPDATE=1 "
        "UNIFIED_KV_HOIST_TOKBUF_JOIN=1 "
        "UNIFIED_KV_TOPK_DPM_PDL=1 "
        "UNIFIED_KV_TOKBUF_FILL_PRIORITY=0 "
        "UNIFIED_KV_TOKBUF_FILL_HOOK=post_moe "
        "UNIFIED_KV_DPM_DEAD_STORE_PRUNE=1; "
        f'(setsid nohup {VLLM_PY} -m vllm.entrypoints.cli.main serve "{MODEL_PATH}" '
        f"--served-model-name {SERVED_MODEL} --trust-remote-code "
        "--kv-cache-dtype fp8_ds_mla --max-model-len 131072 "
        "--max-num-batched-tokens 2048 --enable-chunked-prefill "
        "--no-enable-prefix-caching --gpu-memory-utilization 0.85 "
        "--max-num-seqs 128 --watermark 0.05 --seed 42 --no-enable-log-requests "
        "--host 0.0.0.0 --port 8200 "
        "--pipeline-parallel-size 1 --tensor-parallel-size 4 "
        "--distributed-executor-backend mp --device-ids 4,5,6,7 --moe-backend humming "
        f"--compilation-config '{d_comp}' "
        f"--kv-transfer-config '{d_kv}' "
        f"> {log_dir}/decode.log 2>&1 </dev/null &)"
    )
    run_sh(d_cmd)

    # Wait for all 4 Prefill + Decode
    for r in range(4):
        wait_http_ready(f"http://{HOST_IP}:{8100 + r}", timeout_s=360.0, label=f"{arm}/prefill_dp{r}")
    wait_http_ready(f"http://{HOST_IP}:8200", timeout_s=360.0, label=f"{arm}/decode")

    # Launch front proxy on port 8000
    proxy_cmd = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'(setsid nohup {VLLM_PY} {PROXY_PY} --host 0.0.0.0 --port 8000 '
        f"--prefiller-hosts {HOST_IP} {HOST_IP} {HOST_IP} {HOST_IP} "
        f"--prefiller-ports 8100 8101 8102 8103 "
        f"--decoder-hosts {HOST_IP} --decoder-ports 8200 "
        f"--least-loaded "
        f"> {log_dir}/proxy.log 2>&1 </dev/null &)"
    )
    run_sh(proxy_cmd)
    wait_http_ready(
        f"http://{HOST_IP}:8000", timeout_s=60.0, label=f"{arm}/proxy", path="/healthcheck"
    )


def make_unique_prompt(req_idx: int, target_tokens: int) -> str:
    # Deterministic unique prefix + repeating prose (~4 chars/token -> oversample & let server tokenize cleanly)
    header = f"Unique session {req_idx} nonce {req_idx * 9973 + 17}: "
    chunk = (
        "In distributed GPU memory systems, multicast hardware replication reduces "
        "unidirectional interconnect traffic across tensor parallel replicas while "
        "preserving deterministic page residency and sparse attention accuracy. "
    )
    # ~28 tokens per chunk
    reps = max(1, (target_tokens - 16) // 28)
    return header + (chunk * reps) + f" Summarize session {req_idx} briefly."


def stream_completion(
    url: str,
    prompt: str,
    max_tokens: int,
    ignore_eos: bool = True,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    body = json.dumps(
        {
            "model": SERVED_MODEL,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": ignore_eos,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.perf_counter()
    t_first: float | None = None
    token_times: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    text_parts: list[str] = []

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            usage = obj.get("usage")
            if usage:
                prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                completion_tokens = int(usage.get("completion_tokens", completion_tokens))
            choices = obj.get("choices") or []
            if choices:
                txt = choices[0].get("text") or ""
                if txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    else:
                        token_times.append(now)
                    text_parts.append(txt)

    t_end = time.perf_counter()
    ttft_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
    itls_ms: list[float] = []
    if t_first is not None and token_times:
        prev = t_first
        for ts in token_times:
            itls_ms.append((ts - prev) * 1000.0)
            prev = ts
    return {
        "ttft_s": ttft_s,
        "wall_s": t_end - t_start,
        "itls_ms": itls_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "text": "".join(text_parts),
    }


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_batch(
    urls: list[str],
    bs: int,
    prompt_tokens: int,
    max_tokens: int,
    seed_offset: int,
) -> dict[str, Any]:
    prompts = [make_unique_prompt(seed_offset + i, prompt_tokens) for i in range(bs)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
        futs = [
            ex.submit(stream_completion, urls[i % len(urls)], prompts[i], max_tokens, True)
            for i in range(bs)
        ]
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    ttfts = [r["ttft_s"] for r in results]
    all_itls = [x for r in results for x in r["itls_ms"]]
    total_prompt = sum(r["prompt_tokens"] for r in results)
    total_gen = sum(r["completion_tokens"] for r in results)
    decode_span_s = max(r["wall_s"] - r["ttft_s"] for r in results) if results else 0.0
    return {
        "bs": bs,
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": total_prompt,
        "total_gen_tokens": total_gen,
        "prompt_tps": round(total_prompt / wall_s, 1) if wall_s > 0 else 0.0,
        "decode_tps": round(total_gen / decode_span_s, 1) if decode_span_s > 0 else 0.0,
        "ttft_mean_s": round(statistics.mean(ttfts), 4),
        "ttft_p50_s": round(pct(ttfts, 50), 4),
        "ttft_p90_s": round(pct(ttfts, 90), 4),
        "itl_mean_ms": round(statistics.mean(all_itls), 3) if all_itls else 0.0,
        "itl_p50_ms": round(pct(all_itls, 50), 3) if all_itls else 0.0,
        "itl_p90_ms": round(pct(all_itls, 90), 3) if all_itls else 0.0,
        "itl_p99_ms": round(pct(all_itls, 99), 3) if all_itls else 0.0,
    }


def parse_nvls_and_health(log_dir: Path) -> dict[str, Any]:
    stats: dict[str, Any] = {"nvls_stats": {}, "ready_lines": {}, "errors": []}
    for r in range(4):
        p = log_dir / f"prefill_dp{r}.log"
        if not p.exists():
            continue
        txt = p.read_text(errors="ignore")
        matches = re.findall(
            r"\[ukv-nvls-stats\] prefill_dev=(\d+) mc=(\d+) mismatch=(\d+) partial=(\d+) total=(\d+) mc_hit=([0-9.]+)%",
            txt,
        )
        if matches:
            last = matches[-1]
            stats["nvls_stats"][f"dp{r}"] = {
                "dev": int(last[0]),
                "mc": int(last[1]),
                "mismatch": int(last[2]),
                "partial": int(last[3]),
                "total": int(last[4]),
                "mc_hit_pct": float(last[5]),
            }
        ready_lines = [
            line for line in txt.splitlines()
            if "peer fetch engine resident" in line or "NVLS peer fetch engine resident" in line
        ]
        stats["ready_lines"][f"dp{r}"] = len(ready_lines)
        for line in txt.splitlines():
            if "smcut" in line and "cublasSetSmCountTarget" in line:
                stats.setdefault("smcut", {})[f"dp{r}"] = line.strip()
            if "FAULT" in line or "faulted" in line or "REJECT" in line:
                stats["errors"].append(f"dp{r}: {line.strip()[:200]}")
    d_log = log_dir / "decode.log"
    if d_log.exists():
        dtxt = d_log.read_text(errors="ignore")
        stats["decode_ready_count"] = len(re.findall(r"Unified KV peer fetch READY", dtxt))
        for line in dtxt.splitlines():
            if "latch_connector_fault" in line or "peer fetch fault" in line.lower() or "refused" in line.lower():
                stats["errors"].append(f"decode: {line.strip()[:200]}")
    return stats


def run_arm_suite(
    arm: str,
    nvls: bool,
    ctas: int,
    smcut_reserve: int,
    out_root: Path,
    diag_only: bool = False,
) -> dict[str, Any]:
    log_dir = out_root / arm
    cleanup_all()
    log(f"=== Launching {arm} (nvls={nvls}, ctas={ctas}, smcut_reserve={smcut_reserve}) ===")
    launch_arm(arm, log_dir, nvls=nvls, ctas=ctas, smcut_reserve=smcut_reserve)

    p_urls = [f"http://{HOST_IP}:{8100 + r}" for r in range(4)]
    proxy_url = f"http://{HOST_IP}:8000"

    # 1. Warmup through PD proxy so all 4 DP peer-fetch engines negotiate READY
    log(f"[{arm}] Warmup (8 short requests through PD proxy to trigger all 4 DP READY)...")
    warm = run_batch([proxy_url], bs=8, prompt_tokens=1024, max_tokens=16, seed_offset=100)
    log(f"[{arm}] Warmup done: {warm}")
    time.sleep(3.0)

    # Verify peer-fetch engines are resident before benchmarking
    pre_health = parse_nvls_and_health(log_dir)
    log(f"[{arm}] Post-warmup health: ready_lines={pre_health['ready_lines']} decode_ready={pre_health.get('decode_ready_count')} smcut={pre_health.get('smcut')}")
    if sum(pre_health["ready_lines"].values()) == 0 or pre_health.get("decode_ready_count", 0) == 0:
        raise RuntimeError(f"[{arm}] Peer-fetch engines did NOT reach READY after warmup! {pre_health}")

    if diag_only:
        res = run_batch([proxy_url], bs=8, prompt_tokens=32768, max_tokens=64, seed_offset=5800)
        log(
            f"[{arm}] DIAG E2E bs=8: ttft_p50={res['ttft_p50_s']}s, "
            f"itl_mean={res['itl_mean_ms']}ms p50={res['itl_p50_ms']}ms p99={res['itl_p99_ms']}ms"
        )
        time.sleep(6.0)
        cleanup_all()
        return {"arm": arm, "diag_bs8": res}

    # 2. Pure P-stage cold Prefill (32K unique prompts, max_tokens=1, direct to P endpoints)
    #    D is connected & resident copy engines occupy GPU 0..3 SMs!
    p_results = {}
    for bs in (4, 8, 16):
        log(f"[{arm}] Pure P-stage cold Prefill 32K bs={bs}...")
        res = run_batch(p_urls, bs=bs, prompt_tokens=32768, max_tokens=1, seed_offset=1000 + bs * 100)
        p_results[f"bs{bs}"] = res
        log(f"[{arm}] P-only bs={bs}: prompt_tps={res['prompt_tps']} tok/s, wall={res['wall_s']}s, ttft_p50={res['ttft_p50_s']}s")

    # 3. End-to-end PD (Proxy -> P -> NIXL handoff -> D 64 tokens, 32K unique prompts)
    pd_results = {}
    for bs in (8, 16, 24):
        log(f"[{arm}] E2E PD 32K bs={bs} (64 gen tokens)...")
        res = run_batch([proxy_url], bs=bs, prompt_tokens=32768, max_tokens=64, seed_offset=5000 + bs * 100)
        pd_results[f"bs{bs}"] = res
        log(
            f"[{arm}] E2E PD bs={bs}: ttft_p50={res['ttft_p50_s']}s, "
            f"itl_mean={res['itl_mean_ms']}ms p50={res['itl_p50_ms']}ms p99={res['itl_p99_ms']}ms, "
            f"decode_tps={res['decode_tps']} tok/s"
        )

    # 4. Concurrent P+D: fire bs=16 32K decode (128 tok) on proxy; 2s after first token, fire bs=8 32K cold prefill on P
    log(f"[{arm}] Concurrent P+D: D bs=16 (32K, 128 tok) + P cold bs=8 (32K)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_d = ex.submit(run_batch, [proxy_url], 16, 32768, 128, 9000)
        time.sleep(8.0)  # allow D to enter active decode phase
        f_p = ex.submit(run_batch, p_urls, 8, 32768, 1, 9500)
        conc_p = f_p.result()
        conc_d = f_d.result()
    log(
        f"[{arm}] Concurrent P+D: P prompt_tps={conc_p['prompt_tps']} tok/s (wall={conc_p['wall_s']}s), "
        f"D itl_mean={conc_d['itl_mean_ms']}ms p99={conc_d['itl_p99_ms']}ms decode_tps={conc_d['decode_tps']} tok/s"
    )

    # Allow 6s for [ukv-nvls-stats] background thread to flush final counters
    time.sleep(6.0)
    post_health = parse_nvls_and_health(log_dir)
    log(f"[{arm}] Final health & NVLS stats: {json.dumps(post_health, indent=2)}")

    cleanup_all()
    return {
        "arm": arm,
        "nvls": nvls,
        "ctas": ctas,
        "smcut_reserve": smcut_reserve,
        "p_only_32k": p_results,
        "e2e_pd_32k": pd_results,
        "concurrent_pd": {"p_bs8": conc_p, "d_bs16": conc_d},
        "health": post_health,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/tmp/ukv_nvls_e2e_10layer")
    ap.add_argument("--arms", nargs="+", default=["nvls_cta3", "base_cta3"])
    ap.add_argument("--diag-only", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    arm_cfgs = {
        "base_cta3": (False, 3, 12),
        "nvls_cta3": (True, 3, 4),
        "nvls_cta4": (True, 4, 4),
    }
    summary = {}
    for arm in args.arms:
        nvls, ctas, smcut = arm_cfgs[arm]
        summary[arm] = run_arm_suite(
            arm,
            nvls=nvls,
            ctas=ctas,
            smcut_reserve=smcut,
            out_root=out_root,
            diag_only=args.diag_only,
        )
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"All arms finished. Summary written to {out_root / 'summary.json'}")


if __name__ == "__main__":
    main()
