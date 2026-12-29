#!/usr/bin/env python3
"""Run 2 HiSparse 149K GLM-5.1 No-MTP ablation arms in parallel on 2 pairs (32 GPUs).

Uses the exact same 4 real 149K LongBench-v2 prompts (prompts_149k.json), No-MTP,
bs=4, temperature=0, capturing an exact 2000-step _METRICS_INTERVAL delta (8000 tokens
at bs=4) between two consecutive counter flushes while running==4:
  - H1_hisparse_4k      : default device_buffer_size=4096 (~2.75% of 149K GPU hot buffer)
  - H2_hisparse_eqhbm12 : device_buffer_size=18944 (~12.7% of 149K, equal GPU main-KV to UKV r=12%+TB1024)
"""
from __future__ import annotations

import concurrent.futures
import json
import socket
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

AGX = "/dockerdata/ukv3m/agentx_repro"
RUN_ROOT = Path(f"{AGX}/runs4p4d/glm51_cache_ablation_20261204")
PROMPTS_FILE = RUN_ROOT / "prompts_149k.json"
HS_PY = "/dockerdata/.vllm_hisparse/bin/python"
HS_TREE = f"{AGX}/trees/hisparse_pp_pull"
HS_RT = "/dockerdata/hisparse_run"
MC_PROXY = f"{AGX}/scripts12n/mc_proxy.py"
MODEL_PATH = (
    "/dockerdata/.cache/huggingface/hub/"
    "models--zai-org--GLM-5.1-FP8/snapshots/"
    "f396cf805182f4ca10fa675e1a99815b3ca384db"
)
SERVED_MODEL = "glm-5.1"
UCX_8NIC = (
    "mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,"
    "mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1"
)
SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "LogLevel=ERROR",
]
SSH = ["ssh", *SSH_OPTS, "-p", "36022"]
SCP = ["scp", *SSH_OPTS, "-P", "36022"]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

NUM_LAYERS = 78
INDEX_TOPK = 2048
TP_SIZE = 8
BS = 4
MAX_TOKENS = 14000


@dataclass(frozen=True)
class HiSparseArm:
    name: str
    host_p: str
    host_d: str
    proxy_port: int
    device_buffer_size: int
    desc: str


ARMS = [
    HiSparseArm(
        "H1_hisparse_4k",
        "28.12.130.156",
        "28.12.26.167",
        18610,
        4096,
        "HiSparse Default (device_buffer_size=4096, 2.75% of 149K GPU hot buffer)",
    ),
    HiSparseArm(
        "H2_hisparse_eqhbm12",
        "28.12.25.181",
        "28.12.129.138",
        18611,
        18944,
        "HiSparse Equal-HBM (device_buffer_size=18944, 12.7% of 149K = UKV r=12%+TB1024)",
    ),
]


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


def http_req(url: str, body: dict | None = None, timeout: float = 1800.0) -> str:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if body is not None else "GET",
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def parse_metrics(url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    keys = (
        "vllm:generation_tokens_total",
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:kv_cache_usage_perc",
        "vllm:num_preemptions_total",
        "vllm:hisparse_cache_hits_total",
        "vllm:hisparse_cache_misses_total",
        "vllm:hisparse_host_to_device_bytes_total",
        "vllm:hisparse_host_cache_usage_perc",
    )
    for line in http_req(f"{url}/metrics", timeout=15.0).splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for k in keys:
            if line.startswith(k + "{") or line.startswith(k + " "):
                try:
                    out[k] = out.get(k, 0.0) + float(line.split()[-1])
                except ValueError:
                    pass
    return out


def cleanup_hosts(host_p: str, host_d: str, proxy_port: int, tag: str) -> None:
    log(tag, f"Cleaning up P={host_p} + D={host_d} (proxy :{proxy_port})")
    subprocess.run(
        f"ps -eo pid=,args= | awk -v p='--port {proxy_port}' 'index($0, \"mc_proxy.py\") > 0 && index($0, p) > 0 {{print $1}}' | xargs -r kill -9 2>/dev/null || true",
        shell=True,
    )
    cmd = (
        "/tmp/killvllm.sh >/dev/null 2>&1 || true; "
        "rm -f /dev/shm/hisparse_* /dev/shm/ukv_* 2>/dev/null || true"
    )
    for h in (host_p, host_d):
        ssh(h, cmd, timeout=90)
    time.sleep(3)


def wait_health(url: str, tag: str, host: str, log_path: str, timeout_s: float = 1800.0) -> None:
    deadline = time.monotonic() + timeout_s
    t0 = time.monotonic()
    while time.monotonic() < deadline:
        try:
            http_req(f"{url}/health", timeout=5.0)
            log(tag, f"HEALTHY {url} in {time.monotonic() - t0:.1f}s")
            return
        except Exception:
            time.sleep(5)
    tail = ssh(host, f"tail -n 50 {log_path} 2>/dev/null || true", timeout=30)
    raise TimeoutError(f"[{tag}] Timed out waiting for {url}/health:\n{tail}")


def launch_hisparse_1p1d(arm: HiSparseArm, remote_log_dir: str) -> None:
    tag = arm.name
    no_proxy = f"127.0.0.1,localhost,{arm.host_p},{arm.host_d}"
    common_env = (
        "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY "
        "MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT "
        "VLLM_PREFIX_CACHE_RETENTION_INTERVAL; "
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{HS_TREE}"; '
        f'export LD_LIBRARY_PATH="{HS_RT}/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"; '
        f'export PATH="{HS_RT}/gccshim:$PATH"; '
        f'export DG_JIT_CACHE_DIR="{HS_RT}/dg_cache" DG_CACHE_DIR="{HS_RT}/dg_cache"; '
        "export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
        "VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 "
        "VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 "
        "VLLM_USE_V2_MODEL_RUNNER=1 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 "
        "NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond "
        "NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 "
        "VLLM_HUMMING_MOE_GEMM_TYPE=indexed "
        'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{"dtype":"float8e4m3","group_size":0}\' '
        "NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all "
        f"UCX_NET_DEVICES={UCX_8NIC}; "
    )

    p_kv = '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
    p_cmd = (
        f"rm -rf {remote_log_dir} && mkdir -p {remote_log_dir} && {common_env}"
        f"export VLLM_HOST_IP={arm.host_p} VLLM_NIXL_SIDE_CHANNEL_HOST={arm.host_p} "
        "VLLM_NIXL_SIDE_CHANNEL_PORT=5559; "
        "unset VLLM_PORT; "
        "export VLLM_PP_LAYER_PARTITION=39,39 VLLM_KV_CACHE_LAYOUT=BLHNC; "
        f"(setsid nohup {HS_PY} -m vllm.entrypoints.cli.main serve {MODEL_PATH} "
        f"--served-model-name {SERVED_MODEL} --trust-remote-code --reasoning-parser glm45 "
        "--kv-cache-dtype fp8_ds_mla --max-model-len 202752 --enable-chunked-prefill "
        "--tensor-parallel-size 4 --pipeline-parallel-size 2 --distributed-executor-backend mp "
        "--seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8100 "
        "--max-num-batched-tokens 8192 --no-enable-prefix-caching --gpu-memory-utilization 0.90 "
        "--max-num-seqs 16 --enforce-eager --moe-backend humming "
        f"--kv-transfer-config '{p_kv}' "
        f"> {remote_log_dir}/prefill.log 2>&1 < /dev/null &)"
    )
    ssh(arm.host_p, p_cmd, check=True)

    d_kv = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_connector_extra_config":'
        '{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_consumer"},'
        '{"kv_connector":"HiSparseConnector","kv_role":"kv_both",'
        '"kv_connector_extra_config":{"host_pool_gib":256}}]}}'
    )
    d_comp = '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4]}'
    attn_cfg = json.dumps(
        {"hisparse_config": {"device_buffer_size": arm.device_buffer_size}},
        separators=(",", ":"),
    )
    d_cmd = (
        f"rm -rf {remote_log_dir} && mkdir -p {remote_log_dir} && "
        "echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true; "
        f"{common_env}"
        f"export VLLM_HOST_IP={arm.host_d} VLLM_NIXL_SIDE_CHANNEL_HOST={arm.host_d} "
        "VLLM_NIXL_SIDE_CHANNEL_PORT=5659 VLLM_PORT=30000; "
        f"(setsid nohup {HS_PY} -m vllm.entrypoints.cli.main serve {MODEL_PATH} "
        f"--served-model-name {SERVED_MODEL} --trust-remote-code --reasoning-parser glm45 "
        "--kv-cache-dtype fp8_ds_mla --max-model-len 202752 --enable-chunked-prefill "
        "--tensor-parallel-size 8 --distributed-executor-backend mp "
        "--seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8200 "
        "--no-enable-prefix-caching --max-num-batched-tokens 2048 --moe-backend humming "
        "--gpu-memory-utilization 0.93 --max-num-seqs 8 --watermark 0.02 "
        f"--attention-config '{attn_cfg}' "
        f"--compilation-config '{d_comp}' "
        f"--kv-transfer-config '{d_kv}' "
        f"> {remote_log_dir}/decode.log 2>&1 < /dev/null &)"
    )
    ssh(arm.host_d, d_cmd, check=True)

    log(tag, f"Launched HiSparse P={arm.host_p} + D={arm.host_d} (device_buffer_size={arm.device_buffer_size}), waiting for health...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fp = ex.submit(wait_health, f"http://{arm.host_p}:8100", f"{tag}:P", arm.host_p, f"{remote_log_dir}/prefill.log")
        fd = ex.submit(wait_health, f"http://{arm.host_d}:8200", f"{tag}:D", arm.host_d, f"{remote_log_dir}/decode.log")
        fp.result()
        fd.result()


def start_proxy(arm: HiSparseArm, log_path: Path) -> subprocess.Popen:
    subprocess.run(
        f"ps -eo pid=,args= | awk -v p='--port {arm.proxy_port}' 'index($0, \"mc_proxy.py\") > 0 && index($0, p) > 0 {{print $1}}' | xargs -r kill -9 2>/dev/null || true",
        shell=True,
    )
    time.sleep(0.5)
    cmd = [
        HS_PY, MC_PROXY,
        "--host", "127.0.0.1",
        "--port", str(arm.proxy_port),
        "--prefiller-hosts", arm.host_p,
        "--prefiller-ports", "8100",
        "--decoder-hosts", arm.host_d,
        "--decoder-ports", "8200",
        "--pd-protocol", "nixl",
    ]
    fh = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"[{arm.name}] mc_proxy exited early rc={proc.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", arm.proxy_port), timeout=1.0):
                pass
            time.sleep(1.0)
            log(arm.name, f"mc_proxy ready on 127.0.0.1:{arm.proxy_port}")
            return proc
        except OSError:
            time.sleep(0.5)
    proc.kill()
    raise TimeoutError(f"[{arm.name}] mc_proxy did not open :{arm.proxy_port}")


def run_completion(proxy_url: str, body: dict, stop_ev: threading.Event, out_list: list, idx: int) -> None:
    req = urllib.request.Request(
        f"{proxy_url}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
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


def run_arm(arm: HiSparseArm, prompts: list[dict]) -> dict[str, Any]:
    tag = arm.name
    arm_dir = RUN_ROOT / tag
    arm_dir.mkdir(parents=True, exist_ok=True)
    remote_log_dir = f"/tmp/ukv_ablation_log/{tag}"
    proxy_proc = None
    d_url = f"http://{arm.host_d}:8200"

    try:
        cleanup_hosts(arm.host_p, arm.host_d, arm.proxy_port, tag)
        launch_hisparse_1p1d(arm, remote_log_dir)
        proxy_proc = start_proxy(arm, arm_dir / "proxy.log")
        proxy_url = f"http://127.0.0.1:{arm.proxy_port}"

        log(tag, "Sending warmup check (19*27=513)...")
        wresp = json.loads(
            http_req(
                f"{proxy_url}/v1/completions",
                {"model": SERVED_MODEL, "prompt": "Compute 19 * 27 step by step. Answer:", "max_tokens": 16, "temperature": 0.0},
                timeout=300.0,
            )
        )
        log(tag, f"Warmup OK: {wresp['choices'][0]['text'].strip().replace(chr(10), ' ')[:80]!r}")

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
            t = threading.Thread(target=run_completion, args=(proxy_url, body, stop_ev, req_results, idx), daemon=True)
            t.start()
            threads.append(t)

        # Wait for running == 4, then capture two consecutive _METRICS_INTERVAL (2000-step) flushes!
        deadline = time.monotonic() + 1800.0
        bs4_reached = False
        last_hits = -1.0
        flush1 = None
        flush2 = None
        kv_samples = []
        host_samples = []
        t_start = time.monotonic()

        while time.monotonic() < deadline:
            m = parse_metrics(d_url)
            running = int(m.get("vllm:num_requests_running", 0))
            hits = m.get("vllm:hisparse_cache_hits_total", 0.0)
            misses = m.get("vllm:hisparse_cache_misses_total", 0.0)
            gen_tok = m.get("vllm:generation_tokens_total", 0.0)
            if not bs4_reached:
                if running >= BS:
                    bs4_reached = True
                    last_hits = hits
                    log(
                        tag,
                        f"BS={BS} reached at +{time.monotonic()-t_start:.1f}s! "
                        f"gen_tok={gen_tok:.0f} kv={m.get('vllm:kv_cache_usage_perc',0)*100:.1f}% "
                        f"host_kv={m.get('vllm:hisparse_host_cache_usage_perc',0)*100:.1f}%",
                    )
            else:
                kv_samples.append(m.get("vllm:kv_cache_usage_perc", 0.0) * 100.0)
                host_samples.append(m.get("vllm:hisparse_host_cache_usage_perc", 0.0) * 100.0)
                if hits > last_hits:
                    if flush1 is None:
                        flush1 = dict(m)
                        last_hits = hits
                        log(tag, f"Flush #1 at bs={running}: gen_tok={gen_tok:.0f} hits={hits:.0f} misses={misses:.0f}")
                    else:
                        flush2 = dict(m)
                        log(tag, f"Flush #2 at bs={running}: gen_tok={gen_tok:.0f} hits={hits:.0f} misses={misses:.0f}")
                        break
            if all(not t.is_alive() for t in threads):
                log(tag, f"All threads exited early: bs4={bs4_reached} flush1={flush1 is not None} results={req_results}")
                break
            time.sleep(0.5)

        stop_ev.set()
        for t in threads:
            t.join(timeout=10)

        subprocess.run(SCP + [f"root@{arm.host_p}:{remote_log_dir}/prefill.log", str(arm_dir / "prefill.log")], capture_output=True)
        subprocess.run(SCP + [f"root@{arm.host_d}:{remote_log_dir}/decode.log", str(arm_dir / "decode.log")], capture_output=True)

        if flush1 is None or flush2 is None:
            raise RuntimeError(f"[{tag}] Incomplete flush pair (flush1={flush1 is not None}, flush2={flush2 is not None})")

        d_gen = flush2["vllm:generation_tokens_total"] - flush1["vllm:generation_tokens_total"]
        # TP8 workers each report identical per-rank counters; divide by TP_SIZE=8 for logical per-rank metrics
        d_hits_raw = flush2["vllm:hisparse_cache_hits_total"] - flush1["vllm:hisparse_cache_hits_total"]
        d_miss_raw = flush2["vllm:hisparse_cache_misses_total"] - flush1["vllm:hisparse_cache_misses_total"]
        d_h2d_raw = flush2["vllm:hisparse_host_to_device_bytes_total"] - flush1["vllm:hisparse_host_to_device_bytes_total"]

        d_hits = d_hits_raw / TP_SIZE
        d_miss = d_miss_raw / TP_SIZE
        d_h2d = d_h2d_raw / TP_SIZE
        tot_lookups = d_gen * NUM_LAYERS * INDEX_TOPK
        host_lookups = d_hits + d_miss
        host_overflow_pct = 100.0 * host_lookups / tot_lookups
        hot_buf_hit_pct = 100.0 * d_hits / host_lookups if host_lookups > 0 else 0.0
        hot_buf_miss_pct = 100.0 * d_miss / host_lookups if host_lookups > 0 else 0.0
        e2e_miss_pct = 100.0 * d_miss / tot_lookups
        fetch_mb_per_req_step = (d_h2d / d_gen) / (1024.0 * 1024.0)
        bytes_per_miss = d_h2d / d_miss if d_miss > 0 else 0.0

        summary = {
            "arm": tag,
            "desc": arm.desc,
            "device_buffer_size": arm.device_buffer_size,
            "gen_tokens_window": d_gen,
            "steps_window": d_gen / BS,
            "host_overflow_pct": host_overflow_pct,
            "hot_buf_hit_pct": hot_buf_hit_pct,
            "hot_buf_miss_pct": hot_buf_miss_pct,
            "e2e_miss_pct": e2e_miss_pct,
            "fetch_mb_per_req_step": fetch_mb_per_req_step,
            "bytes_per_miss": bytes_per_miss,
            "gpu_kv_usage_pct_mean": sum(kv_samples) / len(kv_samples) if kv_samples else 0.0,
            "host_kv_usage_pct_mean": sum(host_samples) / len(host_samples) if host_samples else 0.0,
            "flush1": flush1,
            "flush2": flush2,
        }
        (arm_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        log(
            tag,
            f"DONE: d_gen={d_gen:.0f} ({d_gen/BS:.0f} steps @ bs=4) | "
            f"host_overflow={host_overflow_pct:.2f}% | hot_hit={hot_buf_hit_pct:.2f}% | "
            f"e2e_miss={e2e_miss_pct:.2f}% | fetch={fetch_mb_per_req_step:.2f} MB/req-step (B/miss={bytes_per_miss:.1f}) | "
            f"D_gpu_kv={summary['gpu_kv_usage_pct_mean']:.1f}%",
        )
        return summary
    finally:
        if proxy_proc is not None:
            try:
                proxy_proc.terminate()
                proxy_proc.wait(timeout=5)
            except Exception:
                proxy_proc.kill()
        cleanup_hosts(arm.host_p, arm.host_d, arm.proxy_port, tag)


def main() -> None:
    prompts = json.loads(PROMPTS_FILE.read_text())
    log("MAIN", f"Loaded {len(prompts)} real 149K LongBench-v2 prompts for HiSparse comparison")
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ARMS)) as ex:
        futs = {ex.submit(run_arm, a, prompts): a for a in ARMS}
        for fut in concurrent.futures.as_completed(futs):
            arm = futs[fut]
            try:
                results[arm.name] = fut.result()
            except Exception as exc:
                log("MAIN", f"ERROR in {arm.name}: {exc}")
                results[arm.name] = {"arm": arm.name, "error": str(exc)}
    out_file = RUN_ROOT / "hisparse_summaries.json"
    out_file.write_text(json.dumps(results, indent=2))
    log("MAIN", f"Saved {out_file}")


if __name__ == "__main__":
    main()
