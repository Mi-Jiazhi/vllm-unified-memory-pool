#!/usr/bin/env python3
"""16-GPU P3 KV Pool & WARM_DONE Reclamation Micro-Probe on GLM-5.1:
1) Runs standard smoke_3m.py + sub-second Handoff Store Snapshot + 8x 32K Store hit check
   (verifying C4A_PERMUTE=1 + STORE_COALESCE_PACKED_BLOCK=1 32 MiB D2H bounce put + 1-segment get).
2) Launches 4 concurrent ~48K-token long-decoding requests (max_tokens=256) so they stay actively
   decoding on D while P settles C4A permutation & receives WARM_DONE, measuring:
   - Exact P KV usage before admission, peak before WARM_DONE, and steady cold-hold on P during D decode!
   - Exact PP0 / PP1 physical block counts & GPU KV cache size from prefill.log,
   - C4A_PERMUTATION_STATS & Mooncake bounce-buffer registration from prefill.log / prefill_b.log.
"""

import concurrent.futures
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROXY = os.environ["PROXY_URL"]
P_URL = os.environ["P_URL"]
D_URL = os.environ["D_URL"]
MODEL = os.environ.get("UKV_SERVED_MODEL") or "glm-5.1"
COLORS = ["红色", "橙色", "黄色", "绿色", "青色", "蓝色", "紫色", "黑色", "白色", "灰色"]


def _req(url: str, body: dict | None = None, timeout: float = 600.0) -> str:
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data is not None else "GET",
    )
    with OPENER.open(r, timeout=timeout) as resp:
        return resp.read().decode()


def _gauge(url: str, prefix: str) -> float:
    for line in _req(f"{url}/metrics").splitlines():
        if line.startswith(prefix):
            return float(line.rsplit(" ", 1)[1])
    return 0.0


def _stream_hold_decode(
    content: str,
    first_tok_barrier: list[float],
    lock: threading.Lock,
    max_tokens: int = 320,
) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "min_tokens": max_tokens,
        "ignore_eos": True,
        "temperature": 0.6,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    ttft = None
    usage = None
    r = urllib.request.Request(
        f"{PROXY}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with OPENER.open(r, timeout=900.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                tok = (
                    (delta.get("content") or "")
                    + (delta.get("reasoning_content") or "")
                    + (delta.get("reasoning") or "")
                )
                if tok and ttft is None:
                    ttft = time.perf_counter() - t0
                    with lock:
                        first_tok_barrier.append(time.perf_counter())
    return {"ttft_s": round(ttft or 0.0, 3), "usage": usage}


def main() -> None:
    # Step 1: Run verify_p0_storeopt.py (includes smoke_3m.py + 32K Store Handoff Snapshot + 8x subagent hit check)
    p0_script = os.path.join(os.environ["AGX_ROOT"], "scripts3m", "verify_p0_storeopt.py")
    rc = subprocess.call([sys.executable, p0_script])
    if rc != 0:
        sys.exit(rc)

    # Clear local APC so the 4 fresh 48K requests allocate fresh private C4A bundles on P
    _req(f"{P_URL}/reset_prefix_cache", {})
    time.sleep(0.5)
    p_kv_idle = _gauge(P_URL, "vllm:kv_cache_usage_perc{")

    # Step 2: Launch 4 distinct ~48K-token prompts that decode 320 tokens (~9-10s on D)
    rng = random.Random(998877)
    prompts = []
    for req_idx in range(4):
        n_rec = 3300  # ~48K tokens each, distinct per request so zero cross-request sharing!
        lines = [
            f"批次{req_idx}-序号{i}：传感器读数={rng.randint(1000, 9999)}，状态={COLORS[i % 10]}。"
            for i in range(n_rec)
        ]
        prompts.append("\n".join(lines) + "\n请详细总结以上读数分布规律。")

    first_toks: list[float] = []
    lock = threading.Lock()
    samples: list[dict] = []
    stop_sample = False

    def _poller() -> None:
        while not stop_sample:
            try:
                pkv = _gauge(P_URL, "vllm:kv_cache_usage_perc{")
                prun = _gauge(P_URL, "vllm:num_requests_running{")
                dkv = _gauge(D_URL, "vllm:kv_cache_usage_perc{")
                drun = _gauge(D_URL, "vllm:num_requests_running{")
                samples.append(
                    {
                        "t": round(time.perf_counter(), 3),
                        "p_kv": round(pkv, 5),
                        "p_run": prun,
                        "d_kv": round(dkv, 5),
                        "d_run": drun,
                    }
                )
            except Exception:
                pass
            time.sleep(0.25)

    poller_t = threading.Thread(target=_poller, daemon=True)
    poller_t.start()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(_stream_hold_decode, p, first_toks, lock, 320)
            for p in prompts
        ]
        hold_results = [f.result() for f in futs]
    time.sleep(1.0)
    stop_sample = True
    poller_t.join(timeout=2.0)

    # Parse prefill.log for exact PP0/PP1 block counts, GPU KV cache size, bounce buffer, and ukvkv census
    case_dir = os.environ.get("CASE_DIR", ".")
    prefill_log = os.path.join(case_dir, "prefill.log")
    log_text = open(prefill_log, encoding="utf-8", errors="replace").read() if os.path.exists(prefill_log) else ""

    avail_gib = re.findall(r"Available KV cache memory: ([0-9.]+) GiB", log_text)
    num_blocks_list = [int(x) for x in re.findall(r"packed KV layout: bytes_per_block=\d+ num_blocks=(\d+)", log_text)]
    kv_tokens = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", log_text)
    bounce_msgs = re.findall(r"Registered \d+ MiB pinned bounce buffer.*", log_text)
    perm_enabled = "Unified KV producer C4A permutation is enabled" in log_text
    census_lines = [
        json.loads(m)
        for m in re.findall(r"ukvkv (\{.*\})", log_text)
    ]

    # Samples when all 4 requests are simultaneously decoding on D (d_run == 4 and p_run == 0)
    steady_d4 = [s for s in samples if s["d_run"] >= 4 and s["p_run"] == 0]
    total_prompt_toks = sum((r.get("usage") or {}).get("prompt_tokens", 0) for r in hold_results)

    summary = {
        "avail_kv_gib": avail_gib,
        "packed_num_blocks_by_rank": num_blocks_list,
        "pp0_blocks": max(num_blocks_list) if num_blocks_list else 0,
        "pp1_blocks": min(num_blocks_list) if num_blocks_list else 0,
        "gpu_kv_cache_tokens": kv_tokens[-1] if kv_tokens else None,
        "c4a_permute_enabled": perm_enabled,
        "bounce_buffer_registered": bool(bounce_msgs),
        "p_kv_idle": round(p_kv_idle, 5),
        "total_4req_prompt_tokens": total_prompt_toks,
        "steady_d4_samples_count": len(steady_d4),
        "steady_d4_p_kv_min": min((s["p_kv"] for s in steady_d4), default=None),
        "steady_d4_p_kv_median": (
            sorted(s["p_kv"] for s in steady_d4)[len(steady_d4) // 2]
            if steady_d4
            else None
        ),
        "steady_d4_d_kv_median": (
            sorted(s["d_kv"] for s in steady_d4)[len(steady_d4) // 2]
            if steady_d4
            else None
        ),
        "census_fin_cold_samples": [
            c for c in census_lines if "fin_cold" in c.get("by_kind", {})
        ][-3:],
    }
    out_path = os.path.join(case_dir, "verify_p3_kvopt.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("VERIFY_P3_KVOPT:", json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
