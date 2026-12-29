#!/usr/bin/env python3
"""Zero-distortion Decode Host vs GPU bottleneck probe using VLLM_HOST_STEP_TRACE=1:
Measures exact host-step marks (fwd.begin>fwd.end, gpu_span, gpu_gap_host, sample_tokens)
across:
  1) bs=12 @ 16K context (clean D-only)
  2) bs=12 @ 64K context (clean D-only, matching AgentX mean context & D_run)
  3) bs=12 @ 64K context + continuous P 16K prefill load (matching online P+D contention)
"""

import asyncio
import json
import os
import sys
import time
import urllib.parse
from pathlib import Path

import aiohttp

sys.path.insert(0, "/dockerdata/ppbubble_val/ctb/decode_prof_20261113")
from run_bs32_decode_profile import build_or_load_prompts, fetch_decode_metrics  # noqa: E402
from run_true_bs32_profile import run_true_concurrent_batch  # noqa: E402


async def wait_idle(host: str, decode_port: int) -> None:
    for _ in range(90):
        md = fetch_decode_metrics(host, decode_port)
        if (
            md.get("vllm:num_requests_running", 0.0) == 0
            and md.get("vllm:num_requests_waiting", 0.0) == 0
        ):
            break
        await asyncio.sleep(0.5)
    await asyncio.sleep(1.5)


def make_64k_prompts(prompts_16k: list[str], count: int = 16) -> list[str]:
    out = []
    n = len(prompts_16k)
    for i in range(count):
        parts = [
            f"[64K-Session-{i:02d}-Part-{k}-Salt-{99991*(i+1)+k}]\n"
            + prompts_16k[(i * 3 + k * 7) % n]
            for k in range(4)
        ]
        out.append("\n\n".join(parts))
    return out


async def run_bs12_with_p_load(
    host: str,
    proxy_port: int,
    prefill_port: int,
    decode_port: int,
    prompts_64k: list[str],
    p_load_prompts: list[str],
    steady_window_s: float = 12.0,
) -> dict:
    stop_p = asyncio.Event()
    p_url = f"http://{host}:{prefill_port}/v1/completions"

    async def p_hammer() -> None:
        idx = 0
        timeout = aiohttp.ClientTimeout(total=600)
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            while not stop_p.is_set():
                salt = f"[P-Load-Nonce-{time.monotonic_ns()}]\n"
                body = {
                    "model": "glm-5.1",
                    "prompt": salt + p_load_prompts[idx % len(p_load_prompts)],
                    "max_tokens": 1,
                    "temperature": 0.0,
                }
                idx += 1
                try:
                    async with sess.post(p_url, json=body) as r:
                        await r.read()
                except Exception:
                    await asyncio.sleep(0.1)

    bs = 12
    url = f"http://{host}:{proxy_port}/v1/completions"
    chunk_times: list[list[float]] = [[] for _ in range(bs)]
    first_seen = [False] * bs
    stop_d = asyncio.Event()
    timeout = aiohttp.ClientTimeout(total=3600, sock_read=1800)

    async def one_d(i: int, sess: aiohttp.ClientSession) -> None:
        body = {
            "model": "glm-5.1",
            "prompt": prompts_64k[i],
            "max_tokens": 20000,
            "temperature": 0.6,
            "ignore_eos": True,
            "stream": True,
        }
        seen = 0
        try:
            async with sess.post(url, json=body) as resp:
                async for raw in resp.content:
                    if stop_d.is_set():
                        break
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    obj = json.loads(line[6:])
                    ch = obj.get("choices") or []
                    if ch and (ch[0].get("text") or "" or seen == 0):
                        chunk_times[i].append(time.perf_counter())
                        seen += 1
                        if seen >= 6:
                            first_seen[i] = True
        except asyncio.CancelledError:
            pass

    async with aiohttp.ClientSession(timeout=timeout) as sess:
        d_tasks = [asyncio.create_task(one_d(i, sess)) for i in range(bs)]
        while True:
            md = fetch_decode_metrics(host, decode_port)
            if sum(first_seen) == bs and int(round(md.get("vllm:num_requests_running", 0))) == bs:
                break
            await asyncio.sleep(0.5)
        p_tasks = [asyncio.create_task(p_hammer()) for _ in range(2)]
        await asyncio.sleep(3.0)
        m0 = fetch_decode_metrics(host, decode_port)
        w0 = time.perf_counter()
        await asyncio.sleep(steady_window_s)
        w1 = time.perf_counter()
        m1 = fetch_decode_metrics(host, decode_port)
        stop_p.set()
        stop_d.set()
        for t in p_tasks + d_tasks:
            t.cancel()
        await asyncio.gather(*(p_tasks + d_tasks), return_exceptions=True)

    dt = w1 - w0
    drafts = m1.get("vllm:spec_decode_num_drafts_total", 0.0) - m0.get("vllm:spec_decode_num_drafts_total", 0.0)
    acc = m1.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
    mtp_len = 1.0 + acc / max(drafts, 1.0)
    step_ms = (dt * 1000.0) / (drafts / bs)
    return {
        "bs": bs,
        "window_s": round(dt, 3),
        "mtp_acceptance_len": round(mtp_len, 4),
        "decode_tok_per_s": round((drafts + acc) / dt, 2),
        "server_per_req_step_interval_ms": round(step_ms, 3),
        "server_effective_itl_ms": round(step_ms / mtp_len, 3),
        "engine_half_cadence_step_ms": round(step_ms / 2.0, 3),
    }


async def main() -> None:
    proxy_u = urllib.parse.urlparse(os.environ["PROXY_URL"])
    p_u = urllib.parse.urlparse(os.environ["P_URL"])
    d_u = urllib.parse.urlparse(os.environ["D_URL"])
    host = proxy_u.hostname or "127.0.0.1"
    proxy_port = proxy_u.port or 8192
    p_port = p_u.port or 8100
    d_port = d_u.port or 8200

    prompts_16k = build_or_load_prompts(24, 16384)
    prompts_64k = make_64k_prompts(prompts_16k, 14)

    print("=== [1/2] Running bs=12 @ 64K (clean D-only) ===", flush=True)
    r_64k = await run_true_concurrent_batch(
        host, proxy_port, p_port, d_port, prompts_64k[:12], max_tokens=20000, steady_window_s=12.0, do_profile=False
    )
    await wait_idle(host, d_port)

    print("=== [2/2] Running bs=12 @ 64K + Concurrent P 16K Prefill Contention ===", flush=True)
    r_64k_pload = await run_bs12_with_p_load(
        host, proxy_port, p_port, d_port, prompts_64k[:12], prompts_16k[12:20], steady_window_s=12.0
    )
    await wait_idle(host, d_port)

    case_dir = Path(os.environ.get("CASE_DIR", "."))
    summary = {
        "bs12_64k_clean": r_64k,
        "bs12_64k_with_p_prefill": r_64k_pload,
    }
    (case_dir / "host_vs_gpu_probe.json").write_text(json.dumps(summary, indent=2))
    print("HOST_VS_GPU_PROBE_64K:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
