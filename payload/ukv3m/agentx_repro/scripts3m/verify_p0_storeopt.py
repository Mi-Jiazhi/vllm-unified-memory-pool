#!/usr/bin/env python3
"""Controlled P0 validation hook:
1) Runs standard smoke_3m.py (short_fact, long_recall, ~20K store_hit).
2) Sends a ~32K-token parent prompt, resets P's local prefix cache IMMEDIATELY
   (no 20s sleep!), and fires 8 concurrent sub-agent requests sharing the 32K
   prefix to measure sub-second Handoff Store Snapshot + Coalesced Packed-Block
   lookup/load RPC count and latency.
"""

import concurrent.futures
import json
import os
import random
import subprocess
import sys
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROXY = os.environ["PROXY_URL"]
P_URL = os.environ["P_URL"]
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


def _metrics() -> dict[str, float]:
    out: dict[str, float] = {}
    for line in _req(f"{P_URL}/metrics").splitlines():
        if line.startswith(
            (
                "vllm:prefix_cache_queries_total",
                "vllm:prefix_cache_hits_total",
                "vllm:external_prefix_cache_queries_total",
                "vllm:external_prefix_cache_hits_total",
                "vllm:prompt_tokens_total",
            )
        ):
            name = line.split("{")[0].split(" ")[0]
            out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
    return out


def _chat_ttft(content: str, max_tokens: int = 32) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    ttft = None
    text = ""
    usage = None
    r = urllib.request.Request(
        f"{PROXY}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with OPENER.open(r, timeout=600.0) as resp:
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
                text += delta.get("content") or ""
    total = time.perf_counter() - t0
    return {
        "ttft_s": round(ttft or total, 3),
        "total_s": round(total, 3),
        "text": text.strip()[:120],
        "usage": usage,
    }


def main() -> None:
    smoke_script = os.path.join(
        os.environ["AGX_ROOT"], "scripts3m", "smoke_3m.py"
    )
    rc = subprocess.call([sys.executable, smoke_script])
    if rc != 0:
        sys.exit(rc)

    rng = random.Random(20261114)
    n_rec = 2200  # ~32K tokens
    colors = [rng.choice(COLORS) for _ in range(n_rec)]
    prefix = "\n".join(
        f"第{i}条记录：编号为{i}的货柜颜色是{colors[i]}，存放在第{i % 17}号仓库。"
        for i in range(n_rec)
    )

    # 1. Parent request populates Store via Handoff Snapshot (max_tokens=64 so D is still decoding or freshly done)
    parent_q = f"{prefix}\n\n问题：第500条记录中货柜的颜色是什么？只回答颜色。"
    parent_res = _chat_ttft(parent_q, max_tokens=64)

    # Immediate local APC reset (only 0.5s pause — verifies sub-second Handoff Snapshot!)
    time.sleep(0.5)
    _req(f"{P_URL}/reset_prefix_cache", {})
    m_before = _metrics()

    # 2. Fire 8 concurrent sub-agent queries sharing the ~32K prefix
    targets = [100 + k * 250 for k in range(8)]
    t_burst = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [
            ex.submit(
                _chat_ttft,
                f"{prefix}\n\n问题：第{idx}条记录中货柜的颜色是什么？只回答颜色。",
                32,
            )
            for idx in targets
        ]
        sub_results = [f.result() for f in futs]
    burst_wall = round(time.perf_counter() - t_burst, 3)

    m_after = _metrics()
    ext_hits = (
        m_after.get("vllm:external_prefix_cache_hits_total", 0.0)
        - m_before.get("vllm:external_prefix_cache_hits_total", 0.0)
    )
    loc_hits = (
        m_after.get("vllm:prefix_cache_hits_total", 0.0)
        - m_before.get("vllm:prefix_cache_hits_total", 0.0)
    )
    prompt_total = sum(
        (r.get("usage") or {}).get("prompt_tokens", 0) for r in sub_results
    )
    ttfts = sorted(r["ttft_s"] for r in sub_results)

    report = {
        "parent": parent_res,
        "burst_8x_32k_wall_s": burst_wall,
        "subagent_ttfts_s": ttfts,
        "subagent_ttft_p50_s": ttfts[len(ttfts) // 2],
        "prompt_tokens_total": prompt_total,
        "external_store_hit_tokens": ext_hits,
        "local_apc_hit_tokens": loc_hits,
        "total_hit_ratio": round(
            (ext_hits + loc_hits) / max(1, prompt_total), 4
        ),
    }
    out_path = os.path.join(
        os.environ.get("CASE_DIR", "."), "verify_p0_storeopt.json"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("VERIFY_P0_STOREOPT:", json.dumps(report, ensure_ascii=False))
    if (ext_hits + loc_hits) < 0.85 * prompt_total:
        print("ERROR: hit ratio below 0.85!", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
