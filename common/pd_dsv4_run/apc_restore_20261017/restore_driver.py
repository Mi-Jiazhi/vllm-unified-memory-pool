"""Send each prompt twice through P/D and record the producer's prefix hit.

The second request can only hit what the first left keyed on the producer:
under pool conservation that is every prompt page only if displaced pages
were restored to their homes before the producer freed the first request.
"""

import json
import os
import sys
import time

import requests

sys.path.insert(0, "/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
import bench_pd_ttft_tpot as bench  # noqa: E402

PROXY = os.environ["UNIFIED_KV_PD_PROXY_URL"]
PREFILL = os.environ["UNIFIED_KV_PD_PREFILL_URL"]
MODEL = os.environ["UNIFIED_KV_PD_MODEL"]
OUT = os.environ["UKV_RESTORE_OUT"]
LENGTHS = [int(x) for x in os.environ.get("UKV_RESTORE_LENGTHS", "12000").split()]
MAX_TOKENS = int(os.environ.get("UKV_RESTORE_MAX_TOKENS", "64"))
SETTLE_S = float(os.environ.get("UKV_RESTORE_SETTLE_S", "3"))
NO_PROXY = {"http": None, "https": None}


def prefix_counters() -> tuple[float, float]:
    text = requests.get(f"{PREFILL}/metrics", proxies=NO_PROXY, timeout=30).text

    def total(name: str) -> float:
        return sum(
            float(line.rsplit(" ", 1)[1])
            for line in text.splitlines()
            if line.startswith(name)
        )

    return total("vllm:prefix_cache_hits_total"), total(
        "vllm:prefix_cache_queries_total"
    )


def chat(prompt: str) -> tuple[str, int]:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "seed": 0,
        "ignore_eos": True,
    }
    response = requests.post(
        f"{PROXY}/v1/chat/completions", json=payload, timeout=900, proxies=NO_PROXY
    )
    response.raise_for_status()
    body = response.json()
    return body["choices"][0]["message"]["content"], body["usage"]["prompt_tokens"]


with open(OUT, "w", encoding="utf-8") as fh:
    for length in LENGTHS:
        prompt = bench.load_prompts(1, length)[0]
        for attempt in (1, 2):
            hits_before, queries_before = prefix_counters()
            started = time.time()
            text, prompt_tokens = chat(prompt)
            elapsed = time.time() - started
            # D retires the request, the restore commits, then P frees it.
            time.sleep(SETTLE_S)
            hits_after, queries_after = prefix_counters()
            row = {
                "length": length,
                "attempt": attempt,
                "prompt_tokens": prompt_tokens,
                "producer_hit_tokens": int(hits_after - hits_before),
                "producer_query_tokens": int(queries_after - queries_before),
                "seconds": round(elapsed, 3),
                "text": text,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(
                "UKV_RESTORE",
                length,
                attempt,
                prompt_tokens,
                row["producer_hit_tokens"],
                row["producer_query_tokens"],
                repr(text[:60]),
                flush=True,
            )
