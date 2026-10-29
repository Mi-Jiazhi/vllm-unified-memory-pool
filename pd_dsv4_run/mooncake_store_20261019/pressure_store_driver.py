"""Producer memory pressure with the Mooncake store as a second tier.

For each filler count X: send a fresh prompt A, then X distinct fillers of
the same length, then A again, one at a time. The second A shows where its
prefix came from once X prompts' worth of allocations churned the producer's
free queue: the local prefix cache, the store, or nowhere.

Env:
    UKV_PR_OUT: output JSONL.
    UKV_PR_LENGTH: prompt tokens.
    UKV_PR_FILLERS: space-separated filler counts.
    UKV_PR_MAX_TOKENS: decode tokens per request (ignore_eos).
    UKV_PR_SETTLE_S: wait after each request (restore + export).
"""

import json
import os
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, "/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_pd_ttft_tpot as bench  # noqa: E402
import store_driver as samples  # noqa: E402

PROXY = os.environ["UNIFIED_KV_PD_PROXY_URL"]
PREFILL = os.environ["UNIFIED_KV_PD_PREFILL_URL"]
MODEL = os.environ["UNIFIED_KV_PD_MODEL"]
OUT = os.environ["UKV_PR_OUT"]
LENGTH = int(os.environ.get("UKV_PR_LENGTH", "20000"))
FILLERS = [int(x) for x in os.environ.get("UKV_PR_FILLERS", "0 3 5").split()]
MAX_TOKENS = int(os.environ.get("UKV_PR_MAX_TOKENS", "64"))
SETTLE_S = float(os.environ.get("UKV_PR_SETTLE_S", "3"))
NO_PROXY = {"http": None, "https": None}


def documents(count: int) -> list[str]:
    hf_home = Path(os.environ.get("HF_HOME", "/dockerdata/.cache/huggingface"))
    data = json.loads((hf_home / "datasets/THUDM/LongBench-v2/data.json").read_text())
    by_id = {item["_id"]: item for item in data}
    counts = json.loads(
        Path(bench.__file__).with_name("longbench_v2_prompt_tokens.json").read_text()
    )
    ids = [i for n, i in sorted((n, i) for i, n in counts.items()) if n >= LENGTH]
    if len(ids) < count:
        raise SystemExit(f"only {len(ids)} contexts >= {LENGTH} tokens")
    return [
        "<text>\n"
        + by_id[sample_id]["context"][
            : int(LENGTH * len(by_id[sample_id]["context"]) / counts[sample_id])
        ]
        + "\n</text>\n\nSummarize the text."
        for sample_id in ids[:count]
    ]


def send(prompt: str) -> dict:
    before = samples.counters(PREFILL)
    started = time.time()
    with requests.post(
        f"{PROXY}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": MAX_TOKENS,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        timeout=1800,
        proxies=NO_PROXY,
        stream=True,
    ) as response:
        response.raise_for_status()
        ttft, usage = None, {}
        for line in response.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            if ttft is None and any(
                (c.get("delta") or {}).get("content") for c in chunk.get("choices", ())
            ):
                ttft = time.time() - started
    time.sleep(SETTLE_S)
    after = samples.counters(PREFILL)
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "local": int(after["local"] - before["local"]),
        "external": int(after["external"] - before["external"]),
        "ttft_s": round(ttft or 0.0, 3),
    }


docs = iter(documents(sum(FILLERS) + len(FILLERS)))
with open(OUT, "w", encoding="utf-8") as fh:
    for fillers in FILLERS:
        target = next(docs)
        first = send(target)
        filler_tokens = sum(send(next(docs))["prompt_tokens"] for _ in range(fillers))
        second = send(target)
        row = {
            "fillers": fillers,
            "filler_tokens": filler_tokens,
            "first": first,
            "second": second,
        }
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        print("UKV_PR", json.dumps(row), flush=True)
