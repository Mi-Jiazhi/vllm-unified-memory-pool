"""Producer memory pressure: how much of a finished prompt still hits.

For each filler count X: send a fresh prompt A, then X distinct fillers of
the same length, then A again, all one at a time. The second A's producer
hit shows how much of A's cached prefix survived X prompts' worth of
allocations from the free queue.

Env:
    UKV_PR_OUT: output JSONL.
    UKV_PR_LENGTH: prompt tokens.
    UKV_PR_FILLERS: space-separated filler counts.
    UKV_PR_MAX_TOKENS: decode tokens per request (ignore_eos).
"""

import json
import os
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, "/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
import bench_pd_ttft_tpot as bench  # noqa: E402

PROXY = os.environ["UNIFIED_KV_PD_PROXY_URL"]
PREFILL = os.environ["UNIFIED_KV_PD_PREFILL_URL"]
MODEL = os.environ["UNIFIED_KV_PD_MODEL"]
OUT = os.environ["UKV_PR_OUT"]
LENGTH = int(os.environ.get("UKV_PR_LENGTH", "20000"))
FILLERS = [int(x) for x in os.environ.get("UKV_PR_FILLERS", "0 1 2 3 4 5").split()]
MAX_TOKENS = int(os.environ.get("UKV_PR_MAX_TOKENS", "64"))
SETTLE_S = float(os.environ.get("UKV_PR_SETTLE_S", "2"))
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
    docs = []
    for sample_id in ids[:count]:
        context = by_id[sample_id]["context"]
        docs.append(
            "<text>\n"
            + context[: int(LENGTH * len(context) / counts[sample_id])]
            + "\n</text>\n\nSummarize the text."
        )
    return docs


def hits() -> float:
    text = requests.get(f"{PREFILL}/metrics", proxies=NO_PROXY, timeout=30).text
    return sum(
        float(line.rsplit(" ", 1)[1])
        for line in text.splitlines()
        if line.startswith("vllm:prefix_cache_hits_total")
    )


def send(prompt: str) -> tuple[int, int]:
    before = hits()
    response = requests.post(
        f"{PROXY}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": MAX_TOKENS,
            "temperature": 0.0,
            "ignore_eos": True,
        },
        timeout=1800,
        proxies=NO_PROXY,
    )
    response.raise_for_status()
    time.sleep(SETTLE_S)
    return response.json()["usage"]["prompt_tokens"], int(hits() - before)


docs = iter(documents(sum(FILLERS) + len(FILLERS)))
with open(OUT, "w", encoding="utf-8") as fh:
    for fillers in FILLERS:
        target = next(docs)
        prompt_tokens, first_hit = send(target)
        filler_tokens = sum(send(next(docs))[0] for _ in range(fillers))
        _, second_hit = send(target)
        row = {
            "fillers": fillers,
            "filler_tokens": filler_tokens,
            "prompt_tokens": prompt_tokens,
            "first_hit": first_hit,
            "second_hit": second_hit,
        }
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        print("UKV_PR", json.dumps(row), flush=True)
