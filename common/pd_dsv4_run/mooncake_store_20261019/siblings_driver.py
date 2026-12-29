"""A sibling request that shares a prefix with one still decoding.

Per pair: send A (a shared document, then its own suffix document and a
question) streaming, and as soon as A's first token arrives send B (the same
shared document, a different suffix and question) while A keeps decoding.
A's producer blocks are still held then, so B cannot hit them locally
(require_free_cache_hits), and A's restore has not committed: B can only hit
what A exported at its handoff, i.e. the last checkpoint tail below the fork,
>= floor(fork / interval) * interval with fork ~ prompt(A) - suffix tokens.

Env:
    UKV_SIB_OUT: output JSONL.
    UKV_SIB_PAIRS: number of A/B pairs (fresh documents each).
    UKV_SIB_DOC_TOKENS: shared document tokens.
    UKV_SIB_SUFFIX_TOKENS: tokens of each request's own suffix document.
    UKV_SIB_MAX_TOKENS: A's decode tokens (ignore_eos), long enough to still
        run when B's prefill ends.
    UKV_SIB_INTERVAL: retention interval of the exported checkpoint tails.
"""

import json
import os
import sys
import threading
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
OUT = os.environ["UKV_SIB_OUT"]
PAIRS = int(os.environ.get("UKV_SIB_PAIRS", "2"))
DOC_TOKENS = int(os.environ.get("UKV_SIB_DOC_TOKENS", "16000"))
SUFFIX_TOKENS = int(os.environ.get("UKV_SIB_SUFFIX_TOKENS", "1500"))
MAX_TOKENS = int(os.environ.get("UKV_SIB_MAX_TOKENS", "1024"))
INTERVAL = int(os.environ.get("UKV_SIB_INTERVAL", "4096"))
NO_PROXY = {"http": None, "https": None}


def documents(count: int, tokens: int, skip: int = 0) -> list[str]:
    hf_home = Path(os.environ.get("HF_HOME", "/dockerdata/.cache/huggingface"))
    data = json.loads((hf_home / "datasets/THUDM/LongBench-v2/data.json").read_text())
    by_id = {item["_id"]: item for item in data}
    counts = json.loads(
        Path(bench.__file__).with_name("longbench_v2_prompt_tokens.json").read_text()
    )
    ids = [i for n, i in sorted((n, i) for i, n in counts.items()) if n >= tokens]
    picked = ids[skip : skip + count]
    if len(picked) < count:
        raise SystemExit(f"only {len(ids)} contexts >= {tokens} tokens")
    return [
        by_id[i]["context"][: int(tokens * len(by_id[i]["context"]) / counts[i])]
        for i in picked
    ]


def stream(text: str, max_tokens: int, first_token: threading.Event, out: dict):
    started = time.time()
    with requests.post(
        f"{PROXY}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": max_tokens,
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
        for line in response.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                out["prompt_tokens"] = chunk["usage"]["prompt_tokens"]
            if not first_token.is_set() and any(
                (c.get("delta") or {}).get("content") for c in chunk.get("choices", ())
            ):
                out["ttft_s"] = round(time.time() - started, 3)
                out["first_token_wall"] = time.time()
                first_token.set()
    out["end_wall"] = time.time()


def prompt(shared: str, suffix: str, question: str) -> str:
    return f"<text>\n{shared}\n</text>\n\n<text>\n{suffix}\n</text>\n\n{question}"


shared_docs = documents(PAIRS, DOC_TOKENS)
suffix_docs = documents(2 * PAIRS, SUFFIX_TOKENS, skip=PAIRS + 50)
with open(OUT, "w", encoding="utf-8") as fh:
    for index, shared in enumerate(shared_docs):
        a, b = {}, {}
        a_first = threading.Event()
        a_thread = threading.Thread(
            target=stream,
            args=(
                prompt(shared, suffix_docs[2 * index], "Summarize both texts."),
                MAX_TOKENS,
                a_first,
                a,
            ),
        )
        a_thread.start()
        a_first.wait(timeout=1800)
        before = samples.counters(PREFILL)
        b_first = threading.Event()
        stream(
            prompt(shared, suffix_docs[2 * index + 1], "What do both texts share?"),
            16,
            b_first,
            b,
        )
        after = samples.counters(PREFILL)
        a_thread.join()
        b["local"] = int(after["local"] - before["local"])
        b["external"] = int(after["external"] - before["external"])
        # The suffix's token count is estimated from characters: allow 512.
        fork = a["prompt_tokens"] - SUFFIX_TOKENS - 512
        expected = fork // INTERVAL * INTERVAL
        row = {
            "pair": index,
            "a": a,
            "b": b,
            "a_decoding_at_b_first_token": a["end_wall"] > b["first_token_wall"],
            "expected_min_store_hit": expected,
            "pass": b["external"] >= expected,
        }
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        print("UKV_SIB", json.dumps(row), flush=True)
