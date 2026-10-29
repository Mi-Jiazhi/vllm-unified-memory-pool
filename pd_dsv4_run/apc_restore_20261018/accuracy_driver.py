"""Send each prompt twice through P/D; record tokens, logprobs and P hits.

The second request of a prompt is served from whatever the first left keyed
on the producer, so comparing the two within one instance isolates the
prefix-hit path (restore, recomputed tail) from cross-instance numerics.

Env:
    UKV_ACC_OUT: output JSONL path.
    UKV_ACC_LENGTHS: prompt token targets, one LongBench-v2 sample each.
    UKV_ACC_MAX_TOKENS: generation cap (natural stop, no ignore_eos).
    UKV_ACC_IGNORE_EOS: 1 = always generate UKV_ACC_MAX_TOKENS tokens (for
        models without meaningful output, e.g. a truncated checkpoint).
    UKV_ACC_SETTLE_S: wait after each request so restore/free finish.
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
OUT = os.environ["UKV_ACC_OUT"]
LENGTHS = [
    int(x)
    for x in os.environ.get(
        "UKV_ACC_LENGTHS", "12000 16000 20000 24000 28000 32000 38000 44000"
    ).split()
]
MAX_TOKENS = int(os.environ.get("UKV_ACC_MAX_TOKENS", "384"))
IGNORE_EOS = os.environ.get("UKV_ACC_IGNORE_EOS", "0") == "1"
SETTLE_S = float(os.environ.get("UKV_ACC_SETTLE_S", "3"))
NO_PROXY = {"http": None, "https": None}
TEMPLATE = """Please read the following text and answer the question below.

<text>
$DOC$
</text>

What is the correct answer to this question: $Q$
Choices:
(A) $C_A$
(B) $C_B$
(C) $C_C$
(D) $C_D$

Explain your reasoning step by step, quoting the text where it helps, then \
finish with "The correct answer is (X)"."""


def pick_samples() -> list[tuple[str, int, str]]:
    """One distinct LongBench-v2 sample per length, shortest context first."""
    hf_home = Path(os.environ.get("HF_HOME", "/dockerdata/.cache/huggingface"))
    data = json.loads((hf_home / "datasets/THUDM/LongBench-v2/data.json").read_text())
    by_id = {item["_id"]: item for item in data}
    counts = json.loads(
        (Path(bench.__file__).with_name("longbench_v2_prompt_tokens.json")).read_text()
    )
    used: set[str] = set()
    picked = []
    for length in LENGTHS:
        sample_id = next(
            i
            for n, i in sorted((n, i) for i, n in counts.items())
            if n >= length * 1.05 and i not in used
        )
        used.add(sample_id)
        item = by_id[sample_id]
        context = item["context"]
        context = context[: int(length * len(context) / counts[sample_id])]
        prompt = (
            TEMPLATE.replace("$DOC$", context.strip())
            .replace("$Q$", item["question"].strip())
            .replace("$C_A$", item["choice_A"].strip())
            .replace("$C_B$", item["choice_B"].strip())
            .replace("$C_C$", item["choice_C"].strip())
            .replace("$C_D$", item["choice_D"].strip())
        )
        picked.append((sample_id, length, prompt))
    return picked


def prefix_hits() -> float:
    text = requests.get(f"{PREFILL}/metrics", proxies=NO_PROXY, timeout=30).text
    return sum(
        float(line.rsplit(" ", 1)[1])
        for line in text.splitlines()
        if line.startswith("vllm:prefix_cache_hits_total")
    )


def chat(prompt: str) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "seed": 0,
        "logprobs": True,
        "top_logprobs": 5,
        "return_tokens_as_token_ids": True,
    }
    if IGNORE_EOS:
        payload["ignore_eos"] = True
    response = requests.post(
        f"{PROXY}/v1/chat/completions", json=payload, timeout=1800, proxies=NO_PROXY
    )
    response.raise_for_status()
    return response.json()


def token_id(token: str) -> int:
    return int(token.split(":", 1)[1])


with open(OUT, "w", encoding="utf-8") as fh:
    for sample_id, length, prompt in pick_samples():
        for attempt in (1, 2):
            before = prefix_hits()
            started = time.time()
            body = chat(prompt)
            elapsed = time.time() - started
            time.sleep(SETTLE_S)
            choice = body["choices"][0]
            content = (choice.get("logprobs") or {}).get("content") or []
            row = {
                "sample_id": sample_id,
                "length": length,
                "attempt": attempt,
                "prompt_tokens": body["usage"]["prompt_tokens"],
                "completion_tokens": body["usage"]["completion_tokens"],
                "finish_reason": choice["finish_reason"],
                "producer_hit_tokens": int(prefix_hits() - before),
                "seconds": round(elapsed, 3),
                "token_ids": [token_id(item["token"]) for item in content],
                "logprobs": [item["logprob"] for item in content],
                "top5": [
                    [[token_id(t["token"]), t["logprob"]] for t in item["top_logprobs"]]
                    for item in content
                ],
                "text": choice["message"]["content"],
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(
                "UKV_ACC",
                sample_id,
                length,
                attempt,
                row["prompt_tokens"],
                row["producer_hit_tokens"],
                row["completion_tokens"],
                row["finish_reason"],
                repr(row["text"][-60:]),
                flush=True,
            )
