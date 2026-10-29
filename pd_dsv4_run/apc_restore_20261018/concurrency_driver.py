"""Concurrent P/D rounds for restore robustness: hits, outcomes, identities.

Env:
    UKV_CC_OUT: output JSONL (one row per request, one per round summary).
    UKV_CC_SCENARIOS: space-separated "name:bs:tokens", run in order. Names:
        distinct   bs distinct prompts, sent concurrently in two rounds.
        shared     one document, bs different questions, two rounds.
        multiturn  bs conversations; round 2 appends the answer and a turn.
        abort      bs distinct prompts streamed; round 1 disconnects after a
                   few chunks (aborted on D, so never restored), round 2 is
                   a normal repeat.
        prefixseq  "prefixseq:bs:tokens:suffix": one tokens-long document,
                   then a different suffix-long document and question per
                   prompt, sent one after another in two rounds; each row
                   records its own producer hit tokens. In round 1 a later
                   prompt can only hit the shared document, an intermediate
                   boundary of the earlier prompts.
    UKV_CC_MAX_TOKENS: tokens per request (ignore_eos, so decode length and
        hence displacement are the same in every round).
    UKV_CC_SETTLE_S: wait between rounds so restores finish.
    UKV_CC_SEQ_SETTLE_S: wait after each request of a sequential round, so the
        previous request's producer blocks are released (a block still held
        cannot serve another request's hit).
    UKV_CC_PREFIX_DOC_MIN: prefixseq takes its shared document from those at
        least this many tokens long (cut to the scenario's tokens), so it can
        avoid the documents other scenarios use.
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import aiohttp
import requests

sys.path.insert(0, "/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
import bench_pd_ttft_tpot as bench  # noqa: E402

PROXY = os.environ["UNIFIED_KV_PD_PROXY_URL"]
PREFILL = os.environ["UNIFIED_KV_PD_PREFILL_URL"]
MODEL = os.environ["UNIFIED_KV_PD_MODEL"]
OUT = os.environ["UKV_CC_OUT"]
SCENARIOS = os.environ.get(
    "UKV_CC_SCENARIOS",
    "distinct:4:16000 distinct:16:8000 shared:8:16000 multiturn:8:12000 abort:8:12000",
).split()
MAX_TOKENS = int(os.environ.get("UKV_CC_MAX_TOKENS", "128"))
SETTLE_S = float(os.environ.get("UKV_CC_SETTLE_S", "5"))
SEQ_SETTLE_S = float(os.environ.get("UKV_CC_SEQ_SETTLE_S", "0"))
PREFIX_DOC_MIN = int(os.environ.get("UKV_CC_PREFIX_DOC_MIN", "0"))
NO_PROXY = {"http": None, "https": None}
QUESTIONS = (
    "Summarize the text in one sentence.",
    "Who is the main subject of the text?",
    "List three facts stated in the text.",
    "What is the tone of the text?",
    "What happens at the end of the text?",
    "Name one place mentioned in the text.",
    "What question does the text leave open?",
    "Quote the first sentence of the text.",
)


def documents(count: int, tokens: int, min_tokens: int = 0) -> list[str]:
    """``count`` distinct LongBench-v2 contexts of at least ``min_tokens``
    (default ``tokens``) tokens, cut to about ``tokens``."""
    hf_home = Path(os.environ.get("HF_HOME", "/dockerdata/.cache/huggingface"))
    data = json.loads((hf_home / "datasets/THUDM/LongBench-v2/data.json").read_text())
    by_id = {item["_id"]: item for item in data}
    counts = json.loads(
        Path(bench.__file__).with_name("longbench_v2_prompt_tokens.json").read_text()
    )
    floor = max(tokens, min_tokens)
    ids = [i for n, i in sorted((n, i) for i, n in counts.items()) if n >= floor]
    docs = []
    for sample_id in ids[:count]:
        context = by_id[sample_id]["context"]
        docs.append(context[: int(tokens * len(context) / counts[sample_id])])
    return docs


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


async def chat(session, messages, *, abort_after: int = 0) -> dict:
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "seed": 0,
        "ignore_eos": True,
        "stream": bool(abort_after),
    }
    async with session.post(f"{PROXY}/v1/chat/completions", json=payload) as resp:
        resp.raise_for_status()
        if not abort_after:
            body = await resp.json()
            choice = body["choices"][0]
            return {
                "id": body["id"],
                "prompt_tokens": body["usage"]["prompt_tokens"],
                "completion_tokens": body["usage"]["completion_tokens"],
                "finish_reason": choice["finish_reason"],
                "text": choice["message"]["content"],
            }
        chunks, response_id = 0, None
        async for line in resp.content:
            if line.startswith(b"data: {"):
                response_id = response_id or json.loads(line[6:])["id"]
                chunks += 1
                if chunks >= abort_after:
                    break
        # Leaving the context closes the connection; the proxy and D abort.
        return {"id": response_id, "aborted_after_chunks": chunks}


async def run_round(
    scenario, bs, round_index, conversations, *, abort_after=0, sequential=False
):
    hits0, queries0 = prefix_counters()
    started = time.time()
    timeout = aiohttp.ClientTimeout(total=3600)
    own_hits = []
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as session:
        if sequential:
            results = []
            for messages in conversations:
                before, _ = prefix_counters()
                try:
                    results.append(await chat(session, messages))
                except Exception as exc:  # noqa: BLE001
                    results.append(exc)
                own_hits.append(int(prefix_counters()[0] - before))
                await asyncio.sleep(SEQ_SETTLE_S)
        else:
            results = await asyncio.gather(
                *(
                    chat(session, messages, abort_after=abort_after)
                    for messages in conversations
                ),
                return_exceptions=True,
            )
    elapsed = time.time() - started
    await asyncio.sleep(SETTLE_S)
    hits1, queries1 = prefix_counters()
    rows = []
    for index, result in enumerate(results):
        row = {"scenario": scenario, "bs": bs, "round": round_index, "index": index}
        if isinstance(result, BaseException):
            row["error"] = repr(result)
        else:
            row.update(result)
        if own_hits:
            row["producer_hit_tokens"] = own_hits[index]
        rows.append(row)
    summary = {
        "scenario": scenario,
        "bs": bs,
        "round": round_index,
        "summary": True,
        "producer_hit_tokens": int(hits1 - hits0),
        "producer_query_tokens": int(queries1 - queries0),
        "prompt_tokens": sum(row.get("prompt_tokens", 0) for row in rows),
        "errors": sum("error" in row for row in rows),
        "seconds": round(elapsed, 3),
    }
    print("UKV_CC", json.dumps(summary), flush=True)
    return rows + [summary]


def user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


async def scenario_rows(
    name: str, bs: int, tokens: int, suffix_tokens: int = 0
) -> list[dict]:
    template = "<text>\n{doc}\n</text>\n\n{question}"
    if name == "prefixseq":
        shared = documents(1, tokens, PREFIX_DOC_MIN)[0]
        suffixes = documents(bs, suffix_tokens)
        conversations = [
            user(
                template.format(
                    doc=f"{shared}\n</text>\n\n<text>\n{suffix}",
                    question=QUESTIONS[index % len(QUESTIONS)],
                )
            )
            for index, suffix in enumerate(suffixes)
        ]
        first = await run_round(name, bs, 1, conversations, sequential=True)
        return first + await run_round(name, bs, 2, conversations, sequential=True)
    if name in ("distinct", "abort"):
        docs = documents(bs, tokens)
        conversations = [
            user(template.format(doc=doc, question=QUESTIONS[0])) for doc in docs
        ]
        first = await run_round(
            name, bs, 1, conversations, abort_after=8 if name == "abort" else 0
        )
        return first + await run_round(name, bs, 2, conversations)
    if name == "shared":
        doc = documents(1, tokens)[0]
        conversations = [
            user(template.format(doc=doc, question=QUESTIONS[i % len(QUESTIONS)]))
            for i in range(bs)
        ]
        first = await run_round(name, bs, 1, conversations)
        return first + await run_round(name, bs, 2, conversations)
    if name == "multiturn":
        docs = documents(bs, tokens)
        conversations = [
            user(template.format(doc=doc, question=QUESTIONS[0])) for doc in docs
        ]
        first = await run_round(name, bs, 1, conversations)
        answers = {row["index"]: row.get("text") or "" for row in first[:-1]}
        follow_up = [
            messages
            + [
                {"role": "assistant", "content": answers[index]},
                {"role": "user", "content": QUESTIONS[2]},
            ]
            for index, messages in enumerate(conversations)
        ]
        return first + await run_round(name, bs, 2, follow_up)
    raise SystemExit(f"unknown scenario {name!r}")


async def main() -> None:
    with open(OUT, "w", encoding="utf-8") as fh:
        for spec in SCENARIOS:
            name, bs, tokens, *suffix = spec.split(":")
            rows = await scenario_rows(name, int(bs), int(tokens), *map(int, suffix))
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()


asyncio.run(main())
