# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""TTFT/TPOT benchmark driver for the P/D LongBench workload.

Fires N concurrent streaming chat requests through the P/D proxy and records
client-side TTFT (first content/reasoning chunk), mean chunk arrival intervals,
and TPOT estimated from the first/last chunk and the final usage token count.
These are client delivery timings, not GPU step timings or per-token timestamps.
Meanwhile polls the decode engine's /metrics for decode-side concurrency
(peak vllm:num_requests_running). Prints one JSON summary.

With --archive-rounds, use exact completion token IDs for two-round prefix
reuse and check P's local APC token counters. Seed pairs serially before the
concurrent second round; --archive-alignment must specify the shared KV boundary.

With --shared-prefix-overlap, compare identically staggered isolated-salt and
shared-salt request pairs, requiring observed decode overlap and exact token IDs.

Usage:
    bench_pd_ttft_tpot.py --proxy-url http://127.0.0.1:8192 \
        --decode-url http://127.0.0.1:8200 --num-requests 16 --max-tokens 128
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import time
import uuid
from pathlib import Path

import aiohttp

SAMPLE_IDS = (
    "66f41348821e116aacb30c89",
    "66f6bcf3bb02136c067c2703",
)

PROMPT_TEMPLATE = """Please read the following text and answer the question below.

<text>
$DOC$
</text>

What is the correct answer to this question: $Q$
Choices:
(A) $C_A$
(B) $C_B$
(C) $C_C$
(D) $C_D$

Format your response as follows: "The correct answer is (insert answer here)"."""


def _sample_ids(prompt_tokens: int, token_counts: dict[str, int]) -> tuple[str, ...]:
    """Pick two samples whose context can actually reach ``prompt_tokens``.

    The default pair is only ~11k tokens, so a 32k/64k target would silently
    serve a much shorter prompt. Keep the default pair whenever it is long
    enough (so every earlier measurement stays reproducible) and otherwise
    take the two shortest contexts above the target, which minimises how much
    of each document truncation throws away.
    """
    if prompt_tokens <= 0 or all(token_counts[i] >= prompt_tokens for i in SAMPLE_IDS):
        return SAMPLE_IDS
    longer = sorted((n, i) for i, n in token_counts.items() if n >= prompt_tokens)
    if len(longer) < len(SAMPLE_IDS):
        raise SystemExit(
            f"LongBench-v2 has only {len(longer)} contexts >= {prompt_tokens} "
            "tokens; lower --prompt-tokens."
        )
    return tuple(i for _, i in longer[: len(SAMPLE_IDS)])


def load_prompts(num_requests: int, prompt_tokens: int = 0) -> list[str]:
    hf_home = Path(os.environ.get("HF_HOME", "/dockerdata/.cache/huggingface"))
    dataset = json.loads(
        (hf_home / "datasets/THUDM/LongBench-v2/data.json").read_text()
    )
    by_id = {item["_id"]: item for item in dataset}
    # Every LongBench-v2 context is >=12k tokens, so a shorter prompt has to be
    # cut. Decode-side concurrency is min(arrival_rate * decode_duration,
    # kv_capacity / tokens_per_request); with 12k prompts the second term is ~13
    # requests, which hides everything a batch-size sweep is meant to show.
    # Truncation uses each sample's measured chars-per-token so the served
    # prompt lands within a few percent of the target (the exact count comes
    # back in the streamed usage block).
    token_counts = {}
    sample_ids = SAMPLE_IDS
    if ids_file := os.environ.get("BENCH_SAMPLE_IDS_FILE"):
        # Explicit documents, served whole: request i reads ids[i % len(ids)].
        if prompt_tokens > 0:
            raise SystemExit(
                "BENCH_SAMPLE_IDS_FILE serves whole documents; use --prompt-tokens 0."
            )
        sample_ids = tuple(json.loads(Path(ids_file).read_text()))
    elif prompt_tokens > 0:
        counts_path = Path(__file__).with_name("longbench_v2_prompt_tokens.json")
        token_counts = json.loads(counts_path.read_text())
        sample_ids = _sample_ids(prompt_tokens, token_counts)
    prompts = []
    for i in range(num_requests):
        item = by_id[sample_ids[i % len(sample_ids)]]
        context = item["context"]
        if prompt_tokens > 0:
            chars_per_token = len(context) / token_counts[item["_id"]]
            context = context[: int(prompt_tokens * chars_per_token)]
        prompts.append(
            PROMPT_TEMPLATE.replace("$DOC$", context.strip())
            .replace("$Q$", item["question"].strip())
            .replace("$C_A$", item["choice_A"].strip())
            .replace("$C_B$", item["choice_B"].strip())
            .replace("$C_C$", item["choice_C"].strip())
            .replace("$C_D$", item["choice_D"].strip())
        )
    return prompts


async def one_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    index: int,
    progress: dict | None = None,
    thinking: bool = False,
    cache_salt: str | None = None,
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 0,
        # Force the full generation length: the LongBench answer format stops
        # at EOS after ~8 tokens, which would leave decode concurrency near 1
        # and make TPOT meaningless.
        "ignore_eos": True,
        "stream": True,
        # Final usage supplies exact prompt and completion token counts;
        # a content chunk can contain more than one generated token.
        "stream_options": {"include_usage": True},
    }
    if cache_salt is not None:
        payload["cache_salt"] = cache_salt
    if thinking:
        # DeepSeek V4 chat template: thinking=True switches the encode to
        # thinking mode (reasoning preamble before the answer).
        payload["chat_template_kwargs"] = {"thinking": True}
    t0 = time.perf_counter()
    chunk_times: list[float] = []
    text_parts: list[str] = []
    prompt_len: int | None = None
    completion_tokens: int | None = None
    saw_done = False
    finish_reason = None
    try:
        async with session.post(f"{url}/v1/chat/completions", json=payload) as response:
            response.raise_for_status()
            async for raw in response.content:
                for line in raw.split(b"\n"):
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        saw_done = True
                        continue
                    chunk = json.loads(data)
                    if chunk.get("error"):
                        raise ValueError(f"Stream error: {chunk['error']}")
                    usage = chunk.get("usage")
                    if usage:
                        prompt_len = usage.get("prompt_tokens")
                        completion_tokens = usage.get("completion_tokens")
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    if choices[0].get("finish_reason") is not None:
                        finish_reason = choices[0]["finish_reason"]
                    delta = choices[0].get("delta") or {}
                    # Include reasoning chunks so profiling can start before
                    # the final answer. These are message counts, not tokens.
                    if delta.get("content") or delta.get("reasoning_content"):
                        chunk_times.append(time.perf_counter())
                        text_parts.append(delta.get("content") or "")
                        if progress is not None:
                            progress["counts"][index] = len(chunk_times)
    finally:
        if progress is not None:
            # Signal the profile controller that this request will advance
            # no further — without it, a request that ends early (fault
            # abort, stream drop, exception) parks the controller's wait
            # loops forever.
            progress["done"][index] = True
    t_end = time.perf_counter()
    n = len(chunk_times)
    error = None
    if type(completion_tokens) is not int or completion_tokens < 0:
        completion_tokens = None
        error = "Missing or invalid usage.completion_tokens"
    elif completion_tokens != max_tokens:
        error = (
            f"Output length mismatch: generated {completion_tokens}, "
            f"requested {max_tokens}"
        )
    elif not saw_done or finish_reason != "length":
        error = "Stream ended without DONE and length finish reason"
    elif not n:
        error = "No content or reasoning chunks received"
    return {
        "index": index,
        "ttft_s": (chunk_times[0] - t0) if n else None,
        "total_s": t_end - t0,
        "completion_tokens": completion_tokens,
        "max_tokens": max_tokens,
        "stream_chunks": n,
        "prompt_tokens": prompt_len,
        "finish_reason": finish_reason,
        "tpot_s": (chunk_times[-1] - chunk_times[0]) / (completion_tokens - 1)
        if n > 1 and completion_tokens is not None and completion_tokens > 1
        else None,
        "stream_chunk_interval_s": (chunk_times[-1] - chunk_times[0]) / (n - 1)
        if n > 1
        else None,
        "error": error,
        "text": "".join(text_parts),
    }


async def one_request_guarded(*args, **kwargs) -> dict | Exception:
    try:
        return await one_request(*args, **kwargs)
    except Exception as exc:  # keep the run's partial data on engine faults
        return exc


async def profile_controller(
    session: aiohttp.ClientSession,
    decode_profile_url: str,
    steps: int,
    progress: dict,
    num_requests: int,
) -> None:
    """Trigger profiling after every live request has begun streaming.

    Progress counts content/reasoning chunks for chat requests, exact token
    IDs for archive requests. Neither measures GPU steps. The worker-side
    wait/warmup/active schedule bounds recording; this controller brackets
    it using ``steps`` additional progress units on the slowest request.
    """
    counts = progress["counts"]
    done = progress["done"]
    try:
        while any(c == 0 and not d for c, d in zip(counts, done)):
            await asyncio.sleep(0.005)
        async with session.post(f"{decode_profile_url}/start_profile"):
            pass
        progress["profile_started"] = time.perf_counter()
        start_counts = list(counts)
        while min(counts[i] - start_counts[i] for i in range(num_requests)) < steps:
            if all(done):
                break  # every request ended; keep whatever was recorded
            if all(c >= progress["max_tokens"] or d for c, d in zip(counts, done)):
                break  # generation finished early; keep whatever was recorded
            await asyncio.sleep(0.005)
        async with session.post(f"{decode_profile_url}/stop_profile"):
            pass
        progress["profile_stopped"] = time.perf_counter()
    except Exception as exc:
        print(f"profile controller failed: {exc!r}")


async def scrape_metrics(
    session: aiohttp.ClientSession, url: str
) -> tuple[int, int, float, int]:
    """Return (running, waiting, kv_usage, preemptions); -1 when unavailable."""
    running = waiting = preemptions = -1
    kv_usage = -1.0
    try:
        async with session.get(f"{url}/metrics") as response:
            text = await response.text()
    except Exception:
        return running, waiting, kv_usage, preemptions
    for line in text.splitlines():
        name = line.partition("{")[0].partition(" ")[0]
        if name == "vllm:num_requests_running":
            running = int(float(line.rsplit(" ", 1)[1]))
        elif name == "vllm:num_requests_waiting":
            waiting = int(float(line.rsplit(" ", 1)[1]))
        elif name == "vllm:kv_cache_usage_perc":
            kv_usage = float(line.rsplit(" ", 1)[1])
        elif name == "vllm:num_preemptions_total":
            preemptions = int(float(line.rsplit(" ", 1)[1]))
    return running, waiting, kv_usage, preemptions


async def poll_metrics(
    session: aiohttp.ClientSession,
    decode_url: str,
    stop: asyncio.Event,
    samples: list[tuple[float, int, int, float, int]],
    prefill_url: str | None = None,
    prefill_samples: list[tuple[float, int, int, float, int]] | None = None,
) -> None:
    """Sample (timestamp, running, waiting, kv_usage, preemptions) per engine.

    Both engines are scraped in the same iteration, and concurrently, so a
    capacity reading can say which side is full. That matters here: in unified
    KV the prefill engine keeps a request's CSA pages for the whole decode, so
    its pool can saturate while the decode pool is still half empty. Sampling
    decode alone reports "no wall" in exactly that case (observed 2026-09-06:
    prefill 99.7% with 189 queued, decode 38%).
    """
    while not stop.is_set():
        now = time.perf_counter()
        if prefill_url and prefill_samples is not None:
            decode, prefill = await asyncio.gather(
                scrape_metrics(session, decode_url),
                scrape_metrics(session, prefill_url),
            )
            prefill_samples.append((now, *prefill))
        else:
            decode = await scrape_metrics(session, decode_url)
        samples.append((now, *decode))
        await asyncio.sleep(0.05)


def _concurrency(samples: list[tuple[float, int, int, float, int]]) -> dict | None:
    """Summarise one engine's /metrics series."""
    if not samples:
        return None
    running_series = [s[1] for s in samples if s[1] >= 0]
    preemption_series = [s[4] for s in samples if s[4] >= 0]
    # In-flight at the moment the pool first reads full: this is the capacity
    # wall, and it belongs to whichever engine reports it.
    saturated_at = next(
        (s[1] for s in samples if s[3] >= 0.99 and s[1] >= 0),
        None,
    )
    return {
        "peak_running": max((s[1] for s in samples), default=-1),
        "peak_waiting": max((s[2] for s in samples), default=-1),
        "mean_running": round(sum(running_series) / len(running_series), 2)
        if running_series
        else None,
        "peak_kv_usage": round(max((s[3] for s in samples), default=-1.0), 4),
        "preemptions": (
            preemption_series[-1] - preemption_series[0] if preemption_series else -1
        ),
        "running_at_kv_99pct": saturated_at,
    }


def _percentile(values: list[float], pct: float) -> float:
    if pct == 50:
        return statistics.median(values)
    ordered = sorted(values)
    rank = min(len(ordered) - 1, int(len(ordered) * pct / 100))
    return ordered[rank]


def _aligned_output_tokens(prompt_tokens: int, minimum: int, alignment: int) -> int:
    # The last sampled token has not been forwarded, so it has no KV yet.
    target = max(prompt_tokens + 1, prompt_tokens + minimum - 1)
    computed = ((target + alignment - 1) // alignment) * alignment
    return computed - prompt_tokens + 1


def _token_ids(value: object) -> list[int]:
    if not isinstance(value, list) or any(type(t) is not int or t < 0 for t in value):
        raise ValueError("Missing or invalid token IDs")
    return value


async def tokenize_prompt(
    session: aiohttp.ClientSession,
    prefill_url: str,
    model: str,
    prompt: str,
    *,
    add_special_tokens: bool = True,
    chat: bool = False,
) -> list[int]:
    payload = {
        "model": model,
        "prompt": prompt,
        "add_special_tokens": add_special_tokens,
    }
    if chat:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "add_generation_prompt": True,
            "add_special_tokens": False,
            "chat_template_kwargs": {"thinking": False},
        }
    async with session.post(f"{prefill_url}/tokenize", json=payload) as response:
        response.raise_for_status()
        data = await response.json()
    tokens = _token_ids(data.get("tokens"))
    if not tokens or data.get("count") != len(tokens):
        raise ValueError("Tokenizer returned an empty prompt or inconsistent count")
    return tokens


async def token_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt_ids: list[int],
    max_tokens: int,
    index: int,
    cache_salt: str,
    progress: dict | None = None,
    timeout_s: float | None = None,
) -> dict:
    """Keep exact IDs, including partial outputs when a request fails."""
    result = {
        "index": index,
        "cache_salt": cache_salt,
        "max_tokens": max_tokens,
        "prompt_tokens": len(prompt_ids),
        "prompt_token_ids": list(prompt_ids),
        "response_prompt_token_ids": None,
        "request_id": None,
        "token_ids": [],
        "stream_chunks": [],
        "text": "",
        "error": None,
    }
    payload = {
        "model": model,
        "prompt": prompt_ids,
        "add_special_tokens": False,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
        "cache_salt": cache_salt,
    }
    request_options: dict = {
        # The first SSE line includes all prompt IDs, including long contexts.
        "read_bufsize": max(2**16, 16 * (len(prompt_ids) + max_tokens)),
    }
    if timeout_s is not None:
        request_options["timeout"] = aiohttp.ClientTimeout(total=timeout_s)
    t0 = time.perf_counter()
    result["started_at_s"] = t0
    result["started_at_wall_s"] = time.time()
    usage = None
    finished = False
    saw_done = False
    try:
        async with session.post(
            f"{url}/v1/completions", json=payload, **request_options
        ) as response:
            response.raise_for_status()
            # readline buffers fragmented TCP chunks until a complete SSE line.
            while raw := await response.content.readline():
                if not raw.startswith(b"data:"):
                    continue
                if not raw.endswith(b"\n"):
                    raise ValueError("Truncated SSE line")
                data = raw[5:].strip()
                if data == b"[DONE]":
                    saw_done = True
                    break
                arrived = time.perf_counter() - t0
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise ValueError(f"Stream error: {chunk['error']}")
                request_id = chunk.get("id")
                if not request_id or result["request_id"] not in (None, request_id):
                    raise ValueError("Missing or inconsistent response request ID")
                result["request_id"] = request_id
                if chunk.get("usage") is not None:
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                if len(choices) != 1 or choices[0].get("index") != 0:
                    raise ValueError("Expected exactly one completion choice")
                choice = choices[0]
                if choice.get("prompt_token_ids") is not None:
                    result["response_prompt_token_ids"] = _token_ids(
                        choice["prompt_token_ids"]
                    )
                    if result["response_prompt_token_ids"] != prompt_ids:
                        raise ValueError("Response prompt token IDs differ from input")
                ids = _token_ids(choice.get("token_ids"))
                if ids:
                    result["token_ids"].extend(ids)
                    result["stream_chunks"].append(
                        {"elapsed_s": arrived, "tokens": len(ids)}
                    )
                    if progress is not None:
                        progress["counts"][index] = len(result["token_ids"])
                        if "updated" in progress:
                            progress["updated"].set()
                result["text"] += choice.get("text") or ""
                finished |= choice.get("finish_reason") == "length"
        if not saw_done or not finished:
            raise ValueError("Stream ended without DONE and length finish reason")
        if result["response_prompt_token_ids"] != prompt_ids:
            raise ValueError("Missing response prompt token IDs")
        if len(result["token_ids"]) != max_tokens:
            raise ValueError("Actual output token count differs from max_tokens")
        if (
            not usage
            or usage.get("prompt_tokens") != len(prompt_ids)
            or usage.get("completion_tokens") != len(result["token_ids"])
        ):
            raise ValueError("Missing or inconsistent final usage token counts")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if progress is not None:
            progress["done"][index] = True
            if "updated" in progress:
                progress["updated"].set()
    chunks = result["stream_chunks"]
    n = len(result["token_ids"])
    first_count = chunks[0]["tokens"] if chunks else 0
    result.update(
        tokens=n,
        total_s=time.perf_counter() - t0,
        ttft_s=chunks[0]["elapsed_s"] if chunks else None,
        first_chunk_tokens=first_count,
        tpot_s=(chunks[-1]["elapsed_s"] - chunks[0]["elapsed_s"]) / (n - first_count)
        if n > first_count
        else None,
    )
    return result


async def scrape_prefix_metrics(session: aiohttp.ClientSession, url: str) -> dict:
    """Read P's local APC token counters, never D's external-cache usage."""
    names = {
        f"vllm:prefix_cache_{kind}_{suffix}"
        for kind in ("hits", "queries")
        for suffix in ("total", "created")
    }
    series = {}
    try:
        async with session.get(
            f"{url}/metrics", timeout=aiohttp.ClientTimeout(total=10)
        ) as response:
            response.raise_for_status()
            text = await response.text()
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            key, value = line.rsplit(" ", 1)
            if key.split("{", 1)[0] not in names:
                continue
            number = float(value)
            if not math.isfinite(number) or number < 0 or key in series:
                raise ValueError("Invalid or duplicate prefix cache counter")
            if "_total" in key.split("{", 1)[0] and not number.is_integer():
                raise ValueError("Non-integer prefix cache token counter")
            series[key] = number
        totals = {}
        for kind in ("hits", "queries"):
            values = [
                v
                for k, v in series.items()
                if k.split("{", 1)[0] == f"vllm:prefix_cache_{kind}_total"
            ]
            if not values:
                raise ValueError(f"Missing P prefix cache {kind} token counter")
            totals[kind] = int(sum(values))
        return {**totals, "series": series, "error": None}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def generated_hit_evidence(
    before: dict,
    after: dict,
    original_prompt_tokens: int,
    round2_prompt_tokens: int,
    num_requests: int,
) -> dict:
    error = before.get("error") or after.get("error")
    hits = queries = None
    if not error:
        left, right = before["series"], after["series"]
        if left.keys() != right.keys():
            error = "P prefix cache counter series changed"
        elif any(
            right[k] < v or ("_created" in k.split("{", 1)[0] and right[k] != v)
            for k, v in left.items()
        ):
            error = "P prefix cache counters reset or restarted"
        else:
            hits = after["hits"] - before["hits"]
            queries = after["queries"] - before["queries"]
            if queries != round2_prompt_tokens:
                error = "P query delta differs from round2 prompts; traffic or lag"
            elif not 0 <= hits <= queries:
                error = "P prefix cache hit delta is inconsistent with queries"
    valid = error is None
    return {
        "source": "prefill_local_APC_metrics",
        "unit": "tokens",
        "scope": "single_pair" if num_requests == 1 else "aggregate_only",
        "assumption": "No unrelated requests on P during the measurement window",
        "before": before,
        "after": after,
        "hits_delta": hits,
        "queries_delta": queries,
        "original_prompt_tokens": original_prompt_tokens,
        "round2_prompt_tokens": round2_prompt_tokens,
        "generated_hit_tokens_lower_bound": max(0, hits - original_prompt_tokens)
        if valid
        else None,
        "generated_prefix_hit": valid and hits > original_prompt_tokens,
        "error": error,
    }


def _archive_log_window(
    path: str | None, offset: int | None
) -> tuple[int | None, dict]:
    if path is None:
        return None, {"lines": [], "error": None}
    try:
        with Path(path).open("rb") as log:
            end = log.seek(0, 2)
            if offset is None:
                return end, {"lines": [], "error": None}
            if end < offset:
                raise ValueError("Prefill log was truncated during measurement")
            log.seek(offset)
            lines = [
                line
                for line in log.read(end - offset).decode(errors="replace").splitlines()
                if "UKV archive " in line
            ]
            return end, {"lines": lines, "error": None}
    except Exception as exc:
        return offset, {"lines": [], "error": str(exc)}


def load_archive_replay(path: str, num_requests: int) -> tuple[list, list]:
    data = json.loads(Path(path).read_text())
    if data.get("mode") != "archive_rounds" or data.get("num_requests") != num_requests:
        raise ValueError("Replay must contain the same number of archive pairs")
    first, second = (round_["per_request"] for round_ in data["rounds"])
    if len(first) != num_requests or len(second) != num_requests:
        raise ValueError("Replay has missing requests")
    for i, (seed, followup) in enumerate(zip(first, second, strict=True)):
        if (
            seed.get("error")
            or followup.get("error")
            or (seed["index"] != i or followup["index"] != i)
        ):
            raise ValueError("Replay contains failed or out-of-order requests")
        prefix = _token_ids(seed["prompt_token_ids"]) + _token_ids(seed["token_ids"])
        if _token_ids(followup["prompt_token_ids"])[: len(prefix)] != prefix:
            raise ValueError("Replay does not preserve the seed token prefix")
    return first, second


async def archive_rounds(
    session: aiohttp.ClientSession, args: argparse.Namespace, prompts: list[str]
) -> dict:
    replay_file = getattr(args, "archive_replay_file", None)
    replay = (
        load_archive_replay(replay_file, args.num_requests) if replay_file else None
    )
    seed_min_tokens = getattr(args, "archive_seed_min_tokens", None) or args.max_tokens
    continuation = await tokenize_prompt(
        session,
        args.prefill_url,
        args.model,
        "\nContinue the answer.",
        add_special_tokens=False,
    )
    warmup_ids = await tokenize_prompt(
        session, args.prefill_url, args.model, "Warmup only. Count from one to eight."
    )
    warmup = await token_request(
        session, args.proxy_url, args.model, warmup_ids, 8, -1, uuid.uuid4().hex
    )
    if warmup["error"]:
        return {
            "label": args.label,
            "mode": "archive_rounds",
            "passed": False,
            "num_requests": args.num_requests,
            "error": "Warmup failed",
            "warmup": warmup,
        }
    # This is only a bounded scheduling cushion, NOT archive-ready evidence.
    await asyncio.sleep(args.archive_settle_seconds)
    offset, _ = _archive_log_window(args.archive_prefill_log, None)
    logs = []
    rounds = [[], []]
    windows = []
    stop = asyncio.Event()
    samples = []
    prefill_samples = []
    poller = asyncio.create_task(
        poll_metrics(
            session, args.decode_url, stop, samples, args.prefill_url, prefill_samples
        )
    )
    profiler_task = None
    t0 = time.perf_counter()
    try:
        for i, prompt in enumerate(prompts):
            salt = uuid.uuid4().hex
            try:
                ids = await tokenize_prompt(
                    session, args.prefill_url, args.model, prompt
                )
                if replay and ids != replay[0][i]["prompt_token_ids"]:
                    raise ValueError("Seed prompt differs from replay reference")
                count = _aligned_output_tokens(
                    len(ids), seed_min_tokens, args.archive_alignment
                )
                if replay and count != len(replay[0][i]["token_ids"]):
                    raise ValueError("Seed output length differs from replay reference")
                first = await token_request(
                    session, args.proxy_url, args.model, ids, count, i, salt
                )
                first["computed_tokens"] = len(ids) + first["tokens"] - 1
                if not first["error"] and (
                    first["computed_tokens"] % args.archive_alignment
                    or first["computed_tokens"] <= len(ids)
                ):
                    first["error"] = "Actual computed KV length is not archive-aligned"
            except Exception as exc:
                first = {
                    "index": i,
                    "cache_salt": salt,
                    "tokens": 0,
                    "token_ids": [],
                    "prompt_token_ids": [],
                    "error": str(exc),
                }
            rounds[0].append(first)
            await asyncio.sleep(args.archive_settle_seconds)
            offset, entry = _archive_log_window(args.archive_prefill_log, offset)
            logs.append({"round": 1, "index": i, **entry})
        windows.append((t0, time.perf_counter()))
        before = await scrape_prefix_metrics(session, args.prefill_url)
        progress = {
            "counts": [0] * args.num_requests,
            "done": [bool(r["error"]) for r in rounds[0]],
            "max_tokens": args.max_tokens,
        }
        if args.profile_steps > 0 and args.decode_profile_url:
            profiler_task = asyncio.create_task(
                profile_controller(
                    session,
                    args.decode_profile_url,
                    args.profile_steps,
                    progress,
                    args.num_requests,
                )
            )
        t2 = time.perf_counter()
        active = [r for r in rounds[0] if not r["error"]]
        replies = await asyncio.gather(
            *(
                token_request(
                    session,
                    args.proxy_url,
                    args.model,
                    replay[1][r["index"]]["prompt_token_ids"]
                    if replay
                    else r["prompt_token_ids"] + r["token_ids"] + continuation,
                    args.max_tokens,
                    r["index"],
                    r["cache_salt"],
                    progress,
                )
                for r in active
            )
        )
        windows.append((t2, time.perf_counter()))
        by_index = {r["index"]: r for r in replies}
        for first in rounds[0]:
            second = by_index.get(first["index"])
            if second is None:
                second = {
                    "index": first["index"],
                    "tokens": 0,
                    "token_ids": [],
                    "prompt_token_ids": [],
                    "error": "Skipped: round1 failed",
                }
            else:
                prefix = first["prompt_token_ids"] + first["token_ids"]
                if replay:
                    second["seed_output_matches_reference"] = (
                        first["token_ids"] == replay[0][first["index"]]["token_ids"]
                    )
                    prefix = replay[1][first["index"]]["prompt_token_ids"]
                second["prefix_exact"] = (
                    second["prompt_token_ids"][: len(prefix)] == prefix
                )
                if not second["prefix_exact"]:
                    second["error"] = "Round2 prefix differs from expected token IDs"
            rounds[1].append(second)
        after = await scrape_prefix_metrics(session, args.prefill_url)
        offset, entry = _archive_log_window(args.archive_prefill_log, offset)
        logs.append({"round": 2, **entry})
    finally:
        stop.set()
        await poller
        if profiler_task is not None:
            await profiler_task
    evidence = generated_hit_evidence(
        before,
        after,
        sum(len(r["prompt_token_ids"]) for r in rounds[0]),
        sum(len(r["prompt_token_ids"]) for r in rounds[1]),
        args.num_requests,
    )
    summaries = []
    for i, (results, (start, end)) in enumerate(zip(rounds, windows), 1):
        ok = [r for r in results if not r["error"]]
        times = {}
        for metric in ("ttft_s", "tpot_s"):
            values = [r[metric] for r in ok if r[metric] is not None]
            times[metric] = (
                {
                    "mean": statistics.mean(values),
                    "p50": statistics.median(values),
                    "p90": _percentile(values, 90),
                    "max": max(values),
                }
                if values
                else None
            )
        summaries.append(
            {
                "round": i,
                "num_requests": args.num_requests,
                "completed_requests": len(ok),
                "failed_requests": len(results) - len(ok),
                "zero_token_requests": sum(r["tokens"] == 0 for r in results),
                "generated_tokens": sum(r["tokens"] for r in results),
                "wall_s": end - start,
                **times,
                "decode_concurrency": _concurrency(
                    [s for s in samples if start <= s[0] <= end]
                ),
                "prefill_concurrency": _concurrency(
                    [s for s in prefill_samples if start <= s[0] <= end]
                ),
                "per_request": results,
            }
        )
    successful = all(not r["error"] for results in rounds for r in results)
    return {
        "label": args.label,
        "mode": "archive_rounds",
        "num_requests": args.num_requests,
        "max_tokens": args.max_tokens,
        "archive_alignment": args.archive_alignment,
        "archive_settle_seconds": args.archive_settle_seconds,
        "settle_is_readiness_evidence": False,
        "timing_basis": (
            "stream-chunk-based boundary estimation; not per-token timestamps"
        ),
        "warmup": {
            "excluded": True,
            "tokens": warmup["tokens"],
            "request_id": warmup["request_id"],
            "total_s": warmup["total_s"],
        },
        "seed_schedule": "serial round1 with settle per pair; concurrent round2",
        "round2_input_reference": replay_file,
        "archive_seed_min_tokens": seed_min_tokens,
        "prefill_cache_evidence": evidence,
        "prefill_archive_log": {
            "scope": "global_unattributed_diagnostics",
            "windows": logs,
        },
        "require_generated_hit": args.require_generated_hit,
        "passed": successful
        and (not args.require_generated_hit or evidence["generated_prefix_hit"]),
        "rounds": summaries,
    }


def _overlap_evidence(first: dict, second: dict, shared_salt: bool) -> dict:
    intervals = []
    for result in (first, second):
        chunks = result.get("stream_chunks", [])
        intervals.append(
            [
                result["started_at_s"] + chunks[0]["elapsed_s"],
                result["started_at_s"] + chunks[-1]["elapsed_s"],
            ]
            if chunks
            else None
        )
    a, b = intervals
    b_started = second.get("started_at_s")
    start_between = bool(a and b_started is not None and a[0] < b_started < a[1])
    overlap = max(0.0, min(a[1], b[1]) - max(a[0], b[0])) if a and b else None
    same_input = first["prompt_token_ids"] == second["prompt_token_ids"]
    salt_relation = (first["cache_salt"] == second["cache_salt"]) == shared_salt
    return {
        "first_last_token_at_s": {"A": a, "B": b},
        "b_started_at_s": b_started,
        "a_first_before_b_start_before_a_last": start_between,
        "decode_overlap_s": overlap,
        "positive_decode_overlap": overlap is not None and overlap > 0,
        "same_prompt_token_ids": same_input,
        "expected_shared_salt": shared_salt,
        "salt_relation_valid": salt_relation,
        "actual_output_tokens": {"A": first["tokens"], "B": second["tokens"]},
        "full_output_lengths": all(
            r["tokens"] == r["max_tokens"] for r in (first, second)
        ),
    }


async def _shared_prefix_overlap_case(
    session: aiohttp.ClientSession,
    args: argparse.Namespace,
    prompt_ids: list[int],
    *,
    shared_salt: bool,
) -> dict:
    salt_a = uuid.uuid4().hex
    salt_b = salt_a if shared_salt else uuid.uuid4().hex
    before = await scrape_prefix_metrics(session, args.prefill_url)
    stop = asyncio.Event()
    samples = []
    poller = asyncio.create_task(poll_metrics(session, args.decode_url, stop, samples))
    progress = {"counts": [0, 0], "done": [False, False], "updated": asyncio.Event()}
    first_task = asyncio.create_task(
        token_request(
            session,
            args.proxy_url,
            args.model,
            prompt_ids,
            args.max_tokens,
            0,
            salt_a,
            progress,
            timeout_s=args.overlap_timeout_seconds,
        )
    )
    second = {
        "index": 1,
        "cache_salt": salt_b,
        "max_tokens": args.max_tokens,
        "prompt_token_ids": list(prompt_ids),
        "token_ids": [],
        "tokens": 0,
        "error": "Skipped: A did not reach the trigger while active",
    }
    trigger = None
    error = None
    try:
        deadline = time.perf_counter() + args.overlap_timeout_seconds
        while (
            progress["counts"][0] < args.overlap_after_tokens
            and not progress["done"][0]
            and not first_task.done()
        ):
            progress["updated"].clear()
            await asyncio.wait_for(
                progress["updated"].wait(), deadline - time.perf_counter()
            )
        if progress["done"][0] or first_task.done():
            error = "A ended before B could be submitted while A was active"
        else:
            trigger = {
                "a_output_tokens": progress["counts"][0],
                "a_done": progress["done"][0],
                "observed_at_s": time.perf_counter(),
            }
            # Enter B directly: do not yield between checking A and submitting B.
            second = await token_request(
                session,
                args.proxy_url,
                args.model,
                prompt_ids,
                args.max_tokens,
                1,
                salt_b,
                progress,
                timeout_s=args.overlap_timeout_seconds,
            )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if trigger is not None:
            second["error"] = error
    finally:
        # A's HTTP timeout is bounded; do not cancel normal inference when B fails.
        try:
            (first,) = await asyncio.gather(first_task, return_exceptions=True)
        finally:
            stop.set()
            await poller
    if isinstance(first, BaseException):
        first = {
            "index": 0,
            "cache_salt": salt_a,
            "max_tokens": args.max_tokens,
            "prompt_token_ids": list(prompt_ids),
            "token_ids": [],
            "tokens": 0,
            "error": f"{type(first).__name__}: {first}",
        }
    first["role"], second["role"] = ("A", "B") if shared_salt else ("A0", "B0")
    after = await scrape_prefix_metrics(session, args.prefill_url)
    proof = _overlap_evidence(first, second, shared_salt)
    intervals = proof["first_last_token_at_s"]
    concurrent_samples = []
    if proof["positive_decode_overlap"]:
        start = max(intervals["A"][0], intervals["B"][0])
        end = min(intervals["A"][1], intervals["B"][1])
        concurrent_samples = [s for s in samples if start < s[0] < end and s[1] >= 2]
    proof["decode_running_ge_2_in_overlap"] = bool(concurrent_samples)
    proof["decode_concurrent_samples_in_overlap"] = len(concurrent_samples)
    passed = (
        error is None
        and not first["error"]
        and not second["error"]
        and trigger is not None
        and proof["a_first_before_b_start_before_a_last"]
        and proof["positive_decode_overlap"]
        and proof["decode_running_ge_2_in_overlap"]
        and proof["same_prompt_token_ids"]
        and proof["salt_relation_valid"]
        and proof["full_output_lengths"]
    )
    return {
        "case": "shared_salt" if shared_salt else "isolated_salts",
        "passed": passed,
        "error": error,
        "b_submission_trigger": trigger,
        "proof": proof,
        "decode_concurrency": _concurrency(samples),
        "metrics_samples": {
            "columns": ["timestamp_s", "running", "waiting", "kv_usage", "preemptions"],
            "decode": samples,
        },
        "prefill_prefix_metrics": {
            "scope": "whole_case_diagnostics_not_per_request_hit_proof",
            "before": before,
            "after": after,
        },
        "per_request": [first, second],
    }


async def shared_prefix_overlap(
    session: aiohttp.ClientSession, args: argparse.Namespace, prompts: list[str]
) -> dict:
    prompt_ids = await tokenize_prompt(
        session, args.prefill_url, args.model, prompts[0], chat=True
    )
    cases = []
    for shared_salt in (False, True):
        cases.append(
            await _shared_prefix_overlap_case(
                session, args, prompt_ids, shared_salt=shared_salt
            )
        )
    comparisons = []
    for reference, actual in zip(
        cases[0]["per_request"], cases[1]["per_request"], strict=True
    ):
        left, right = reference["token_ids"], actual["token_ids"]
        difference = next(
            (i for i, (a, b) in enumerate(zip(left, right)) if a != b),
            min(len(left), len(right)) if len(left) != len(right) else None,
        )
        comparisons.append(
            {
                "reference_role": reference["role"],
                "shared_role": actual["role"],
                "same_prompt_token_ids": (
                    reference["prompt_token_ids"] == actual["prompt_token_ids"]
                ),
                "token_ids_equal": left == right,
                "reference_output_tokens": len(left),
                "shared_output_tokens": len(right),
                "first_divergence": {
                    "index": difference,
                    "reference_token": left[difference]
                    if difference < len(left)
                    else None,
                    "shared_token": right[difference]
                    if difference < len(right)
                    else None,
                }
                if difference is not None
                else None,
            }
        )
    fresh_salts = (
        len({r["cache_salt"] for case in cases for r in case["per_request"]}) == 3
    )
    return {
        "label": args.label,
        "mode": "shared_prefix_overlap",
        "prompt_format": "model_chat_template_non_thinking",
        "num_requests": args.num_requests,
        "max_tokens": args.max_tokens,
        "overlap_after_tokens": args.overlap_after_tokens,
        "overlap_timeout_seconds": args.overlap_timeout_seconds,
        "schedule": "isolated A0/B0, then shared A/B; B starts at A token threshold",
        "timing_basis": (
            "client stream-chunk arrival intervals, not GPU execution timestamps; "
            "wall_s = started_at_wall_s + perf_s - started_at_s"
        ),
        "exact_match_is_experimental_criterion": True,
        "decode_metrics_assumption": "No unrelated requests on the decode engine",
        "writeback_coverage": (
            "Not checked; correlate successful GPU commits externally"
        ),
        "fresh_case_salts": fresh_salts,
        "passed": fresh_salts
        and all(case["passed"] for case in cases)
        and all(
            c["same_prompt_token_ids"] and c["token_ids_equal"] for c in comparisons
        ),
        "role_comparisons": comparisons,
        "cases": cases,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--proxy-url",
        default=os.environ.get("UNIFIED_KV_PD_PROXY_URL", "http://127.0.0.1:8192"),
    )
    parser.add_argument(
        "--decode-url",
        default=os.environ.get("UNIFIED_KV_PD_DECODE_URL", "http://127.0.0.1:8200"),
    )
    parser.add_argument(
        "--prefill-url",
        default=os.environ.get("UNIFIED_KV_PD_PREFILL_URL"),
        help=(
            "Sample the prefill engine's /metrics alongside the decode one "
            "(e.g. http://127.0.0.1:8100). Required to attribute a capacity "
            "wall: the prefill pool can saturate first under unified KV."
        ),
    )
    parser.add_argument("--model", default=os.environ.get("UNIFIED_KV_PD_MODEL", ""))
    parser.add_argument("--num-requests", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--label", default="run")
    parser.add_argument(
        "--unique-prefixes",
        action="store_true",
        help="Use a separate cache salt for every single-round request.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Write full per-request text/token records here for cross-run diffing.",
    )
    parser.add_argument(
        "--profile-steps",
        type=int,
        default=0,
        help="Trigger profiling after every live request begins streaming; stop "
        "after this many further chunks on the slowest chat request (exact token "
        "IDs in archive mode). Not GPU steps: configure a bounded worker-side "
        "wait/warmup/active schedule. Requires --decode-profile-url.",
    )
    parser.add_argument(
        "--decode-profile-url",
        default=None,
        help="Base URL of the decode engine for /start_profile & /stop_profile.",
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=0,
        help="Truncate each LongBench context so the served prompt is about "
        "this many tokens (0 keeps the full ~12k-token context).",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable DeepSeek V4 thinking mode via chat_template_kwargs.",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--archive-rounds",
        action="store_true",
        help="Seed serial token-exact round1 pairs, then run concurrent continuations.",
    )
    modes.add_argument(
        "--shared-prefix-overlap",
        action="store_true",
        help="Compare staggered isolated/shared-salt pairs with exact token outputs.",
    )
    parser.add_argument(
        "--overlap-after-tokens",
        type=int,
        default=32,
        help="Submit B only after active A has streamed this many output token IDs.",
    )
    parser.add_argument(
        "--overlap-timeout-seconds",
        type=float,
        default=3600,
        help="Finite per-request and trigger-wait timeout for shared-prefix overlap.",
    )
    parser.add_argument(
        "--archive-alignment",
        type=int,
        help="Required with --archive-rounds: common computed-KV token alignment.",
    )
    parser.add_argument(
        "--archive-settle-seconds",
        type=float,
        default=3.5,
        help="Finite delay after each seed (not proof of archive readiness).",
    )
    parser.add_argument(
        "--archive-seed-min-tokens",
        type=int,
        help="Round1 minimum generation before alignment; defaults to --max-tokens.",
    )
    parser.add_argument(
        "--archive-replay-file",
        help="Replay exact round2 prompt IDs from a previous archive result for A/B.",
    )
    parser.add_argument(
        "--archive-prefill-log",
        help="Optional local P log; capture global archive diagnostics, not proof.",
    )
    parser.add_argument(
        "--require-generated-hit",
        action="store_true",
        help="Fail unless P local APC hits exceed original prompt tokens; "
        "N>1 is aggregate.",
    )
    args = parser.parse_args()
    if args.num_requests < 1 or args.max_tokens < 1:
        parser.error("--num-requests and --max-tokens must be positive")
    if args.shared_prefix_overlap:
        if args.num_requests != 2 or not args.prefill_url:
            parser.error(
                "--shared-prefix-overlap requires --num-requests 2 and --prefill-url"
            )
        if not 0 < args.overlap_after_tokens < args.max_tokens:
            parser.error("--overlap-after-tokens must be positive and < --max-tokens")
        if (
            not math.isfinite(args.overlap_timeout_seconds)
            or args.overlap_timeout_seconds <= 0
        ):
            parser.error("--overlap-timeout-seconds must be finite and positive")
        if args.thinking or args.unique_prefixes or args.profile_steps:
            parser.error(
                "--shared-prefix-overlap cannot use --thinking, "
                "--unique-prefixes or --profile-steps"
            )
    if args.require_generated_hit and not args.archive_rounds:
        parser.error("--require-generated-hit requires --archive-rounds")
    if args.archive_replay_file and not args.archive_rounds:
        parser.error("--archive-replay-file requires --archive-rounds")
    if args.archive_seed_min_tokens is not None and (
        not args.archive_rounds or args.archive_seed_min_tokens <= 0
    ):
        parser.error(
            "--archive-seed-min-tokens requires archive mode and a positive value"
        )
    if args.archive_rounds:
        if (
            not args.prefill_url
            or not args.archive_alignment
            or args.archive_alignment < 1
        ):
            parser.error(
                "--archive-rounds requires --prefill-url and "
                "positive --archive-alignment"
            )
        if (
            not math.isfinite(args.archive_settle_seconds)
            or args.archive_settle_seconds < 0
        ):
            parser.error("--archive-settle-seconds must be finite and nonnegative")
        if args.thinking:
            parser.error("--thinking is a chat-template option, not a raw token option")

    prompts = load_prompts(args.num_requests, args.prompt_tokens)
    stop = asyncio.Event()
    samples: list[tuple[float, int, int, float, int]] = []
    prefill_samples: list[tuple[float, int, int, float, int]] = []
    progress = {
        "counts": [0] * args.num_requests,
        "done": [False] * args.num_requests,
        "max_tokens": args.max_tokens,
    }
    timeout = aiohttp.ClientTimeout(total=3600)
    # aiohttp's default connector caps the session at 100 simultaneous
    # connections, which silently becomes the in-flight ceiling: a capacity
    # sweep then measures the client rather than the engine. Observed
    # 2026-09-05, where peak_running pinned at exactly 100 for two different
    # generation lengths while kv_cache_usage_perc stayed near 79%. One extra
    # connection is reserved for the /metrics poller.
    connector = aiohttp.TCPConnector(limit=max(args.num_requests + 8, 128))
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        if args.shared_prefix_overlap:
            try:
                summary = await shared_prefix_overlap(session, args, prompts)
            except Exception as exc:
                summary = {
                    "label": args.label,
                    "mode": "shared_prefix_overlap",
                    "num_requests": args.num_requests,
                    "passed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            if args.output_file:
                Path(args.output_file).write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2)
                )
                summary["output_file"] = args.output_file
            for case in summary.get("cases", []):
                case.pop("metrics_samples", None)
                case["per_request"] = [
                    {
                        k: v
                        for k, v in r.items()
                        if k
                        not in (
                            "text",
                            "prompt_token_ids",
                            "response_prompt_token_ids",
                            "token_ids",
                            "stream_chunks",
                        )
                    }
                    for r in case["per_request"]
                ]
            print(json.dumps(summary, indent=2))
            if not summary["passed"]:
                raise SystemExit(1)
            return
        if args.archive_rounds:
            try:
                summary = await archive_rounds(session, args, prompts)
            except Exception as exc:
                summary = {
                    "label": args.label,
                    "mode": "archive_rounds",
                    "num_requests": args.num_requests,
                    "passed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            if args.output_file:
                Path(args.output_file).write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2)
                )
                summary["output_file"] = args.output_file
                for round_result in summary.get("rounds", []):
                    round_result["per_request"] = [
                        {
                            k: v
                            for k, v in r.items()
                            if k
                            not in (
                                "text",
                                "prompt_token_ids",
                                "response_prompt_token_ids",
                                "token_ids",
                                "stream_chunks",
                            )
                        }
                        for r in round_result["per_request"]
                    ]
            print(json.dumps(summary, indent=2))
            if not summary["passed"]:
                raise SystemExit(1)
            return
        poller = asyncio.create_task(
            poll_metrics(
                session,
                args.decode_url,
                stop,
                samples,
                prefill_url=args.prefill_url,
                prefill_samples=prefill_samples if args.prefill_url else None,
            )
        )
        profiler_task = None
        if args.profile_steps > 0 and args.decode_profile_url:
            profiler_task = asyncio.create_task(
                profile_controller(
                    session,
                    args.decode_profile_url,
                    args.profile_steps,
                    progress,
                    args.num_requests,
                )
            )
        t0 = time.perf_counter()
        gathered = await asyncio.gather(
            *(
                one_request_guarded(
                    session,
                    args.proxy_url,
                    args.model,
                    prompt,
                    args.max_tokens,
                    i,
                    progress,
                    args.thinking,
                    cache_salt=uuid.uuid4().hex if args.unique_prefixes else None,
                )
                for i, prompt in enumerate(prompts)
            )
        )
        wall = time.perf_counter() - t0
        stop.set()
        await poller
        if profiler_task is not None:
            await profiler_task

    results = [r for r in gathered if isinstance(r, dict)]
    completed = [r for r in results if not r["error"]]
    failures = [str(r) for r in gathered if not isinstance(r, dict)]
    failures.extend(r["error"] for r in results if r["error"])
    # Preserve invalid lengths in the output file, but exclude failed requests
    # from successful-request latency statistics.
    outputs = [
        {
            "index": r["index"],
            "completion_tokens": r["completion_tokens"],
            "max_tokens": r["max_tokens"],
            "stream_chunks": r["stream_chunks"],
            "error": r["error"],
            "text": r.pop("text"),
        }
        for r in results
    ]
    if args.output_file:
        Path(args.output_file).write_text(
            json.dumps(
                {
                    "label": args.label,
                    "outputs": outputs,
                    "metrics_samples": {
                        "columns": [
                            "timestamp_s",
                            "running",
                            "waiting",
                            "kv_usage",
                            "preemptions",
                        ],
                        "decode": samples,
                        "prefill": prefill_samples,
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        print(f"outputs written to {args.output_file}")

    ttfts = [r["ttft_s"] for r in completed if r["ttft_s"] is not None]
    tpots = [r["tpot_s"] for r in completed if r["tpot_s"] is not None]
    chunk_intervals = [
        r["stream_chunk_interval_s"]
        for r in completed
        if r["stream_chunk_interval_s"] is not None
    ]
    prompt_lens = [
        r["prompt_tokens"] for r in results if r.get("prompt_tokens") is not None
    ]
    decode_concurrency = _concurrency(samples)
    generated = sum(r["completion_tokens"] or 0 for r in results)
    summary = {
        "label": args.label,
        "num_requests": args.num_requests,
        "max_tokens": args.max_tokens,
        "passed": not failures and len(completed) == args.num_requests,
        "timing_basis": {
            "ttft_s": "Client request start to first content/reasoning chunk",
            "tpot_s": (
                "Client first-to-last chunk interval / (usage.completion_tokens - 1); "
                "an estimated generation average, not GPU step latency or individual "
                "token timestamps; the first chunk can contain multiple tokens"
            ),
            "stream_chunk_interval_s": (
                "Client first-to-last chunk interval / (stream_chunks - 1)"
            ),
            "latency_scope": "Only requests with verified full output lengths",
        },
        "prompt_tokens_arg": args.prompt_tokens,
        "prompt_tokens_served": {
            "min": min(prompt_lens),
            "max": max(prompt_lens),
        }
        if prompt_lens
        else None,
        "completed_requests": len(completed),
        "failed_requests": len(failures),
        "failure_sample": failures[0][:200] if failures else None,
        "short_output_requests": sum(
            r["completion_tokens"] is not None
            and r["completion_tokens"] < args.max_tokens
            for r in results
        ),
        "missing_usage_requests": sum(r["completion_tokens"] is None for r in results),
        "wall_s": round(wall, 3),
        "generated_tokens": generated,
        "generated_tokens_basis": (
            "Sum of reported usage.completion_tokens, including short outputs; "
            "missing usage is not inferred from chunk counts"
        ),
        "stream_chunks": sum(r["stream_chunks"] for r in results),
        "output_tok_s": round(generated / wall, 2)
        if wall > 0 and not failures
        else None,
        "ttft_s": {
            "mean": round(sum(ttfts) / len(ttfts), 4),
            "p50": round(_percentile(ttfts, 50), 4),
            "p90": round(_percentile(ttfts, 90), 4),
            "max": round(max(ttfts), 4),
        }
        if ttfts
        else None,
        "tpot_s": {
            "mean": round(sum(tpots) / len(tpots), 4),
            "p50": round(_percentile(tpots, 50), 4),
            "p90": round(_percentile(tpots, 90), 4),
            "max": round(max(tpots), 4),
        }
        if tpots
        else None,
        "stream_chunk_interval_s": {
            "mean": round(statistics.mean(chunk_intervals), 4),
            "p50": round(_percentile(chunk_intervals, 50), 4),
            "p90": round(_percentile(chunk_intervals, 90), 4),
            "max": round(max(chunk_intervals), 4),
        }
        if chunk_intervals
        else None,
        "decode_concurrency": decode_concurrency,
        "prefill_concurrency": _concurrency(prefill_samples),
        "per_request": results,
    }
    print(json.dumps(summary, indent=2))
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
