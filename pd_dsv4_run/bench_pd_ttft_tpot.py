# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""TTFT/TPOT benchmark driver for the P/D LongBench workload.

Fires N concurrent streaming chat requests through the P/D proxy, records
per-request TTFT (first content chunk) and per-token intervals (TPOT), and
meanwhile polls the decode engine's /metrics to capture the true decode-side
concurrency (peak vllm:num_requests_running). Prints one JSON summary.

Usage:
    bench_pd_ttft_tpot.py --proxy-url http://127.0.0.1:8192 \
        --decode-url http://127.0.0.1:8200 --num-requests 16 --max-tokens 128
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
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
    if prompt_tokens <= 0 or all(
        token_counts[i] >= prompt_tokens for i in SAMPLE_IDS
    ):
        return SAMPLE_IDS
    longer = sorted(
        (n, i) for i, n in token_counts.items() if n >= prompt_tokens
    )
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
    if prompt_tokens > 0:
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
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        # Force the full generation length: the LongBench answer format stops
        # at EOS after ~8 tokens, which would leave decode concurrency near 1
        # and make TPOT meaningless.
        "ignore_eos": True,
        "stream": True,
        # The final chunk then carries prompt_tokens, which is the only exact
        # measure of the served prompt length after context truncation.
        "stream_options": {"include_usage": True},
    }
    if thinking:
        # DeepSeek V4 chat template: thinking=True switches the encode to
        # thinking mode (reasoning preamble before the answer).
        payload["chat_template_kwargs"] = {"thinking": True}
    t0 = time.perf_counter()
    token_times: list[float] = []
    text_parts: list[str] = []
    prompt_len: int | None = None
    try:
        async with session.post(
            f"{url}/v1/chat/completions", json=payload
        ) as response:
            response.raise_for_status()
            async for raw in response.content:
                for line in raw.split(b"\n"):
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        continue
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    usage = chunk.get("usage")
                    if usage:
                        prompt_len = usage.get("prompt_tokens")
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    # Thinking mode streams the reasoning preamble as
                    # reasoning_content; counting only content would stall
                    # the profile controller's step window until the answer
                    # phase, inflating the trace to the whole decode.
                    if delta.get("content") or delta.get("reasoning_content"):
                        token_times.append(time.perf_counter())
                        text_parts.append(delta.get("content") or "")
                        if progress is not None:
                            progress["counts"][index] = len(token_times)
    finally:
        if progress is not None:
            # Signal the profile controller that this request will advance
            # no further — without it, a request that ends early (fault
            # abort, stream drop, exception) parks the controller's wait
            # loops forever.
            progress["done"][index] = True
    t_end = time.perf_counter()
    n = len(token_times)
    return {
        "index": index,
        "ttft_s": (token_times[0] - t0) if n else None,
        "total_s": t_end - t0,
        "tokens": n,
        "prompt_tokens": prompt_len,
        "tpot_s": ((token_times[-1] - token_times[0]) / (n - 1)) if n > 1 else None,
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
    """Record a bounded mid-flight window of decode steps.

    Waits until every request has produced at least one token (steady-state
    decode for the whole batch), starts the profiler, and stops it once the
    slowest request has advanced ``steps`` more tokens. Idle and prefill
    steps are never recorded, so with_stack traces stay small regardless of
    the bench length.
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
            if all(
                c >= progress["max_tokens"] or d
                for c, d in zip(counts, done)
            ):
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
        if line.startswith("vllm:num_requests_running"):
            running = int(float(line.rsplit(" ", 1)[1]))
        elif line.startswith("vllm:num_requests_waiting"):
            waiting = int(float(line.rsplit(" ", 1)[1]))
        elif line.startswith("vllm:kv_cache_usage_perc"):
            kv_usage = float(line.rsplit(" ", 1)[1])
        elif line.startswith("vllm:num_preemptions_total"):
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
            preemption_series[-1] - preemption_series[0]
            if preemption_series
            else -1
        ),
        "running_at_kv_99pct": saturated_at,
    }


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    rank = min(len(ordered) - 1, int(len(ordered) * pct / 100))
    return ordered[rank]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy-url", default="http://127.0.0.1:8192")
    parser.add_argument("--decode-url", default="http://127.0.0.1:8200")
    parser.add_argument(
        "--prefill-url",
        default=None,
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
        "--output-file",
        default=None,
        help="Write per-request generated text here for cross-run diffing.",
    )
    parser.add_argument(
        "--profile-steps",
        type=int,
        default=0,
        help="Start the decode engine's profiler once every request is in "
        "steady-state decode, and stop it after this many further tokens on "
        "the slowest request. Requires --decode-profile-url.",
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
    args = parser.parse_args()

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
                    session, args.proxy_url, args.model, prompt,
                    args.max_tokens, i, progress, args.thinking,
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
    failures = [r for r in gathered if not isinstance(r, dict)]
    # Keep the generated text out of the perf summary; it goes to the
    # optional output file for baseline-vs-unified accuracy diffing.
    outputs = [
        {"index": r["index"], "tokens": r["tokens"], "text": r.pop("text")}
        for r in results
    ]
    if args.output_file:
        Path(args.output_file).write_text(
            json.dumps({"label": args.label, "outputs": outputs}, ensure_ascii=False, indent=2)
        )
        print(f"outputs written to {args.output_file}")

    ttfts = [r["ttft_s"] for r in results if r["ttft_s"] is not None]
    tpots = [r["tpot_s"] for r in results if r["tpot_s"] is not None]
    prompt_lens = [
        r["prompt_tokens"] for r in results if r.get("prompt_tokens") is not None
    ]
    decode_concurrency = _concurrency(samples)
    generated = sum(r["tokens"] for r in results)
    summary = {
        "label": args.label,
        "num_requests": args.num_requests,
        "max_tokens": args.max_tokens,
        "prompt_tokens_arg": args.prompt_tokens,
        "prompt_tokens_served": {
            "min": min(prompt_lens),
            "max": max(prompt_lens),
        }
        if prompt_lens
        else None,
        "completed_requests": len(results),
        "failed_requests": len(failures),
        "failure_sample": str(failures[0])[:200] if failures else None,
        "wall_s": round(wall, 3),
        "generated_tokens": generated,
        "output_tok_s": round(generated / wall, 2) if wall > 0 else None,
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
        "decode_concurrency": decode_concurrency,
        "prefill_concurrency": _concurrency(prefill_samples),
        "per_request": results,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
