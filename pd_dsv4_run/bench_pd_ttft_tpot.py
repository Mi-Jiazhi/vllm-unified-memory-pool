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


def load_prompts(num_requests: int) -> list[str]:
    hf_home = Path(os.environ.get("HF_HOME", "/dockerdata/.cache/huggingface"))
    dataset = json.loads(
        (hf_home / "datasets/THUDM/LongBench-v2/data.json").read_text()
    )
    by_id = {item["_id"]: item for item in dataset}
    prompts = []
    for i in range(num_requests):
        item = by_id[SAMPLE_IDS[i % len(SAMPLE_IDS)]]
        prompts.append(
            PROMPT_TEMPLATE.replace("$DOC$", item["context"].strip())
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
    }
    if thinking:
        # DeepSeek V4 chat template: thinking=True switches the encode to
        # thinking mode (reasoning preamble before the answer).
        payload["chat_template_kwargs"] = {"thinking": True}
    t0 = time.perf_counter()
    token_times: list[float] = []
    text_parts: list[str] = []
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


async def poll_metrics(
    session: aiohttp.ClientSession,
    decode_url: str,
    stop: asyncio.Event,
    samples: list[tuple[float, int, int]],
) -> None:
    """Sample (timestamp, running, waiting) from the decode engine."""
    while not stop.is_set():
        running = waiting = -1
        try:
            async with session.get(f"{decode_url}/metrics") as response:
                text = await response.text()
            for line in text.splitlines():
                if line.startswith("vllm:num_requests_running"):
                    running = int(float(line.rsplit(" ", 1)[1]))
                elif line.startswith("vllm:num_requests_waiting"):
                    waiting = int(float(line.rsplit(" ", 1)[1]))
        except Exception:
            pass
        samples.append((time.perf_counter(), running, waiting))
        await asyncio.sleep(0.05)


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    rank = min(len(ordered) - 1, int(len(ordered) * pct / 100))
    return ordered[rank]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy-url", default="http://127.0.0.1:8192")
    parser.add_argument("--decode-url", default="http://127.0.0.1:8200")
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
        "--thinking",
        action="store_true",
        help="Enable DeepSeek V4 thinking mode via chat_template_kwargs.",
    )
    args = parser.parse_args()

    prompts = load_prompts(args.num_requests)
    stop = asyncio.Event()
    samples: list[tuple[float, int, int]] = []
    progress = {
        "counts": [0] * args.num_requests,
        "done": [False] * args.num_requests,
        "max_tokens": args.max_tokens,
    }
    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        poller = asyncio.create_task(
            poll_metrics(session, args.decode_url, stop, samples)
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
    peak_running = max((s[1] for s in samples), default=-1)
    peak_waiting = max((s[2] for s in samples), default=-1)
    # First sample after all prefills drained: steady-state running set.
    running_series = [s[1] for s in samples if s[1] >= 0]
    summary = {
        "label": args.label,
        "num_requests": args.num_requests,
        "max_tokens": args.max_tokens,
        "completed_requests": len(results),
        "failed_requests": len(failures),
        "failure_sample": str(failures[0])[:200] if failures else None,
        "wall_s": round(wall, 3),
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
        "decode_concurrency": {
            "peak_running": peak_running,
            "peak_waiting": peak_waiting,
            "mean_running": round(
                sum(running_series) / len(running_series), 2
            )
            if running_series
            else None,
        },
        "per_request": results,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
