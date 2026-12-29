# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Measure DeepSeek V4 Unified KV P/D decode throughput under thinking mode.

General principle: decode throughput is only meaningful once every request has
cleared prefill — while prefills are still pacing in, the engine splits steps
between prefill and decode and the observed token rate understates decode
capacity. This driver fires N concurrent non-streaming chat requests through
the P/D proxy (the proxy's handoff path requires the non-streaming shape used
by the exact regression) and derives the decode rate from the decode engine's
own Prometheus counters: the steady-window rate is the generation-token delta
between the first scrape where every request is running and the last scrape
before the engine drains, and the peak rate is the best 10-second scrape
window.

Environment:
    DSV4_REGRESSION_BATCH_SIZE: concurrency for this level (set by the wrapper
        script's UNIFIED_KV_PD_BATCH_SIZES loop).
    UKV_THROUGHPUT_MAX_TOKENS: output cap per request (default 2048).
    UKV_THROUGHPUT_THINKING: "1" (default) enables thinking mode.
    UKV_THROUGHPUT_PROMPT_POOL: number of distinct prompts to cycle
        (default 16; the shortest-context LongBench v2 items).
    UKV_THROUGHPUT_OUTPUT: JSON report path (appended per level).
    UNIFIED_KV_PD_PROXY_URL / UNIFIED_KV_PD_DECODE_URL: endpoints.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tests" / "models" / "deepseek_v4"))

from run_unified_kv_longbench_v2_regression import (  # noqa: E402
    build_prompt,
    resolve_paths,
)

# Keep prompts within max_model_len (16384) minus the output budget and the
# chat-template overhead: accept items whose rendered prompt is at most
# MAX_PROMPT_TOKENS tokens, matching the ~10.5-12k token e2e lengths. Char
# length is not a safe proxy (chars/token varies 4-5.5x across items), so
# token counts are computed once with the model tokenizer and cached. Only
# 12 LongBench v2 items fit the 13k default budget; UKV_THROUGHPUT_MAX_PROMPT_
# TOKENS widens it (with a smaller max_tokens) so the pool can hold 16+
# distinct items.
MAX_PROMPT_TOKENS = int(os.environ.get("UKV_THROUGHPUT_MAX_PROMPT_TOKENS", "13000"))
TOKEN_COUNT_CACHE = Path(__file__).parent / "longbench_v2_prompt_tokens.json"
METRICS_POLL_SECONDS = 1.0
PEAK_RATE_WINDOW_SECONDS = 10.0
REQUEST_TIMEOUT_SECONDS = 3600.0


@dataclass
class RequestResult:
    """Per-request timing and token counts."""

    request_index: int
    sample_id: str
    prompt_chars: int
    submit_time: float = 0.0
    finish_time: float = 0.0
    completion_tokens: int = 0
    error: str | None = None


@dataclass
class MetricSample:
    """One decode-engine Prometheus scrape."""

    time: float
    running: float
    generation_tokens: float


def _prompt_token_counts(
    dataset: list[dict[str, Any]], model_path: Path
) -> dict[str, int]:
    """Token counts per item id, computed once and cached on disk."""
    if TOKEN_COUNT_CACHE.is_file():
        return {
            str(k): int(v)
            for k, v in json.loads(
                TOKEN_COUNT_CACHE.read_text(encoding="utf-8")
            ).items()
        }
    from vllm.tokenizers.registry import get_tokenizer

    tokenizer = get_tokenizer(
        model_path, trust_remote_code=True, tokenizer_mode="deepseek_v4"
    )
    counts: dict[str, int] = {}
    for item in dataset:
        counts[item["_id"]] = len(
            tokenizer.encode(build_prompt(item), add_special_tokens=False)
        )
    TOKEN_COUNT_CACHE.write_text(json.dumps(counts), encoding="utf-8")
    return counts


def _pick_prompts(pool_size: int) -> list[dict[str, Any]]:
    """Return bench prompts.

    Default: the shortest-token LongBench v2 items (small-prompt throughput
    regime). With ``UKV_THROUGHPUT_PROMPT_TOKENS`` set, instead pick items
    whose context reaches that many tokens and truncate each to the target,
    so the driver can probe the long-context regime where decode holds many
    large-KV residents at once.
    """
    dataset_path, model_path = resolve_paths()
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    counts = _prompt_token_counts(dataset, model_path)
    target = int(os.environ.get("UKV_THROUGHPUT_PROMPT_TOKENS", "0"))
    if target > 0:
        long_enough = [item for item in dataset if counts[item["_id"]] >= target]
        if len(long_enough) < pool_size:
            raise RuntimeError(
                f"Only {len(long_enough)} prompts reach {target} tokens; "
                f"need {pool_size}."
            )
        picked = long_enough[:pool_size]
        out = []
        for item in picked:
            count = counts[item["_id"]]
            chars_per_token = len(item["context"]) / count
            cut = dict(item)
            cut["context"] = item["context"][: int(target * chars_per_token)]
            out.append(cut)
        print(
            f"[throughput] prompt pool: {len(out)} items truncated to "
            f"~{target} tokens",
            flush=True,
        )
        return out
    eligible = [item for item in dataset if counts[item["_id"]] <= MAX_PROMPT_TOKENS]
    eligible.sort(key=lambda item: counts[item["_id"]])
    if len(eligible) < pool_size:
        raise RuntimeError(
            f"Only {len(eligible)} prompts under {MAX_PROMPT_TOKENS} tokens; "
            f"need {pool_size}."
        )
    picked = eligible[:pool_size]
    print(
        f"[throughput] prompt pool: {len(picked)} items, "
        f"tokens={[counts[item['_id']] for item in picked]}",
        flush=True,
    )
    return picked


def _run_request(
    client: httpx.Client,
    proxy_url: str,
    request_index: int,
    item: dict[str, Any],
    max_tokens: int,
    thinking: bool,
) -> RequestResult:
    """Run one non-streaming chat completion through the P/D proxy."""
    result = RequestResult(
        request_index=request_index,
        sample_id=item["_id"],
        prompt_chars=len(item["context"]),
    )
    payload: dict[str, Any] = {
        "model": os.environ.get("UNIFIED_KV_PD_MODEL", "deepseek-v4"),
        "messages": [{"role": "user", "content": build_prompt(item)}],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "return_token_ids": True,
    }
    if thinking:
        payload["chat_template_kwargs"] = {"thinking": True}
    result.submit_time = time.monotonic()
    try:
        response = client.post(
            f"{proxy_url}/v1/chat/completions",
            json=payload,
            # The P/D handoff keys on the request id; without an explicit one
            # the prefill server mints its own and the decode side rejects the
            # handoff as an id mismatch.
            headers={"X-Request-Id": f"ukv-bench-{request_index}"},
        )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage") or {}
        result.completion_tokens = int(usage.get("completion_tokens") or 0)
        if result.completion_tokens == 0:
            choices = body.get("choices") or []
            if choices:
                result.completion_tokens = len(choices[0].get("token_ids") or [])
    except Exception as exc:  # noqa: BLE001 - report, then abort the level
        result.error = f"{type(exc).__name__}: {exc}"
    result.finish_time = time.monotonic()
    return result


def _metric_sum(metrics_text: str, metric: str) -> float:
    """Sum one Prometheus metric family across label variants."""
    total = 0.0
    for line in metrics_text.splitlines():
        if line.startswith("#"):
            continue
        name = line.split("{")[0].split(" ")[0]
        if name == metric:
            total += float(line.rsplit(" ", 1)[-1])
    return total


def _poll_metrics(
    decode_url: str,
    stop: threading.Event,
    samples: list[MetricSample],
) -> None:
    """Sample the decode engine's running gauge and token counter."""
    with httpx.Client(timeout=10.0) as client:
        while not stop.is_set():
            try:
                text = client.get(f"{decode_url}/metrics").text
                samples.append(
                    MetricSample(
                        time=time.monotonic(),
                        running=_metric_sum(text, "vllm:num_requests_running"),
                        generation_tokens=_metric_sum(
                            text, "vllm:generation_tokens_total"
                        ),
                    )
                )
            except Exception:  # noqa: BLE001 - transient scrape failures
                pass
            stop.wait(METRICS_POLL_SECONDS)


def _steady_window_rate(
    samples: list[MetricSample], concurrency: int
) -> tuple[float, float, float]:
    """Decode rate between full admission and drain, plus max running seen.

    Returns:
        (steady tok/s, window seconds, max concurrent running observed).
    """
    active = [s for s in samples if s.running > 0]
    if len(active) < 2:
        return 0.0, 0.0, 0.0
    threshold = max(1.0, 0.9 * concurrency)
    full = [s for s in samples if s.running >= threshold]
    max_running = max(s.running for s in samples)
    if len(full) >= 2:
        start, end = full[0], active[-1]
    else:
        # The level never reached full admission (pool limits); fall back to
        # the whole active span so the number stays interpretable.
        start, end = active[0], active[-1]
    span = end.time - start.time
    if span <= 0:
        return 0.0, 0.0, max_running
    rate = (end.generation_tokens - start.generation_tokens) / span
    return rate, span, max_running


def _peak_rate(samples: list[MetricSample]) -> float:
    """Peak average generation rate over a sliding 10-second window."""
    peak = 0.0
    for i, start in enumerate(samples):
        for sample in samples[i + 1 :]:
            if sample.time - start.time < PEAK_RATE_WINDOW_SECONDS:
                continue
            rate = (sample.generation_tokens - start.generation_tokens) / (
                sample.time - start.time
            )
            peak = max(peak, rate)
            break
    return peak


def run_level(
    concurrency: int,
    prompts: list[dict[str, Any]],
    max_tokens: int,
    thinking: bool,
) -> dict[str, Any]:
    """Run one concurrency level and compute decode throughput."""
    proxy_url = os.environ.get("UNIFIED_KV_PD_PROXY_URL", "http://127.0.0.1:8192")
    decode_url = os.environ.get("UNIFIED_KV_PD_DECODE_URL", "http://127.0.0.1:8200")
    samples: list[MetricSample] = []
    stop = threading.Event()
    poller = threading.Thread(
        target=_poll_metrics, args=(decode_url, stop, samples), daemon=True
    )
    poller.start()
    wall_start = time.monotonic()
    try:
        with (
            httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client,
            ThreadPoolExecutor(max_workers=concurrency) as executor,
        ):
                futures = [
                    executor.submit(
                        _run_request,
                        client,
                        proxy_url,
                        index,
                        prompts[index % len(prompts)],
                        max_tokens,
                        thinking,
                    )
                    for index in range(concurrency)
                ]
                results = [future.result() for future in futures]
    finally:
        stop.set()
        poller.join(timeout=5.0)
    wall_end = time.monotonic()

    errors = [r for r in results if r.error is not None]
    ok = [r for r in results if r.error is None]
    if not ok:
        raise RuntimeError(
            f"level concurrency={concurrency}: every request failed: "
            f"{[r.error for r in errors][:3]}"
        )
    steady_rate, window_seconds, max_running = _steady_window_rate(samples, concurrency)
    total_tokens = sum(r.completion_tokens for r in ok)
    latencies = [r.finish_time - r.submit_time for r in ok]
    summary = {
        "concurrency": concurrency,
        "max_tokens": max_tokens,
        "thinking": thinking,
        "requests_ok": len(ok),
        "requests_failed": len(errors),
        "errors": [r.error for r in errors[:5]],
        "total_completion_tokens": total_tokens,
        "wall_seconds": wall_end - wall_start,
        "overall_output_tps": total_tokens / (wall_end - wall_start),
        "decode_window_seconds": window_seconds,
        "decode_steady_tps": steady_rate,
        "server_peak_tps": _peak_rate(samples),
        "max_running_observed": max_running,
        "latency_min_seconds": min(latencies),
        "latency_max_seconds": max(latencies),
        "per_request_tokens": [r.completion_tokens for r in ok],
        # 1s scrape time series for regime analysis (rate-over-time).
        "metric_samples": [
            {
                "t": round(s.time - wall_start, 2),
                "running": s.running,
                "generation_tokens": s.generation_tokens,
            }
            for s in samples
        ],
    }
    print(
        f"[throughput] concurrency={concurrency} ok={len(ok)} "
        f"failed={len(errors)} tokens={total_tokens} "
        f"wall={wall_end - wall_start:.1f}s "
        f"steady={steady_rate:.1f} tok/s (window {window_seconds:.1f}s) "
        f"peak={summary['server_peak_tps']:.1f} tok/s "
        f"max_running={max_running:.0f} "
        f"latency=[{min(latencies):.1f},{max(latencies):.1f}]s",
        flush=True,
    )
    return summary


def main() -> None:
    """Run the configured concurrency level and append to the JSON report."""
    concurrency = int(os.environ.get("DSV4_REGRESSION_BATCH_SIZE", "16"))
    max_tokens = int(os.environ.get("UKV_THROUGHPUT_MAX_TOKENS", "2048"))
    thinking = os.environ.get("UKV_THROUGHPUT_THINKING", "1") == "1"
    pool_size = int(os.environ.get("UKV_THROUGHPUT_PROMPT_POOL", "12"))
    output = Path(
        os.environ.get(
            "UKV_THROUGHPUT_OUTPUT",
            str(REPO_ROOT / "pd_dsv4_run" / "decode_throughput_results.json"),
        )
    )
    prompts = _pick_prompts(pool_size)
    summary = run_level(concurrency, prompts, max_tokens, thinking)
    summary["conserve_pool"] = os.environ.get("UNIFIED_KV_CONSERVE_POOL", "0")
    existing: list[dict[str, Any]] = []
    if output.is_file():
        existing = json.loads(output.read_text(encoding="utf-8"))
    existing.append(summary)
    output.write_text(json.dumps(existing, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
