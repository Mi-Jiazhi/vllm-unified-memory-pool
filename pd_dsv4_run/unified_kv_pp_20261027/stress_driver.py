"""Closed-loop P/D stress for a fixed wall-clock window.

Clients cycle through a pool of LongBench-v2 prompts of mixed lengths, each
reused a few times so the producer's prefix cache, restores and (with a
store) exports all see traffic. Every request generates exactly
UKV_STRESS_MAX_TOKENS tokens (ignore_eos), so the load shape does not depend
on what the model says.

Env:
    UKV_STRESS_OUT: output JSONL (one row per request, a summary per minute
        and at the end).
    UKV_STRESS_SECONDS: sending window (default 1800).
    UKV_STRESS_CONCURRENCY: concurrent clients (default 32).
    UKV_STRESS_LENGTHS: prompt token targets cycled through (default
        "4000 8000 16000 24000").
    UKV_STRESS_PROMPTS: distinct prompts per length (default 24).
    UKV_STRESS_MAX_TOKENS: output tokens per request (default 256).
    UKV_STRESS_MAX_ERROR_RUN: stop early after this many consecutive failed
        requests, i.e. once the engine is dead (default 64).
"""

import asyncio
import itertools
import json
import os
import statistics
import sys
import time
from pathlib import Path

import aiohttp

sys.path.insert(0, "/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
import bench_pd_ttft_tpot as bench  # noqa: E402

PROXY = os.environ["UNIFIED_KV_PD_PROXY_URL"]
MODEL = os.environ["UNIFIED_KV_PD_MODEL"]
# case.sh points every driver's output variable at the run directory.
OUT = os.environ.get("UKV_STRESS_OUT") or os.environ["UKV_PERF_OUT"]
SECONDS = float(os.environ.get("UKV_STRESS_SECONDS", "1800"))
CONCURRENCY = int(os.environ.get("UKV_STRESS_CONCURRENCY", "32"))
LENGTHS = [int(x) for x in os.environ.get(
    "UKV_STRESS_LENGTHS", "4000 8000 16000 24000").split()]
PROMPTS = int(os.environ.get("UKV_STRESS_PROMPTS", "24"))
MAX_TOKENS = int(os.environ.get("UKV_STRESS_MAX_TOKENS", "256"))
MAX_ERROR_RUN = int(os.environ.get("UKV_STRESS_MAX_ERROR_RUN", "64"))


def length_prompts(count: int, tokens: int, used: set[str]) -> list[str]:
    """``count`` distinct LongBench-v2 prompts cut to ``tokens`` tokens."""
    hf_home = Path(os.environ.get("HF_HOME", "/dockerdata/.cache/huggingface"))
    data = json.loads((hf_home / "datasets/THUDM/LongBench-v2/data.json").read_text())
    by_id = {item["_id"]: item for item in data}
    counts = json.loads(
        Path(bench.__file__).with_name("longbench_v2_prompt_tokens.json").read_text()
    )
    ids = [
        i for n, i in sorted((n, i) for i, n in counts.items())
        if n >= tokens and i not in used
    ][:count]
    if len(ids) < count:
        raise SystemExit(f"only {len(ids)} prompts >= {tokens} tokens")
    used.update(ids)
    result = []
    for sample_id in ids:
        item = by_id[sample_id]
        context = item["context"][: int(tokens * len(item["context"]) / counts[sample_id])]
        result.append(
            bench.PROMPT_TEMPLATE.replace("$DOC$", context.strip())
            .replace("$Q$", item["question"].strip())
            .replace("$C_A$", item["choice_A"].strip())
            .replace("$C_B$", item["choice_B"].strip())
            .replace("$C_C$", item["choice_C"].strip())
            .replace("$C_D$", item["choice_D"].strip())
        )
    return result


def pool() -> list[str]:
    used: set[str] = set()
    by_length = [length_prompts(PROMPTS, length, used) for length in LENGTHS]
    # Interleave lengths so every client mixes short and long prompts.
    return [prompt for group in zip(*by_length) for prompt in group]


def summarize(rows: list[dict], started: float) -> dict:
    ok = [row for row in rows if not row.get("error")]
    ttft = [row["ttft_s"] for row in ok]
    tpot = [row["tpot_s"] for row in ok if row.get("tpot_s") is not None]
    wall = time.perf_counter() - started
    return {
        "summary": True,
        "elapsed_s": round(wall, 1),
        "requests": len(rows),
        "errors": len(rows) - len(ok),
        "out_tok_per_s": round(sum(r["completion_tokens"] for r in ok) / wall, 2),
        "ttft_p50": round(statistics.median(ttft), 3) if ttft else -1,
        "tpot_p50": round(statistics.median(tpot), 5) if tpot else -1,
    }


async def main() -> None:
    prompts = pool()
    counter = itertools.count()
    rows: list[dict] = []
    started = time.perf_counter()
    deadline = [started + SECONDS]
    error_run = [0]
    timeout = aiohttp.ClientTimeout(total=3600)
    with open(OUT, "w", encoding="utf-8") as fh:

        async def client(session: aiohttp.ClientSession) -> None:
            while time.perf_counter() < deadline[0]:
                index = next(counter)
                result = await bench.one_request_guarded(
                    session, PROXY, MODEL, prompts[index % len(prompts)], MAX_TOKENS,
                    index,
                )
                if isinstance(result, Exception):
                    result = {"index": index, "error": repr(result)}
                result.pop("text", None)
                rows.append(result)
                fh.write(json.dumps(result) + "\n")
                fh.flush()
                error_run[0] = error_run[0] + 1 if result.get("error") else 0
                if error_run[0] >= MAX_ERROR_RUN and deadline[0] > 0:
                    deadline[0] = 0
                    print(
                        f"UKV_STRESS_ABORT {error_run[0]} consecutive errors "
                        f"after {time.perf_counter() - started:.1f}s; last: "
                        f"{result['error'][:300]}",
                        flush=True,
                    )

        async def reporter() -> None:
            while time.perf_counter() < deadline[0]:
                await asyncio.sleep(60)
                print("UKV_STRESS", json.dumps(summarize(rows, started)), flush=True)

        async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as session:
            await asyncio.gather(reporter(), *(client(session) for _ in range(CONCURRENCY)))
        final = summarize(rows, started)
        fh.write(json.dumps(final) + "\n")
    print("UKV_STRESS_FINAL", json.dumps(final), flush=True)
    sys.exit(1 if final["errors"] else 0)


asyncio.run(main())
