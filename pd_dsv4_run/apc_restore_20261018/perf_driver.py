"""Closed-loop TTFT/TPOT/throughput for restore on/off A/B launches.

Env:
    UKV_PERF_OUT: output JSONL (one row per request, one per workload).
    UKV_PERF_WORKLOADS: space-separated "name:prompts:repeats:tokens".
        distinct:48:1:16000 is 48 different prompts once each, so restore is
        pure overhead; reuse:12:4:16000 cycles 12 prompts four times, so a
        repeat arrives after its previous instance has usually finished.
        An optional fifth field overrides UKV_PERF_CONCURRENCY for that
        workload.
    UKV_PERF_CONCURRENCY: concurrent clients.
    UKV_PERF_MAX_TOKENS: output tokens per request (ignore_eos).
"""

import asyncio
import json
import os
import statistics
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
OUT = os.environ["UKV_PERF_OUT"]
WORKLOADS = os.environ.get(
    "UKV_PERF_WORKLOADS", "distinct:48:1:16000 reuse:12:4:16000"
).split()
CONCURRENCY = int(os.environ.get("UKV_PERF_CONCURRENCY", "8"))
MAX_TOKENS = int(os.environ.get("UKV_PERF_MAX_TOKENS", "128"))
NO_PROXY = {"http": None, "https": None}


def prompts(count: int, tokens: int, offset: int) -> list[str]:
    """Distinct LongBench-v2 prompts; ``offset`` keeps workloads disjoint."""
    hf_home = Path(os.environ.get("HF_HOME", "/dockerdata/.cache/huggingface"))
    data = json.loads((hf_home / "datasets/THUDM/LongBench-v2/data.json").read_text())
    by_id = {item["_id"]: item for item in data}
    counts = json.loads(
        Path(bench.__file__).with_name("longbench_v2_prompt_tokens.json").read_text()
    )
    ids = [i for n, i in sorted((n, i) for i, n in counts.items()) if n >= tokens]
    result = []
    for sample_id in ids[offset : offset + count]:
        item = by_id[sample_id]
        context = item["context"][
            : int(tokens * len(item["context"]) / counts[sample_id])
        ]
        result.append(
            bench.PROMPT_TEMPLATE.replace("$DOC$", context.strip())
            .replace("$Q$", item["question"].strip())
            .replace("$C_A$", item["choice_A"].strip())
            .replace("$C_B$", item["choice_B"].strip())
            .replace("$C_C$", item["choice_C"].strip())
            .replace("$C_D$", item["choice_D"].strip())
        )
    if len(result) < count:
        raise SystemExit(f"only {len(result)} prompts >= {tokens} tokens")
    return result


def prefix_hits() -> tuple[float, float]:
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


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else -1.0


async def run_workload(
    name: str, queue: list[str], concurrency: int
) -> list[dict]:
    hits0, queries0 = prefix_hits()
    pending = list(enumerate(queue))
    rows: list[dict] = []
    timeout = aiohttp.ClientTimeout(total=3600)
    started = time.perf_counter()
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as session:

        async def client() -> None:
            while pending:
                index, prompt = pending.pop(0)
                result = await bench.one_request_guarded(
                    session, PROXY, MODEL, prompt, MAX_TOKENS, index
                )
                if isinstance(result, Exception):
                    result = {"index": index, "error": repr(result)}
                result.pop("text", None)
                rows.append({"workload": name, **result})

        await asyncio.gather(*(client() for _ in range(concurrency)))
    wall = time.perf_counter() - started
    await asyncio.sleep(5)
    hits1, queries1 = prefix_hits()
    ok = [row for row in rows if not row.get("error")]
    ttft = [row["ttft_s"] for row in ok]
    tpot = [row["tpot_s"] for row in ok if row.get("tpot_s") is not None]
    summary = {
        "workload": name,
        "summary": True,
        "requests": len(rows),
        "errors": len(rows) - len(ok),
        "wall_s": round(wall, 3),
        "req_per_s": round(len(ok) / wall, 4),
        "out_tok_per_s": round(sum(row["completion_tokens"] for row in ok) / wall, 2),
        "ttft_mean": round(statistics.fmean(ttft), 4) if ttft else -1,
        "ttft_p50": round(pct(ttft, 0.5), 4),
        "ttft_p90": round(pct(ttft, 0.9), 4),
        "tpot_mean": round(statistics.fmean(tpot), 5) if tpot else -1,
        "tpot_p50": round(pct(tpot, 0.5), 5),
        "tpot_p90": round(pct(tpot, 0.9), 5),
        "producer_hit_tokens": int(hits1 - hits0),
        "producer_query_tokens": int(queries1 - queries0),
    }
    print("UKV_PERF", json.dumps(summary), flush=True)
    return rows + [summary]


async def main() -> None:
    offset = 0
    with open(OUT, "w", encoding="utf-8") as fh:
        for spec in WORKLOADS:
            name, count, repeats, tokens, *rest = spec.split(":")
            concurrency = int(rest[0]) if rest else CONCURRENCY
            base = prompts(int(count), int(tokens), offset)
            offset += int(count)
            for row in await run_workload(name, base * int(repeats), concurrency):
                fh.write(json.dumps(row) + "\n")
                fh.flush()


asyncio.run(main())
