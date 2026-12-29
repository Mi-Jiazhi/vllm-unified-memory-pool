#!/usr/bin/env python3
"""Controlled Prefill Benchmark + Live torch.profiler Capture (TP8 vs PP2xTP4)."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import subprocess
import time
from pathlib import Path

import aiohttp
import numpy as np

MODEL = "dsv4-flash"
VOCAB = (1000, 100000)
SSH = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=no",
    "-o",
    "UserKnownHostsFile=/dev/null",
    "-o",
    "LogLevel=ERROR",
    "-p",
    "36022",
]


def ssh_cmd(host: str, cmd: str) -> str:
    return subprocess.run(
        SSH + [f"root@{host}", cmd], capture_output=True, text=True, check=True
    ).stdout


def rand_tokens(rng: np.random.Generator, n: int) -> list[int]:
    return rng.integers(*VOCAB, size=n).tolist()


async def post_complete(
    session: aiohttp.ClientSession, url: str, prompt: list[int], extra: dict | None = None
) -> float:
    body = {"model": MODEL, "prompt": prompt, "max_tokens": 1, "temperature": 0}
    if extra:
        body.update(extra)
    t0 = time.perf_counter()
    async with session.post(f"{url}/v1/completions", json=body) as resp:
        resp.raise_for_status()
        await resp.json()
    return time.perf_counter() - t0


async def scrape_counters(session: aiohttp.ClientSession, url: str) -> dict[str, float]:
    async with session.get(f"{url}/metrics") as resp:
        txt = await resp.text()
    out: dict[str, float] = {}
    for src in ("local_compute", "local_cache_hit", "external_kv_transfer"):
        m = re.findall(
            rf'^vllm:prompt_tokens_by_source_total\{{[^}}]*source="{src}"[^}}]*\}} ([0-9.e+-]+)',
            txt,
            re.M,
        )
        out[src] = sum(float(x) for x in m)
    for k, pat in [
        ("preempt", r"^vllm:num_preemptions_total\{[^}]*\} ([0-9.e+-]+)"),
        ("load_cnt", r'^vllm:kv_connector_ops_time_seconds_count\{[^}]*op="load_get"[^}]*\} ([0-9.e+-]+)'),
        ("load_sum", r'^vllm:kv_connector_ops_time_seconds_sum\{[^}]*op="load_get"[^}]*\} ([0-9.e+-]+)'),
    ]:
        out[k] = sum(float(x) for x in re.findall(pat, txt, re.M))
    return out


def diff_counters(c0: dict[str, float], c1: dict[str, float], dt: float) -> dict[str, float]:
    d_cnt = c1["load_cnt"] - c0["load_cnt"]
    d_sum = c1["load_sum"] - c0["load_sum"]
    return {
        "wall_s": round(dt, 3),
        "local_compute_tok": round(c1["local_compute"] - c0["local_compute"]),
        "local_compute_tok_s": round((c1["local_compute"] - c0["local_compute"]) / dt, 1),
        "local_hit_tok": round(c1["local_cache_hit"] - c0["local_cache_hit"]),
        "ext_store_hit_tok": round(c1["external_kv_transfer"] - c0["external_kv_transfer"]),
        "ext_store_hit_tok_s": round((c1["external_kv_transfer"] - c0["external_kv_transfer"]) / dt, 1),
        "preemptions": round(c1["preempt"] - c0["preempt"]),
        "store_load_mean_ms": round(1000.0 * d_sum / d_cnt, 2) if d_cnt > 0 else 0.0,
    }


def clear_traces(hosts: list[str], trace_dir: str) -> None:
    for h in hosts:
        ssh_cmd(h, f"rm -f {trace_dir}/*.json* 2>/dev/null || true")


def move_traces(hosts: list[str], trace_dir: str, sub: str) -> None:
    for h in hosts:
        ssh_cmd(
            h,
            f"mkdir -p {trace_dir}/{sub} && mv {trace_dir}/*.json* {trace_dir}/{sub}/ 2>/dev/null || true",
        )


async def run_one_server(
    label: str, url: str, hosts: list[str], trace_dir: str
) -> dict:
    rng = np.random.default_rng(4242)
    timeout = aiohttp.ClientTimeout(total=3600)
    summary: dict = {"label": label, "url": url, "hosts": hosts}

    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as session:
        print(f"[{label}] 0. Warming up JIT kernels (8K, 16K, 64K)...", flush=True)
        for length in (8192, 16384, 65536):
            await post_complete(session, url, rand_tokens(rng, length))
        await post_complete(session, url, rand_tokens(rng, 8192) + rand_tokens(rng, 4096))

        # -----------------------------------------------------------------
        # 1. Pure Cold Compute (c=1 and c=4) + torch.profiler
        # -----------------------------------------------------------------
        print(f"[{label}] 1A. Pure Cold 16K x 3 (c=1)...", flush=True)
        c0 = await scrape_counters(session, url)
        t0 = time.perf_counter()
        lats_16k = [await post_complete(session, url, rand_tokens(rng, 16384)) for _ in range(3)]
        c1 = await scrape_counters(session, url)
        summary["cold_16k_c1"] = {
            "lats_s": [round(x, 3) for x in lats_16k],
            "median_s": round(float(np.median(lats_16k)), 3),
            **diff_counters(c0, c1, time.perf_counter() - t0),
        }

        print(f"[{label}] 1B. Pure Cold 64K x 3 (c=1)...", flush=True)
        c0 = await scrape_counters(session, url)
        t0 = time.perf_counter()
        lats_64k = [await post_complete(session, url, rand_tokens(rng, 65536)) for _ in range(3)]
        c1 = await scrape_counters(session, url)
        summary["cold_64k_c1"] = {
            "lats_s": [round(x, 3) for x in lats_64k],
            "median_s": round(float(np.median(lats_64k)), 3),
            **diff_counters(c0, c1, time.perf_counter() - t0),
        }

        print(f"[{label}] 1C. Pure Cold 64K x 4 concurrent (c=4)...", flush=True)
        prompts_c4 = [rand_tokens(rng, 65536) for _ in range(4)]
        c0 = await scrape_counters(session, url)
        t0 = time.perf_counter()
        await asyncio.gather(*(post_complete(session, url, p) for p in prompts_c4))
        c1 = await scrape_counters(session, url)
        summary["cold_64k_c4"] = diff_counters(c0, c1, time.perf_counter() - t0)

        print(f"[{label}] 1D. Capturing torch.profiler on Cold 64K (8 x 8192 chunks)...", flush=True)
        clear_traces(hosts, trace_dir)
        prof_prompt = rand_tokens(rng, 65536)
        async with session.post(f"{url}/start_profile") as r:
            r.raise_for_status()
        await post_complete(session, url, prof_prompt)
        async with session.post(f"{url}/stop_profile") as r:
            r.raise_for_status()
        await asyncio.sleep(3.0)
        move_traces(hosts, trace_dir, "cold_64k")

        # -----------------------------------------------------------------
        # 2. Local GPU HBM Prefix Hit (64K cached in HBM + 4K fresh suffix)
        # -----------------------------------------------------------------
        print(f"[{label}] 2. Local HBM Hit (64K + 4K suffix, c=1 & c=8)...", flush=True)
        hbm_prefix = rand_tokens(rng, 65536)
        await post_complete(session, url, hbm_prefix)
        c0 = await scrape_counters(session, url)
        t0 = time.perf_counter()
        lats_hbm = [await post_complete(session, url, hbm_prefix + rand_tokens(rng, 4096)) for _ in range(4)]
        c1 = await scrape_counters(session, url)
        summary["hbm_hit_64k_plus_4k_c1"] = {
            "median_s": round(float(np.median(lats_hbm)), 3),
            **diff_counters(c0, c1, time.perf_counter() - t0),
        }

        # -----------------------------------------------------------------
        # 3. 32-Session x 64K DRAM Store Hit + 4K Suffix Storm (2.1M tokens > HBM)
        # -----------------------------------------------------------------
        print(f"[{label}] 3A. Seeding 32 x 64K distinct session prefixes (2.1M tokens) into 8-NIC Mooncake Store...", flush=True)
        dram_prefixes = [rand_tokens(rng, 65536) for _ in range(32)]
        # Seed in batches of 4
        for i in range(0, 32, 4):
            await asyncio.gather(
                *(post_complete(session, url, dram_prefixes[j]) for j in range(i, i + 4))
            )

        for conc, total_reqs in [(8, 48), (32, 96)]:
            print(f"[{label}] 3B. DRAM Store Hit Storm (64K Store + 4K fresh): conc={conc}, total={total_reqs}...", flush=True)
            sem = asyncio.Semaphore(conc)
            req_prompts = [
                dram_prefixes[(k * 7) % 32] + rand_tokens(rng, 4096)
                for k in range(total_reqs)
            ]
            lats: list[float] = []

            async def worker(idx: int, p: list[int]) -> None:
                async with sem:
                    lats.append(await post_complete(session, url, p))

            c0 = await scrape_counters(session, url)
            t0 = time.perf_counter()
            tasks = [asyncio.create_task(worker(idx, p)) for idx, p in enumerate(req_prompts)]
            if conc == 32:
                await asyncio.sleep(3.0)
                clear_traces(hosts, trace_dir)
                print(f"[{label}]   Capturing torch.profiler mid-storm (2.0s at conc=32)...", flush=True)
                async with session.post(f"{url}/start_profile") as r:
                    r.raise_for_status()
                await asyncio.sleep(2.0)
                async with session.post(f"{url}/stop_profile") as r:
                    r.raise_for_status()
            await asyncio.gather(*tasks)
            dt = time.perf_counter() - t0
            c1 = await scrape_counters(session, url)
            if conc == 32:
                await asyncio.sleep(3.0)
                move_traces(hosts, trace_dir, "dram_storm_c32")

            summary[f"dram_hit_64k_plus_4k_c{conc}"] = {
                "reqs": total_reqs,
                "qps": round(total_reqs / dt, 2),
                "lat_p50_s": round(float(np.median(lats)), 3),
                "lat_mean_s": round(float(np.mean(lats)), 3),
                **diff_counters(c0, c1, dt),
            }

    print(f"[{label}] DONE:\n" + json.dumps(summary, indent=2), flush=True)
    return summary


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--include-pr53592", action="store_true")
    args = ap.parse_args()

    root = "/dockerdata/ukv3m/agentx_repro/runs12n/prof_p_3way_20261118"
    targets = [
        ("hg15_tp8", "http://28.12.27.89:8100", ["28.12.27.89"], f"{root}/hg15_tp8/traces"),
        ("hg15_pp2tp4", "http://28.12.25.24:8100", ["28.12.25.24", "28.12.131.237"], f"{root}/hg15_pp2tp4/traces"),
    ]
    if args.include_pr53592:
        targets.append(
            ("pr53592_tp8", "http://28.12.131.123:8100", ["28.12.131.123"], f"{root}/pr53592_tp8/traces")
        )

    results = await asyncio.gather(*(run_one_server(*t) for t in targets))
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"Saved all results to {args.out}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
