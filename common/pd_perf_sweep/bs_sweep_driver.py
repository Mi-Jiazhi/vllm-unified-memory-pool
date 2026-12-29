# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Drive a P/D deployment to a target decode concurrency and measure it.

For each batch size: submit that many distinct ~12K-token LongBench-v2 prompts
(``ignore_eos``, long outputs), wait until the decode engine runs all of them,
measure a steady-state window from the decode engine's Prometheus counters
(inter-token latency, generation throughput), then record a bounded torch
profile (the decode engine stops it after ``max_iterations`` steps) and abort
the requests by disconnecting.

``peak`` submits ``--peak-requests`` prompts and measures at the concurrency
plateau the decode engine reaches (bounded by its KV capacity).
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import shutil
import statistics
import time
from pathlib import Path

import aiohttp

DATASET = Path(
    "/dockerdata/.cache/huggingface/hub/datasets--THUDM--LongBench-v2/snapshots"
)
HEADER = "Please read the following text and summarize it in detail.\n\n"


def load_prompts(
    model: str, n: int, prompt_tokens: int, prompt_ids: str | None = None
) -> list[list[int]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    data = json.loads(next(DATASET.glob("*/data.json")).read_text())
    if prompt_ids:
        # Contexts in the listed order (e.g. those closest to prompt_tokens).
        by_id = {item["_id"]: item for item in data}
        data = [by_id[i] for i in json.loads(Path(prompt_ids).read_text())]
    else:
        data.sort(key=lambda x: x["_id"])
    head = tok.encode(HEADER, add_special_tokens=False)
    prompts = []
    for item in data:
        if len(prompts) == n:
            break
        ids = tok.encode(item["context"][: prompt_tokens * 8], add_special_tokens=False)
        if len(ids) < prompt_tokens:
            continue
        prompts.append(head + ids[: prompt_tokens - len(head)])
    if len(prompts) < n:
        raise SystemExit(f"only {len(prompts)} contexts >= {prompt_tokens} tokens")
    return prompts


def parse_metrics(text: str) -> dict[str, float]:
    want = {
        "vllm:num_requests_running": "running",
        "vllm:num_requests_waiting": "waiting",
        "vllm:kv_cache_usage_perc": "kv_usage",
        "vllm:inter_token_latency_seconds_sum": "itl_sum",
        "vllm:inter_token_latency_seconds_count": "itl_count",
        "vllm:generation_tokens_total": "gen_tokens",
        "vllm:num_preemptions_total": "preemptions",
        "vllm:time_to_first_token_seconds_sum": "ttft_sum",
        "vllm:time_to_first_token_seconds_count": "ttft_count",
        "vllm:request_queue_time_seconds_sum": "queue_sum",
        "vllm:request_queue_time_seconds_count": "queue_count",
        "vllm:request_prefill_time_seconds_sum": "prefill_sum",
        "vllm:request_prefill_time_seconds_count": "prefill_count",
    }
    out = {v: 0.0 for v in want.values()}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in want:
            out[want[name]] += float(line.rsplit(" ", 1)[1])
    return out


class Req:
    def __init__(self, idx: int, prompt: list[int]):
        self.idx = idx
        self.prompt_len = len(prompt)
        self.prompt = prompt
        self.t_submit = 0.0
        self.t_first: float | None = None
        self.stamps: list[float] = []
        self.error: str | None = None


async def run_request(
    session: aiohttp.ClientSession, url: str, model: str, req: Req, max_tokens: int
) -> None:
    body = {
        "model": model,
        "prompt": req.prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
    }
    req.t_submit = time.monotonic()
    try:
        async with session.post(f"{url}/v1/completions", json=body) as resp:
            if resp.status >= 400:
                req.error = f"HTTP {resp.status}: {(await resp.text())[:300]}"
                return
            buf = b""
            async for chunk in resp.content.iter_any():
                buf += chunk
                while b"\n\n" in buf:
                    event, buf = buf.split(b"\n\n", 1)
                    for line in event.splitlines():
                        if not line.startswith(b"data: ") or line == b"data: [DONE]":
                            continue
                        payload = json.loads(line[6:])
                        if payload.get("choices"):
                            now = time.monotonic()
                            if req.t_first is None:
                                req.t_first = now
                            req.stamps.append(now)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        req.error = repr(e)


async def get_metrics(session: aiohttp.ClientSession, url: str) -> dict[str, float]:
    async with session.get(f"{url}/metrics") as resp:
        return parse_metrics(await resp.text())


async def post(session: aiohttp.ClientSession, url: str) -> None:
    async with session.post(url) as resp:
        await resp.read()


def complete_traces(d: Path, before: set[str]) -> list[Path]:
    out = []
    for p in d.glob("*.pt.trace.json.gz"):
        if p.name in before:
            continue
        try:
            with gzip.open(p, "rb") as f:
                while f.read(1 << 24):
                    pass
        except (EOFError, OSError):
            continue
        out.append(p)
    return out


async def sweep_one(args, label: str, prompts: list[list[int]]) -> dict:
    n = args.peak_requests if label == "peak" else int(label)
    out_dir = Path(args.out_dir) / f"bs{label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    max_tokens = args.max_model_len - args.prompt_tokens - 16
    reqs = [Req(i, prompts[i]) for i in range(n)]
    timeout = aiohttp.ClientTimeout(total=None, sock_read=None)
    conn = aiohttp.TCPConnector(limit=0)
    async with (
        aiohttp.ClientSession(timeout=timeout, connector=conn) as session,
        aiohttp.ClientSession(timeout=timeout) as ctl,
    ):
        d_start = await get_metrics(ctl, args.decode_url)
        p_start = await get_metrics(ctl, args.prefill_url)
        t0 = time.monotonic()
        tasks = [
            asyncio.create_task(
                run_request(session, args.proxy_url, args.model, r, max_tokens)
            )
            for r in reqs
        ]
        # Wait for the target concurrency (or a plateau when capacity-bound).
        best, best_t = -1.0, time.monotonic()
        while True:
            await asyncio.sleep(0.5)
            m = await get_metrics(ctl, args.decode_url)
            pm = await get_metrics(ctl, args.prefill_url)
            now = time.monotonic()
            if m["running"] > best:
                best, best_t = m["running"], now
            errors = [r.error for r in reqs if r.error]
            if errors:
                raise SystemExit(f"request failed: {errors[0]}")
            if label != "peak" and m["running"] >= n and m["waiting"] == 0:
                break
            # Capacity-bound: decode KV is full and prefill holds the rest.
            if best > 0 and now - best_t > args.plateau_secs:
                break
            if now - t0 > args.fill_timeout:
                print(f"bs={label}: fill timeout at running={best}", flush=True)
                break
        prefill_backlog = pm["running"] + pm["waiting"]
        t_fill = time.monotonic() - t0
        await asyncio.sleep(args.settle_secs)

        m0 = await get_metrics(ctl, args.decode_url)
        p_fill = await get_metrics(ctl, args.prefill_url)
        tw0, ww0 = time.monotonic(), time.time()
        await asyncio.sleep(args.window_secs)
        m1 = await get_metrics(ctl, args.decode_url)
        tw1, ww1 = time.monotonic(), time.time()
        dt = tw1 - tw0
        itl = (m1["itl_sum"] - m0["itl_sum"]) / max(
            m1["itl_count"] - m0["itl_count"], 1
        )
        per_req = [
            sum(1 for s in r.stamps if tw0 <= s < tw1) / dt
            for r in reqs
            if r.t_first is not None and r.t_first < tw0
        ]
        ctx_window = [
            r.prompt_len + sum(1 for s in r.stamps if s < tw0)
            for r in reqs
            if r.t_first is not None
        ]

        traces: list[str] = []
        ctx = []
        if args.profile:
            tmp = Path(args.trace_tmp)
            before = {p.name for p in tmp.glob("*")}
            tp, wp0 = time.monotonic(), time.time()
            await post(ctl, f"{args.decode_url}/start_profile")
            ctx = [r.prompt_len + len(r.stamps) for r in reqs if r.t_first is not None]
            m_prof = await get_metrics(ctl, args.decode_url)
            deadline = time.monotonic() + args.trace_timeout
            found: list[Path] = []
            while time.monotonic() < deadline:
                await asyncio.sleep(2)
                found = complete_traces(tmp, before)
                if len(found) >= args.ranks:
                    break
            await post(ctl, f"{args.decode_url}/stop_profile")
            await asyncio.sleep(2)
            found = complete_traces(tmp, before)
            for p in found:
                dst = out_dir / p.name
                shutil.move(str(p), dst)
                traces.append(str(dst))
            prof_secs = time.monotonic() - tp
            profile_wall = [wp0, time.time()]
        else:
            m_prof = m1
            prof_secs = 0.0
            profile_wall = None

        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        drain0 = time.monotonic()
        while time.monotonic() - drain0 < args.drain_timeout:
            m = await get_metrics(ctl, args.decode_url)
            pm = await get_metrics(ctl, args.prefill_url)
            if m["running"] + m["waiting"] + pm["running"] + pm["waiting"] == 0:
                break
            await asyncio.sleep(1)
        drained = time.monotonic() - drain0

    def mean_delta(a: dict, b: dict, key: str) -> float | None:
        count = b[f"{key}_count"] - a[f"{key}_count"]
        return (b[f"{key}_sum"] - a[f"{key}_sum"]) / count if count > 0 else None

    ttft = sorted(r.t_first - r.t_submit for r in reqs if r.t_first is not None)
    result = {
        "label": label,
        "submitted": n,
        "running_at_window": m0["running"],
        "running_at_profile": m_prof["running"],
        "waiting_at_profile": m_prof["waiting"],
        "kv_usage_at_profile": m_prof["kv_usage"],
        "preemptions": m1["preemptions"],
        "prefill_backlog_at_fill": prefill_backlog,
        "fill_secs": t_fill,
        "window_secs": dt,
        "window_wall": [ww0, ww1],
        "profile_wall": profile_wall,
        "itl_ms": itl * 1000,
        "gen_tok_per_s": (m1["gen_tokens"] - m0["gen_tokens"]) / dt,
        "client_tok_per_s_per_req_median": statistics.median(per_req) if per_req else 0,
        "ttft_s_median": statistics.median(ttft) if ttft else None,
        "ttft_s_min": ttft[0] if ttft else None,
        "ttft_s_max": ttft[-1] if ttft else None,
        "ttft_s": ttft,
        # Engine-side means over this batch's requests: the prefill engine's
        # TTFT is its queueing plus prefill; the decode engine's runs from
        # its arrival (after prefill) through KV handoff to the first token.
        "prefill_ttft_s_mean": mean_delta(p_start, p_fill, "ttft"),
        "prefill_queue_s_mean": mean_delta(p_start, p_fill, "queue"),
        "prefill_compute_s_mean": mean_delta(p_start, p_fill, "prefill"),
        "decode_ttft_s_mean": mean_delta(d_start, m0, "ttft"),
        "ctx_at_profile": [min(ctx), statistics.median(ctx), max(ctx)] if ctx else None,
        "ctx_mean_at_window": statistics.mean(ctx_window) if ctx_window else None,
        "profile_secs": prof_secs,
        "drain_secs": drained,
        "traces": traces,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result


async def sanity(args) -> None:
    body = {
        "model": args.model,
        "prompt": "The three primary colors are",
        "max_tokens": 24,
        "temperature": 0,
    }
    async with (
        aiohttp.ClientSession() as s,
        s.post(f"{args.proxy_url}/v1/completions", json=body) as r,
    ):
        text = (await r.json())["choices"][0]["text"]
    print(f"sanity: {text!r}", flush=True)
    (Path(args.out_dir) / "sanity.txt").write_text(text)


async def main_async(args) -> None:
    await sanity(args)
    sizes = [s for s in args.batch_sizes]
    need = max(args.peak_requests if s == "peak" else int(s) for s in sizes)
    prompts = load_prompts(args.model, need, args.prompt_tokens, args.prompt_ids)
    results = []
    for label in sizes:
        print(f"=== batch {label} ===", flush=True)
        results.append(await sweep_one(args, label, prompts))
        await asyncio.sleep(args.cooldown_secs)
    (Path(args.out_dir) / "results.json").write_text(json.dumps(results, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--proxy-url", required=True)
    p.add_argument("--prefill-url", required=True)
    p.add_argument("--decode-url", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--trace-tmp", required=True)
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--prompt-tokens", type=int, default=12000)
    p.add_argument(
        "--prompt-ids",
        default=None,
        help="JSON list of LongBench-v2 _ids to draw contexts from, in order",
    )
    p.add_argument("--batch-sizes", nargs="+", default=["4"])
    p.add_argument("--peak-requests", type=int, default=128)
    p.add_argument("--plateau-secs", type=float, default=30)
    p.add_argument("--fill-timeout", type=float, default=1800)
    p.add_argument("--settle-secs", type=float, default=5)
    p.add_argument("--window-secs", type=float, default=15)
    p.add_argument("--trace-timeout", type=float, default=600)
    p.add_argument("--drain-timeout", type=float, default=300)
    p.add_argument("--cooldown-secs", type=float, default=5)
    p.add_argument("--ranks", type=int, default=4)
    p.add_argument("--no-profile", dest="profile", action="store_false")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
