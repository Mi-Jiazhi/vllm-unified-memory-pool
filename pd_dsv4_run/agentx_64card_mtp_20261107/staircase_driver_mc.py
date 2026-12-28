# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode staircase on a P/D deployment.

A lane is a closed-loop request slot. Every request is one shared prefix
(``--prefix-tokens``, cached by the prefill engine) plus a short unique
suffix, runs ``ignore_eos`` for ``--max-tokens`` tokens and is replaced on its
lane when it finishes, so decode contexts stay within
[prefix, prefix + max_tokens]. The staircase raises the number of active lanes
by ``--step``; at each stair it waits until the decode engine runs all of them,
settles, and measures a window: throughput from the decode engine's generation
counter (``step_ms = bs / tok_s``), inter-token latency percentiles from client
token timestamps, KV usage, preemptions and queueing.

The client acts as the P/D proxy (non-streamed prefill leg, then a streamed
decode leg sent straight to the decode engine), or with ``--proxy-url`` sends
one streamed request to a MooncakeConnector proxy that drives P and D itself.
It is sharded over worker processes so token timestamps are not delayed by a
saturated event loop.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import statistics
import time
import uuid
from array import array
from pathlib import Path

import aiohttp
import numpy as np

DATASET = Path(
    "/dockerdata/.cache/huggingface/hub/datasets--THUDM--LongBench-v2/snapshots"
)
HEADER = "Please read the following documents and continue writing.\n\n"
PREFILL_KV = {
    "do_remote_decode": True,
    "do_remote_prefill": False,
    "remote_engine_id": None,
    "remote_block_ids": None,
    "remote_host": None,
    "remote_port": None,
}


def build_prompt_parts(model: str, prefix_tokens: int) -> dict:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    data = json.loads(next(DATASET.glob("*/data.json")).read_text())
    data.sort(key=lambda x: x["_id"])
    prefix = tok.encode(HEADER, add_special_tokens=False)
    for item in data:
        if len(prefix) >= prefix_tokens:
            break
        prefix += tok.encode(item["context"] + "\n\n", add_special_tokens=False)
    if len(prefix) < prefix_tokens:
        raise SystemExit(f"dataset only yields {len(prefix)} prefix tokens")
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    return {
        "prefix": prefix[:prefix_tokens],
        "suffix_head": enc("\n\n=== Continuation request "),
        "suffix_tail": enc(" ===\nContinue the text above without stopping.\n"),
        "digits": [enc(str(d))[0] for d in range(10)],
    }


def parse_metrics(text: str) -> dict[str, float]:
    want = {
        "vllm:num_requests_running": "running",
        "vllm:num_requests_waiting": "waiting",
        "vllm:kv_cache_usage_perc": "kv_usage",
        "vllm:generation_tokens_total": "gen_tokens",
        "vllm:num_preemptions_total": "preemptions",
        "vllm:prefix_cache_queries_total": "pc_queries",
        "vllm:prefix_cache_hits_total": "pc_hits",
        "vllm:inter_token_latency_seconds_sum": "itl_sum",
        "vllm:inter_token_latency_seconds_count": "itl_count",
        "vllm:request_success_total": "finished",
        "vllm:spec_decode_num_drafts_total": "spec_drafts",
        "vllm:spec_decode_num_accepted_tokens_total": "spec_accepted",
    }
    out = {v: 0.0 for v in want.values()}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in want:
            out[want[name]] += float(line.rsplit(" ", 1)[1])
    return out


async def get_metrics(session: aiohttp.ClientSession, url: str) -> dict[str, float]:
    async with session.get(f"{url}/metrics") as resp:
        return parse_metrics(await resp.text())


class Worker:
    """Runs the lanes ``lane % procs == wid`` and records token timestamps."""

    def __init__(self, wid: int, conn, cfg: dict):
        self.wid = wid
        self.conn = conn
        self.cfg = cfg
        parts = cfg["parts"]
        self.prefix_json = ",".join(map(str, parts["prefix"]))
        self.head_json = ",".join(map(str, parts["suffix_head"]))
        self.tail_json = ",".join(map(str, parts["suffix_tail"]))
        self.digits = parts["digits"]
        # The 8-digit lane/sequence tag sits between the suffix head and tail.
        self.n_prompt = (
            len(parts["prefix"])
            + len(parts["suffix_head"])
            + 8
            + len(parts["suffix_tail"])
        )
        self.lanes = list(range(wid, cfg["max_lanes"], cfg["procs"]))
        self.go = {lane: asyncio.Event() for lane in self.lanes}
        self.stopping = False
        # Per decoded token: arrival time and gap since the previous token of
        # the same request (-1 for a request's first token).
        self.tok_t = array("d")
        self.tok_gap = array("d")
        self.tok_lane = array("i")
        # Per admitted request: lane, submit, prefill leg done (decode leg
        # sent), first token; per finished request: lane, last token.
        self.admits: list[tuple[int, float, float, float]] = []
        self.finishes: list[tuple[int, float]] = []
        self.events = 0
        self.coalesced = 0
        self.ttft: list[tuple[float, float, float]] = []
        self.ctx: dict[int, int] = {}
        self.completed = 0
        self.errors = 0
        self.last_error = ""

    def body(self, lane: int, seq: int, stream: bool, kv: dict) -> bytes:
        tag = ",".join(str(self.digits[int(c)]) for c in f"{lane:03d}{seq:05d}")
        prompt = f"{self.prefix_json},{self.head_json},{tag},{self.tail_json}"
        opts = (
            '"stream":true,"stream_options":'
            '{"include_usage":true,"continuous_usage_stats":true}'
            if stream
            else '"stream":false'
        )
        max_tokens = self.cfg["max_tokens"] if stream else 1
        kv_field = "" if kv is None else f',"kv_transfer_params":{json.dumps(kv)}'
        s = (
            f'{{"model":{json.dumps(self.cfg["served_model"])},"prompt":[{prompt}],'
            f'"max_tokens":{max_tokens},"temperature":0,"ignore_eos":true,'
            f'{opts}{kv_field}}}'
        )
        return s.encode()

    async def one_request(self, session, lane: int, seq: int) -> None:
        rid = f"stair-{lane}-{seq}-{uuid.uuid4().hex[:8]}"
        headers = {"Content-Type": "application/json", "X-Request-Id": rid}
        t_submit = time.monotonic()
        if self.cfg["proxy_url"]:
            kv = None
            decode_url = self.cfg["proxy_url"]
        else:
            body = self.body(lane, seq, False, PREFILL_KV)
            async with session.post(
                f"{self.cfg['prefill_url']}/v1/completions", data=body, headers=headers
            ) as resp:
                text = await resp.text()
                if resp.status >= 400:
                    raise RuntimeError(f"prefill HTTP {resp.status}: {text[:300]}")
            kv = json.loads(text).get("kv_transfer_params")
            if not kv:
                raise RuntimeError("prefill response has no kv_transfer_params")
            decode_url = self.cfg["decode_url"]
        t_prefilled = time.monotonic()
        body = self.body(lane, seq, True, kv)
        prev_t = None
        done = 0
        self.ctx[lane] = self.n_prompt
        async with session.post(
            f"{decode_url}/v1/completions", data=body, headers=headers
        ) as resp:
            if resp.status >= 400:
                raise RuntimeError(
                    f"decode HTTP {resp.status}: {(await resp.text())[:300]}"
                )
            buf = b""
            async for chunk in resp.content.iter_any():
                now = time.monotonic()
                buf += chunk
                while b"\n\n" in buf:
                    event, buf = buf.split(b"\n\n", 1)
                    if not event.startswith(b"data: ") or event == b"data: [DONE]":
                        continue
                    payload = json.loads(event[6:])
                    if not payload.get("choices"):
                        continue
                    usage = payload.get("usage")
                    n = usage["completion_tokens"] if usage else done + 1
                    k = n - done
                    if k <= 0:
                        continue
                    done = n
                    self.events += 1
                    if prev_t is None:
                        self.ttft.append((now, now - t_submit, t_prefilled - t_submit))
                        self.admits.append((lane, t_submit, t_prefilled, now))
                        self.tok_t.append(now)
                        self.tok_gap.append(-1.0)
                        self.tok_lane.append(lane)
                        k -= 1
                        prev_t = now
                    if k > 0:
                        if k > 1:
                            self.coalesced += 1
                        gap = (now - prev_t) / k
                        for _ in range(k):
                            self.tok_t.append(now)
                            self.tok_gap.append(gap)
                            self.tok_lane.append(lane)
                        prev_t = now
                    self.ctx[lane] = self.n_prompt + done
        self.completed += 1
        if prev_t is not None:
            self.finishes.append((lane, prev_t))

    async def lane_loop(self, session, lane: int) -> None:
        seq = 0
        while not self.stopping:
            await self.go[lane].wait()
            try:
                await self.one_request(session, lane, seq)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                self.errors += 1
                self.last_error = f"lane {lane}: {e!r}"[:500]
                await asyncio.sleep(1.0)
            finally:
                self.ctx.pop(lane, None)
            seq += 1

    def report(self, t0: float, t1: float) -> dict:
        t = np.frombuffer(self.tok_t, dtype=np.float64)
        g = np.frombuffer(self.tok_gap, dtype=np.float64)
        sel = (t >= t0) & (t < t1)
        gaps = g[sel & (g >= 0)]
        out = {
            "gaps": gaps.tobytes(),
            "tokens": int(sel.sum()),
            "events": self.events,
            "coalesced": self.coalesced,
            "ttft": [x for x in self.ttft if t0 <= x[0] < t1],
            "ctx": list(self.ctx.values()),
            "completed": self.completed,
            "errors": self.errors,
            "last_error": self.last_error,
        }
        lanes = np.frombuffer(self.tok_lane, dtype=np.int32)
        if self.cfg["timeline"]:
            out["tl_t"] = t[sel].tobytes()
            out["tl_gap"] = g[sel].tobytes()
            out["tl_lane"] = lanes[sel].tobytes()
            out["tl_admits"] = [x for x in self.admits if x[3] >= t0 - 5]
            out["tl_finishes"] = [x for x in self.finishes if x[1] >= t0 - 5]
        keep = t >= t1
        self.tok_t = array("d", t[keep].tobytes())
        self.tok_gap = array("d", g[keep].tobytes())
        self.tok_lane = array("i", lanes[keep].tobytes())
        self.ttft = [x for x in self.ttft if x[0] >= t1]
        self.admits = [x for x in self.admits if x[3] >= t1 - 5]
        self.finishes = [x for x in self.finishes if x[1] >= t1 - 5]
        return out

    def on_command(self) -> None:
        cmd = self.conn.recv()
        if cmd[0] == "target":
            for lane in self.lanes:
                if lane < cmd[1]:
                    self.go[lane].set()
                else:
                    self.go[lane].clear()
        elif cmd[0] == "report":
            self.conn.send(self.report(cmd[1], cmd[2]))
        elif cmd[0] == "stop":
            self.stopping = True
            for task in self.tasks:
                task.cancel()

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        timeout = aiohttp.ClientTimeout(total=None, sock_read=None)
        # Drop idle connections before uvicorn's 5 s keep-alive timeout does,
        # or a reused connection can be reset mid-request.
        conn = aiohttp.TCPConnector(limit=0, keepalive_timeout=2)
        async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
            self.tasks = [
                asyncio.create_task(self.lane_loop(session, lane))
                for lane in self.lanes
            ]
            loop.add_reader(self.conn.fileno(), self.on_command)
            self.conn.send(("ready", self.wid))
            await asyncio.gather(*self.tasks, return_exceptions=True)
            loop.remove_reader(self.conn.fileno())
        self.conn.send(("stopped", self.wid))


def worker_main(wid: int, conn, cfg: dict) -> None:
    asyncio.run(Worker(wid, conn, cfg).run())


async def single_request(session, args, parts, tag: int, max_tokens: int) -> str:
    """One P/D request outside the lanes (warmup / sanity)."""
    prompt = parts["prefix"] + parts["suffix_head"] + [parts["digits"][tag % 10]]
    prompt += parts["suffix_tail"]
    rid = f"stair-warmup-{tag}-{uuid.uuid4().hex[:8]}"
    headers = {"X-Request-Id": rid}
    body = {
        "model": args.served_model,
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0,
        "stream": False,
        "kv_transfer_params": PREFILL_KV,
    }
    if args.proxy_url:
        body.pop("kv_transfer_params")
        body["max_tokens"] = max_tokens
        async with session.post(
            f"{args.proxy_url}/v1/completions", json=body, headers=headers
        ) as resp:
            resp.raise_for_status()
            # mc_proxy relays non-streamed responses as text/event-stream.
            return json.loads(await resp.text())["choices"][0]["text"]
    async with session.post(
        f"{args.prefill_url}/v1/completions", json=body, headers=headers
    ) as resp:
        resp.raise_for_status()
        kv = (await resp.json())["kv_transfer_params"]
    body.update(max_tokens=max_tokens, kv_transfer_params=kv)
    async with session.post(
        f"{args.decode_url}/v1/completions", json=body, headers=headers
    ) as resp:
        resp.raise_for_status()
        return (await resp.json())["choices"][0]["text"]


async def call(conns, msg) -> list:
    loop = asyncio.get_running_loop()
    for c in conns:
        c.send(msg)
    return await asyncio.gather(*(loop.run_in_executor(None, c.recv) for c in conns))


def pct(a: np.ndarray, q: float) -> float | None:
    return float(np.percentile(a, q)) * 1000 if a.size else None


async def run_stair(args, ctl, conns, bs: int, out) -> dict:
    p_before = await get_metrics(ctl, args.prefill_url)
    for c in conns:
        c.send(("target", bs))
    t_start = time.monotonic()
    while True:
        m = await get_metrics(ctl, args.decode_url)
        if m["running"] >= bs and m["waiting"] == 0:
            break
        if time.monotonic() - t_start > args.fill_timeout:
            print(f"bs={bs}: fill timeout at running={m['running']}", flush=True)
            break
        await asyncio.sleep(0.2)
    t_fill = time.monotonic() - t_start
    await asyncio.sleep(args.settle_secs)

    m0 = await get_metrics(ctl, args.decode_url)
    t0 = time.monotonic()
    samples = []
    while time.monotonic() - t0 < args.window_secs:
        await asyncio.sleep(args.sample_secs)
        samples.append(await get_metrics(ctl, args.decode_url))
    m1 = await get_metrics(ctl, args.decode_url)
    p1 = await get_metrics(ctl, args.prefill_url)
    t1 = time.monotonic()
    reps = await call(conns, ("report", t0, t1))
    if args.timeline:
        cat = lambda k, dt: np.concatenate(  # noqa: E731
            [np.frombuffer(r[k], dtype=dt) for r in reps]
        )
        np.savez(
            Path(args.out_dir) / f"timeline_bs{bs}.npz",
            window=np.array([t0, t1]),
            t=cat("tl_t", np.float64),
            gap=cat("tl_gap", np.float64),
            lane=cat("tl_lane", np.int32),
            admits=np.array([x for r in reps for x in r["tl_admits"]]).reshape(-1, 4),
            finishes=np.array([x for r in reps for x in r["tl_finishes"]]).reshape(
                -1, 2
            ),
        )

    dt = t1 - t0
    tok_s = (m1["gen_tokens"] - m0["gen_tokens"]) / dt
    gaps = np.concatenate([np.frombuffer(r["gaps"], dtype=np.float64) for r in reps])
    running = [s["running"] for s in samples]
    ctx = [c for r in reps for c in r["ctx"]]
    ttft = [x for r in reps for x in r["ttft"]]
    itl_n = m1["itl_count"] - m0["itl_count"]
    pc_q = p1["pc_queries"] - p_before["pc_queries"]
    # Speculative decoding: every running request is in one verify round per step.
    rounds = m1["spec_drafts"] - m0["spec_drafts"]
    spec = {}
    if rounds > 0 and running:
        spec = {
            "spec_rounds": rounds,
            "round_ms": statistics.mean(running) * dt * 1000 / rounds,
            "accept_len": 1 + (m1["spec_accepted"] - m0["spec_accepted"]) / rounds,
        }
    res = {
        **spec,
        "bs": bs,
        "step": bs * 1000 / tok_s if tok_s else None,
        "p50": pct(gaps, 50),
        "p90": pct(gaps, 90),
        "p99": pct(gaps, 99),
        "tok": tok_s,
        "kv": m1["kv_usage"],
        "itl_mean_client_ms": float(gaps.mean()) * 1000 if gaps.size else None,
        "itl_mean_server_ms": (m1["itl_sum"] - m0["itl_sum"]) / itl_n * 1000
        if itl_n
        else None,
        "step_eff_ms": statistics.mean(running) * 1000 / tok_s
        if tok_s and running
        else None,
        "running_mean": statistics.mean(running) if running else None,
        "running_min": min(running) if running else None,
        "waiting_max": max(s["waiting"] for s in samples) if samples else None,
        "preempt_delta": m1["preemptions"] - m0["preemptions"],
        "preempt_total": m1["preemptions"],
        "client_tok_s": sum(r["tokens"] for r in reps) / dt,
        "coalesced_events": sum(r["coalesced"] for r in reps),
        "events_total": sum(r["events"] for r in reps),
        "ctx_min": min(ctx) if ctx else None,
        "ctx_mean": statistics.mean(ctx) if ctx else None,
        "ctx_max": max(ctx) if ctx else None,
        "ttft_median_s": statistics.median(x[1] for x in ttft) if ttft else None,
        "prefill_leg_median_s": statistics.median(x[2] for x in ttft) if ttft else None,
        "replacements_in_window": len(ttft),
        "prefill_hit_rate": (p1["pc_hits"] - p_before["pc_hits"]) / pc_q
        if pc_q
        else None,
        "p_waiting": p1["waiting"],
        "completed_total": sum(r["completed"] for r in reps),
        "errors_total": sum(r["errors"] for r in reps),
        "last_error": next((r["last_error"] for r in reps if r["last_error"]), ""),
        "fill_secs": t_fill,
        "window_secs": dt,
        "window_wall": [time.time() - (time.monotonic() - t0), time.time()],
    }
    out.write(json.dumps(res) + "\n")
    out.flush()
    f = lambda k: "-" if res[k] is None else f"{res[k]:.2f}"  # noqa: E731
    print(
        f"bs={bs:3d} step={f('step')}ms p50={f('p50')} p90={f('p90')} "
        f"p99={f('p99')} tok/s={tok_s:.0f} kv={f('kv')} "
        f"run={f('running_mean')}/{res['running_min']} "
        f"wait={res['waiting_max']} preempt+={res['preempt_delta']:.0f} "
        f"ctx={res['ctx_min']}-{res['ctx_max']} ttft={f('ttft_median_s')}s "
        f"hit={f('prefill_hit_rate')} err={res['errors_total']}",
        flush=True,
    )
    return res


async def main_async(args, conns) -> None:
    out_dir = Path(args.out_dir)
    timeout = aiohttp.ClientTimeout(total=None, sock_read=None)
    async with aiohttp.ClientSession(timeout=timeout) as ctl:
        parts = args.parts
        p0 = await get_metrics(ctl, args.prefill_url)
        warm = []
        for i in range(args.warmup_requests):
            t = time.monotonic()
            text = await single_request(ctl, args, parts, i, 16)
            warm.append({"secs": time.monotonic() - t, "text": text})
            print(f"warmup {i}: {warm[-1]['secs']:.2f}s {text!r}", flush=True)
        p1 = await get_metrics(ctl, args.prefill_url)
        warm_info = {
            "requests": warm,
            "prefill_hits": p1["pc_hits"] - p0["pc_hits"],
            "prefill_queries": p1["pc_queries"] - p0["pc_queries"],
        }
        (out_dir / "warmup.json").write_text(json.dumps(warm_info, indent=2))
        print(f"warmup prefix cache: {warm_info}", flush=True)

        results = []
        with (out_dir / "stairs.jsonl").open("a") as out:
            for bs in range(args.start, args.max_bs + 1, args.step):
                res = await run_stair(args, ctl, conns, bs, out)
                results.append(res)
                if res["errors_total"] > args.max_errors:
                    print(f"aborting: {res['last_error']}", flush=True)
                    break
        await call(conns, ("stop",))
        (out_dir / "results.json").write_text(json.dumps(results, indent=2))
        deadline = time.monotonic() + args.drain_timeout
        while time.monotonic() < deadline:
            m = await get_metrics(ctl, args.decode_url)
            if m["running"] + m["waiting"] == 0:
                break
            await asyncio.sleep(1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--served-model", default=None, help="request model name (default --model)")
    p.add_argument("--proxy-url", default=None, help="MooncakeConnector P/D proxy")
    p.add_argument("--parts-file", default=None, help="cached prompt token parts (JSON)")
    p.add_argument("--prefill-url", required=True)
    p.add_argument("--decode-url", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--prefix-tokens", type=int, default=81920)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--start", type=int, default=4)
    p.add_argument("--step", type=int, default=4)
    p.add_argument("--max-bs", type=int, default=256)
    p.add_argument("--settle-secs", type=float, default=3)
    p.add_argument("--window-secs", type=float, default=15)
    p.add_argument("--sample-secs", type=float, default=0.5)
    p.add_argument("--fill-timeout", type=float, default=600)
    p.add_argument("--drain-timeout", type=float, default=300)
    p.add_argument("--warmup-requests", type=int, default=2)
    p.add_argument("--client-procs", type=int, default=8)
    p.add_argument("--max-errors", type=int, default=20)
    p.add_argument(
        "--timeline",
        action="store_true",
        help="save per-token arrivals and request admissions per stair",
    )
    args = p.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / "driver_args.json").write_text(json.dumps(vars(args)))

    args.served_model = args.served_model or args.model
    parts_file = Path(args.parts_file) if args.parts_file else None
    if parts_file and parts_file.exists():
        args.parts = json.loads(parts_file.read_text())
        if len(args.parts["prefix"]) != args.prefix_tokens:
            raise SystemExit(f"{parts_file} has a {len(args.parts['prefix'])}-token prefix")
    else:
        args.parts = build_prompt_parts(args.model, args.prefix_tokens)
        if parts_file:
            parts_file.write_text(json.dumps(args.parts))
    cfg = {
        "parts": args.parts,
        "model": args.model,
        "served_model": args.served_model,
        "proxy_url": args.proxy_url,
        "prefill_url": args.prefill_url,
        "decode_url": args.decode_url,
        "max_tokens": args.max_tokens,
        "max_lanes": args.max_bs,
        "procs": args.client_procs,
        "timeline": args.timeline,
    }
    ctx = mp.get_context("spawn")
    conns, procs = [], []
    for wid in range(args.client_procs):
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=worker_main, args=(wid, child, cfg), daemon=True)
        proc.start()
        conns.append(parent)
        procs.append(proc)
    for c in conns:
        assert c.recv()[0] == "ready"
    try:
        asyncio.run(main_async(args, conns))
    finally:
        for proc in procs:
            proc.join(timeout=30)
            if proc.is_alive():
                proc.terminate()


if __name__ == "__main__":
    main()
