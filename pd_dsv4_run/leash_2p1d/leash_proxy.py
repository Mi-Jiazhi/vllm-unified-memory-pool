# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LEASH P/D proxy for a Unified KV deployment with a standalone prefill node.

Topology: one lender P (Unified KV producer, lends its pool to the paired D)
plus free Ps that lend nothing. Every decode goes through the lender's
handoff, so a request routed to a free P is relayed: the free P computes the
prompt and writes it to the shared store, then the lender loads it (a store
hit up to the last block), computes the remainder and hands off to D.

Routing (DESIGN_LEASH.html §2.4-2.5), per request:
  rho = prefix / tail, where prefix is the longest prompt prefix this session
  (or its parent) sent before and tail the rest, both in estimated tokens.
  Policies:
    lender  every request on the lender (1P1D baseline).
    rr      alternate lender / free Ps.
    lwg     least expected wait over the free Ps and the lender if its
            ledger fits the request now (the load baseline).
    ftg     rho > theta -> free P; else the lender if its ledger fits,
            else a free P (LEASH).
The lender's ledger headroom is polled from its /metrics (leash gauges); the
request's own reservation and those sent since the last poll are added here.

Follows ukv_proxy.py for the P/D legs (non-streaming max_tokens=1 prefill,
kv_transfer_params forwarded to the streaming decode) and logs one JSON line
per request with the routing inputs and per-leg timestamps.
"""

import argparse
import asyncio
import hashlib
import itertools
import json
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

_HANDOFF_KEYS = (
    "do_remote_prefill",
    "remote_engine_id",
    "remote_request_id",
    "remote_host",
    "remote_port",
    "remote_block_ids",
    "unified_kv_handoff",
)
_stats = {
    "prefill_failures": 0,
    "relay_failures": 0,
    "missing_handoff": 0,
    "in_flight": 0,
    "routed": {},
}
_GAUGE_RE = re.compile(r"^(vllm:leash_[a-z_]+)\{[^}]*\}\s+([-0-9.e+]+)$")


def _new_client(base_url: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=None,
        base_url=base_url,
        limits=httpx.Limits(max_connections=None, max_keepalive_connections=None),
    )


@dataclass
class Prefiller:
    name: str
    kind: str
    client: httpx.AsyncClient
    metrics_url: str
    tput: float
    # request id -> (estimated tail tokens, estimated prompt tokens)
    legs: dict[str, tuple[int, int]] = field(default_factory=dict)
    # session -> last wall time it was prefilled here (free P local cache).
    sessions: dict[str, float] = field(default_factory=dict)
    gauges: dict[str, float] = field(default_factory=dict)
    gauges_wall: float = 0.0
    # Prompt tokens of the legs sent after the last gauge poll.
    sent_since_poll: dict[str, int] = field(default_factory=dict)

    def backlog_tokens(self) -> int:
        return sum(tail for tail, _ in self.legs.values())

    def est_wait(self, tail: int, prefix: int, session: str | None) -> float:
        wait = (self.backlog_tokens() + tail) / self.tput
        local = session is not None and (
            time.time() - self.sessions.get(session, -1e9) <= global_args.session_ttl
        )
        if prefix > 0 and not (self.kind == "free" and local):
            wait += global_args.load_ctrl_s
        return wait


@dataclass
class SessionPrompt:
    digests: list[bytes]
    cum_chars: list[int]
    wall: float


_sessions: dict[str, SessionPrompt] = {}
# Characters per prompt token, refined from the prefill responses.
_chars_per_token = [3.4]


def _message_digests(messages: list) -> tuple[list[bytes], list[int]]:
    digests, cum, total = [], [0], 0
    for message in messages:
        text = json.dumps(message, sort_keys=True, ensure_ascii=False)
        digests.append(hashlib.blake2b(text.encode(), digest_size=16).digest())
        total += len(text)
        cum.append(total)
    return digests, cum


def _prefix_chars(digests: list[bytes], cum: list[int], keys: list[str]) -> int:
    best = 0
    for key in keys:
        known = _sessions.get(key)
        if known is None:
            continue
        n = 0
        for a, b in zip(known.digests, digests):
            if a != b:
                break
            n += 1
        best = max(best, cum[n])
    return best


def _estimate(req_data: dict, request: Request) -> dict:
    """Routing inputs: estimated prompt / prefix / tail tokens and rho."""
    session = request.headers.get("x-dynamo-session-id") or request.headers.get(
        "x-correlation-id"
    )
    parent = request.headers.get("x-dynamo-parent-session-id")
    messages = req_data.get("messages")
    if not isinstance(messages, list):
        messages = [{"prompt": req_data.get("prompt")}]
    digests, cum = _message_digests(messages)
    keys = [k for k in (session, parent) if k]
    prefix_chars = _prefix_chars(digests, cum, keys)
    if session:
        _sessions[session] = SessionPrompt(digests, cum, time.time())
    cpt = _chars_per_token[0]
    prompt = max(1, int(cum[-1] / cpt))
    prefix = min(prompt - 1, int(prefix_chars / cpt))
    tail = max(1, prompt - prefix)
    return {
        "session": session,
        "parent": parent,
        "prompt_chars": cum[-1],
        "est_prompt": prompt,
        "est_prefix": prefix,
        "est_tail": tail,
        "rho": prefix / tail,
    }


def _lender_fits(lender: Prefiller, est: dict) -> tuple[bool, float | None]:
    """Routing-time ledger check against the lender's polled headroom."""
    if not lender.gauges.get("vllm:leash_enabled"):
        return True, None
    headroom = lender.gauges["vllm:leash_headroom_tokens"]
    unadmitted = lender.gauges.get("vllm:leash_unadmitted_tokens", 0.0)
    pending = unadmitted + sum(lender.sent_since_poll.values())
    return pending + est["est_prompt"] <= headroom, headroom - pending


def _route(app, est: dict, pinned: str | None) -> tuple[Prefiller, str]:
    lender: Prefiller = app.state.lender
    frees: list[Prefiller] = app.state.frees
    policy = global_args.policy
    if pinned is not None:
        return app.state.by_name[pinned], "pinned"
    if not frees or policy == "lender":
        return lender, "lender_only"
    session, prefix, tail = est["session"], est["est_prefix"], est["est_tail"]
    best_free = min(frees, key=lambda p: p.est_wait(tail, prefix, session))
    if policy == "rr":
        return next(app.state.rr), "round_robin"
    fits, est["lender_slack"] = _lender_fits(lender, est)
    if policy == "lwg":
        if fits and lender.est_wait(tail, prefix, session) <= best_free.est_wait(
            tail, prefix, session
        ):
            return lender, "least_wait"
        return best_free, "least_wait" if fits else "ledger_full"
    if est["rho"] > global_args.theta:
        return best_free, "intensity"
    if fits:
        return lender, "light"
    return best_free, "ledger_full"


def _headers(request_id: str) -> dict:
    return {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
    }


def _one_token(req_data: dict, kv_transfer_params: dict | None) -> dict:
    payload = req_data.copy()
    if kv_transfer_params is None:
        payload.pop("kv_transfer_params", None)
    else:
        payload["kv_transfer_params"] = kv_transfer_params
    payload["stream"] = False
    payload["max_tokens"] = 1
    if "max_completion_tokens" in payload:
        payload["max_completion_tokens"] = 1
    payload.pop("stream_options", None)
    payload.pop("min_tokens", None)
    payload.pop("min_completion_tokens", None)
    return payload


_PD_PARAMS = {
    "do_remote_decode": True,
    "do_remote_prefill": False,
    "remote_engine_id": None,
    "remote_block_ids": None,
    "remote_host": None,
    "remote_port": None,
}


async def _post_one_token(
    client: httpx.AsyncClient, api: str, payload: dict, request_id: str
) -> dict:
    response = await client.post(api, json=payload, headers=_headers(request_id))
    body = await response.aread()
    if response.is_error:
        print(
            f"Prefill request {request_id} failed: HTTP {response.status_code}: "
            f"{body[:400]!r}",
            flush=True,
        )
        response.raise_for_status()
    return response.json()


def _learn_chars_per_token(est: dict, body: dict) -> None:
    tokens = (body.get("usage") or {}).get("prompt_tokens")
    if tokens:
        sample = est["prompt_chars"] / tokens
        _chars_per_token[0] = 0.9 * _chars_per_token[0] + 0.1 * sample
        est["prompt_tokens"] = tokens


async def _leg(p: Prefiller, coro, request_id: str, tail: int, prompt: int):
    p.legs[request_id] = (tail, prompt)
    if p.kind == "lender":
        p.sent_since_poll[request_id] = prompt
    try:
        return await coro
    finally:
        p.legs.pop(request_id, None)
        p.sent_since_poll.pop(request_id, None)


async def _prefill(app, api: str, req_data: dict, request_id: str, route, est, log):
    target: Prefiller = route
    lender: Prefiller = app.state.lender
    if target.kind == "free":
        log["t_free_start"] = time.time()
        try:
            body = await _leg(
                target,
                _post_one_token(
                    target.client,
                    api,
                    _one_token(req_data, global_args.free_kv_params),
                    f"{request_id}-relay",
                ),
                request_id,
                est["est_tail"],
                est["est_prompt"],
            )
        except Exception:
            _stats["relay_failures"] += 1
            raise
        _learn_chars_per_token(est, body)
        if est["session"]:
            target.sessions[est["session"]] = time.time()
        log["t_free_done"] = time.time()
        if global_args.relay_delay_s > 0:
            await asyncio.sleep(global_args.relay_delay_s)
        relay_tail = min(est["est_tail"], global_args.relay_tail_tokens)
    else:
        relay_tail = est["est_tail"]
    log["t_lender_start"] = time.time()
    try:
        body = await _leg(
            lender,
            _post_one_token(
                lender.client, api, _one_token(req_data, _PD_PARAMS), request_id
            ),
            request_id,
            relay_tail,
            est["est_prompt"],
        )
    except Exception:
        _stats["prefill_failures"] += 1
        raise
    log["t_lender_done"] = time.time()
    if target.kind == "lender":
        _learn_chars_per_token(est, body)
    params = body.get("kv_transfer_params") or {}
    missing = [key for key in _HANDOFF_KEYS if not params.get(key)]
    if missing:
        _stats["missing_handoff"] += 1
        raise RuntimeError(
            f"Prefill request {request_id} has no usable KV handoff: "
            f"missing={missing!r}"
        )
    return params


def _write_log(record: dict) -> None:
    if global_args.request_log:
        with open(global_args.request_log, "a", encoding="utf-8") as sink:
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")


async def _handle(api: str, request: Request):
    req_data = await request.json()
    request_id = str(uuid.uuid4())
    if global_args.inject_thinking_high:
        kwargs = req_data.setdefault("chat_template_kwargs", {})
        kwargs["thinking"] = True
        kwargs["reasoning_effort"] = "high"
    app = request.app
    est = _estimate(req_data, request)
    target, reason = _route(app, est, request.headers.get("x-pd-route"))
    _stats["routed"][target.name] = _stats["routed"].get(target.name, 0) + 1
    log = {
        "wall": time.time(),
        "request_id": request_id,
        "prefill": target.name,
        "route": reason,
        "api": api,
        "message_count": len(req_data.get("messages") or []),
        "lender_backlog": app.state.lender.backlog_tokens(),
        **est,
    }
    _stats["in_flight"] += 1
    try:
        params = await _prefill(app, api, req_data, request_id, target, est, log)
    except Exception as exc:
        _stats["in_flight"] -= 1
        log["error"] = f"{type(exc).__name__}: {exc}"
        _write_log(log)
        raise
    decode_data = dict(req_data, kv_transfer_params=params)
    decode = app.state.decode

    async def generate_stream():
        try:
            async with decode.stream(
                "POST", api, json=decode_data, headers=_headers(request_id)
            ) as response:
                if response.is_error:
                    body = await response.aread()
                    print(
                        f"Decode request {request_id} failed: HTTP "
                        f"{response.status_code}: {body[:400]!r}",
                        flush=True,
                    )
                response.raise_for_status()
                first = True
                async for chunk in response.aiter_bytes():
                    if first:
                        log["t_first_chunk"] = time.time()
                        first = False
                    yield chunk
        finally:
            _stats["in_flight"] -= 1
            log["t_done"] = time.time()
            _write_log(log)

    return StreamingResponse(generate_stream(), media_type="text/event-stream")


async def _poll_gauges(p: Prefiller) -> None:
    opener = httpx.AsyncClient(timeout=5.0)
    while True:
        try:
            sent = dict(p.sent_since_poll)
            text = (await opener.get(p.metrics_url)).text
            gauges = {}
            for line in text.splitlines():
                m = _GAUGE_RE.match(line)
                if m:
                    gauges[m.group(1)] = gauges.get(m.group(1), 0.0) + float(m.group(2))
            p.gauges, p.gauges_wall = gauges, time.time()
            for key in sent:
                p.sent_since_poll.pop(key, None)
        except Exception as exc:  # noqa: BLE001 - keep polling
            print(f"gauge poll of {p.name} failed: {exc}", flush=True)
        await asyncio.sleep(global_args.poll_s)


@asynccontextmanager
async def lifespan(app: FastAPI):
    lender = Prefiller(
        "lender",
        "lender",
        _new_client(f"http://{global_args.lender}/v1"),
        f"http://{global_args.lender}/metrics",
        global_args.lender_tput,
    )
    frees = [
        Prefiller(
            f"free{i}",
            "free",
            _new_client(f"http://{addr}/v1"),
            f"http://{addr}/metrics",
            global_args.free_tput,
        )
        for i, addr in enumerate(global_args.free)
    ]
    app.state.lender, app.state.frees = lender, frees
    app.state.by_name = {p.name: p for p in [lender, *frees]}
    app.state.rr = itertools.cycle([lender, *frees])
    app.state.decode = _new_client(f"http://{global_args.decoder}/v1")
    poller = asyncio.create_task(_poll_gauges(lender))
    yield
    poller.cancel()
    for client in [lender.client, *(p.client for p in frees), app.state.decode]:
        await client.aclose()


app = FastAPI(lifespan=lifespan)


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle("/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle("/chat/completions", request)


@app.get("/healthcheck")
async def healthcheck():
    lender = app.state.lender
    return JSONResponse(
        content={
            "status": "ok",
            **_stats,
            "chars_per_token": _chars_per_token[0],
            "lender_gauges": lender.gauges,
            "backlog": {p.name: p.backlog_tokens() for p in [lender, *app.state.frees]},
        }
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8192)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--lender", required=True, help="host:port of the lender P")
    parser.add_argument("--decoder", required=True, help="host:port of its D")
    parser.add_argument("--free", nargs="*", default=[], help="host:port of free Ps")
    parser.add_argument(
        "--policy", choices=("lender", "rr", "lwg", "ftg"), default="lender"
    )
    parser.add_argument("--theta", type=float, default=10.0)
    parser.add_argument("--lender-tput", type=float, default=4400.0)
    parser.add_argument("--free-tput", type=float, default=4400.0)
    parser.add_argument("--load-ctrl-s", type=float, default=6.0)
    parser.add_argument("--session-ttl", type=float, default=900.0)
    parser.add_argument("--poll-s", type=float, default=0.5)
    parser.add_argument(
        "--relay-tail-tokens",
        type=int,
        default=256,
        help="lender work of a relayed request, for the expected-wait estimate",
    )
    parser.add_argument("--relay-delay-s", type=float, default=0.0)
    parser.add_argument(
        "--free-kv-params",
        type=json.loads,
        default=None,
        help="kv_transfer_params JSON for the free P leg (default: none)",
    )
    parser.add_argument("--inject-thinking-high", action="store_true")
    parser.add_argument("--request-log", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
