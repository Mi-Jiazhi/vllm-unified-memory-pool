# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PD proxy for the Unified KV (NIXL pull) deployment in the AgentX test.

Follows tests/v1/kv_connector/nixl_integration/toy_proxy_server.py: the prefill
leg runs non-streaming with max_tokens=1, its kv_transfer_params (including the
Unified KV handoff) are forwarded to the decode leg, which streams back. Local
additions match pd_proxy.py: SSE content type, DeepSeek-V4 thinking-high
injection and a per-request JSON log.

With --sticky-prefill, a session (X-Dynamo-Session-ID, else X-Correlation-ID)
stays on one P so its turns reuse that P's prefix cache: a subagent follows its
parent session (X-Dynamo-Parent-Session-ID), a new root session goes to the P
with the fewest sessions seen in the last --session-ttl seconds. Requests
without a session header, and D, stay round-robin. X-PD-Route: "<p>,<d>" pins
both legs (handshake warmup) and is not counted.

With --pair-decode, D i is the decoder co-located with P i (Unified KV peer
fetch reads the producer's pages over CUDA IPC, so a D can only take requests
its own host pair's P prefilled): every request decodes on its P's D.
"""

import argparse
import itertools
import json
import os
import time
import uuid
from contextlib import asynccontextmanager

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
_stats = {"prefill_failures": 0, "missing_handoff": 0, "in_flight": 0}


def _new_client(base_url: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=None,
        base_url=base_url,
        limits=httpx.Limits(
            max_connections=None,
            max_keepalive_connections=None,
            # Below vLLM's 5 s server-side idle timeout (VLLM_HTTP_TIMEOUT_KEEP_ALIVE):
            # reusing a connection the server is closing fails the POST with ReadError.
            keepalive_expiry=2.0,
        ),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.prefill = [
        _new_client(f"http://{host}:{port}/v1")
        for host, port in zip(global_args.prefiller_hosts, global_args.prefiller_ports)
    ]
    app.state.decode = [
        _new_client(f"http://{host}:{port}/v1")
        for host, port in zip(global_args.decoder_hosts, global_args.decoder_ports)
    ]
    app.state.prefill_iterator = itertools.cycle(range(len(app.state.prefill)))
    app.state.decode_iterator = itertools.cycle(range(len(app.state.decode)))
    yield
    for client in app.state.prefill + app.state.decode:
        await client.aclose()


app = FastAPI(lifespan=lifespan)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8192)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--prefiller-hosts", nargs="+", default=["127.0.0.1"])
    parser.add_argument("--prefiller-ports", type=int, nargs="+", default=[8100])
    parser.add_argument("--decoder-hosts", nargs="+", default=["127.0.0.1"])
    parser.add_argument("--decoder-ports", type=int, nargs="+", default=[8200])
    parser.add_argument("--inject-thinking-high", action="store_true")
    parser.add_argument("--request-log", type=str, default=None)
    parser.add_argument(
        "--no-require-unified-kv-handoff",
        action="store_true",
        help="native NIXL P/D: forward the handoff without the unified_kv_handoff key",
    )
    parser.add_argument("--sticky-prefill", action="store_true")
    parser.add_argument("--session-ttl", type=float, default=900.0)
    parser.add_argument("--pair-decode", action="store_true")
    args = parser.parse_args()
    if args.pair_decode and len(args.prefiller_ports) != len(args.decoder_ports):
        parser.error("--pair-decode needs one decoder per prefiller")
    return args


# session -> P index; session -> last request wall time.
_session_p: dict[str, int] = {}
_session_seen: dict[str, float] = {}


def _live_sessions(p_count: int, now: float) -> list[int]:
    counts = [0] * p_count
    for session, seen in _session_seen.items():
        if now - seen <= global_args.session_ttl:
            counts[_session_p[session]] += 1
    return counts


def _route(request: Request) -> tuple[int, int, str]:
    """(P index, D index, reason) for one request."""
    p, d, reason = _route_prefill(request)
    if global_args.pair_decode and reason != "pinned":
        d = p
    return p, d, reason


def _route_prefill(request: Request) -> tuple[int, int, str]:
    app = request.app
    pinned = request.headers.get("x-pd-route")
    if pinned:
        p, d = (int(v) for v in pinned.split(","))
        return p, d, "pinned"
    d = next(app.state.decode_iterator)
    session = request.headers.get("x-dynamo-session-id") or request.headers.get(
        "x-correlation-id"
    )
    if not global_args.sticky_prefill or not session:
        return next(app.state.prefill_iterator), d, "round_robin"
    now = time.time()
    reason = "sticky"
    if session not in _session_p:
        parent = request.headers.get("x-dynamo-parent-session-id")
        if parent in _session_p:
            _session_p[session] = _session_p[parent]
            reason = "parent"
        else:
            counts = _live_sessions(len(app.state.prefill), now)
            _session_p[session] = counts.index(min(counts))
            reason = "new"
    _session_seen[session] = now
    return _session_p[session], d, reason


def _headers(request_id: str) -> dict:
    return {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
    }


def _prefill_payload(req_data: dict) -> dict:
    payload = req_data.copy()
    payload["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    payload["stream"] = False
    payload["max_tokens"] = 1
    if "max_completion_tokens" in payload:
        payload["max_completion_tokens"] = 1
    payload.pop("stream_options", None)
    payload.pop("min_tokens", None)
    payload.pop("min_completion_tokens", None)
    return payload


def _write_request_log(
    api: str, req_data: dict, request_id: str, request: Request, route: tuple
) -> None:
    messages = req_data.get("messages") or []
    summary = {
        "wall": time.time(),
        "request_id": request_id,
        "session": request.headers.get("x-dynamo-session-id")
        or request.headers.get("x-correlation-id"),
        "parent_session": request.headers.get("x-dynamo-parent-session-id"),
        "prefill_index": route[0],
        "decode_index": route[1],
        "route": route[2],
        "api": api,
        "model": req_data.get("model"),
        "stream": req_data.get("stream"),
        "max_tokens": req_data.get("max_tokens"),
        "max_completion_tokens": req_data.get("max_completion_tokens"),
        "message_count": len(messages),
        "message_content_chars": sum(
            len(message.get("content") or "")
            for message in messages
            if isinstance(message, dict) and isinstance(message.get("content"), str)
        ),
        "chat_template_kwargs": req_data.get("chat_template_kwargs"),
    }
    with open(global_args.request_log, "a", encoding="utf-8") as sink:
        sink.write(json.dumps(summary, ensure_ascii=False) + "\n")


async def _prefill(client: httpx.AsyncClient, api: str, req_data: dict, request_id):
    response = await client.post(
        api, json=_prefill_payload(req_data), headers=_headers(request_id)
    )
    body = await response.aread()
    if response.is_error:
        _stats["prefill_failures"] += 1
        print(
            f"Prefill request {request_id} failed: HTTP {response.status_code}: "
            f"{body[:400]!r}",
            flush=True,
        )
        response.raise_for_status()
    params = response.json().get("kv_transfer_params") or {}
    required = _HANDOFF_KEYS
    if global_args.no_require_unified_kv_handoff:
        required = tuple(key for key in _HANDOFF_KEYS if key != "unified_kv_handoff")
    missing = [key for key in required if not params.get(key)]
    if missing:
        _stats["missing_handoff"] += 1
        raise RuntimeError(
            f"Prefill request {request_id} has no usable KV handoff: "
            f"missing={missing!r}"
        )
    return params


async def _handle(api: str, request: Request):
    req_data = await request.json()
    request_id = str(uuid.uuid4())
    if global_args.inject_thinking_high:
        kwargs = req_data.setdefault("chat_template_kwargs", {})
        kwargs["thinking"] = True
        kwargs["reasoning_effort"] = "high"
    route = _route(request)
    if global_args.request_log:
        _write_request_log(api, req_data, request_id, request, route)

    _stats["in_flight"] += 1
    try:
        params = await _prefill(
            request.app.state.prefill[route[0]], api, req_data, request_id
        )
    except Exception:
        _stats["in_flight"] -= 1
        raise
    decode_data = dict(req_data, kv_transfer_params=params)
    decode = request.app.state.decode[route[1]]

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
                async for chunk in response.aiter_bytes():
                    yield chunk
        finally:
            _stats["in_flight"] -= 1

    return StreamingResponse(generate_stream(), media_type="text/event-stream")


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle("/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle("/chat/completions", request)


@app.get("/healthcheck")
async def healthcheck():
    counts = _live_sessions(len(app.state.prefill), time.time())
    return JSONResponse(
        content={"status": "ok", **_stats, "live_sessions_per_prefill": counts}
    )


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
