# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PD proxy for the Unified KV (NIXL pull) deployment in the AgentX test.

Follows tests/v1/kv_connector/nixl_integration/toy_proxy_server.py: the prefill
leg runs non-streaming with max_tokens=1, its kv_transfer_params (including the
Unified KV handoff) are forwarded to the decode leg, which streams back. Local
additions match pd_proxy.py: SSE content type, DeepSeek-V4 thinking-high
injection and a per-request JSON log.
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
        limits=httpx.Limits(max_connections=None, max_keepalive_connections=None),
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
    app.state.prefill_iterator = itertools.cycle(app.state.prefill)
    app.state.decode_iterator = itertools.cycle(app.state.decode)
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
    return parser.parse_args()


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


def _write_request_log(api: str, req_data: dict, request_id: str) -> None:
    messages = req_data.get("messages") or []
    summary = {
        "wall": time.time(),
        "request_id": request_id,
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
    if global_args.request_log:
        _write_request_log(api, req_data, request_id)

    _stats["in_flight"] += 1
    try:
        params = await _prefill(
            next(request.app.state.prefill_iterator), api, req_data, request_id
        )
    except Exception:
        _stats["in_flight"] -= 1
        raise
    decode_data = dict(req_data, kv_transfer_params=params)
    decode = next(request.app.state.decode_iterator)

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
    return JSONResponse(content={"status": "ok", **_stats})


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
