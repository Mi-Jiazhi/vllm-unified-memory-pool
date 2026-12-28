# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""P/D proxy for a Unified KV pair plus a standalone prefill node (P2).

Direct requests go P1 prefill -> D decode as in scripts3m/ukv_proxy.py.
Imported requests take three legs:
  1. P2 prefills the prompt (non-streaming, max_tokens=1, do_remote_decode)
     and returns its handoff: remote_* naming P2's blocks plus its warm pages.
  2. P1 imports it: do_remote_prefill with P2's remote_*, do_remote_decode for
     its own handoff, ukv_import with P2's handoff as ukv_import_handoff, and
     no unified_kv_handoff (that key would make P1 allocate like a consumer).
     P1 pulls every block from P2, recomputes the last token and hands off.
  3. D decodes from P1's handoff (streaming).

--import picks the path: none (all direct), all (all imported), followup
(the second and later requests of a session, by X-Dynamo-Session-ID or
X-Correlation-ID). X-PD-Route: direct|import overrides it per request.
"""

import argparse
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
# P2's handoff keys P1 must not inherit: P1 issues its own for D.
_P2_ONLY_KEYS = (
    "unified_kv_handoff",
    "prefill_request_id",
    "apc_restore",
    "ukv_export",
    "ukv_prompt_exported",
)
_PD_PARAMS = {
    "do_remote_decode": True,
    "do_remote_prefill": False,
    "remote_engine_id": None,
    "remote_block_ids": None,
    "remote_host": None,
    "remote_port": None,
}
_stats = {
    "direct": 0,
    "imported": 0,
    "p2_failures": 0,
    "p1_failures": 0,
    "missing_handoff": 0,
    "in_flight": 0,
}
_sessions_seen: set[str] = set()


def _new_client(base_url: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=None,
        base_url=base_url,
        limits=httpx.Limits(max_connections=None, max_keepalive_connections=None),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.p1 = _new_client(f"http://{global_args.p1}/v1")
    app.state.d = _new_client(f"http://{global_args.d}/v1")
    app.state.p2 = (
        _new_client(f"http://{global_args.p2}/v1") if global_args.p2 else None
    )
    yield
    for client in (app.state.p1, app.state.d, app.state.p2):
        if client is not None:
            await client.aclose()


app = FastAPI(lifespan=lifespan)


def _headers(request_id: str) -> dict:
    return {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
    }


def _one_token(req_data: dict, kv_transfer_params: dict) -> dict:
    payload = dict(req_data, kv_transfer_params=kv_transfer_params, stream=False)
    payload["max_tokens"] = 1
    if "max_completion_tokens" in payload:
        payload["max_completion_tokens"] = 1
    for key in ("stream_options", "min_tokens", "min_completion_tokens"):
        payload.pop(key, None)
    return payload


async def _post(client, api: str, payload: dict, request_id: str, leg: str) -> dict:
    response = await client.post(api, json=payload, headers=_headers(request_id))
    body = await response.aread()
    if response.is_error:
        _stats[f"{leg}_failures"] += 1
        print(
            f"{leg} request {request_id} failed: HTTP {response.status_code}: "
            f"{body[:400]!r}",
            flush=True,
        )
        response.raise_for_status()
    return json.loads(body)


def _require_handoff(params: dict, request_id: str, leg: str) -> None:
    missing = [key for key in _HANDOFF_KEYS if not params.get(key)]
    if missing:
        _stats["missing_handoff"] += 1
        raise RuntimeError(
            f"{leg} request {request_id} has no usable KV handoff: missing={missing!r}"
        )


def _import_params(p2_params: dict) -> dict:
    params = {k: v for k, v in p2_params.items() if k not in _P2_ONLY_KEYS}
    params.update(
        do_remote_prefill=True,
        do_remote_decode=True,
        ukv_import=True,
        ukv_import_handoff=p2_params["unified_kv_handoff"],
    )
    return params


def _wants_import(request: Request) -> bool:
    route = request.headers.get("x-pd-route")
    if route in ("direct", "import"):
        return route == "import" and request.app.state.p2 is not None
    if request.app.state.p2 is None or global_args.import_policy == "none":
        return False
    if global_args.import_policy == "all":
        return True
    session = request.headers.get("x-dynamo-session-id") or request.headers.get(
        "x-correlation-id"
    )
    if not session:
        return False
    seen = session in _sessions_seen
    _sessions_seen.add(session)
    return seen


async def _prefill(app, api: str, req_data: dict, request_id: str, log: dict):
    if log["imported"]:
        log["t_p2_start"] = time.time()
        p2_body = await _post(
            app.state.p2, api, _one_token(req_data, _PD_PARAMS), request_id, "p2"
        )
        p2_params = p2_body.get("kv_transfer_params") or {}
        _require_handoff(p2_params, request_id, "p2")
        log["t_p2_done"] = time.time()
        log["p2_prompt_tokens"] = (p2_body.get("usage") or {}).get("prompt_tokens")
        p1_params = _import_params(p2_params)
    else:
        p1_params = _PD_PARAMS
    log["t_p1_start"] = time.time()
    p1_body = await _post(
        app.state.p1, api, _one_token(req_data, p1_params), request_id, "p1"
    )
    params = p1_body.get("kv_transfer_params") or {}
    _require_handoff(params, request_id, "p1")
    log["t_p1_done"] = time.time()
    log["p1_prompt_tokens"] = (p1_body.get("usage") or {}).get("prompt_tokens")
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
    imported = _wants_import(request)
    _stats["imported" if imported else "direct"] += 1
    log = {
        "wall": time.time(),
        "request_id": request_id,
        "imported": imported,
        "session": request.headers.get("x-dynamo-session-id")
        or request.headers.get("x-correlation-id"),
        "api": api,
        "message_count": len(req_data.get("messages") or []),
    }
    _stats["in_flight"] += 1
    try:
        params = await _prefill(request.app, api, req_data, request_id, log)
    except Exception as exc:
        _stats["in_flight"] -= 1
        log["error"] = f"{type(exc).__name__}: {exc}"
        _write_log(log)
        raise
    decode_data = dict(req_data, kv_transfer_params=params)

    async def generate_stream():
        try:
            async with request.app.state.d.stream(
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


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle("/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle("/chat/completions", request)


@app.get("/healthcheck")
async def healthcheck():
    return JSONResponse(content={"status": "ok", **_stats})


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8192)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--p1", required=True, help="host:port of P1")
    parser.add_argument("--d", required=True, help="host:port of D")
    parser.add_argument("--p2", default=None, help="host:port of P2")
    parser.add_argument(
        "--import",
        dest="import_policy",
        choices=("none", "all", "followup"),
        default="none",
    )
    parser.add_argument("--inject-thinking-high", action="store_true")
    parser.add_argument("--request-log", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
