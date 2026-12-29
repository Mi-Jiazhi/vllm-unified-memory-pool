# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PD proxy speaking the MooncakeConnector bootstrap protocol.

Ported from vllm/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py:
the router assigns a ``transfer_id``, fires the prefill request in the background
and streams the decode request at the same time, passing the prefiller's
bootstrap address and engine id so D pulls KV directly from P. Local additions:
SSE content type, optional DeepSeek-V4 thinking-high injection and a per-request
JSON log.
"""

import argparse
import asyncio
import itertools
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Fire-and-forget prefill tasks must stay referenced until they finish.
_background_tasks: set[asyncio.Task] = set()


def _new_client(base_url: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=None,
        base_url=base_url,
        limits=httpx.Limits(
            max_connections=None,
            max_keepalive_connections=None,
        ),
    )


def prefiller_cycle(prefill_clients: list[dict]):
    while True:
        for prefill_client in prefill_clients:
            for dp_rank in range(prefill_client["dp_size"]):
                yield prefill_client, dp_rank


async def get_prefiller_info(prefill_clients: list[dict], ready: asyncio.Event):
    """Resolve each prefiller's per-DP-rank engine id from its bootstrap server."""
    for prefill_client in prefill_clients:
        while True:
            try:
                response = await prefill_client["client"].get(
                    f"http://{prefill_client['host']}:{prefill_client['port']}/health"
                )
                response.raise_for_status()
                response = await prefill_client["client"].get(
                    prefill_client["bootstrap_addr"] + "/query"
                )
                response.raise_for_status()
                data = response.json()
                break
            except Exception:
                await asyncio.sleep(1)

        for dp_rank, dp_entry in data.items():
            prefill_client["dp_engine_id"][int(dp_rank)] = dp_entry["engine_id"]
        prefill_client["dp_size"] = len(data)
        print(
            f"Inited prefiller {prefill_client['host']}:{prefill_client['port']} "
            f"bootstrap={prefill_client['bootstrap_addr']} "
            f"dp_engine_id={prefill_client['dp_engine_id']}",
            flush=True,
        )

    ready.set()
    print("All prefiller instances are ready.", flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager to handle startup and shutdown events."""
    app.state.prefill_clients = []
    app.state.decode_clients = []
    app.state.ready = asyncio.Event()

    for i, ((host, port), bootstrap_port) in enumerate(
        zip(global_args.prefiller_instances, global_args.prefiller_bootstrap_ports)
    ):
        app.state.prefill_clients.append(
            {
                "client": _new_client(f"http://{host}:{port}/v1"),
                "host": host,
                "port": port,
                "id": i,
                "bootstrap_addr": f"http://{host}:{bootstrap_port}",
                "dp_engine_id": {},
                "dp_size": 0,
            }
        )

    for i, (host, port) in enumerate(global_args.decoder_instances):
        app.state.decode_clients.append(
            {
                "client": _new_client(f"http://{host}:{port}/v1"),
                "host": host,
                "port": port,
                "id": i,
            }
        )

    info_task = asyncio.create_task(
        get_prefiller_info(app.state.prefill_clients, app.state.ready)
    )
    app.state.prefill_iterator = prefiller_cycle(app.state.prefill_clients)
    app.state.decode_iterator = itertools.cycle(range(len(app.state.decode_clients)))

    print(
        f"Initialized {len(app.state.prefill_clients)} prefill clients "
        f"and {len(app.state.decode_clients)} decode clients.",
        flush=True,
    )

    yield

    info_task.cancel()
    for client_info in app.state.prefill_clients:
        await client_info["client"].aclose()

    for client_info in app.state.decode_clients:
        await client_info["client"].aclose()


app = FastAPI(lifespan=lifespan)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--port", type=int, default=8000)
    # Always use 127.0.0.1 as localhost binds to IPv6 which is blocked on CI
    parser.add_argument("--host", type=str, default="127.0.0.1")

    parser.add_argument(
        "--prefiller-hosts",
        "--prefiller-host",
        type=str,
        nargs="+",
        default=["localhost"],
    )
    parser.add_argument(
        "--prefiller-ports", "--prefiller-port", type=int, nargs="+", default=[8100]
    )
    parser.add_argument(
        "--prefiller-bootstrap-ports",
        "--prefiller-bootstrap-port",
        type=int,
        nargs="+",
        default=None,
        help="Mooncake bootstrap port per prefiller (VLLM_MOONCAKE_BOOTSTRAP_PORT, default 8998).",
    )
    parser.add_argument(
        "--decoder-hosts", "--decoder-host", type=str, nargs="+", default=["localhost"]
    )
    parser.add_argument(
        "--decoder-ports", "--decoder-port", type=int, nargs="+", default=[8200]
    )
    parser.add_argument(
        "--inject-thinking-high",
        action="store_true",
        help="Inject DeepSeek-V4 thinking=true and reasoning_effort=high into every request.",
    )
    parser.add_argument(
        "--request-log",
        type=str,
        default=None,
        help="Append one JSON summary per incoming request for workload verification.",
    )

    args = parser.parse_args()

    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        raise ValueError(
            "Number of prefiller hosts must match number of prefiller ports"
        )
    if args.prefiller_bootstrap_ports is None:
        args.prefiller_bootstrap_ports = [8998] * len(args.prefiller_ports)
    if len(args.prefiller_bootstrap_ports) != len(args.prefiller_ports):
        raise ValueError(
            "Number of prefiller bootstrap ports must match number of prefiller ports"
        )
    if len(args.decoder_hosts) != len(args.decoder_ports):
        raise ValueError("Number of decoder hosts must match number of decoder ports")

    args.prefiller_instances = list(zip(args.prefiller_hosts, args.prefiller_ports))
    args.decoder_instances = list(zip(args.decoder_hosts, args.decoder_ports))

    return args


def get_next_client(app, service_type: str):
    """Return ``(client_info, dp_rank)`` for prefill, ``client_info`` for decode."""
    if service_type == "prefill":
        return next(app.state.prefill_iterator)
    if service_type == "decode":
        client_idx = next(app.state.decode_iterator)
        return app.state.decode_clients[client_idx]
    raise ValueError(f"Unknown service type: {service_type}")


def build_prefill_payload(req_data: dict, transfer_id: str) -> dict:
    payload = req_data.copy()
    payload["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "transfer_id": transfer_id,
    }
    payload["stream"] = False
    payload["max_tokens"] = 1
    if "max_completion_tokens" in payload:
        payload["max_completion_tokens"] = 1
    payload.pop("stream_options", None)
    # min_tokens > max_tokens=1 is rejected by P; D keeps the original values.
    payload.pop("min_tokens", None)
    payload.pop("min_completion_tokens", None)
    return payload


def build_decode_payload(
    req_data: dict, prefill_client_info: dict, prefill_dp_rank: int, transfer_id: str
) -> dict:
    payload = req_data.copy()
    payload["kv_transfer_params"] = {
        "do_remote_decode": False,
        "do_remote_prefill": True,
        "remote_bootstrap_addr": prefill_client_info["bootstrap_addr"],
        "remote_engine_id": prefill_client_info["dp_engine_id"][prefill_dp_rank],
        "transfer_id": transfer_id,
    }
    return payload


async def send_prefill_request(
    client_info: dict, dp_rank: int, endpoint: str, payload: dict, request_id: str
):
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
        "X-data-parallel-rank": str(dp_rank),
    }
    response = await client_info["client"].post(endpoint, json=payload, headers=headers)
    if response.is_error:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")


def _on_prefill_done(task: asyncio.Task, request_id: str) -> None:
    _background_tasks.discard(task)
    if task.cancelled():
        print(f"Prefill request {request_id} cancelled", flush=True)
        return
    exc = task.exception()
    if exc is not None:
        print(f"Prefill request {request_id} failed: {exc!r}", flush=True)


async def stream_service_response(
    client_info: dict, endpoint: str, payload: dict, request_id: str
):
    """Asynchronously stream response from a service using a client from the pool."""
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
    }

    async with client_info["client"].stream(
        "POST", endpoint, json=payload, headers=headers
    ) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            yield chunk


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


async def _handle_completions(api: str, request: Request):
    if not request.app.state.ready.is_set():
        raise HTTPException(status_code=503, detail="Prefiller bootstrap not ready")

    try:
        req_data = await request.json()
        request_id = str(uuid.uuid4())
        transfer_id = f"xfer-{request_id}"
        if global_args.inject_thinking_high:
            chat_template_kwargs = req_data.setdefault("chat_template_kwargs", {})
            chat_template_kwargs["thinking"] = True
            chat_template_kwargs["reasoning_effort"] = "high"
        if global_args.request_log:
            _write_request_log(api, req_data, request_id)

        prefill_client_info, prefill_dp_rank = get_next_client(request.app, "prefill")
        decode_client_info = get_next_client(request.app, "decode")
        prefill_payload = build_prefill_payload(req_data, transfer_id)
        decode_payload = build_decode_payload(
            req_data, prefill_client_info, prefill_dp_rank, transfer_id
        )

        prefill_task = asyncio.create_task(
            send_prefill_request(
                prefill_client_info, prefill_dp_rank, api, prefill_payload, request_id
            )
        )
        _background_tasks.add(prefill_task)
        prefill_task.add_done_callback(
            lambda task: _on_prefill_done(task, request_id)
        )

        async def generate_stream():
            async for chunk in stream_service_response(
                decode_client_info, api, decode_payload, request_id=request_id
            ):
                yield chunk

        # PATCH (local copy only, upstream hardcodes "application/json"):
        # EvalScope's perf client only treats a reply as streaming when the
        # Content-Type header contains "text/event-stream"
        # (evalscope/perf/plugin/api/default_api.py:165). With the upstream
        # value it falls back to the non-streaming branch, which assigns the
        # whole request duration to the first-token latency and makes the
        # per-output-token time collapse to 0 — i.e. both headline metrics
        # would be garbage.
        return StreamingResponse(generate_stream(), media_type="text/event-stream")

    except Exception as e:
        import sys
        import traceback

        exc_info = sys.exc_info()
        print(f"Error occurred in disagg prefill proxy server - {api} endpoint")
        print(e)
        print("".join(traceback.format_exception(*exc_info)))
        raise


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle_completions("/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle_completions("/chat/completions", request)


@app.get("/healthcheck")
async def healthcheck(request: Request):
    """Report ready only after every prefiller's bootstrap engine id is known."""
    ready = request.app.state.ready.is_set()
    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status": "ok" if ready else "waiting_for_prefiller_bootstrap",
            "prefill_instances": len(request.app.state.prefill_clients),
            "decode_instances": len(request.app.state.decode_clients),
            "pending_prefill_tasks": len(_background_tasks),
        },
    )


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
