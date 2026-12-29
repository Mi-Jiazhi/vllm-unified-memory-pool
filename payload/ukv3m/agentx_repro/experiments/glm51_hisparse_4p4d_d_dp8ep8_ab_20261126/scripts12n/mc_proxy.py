# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PD proxy speaking the MooncakeConnector bootstrap protocol.

Ported from vllm/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py:
the router assigns a ``transfer_id``, fires the prefill request in the background
and streams the decode request at the same time, passing the prefiller's
bootstrap address and engine id so D pulls KV directly from P. Local additions:
SSE content type, optional DeepSeek-V4 thinking-high injection, a per-request
JSON log, session-sticky prefill routing (``--prefill-routing session``) and
load-aware decode routing (``--decode-routing least_loaded``).

12-node copy of /dockerdata/pd_swe_perf_run2/proxy/pd_proxy.py (28.12.25.181):
``X-PD-Route: "<p>,<d>"`` pins both legs (handshake warmup, smoke) without
pinning a session, and the request log also carries the P / D indexes, the
session and the routing reason for analyze_12n.py.

``--pd-protocol nixl`` (NixlConnector): no bootstrap server; P runs the
request to its first token and returns ``kv_transfer_params``, which the
decode request then carries so D reads the KV from P. Both legs are still
routed on arrival, so D's in-flight bytes include requests still in prefill.
"""

import argparse
import asyncio
import collections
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
            # Below vLLM's 5 s server-side idle timeout (VLLM_HTTP_TIMEOUT_KEEP_ALIVE):
            # reusing a connection the server is closing fails the POST with ReadError.
            keepalive_expiry=2.0,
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
                if global_args.pd_protocol == "nixl":
                    data = {
                        str(r): {"engine_id": None}
                        for r in range(global_args.prefiller_dp_size)
                    }
                    break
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
    # Keyed by (prefill client id, dp rank).
    app.state.prefill_inflight = collections.Counter()
    app.state.prefill_sessions = collections.Counter()
    app.state.session_prefill = {}
    # Keyed by decode client id: open decode streams and the request bytes they carry.
    app.state.decode_inflight = collections.Counter()
    app.state.decode_inflight_bytes = collections.Counter()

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
        "--prefiller-dp-size",
        type=int,
        default=1,
        help="Number of DP ranks per prefiller instance when --pd-protocol nixl.",
    )
    parser.add_argument(
        "--decoder-hosts", "--decoder-host", type=str, nargs="+", default=["localhost"]
    )
    parser.add_argument(
        "--decoder-ports", "--decoder-port", type=int, nargs="+", default=[8200]
    )
    parser.add_argument(
        "--pd-protocol",
        choices=("mooncake", "nixl"),
        default="mooncake",
        help="mooncake: P and D at once, D pulls from P's bootstrap; nixl: P first, then D "
        "with P's kv_transfer_params.",
    )
    parser.add_argument(
        "--inject-thinking-high",
        action="store_true",
        help="Inject DeepSeek-V4 thinking=true and reasoning_effort=high into every request.",
    )
    parser.add_argument(
        "--chat-template-kwargs",
        type=json.loads,
        default=None,
        help="JSON object merged into every request's chat_template_kwargs.",
    )
    parser.add_argument(
        "--request-log",
        type=str,
        default=None,
        help="Append one JSON summary per incoming request for workload verification.",
    )
    parser.add_argument(
        "--handoff-log",
        type=str,
        default=None,
        help="Append per-request handoff events: when P's prefill response returns "
        "(p_done) and when D's stream ends with its first-chunk time (d_end).",
    )
    parser.add_argument(
        "--prefill-routing",
        choices=("round_robin", "session"),
        default="round_robin",
        help="session: pin all requests sharing a --session-header value to one prefiller so "
        "multi-turn prefixes stay in that prefiller's cache; a new session goes to the "
        "prefiller with the fewest in-flight prefill requests (then fewest sessions).",
    )
    parser.add_argument(
        "--session-header",
        default="X-Correlation-ID",
        help="Request header identifying a conversation (AIPerf sends X-Correlation-ID).",
    )
    parser.add_argument(
        "--decode-routing",
        choices=("round_robin", "least_loaded"),
        default="round_robin",
        help="least_loaded: send each request to the decoder whose open streams carry the fewest "
        "request bytes (then fewest streams). D reserves KV for the whole prompt on arrival, so "
        "request size tracks the KV a decoder has committed.",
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


def pick_decoder(app) -> dict:
    """Return the decode client under ``--decode-routing``."""
    if global_args.decode_routing == "round_robin":
        return get_next_client(app, "decode")
    return min(
        app.state.decode_clients,
        key=lambda c: (
            app.state.decode_inflight_bytes[c["id"]],
            app.state.decode_inflight[c["id"]],
            c["id"],
        ),
    )


def pick_prefiller(app, session_id: str | None) -> tuple[dict, int, str]:
    """Return ``(client_info, dp_rank, reason)`` for a prefill under ``--prefill-routing``.

    Requests without a session id are balanced by load but not pinned.
    """
    if global_args.prefill_routing == "round_robin":
        return (*get_next_client(app, "prefill"), "round_robin")
    pinned = app.state.session_prefill.get(session_id) if session_id else None
    if pinned is not None:
        return (*pinned, "sticky")
    targets = [
        (client, dp_rank)
        for client in app.state.prefill_clients
        for dp_rank in range(client["dp_size"])
    ]
    target = min(
        targets,
        key=lambda t: (
            app.state.prefill_inflight[(t[0]["id"], t[1])],
            app.state.prefill_sessions[(t[0]["id"], t[1])],
            t[0]["id"],
            t[1],
        ),
    )
    if session_id:
        app.state.session_prefill[session_id] = target
        app.state.prefill_sessions[(target[0]["id"], target[1])] += 1
    return (*target, "new" if session_id else "unpinned")


def build_prefill_payload(req_data: dict, transfer_id: str) -> dict:
    payload = req_data.copy()
    if global_args.pd_protocol == "nixl":
        payload["kv_transfer_params"] = {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "remote_engine_id": None,
            "remote_block_ids": None,
            "remote_host": None,
            "remote_port": None,
        }
    else:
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


def _write_handoff_event(event: dict) -> None:
    with open(global_args.handoff_log, "a", encoding="utf-8") as sink:
        sink.write(json.dumps(event, ensure_ascii=False) + "\n")


async def send_prefill_request(
    client_info: dict, dp_rank: int, endpoint: str, payload: dict, request_id: str
) -> dict | None:
    """POST the prefill leg; return P's ``kv_transfer_params`` (None when absent)."""
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
        "X-data-parallel-rank": str(dp_rank),
    }
    response = await client_info["client"].post(endpoint, json=payload, headers=headers)
    if global_args.handoff_log:
        _write_handoff_event(
            {
                "event": "p_done",
                "request_id": request_id,
                "t": time.time(),
                "status": response.status_code,
            }
        )
    if response.is_error:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
    return response.json().get("kv_transfer_params")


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


def _write_request_log(
    api: str,
    req_data: dict,
    request_id: str,
    session_id: str | None,
    prefill: str,
    decode: str,
    request_bytes: int,
    route: tuple,
) -> None:
    messages = req_data.get("messages") or []
    summary = {
        "wall": time.time(),
        "request_id": request_id,
        "session_id": session_id,
        "session": session_id,
        "parent_session": None,
        "prefill_index": route[0],
        "decode_index": route[1],
        "route": route[2],
        "prefill": prefill,
        "decode": decode,
        "request_bytes": request_bytes,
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
        request_bytes = len(await request.body())
        request_id = str(uuid.uuid4())
        transfer_id = f"xfer-{request_id}"
        if global_args.inject_thinking_high:
            chat_template_kwargs = req_data.setdefault("chat_template_kwargs", {})
            chat_template_kwargs["thinking"] = True
            chat_template_kwargs["reasoning_effort"] = "high"
        if global_args.chat_template_kwargs:
            req_data.setdefault("chat_template_kwargs", {}).update(global_args.chat_template_kwargs)

        app = request.app
        session_id = request.headers.get(global_args.session_header)
        pinned_route = request.headers.get("x-pd-route")
        if pinned_route:
            p_spec, d_spec = pinned_route.split(",")
            if ":" in p_spec:
                p_idx_s, dp_s = p_spec.split(":", 1)
                p_index, prefill_dp_rank = int(p_idx_s), int(dp_s)
            else:
                p_index, prefill_dp_rank = int(p_spec), 0
            d_index = int(d_spec)
            prefill_client_info, reason = app.state.prefill_clients[p_index], "pinned"
            decode_client_info = app.state.decode_clients[d_index]
        else:
            prefill_client_info, prefill_dp_rank, reason = pick_prefiller(app, session_id)
            decode_client_info = pick_decoder(app)
        if global_args.request_log:
            _write_request_log(
                api,
                req_data,
                request_id,
                session_id,
                f"{prefill_client_info['host']}:{prefill_client_info['port']}",
                f"{decode_client_info['host']}:{decode_client_info['port']}",
                request_bytes,
                (prefill_client_info["id"], decode_client_info["id"], reason),
            )
        prefill_payload = build_prefill_payload(req_data, transfer_id)
        prefill_key = (prefill_client_info["id"], prefill_dp_rank)
        app.state.prefill_inflight[prefill_key] += 1
        decode_id = decode_client_info["id"]
        app.state.decode_inflight[decode_id] += 1
        app.state.decode_inflight_bytes[decode_id] += request_bytes

        def release_decode() -> None:
            app.state.decode_inflight[decode_id] -= 1
            app.state.decode_inflight_bytes[decode_id] -= request_bytes

        t_recv = time.time()

        if global_args.pd_protocol == "nixl":
            prefilled = False
            try:
                kv_transfer_params = await send_prefill_request(
                    prefill_client_info, prefill_dp_rank, api, prefill_payload, request_id
                )
                prefilled = True
            except Exception as exc:
                print(f"Prefill request {request_id} failed: {exc!r}", flush=True)
                raise HTTPException(status_code=502, detail=f"prefill failed: {exc}") from exc
            finally:
                app.state.prefill_inflight.subtract([prefill_key])
                if not prefilled:
                    release_decode()
            decode_payload = req_data.copy()
            decode_payload["kv_transfer_params"] = kv_transfer_params
        else:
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
            prefill_task.add_done_callback(
                lambda task: app.state.prefill_inflight.subtract([prefill_key])
            )

        async def generate_stream():
            t_first = None
            try:
                async for chunk in stream_service_response(
                    decode_client_info, api, decode_payload, request_id=request_id
                ):
                    if t_first is None:
                        t_first = time.time()
                    yield chunk
            finally:
                release_decode()
                if global_args.handoff_log:
                    _write_handoff_event(
                        {
                            "event": "d_end",
                            "request_id": request_id,
                            "transfer_id": transfer_id,
                            "t_recv": t_recv,
                            "t_d_first_chunk": t_first,
                            "t": time.time(),
                            "prefill": f"{prefill_client_info['host']}:{prefill_client_info['port']}",
                            "decode": f"{decode_client_info['host']}:{decode_client_info['port']}",
                        }
                    )

        # PATCH (local copy only, upstream hardcodes "application/json"):
        # EvalScope's perf client only treats a reply as streaming when the
        # Content-Type header contains "text/event-stream"
        # (evalscope/perf/plugin/api/default_api.py:165). With the upstream
        # value it falls back to the non-streaming branch, which assigns the
        # whole request duration to the first-token latency and makes the
        # per-output-token time collapse to 0 — i.e. both headline metrics
        # would be garbage.
        return StreamingResponse(generate_stream(), media_type="text/event-stream")

    except HTTPException:
        raise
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
    state = request.app.state
    ready = state.ready.is_set()
    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status": "ok" if ready else "waiting_for_prefiller_bootstrap",
            "prefill_instances": len(state.prefill_clients),
            "decode_instances": len(state.decode_clients),
            "pending_prefill_tasks": len(_background_tasks),
            "prefill_routing": global_args.prefill_routing,
            "prefill_load": {
                f"{client['host']}:{client['port']}": {
                    "inflight": sum(n for (cid, _), n in state.prefill_inflight.items() if cid == client["id"]),
                    "sessions": sum(n for (cid, _), n in state.prefill_sessions.items() if cid == client["id"]),
                }
                for client in state.prefill_clients
            },
            "decode_routing": global_args.decode_routing,
            "decode_load": {
                f"{client['host']}:{client['port']}": {
                    "inflight": state.decode_inflight[client["id"]],
                    "inflight_bytes": state.decode_inflight_bytes[client["id"]],
                }
                for client in state.decode_clients
            },
        },
    )


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
