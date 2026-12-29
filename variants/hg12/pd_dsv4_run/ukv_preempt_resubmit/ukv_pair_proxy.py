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

A D that has to preempt a request holding a Unified KV handoff finishes it with
finish_reason "abort" and stop_reason "ukv_preempted" (UNIFIED_KV_PREEMPT_RESUBMIT).
For a streaming request the proxy then resubmits prompt + generated token ids
as a /v1/completions request to the same P and D and splices that stream into
the client's, up to --ukv-max-resubmits times: the client sees one stream with
one usage and one [DONE]. The decode legs ask for token ids
(return_token_ids) so the continuation is token-exact; the proxy drops them
unless the client asked too.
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
_stats = {
    "prefill_failures": 0,
    "missing_handoff": 0,
    "in_flight": 0,
    "ukv_resubmits": 0,
    "ukv_resubmit_aborts": 0,
}
PREEMPTED_STOP_REASON = "ukv_preempted"
THINK_END = "</think>"
# Sampling fields a continuation copies from the client's request.
_SAMPLING_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "stop",
    "stop_token_ids",
    "ignore_eos",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "skip_special_tokens",
    "spaces_between_special_tokens",
    "include_stop_str_in_output",
    "bad_words",
    "logit_bias",
    "allowed_token_ids",
    "priority",
)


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
    app.state.think_end_ids = {}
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
    parser.add_argument(
        "--ukv-max-resubmits",
        type=int,
        default=3,
        help="continuations per request after a D preemption; 0 relays D as is",
    )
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


def _sse(obj: dict | str) -> bytes:
    if not isinstance(obj, str):
        obj = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    return f"data: {obj}\n\n".encode()


async def _sse_payloads(response: httpx.Response):
    # Split on b"\n" only: aiter_lines() also breaks at U+2028 / U+2029 / \x85,
    # which JSON leaves unescaped inside the text of a chunk.
    buffer = b""
    async for data in response.aiter_bytes():
        *lines, buffer = (buffer + data).split(b"\n")
        for line in lines:
            if line.startswith(b"data:"):
                yield line[5:].strip().decode()
    if buffer.startswith(b"data:"):
        yield buffer[5:].strip().decode()


async def _raise_for_decode(response: httpx.Response, request_id: str) -> None:
    if response.is_error:
        body = await response.aread()
        print(
            f"Decode request {request_id} failed: HTTP "
            f"{response.status_code}: {body[:400]!r}",
            flush=True,
        )
    response.raise_for_status()


def _is_preempted(choice: dict) -> bool:
    return (
        choice.get("finish_reason") == "abort"
        and choice.get("stop_reason") == PREEMPTED_STOP_REASON
    )


async def _think_end_id(app: FastAPI, d_index: int, model: str | None) -> int | None:
    """Token id of THINK_END from D's tokenizer; None if it is not one token or
    D cannot say (continuations then look for the text)."""
    cache = app.state.think_end_ids
    if d_index not in cache:
        url = (
            f"http://{global_args.decoder_hosts[d_index]}:"
            f"{global_args.decoder_ports[d_index]}/tokenize"
        )
        try:
            response = await app.state.decode[d_index].post(
                url,
                json={"model": model, "prompt": THINK_END, "add_special_tokens": False},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            print(f"tokenize {THINK_END!r} on D {d_index} failed: {exc!r}", flush=True)
            return None
        tokens = response.json().get("tokens") or []
        cache[d_index] = tokens[0] if len(tokens) == 1 else None
    return cache[d_index]


class _Resume:
    """One client stream across D preemptions and their continuations."""

    def __init__(self, api: str, req_data: dict):
        self.chat = api == "/chat/completions"
        self.want_token_ids = bool(req_data.get("return_token_ids"))
        options = req_data.get("stream_options") or {}
        self.include_usage = bool(options.get("include_usage"))
        self.continuous_usage = bool(options.get("continuous_usage_stats"))
        kwargs = req_data.get("chat_template_kwargs") or {}
        self.thinking = self.chat and bool(
            kwargs.get("thinking") or kwargs.get("enable_thinking")
        )
        self.max_tokens = req_data.get("max_completion_tokens") or req_data.get(
            "max_tokens"
        )
        self.min_tokens = req_data.get("min_completion_tokens") or req_data.get(
            "min_tokens"
        )
        self.prompt_ids: list[int] = []
        self.output_ids: list[int] = []
        self.content_seen = False
        self.reasoning_key = "reasoning"
        self.reasoning_done = True
        self.think_end_id: int | None = None
        self.head: dict = {}
        self.resubmits = 0

    @property
    def object(self) -> str:
        return "chat.completion.chunk" if self.chat else "text_completion"

    def observe(self, obj: dict) -> bool:
        """Record a chunk of the client's own decode stream and drop the token ids
        the client did not ask for. True if it carries the preemption marker,
        whose finish fields are then cleared."""
        if not self.head:
            self.head = {key: obj.get(key) for key in ("id", "created", "model")}
        get = dict.get if self.want_token_ids else dict.pop
        prompt_ids = get(obj, "prompt_token_ids", None)
        marker = False
        for choice in obj.get("choices") or []:
            prompt_ids = get(choice, "prompt_token_ids", None) or prompt_ids
            self.output_ids.extend(get(choice, "token_ids", None) or ())
            delta = choice.get("delta") or {}
            if "reasoning_content" in delta:
                self.reasoning_key = "reasoning_content"
            if delta.get("content") or choice.get("text"):
                self.content_seen = True
            if _is_preempted(choice):
                marker = True
                choice["finish_reason"] = choice["stop_reason"] = None
        if prompt_ids:
            self.prompt_ids = list(prompt_ids)
        return marker

    def start_resume(self, think_end_id: int | None) -> None:
        """Where the reasoning stands after the client's own stream."""
        self.think_end_id = think_end_id
        if not self.thinking:
            self.reasoning_done = True
        elif think_end_id is not None:
            self.reasoning_done = think_end_id in self.output_ids
        else:
            self.reasoning_done = self.content_seen

    def remaining(self) -> int | None:
        if self.max_tokens is None:
            return None
        return self.max_tokens - len(self.output_ids)

    def continuation(self, req_data: dict) -> dict:
        body = {
            "model": req_data.get("model"),
            "prompt": self.prompt_ids + self.output_ids,
            "stream": True,
            "return_token_ids": True,
            "stream_options": {"include_usage": True},
        }
        for key in _SAMPLING_KEYS:
            if key in req_data:
                body[key] = req_data[key]
        remaining = self.remaining()
        if remaining is not None:
            body["max_tokens"] = remaining
        if self.min_tokens:
            body["min_tokens"] = max(self.min_tokens - len(self.output_ids), 0)
        return body

    def convert(self, choice: dict) -> dict | None:
        """A continuation (completions) choice as a chunk of the client's stream."""
        ids = choice.get("token_ids") or []
        text = choice.get("text") or ""
        self.output_ids.extend(ids)
        out: dict = {"index": 0, "logprobs": None}
        if self.chat:
            delta = {}
            if not self.reasoning_done:
                ends = (
                    THINK_END in text
                    if self.think_end_id is None
                    else self.think_end_id in ids
                )
                reasoning, content = text, ""
                if ends:
                    self.reasoning_done = True
                    cut = text.find(THINK_END)
                    if cut >= 0:
                        reasoning, content = text[:cut], text[cut + len(THINK_END) :]
                if reasoning:
                    delta[self.reasoning_key] = reasoning
                if content:
                    delta["content"] = content
            elif text:
                delta["content"] = text
            out["delta"] = delta
            has_output = bool(delta)
        else:
            out["text"] = text
            has_output = bool(text)
        if not has_output and not ids and choice.get("finish_reason") is None:
            return None
        out["finish_reason"] = choice.get("finish_reason")
        out["stop_reason"] = choice.get("stop_reason")
        if self.want_token_ids:
            out["token_ids"] = ids
        chunk = {**self.head, "object": self.object, "choices": [out]}
        if self.continuous_usage:
            chunk["usage"] = self.usage()
        return chunk

    def usage(self) -> dict:
        prompt, completion = len(self.prompt_ids), len(self.output_ids)
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }

    def final(self, finish_reason: str, stop_reason: str | None = None) -> dict:
        choice: dict = {
            "index": 0,
            "logprobs": None,
            "finish_reason": finish_reason,
            "stop_reason": stop_reason,
        }
        choice.update({"delta": {}} if self.chat else {"text": ""})
        return {**self.head, "object": self.object, "choices": [choice]}

    def usage_chunk(self) -> dict:
        return {
            **self.head,
            "object": self.object,
            "choices": [],
            "usage": self.usage(),
        }


async def _resumable_stream(
    app: FastAPI, api: str, req_data: dict, request_id: str, route: tuple, params: dict
):
    prefill = app.state.prefill[route[0]]
    decode = app.state.decode[route[1]]
    st = _Resume(api, req_data)
    preempted = False
    try:
        body = dict(req_data, kv_transfer_params=params, return_token_ids=True)
        async with decode.stream(
            "POST", api, json=body, headers=_headers(request_id)
        ) as response:
            await _raise_for_decode(response, request_id)
            async for payload in _sse_payloads(response):
                if payload == "[DONE]":
                    if not preempted:
                        yield _sse(payload)
                    break
                if preempted:
                    continue
                obj = json.loads(payload)
                preempted = st.observe(obj)
                if not preempted or any(
                    (c.get("delta") or {}).get("content")
                    or (c.get("delta") or {}).get(st.reasoning_key)
                    or c.get("text")
                    for c in obj.get("choices") or []
                ):
                    yield _sse(obj)
        if not preempted:
            return
        while preempted:
            preempted = False
            if st.resubmits >= global_args.ukv_max_resubmits:
                _stats["ukv_resubmit_aborts"] += 1
                yield _sse(st.final("abort", PREEMPTED_STOP_REASON))
                break
            remaining = st.remaining()
            if remaining is not None and remaining <= 0:
                yield _sse(st.final("length"))
                break
            st.resubmits += 1
            _stats["ukv_resubmits"] += 1
            rid = f"{request_id}-r{st.resubmits}"
            record = {
                "request_id": request_id,
                "attempt": st.resubmits,
                "prompt": len(st.prompt_ids),
                "generated": len(st.output_ids),
            }
            t0 = time.monotonic()
            try:
                if st.resubmits == 1:
                    think_end_id = (
                        await _think_end_id(app, route[1], req_data.get("model"))
                        if st.thinking
                        else None
                    )
                    st.start_resume(think_end_id)
                cont = st.continuation(req_data)
                cparams = await _prefill(prefill, "/completions", cont, rid)
                record["prefill_s"] = round(time.monotonic() - t0, 3)
                async with decode.stream(
                    "POST",
                    "/completions",
                    json=dict(cont, kv_transfer_params=cparams),
                    headers=_headers(rid),
                ) as response:
                    await _raise_for_decode(response, rid)
                    async for payload in _sse_payloads(response):
                        if payload == "[DONE]":
                            break
                        for choice in json.loads(payload).get("choices") or []:
                            if "first_token_s" not in record:
                                record["first_token_s"] = round(
                                    time.monotonic() - t0, 3
                                )
                            if _is_preempted(choice):
                                preempted = True
                                choice = dict(
                                    choice, finish_reason=None, stop_reason=None
                                )
                            chunk = st.convert(choice)
                            if chunk is not None:
                                yield _sse(chunk)
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                _stats["ukv_resubmit_aborts"] += 1
                yield _sse(st.final("abort", PREEMPTED_STOP_REASON))
                preempted = False
            finally:
                record["preempted_again"] = preempted
                print(f"ukv_resubmit {json.dumps(record)}", flush=True)
        if st.include_usage:
            yield _sse(st.usage_chunk())
        yield _sse("[DONE]")
    finally:
        _stats["in_flight"] -= 1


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
    if (
        req_data.get("stream")
        and global_args.ukv_max_resubmits > 0
        and (req_data.get("n") or 1) == 1
    ):
        return StreamingResponse(
            _resumable_stream(request.app, api, req_data, request_id, route, params),
            media_type="text/event-stream",
        )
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
