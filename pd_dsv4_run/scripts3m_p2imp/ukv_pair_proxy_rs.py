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
    "helper_failures": 0,
    "missing_handoff": 0,
    "in_flight": 0,
    "ukv_resubmits": 0,
    "ukv_resubmit_aborts": 0,
    "helper_routed": 0,
    "direct_routed": 0,
    "helper_prefill_s_sum": 0.0,
    "pair_after_helper_s_sum": 0.0,
    "direct_prefill_s_sum": 0.0,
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
    h_hosts = getattr(global_args, "helper_prefiller_hosts", None) or []
    h_ports = getattr(global_args, "helper_prefiller_ports", None) or []
    app.state.helpers = [
        _new_client(f"http://{host}:{port}/v1") for host, port in zip(h_hosts, h_ports)
    ]
    app.state.prefill_iterator = itertools.cycle(range(len(app.state.prefill)))
    app.state.decode_iterator = itertools.cycle(range(len(app.state.decode)))
    app.state.prefill_inflight = [0] * len(app.state.prefill)
    app.state.decode_inflight = [0] * len(app.state.decode)
    app.state.prefill_inflight_tokens = [0] * len(app.state.prefill)
    app.state.decode_inflight_tokens = [0] * len(app.state.decode)
    app.state.handoff_inflight_reqs = [0] * len(app.state.decode)
    app.state.helper_inflight = [0] * len(app.state.helpers)
    app.state.helper_lease_inflight = [0] * len(app.state.helpers)
    app.state.helper_inflight_tokens = [0] * len(app.state.helpers)
    app.state.helper_dead = [False] * len(app.state.helpers)
    app.state.pair_dead = [False] * len(app.state.prefill)
    app.state.rr_counter = 0
    app.state.helper_rr_counter = 0
    app.state.think_end_ids = {}
    yield
    for client in app.state.prefill + app.state.decode + app.state.helpers:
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
    parser.add_argument("--helper-prefiller-hosts", nargs="*", default=[])
    parser.add_argument("--helper-prefiller-ports", type=int, nargs="*", default=[])
    parser.add_argument(
        "--helper-min-tokens",
        type=int,
        default=2048,
        help="min estimated prompt tokens eligible for helper store-prefill",
    )
    parser.add_argument(
        "--helper-hop-overhead-tokens",
        type=int,
        default=100000,
        help="equivalent token cost of second-hop store load + tail chunk on pair P",
    )
    parser.add_argument(
        "--helper-max-inflight",
        type=int,
        default=0,
        help="legacy alias for --helper-max-compute-inflight (0 = unlimited)",
    )
    parser.add_argument(
        "--helper-max-compute-inflight",
        type=int,
        default=0,
        help="max active prefill compute requests per helper (0 = fallback to --helper-max-inflight)",
    )
    parser.add_argument(
        "--helper-max-lease-inflight",
        type=int,
        default=36,
        help="max concurrent held export leases per helper in import mode (0 = unlimited)",
    )
    parser.add_argument(
        "--helper-mode",
        choices=("store", "import"),
        default="store",
        help="store: 2-hop Mooncake Store cache warming; import: 3-leg OOB 0-token RDMA import",
    )
    parser.add_argument("--inject-thinking-high", action="store_true")
    parser.add_argument("--request-log", type=str, default=None)
    parser.add_argument(
        "--no-require-unified-kv-handoff",
        action="store_true",
        help="native NIXL P/D: forward the handoff without the unified_kv_handoff key",
    )
    parser.add_argument("--sticky-prefill", action="store_true")
    parser.add_argument("--least-loaded", action="store_true")
    parser.add_argument(
        "--token-aware-least-loaded",
        action="store_true",
        help="route by weighted prefill+decode context tokens and handoff gate",
    )
    parser.add_argument("--forward-prompt-token-ids", action="store_true")
    parser.add_argument(
        "--prefill-weight",
        type=float,
        default=2.0,
        help="weight of prefill_inflight vs decode_inflight under --least-loaded",
    )
    parser.add_argument(
        "--decode-token-soft-cap",
        type=int,
        default=5_000_000,
        help="soft cap on decode_inflight_tokens per D before gate penalty",
    )
    parser.add_argument(
        "--handoff-inflight-soft-cap",
        type=int,
        default=12,
        help="soft cap on handoff_inflight_reqs per D before gate penalty",
    )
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


def _estimate_prompt_tokens(req_data: dict) -> int:
    """Estimate initial prompt token count before prefill returns exact ids."""
    ptids = req_data.get("prompt_token_ids")
    if isinstance(ptids, list) and ptids:
        return len(ptids)
    prompt = req_data.get("prompt")
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
        return len(prompt)
    if isinstance(prompt, str) and prompt:
        return max(1, int(len(prompt) / 3.2))
    chars = 0
    for msg in req_data.get("messages") or ():
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    chars += len(part["text"])
        for tc in msg.get("tool_calls") or ():
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                if isinstance(fn.get("arguments"), str):
                    chars += len(fn["arguments"])
                if isinstance(fn.get("name"), str):
                    chars += len(fn["name"])
    for tool in req_data.get("tools") or ():
        chars += len(json.dumps(tool, ensure_ascii=False))
    return max(1, int(chars / 3.2))


def _live_pair_indices(app: FastAPI) -> list[int]:
    n = len(app.state.prefill)
    dead = getattr(app.state, "pair_dead", None)
    if not dead:
        return list(range(n))
    live = [i for i in range(n) if not dead[i]]
    return live if live else list(range(n))


def _least_loaded_pair(app: FastAPI) -> int:
    n = len(app.state.prefill)
    start = app.state.rr_counter % n
    app.state.rr_counter += 1
    w_p = global_args.prefill_weight
    return min(
        _live_pair_indices(app),
        key=lambda i: (
            w_p * app.state.prefill_inflight[i]
            + (app.state.decode_inflight[i] if global_args.pair_decode else 0),
            app.state.prefill_inflight[i],
            (i - start) % n,
        ),
    )


def _token_aware_pair(app: FastAPI) -> int:
    n = len(app.state.prefill)
    start = app.state.rr_counter % n
    app.state.rr_counter += 1
    w_p = global_args.prefill_weight
    d_cap = global_args.decode_token_soft_cap
    h_cap = global_args.handoff_inflight_soft_cap

    def _cost(i: int) -> tuple[float, int, int]:
        p_tok = app.state.prefill_inflight_tokens[i]
        d_tok = app.state.decode_inflight_tokens[i] if global_args.pair_decode else 0
        h_req = app.state.handoff_inflight_reqs[i] if global_args.pair_decode else 0
        gate = 0.0
        if d_cap > 0 and d_tok > d_cap:
            gate += 20_000_000.0 + 8.0 * (d_tok - d_cap)
        if h_cap > 0 and h_req >= h_cap:
            gate += 20_000_000.0 + 2_000_000.0 * (h_req - h_cap + 1)
        return (w_p * p_tok + d_tok + gate, p_tok, (i - start) % n)

    return min(_live_pair_indices(app), key=_cost)


def _select_helper_or_direct(
    app: FastAPI, est_tokens: int
) -> tuple[int | None, int, int, str]:
    """Return ``(helper_idx | None, p_idx, d_idx, reason)``."""
    best_p = _token_aware_pair(app)
    best_d = best_p if global_args.pair_decode else next(app.state.decode_iterator)
    m = len(app.state.helpers)
    max_comp = getattr(global_args, "helper_max_compute_inflight", 0) or getattr(
        global_args, "helper_max_inflight", 0
    )
    is_import = getattr(global_args, "helper_mode", "store") == "import"
    max_lease = getattr(global_args, "helper_max_lease_inflight", 36) if is_import else 0
    live_helpers = [
        h
        for h in range(m)
        if not app.state.helper_dead[h]
        and (max_comp <= 0 or app.state.helper_inflight[h] < max_comp)
        and (max_lease <= 0 or app.state.helper_lease_inflight[h] < max_lease)
    ]
    if not live_helpers or est_tokens < getattr(global_args, "helper_min_tokens", 2048):
        return None, best_p, best_d, "token_aware"

    start_h = app.state.helper_rr_counter % m
    app.state.helper_rr_counter += 1
    best_h = min(
        live_helpers,
        key=lambda h: (
            app.state.helper_inflight_tokens[h],
            app.state.helper_inflight[h],
            app.state.helper_lease_inflight[h],
            (h - start_h) % m,
        ),
    )

    # Compare pure prefill queue cost on best_p (74/78 SMs ~= 0.95x) vs best_h
    # (78/78 SMs = 1.00x + 2-hop store round-trip overhead). Note: decode soft-cap
    # gating is already applied inside _token_aware_pair() when choosing best_p
    # (and re-evaluated after helper finishes); adding a 20M decode gate here would
    # starve P0..P2 whenever all 3 Ds simultaneously exceed decode_token_soft_cap.
    pair_prefill_cost = app.state.prefill_inflight_tokens[best_p] / 0.95
    helper_prefill_cost = app.state.helper_inflight_tokens[best_h] + getattr(
        global_args, "helper_hop_overhead_tokens", 100000
    )
    if helper_prefill_cost < pair_prefill_cost:
        return best_h, best_p, best_d, f"helper_{best_h}"
    return None, best_p, best_d, "token_aware"


def _ensure_ledger_state(app: FastAPI) -> None:
    """Initialize per-pair/helper counters when tests bypass lifespan."""
    np = len(getattr(app.state, "prefill", ()))
    nd = len(getattr(app.state, "decode", ()))
    if not hasattr(app.state, "helpers"):
        app.state.helpers = []
    nh = len(app.state.helpers)
    if (
        getattr(app.state, "prefill_inflight", None) is None
        or len(app.state.prefill_inflight) != np
    ):
        app.state.prefill_inflight = [0] * np
        app.state.prefill_inflight_tokens = [0] * np
        app.state.pair_dead = [False] * np
        app.state.rr_counter = 0
    elif (
        getattr(app.state, "pair_dead", None) is None or len(app.state.pair_dead) != np
    ):
        app.state.pair_dead = [False] * np
    if (
        getattr(app.state, "decode_inflight", None) is None
        or len(app.state.decode_inflight) != nd
    ):
        app.state.decode_inflight = [0] * nd
        app.state.decode_inflight_tokens = [0] * nd
        app.state.handoff_inflight_reqs = [0] * nd
    if (
        getattr(app.state, "helper_inflight", None) is None
        or len(app.state.helper_inflight) != nh
    ):
        app.state.helper_inflight = [0] * nh
        app.state.helper_lease_inflight = [0] * nh
        app.state.helper_inflight_tokens = [0] * nh
        app.state.helper_dead = [False] * nh
        app.state.helper_rr_counter = 0
    elif (
        getattr(app.state, "helper_lease_inflight", None) is None
        or len(app.state.helper_lease_inflight) != nh
    ):
        app.state.helper_lease_inflight = [0] * nh


def _route_prefill(request: Request) -> tuple[int, int, str]:
    app = request.app
    pinned = request.headers.get("x-pd-route")
    if pinned:
        if ":" in pinned:
            _, pd = pinned.split(":", 1)
            p, d = (int(v) for v in pd.split(","))
            return p, d, "pinned"
        p, d = (int(v) for v in pinned.split(","))
        return p, d, "pinned"
    d = next(app.state.decode_iterator)
    if getattr(global_args, "token_aware_least_loaded", False):
        p = _token_aware_pair(app)
        return p, d, "token_aware"
    if getattr(global_args, "least_loaded", False):
        p = _least_loaded_pair(app)
        return p, d, "least_loaded"
    session = request.headers.get("x-dynamo-session-id") or request.headers.get(
        "x-correlation-id"
    )
    if not global_args.sticky_prefill or not session:
        live = set(_live_pair_indices(app))
        for _ in range(len(app.state.prefill)):
            cand = next(app.state.prefill_iterator)
            if cand in live:
                return cand, d, "round_robin"
        return next(app.state.prefill_iterator), d, "round_robin"
    now = time.time()
    reason = "sticky"
    live = set(_live_pair_indices(app))
    if session not in _session_p or _session_p[session] not in live:
        parent = request.headers.get("x-dynamo-parent-session-id")
        if parent in _session_p and _session_p[parent] in live:
            _session_p[session] = _session_p[parent]
            reason = "parent"
        else:
            counts = _live_sessions(len(app.state.prefill), now)
            _session_p[session] = min(live, key=lambda i: counts[i])
            reason = "new"
    _session_seen[session] = now
    return _session_p[session], d, reason


def _headers(request_id: str) -> dict:
    return {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
    }


_HELPER_ONLY_KEYS = (
    "unified_kv_handoff",
    "prefill_request_id",
    "apc_restore",
    "ukv_export",
    "ukv_prompt_exported",
)


def _prefill_payload(
    req_data: dict, api: str = "", kv_params_override: dict | None = None
) -> dict:
    payload = req_data.copy()
    payload["kv_transfer_params"] = (
        dict(kv_params_override)
        if kv_params_override is not None
        else {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "remote_engine_id": None,
            "remote_block_ids": None,
            "remote_host": None,
            "remote_port": None,
        }
    )
    payload["stream"] = False
    payload["max_tokens"] = 1
    if "max_completion_tokens" in payload:
        payload["max_completion_tokens"] = 1
    if (
        getattr(global_args, "forward_prompt_token_ids", False)
        and api == "/chat/completions"
    ):
        payload["return_token_ids"] = True
    payload.pop("stream_options", None)
    payload.pop("min_tokens", None)
    payload.pop("min_completion_tokens", None)
    return payload


def _build_import_kv_params(helper_params: dict) -> dict:
    params = {k: v for k, v in helper_params.items() if k not in _HELPER_ONLY_KEYS}
    params.update(
        do_remote_prefill=True,
        do_remote_decode=True,
        ukv_import=True,
        ukv_import_handoff=helper_params["unified_kv_handoff"],
    )
    return params


def _helper_prefill_payload(req_data: dict, api: str = "") -> dict:
    payload = req_data.copy()
    if getattr(global_args, "helper_mode", "store") == "import":
        payload["kv_transfer_params"] = {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "remote_engine_id": None,
            "remote_block_ids": None,
            "remote_host": None,
            "remote_port": None,
        }
    else:
        payload.pop("kv_transfer_params", None)
    payload["stream"] = False
    payload["max_tokens"] = 1
    if "max_completion_tokens" in payload:
        payload["max_completion_tokens"] = 1
    if api == "/chat/completions":
        payload["return_token_ids"] = True
    payload.pop("stream_options", None)
    payload.pop("min_tokens", None)
    payload.pop("min_completion_tokens", None)
    return payload


async def _helper_prefill_ex(
    client: httpx.AsyncClient, api: str, req_data: dict, request_id: str
) -> tuple[dict | None, list[int] | None, int | None]:
    is_import = getattr(global_args, "helper_mode", "store") == "import"
    h_req_id = request_id if is_import else f"{request_id}-h"
    response = await client.post(
        api,
        json=_helper_prefill_payload(req_data, api),
        headers=_headers(h_req_id),
    )
    body = await response.aread()
    if response.is_error:
        _stats["helper_failures"] += 1
        print(
            f"Helper prefill request {request_id} failed: HTTP {response.status_code}: "
            f"{body[:400]!r}",
            flush=True,
        )
        response.raise_for_status()
    resp_json = response.json()
    h_params: dict | None = None
    if is_import:
        raw_p = resp_json.get("kv_transfer_params") or {}
        missing = [key for key in _HANDOFF_KEYS if not raw_p.get(key)]
        if missing:
            _stats["missing_handoff"] += 1
            raise RuntimeError(
                f"Helper import prefill {request_id} missing KV handoff: {missing!r}"
            )
        h_params = _build_import_kv_params(raw_p)
    ptids = resp_json.get("prompt_token_ids")
    usage = resp_json.get("usage") or {}
    exact_tokens = (
        len(ptids)
        if isinstance(ptids, list) and ptids
        else (usage.get("prompt_tokens") if isinstance(usage, dict) else None)
    )
    return h_params, ptids, exact_tokens


def _write_request_log(
    api: str,
    req_data: dict,
    request_id: str,
    request: Request,
    route: tuple,
    helper_index: int | None = None,
) -> None:
    messages = req_data.get("messages") or []
    summary = {
        "wall": time.time(),
        "request_id": request_id,
        "session": request.headers.get("x-dynamo-session-id")
        or request.headers.get("x-correlation-id"),
        "parent_session": request.headers.get("x-dynamo-parent-session-id"),
        "helper_index": helper_index,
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


async def _prefill_ex(
    client: httpx.AsyncClient,
    api: str,
    req_data: dict,
    request_id: str,
    kv_params_override: dict | None = None,
) -> tuple[dict, list[int] | None, int | None]:
    response = await client.post(
        api,
        json=_prefill_payload(req_data, api, kv_params_override=kv_params_override),
        headers=_headers(request_id),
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
    resp_json = response.json()
    params = resp_json.get("kv_transfer_params") or {}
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
    ptids = resp_json.get("prompt_token_ids")
    usage = resp_json.get("usage") or {}
    exact_tokens = (
        len(ptids)
        if isinstance(ptids, list) and ptids
        else (usage.get("prompt_tokens") if isinstance(usage, dict) else None)
    )
    return params, ptids, exact_tokens


async def _prefill(client: httpx.AsyncClient, api: str, req_data: dict, request_id):
    params, _, _ = await _prefill_ex(client, api, req_data, request_id)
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
    app: FastAPI,
    api: str,
    req_data: dict,
    request_id: str,
    route: tuple,
    params: dict,
    initial_ctx_tokens: int,
):
    prefill = app.state.prefill[route[0]]
    decode = app.state.decode[route[1]]
    st = _Resume(api, req_data)
    preempted = False
    cur_d_tok = initial_ctx_tokens
    handoff_pending = True
    try:
        body = dict(req_data, kv_transfer_params=params, return_token_ids=True)
        try:
            async with decode.stream(
                "POST", api, json=body, headers=_headers(request_id)
            ) as response:
                await _raise_for_decode(response, request_id)
                async for payload in _sse_payloads(response):
                    if handoff_pending:
                        app.state.handoff_inflight_reqs[route[1]] -= 1
                        handoff_pending = False
                    if payload == "[DONE]":
                        if not preempted:
                            yield _sse(payload)
                        break
                    if preempted:
                        continue
                    obj = json.loads(payload)
                    preempted = st.observe(obj)
                    new_ctx = (
                        len(st.prompt_ids) if st.prompt_ids else initial_ctx_tokens
                    ) + len(st.output_ids)
                    if new_ctx != cur_d_tok:
                        app.state.decode_inflight_tokens[route[1]] += (
                            new_ctx - cur_d_tok
                        )
                        cur_d_tok = new_ctx
                    if not preempted or any(
                        (c.get("delta") or {}).get("content")
                        or (c.get("delta") or {}).get(st.reasoning_key)
                        or c.get("text")
                        for c in obj.get("choices") or []
                    ):
                        yield _sse(obj)
        except httpx.ConnectError:
            if global_args.pair_decode and 0 <= route[1] < len(app.state.pair_dead):
                app.state.pair_dead[route[1]] = True
            raise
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
                cont.setdefault("priority", -10)
                cont_tok = len(cont["prompt"])
                app.state.decode_inflight[route[1]] -= 1
                app.state.decode_inflight_tokens[route[1]] -= cur_d_tok
                cur_d_tok = 0
                if getattr(global_args, "token_aware_least_loaded", False):
                    new_p = _token_aware_pair(app)
                    new_d = (
                        new_p
                        if global_args.pair_decode
                        else next(app.state.decode_iterator)
                    )
                    record["rerouted_from_pair"] = route[0]
                    record["rerouted_to_pair"] = new_p
                    route = (new_p, new_d, f"resubmit_{new_p}")
                    prefill = app.state.prefill[route[0]]
                    decode = app.state.decode[route[1]]
                app.state.prefill_inflight[route[0]] += 1
                app.state.prefill_inflight_tokens[route[0]] += cont_tok
                try:
                    cparams, _, exact_ctok = await _prefill_ex(
                        prefill, "/completions", cont, rid
                    )
                    new_d_tok = exact_ctok if exact_ctok else cont_tok
                except BaseException:
                    new_d_tok = cont_tok
                    raise
                finally:
                    app.state.prefill_inflight[route[0]] -= 1
                    app.state.prefill_inflight_tokens[route[0]] -= cont_tok
                    app.state.decode_inflight[route[1]] += 1
                    app.state.decode_inflight_tokens[route[1]] += new_d_tok
                    cur_d_tok = new_d_tok
                app.state.handoff_inflight_reqs[route[1]] += 1
                handoff_pending = True
                record["prefill_s"] = round(time.monotonic() - t0, 3)
                async with decode.stream(
                    "POST",
                    "/completions",
                    json=dict(cont, kv_transfer_params=cparams),
                    headers=_headers(rid),
                ) as response:
                    await _raise_for_decode(response, rid)
                    async for payload in _sse_payloads(response):
                        if handoff_pending:
                            app.state.handoff_inflight_reqs[route[1]] -= 1
                            handoff_pending = False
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
                            new_ctx = len(st.prompt_ids) + len(st.output_ids)
                            if new_ctx > cur_d_tok:
                                app.state.decode_inflight_tokens[route[1]] += (
                                    new_ctx - cur_d_tok
                                )
                                cur_d_tok = new_ctx
                            if chunk is not None:
                                yield _sse(chunk)
            except Exception as exc:
                if (
                    isinstance(exc, httpx.ConnectError)
                    and global_args.pair_decode
                    and 0 <= route[1] < len(app.state.pair_dead)
                ):
                    app.state.pair_dead[route[1]] = True
                if handoff_pending:
                    app.state.handoff_inflight_reqs[route[1]] -= 1
                    handoff_pending = False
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
        if handoff_pending:
            app.state.handoff_inflight_reqs[route[1]] -= 1
        app.state.decode_inflight_tokens[route[1]] -= cur_d_tok
        app.state.decode_inflight[route[1]] -= 1
        _stats["in_flight"] -= 1


def _decode_req_data(
    req_data: dict, api: str, prompt_token_ids: list[int] | None
) -> dict:
    if (
        not getattr(global_args, "forward_prompt_token_ids", False)
        or api != "/chat/completions"
        or not prompt_token_ids
        or req_data.get("echo")
    ):
        return req_data
    out = dict(req_data, prompt_token_ids=prompt_token_ids)
    out["messages"] = []
    return out


async def _handle(api: str, request: Request):
    req_data = await request.json()
    request_id = str(uuid.uuid4())
    if global_args.inject_thinking_high:
        kwargs = req_data.setdefault("chat_template_kwargs", {})
        kwargs["thinking"] = True
        kwargs["reasoning_effort"] = "high"
    est_tokens = _estimate_prompt_tokens(req_data)
    app = request.app
    _ensure_ledger_state(app)
    pinned = request.headers.get("x-pd-route")
    helper_idx: int | None = None
    pinned_pair: tuple[int, int] | None = None
    if pinned and ":" in pinned:
        h_part, pd_part = pinned.split(":", 1)
        helper_idx = int(h_part.lstrip("hH"))
        p_pin, d_pin = (int(v) for v in pd_part.split(","))
        pinned_pair = (p_pin, d_pin)
        route = (p_pin, d_pin, f"pinned_h{helper_idx}")
    elif (
        not pinned
        and getattr(global_args, "token_aware_least_loaded", False)
        and app.state.helpers
    ):
        helper_idx, p_sel, d_sel, reason = _select_helper_or_direct(app, est_tokens)
        route = (p_sel, d_sel, reason)
    else:
        route = _route(request)

    _stats["in_flight"] += 1
    helper_import_params: dict | None = None
    helper_ptids: list[int] | None = None
    helper_exact_tokens: int | None = None
    is_import_mode = getattr(global_args, "helper_mode", "store") == "import"
    if helper_idx is not None:
        orig_h = helper_idx
        _stats["helper_routed"] += 1
        app.state.helper_inflight[orig_h] += 1
        app.state.helper_lease_inflight[orig_h] += 1
        app.state.helper_inflight_tokens[orig_h] += est_tokens
        t_h0 = time.monotonic()
        hold_lease_h = False
        try:
            helper_import_params, helper_ptids, helper_exact_tokens = (
                await _helper_prefill_ex(
                    app.state.helpers[orig_h], api, req_data, request_id
                )
            )
            _stats["helper_prefill_s_sum"] += time.monotonic() - t_h0
            if is_import_mode and helper_import_params is not None:
                # Compute slot frees immediately below; only lease_inflight is
                # held until P0..P2 finishes 0-token RDMA pull (~0.3-1.0s).
                hold_lease_h = True
        except (httpx.HTTPError, RuntimeError) as exc:
            if isinstance(exc, httpx.ConnectError):
                app.state.helper_dead[orig_h] = True
            if pinned_pair is not None:
                _stats["in_flight"] -= 1
                raise
            helper_idx = None
            helper_import_params = None
        except BaseException:
            _stats["in_flight"] -= 1
            raise
        finally:
            app.state.helper_inflight_tokens[orig_h] -= est_tokens
            app.state.helper_inflight[orig_h] -= 1
            if not hold_lease_h:
                app.state.helper_lease_inflight[orig_h] -= 1
        # Re-select freshest least-loaded pair after helper finishes prefill!
        if pinned_pair is None:
            p_fresh = _token_aware_pair(app)
            d_fresh = p_fresh if global_args.pair_decode else route[1]
            route = (
                (p_fresh, d_fresh, f"helper_{helper_idx}")
                if helper_idx is not None
                else (p_fresh, d_fresh, "helper_fallback")
            )
    else:
        _stats["direct_routed"] += 1

    if global_args.request_log:
        _write_request_log(api, req_data, request_id, request, route, helper_idx)

    p_req_data = (
        _decode_req_data(req_data, api, helper_ptids) if helper_ptids else req_data
    )
    known_tokens = helper_exact_tokens if helper_exact_tokens else est_tokens
    # With 0-token OOB RDMA import, P1 consumes ZERO compute tokens; charge a tiny
    # 512-token tie-breaker so multiple simultaneous imports spread across pairs.
    if helper_idx is not None and helper_import_params is not None:
        p_ledger_tokens = 512
    elif helper_idx is not None:
        p_ledger_tokens = min(known_tokens, 8192)
    else:
        p_ledger_tokens = known_tokens
    app.state.prefill_inflight[route[0]] += 1
    app.state.prefill_inflight_tokens[route[0]] += p_ledger_tokens
    t_p0 = time.monotonic()
    try:
        params, prompt_token_ids, exact_tokens = await _prefill_ex(
            app.state.prefill[route[0]],
            api,
            p_req_data,
            request_id,
            kv_params_override=helper_import_params,
        )
        dt_p = time.monotonic() - t_p0
        if helper_idx is not None:
            _stats["pair_after_helper_s_sum"] += dt_p
        else:
            _stats["direct_prefill_s_sum"] += dt_p
    except BaseException as exc:
        if (
            isinstance(exc, httpx.ConnectError)
            and global_args.pair_decode
            and 0 <= route[0] < len(app.state.pair_dead)
        ):
            app.state.pair_dead[route[0]] = True
        app.state.prefill_inflight[route[0]] -= 1
        app.state.prefill_inflight_tokens[route[0]] -= p_ledger_tokens
        _stats["in_flight"] -= 1
        raise
    finally:
        if helper_idx is not None and helper_import_params is not None:
            app.state.helper_lease_inflight[helper_idx] -= 1
    final_ptids = prompt_token_ids or helper_ptids
    ctx_tokens = exact_tokens or helper_exact_tokens or est_tokens
    app.state.prefill_inflight[route[0]] -= 1
    app.state.prefill_inflight_tokens[route[0]] -= p_ledger_tokens
    app.state.decode_inflight[route[1]] += 1
    app.state.decode_inflight_tokens[route[1]] += ctx_tokens
    app.state.handoff_inflight_reqs[route[1]] += 1
    d_req = _decode_req_data(req_data, api, final_ptids)
    if (
        req_data.get("stream")
        and global_args.ukv_max_resubmits > 0
        and (req_data.get("n") or 1) == 1
    ):
        return StreamingResponse(
            _resumable_stream(app, api, d_req, request_id, route, params, ctx_tokens),
            media_type="text/event-stream",
        )
    decode_data = dict(d_req, kv_transfer_params=params)
    decode = app.state.decode[route[1]]

    async def generate_stream():
        handoff_pending = True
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
                    if handoff_pending:
                        app.state.handoff_inflight_reqs[route[1]] -= 1
                        handoff_pending = False
                    yield chunk
        except httpx.ConnectError:
            if global_args.pair_decode and 0 <= route[1] < len(app.state.pair_dead):
                app.state.pair_dead[route[1]] = True
            raise
        finally:
            if handoff_pending:
                app.state.handoff_inflight_reqs[route[1]] -= 1
            app.state.decode_inflight_tokens[route[1]] -= ctx_tokens
            app.state.decode_inflight[route[1]] -= 1
            _stats["in_flight"] -= 1

    return StreamingResponse(generate_stream(), media_type="text/event-stream")


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle("/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle("/chat/completions", request)


@app.get("/healthcheck")
async def healthcheck(request: Request):
    counts = _live_sessions(len(request.app.state.prefill), time.time())
    return JSONResponse(
        content={
            "status": "ok",
            **_stats,
            "live_sessions_per_prefill": counts,
            "prefill_inflight": list(request.app.state.prefill_inflight),
            "decode_inflight": list(request.app.state.decode_inflight),
            "prefill_inflight_tokens": list(request.app.state.prefill_inflight_tokens),
            "decode_inflight_tokens": list(request.app.state.decode_inflight_tokens),
            "handoff_inflight_reqs": list(request.app.state.handoff_inflight_reqs),
            "pair_dead": list(getattr(request.app.state, "pair_dead", ())),
            "helper_inflight": list(request.app.state.helper_inflight),
            "helper_lease_inflight": list(request.app.state.helper_lease_inflight),
            "helper_inflight_tokens": list(request.app.state.helper_inflight_tokens),
        }
    )


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
