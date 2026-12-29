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
import asyncio
import itertools
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
import msgspec
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


class _PrefillRespFast(msgspec.Struct):
    kv_transfer_params: dict | None = None
    prompt_token_ids: msgspec.Raw = msgspec.Raw(b"null")
    usage: dict | None = None


def _json_headers(request_id: str) -> dict[str, str]:
    h = _headers(request_id)
    h["Content-Type"] = "application/json"
    return h


def _raw_ptids_nonempty(ptids: object) -> bool:
    if ptids is None:
        return False
    if isinstance(ptids, msgspec.Raw):
        b = bytes(ptids).strip()
        return b not in (b"", b"null", b"[]")
    return bool(ptids)


def _exact_tokens_from_resp(ptids: object, usage: dict | None) -> int | None:
    if isinstance(usage, dict) and usage.get("prompt_tokens"):
        return int(usage["prompt_tokens"])
    if isinstance(ptids, list) and ptids:
        return len(ptids)
    if isinstance(ptids, msgspec.Raw):
        b = bytes(ptids).strip()
        if len(b) > 2 and b.startswith(b"[") and b.endswith(b"]"):
            return b.count(b",") + 1
    return None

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


def _parse_vllm_metrics(text: str) -> tuple[float | None, float | None]:
    kv_perc: float | None = None
    waiting: float | None = None
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        if line.startswith("vllm:kv_cache_usage_perc"):
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                try:
                    kv_perc = float(parts[1])
                except ValueError:
                    pass
        elif line.startswith("vllm:num_requests_waiting"):
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                try:
                    waiting = float(parts[1])
                except ValueError:
                    pass
    return kv_perc, waiting


async def _poll_metrics_once(app: FastAPI, client: httpx.AsyncClient) -> None:
    p_hosts = getattr(global_args, "prefiller_hosts", ())
    p_ports = getattr(global_args, "prefiller_ports", ())
    d_hosts = getattr(global_args, "decoder_hosts", ())
    d_ports = getattr(global_args, "decoder_ports", ())

    async def _fetch(url: str) -> tuple[float | None, float | None] | None:
        try:
            resp = await client.get(url)
            if resp.status_code != 200:
                return None
            return _parse_vllm_metrics(resp.text)
        except Exception:
            return None

    p_urls = [f"http://{h}:{p}/metrics" for h, p in zip(p_hosts, p_ports)]
    d_urls = [f"http://{h}:{p}/metrics" for h, p in zip(d_hosts, d_ports)]
    results = await asyncio.gather(
        *(_fetch(u) for u in p_urls + d_urls), return_exceptions=True
    )
    now = time.monotonic()
    np = len(p_urls)
    for i, res in enumerate(results[:np]):
        if isinstance(res, tuple) and i < len(app.state.live_p_kv):
            kv_v, w_v = res
            if kv_v is not None:
                app.state.live_p_kv[i] = kv_v
            if w_v is not None:
                app.state.live_p_wait[i] = w_v
            if kv_v is not None or w_v is not None:
                app.state.live_p_ts[i] = now
    for d_i, res in enumerate(results[np:]):
        if isinstance(res, tuple) and d_i < len(app.state.live_d_kv):
            kv_v, w_v = res
            if kv_v is not None:
                app.state.live_d_kv[d_i] = kv_v
            if w_v is not None:
                app.state.live_d_wait[d_i] = w_v
            if kv_v is not None or w_v is not None:
                app.state.live_d_ts[d_i] = now


async def _poll_metrics_loop(app: FastAPI, interval: float) -> None:
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(0.4),
        trust_env=False,
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
    ) as client:
        while True:
            try:
                await _poll_metrics_once(app, client)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            await asyncio.sleep(interval)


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
    app.state.dp_decode_held_tokens = [0] * len(app.state.prefill)
    app.state.decode_inflight_tokens = [0] * len(app.state.decode)
    app.state.handoff_inflight_reqs = [0] * len(app.state.decode)
    app.state.live_p_kv = [0.0] * len(app.state.prefill)
    app.state.live_p_wait = [0.0] * len(app.state.prefill)
    app.state.live_p_ts = [0.0] * len(app.state.prefill)
    app.state.live_d_kv = [0.0] * len(app.state.decode)
    app.state.live_d_wait = [0.0] * len(app.state.decode)
    app.state.live_d_ts = [0.0] * len(app.state.decode)
    app.state.helper_inflight = [0] * len(app.state.helpers)
    app.state.helper_lease_inflight = [0] * len(app.state.helpers)
    app.state.helper_inflight_tokens = [0] * len(app.state.helpers)
    app.state.helper_dead = [False] * len(app.state.helpers)
    app.state.pair_dead = [False] * len(app.state.prefill)
    app.state.rr_counter = 0
    app.state.helper_rr_counter = 0
    app.state.think_end_ids = {}
    poll_interval = float(getattr(global_args, "metrics_poll_interval", 0.5))
    poll_task = (
        asyncio.create_task(_poll_metrics_loop(app, poll_interval))
        if poll_interval > 0
        else None
    )
    try:
        yield
    finally:
        if poll_task is not None:
            poll_task.cancel()
            try:
                await poll_task
            except asyncio.CancelledError:
                pass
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
        default=2_050_000,
        help="soft cap on pair_d_committed tokens per D before gate penalty",
    )
    parser.add_argument(
        "--dp-kv-token-soft-cap",
        type=int,
        default=620_000,
        help="soft cap on dp_kv_committed tokens per DP P before gate penalty",
    )
    parser.add_argument(
        "--handoff-inflight-soft-cap",
        type=int,
        default=10,
        help="soft cap on handoff_inflight_reqs per D before gate penalty",
    )
    parser.add_argument(
        "--metrics-poll-interval",
        type=float,
        default=0.5,
        help="seconds between /metrics closed-loop polls (0 disables)",
    )
    parser.add_argument(
        "--live-soft-caps-only",
        action="store_true",
        help="WP-O4a: rely on live Prometheus watermarks instead of dp_committed soft cap",
    )
    parser.add_argument(
        "--session-balance-weight",
        type=float,
        default=0.0,
        help="WP-O4a: token-equivalent weight per live session for new root balancing",
    )
    parser.add_argument(
        "--max-pair-decode-inflight",
        type=int,
        default=0,
        help="WP-O5: optional soft cap on decode_inflight per D (0 = unlimited)",
    )
    parser.add_argument("--handoff-log", type=str, default=None)
    parser.add_argument("--session-ttl", type=float, default=900.0)
    parser.add_argument("--pair-decode", action="store_true")
    parser.add_argument(
        "--prefillers-per-decoder",
        type=int,
        default=1,
        help="co-located DP prefiller count per decoder in --pair-decode mode (e.g., 4 for DP4+EP4)",
    )
    parser.add_argument(
        "--ukv-max-resubmits",
        type=int,
        default=3,
        help="continuations per request after a D preemption; 0 relays D as is",
    )
    args = parser.parse_args()
    if args.pair_decode and len(args.prefiller_ports) != len(args.decoder_ports) * args.prefillers_per_decoder:
        parser.error(
            "--pair-decode needs len(prefillers) == len(decoders) * --prefillers-per-decoder"
        )
    return args


def _decoder_for_prefiller(p_idx: int) -> int:
    k = max(1, int(getattr(global_args, "prefillers_per_decoder", 1)))
    return p_idx // k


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
        d = _decoder_for_prefiller(p)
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
            + (
                app.state.decode_inflight[_decoder_for_prefiller(i)]
                if global_args.pair_decode
                else 0
            ),
            app.state.prefill_inflight[i],
            (i - start) % n,
        ),
    )


def _token_aware_pair(app: FastAPI, is_new_session: bool = False) -> int:
    _ensure_ledger_state(app)
    n = len(app.state.prefill)
    start = app.state.rr_counter % n
    app.state.rr_counter += 1
    w_p = global_args.prefill_weight
    d_cap = global_args.decode_token_soft_cap
    dp_cap = getattr(global_args, "dp_kv_token_soft_cap", 620_000)
    h_cap = global_args.handoff_inflight_soft_cap
    live_only = bool(getattr(global_args, "live_soft_caps_only", False))
    sess_w = float(getattr(global_args, "session_balance_weight", 0.0))
    max_d_inf = int(getattr(global_args, "max_pair_decode_inflight", 0))
    sess_counts = _live_sessions(n, time.time()) if (is_new_session and sess_w > 0.0) else None
    k = max(1, int(getattr(global_args, "prefillers_per_decoder", 1)))
    use_live = float(getattr(global_args, "metrics_poll_interval", 0.5)) > 0.0
    now = time.monotonic()

    def _cost(i: int) -> tuple[float, float, int]:
        d_i = _decoder_for_prefiller(i)
        p_tok = app.state.prefill_inflight_tokens[i]
        dp_held = app.state.dp_decode_held_tokens[i]
        dp_committed = p_tok + dp_held
        pair_p_tok = sum(app.state.prefill_inflight_tokens[d_i * k : (d_i + 1) * k])
        pair_d_committed = (
            app.state.decode_inflight_tokens[d_i] + pair_p_tok
            if global_args.pair_decode
            else 0
        )
        h_req = app.state.handoff_inflight_reqs[d_i] if global_args.pair_decode else 0
        d_inf = app.state.decode_inflight[d_i] if global_args.pair_decode else 0

        gate = 0.0
        if not live_only:
            if d_cap > 0 and pair_d_committed > d_cap:
                gate += 10_000_000.0 + 8.0 * (pair_d_committed - d_cap)
            if dp_cap > 0 and dp_committed > dp_cap:
                gate += 15_000_000.0 + 16.0 * (dp_committed - dp_cap)
        if h_cap > 0 and h_req >= h_cap:
            gate += 10_000_000.0 + 2_000_000.0 * (h_req - h_cap + 1)
        if max_d_inf > 0 and d_inf >= max_d_inf:
            gate += 12_000_000.0 + 2_000_000.0 * (d_inf - max_d_inf + 1)
        elif max_d_inf > 0 and d_inf >= int(0.75 * max_d_inf):
            gate += 150_000.0 * (d_inf - int(0.75 * max_d_inf) + 1) ** 2

        live_pen = 0.0
        if use_live:
            p_ts = app.state.live_p_ts[i]
            p_fresh = p_ts == 0.0 or (now - p_ts) <= 5.0
            p_kv = app.state.live_p_kv[i] if p_fresh else 0.0
            p_wait = app.state.live_p_wait[i] if p_fresh else 0.0
            d_kv = 0.0
            if global_args.pair_decode:
                d_ts = app.state.live_d_ts[d_i]
                d_fresh = d_ts == 0.0 or (now - d_ts) <= 5.0
                d_kv = app.state.live_d_kv[d_i] if d_fresh else 0.0
            p_thresh = 0.72 if live_only else 0.78
            if p_kv > p_thresh:
                live_pen += 20_000_000.0 * ((p_kv - p_thresh) / 0.12) ** 2
            if d_kv > 0.75:
                live_pen += 20_000_000.0 * ((d_kv - 0.75) / 0.15) ** 2
            live_pen += 200_000.0 * p_wait

        sess_pen = sess_w * sess_counts[i] if sess_counts is not None else 0.0
        base = (
            (pair_d_committed * 0.25 if live_only else pair_d_committed)
            + (0.5 * dp_held if live_only else 2.0 * dp_held)
            + w_p * p_tok
            + sess_pen
            + live_pen
            + gate
        )
        return (base, float(dp_committed), (i - start) % n)

    return min(_live_pair_indices(app), key=_cost)


def _select_helper_or_direct(
    app: FastAPI, est_tokens: int
) -> tuple[int | None, int, int, str]:
    """Return ``(helper_idx | None, p_idx, d_idx, reason)``."""
    best_p = _token_aware_pair(app)
    best_d = (
        _decoder_for_prefiller(best_p)
        if global_args.pair_decode
        else next(app.state.decode_iterator)
    )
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
    if not hasattr(app.state, "prefill_iterator"):
        app.state.prefill_iterator = itertools.cycle(range(max(1, np)))
    if not hasattr(app.state, "decode_iterator"):
        app.state.decode_iterator = itertools.cycle(range(max(1, nd)))
    if not hasattr(app.state, "think_end_ids"):
        app.state.think_end_ids = {}
    if (
        getattr(app.state, "prefill_inflight", None) is None
        or len(app.state.prefill_inflight) != np
    ):
        app.state.prefill_inflight = [0] * np
        app.state.prefill_inflight_tokens = [0] * np
        app.state.dp_decode_held_tokens = [0] * np
        app.state.pair_dead = [False] * np
        app.state.rr_counter = 0
    else:
        if (
            getattr(app.state, "dp_decode_held_tokens", None) is None
            or len(app.state.dp_decode_held_tokens) != np
        ):
            app.state.dp_decode_held_tokens = [0] * np
        if (
            getattr(app.state, "pair_dead", None) is None
            or len(app.state.pair_dead) != np
        ):
            app.state.pair_dead = [False] * np
    if getattr(app.state, "live_p_kv", None) is None or len(app.state.live_p_kv) != np:
        app.state.live_p_kv = [0.0] * np
        app.state.live_p_wait = [0.0] * np
        app.state.live_p_ts = [0.0] * np
    if (
        getattr(app.state, "decode_inflight", None) is None
        or len(app.state.decode_inflight) != nd
    ):
        app.state.decode_inflight = [0] * nd
        app.state.decode_inflight_tokens = [0] * nd
        app.state.handoff_inflight_reqs = [0] * nd
    if getattr(app.state, "live_d_kv", None) is None or len(app.state.live_d_kv) != nd:
        app.state.live_d_kv = [0.0] * nd
        app.state.live_d_wait = [0.0] * nd
        app.state.live_d_ts = [0.0] * nd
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


def _mark_decoder_dead(app: FastAPI, d_idx: int) -> None:
    if not global_args.pair_decode:
        return
    k = max(1, int(getattr(global_args, "prefillers_per_decoder", 1)))
    for p_i in range(d_idx * k, min((d_idx + 1) * k, len(app.state.pair_dead))):
        app.state.pair_dead[p_i] = True


def _pair_under_soft_caps(
    app: FastAPI, p_idx: int, *, is_sticky: bool = False
) -> bool:
    """Return True if prefiller p_idx and its paired decoder are under soft caps."""
    _ensure_ledger_state(app)
    dead = getattr(app.state, "pair_dead", None)
    if dead and (p_idx < 0 or p_idx >= len(dead) or dead[p_idx]):
        return False
    d_i = _decoder_for_prefiller(p_idx)
    k = max(1, int(getattr(global_args, "prefillers_per_decoder", 1)))
    p_tok = app.state.prefill_inflight_tokens[p_idx]
    dp_held = app.state.dp_decode_held_tokens[p_idx]
    dp_committed = p_tok + dp_held
    pair_p_tok = sum(app.state.prefill_inflight_tokens[d_i * k : (d_i + 1) * k])
    pair_d_committed = (
        app.state.decode_inflight_tokens[d_i] + pair_p_tok
        if global_args.pair_decode
        else 0
    )
    h_req = app.state.handoff_inflight_reqs[d_i] if global_args.pair_decode else 0
    d_inf = app.state.decode_inflight[d_i] if global_args.pair_decode else 0
    d_cap = global_args.decode_token_soft_cap
    dp_cap = getattr(global_args, "dp_kv_token_soft_cap", 620_000)
    h_cap = global_args.handoff_inflight_soft_cap
    live_only = bool(getattr(global_args, "live_soft_caps_only", False))
    max_d_inf = int(getattr(global_args, "max_pair_decode_inflight", 0))
    if not live_only:
        if d_cap > 0 and pair_d_committed > d_cap:
            return False
        if dp_cap > 0 and dp_committed > dp_cap:
            return False
    if h_cap > 0 and h_req >= h_cap:
        return False
    if max_d_inf > 0 and d_inf >= max_d_inf:
        return False
    if float(getattr(global_args, "metrics_poll_interval", 0.5)) > 0.0:
        now = time.monotonic()
        p_ts = app.state.live_p_ts[p_idx]
        p_kv_cap = float(os.environ.get("UKV_PROXY_P_KV_CAP", "0.78" if live_only else "0.85"))
        if is_sticky:
            p_kv_cap = float(os.environ.get("UKV_PROXY_STICKY_P_KV_CAP", str(p_kv_cap)))
        p_wait_cap = float(os.environ.get("UKV_PROXY_P_WAIT_CAP", "6.0"))
        sticky_ignore_p_wait = (
            is_sticky
            and os.environ.get("UKV_PROXY_STICKY_IGNORE_P_WAIT", "0") == "1"
        )
        if p_ts > 0.0 and (now - p_ts) <= 5.0:
            if app.state.live_p_kv[p_idx] > p_kv_cap:
                return False
            if (
                live_only
                and not sticky_ignore_p_wait
                and p_wait_cap > 0.0
                and app.state.live_p_wait[p_idx] >= p_wait_cap
            ):
                return False
        if global_args.pair_decode:
            d_ts = app.state.live_d_ts[d_i]
            d_kv_cap = float(os.environ.get("UKV_PROXY_D_KV_CAP", "0.80" if live_only else "0.85"))
            if d_ts > 0.0 and (now - d_ts) <= 5.0 and app.state.live_d_kv[d_i] > d_kv_cap:
                return False
    return True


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
    session = request.headers.get("x-dynamo-session-id") or request.headers.get(
        "x-correlation-id"
    )
    if getattr(global_args, "token_aware_least_loaded", False):
        if global_args.sticky_prefill and session:
            now = time.time()
            live = set(_live_pair_indices(app))
            if session in _session_p and _session_p[session] in live:
                cand = _session_p[session]
                if _pair_under_soft_caps(app, cand, is_sticky=True):
                    _session_seen[session] = now
                    return cand, d, "sticky_token_aware"
                p = _token_aware_pair(app)
                _session_p[session] = p
                _session_seen[session] = now
                return p, d, "sticky_overflow"
            parent = request.headers.get("x-dynamo-parent-session-id")
            if parent in _session_p and _session_p[parent] in live:
                cand = _session_p[parent]
                # Keep child subagents from piling onto a hot pair (e.g. 100+
                # subagents from one root) when decode_inflight approaches cap.
                d_c = _decoder_for_prefiller(cand)
                max_d_inf = int(getattr(global_args, "max_pair_decode_inflight", 0))
                child_d_ok = (
                    max_d_inf <= 0
                    or not global_args.pair_decode
                    or app.state.decode_inflight[d_c] < max(1, max_d_inf - 2)
                )
                if child_d_ok and _pair_under_soft_caps(app, cand):
                    _session_p[session] = cand
                    _session_seen[session] = now
                    return cand, d, "parent_token_aware"
                p = _token_aware_pair(app, is_new_session=True)
                _session_p[session] = p
                _session_seen[session] = now
                return p, d, "parent_overflow"
            p = _token_aware_pair(app, is_new_session=True)
            _session_p[session] = p
            _session_seen[session] = now
            return p, d, "new_token_aware"
        p = _token_aware_pair(app)
        return p, d, "token_aware"
    if getattr(global_args, "least_loaded", False):
        p = _least_loaded_pair(app)
        return p, d, "least_loaded"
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


def _compute_elastic_ratio(app: FastAPI, d_i: int) -> float | None:
    """Compute per-request elastic local residency ratio from live Decode KV usage."""
    r_max = float(os.environ.get("UKV_PROXY_ELASTIC_RATIO_MAX", "0.0"))
    if r_max <= 0.0:
        return None
    r_min = float(os.environ.get("UKV_PROXY_ELASTIC_RATIO_MIN", "0.12"))
    u_lo = float(os.environ.get("UKV_PROXY_ELASTIC_DKV_LO", "0.35"))
    u_hi = float(os.environ.get("UKV_PROXY_ELASTIC_DKV_HI", "0.65"))
    d_kv = 0.0
    if (
        hasattr(app.state, "live_d_kv")
        and 0 <= d_i < len(app.state.live_d_kv)
        and (time.monotonic() - app.state.live_d_ts[d_i]) <= 5.0
    ):
        d_kv = float(app.state.live_d_kv[d_i])
    inflight = (
        int(app.state.handoff_inflight_reqs[d_i])
        if hasattr(app.state, "handoff_inflight_reqs")
        and 0 <= d_i < len(app.state.handoff_inflight_reqs)
        else 0
    )
    eff_u = d_kv + 0.05 * inflight
    if eff_u <= u_lo:
        r = r_max
    elif eff_u >= u_hi:
        r = r_min
    else:
        r = r_max - (eff_u - u_lo) / max(u_hi - u_lo, 1e-6) * (r_max - r_min)
    return round(max(r_min, min(r_max, r)), 3)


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
) -> tuple[dict | None, Any, int | None]:
    is_import = getattr(global_args, "helper_mode", "store") == "import"
    h_req_id = request_id if is_import else f"{request_id}-h"
    response = await client.post(
        api,
        content=msgspec.json.encode(_helper_prefill_payload(req_data, api)),
        headers=_json_headers(h_req_id),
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
    parsed = msgspec.json.decode(body, type=_PrefillRespFast)
    h_params: dict | None = None
    if is_import:
        raw_p = parsed.kv_transfer_params or {}
        missing = [key for key in _HANDOFF_KEYS if not raw_p.get(key)]
        if missing:
            _stats["missing_handoff"] += 1
            raise RuntimeError(
                f"Helper import prefill {request_id} missing KV handoff: {missing!r}"
            )
        h_params = _build_import_kv_params(raw_p)
    ptids = parsed.prompt_token_ids if _raw_ptids_nonempty(parsed.prompt_token_ids) else None
    exact_tokens = _exact_tokens_from_resp(ptids, parsed.usage)
    return h_params, ptids, exact_tokens


def _handoff_log_path() -> str | None:
    explicit = getattr(global_args, "handoff_log", None)
    if explicit:
        return explicit
    req_log = getattr(global_args, "request_log", None)
    if req_log:
        return os.path.join(os.path.dirname(req_log), "handoff.jsonl")
    return None


def _write_handoff_timing(
    request_id: str,
    route: tuple,
    ctx_tokens: int,
    t_recv: float,
    t_p_done: float,
    t_d_first_chunk: float,
) -> None:
    path = _handoff_log_path()
    if not path:
        return
    rec = {
        "request_id": request_id,
        "prefill_index": route[0],
        "decode_index": route[1],
        "route": route[2],
        "ctx_tokens": ctx_tokens,
        "t_recv": round(t_recv, 6),
        "t_p_done": round(t_p_done, 6),
        "t_d_first_chunk": round(t_d_first_chunk, 6),
        "p_leg_s": round(t_p_done - t_recv, 4),
        "d_handoff_gap_s": round(t_d_first_chunk - t_p_done, 4),
        "ttft_s": round(t_d_first_chunk - t_recv, 4),
    }
    with open(path, "a", encoding="utf-8") as sink:
        sink.write(json.dumps(rec, ensure_ascii=False) + "\n")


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
) -> tuple[dict, Any, int | None]:
    response = await client.post(
        api,
        content=msgspec.json.encode(
            _prefill_payload(req_data, api, kv_params_override=kv_params_override)
        ),
        headers=_json_headers(request_id),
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
    parsed = msgspec.json.decode(body, type=_PrefillRespFast)
    params = parsed.kv_transfer_params or {}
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
    ptids = parsed.prompt_token_ids if _raw_ptids_nonempty(parsed.prompt_token_ids) else None
    exact_tokens = _exact_tokens_from_resp(ptids, parsed.usage)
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
    t_recv_wall: float = 0.0,
    t_p_done_wall: float = 0.0,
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
                "POST",
                api,
                content=msgspec.json.encode(body),
                headers=_json_headers(request_id),
            ) as response:
                await _raise_for_decode(response, request_id)
                async for payload in _sse_payloads(response):
                    if handoff_pending:
                        app.state.handoff_inflight_reqs[route[1]] -= 1
                        handoff_pending = False
                        if t_recv_wall > 0.0:
                            _write_handoff_timing(
                                request_id,
                                route,
                                initial_ctx_tokens,
                                t_recv_wall,
                                t_p_done_wall,
                                time.time(),
                            )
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
                        delta = new_ctx - cur_d_tok
                        app.state.decode_inflight_tokens[route[1]] += delta
                        app.state.dp_decode_held_tokens[route[0]] += delta
                        cur_d_tok = new_ctx
                    if not preempted or any(
                        (c.get("delta") or {}).get("content")
                        or (c.get("delta") or {}).get(st.reasoning_key)
                        or c.get("text")
                        for c in obj.get("choices") or []
                    ):
                        yield _sse(obj)
        except httpx.ConnectError:
            _mark_decoder_dead(app, route[1])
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
                app.state.dp_decode_held_tokens[route[0]] -= cur_d_tok
                cur_d_tok = 0
                if getattr(global_args, "token_aware_least_loaded", False):
                    new_p = _token_aware_pair(app)
                    new_d = (
                        _decoder_for_prefiller(new_p)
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
                    app.state.dp_decode_held_tokens[route[0]] += new_d_tok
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
                                delta = new_ctx - cur_d_tok
                                app.state.decode_inflight_tokens[route[1]] += delta
                                app.state.dp_decode_held_tokens[route[0]] += delta
                                cur_d_tok = new_ctx
                            if chunk is not None:
                                yield _sse(chunk)
            except Exception as exc:
                if isinstance(exc, httpx.ConnectError):
                    _mark_decoder_dead(app, route[1])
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
        app.state.dp_decode_held_tokens[route[0]] -= cur_d_tok
        app.state.decode_inflight[route[1]] -= 1
        _stats["in_flight"] -= 1


def _decode_req_data(
    req_data: dict, api: str, prompt_token_ids: Any
) -> dict:
    if (
        not getattr(global_args, "forward_prompt_token_ids", False)
        or api != "/chat/completions"
        or not _raw_ptids_nonempty(prompt_token_ids)
        or req_data.get("echo")
    ):
        return req_data
    out = dict(req_data, prompt_token_ids=prompt_token_ids)
    out["messages"] = []
    return out


async def _handle(api: str, request: Request):
    t_recv_wall = time.time()
    req_data = msgspec.json.decode(await request.body())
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
            d_fresh = (
                _decoder_for_prefiller(p_fresh)
                if global_args.pair_decode
                else route[1]
            )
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
    p_kv_override = helper_import_params
    elastic_r = _compute_elastic_ratio(app, route[1])
    if elastic_r is not None:
        if p_kv_override is not None:
            p_kv_override = dict(p_kv_override, unified_kv_resident_ratio=elastic_r)
        else:
            p_kv_override = {
                "do_remote_decode": True,
                "do_remote_prefill": False,
                "remote_engine_id": None,
                "remote_block_ids": None,
                "remote_host": None,
                "remote_port": None,
                "unified_kv_resident_ratio": elastic_r,
            }
    try:
        params, prompt_token_ids, exact_tokens = await _prefill_ex(
            app.state.prefill[route[0]],
            api,
            p_req_data,
            request_id,
            kv_params_override=p_kv_override,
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
    t_p_done_wall = time.time()
    app.state.prefill_inflight[route[0]] -= 1
    app.state.prefill_inflight_tokens[route[0]] -= p_ledger_tokens
    app.state.decode_inflight[route[1]] += 1
    app.state.decode_inflight_tokens[route[1]] += ctx_tokens
    app.state.dp_decode_held_tokens[route[0]] += ctx_tokens
    app.state.handoff_inflight_reqs[route[1]] += 1
    d_req = _decode_req_data(req_data, api, final_ptids)
    if (
        req_data.get("stream")
        and global_args.ukv_max_resubmits > 0
        and (req_data.get("n") or 1) == 1
    ):
        return StreamingResponse(
            _resumable_stream(
                app,
                api,
                d_req,
                request_id,
                route,
                params,
                ctx_tokens,
                t_recv_wall=t_recv_wall,
                t_p_done_wall=t_p_done_wall,
            ),
            media_type="text/event-stream",
        )
    decode_data = dict(d_req, kv_transfer_params=params)
    decode = app.state.decode[route[1]]

    async def generate_stream():
        handoff_pending = True
        try:
            async with decode.stream(
                "POST",
                api,
                content=msgspec.json.encode(decode_data),
                headers=_json_headers(request_id),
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
                        _write_handoff_timing(
                            request_id,
                            route,
                            ctx_tokens,
                            t_recv_wall,
                            t_p_done_wall,
                            time.time(),
                        )
                    yield chunk
        except httpx.ConnectError:
            _mark_decoder_dead(app, route[1])
            raise
        finally:
            if handoff_pending:
                app.state.handoff_inflight_reqs[route[1]] -= 1
            app.state.decode_inflight_tokens[route[1]] -= ctx_tokens
            app.state.dp_decode_held_tokens[route[0]] -= ctx_tokens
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
    _ensure_ledger_state(request.app)
    counts = _live_sessions(len(request.app.state.prefill), time.time())
    return JSONResponse(
        content={
            "status": "ok",
            **_stats,
            "live_sessions_per_prefill": counts,
            "prefill_inflight": list(request.app.state.prefill_inflight),
            "decode_inflight": list(request.app.state.decode_inflight),
            "prefill_inflight_tokens": list(request.app.state.prefill_inflight_tokens),
            "dp_decode_held_tokens": list(request.app.state.dp_decode_held_tokens),
            "decode_inflight_tokens": list(request.app.state.decode_inflight_tokens),
            "handoff_inflight_reqs": list(request.app.state.handoff_inflight_reqs),
            "live_p_kv": list(request.app.state.live_p_kv),
            "live_p_wait": list(request.app.state.live_p_wait),
            "live_d_kv": list(request.app.state.live_d_kv),
            "live_d_wait": list(request.app.state.live_d_wait),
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
