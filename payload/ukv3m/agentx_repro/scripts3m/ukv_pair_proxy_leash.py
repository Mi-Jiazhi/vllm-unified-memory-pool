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
import math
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
    "leash_redirects": 0,
    "leash_rho_to_free": 0,
    "leash_ledger_to_free": 0,
    "leash_to_lender": 0,
    "helper_gate_waits": 0,
    "helper_gate_wait_s_sum": 0.0,
    "helper_gate_timeouts": 0,
    "helper_gate_entries": 0,
    "helper_gate_grants": 0,
    "helper_idle_fit_grants": 0,
    "helper_idle_fit_quota_blocked_entries": 0,
    "helper_idle_fit_sample_errors": 0,
    "helper_idle_fit_samples": 0,
    "helper_idle_fit_idle_samples": 0,
    "helper_idle_fit_idle_samples_with_headroom": 0,
    "helper_idle_fit_quarantines": 0,
    "helper_gate_trace_errors": 0,
    "import_probe_waits": 0,
    "import_probe_wait_s_sum": 0.0,
    "import_probe_timeouts": 0,
    "import_probe_fast_hits": 0,
}
PREEMPTED_STOP_REASON = "ukv_preempted"
LEASH_REDIRECT_STOP_REASON = "ukv_leash_redirect"


class LeashRedirectError(Exception):
    """Raised when a lender's admission guard rejects a direct prefill."""
    pass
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


def _parse_vllm_metrics(text: str) -> tuple[float | None, float | None, float | None]:
    kv_perc: float | None = None
    waiting: float | None = None
    running: float | None = None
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
        elif line.startswith("vllm:num_requests_running"):
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                try:
                    running = float(parts[1])
                except ValueError:
                    pass
    return kv_perc, waiting, running


def _parse_leash_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line[0] == "#" or not line.startswith("vllm:ukv_leash_"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2:
            key = parts[0].split("{", 1)[0]
            try:
                out[key] = float(parts[1])
            except ValueError:
                pass
    return out


# Dedicated Mistral helper: no prefix reuse is assumed for the incoming prompt.
# The engine has one 16-token and one 64-token group; allow one extra scheduling
# chunk for alignment/lookahead, and leave a further 10% of the whole pool free.
_HELPER_FIT_MAX_TOKENS = 786432
_HELPER_FIT_PADDING = 2048
_HELPER_FIT_SAMPLE_TTL = 1.0
_HELPER_METRIC = re.compile(
    r'vllm:(kv_cache_usage_perc|num_requests_waiting|num_requests_running)'
    r'(\{.*\})?\s+(\S+)'
)


@dataclass
class _HelperPosition:
    changed: float = 0.0
    sample: tuple[float, float, float, float] | None = None  # start, KV, wait, run
    borrowed: int = 0  # retired only when the receiver confirms the handoff
    quarantined: bool = False
    # Identity-keyed claims survive HTTP failures. Never infer retirement from a gauge.
    held_blocks: dict["_HelperClaim", int] = field(default_factory=dict)


def _parse_helper_metrics(text: str, h: int) -> tuple[float, float, float]:
    """Require one complete series for the actual DP rank on this endpoint."""
    from prometheus_client.parser import parse_labels

    values = {}
    labels = None
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        match = _HELPER_METRIC.fullmatch(line)
        if match is None:
            if re.match(r'vllm:(kv_cache_usage_perc|num_requests_waiting|num_requests_running)\b', line):
                raise ValueError("malformed helper metric")
            continue
        name, series, raw = match.groups()
        series = parse_labels(series[1:-1]) if series else {}
        if series.get("engine") != str(h):
            raise ValueError("unexpected helper engine on dedicated endpoint")
        value = float(raw)
        if name in values or (labels is not None and series != labels):
            raise ValueError("ambiguous helper metrics")
        if not math.isfinite(value) or value < 0:
            raise ValueError("invalid helper metric")
        values[name], labels = value, series
    kv = values["kv_cache_usage_perc"]
    wait, run = values["num_requests_waiting"], values["num_requests_running"]
    if kv > 1 or not wait.is_integer() or not run.is_integer():
        raise ValueError("out-of-range helper metric")
    return kv, wait, run


def _helper_blocks(exact_tokens=None):
    length = _HELPER_FIT_MAX_TOKENS if exact_tokens is None else exact_tokens
    return _leash_est_local_blocks(length + _HELPER_FIT_PADDING)


def _helper_has_headroom(app, h, kv):
    # /metrics serves the last published scheduler step, not an allocator read.
    # In this dedicated pool, independently cover every unacknowledged export.
    # No cross-request reuse is credited. A missing ledger entry fails closed.
    pos = app.state.helper_positions[h]
    if len(pos.held_blocks) != app.state.helper_lease_inflight[h]:
        return False
    pool = getattr(global_args, "helper_fit_min_pool_blocks", 0)
    occupied = max(math.ceil(kv * pool), sum(pos.held_blocks.values()))
    return pool > 0 and occupied + _helper_blocks() <= pool * 9 // 10


async def _poll_helper_once(app, client, h, url):
    pos = app.state.helper_positions[h]
    started = time.monotonic()
    try:
        async with asyncio.timeout(0.4):
            response = await client.get(url)
            response.raise_for_status()
            kv, wait, run = _parse_helper_metrics(response.text, h)
    except Exception:
        pos.sample = None
        _stats["helper_idle_fit_sample_errors"] += 1
    else:
        pos.sample = (started, kv, wait, run)
        _stats["helper_idle_fit_samples"] += 1
        if (not app.state.helper_dead[h] and not pos.quarantined
                and app.state.helper_inflight[h] == 0
                and app.state.helper_lease_inflight[h] in (1, 2)
                and started > pos.changed and wait == run == 0
                and time.monotonic() - started <= _HELPER_FIT_SAMPLE_TTL):
            _stats["helper_idle_fit_idle_samples"] += 1
            _stats["helper_idle_fit_idle_samples_with_headroom"] += int(
                _helper_has_headroom(app, h, kv)
            )
    _notify_leash_gate(app)


async def _poll_helper_loop(app, h, url, interval):
    async with httpx.AsyncClient(timeout=0.4, trust_env=False) as client:
        while True:
            await _poll_helper_once(app, client, h, url)
            await asyncio.sleep(interval)


async def _poll_metrics_once(app: FastAPI, client: httpx.AsyncClient) -> None:
    p_hosts = getattr(global_args, "prefiller_hosts", ())
    p_ports = getattr(global_args, "prefiller_ports", ())
    d_hosts = getattr(global_args, "decoder_hosts", ())
    d_ports = getattr(global_args, "decoder_ports", ())

    async def _fetch(url: str) -> tuple[float | None, float | None, float | None, dict[str, float]] | None:
        try:
            resp = await client.get(url)
            if resp.status_code != 200:
                return None
            kv_v, w_v, r_v = _parse_vllm_metrics(resp.text)
            lm = _parse_leash_metrics(resp.text)
            return kv_v, w_v, r_v, lm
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
            kv_v, w_v, r_v, lm = res
            if kv_v is not None:
                app.state.live_p_kv[i] = kv_v
            if w_v is not None:
                app.state.live_p_wait[i] = w_v
            if r_v is not None and i < len(app.state.live_p_run):
                app.state.live_p_run[i] = r_v
            if lm:
                if "vllm:ukv_leash_local_cap_blocks" in lm:
                    app.state.leash_local_cap[i] = int(lm["vllm:ukv_leash_local_cap_blocks"])
                if "vllm:ukv_leash_lend_cap_blocks" in lm:
                    app.state.leash_lend_cap[i] = int(lm["vllm:ukv_leash_lend_cap_blocks"])
                if "vllm:ukv_leash_r_local_blocks" in lm:
                    app.state.live_leash_r_local[i] = int(lm["vllm:ukv_leash_r_local_blocks"])
                if "vllm:ukv_leash_l_committed_blocks" in lm:
                    app.state.live_leash_l_committed[i] = int(lm["vllm:ukv_leash_l_committed_blocks"])
            if kv_v is not None or w_v is not None or r_v is not None:
                app.state.live_p_ts[i] = now
    for d_i, res in enumerate(results[np:]):
        if isinstance(res, tuple) and d_i < len(app.state.live_d_kv):
            kv_v, w_v, r_v, _ = res
            if kv_v is not None:
                app.state.live_d_kv[d_i] = kv_v
            if w_v is not None:
                app.state.live_d_wait[d_i] = w_v
            if r_v is not None and d_i < len(app.state.live_d_run):
                app.state.live_d_run[d_i] = r_v
            if kv_v is not None or w_v is not None or r_v is not None:
                app.state.live_d_ts[d_i] = now
    _notify_leash_gate(app)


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
    app.state.live_p_run = [0.0] * len(app.state.prefill)
    app.state.live_p_ts = [0.0] * len(app.state.prefill)
    app.state.direct_inflight = [0] * len(app.state.prefill)
    app.state.import_inflight = [0] * len(app.state.prefill)
    app.state.import_inflight_frac = [0.0] * len(app.state.prefill)
    app.state.live_d_kv = [0.0] * len(app.state.decode)
    app.state.live_d_wait = [0.0] * len(app.state.decode)
    app.state.live_d_run = [0.0] * len(app.state.decode)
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
    app.state.helper_positions = [_HelperPosition() for _ in app.state.helpers]
    app.state.helper_gate_log = _open_helper_gate_log()
    helper_polls = []
    if getattr(global_args, "helper_idle_fit", False) and poll_interval > 0:
        for h, (host, port) in enumerate(zip(h_hosts, h_ports)):
            helper_polls.append(asyncio.create_task(_poll_helper_loop(
                app, h, f"http://{host}:{port}/metrics", poll_interval
            )))
    try:
        yield
    finally:
        for task in helper_polls:
            task.cancel()
        if helper_polls:
            await asyncio.gather(*helper_polls, return_exceptions=True)
        if poll_task is not None:
            poll_task.cancel()
            try:
                await poll_task
            except asyncio.CancelledError:
                pass
        for client in app.state.prefill + app.state.decode + app.state.helpers:
            await client.aclose()
        if app.state.helper_gate_log is not None:
            app.state.helper_gate_log.close()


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
        "--helper-max-lease-tokens",
        type=int,
        default=0,
        help="max concurrent held export lease tokens per helper rank (0 = unlimited)",
    )
    parser.add_argument(
        "--helper-idle-fit", action="store_true",
        help="allow one measured idle compute behind 1-2 held imports on dedicated Mistral helpers",
    )
    parser.add_argument(
        "--helper-fit-min-pool-blocks", type=int, default=0, metavar="BLOCKS",
        help="current startup's verified lower bound across helper pools (0 disables extra grants)",
    )
    parser.add_argument(
        "--helper-prereserve-lender",
        action="store_true",
        help="gate helper dispatch on helper lease cap + lender lend_cap pre-reservation",
    )
    parser.add_argument(
        "--helper-gate-timeout",
        type=float,
        default=90.0,
        help="max seconds a request waits at the helper/lender admission gate",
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
    parser.add_argument(
        "--leash-policy",
        choices=("none", "lwg", "ftg", "lw_free", "ft_live", "at_live", "kv_bal"),
        default="none",
        help="LEASH routing policy: none, lwg, ftg, lw_free, ft_live, at_live, kv_bal",
    )
    parser.add_argument("--leash-spill-kv-cap", type=float, default=0.85)
    parser.add_argument("--leash-local-kv-guard", type=float, default=0.55)
    parser.add_argument("--leash-import-kv-cap", type=float, default=0.96)
    parser.add_argument("--leash-import-probe-timeout", type=float, default=20.0)
    parser.add_argument("--leash-import-run-reserve", type=float, default=0.072)
    parser.add_argument("--leash-theta", type=float, default=15.0)
    parser.add_argument("--leash-lend-frac", type=float, default=0.0)
    parser.add_argument("--leash-pool-blocks", type=int, default=53877)
    parser.add_argument("--leash-slack-frac", type=float, default=0.02)
    parser.add_argument("--leash-ws-per-tok", type=float, default=0.5)
    parser.add_argument("--leash-step-budget", type=int, default=2048)
    parser.add_argument("--leash-cold-frac", type=float, default=0.88)
    args = parser.parse_args()
    if args.helper_idle_fit and (args.helper_mode != "import" or args.leash_policy == "none"):
        parser.error("--helper-idle-fit requires dedicated import helpers and a LEASH policy")
    if args.helper_fit_min_pool_blocks < 0:
        parser.error("--helper-fit-min-pool-blocks cannot be negative")
    if args.pair_decode and len(args.prefiller_ports) != len(args.decoder_ports) * args.prefillers_per_decoder:
        parser.error(
            "--pair-decode needs len(prefillers) == len(decoders) * --prefillers-per-decoder"
        )
    return args


def _decoder_for_prefiller(p_idx: int) -> int:
    k = max(1, int(getattr(global_args, "prefillers_per_decoder", 1)))
    return p_idx // k


# session -> P index; session -> last request wall time; session -> last prompt tokens.
_session_p: dict[str, int] = {}
_session_seen: dict[str, float] = {}
_session_ctx: dict[str, int] = {}
_session_chars: dict[str, int] = {}
_session_h: dict[str, int] = {}


def _leash_est_local_blocks(tokens: int) -> int:
    n = max(1, int(tokens))
    return ((n + 15) // 16) + ((n + 63) // 64)


def _leash_est_cold_blocks(tokens: int) -> int:
    n = max(1, int(tokens))
    cold_frac = float(getattr(global_args, "leash_cold_frac", 0.88))
    return int(math.ceil(cold_frac * ((n + 15) // 16)))


def _leash_default_caps() -> tuple[int, int]:
    c = int(getattr(global_args, "leash_pool_blocks", 61400))
    x = float(getattr(global_args, "leash_lend_frac", 0.0))
    s = int(float(getattr(global_args, "leash_slack_frac", 0.02)) * c)
    lend_cap = int(x * c) if x > 0.0 else c
    local_budget = max(0, c - lend_cap - s)
    ws_full = int(
        math.ceil(
            int(getattr(global_args, "leash_step_budget", 2048))
            * float(getattr(global_args, "leash_ws_per_tok", 0.5))
        )
    )
    w = min(ws_full, int(0.5 * local_budget))
    return max(0, local_budget - w), lend_cap


def _leash_lender_fits_local(app: FastAPI, p_idx: int, est_tokens: int) -> bool:
    need = _leash_est_local_blocks(est_tokens)
    cap = app.state.leash_local_cap[p_idx]
    used = max(
        app.state.leash_shadow_local[p_idx],
        app.state.live_leash_r_local[p_idx],
    )
    return (used + need) <= cap


def _notify_leash_gate(app: FastAPI) -> None:
    ev = getattr(app.state, "leash_gate_event", None)
    if ev is not None:
        ev.set()
        app.state.leash_gate_event = asyncio.Event()


def _leash_lender_fits_lent(
    app: FastAPI, p_idx: int, est_tokens: int, extra_blocks: int = 0
) -> bool:
    need = _leash_est_cold_blocks(est_tokens) + extra_blocks
    cap = app.state.leash_lend_cap[p_idx]
    used = max(
        app.state.leash_shadow_lent[p_idx],
        app.state.live_leash_l_committed[p_idx],
    )
    return (used + need) <= cap


def _leash_import_need_frac(tokens: int) -> float:
    """Exact fraction of a lender's KV pool required by allocate_slots()."""
    pool_blocks = max(1, int(getattr(global_args, "leash_pool_blocks", 114097)))
    return float(_leash_est_local_blocks(tokens)) / float(pool_blocks)


def _leash_eff_local_kv(app: FastAPI, p_idx: int) -> float:
    """Live physical KV usage plus any in-flight imports targeted at lender p_idx."""
    return app.state.live_p_kv[p_idx] + app.state.import_inflight_frac[p_idx]


def _leash_eff_import_kv(app: FastAPI, p_idx: int) -> float:
    """Effective occupied KV fraction for admitting a 0-token import on lender p_idx."""
    run_res = float(getattr(global_args, "leash_import_run_reserve", 0.072))
    has_run = (app.state.live_p_run[p_idx] > 0.0) or (app.state.direct_inflight[p_idx] > 0)
    return (
        app.state.live_p_kv[p_idx]
        + app.state.import_inflight_frac[p_idx]
        + (run_res if has_run else 0.0)
    )


def _helper_quota_open(app, h, est_tokens):
    count_cap = getattr(global_args, "helper_max_lease_inflight", 0)
    token_cap = getattr(global_args, "helper_max_lease_tokens", 0)
    held = app.state.helper_lease_inflight[h]
    return ((count_cap <= 0 or held < count_cap) and
            (token_cap <= 0 or not held or
             app.state.helper_lease_tokens[h] + est_tokens <= token_cap))


def _single_helper_prompt(api, data):
    if any(data.get(k) not in (None, 1) for k in ("n", "best_of")):
        return False
    if data.get("use_beam_search"):
        return False
    if api == "/chat/completions":
        ids = data.get("prompt_token_ids")
        return ids is None or (isinstance(ids, list) and len(ids) <= _HELPER_FIT_MAX_TOKENS)
    prompt = data.get("prompt")
    return isinstance(prompt, str) or (
        isinstance(prompt, list) and 0 < len(prompt) <= _HELPER_FIT_MAX_TOKENS
        and all(type(x) is int for x in prompt)
    )


def _helper_options(app, live, est_tokens, single=True):
    """Choose the ordinary class first. The caller never authorizes a route hint."""
    normal, extra = [], []
    enabled = getattr(global_args, "helper_idle_fit", False)
    if enabled and not single:
        return [], False  # One lease must cover exactly one sequence, even on the normal path.
    compute_cap = (getattr(global_args, "helper_max_compute_inflight", 0) or
                   getattr(global_args, "helper_max_inflight", 0))
    now = time.monotonic()
    for h in live:
        if app.state.helper_dead[h]:
            continue
        ordinary = _helper_quota_open(app, h, est_tokens)
        if not enabled:
            if ordinary:
                normal.append(h)
            continue
        pos = app.state.helper_positions[h]
        computing, held = app.state.helper_inflight[h], app.state.helper_lease_inflight[h]
        if pos.quarantined or (compute_cap > 0 and computing >= compute_cap):
            continue
        if ordinary:
            # A borrowed lease can outlive both older leases. Do not interpret
            # their retirement as permission for another normal compute.
            if not pos.borrowed:
                normal.append(h)
            continue
        if not single or computing != 0 or held not in (1, 2) or pos.sample is None:
            continue
        start, kv, wait, run = pos.sample
        if (start <= pos.changed or not 0 <= now - start <= _HELPER_FIT_SAMPLE_TTL
                or wait != 0 or run != 0):
            continue
        if _helper_has_headroom(app, h, kv):
            extra.append(h)
    return (normal, False) if normal else (extra, True)


def _helper_changed(app, h):
    pos = app.state.helper_positions[h]
    pos.changed = time.monotonic()
    pos.sample = None
    _notify_leash_gate(app)


@dataclass(eq=False)
class _HelperClaim:
    h: int
    tokens: int
    tail: int
    extra: bool
    computing: bool = True
    held: bool = True
    grant_sample: tuple | None = None

    @classmethod
    def start(cls, app, h, tokens, tail, extra=False):
        state = app.state
        pos = state.helper_positions[h]
        claim = cls(h, tokens, tail, extra, grant_sample=pos.sample if extra else None)
        state.helper_inflight[h] += 1
        state.helper_lease_inflight[h] += 1
        state.helper_lease_tokens[h] += tokens
        state.helper_inflight_tokens[h] += tokens
        state.helper_inflight_tail[h] += tail
        if getattr(global_args, "helper_idle_fit", False):
            pos.held_blocks[claim] = _helper_blocks()
            pos.borrowed += int(extra)
            _helper_changed(app, h)
        _stats["helper_routed"] += 1
        _stats["helper_gate_grants"] += 1
        _stats["helper_idle_fit_grants"] += int(extra)
        return claim

    def record_export(self, app, exact_tokens):
        if exact_tokens is None:
            return  # Keep the maximum charged at dispatch.
        if type(exact_tokens) is not int or not 0 < exact_tokens <= _HELPER_FIT_MAX_TOKENS:
            raise RuntimeError("Helper prompt length outside verified model bound")
        app.state.helper_positions[self.h].held_blocks[self] = _helper_blocks(exact_tokens)

    def finish_compute(self, app):
        if self.computing:
            self.computing = False
            app.state.helper_inflight_tokens[self.h] -= self.tokens
            app.state.helper_inflight_tail[self.h] -= self.tail
            app.state.helper_inflight[self.h] -= 1
            if getattr(global_args, "helper_idle_fit", False):
                _helper_changed(app, self.h)

    def release(self, app, *, confirmed):
        if not self.held:
            return
        self.held = False
        pos = app.state.helper_positions[self.h]
        if not confirmed and getattr(global_args, "helper_idle_fit", False):
            # The POST may already have reached the engine. Without an ACK we
            # cannot retire this export or dispatch on this rank again this run.
            _stats["helper_idle_fit_quarantines"] += int(not pos.quarantined)
            pos.quarantined = True
            _helper_changed(app, self.h)
            return
        if getattr(global_args, "helper_idle_fit", False):
            del pos.held_blocks[self]
        app.state.helper_lease_inflight[self.h] -= 1
        app.state.helper_lease_tokens[self.h] -= self.tokens
        pos.borrowed -= int(self.extra)
        _notify_leash_gate(app)


async def _acquire_helper_slot(
    app: FastAPI,
    est_tokens: int,
    sticky_h: int | None = None,
    *, tail: int, pinned_h: int | None = None, single: bool = True,
) -> _HelperClaim:
    """Check capacity and charge the selected position without yielding."""
    _ensure_ledger_state(app)
    enabled = getattr(global_args, "helper_idle_fit", False)
    if enabled and not single:
        raise RuntimeError("Cannot bound a multi-sequence helper export")
    timeout_s = float(getattr(global_args, "helper_gate_timeout", 90.0))
    lend_frac = float(getattr(global_args, "leash_lend_frac", 0.0))
    t0 = time.monotonic()
    deadline = t0 + max(0.0 if enabled else 1.0, timeout_s)
    waited = False

    while True:
        m = len(app.state.helpers)
        live_helpers = [h for h in range(m) if not app.state.helper_dead[h]
                        and (pinned_h is None or pinned_h == h)
                        and not (enabled and app.state.helper_positions[h].quarantined)]
        if not live_helpers:
            raise RuntimeError("No live helper prefillers available")
        elig_helpers, extra = _helper_options(app, live_helpers, est_tokens, single)
        if enabled and not waited and not any(
            _helper_quota_open(app, h, est_tokens) for h in live_helpers
        ):
            _stats["helper_idle_fit_quota_blocked_entries"] += 1
        live_lenders = _live_pair_indices(app)
        lent_ok = (
            True
            if lend_frac <= 0.0
            else any(_leash_lender_fits_lent(app, p, est_tokens) for p in live_lenders)
        )
        if elig_helpers and lent_ok:
            min_tail = min(app.state.helper_inflight_tail[h] for h in elig_helpers)
            if (
                sticky_h is not None
                and sticky_h in elig_helpers
                and app.state.helper_inflight_tail[sticky_h] <= min_tail + 16384
            ):
                h_sel = sticky_h
            else:
                start_h = app.state.helper_rr_counter % m
                app.state.helper_rr_counter += 1
                h_sel = min(
                    elig_helpers,
                    key=lambda h: (
                        app.state.helper_inflight_tail[h],
                        app.state.helper_lease_inflight[h],
                        app.state.helper_inflight[h],
                        (h - start_h) % m,
                    ),
                )
            if waited:
                _stats["helper_gate_wait_s_sum"] += time.monotonic() - t0
            return _HelperClaim.start(app, h_sel, est_tokens, tail, extra)

        now = time.monotonic()
        if now >= deadline:
            _stats["helper_gate_timeouts"] += 1
            if waited:
                _stats["helper_gate_wait_s_sum"] += now - t0
            if enabled:
                raise TimeoutError("No admissible helper before gate timeout")
            h_cands = elig_helpers if elig_helpers else live_helpers
            h_sel = min(
                h_cands,
                key=lambda h: (
                    app.state.helper_lease_inflight[h],
                    app.state.helper_inflight_tail[h],
                ),
            )
            return _HelperClaim.start(app, h_sel, est_tokens, tail)

        if not waited:
            waited = True
            _stats["helper_gate_waits"] += 1
        ev = getattr(app.state, "leash_gate_event", None)
        if ev is None:
            ev = asyncio.Event()
            app.state.leash_gate_event = ev
        try:
            await asyncio.wait_for(ev.wait(), timeout=min(0.20, deadline - now))
        except asyncio.TimeoutError:
            pass


async def _acquire_import_lender_slot(
    app: FastAPI,
    known_tokens: int,
) -> tuple[int, int, float]:
    """Post-helper dynamic landing-strip probe across all live lenders.

    Waits briefly at the proxy (woken every 0.2s by live /metrics and by Decode
    completions) until ANY lender has enough physical free blocks to admit the
    0-token OOB RDMA import immediately, instead of pinning to a crowded lender.
    Atomically reserves ``import_inflight``, ``import_inflight_frac``, and
    ``leash_shadow_lent`` before returning ``(p_sel, cold_blks, need_frac)``.
    """
    _ensure_ledger_state(app)
    need_frac = _leash_import_need_frac(known_tokens)
    cold_blks = _leash_est_cold_blocks(known_tokens)
    imp_cap = float(getattr(global_args, "leash_import_kv_cap", 0.96))
    timeout_s = float(getattr(global_args, "leash_import_probe_timeout", 20.0))
    lend_frac = float(getattr(global_args, "leash_lend_frac", 0.0))
    t0 = time.monotonic()
    deadline = t0 + max(0.0, timeout_s)
    waited = False

    while True:
        live = _live_pair_indices(app)
        n = len(app.state.prefill)
        fitting = [
            p
            for p in live
            if (_leash_eff_import_kv(app, p) + need_frac) <= imp_cap
            and (lend_frac <= 0.0 or _leash_lender_fits_lent(app, p, known_tokens))
        ]
        if fitting:
            start_p = app.state.rr_counter % n
            app.state.rr_counter += 1
            p_sel = min(
                fitting,
                key=lambda p: (
                    app.state.import_inflight[p],
                    1
                    if (app.state.live_p_run[p] > 0.0 or app.state.direct_inflight[p] > 0)
                    else 0,
                    round(_leash_eff_import_kv(app, p), 3),
                    app.state.decode_inflight[_decoder_for_prefiller(p)],
                    (p - start_p) % n,
                ),
            )
            app.state.import_inflight[p_sel] += 1
            app.state.import_inflight_frac[p_sel] += need_frac
            app.state.leash_shadow_lent[p_sel] += cold_blks
            if waited:
                _stats["import_probe_wait_s_sum"] += time.monotonic() - t0
            else:
                _stats["import_probe_fast_hits"] += 1
            return p_sel, cold_blks, need_frac

        now = time.monotonic()
        if now >= deadline:
            if waited:
                _stats["import_probe_timeouts"] += 1
                _stats["import_probe_wait_s_sum"] += now - t0
            start_p = app.state.rr_counter % n
            app.state.rr_counter += 1
            cands = (
                [p for p in live if _leash_lender_fits_lent(app, p, known_tokens)]
                if lend_frac > 0.0
                else live
            )
            if not cands:
                cands = live
            p_sel = min(
                cands,
                key=lambda p: (
                    round(_leash_eff_import_kv(app, p), 3),
                    app.state.import_inflight[p],
                    app.state.decode_inflight[_decoder_for_prefiller(p)],
                    (p - start_p) % n,
                ),
            )
            app.state.import_inflight[p_sel] += 1
            app.state.import_inflight_frac[p_sel] += need_frac
            app.state.leash_shadow_lent[p_sel] += cold_blks
            return p_sel, cold_blks, need_frac

        if not waited:
            waited = True
            _stats["import_probe_waits"] += 1
        ev = getattr(app.state, "leash_gate_event", None)
        if ev is None:
            ev = asyncio.Event()
            app.state.leash_gate_event = ev
        try:
            await asyncio.wait_for(ev.wait(), timeout=min(0.15, deadline - now))
        except asyncio.TimeoutError:
            pass


async def _acquire_helper_and_lender_slot(
    app: FastAPI,
    est_tokens: int,
    sticky_h: int | None = None,
) -> tuple[int, int, int]:
    """Gate helper dispatch on (A) helper lease/token cap and (B) lender lend_cap.

    Atomically pre-reserves ``cold_blks`` on the chosen lender's
    ``leash_shadow_lent`` before returning ``(helper_idx, p_res, cold_blks)``.
    """
    if getattr(global_args, "helper_idle_fit", False):
        raise RuntimeError("Idle-fit uses the atomic helper admission gate only")
    _ensure_ledger_state(app)
    max_lease = int(getattr(global_args, "helper_max_lease_inflight", 0))
    max_lease_tok = int(getattr(global_args, "helper_max_lease_tokens", 0))
    timeout_s = float(getattr(global_args, "helper_gate_timeout", 90.0))
    cold_blks = _leash_est_cold_blocks(est_tokens)
    t0 = time.monotonic()
    deadline = t0 + max(1.0, timeout_s)
    waited = False

    while True:
        m = len(app.state.helpers)
        live_helpers = [h for h in range(m) if not app.state.helper_dead[h]]
        if not live_helpers:
            raise RuntimeError("No live helper prefillers available")
        elig_helpers = [
            h
            for h in live_helpers
            if (max_lease <= 0 or app.state.helper_lease_inflight[h] < max_lease)
            and (
                max_lease_tok <= 0
                or app.state.helper_lease_inflight[h] == 0
                or (app.state.helper_lease_tokens[h] + est_tokens) <= max_lease_tok
            )
        ]
        live_lenders = _live_pair_indices(app)
        fitting_lent = [
            p for p in live_lenders if _leash_lender_fits_lent(app, p, est_tokens)
        ]
        if elig_helpers and fitting_lent:
            min_tail = min(app.state.helper_inflight_tail[h] for h in elig_helpers)
            if (
                sticky_h is not None
                and sticky_h in elig_helpers
                and app.state.helper_inflight_tail[sticky_h] <= min_tail + 16384
            ):
                h_sel = sticky_h
            else:
                start_h = app.state.helper_rr_counter % m
                app.state.helper_rr_counter += 1
                h_sel = min(
                    elig_helpers,
                    key=lambda h: (
                        app.state.helper_inflight_tail[h],
                        app.state.helper_lease_inflight[h],
                        app.state.helper_inflight[h],
                        (h - start_h) % m,
                    ),
                )
            n = len(app.state.prefill)
            start_p = app.state.rr_counter % n
            app.state.rr_counter += 1
            p_sel = min(
                fitting_lent,
                key=lambda p: (
                    1 if app.state.prefill_inflight[p] > 0 else 0,
                    round(app.state.live_p_kv[p], 2),
                    app.state.decode_inflight[_decoder_for_prefiller(p)],
                    app.state.leash_shadow_lent[p],
                    (p - start_p) % n,
                ),
            )
            app.state.leash_shadow_lent[p_sel] += cold_blks
            if waited:
                _stats["helper_gate_wait_s_sum"] += time.monotonic() - t0
            return h_sel, p_sel, cold_blks

        now = time.monotonic()
        if now >= deadline:
            _stats["helper_gate_timeouts"] += 1
            if waited:
                _stats["helper_gate_wait_s_sum"] += now - t0
            h_cands = elig_helpers if elig_helpers else live_helpers
            h_sel = min(
                h_cands,
                key=lambda h: (
                    app.state.helper_lease_inflight[h],
                    app.state.helper_inflight_tail[h],
                ),
            )
            p_cands = fitting_lent if fitting_lent else live_lenders
            p_sel = min(
                p_cands,
                key=lambda p: (
                    app.state.leash_shadow_lent[p],
                    app.state.decode_inflight[_decoder_for_prefiller(p)],
                ),
            )
            app.state.leash_shadow_lent[p_sel] += cold_blks
            return h_sel, p_sel, cold_blks

        if not waited:
            waited = True
            _stats["helper_gate_waits"] += 1
        ev = getattr(app.state, "leash_gate_event", None)
        if ev is None:
            ev = asyncio.Event()
            app.state.leash_gate_event = ev
        try:
            await asyncio.wait_for(ev.wait(), timeout=min(0.25, deadline - now))
        except asyncio.TimeoutError:
            pass


def _leash_select_route(
    app: FastAPI,
    est_tokens: int,
    session: str | None,
    cur_chars: int = 0,
    parent_session: str | None = None,
    *, single: bool = True,
) -> tuple[int | None, int, int, str, int, int]:
    """LEASH / lwg routing decision with session-sticky L1 locality.

    Returns ``(helper_idx | None, p_idx, d_idx, reason, est_tail, adj_est_tokens)``.
    """
    _ensure_ledger_state(app)
    prev_ctx = _session_ctx.get(session, 0) if session else 0
    prev_chars = _session_chars.get(session, 0) if session else 0
    if prev_ctx > 0 and prev_chars > 0 and cur_chars > 0:
        # Calibrate chars-per-token from the exact token count of the prior turn
        # so delta_chars accurately estimates the new uncached tail.
        cpt = max(2.5, min(5.5, prev_chars / float(prev_ctx)))
        if cur_chars >= prev_chars:
            delta_chars = cur_chars - prev_chars
            tail = max(512, int(round(delta_chars / cpt)))
            prefix = prev_ctx
            adj_tokens = prev_ctx + tail
        else:
            adj_tokens = max(1, int(round(cur_chars / cpt)))
            prefix = 0
            tail = adj_tokens
    else:
        adj_tokens = est_tokens
        prefix = min(adj_tokens, prev_ctx)
        tail = max(512, adj_tokens - prefix)
    rho = prefix / float(tail)
    pol = getattr(global_args, "leash_policy", "lwg")
    theta = float(getattr(global_args, "leash_theta", 15.0))

    live_lenders = _live_pair_indices(app)
    fitting_lenders = [
        p
        for p in live_lenders
        if _leash_lender_fits_local(app, p, adj_tokens)
        and _leash_lender_fits_lent(app, p, adj_tokens)
    ]
    m = len(app.state.helpers)
    enabled = getattr(global_args, "helper_idle_fit", False)
    live_helpers = [h for h in range(m) if not app.state.helper_dead[h]
                    and not (enabled and (not single or app.state.helper_positions[h].quarantined))]
    open_helpers = []
    if pol in ("at_live", "kv_bal") or enabled:
        open_helpers, _ = _helper_options(app, live_helpers, adj_tokens, single)
        if (enabled and getattr(global_args, "leash_lend_frac", 0.0) > 0
                and not any(_leash_lender_fits_lent(app, p, adj_tokens)
                            for p in live_lenders)):
            open_helpers = []
        if enabled and pol not in ("at_live", "kv_bal") and open_helpers:
            live_helpers = open_helpers  # Otherwise only a queue hint; the gate rechecks.

    sticky_h: int | None = None
    if session and session in _session_h:
        sticky_h = _session_h[session]
    elif parent_session and parent_session in _session_h:
        sticky_h = _session_h[parent_session]

    sticky_p: int | None = None
    if session and session in _session_p:
        sticky_p = _session_p[session]
    elif parent_session and parent_session in _session_p:
        sticky_p = _session_p[parent_session]

    def _pick_free() -> int:
        min_tail = min(app.state.helper_inflight_tail[h] for h in live_helpers)
        if (
            sticky_h is not None
            and sticky_h in live_helpers
            and app.state.helper_inflight_tail[sticky_h] <= min_tail + 16384
        ):
            return sticky_h
        start_h = app.state.helper_rr_counter % m
        app.state.helper_rr_counter += 1
        return min(
            live_helpers,
            key=lambda h: (
                app.state.helper_inflight_tail[h],
                app.state.helper_inflight[h],
                (h - start_h) % m,
            ),
        )

    def _pick_lender(cands: list[int], prefer_sticky: bool = True) -> int:
        if prefer_sticky and sticky_p is not None and sticky_p in cands:
            min_tail = min(app.state.prefill_inflight_tail[p] for p in cands)
            if app.state.prefill_inflight_tail[sticky_p] <= min_tail + 16384:
                return sticky_p
        n = len(app.state.prefill)
        start = app.state.rr_counter % n
        app.state.rr_counter += 1
        return min(
            cands,
            key=lambda p: (
                app.state.prefill_inflight_tail[p],
                app.state.prefill_inflight[p],
                app.state.leash_shadow_local[p],
                (p - start) % n,
            ),
        )

    if pol == "lw_free":
        # True unconstrained baseline: no local_cap, no rho awareness; pure
        # least-loaded + fair session stickiness across ALL 12 P ranks (8 lenders + 4 helpers).
        all_l_min = min((app.state.prefill_inflight[p] for p in live_lenders), default=999)
        all_h_min = min((app.state.helper_inflight[h] for h in live_helpers), default=999)
        global_min = min(all_l_min, all_h_min)
        if sticky_p is not None and sticky_p in live_lenders and app.state.prefill_inflight[sticky_p] <= global_min + 1:
            _stats["leash_to_lender"] += 1
            return None, sticky_p, _decoder_for_prefiller(sticky_p), "base_sticky_lender", tail, adj_tokens
        if sticky_h is not None and sticky_h in live_helpers and app.state.helper_inflight[sticky_h] <= global_min + 1:
            _stats["leash_ledger_to_free"] += 1
            bp = _pick_lender(live_lenders, prefer_sticky=False)
            return sticky_h, bp, _decoder_for_prefiller(bp), f"base_sticky_h{sticky_h}", tail, adj_tokens
        n_l = len(app.state.prefill)
        n_h = len(app.state.helpers)
        tot = n_l + n_h
        rr_start = app.state.rr_counter % tot
        app.state.rr_counter += 1
        cands_all: list[tuple[str, int]] = [("p", p) for p in live_lenders] + [("h", h) for h in live_helpers]
        def _base_key(item: tuple[str, int]) -> tuple:
            kind, idx = item
            gid = idx if kind == "p" else (n_l + idx)
            inf = app.state.prefill_inflight[idx] if kind == "p" else app.state.helper_inflight[idx]
            inf_t = app.state.prefill_inflight_tail[idx] if kind == "p" else app.state.helper_inflight_tail[idx]
            return (inf, inf_t, (gid - rr_start) % tot)
        kind, idx = min(cands_all, key=_base_key)
        if kind == "p":
            _stats["leash_to_lender"] += 1
            return None, idx, _decoder_for_prefiller(idx), "base_lender", tail, adj_tokens
        _stats["leash_ledger_to_free"] += 1
        bp = _pick_lender(live_lenders, prefer_sticky=False)
        return idx, bp, _decoder_for_prefiller(bp), f"base_h{idx}", tail, adj_tokens

    if pol == "kv_bal":
        # Memory-aware sticky-balanced LEASH:
        # 1. Preserve Lender L1 session stickiness & 0s-import fast path whenever
        #    the target Lender has live physical KV headroom (no hard-stall spin).
        # 2. Offload to h1 immediately when Lenders lack KV headroom or are busy,
        #    preferring h1 for high-rho warm turns once Lenders pass local_guard.
        # 3. Never dispatch a 40%-C direct prefill into a crowded/waiting Lender.
        need_frac = _leash_import_need_frac(adj_tokens)
        fit_cap = float(getattr(global_args, "leash_spill_kv_cap", 0.90))
        local_guard = float(getattr(global_args, "leash_local_kv_guard", 0.60))

        def _lender_free_of_wait(p: int) -> bool:
            return app.state.live_p_wait[p] <= 0.0

        def _best_import_lender() -> int:
            return min(
                live_lenders,
                key=lambda p: (
                    round(_leash_eff_import_kv(app, p), 3),
                    app.state.decode_inflight[_decoder_for_prefiller(p)],
                ),
            )

        def _pick_open_helper() -> int:
            if (
                sticky_h is not None
                and sticky_h in open_helpers
                and app.state.helper_inflight[sticky_h] == 0
            ):
                return sticky_h
            return min(
                open_helpers,
                key=lambda x: (
                    app.state.helper_inflight[x],
                    app.state.helper_lease_inflight[x],
                    app.state.helper_inflight_tail[x],
                ),
            )

        safe_idle = [
            p
            for p in live_lenders
            if app.state.direct_inflight[p] == 0
            and _lender_free_of_wait(p)
            and (_leash_eff_local_kv(app, p) + need_frac) <= fit_cap
        ]
        # Sticky Lender fast path: keep L1 HBM reuse & 0s import when wait-free & KV-safe.
        if (
            sticky_p is not None
            and sticky_p in live_lenders
            and app.state.direct_inflight[sticky_p] == 0
            and _lender_free_of_wait(sticky_p)
            and (
                (_leash_eff_local_kv(app, sticky_p) + need_frac) <= (fit_cap + 0.04)
                or (
                    prefix > 0
                    and _leash_eff_local_kv(app, sticky_p) <= (local_guard + 0.05)
                )
            )
        ):
            _stats["leash_to_lender"] += 1
            return (
                None,
                sticky_p,
                _decoder_for_prefiller(sticky_p),
                "kvbal_sticky_lender",
                tail,
                adj_tokens,
            )

        low_kv_idle = [
            p
            for p in safe_idle
            if local_guard <= 0.0 or _leash_eff_local_kv(app, p) <= local_guard
        ]
        # Sticky Helper fast path when helper is idle & open.
        if (
            sticky_h is not None
            and sticky_h in open_helpers
            and app.state.helper_inflight[sticky_h] == 0
            and (rho > theta or not low_kv_idle)
        ):
            _stats["leash_rho_to_free"] += 1
            bp = _best_import_lender()
            return (
                sticky_h,
                bp,
                _decoder_for_prefiller(bp),
                f"kvbal_sticky_h{sticky_h}",
                tail,
                adj_tokens,
            )

        # Low-KV idle Lenders: direct execution avoids p_import & probe overhead.
        if low_kv_idle:
            p = min(
                low_kv_idle,
                key=lambda x: (
                    round(_leash_eff_local_kv(app, x), 2),
                    app.state.decode_inflight[_decoder_for_prefiller(x)],
                    app.state.prefill_inflight_tail[x],
                ),
            )
            _stats["leash_to_lender"] += 1
            return (
                None,
                p,
                _decoder_for_prefiller(p),
                "kvbal_lowkv_lender",
                tail,
                adj_tokens,
            )

        # Lenders above local_guard or busy -> offload to idle open h1.
        idle_open_h = [h for h in open_helpers if app.state.helper_inflight[h] == 0]
        if idle_open_h and (rho > theta or not safe_idle):
            h = min(
                idle_open_h,
                key=lambda x: (
                    app.state.helper_lease_inflight[x],
                    app.state.helper_inflight_tail[x],
                ),
            )
            _stats["leash_rho_to_free"] += 1
            bp = _best_import_lender()
            return (
                h,
                bp,
                _decoder_for_prefiller(bp),
                f"kvbal_offload_h{h}",
                tail,
                adj_tokens,
            )

        # Any remaining KV-safe idle Lender (between local_guard and fit_cap).
        if safe_idle:
            p = min(
                safe_idle,
                key=lambda x: (
                    round(_leash_eff_local_kv(app, x), 2),
                    app.state.decode_inflight[_decoder_for_prefiller(x)],
                ),
            )
            _stats["leash_to_lender"] += 1
            return (
                None,
                p,
                _decoder_for_prefiller(p),
                "kvbal_fit_lender",
                tail,
                adj_tokens,
            )

        # All Lenders busy or lack KV headroom -> use any open h1 slot.
        if open_helpers:
            h = _pick_open_helper()
            _stats["leash_ledger_to_free"] += 1
            bp = _best_import_lender()
            return (
                h,
                bp,
                _decoder_for_prefiller(bp),
                f"kvbal_busy_h{h}",
                tail,
                adj_tokens,
            )

        # Both Lenders and h1 saturated: allow 1 concurrent direct prefill ONLY on
        # a wait-free Lender with generous KV headroom.
        safe_busy = [
            p
            for p in live_lenders
            if app.state.direct_inflight[p] == 1
            and _lender_free_of_wait(p)
            and (_leash_eff_local_kv(app, p) + need_frac) <= (fit_cap - 0.08)
        ]
        if safe_busy:
            p = min(
                safe_busy,
                key=lambda x: (
                    round(_leash_eff_local_kv(app, x), 2),
                    app.state.prefill_inflight_tail[x],
                ),
            )
            _stats["leash_to_lender"] += 1
            return (
                None,
                p,
                _decoder_for_prefiller(p),
                "kvbal_spill_lender",
                tail,
                adj_tokens,
            )

        # All Lenders truly full -> queue on h1 instead of causing Lender KV stall!
        if live_helpers:
            h = _pick_free()
            _stats["leash_rho_to_free"] += 1
            bp = _best_import_lender()
            return (
                h,
                bp,
                _decoder_for_prefiller(bp),
                f"kvbal_wait_h{h}",
                tail,
                adj_tokens,
            )
        p = min(
            live_lenders,
            key=lambda x: (
                round(_leash_eff_local_kv(app, x), 2),
                app.state.direct_inflight[x],
            ),
        )
        _stats["leash_to_lender"] += 1
        return None, p, _decoder_for_prefiller(p), "kvbal_fallback", tail, adj_tokens

    if pol == "at_live":
        # Adaptive LEASH with live physical KV headroom, landing-strip guardrail,
        # and zero-stall overflow spill:
        # 1. Low-rho (cold / compute-heavy, rho <= theta): prefer Lenders under
        #    local_kv_guard with zero direct prefills in flight so Lenders keep
        #    a permanent landing strip for h1 0-token imports.
        # 2. High-rho (warm, rho > theta): prefer h1 whenever h1 has an open lease
        #    slot; when h1 is full, spill to an idle Lender P ONLY if both
        #    eff_local_kv <= local_kv_guard AND eff_local_kv + need <= spill_kv_cap.
        need_frac = _leash_import_need_frac(adj_tokens)
        spill_cap = float(getattr(global_args, "leash_spill_kv_cap", 0.85))
        local_guard = float(getattr(global_args, "leash_local_kv_guard", 0.55))
        if rho > theta and live_helpers:
            if open_helpers:
                if sticky_h is not None and sticky_h in open_helpers:
                    h = sticky_h
                else:
                    h = min(
                        open_helpers,
                        key=lambda x: (
                            app.state.helper_lease_inflight[x],
                            app.state.helper_inflight_tail[x],
                        ),
                    )
                _stats["leash_rho_to_free"] += 1
                best_p = min(
                    live_lenders,
                    key=lambda p: (
                        round(_leash_eff_import_kv(app, p), 3),
                        app.state.decode_inflight[_decoder_for_prefiller(p)],
                    ),
                )
                return h, best_p, _decoder_for_prefiller(best_p), f"at_rho_h{h}", tail, adj_tokens
            # h1 is currently full: spill to an idle Lender P strictly under the
            # landing-strip guardrail so direct prefills never close the import strip.
            spill_lenders = [
                p
                for p in live_lenders
                if app.state.direct_inflight[p] == 0
                and (local_guard <= 0.0 or _leash_eff_local_kv(app, p) <= local_guard)
                and (_leash_eff_local_kv(app, p) + need_frac) <= spill_cap
            ]
            if not spill_lenders and local_guard <= 0.0:
                spill_lenders = [
                    p
                    for p in live_lenders
                    if app.state.direct_inflight[p] <= 1
                    and (_leash_eff_local_kv(app, p) + need_frac) <= (spill_cap - 0.05)
                ]
            if spill_lenders:
                if sticky_p is not None and sticky_p in spill_lenders:
                    p = sticky_p
                else:
                    p = min(
                        spill_lenders,
                        key=lambda x: (
                            app.state.direct_inflight[x],
                            round(_leash_eff_local_kv(app, x), 2),
                            app.state.decode_inflight[_decoder_for_prefiller(x)],
                        ),
                    )
                _stats["leash_to_lender"] += 1
                return None, p, _decoder_for_prefiller(p), "at_spill_lender", tail, adj_tokens
            # All lenders are busy/above guardrail -> queue on h1 to protect landing strip.
            h = _pick_free()
            _stats["leash_rho_to_free"] += 1
            best_p = min(live_lenders, key=lambda p: round(_leash_eff_import_kv(app, p), 3))
            return h, best_p, _decoder_for_prefiller(best_p), f"at_rho_wait_h{h}", tail, adj_tokens

        # Low-rho (cold starts & compute-heavy turns): prefer Lenders under guardrail
        # with no concurrent direct prefill so we never stack 2 cold starts on 1 rank.
        guard_idle = [
            p
            for p in live_lenders
            if app.state.direct_inflight[p] == 0
            and (local_guard <= 0.0 or _leash_eff_local_kv(app, p) <= local_guard)
            and (_leash_eff_local_kv(app, p) + need_frac) <= 0.90
        ]
        min_l_dir = min((app.state.direct_inflight[p] for p in live_lenders), default=0)
        if min_l_dir >= 2 and open_helpers and prefix == 0:
            h = min(open_helpers, key=lambda x: app.state.helper_lease_inflight[x])
            _stats["leash_ledger_to_free"] += 1
            best_p = min(live_lenders, key=lambda p: round(_leash_eff_import_kv(app, p), 3))
            return h, best_p, _decoder_for_prefiller(best_p), f"at_cold_burst_h{h}", tail, adj_tokens
        if guard_idle:
            p = min(
                guard_idle,
                key=lambda x: (
                    round(_leash_eff_local_kv(app, x), 2),
                    app.state.prefill_inflight_tail[x],
                ),
            )
            _stats["leash_to_lender"] += 1
            return None, p, _decoder_for_prefiller(p), "at_cold_lender", tail, adj_tokens
        live_fit = [
            p
            for p in live_lenders
            if (local_guard <= 0.0 or _leash_eff_local_kv(app, p) <= local_guard)
            and (_leash_eff_local_kv(app, p) + need_frac) <= 0.90
        ]
        if live_fit:
            p = min(
                live_fit,
                key=lambda x: (
                    app.state.direct_inflight[x],
                    round(_leash_eff_local_kv(app, x), 2),
                    app.state.prefill_inflight_tail[x],
                ),
            )
            _stats["leash_to_lender"] += 1
            return None, p, _decoder_for_prefiller(p), "at_cold_lender", tail, adj_tokens
        if open_helpers:
            h = min(open_helpers, key=lambda x: app.state.helper_lease_inflight[x])
            _stats["leash_ledger_to_free"] += 1
            best_p = min(live_lenders, key=lambda p: round(_leash_eff_import_kv(app, p), 3))
            return h, best_p, _decoder_for_prefiller(best_p), f"at_kv_h{h}", tail, adj_tokens
        p = min(
            live_lenders,
            key=lambda x: (
                round(_leash_eff_local_kv(app, x), 2),
                app.state.direct_inflight[x],
            ),
        )
        _stats["leash_to_lender"] += 1
        return None, p, _decoder_for_prefiller(p), "at_fallback", tail, adj_tokens

    if pol == "ft_live":
        # LEASH with live physical KV headroom (no static local_cap wall):
        # High-rho (large KV footprint, small compute) -> Free P (h1);
        # Low-rho (compute-heavy cold starts) -> Lender P with physical headroom.
        need_frac = _leash_import_need_frac(adj_tokens)
        local_guard = float(getattr(global_args, "leash_local_kv_guard", 0.55))
        live_fit = [
            p
            for p in live_lenders
            if (local_guard <= 0.0 or _leash_eff_local_kv(app, p) <= local_guard)
            and (_leash_eff_local_kv(app, p) + need_frac) <= 0.90
        ]
        if rho > theta and live_helpers:
            h = _pick_free()
            _stats["leash_rho_to_free"] += 1
            best_p = min(
                live_lenders,
                key=lambda p: (
                    round(_leash_eff_import_kv(app, p), 3),
                    app.state.decode_inflight[_decoder_for_prefiller(p)],
                ),
            )
            return h, best_p, _decoder_for_prefiller(best_p), f"leash_rho_h{h}", tail, adj_tokens
        # Low-rho (cold / compute-heavy): prefer lenders with real physical KV headroom.
        if live_fit:
            idle_h = [h for h in live_helpers if app.state.helper_inflight[h] == 0]
            min_l_inf = min(app.state.direct_inflight[p] for p in live_fit)
            if min_l_inf >= 2 and idle_h:
                h = idle_h[0]
                _stats["leash_ledger_to_free"] += 1
                best_p = _pick_lender(live_lenders, prefer_sticky=False)
                return h, best_p, _decoder_for_prefiller(best_p), f"leash_burst_h{h}", tail, adj_tokens
            p = min(
                live_fit,
                key=lambda p: (
                    app.state.direct_inflight[p],
                    round(_leash_eff_local_kv(app, p), 2),
                    app.state.prefill_inflight_tail[p],
                ),
            )
            _stats["leash_to_lender"] += 1
            return None, p, _decoder_for_prefiller(p), "leash_lender", tail, adj_tokens
        if live_helpers:
            h = _pick_free()
            _stats["leash_ledger_to_free"] += 1
            best_p = _pick_lender(live_lenders, prefer_sticky=False)
            return h, best_p, _decoder_for_prefiller(best_p), f"leash_kv_h{h}", tail, adj_tokens
        p = _pick_lender(live_lenders)
        return None, p, _decoder_for_prefiller(p), "leash_fallback", tail, adj_tokens

    if pol == "ftg":
        if rho > theta and live_helpers:
            h = _pick_free()
            _stats["leash_rho_to_free"] += 1
            best_p = _pick_lender(live_lenders)
            return h, best_p, _decoder_for_prefiller(best_p), f"leash_rho_h{h}", tail, adj_tokens
        if fitting_lenders:
            p = _pick_lender(fitting_lenders)
            _stats["leash_to_lender"] += 1
            return None, p, _decoder_for_prefiller(p), "leash_lender", tail, adj_tokens
        if live_helpers:
            h = _pick_free()
            _stats["leash_ledger_to_free"] += 1
            best_p = _pick_lender(live_lenders)
            return h, best_p, _decoder_for_prefiller(best_p), f"leash_cap_h{h}", tail, adj_tokens
        p = _pick_lender(live_lenders)
        return None, p, _decoder_for_prefiller(p), "leash_fallback", tail, adj_tokens

    # lwg: least expected wait across free Ps and ledger-fitting lenders
    best_h = _pick_free() if live_helpers else None
    best_p = _pick_lender(fitting_lenders) if fitting_lenders else None
    if best_p is None and best_h is not None:
        _stats["leash_ledger_to_free"] += 1
        fp = _pick_lender(live_lenders)
        return best_h, fp, _decoder_for_prefiller(fp), f"lwg_cap_h{best_h}", tail, adj_tokens
    if best_h is None and best_p is not None:
        _stats["leash_to_lender"] += 1
        return None, best_p, _decoder_for_prefiller(best_p), "lwg_lender", tail, adj_tokens
    if best_h is not None and best_p is not None:
        # Compare expected wait (in tail compute tokens) directly
        h_wait = app.state.helper_inflight_tail[best_h] + 2048
        p_wait = app.state.prefill_inflight_tail[best_p]
        if p_wait <= h_wait:
            _stats["leash_to_lender"] += 1
            return None, best_p, _decoder_for_prefiller(best_p), "lwg_lender", tail, adj_tokens
        _stats["leash_rho_to_free"] += 1
        return best_h, best_p, _decoder_for_prefiller(best_p), f"lwg_h{best_h}", tail, adj_tokens
    p = _pick_lender(live_lenders)
    return None, p, _decoder_for_prefiller(p), "lwg_fallback", tail, adj_tokens


def _leash_select_import_lender(app: FastAPI, ctx_tokens: int) -> int:
    """Pick the best lender DP rank with lent-budget headroom for 0-token import."""
    _ensure_ledger_state(app)
    live = _live_pair_indices(app)
    fitting = [p for p in live if _leash_lender_fits_lent(app, p, ctx_tokens)]
    cands = fitting if fitting else live
    n = len(app.state.prefill)
    start = app.state.rr_counter % n
    app.state.rr_counter += 1
    return min(
        cands,
        key=lambda p: (
            1 if app.state.prefill_inflight[p] > 0 else 0,
            app.state.decode_inflight[_decoder_for_prefiller(p)],
            app.state.leash_shadow_lent[p],
            (p - start) % n,
        ),
    )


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


def _count_prompt_chars(req_data: dict) -> int:
    prompt = req_data.get("prompt")
    if isinstance(prompt, str) and prompt:
        return len(prompt)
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
    return chars


def _estimate_prompt_tokens(req_data: dict) -> int:
    """Estimate initial prompt token count before prefill returns exact ids."""
    ptids = req_data.get("prompt_token_ids")
    if isinstance(ptids, list) and ptids:
        return len(ptids)
    prompt = req_data.get("prompt")
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
        return len(prompt)
    chars = _count_prompt_chars(req_data)
    return max(1, int(chars / 4.0))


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
        app.state.live_p_run = [0.0] * np
        app.state.live_p_ts = [0.0] * np
    if getattr(app.state, "live_p_run", None) is None or len(app.state.live_p_run) != np:
        app.state.live_p_run = [0.0] * np
    if getattr(app.state, "direct_inflight", None) is None or len(app.state.direct_inflight) != np:
        app.state.direct_inflight = [0] * np
    if getattr(app.state, "import_inflight", None) is None or len(app.state.import_inflight) != np:
        app.state.import_inflight = [0] * np
    if getattr(app.state, "import_inflight_frac", None) is None or len(app.state.import_inflight_frac) != np:
        app.state.import_inflight_frac = [0.0] * np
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
        app.state.live_d_run = [0.0] * nd
        app.state.live_d_ts = [0.0] * nd
    if getattr(app.state, "live_d_run", None) is None or len(app.state.live_d_run) != nd:
        app.state.live_d_run = [0.0] * nd
    if (
        getattr(app.state, "helper_inflight", None) is None
        or len(app.state.helper_inflight) != nh
    ):
        app.state.helper_inflight = [0] * nh
        app.state.helper_lease_inflight = [0] * nh
        app.state.helper_lease_tokens = [0] * nh
        app.state.helper_inflight_tokens = [0] * nh
        app.state.helper_inflight_tail = [0] * nh
        app.state.helper_dead = [False] * nh
        app.state.helper_rr_counter = 0
    elif (
        getattr(app.state, "helper_lease_inflight", None) is None
        or len(app.state.helper_lease_inflight) != nh
    ):
        app.state.helper_lease_inflight = [0] * nh
    if (
        getattr(app.state, "helper_lease_tokens", None) is None
        or len(app.state.helper_lease_tokens) != nh
    ):
        app.state.helper_lease_tokens = [0] * nh
    if len(getattr(app.state, "helper_positions", ())) != nh:
        app.state.helper_positions = [_HelperPosition() for _ in range(nh)]
    if getattr(app.state, "leash_gate_event", None) is None:
        app.state.leash_gate_event = asyncio.Event()
    if (
        getattr(app.state, "helper_inflight_tail", None) is None
        or len(app.state.helper_inflight_tail) != nh
    ):
        app.state.helper_inflight_tail = [0] * nh
    if (
        getattr(app.state, "prefill_inflight_tail", None) is None
        or len(app.state.prefill_inflight_tail) != np
    ):
        local_cap, lend_cap = _leash_default_caps()
        app.state.prefill_inflight_tail = [0] * np
        app.state.leash_shadow_local = [0] * np
        app.state.leash_shadow_lent = [0] * np
        app.state.leash_local_cap = [local_cap] * np
        app.state.leash_lend_cap = [lend_cap] * np
        app.state.live_leash_r_local = [0] * np
        app.state.live_leash_l_committed = [0] * np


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
    is_ukv_import = bool(kv_params_override and kv_params_override.get("ukv_import"))
    if (
        getattr(global_args, "forward_prompt_token_ids", False)
        and api == "/chat/completions"
        and not is_ukv_import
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


def _check_helper_leg_response(body):
    if body.get("error") or any(
        c.get("finish_reason") in ("error", "abort") or
        c.get("stop_reason") == LEASH_REDIRECT_STOP_REASON
        for c in body.get("choices") or ()
    ):
        raise RuntimeError("Helper handoff leg reported failure in HTTP success response")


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
    if getattr(global_args, "helper_idle_fit", False):
        _check_helper_leg_response(resp_json)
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
    if getattr(global_args, "helper_idle_fit", False):
        if ptids is not None and (
            not isinstance(ptids, list) or any(type(i) is not int or i < 0 for i in ptids)
        ):
            raise RuntimeError("Invalid prompt token IDs from helper")
        reported = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        if reported is not None and (
            type(reported) is not int or not 0 < reported <= _HELPER_FIT_MAX_TOKENS
            or (ptids and len(ptids) != reported)
        ):
            raise RuntimeError("Invalid or inconsistent helper prompt length")
    return h_params, ptids, exact_tokens


def _handoff_log_path() -> str | None:
    explicit = getattr(global_args, "handoff_log", None)
    if explicit:
        return explicit
    req_log = getattr(global_args, "request_log", None)
    if req_log:
        return os.path.join(os.path.dirname(req_log), "handoff.jsonl")
    return None


def _open_helper_gate_log():
    path = _handoff_log_path()
    if not path:
        return None
    try:
        return open(os.path.join(os.path.dirname(path), "helper_gate.jsonl"),
                    "a", encoding="utf-8", buffering=1)
    except OSError as exc:
        _stats["helper_gate_trace_errors"] += 1
        print(f"Cannot open helper gate log: {exc}", flush=True)
        return None


def _helper_event(app, request_id, event, h, extra=False, *, ok=True, **details):
    sink = getattr(app.state, "helper_gate_log", None)
    if sink is None:
        return
    rec = dict(request_id=request_id, event=event, helper_index=h,
               idle_fit_granted=extra, ok=ok, mono=time.monotonic(), wall=time.time(),
               **details)
    try:
        sink.write(json.dumps(rec) + "\n")
    except OSError as exc:
        _stats["helper_gate_trace_errors"] += 1
        print(f"Cannot record helper gate event {request_id}: {exc}", flush=True)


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
    choices = resp_json.get("choices") or ()
    if choices and isinstance(choices[0], dict):
        if choices[0].get("stop_reason") == LEASH_REDIRECT_STOP_REASON:
            raise LeashRedirectError(f"Lender redirected request {request_id}")
    if (getattr(global_args, "helper_idle_fit", False)
            and kv_params_override and kv_params_override.get("ukv_import")):
        _check_helper_leg_response(resp_json)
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
                "POST", api, json=body, headers=_headers(request_id)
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
        if getattr(global_args, "leash_policy", "none") != "none":
            app.state.leash_shadow_lent[route[0]] = max(
                0,
                app.state.leash_shadow_lent[route[0]]
                - _leash_est_cold_blocks(initial_ctx_tokens),
            )
            _notify_leash_gate(app)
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
    t_recv_wall = time.time()
    req_data = await request.json()
    request_id = str(uuid.uuid4())
    if global_args.inject_thinking_high:
        kwargs = req_data.setdefault("chat_template_kwargs", {})
        kwargs["thinking"] = True
        kwargs["reasoning_effort"] = "high"
    cur_chars = _count_prompt_chars(req_data)
    est_tokens = _estimate_prompt_tokens(req_data)
    app = request.app
    _ensure_ledger_state(app)
    pinned = request.headers.get("x-pd-route")
    session = request.headers.get("x-dynamo-session-id") or request.headers.get(
        "x-correlation-id"
    )
    parent_session = request.headers.get("x-dynamo-parent-session-id")
    sticky_h_hint: int | None = None
    if session and session in _session_h:
        sticky_h_hint = _session_h[session]
    elif parent_session and parent_session in _session_h:
        sticky_h_hint = _session_h[parent_session]
    leash_pol = getattr(global_args, "leash_policy", "none")
    fit_enabled = getattr(global_args, "helper_idle_fit", False)
    single = not fit_enabled or _single_helper_prompt(api, req_data)
    est_tail = est_tokens
    helper_idx: int | None = None
    pinned_pair: tuple[int, int] | None = None
    if pinned and ":" in pinned:
        h_part, pd_part = pinned.split(":", 1)
        helper_idx = int(h_part.lstrip("hH"))
        p_pin, d_pin = (int(v) for v in pd_part.split(","))
        if fit_enabled and not (0 <= helper_idx < len(app.state.helpers) and
                                0 <= p_pin < len(app.state.prefill) and
                                0 <= d_pin < len(app.state.decode)):
            raise ValueError("Pinned helper route is out of range")
        pinned_pair = (p_pin, d_pin)
        route = (p_pin, d_pin, f"pinned_h{helper_idx}")
    elif not pinned and leash_pol != "none" and app.state.helpers:
        helper_idx, p_sel, d_sel, reason, est_tail, est_tokens = _leash_select_route(
            app, est_tokens, session, cur_chars, parent_session, single=single
        )
        route = (p_sel, d_sel, reason)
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
    use_helper_gate = (
        pinned_pair is None
        and leash_pol != "none"
        and is_import_mode
        and bool(getattr(global_args, "helper_prereserve_lender", False))
    )
    reserved_lent: tuple[int, int] | None = None  # (p_idx, reserved_cold_blks)
    claim: _HelperClaim | None = None
    gate_attempt = 0
    held_import_slot: tuple[int, float] | None = None  # (p_idx, need_frac)

    def _release_reserved_lent() -> None:
        nonlocal reserved_lent
        if reserved_lent is not None:
            p_r, c_r = reserved_lent
            app.state.leash_shadow_lent[p_r] = max(
                0, app.state.leash_shadow_lent[p_r] - c_r
            )
            reserved_lent = None
            _notify_leash_gate(app)

    def _release_import_slot() -> None:
        nonlocal held_import_slot
        if held_import_slot is not None:
            p_r, f_r = held_import_slot
            app.state.import_inflight[p_r] = max(
                0, app.state.import_inflight[p_r] - 1
            )
            app.state.import_inflight_frac[p_r] = max(
                0.0, app.state.import_inflight_frac[p_r] - f_r
            )
            held_import_slot = None
            _notify_leash_gate(app)

    def _event(event, *, ok=True, **details):
        if claim is not None:
            _helper_event(app, request_id, event, claim.h, claim.extra, ok=ok,
                          attempt=gate_attempt, **details)

    def _release_helper_lease(*, confirmed=False):
        if claim is not None:
            claim.release(app, confirmed=confirmed)

    async def _admit(h_hint):
        nonlocal claim, gate_attempt
        gate_attempt += 1
        _stats["helper_gate_entries"] += 1
        _helper_event(app, request_id, "gate_enter", h_hint, attempt=gate_attempt,
                      held=list(app.state.helper_lease_inflight),
                      computing=list(app.state.helper_inflight),
                      lease_tokens=list(app.state.helper_lease_tokens),
                      estimated_tokens=est_tokens)
        try:
            if use_helper_gate or fit_enabled:
                claim = await _acquire_helper_slot(
                    app, est_tokens, sticky_h_hint, tail=est_tail, single=single,
                    pinned_h=h_hint if pinned_pair is not None else None,
                )
            else:
                claim = _HelperClaim.start(app, h_hint, est_tokens, est_tail)
        except BaseException as exc:
            _helper_event(app, request_id, "gate_error", h_hint, ok=False,
                          attempt=gate_attempt, error=type(exc).__name__)
            _stats["in_flight"] -= 1
            raise
        _event("gate_grant", held_before=app.state.helper_lease_inflight[claim.h] - 1,
               compute_before=app.state.helper_inflight[claim.h] - 1,
               old_reserved_blocks=(sum(app.state.helper_positions[claim.h].held_blocks.values())
                                    - _helper_blocks() if fit_enabled else None),
               sample=claim.grant_sample)
        return claim.h

    async def _run_helper_leg(h_i):
        t_h0 = time.monotonic()
        try:
            h_imp, h_pt, h_ex = await _helper_prefill_ex(
                app.state.helpers[h_i], api, req_data, request_id
            )
            if fit_enabled:
                if not (h_imp and h_imp.get("ukv_import")):
                    raise RuntimeError("Helper returned without an import handoff")
                claim.record_export(app, h_ex)
            _stats["helper_prefill_s_sum"] += time.monotonic() - t_h0
            _event("helper_return", exact_tokens=h_ex,
                   reserved_blocks=app.state.helper_positions[h_i].held_blocks.get(claim))
            if not (is_import_mode and h_imp is not None):
                _release_helper_lease(confirmed=True)
            return h_imp, h_pt, h_ex
        except BaseException as exc:
            _event("helper_return", ok=False, error=type(exc).__name__)
            _release_helper_lease()
            raise
        finally:
            claim.finish_compute(app)

    if helper_idx is not None:
        helper_idx = await _admit(helper_idx)
        orig_h = helper_idx
        try:
            helper_import_params, helper_ptids, helper_exact_tokens = await _run_helper_leg(orig_h)
            if session:
                _session_h[session] = orig_h
        except (httpx.HTTPError, RuntimeError) as exc:
            if isinstance(exc, httpx.ConnectError):
                app.state.helper_dead[orig_h] = True
            _release_reserved_lent()
            if pinned_pair is not None or fit_enabled:
                _stats["in_flight"] -= 1
                raise
            helper_idx = None
            helper_import_params = None
        except BaseException:
            _release_reserved_lent()
            _stats["in_flight"] -= 1
            raise
        if pinned_pair is None:
            known_h = helper_exact_tokens or est_tokens
            if leash_pol != "none" and helper_idx is not None and helper_import_params is not None:
                try:
                    p_fresh, c_imp, f_imp = await _acquire_import_lender_slot(app, known_h)
                    reserved_lent = (p_fresh, c_imp)
                    held_import_slot = (p_fresh, f_imp)
                except BaseException as exc:
                    _event("receiver_selection_error", ok=False, error=type(exc).__name__)
                    _release_helper_lease()
                    _release_import_slot()
                    _release_reserved_lent()
                    _stats["in_flight"] -= 1
                    raise
            elif leash_pol != "none":
                p_fresh = _leash_select_import_lender(app, known_h)
            else:
                p_fresh = _token_aware_pair(app)
            d_fresh = (
                _decoder_for_prefiller(p_fresh)
                if global_args.pair_decode
                else route[1]
            )
            route = (
                (p_fresh, d_fresh, route[2] if leash_pol != "none" else f"helper_{helper_idx}")
                if helper_idx is not None
                else (p_fresh, d_fresh, "helper_fallback")
            )
    else:
        _stats["direct_routed"] += 1

    if global_args.request_log:
        try:
            _write_request_log(api, req_data, request_id, request, route, helper_idx)
        except BaseException:
            _release_helper_lease()
            _release_import_slot()
            _release_reserved_lent()
            _stats["in_flight"] -= 1
            raise

    while True:
        if helper_idx is not None:
            _event("receiver_selected", receiver_index=route[0])
        p_req_data = (
            _decode_req_data(req_data, api, helper_ptids) if helper_ptids else req_data
        )
        known_tokens = helper_exact_tokens if helper_exact_tokens else est_tokens
        is_direct_local = helper_idx is None
        if helper_idx is not None and helper_import_params is not None:
            p_ledger_tokens = 512
        elif helper_idx is not None:
            p_ledger_tokens = min(known_tokens, 8192)
        else:
            p_ledger_tokens = known_tokens
        local_blks = _leash_est_local_blocks(known_tokens) if (leash_pol != "none" and is_direct_local) else 0
        if leash_pol != "none" and reserved_lent is None:
            c_dir = _leash_est_cold_blocks(known_tokens)
            app.state.leash_shadow_lent[route[0]] += c_dir
            reserved_lent = (route[0], c_dir)
        tail_charge = est_tail if is_direct_local else 0
        app.state.prefill_inflight[route[0]] += 1
        if is_direct_local:
            app.state.direct_inflight[route[0]] += 1
        app.state.prefill_inflight_tokens[route[0]] += p_ledger_tokens
        app.state.prefill_inflight_tail[route[0]] += tail_charge
        app.state.leash_shadow_local[route[0]] += local_blks
        t_p0 = time.monotonic()
        p_kv_override = helper_import_params
        try:
            try:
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
                params, prompt_token_ids, exact_tokens = await _prefill_ex(
                    app.state.prefill[route[0]],
                    api,
                    p_req_data,
                    request_id,
                    kv_params_override=p_kv_override,
                )
            except BaseException as exc:
                if helper_idx is not None:
                    _event("receiver_return", receiver_index=route[0], ok=False,
                           error=type(exc).__name__)
                _release_helper_lease()
                raise
            else:
                if helper_idx is not None:
                    _event("receiver_return", receiver_index=route[0])
                _release_helper_lease(confirmed=True)
            finally:
                _release_import_slot()
            dt_p = time.monotonic() - t_p0
            if helper_idx is not None:
                _stats["pair_after_helper_s_sum"] += dt_p
            else:
                _stats["direct_prefill_s_sum"] += dt_p
                if session:
                    _session_p[session] = route[0]
                    _session_seen[session] = time.time()
            break
        except LeashRedirectError:
            app.state.prefill_inflight[route[0]] -= 1
            if is_direct_local:
                app.state.direct_inflight[route[0]] = max(0, app.state.direct_inflight[route[0]] - 1)
            app.state.prefill_inflight_tokens[route[0]] -= p_ledger_tokens
            app.state.prefill_inflight_tail[route[0]] -= tail_charge
            app.state.leash_shadow_local[route[0]] = max(
                0, app.state.leash_shadow_local[route[0]] - local_blks
            )
            _release_import_slot()
            _release_reserved_lent()
            _stats["leash_redirects"] += 1
            if fit_enabled and helper_idx is not None:
                _stats["in_flight"] -= 1
                raise  # An import redirect is not confirmation of a completed transfer.
            live_helpers = [
                h for h in range(len(app.state.helpers)) if not app.state.helper_dead[h]
            ]
            if not live_helpers:
                _stats["in_flight"] -= 1
                raise
            if use_helper_gate or fit_enabled:
                helper_idx = live_helpers[0] if pinned_pair is None else helper_idx
            else:
                m = len(app.state.helpers)
                start_h = app.state.helper_rr_counter % m
                app.state.helper_rr_counter += 1
                helper_idx = min(
                    live_helpers,
                    key=lambda h: (
                        app.state.helper_inflight_tail[h],
                        app.state.helper_inflight[h],
                        (h - start_h) % m,
                    ),
                )
            helper_idx = await _admit(helper_idx)
            try:
                helper_import_params, helper_ptids, helper_exact_tokens = await _run_helper_leg(helper_idx)
                if session:
                    _session_h[session] = helper_idx
            except BaseException:
                _release_reserved_lent()
                _stats["in_flight"] -= 1
                raise
            known_h = helper_exact_tokens or est_tokens
            if helper_import_params is not None:
                try:
                    p_fresh, c_imp, f_imp = await _acquire_import_lender_slot(app, known_h)
                    reserved_lent = (p_fresh, c_imp)
                    held_import_slot = (p_fresh, f_imp)
                except BaseException as exc:
                    _event("receiver_selection_error", ok=False, error=type(exc).__name__)
                    _release_helper_lease()
                    _release_import_slot()
                    _release_reserved_lent()
                    _stats["in_flight"] -= 1
                    raise
            else:
                p_fresh = _leash_select_import_lender(app, known_h)
            route = (p_fresh, _decoder_for_prefiller(p_fresh), f"leash_redir_h{helper_idx}")
            continue
        except BaseException as exc:
            if (
                isinstance(exc, httpx.ConnectError)
                and global_args.pair_decode
                and 0 <= route[0] < len(app.state.pair_dead)
            ):
                app.state.pair_dead[route[0]] = True
            app.state.prefill_inflight[route[0]] -= 1
            if is_direct_local:
                app.state.direct_inflight[route[0]] = max(0, app.state.direct_inflight[route[0]] - 1)
            app.state.prefill_inflight_tokens[route[0]] -= p_ledger_tokens
            app.state.prefill_inflight_tail[route[0]] -= tail_charge
            app.state.leash_shadow_local[route[0]] = max(
                0, app.state.leash_shadow_local[route[0]] - local_blks
            )
            _release_import_slot()
            _release_reserved_lent()
            _stats["in_flight"] -= 1
            raise
    final_ptids = prompt_token_ids or helper_ptids
    ctx_tokens = exact_tokens or helper_exact_tokens or est_tokens
    if session:
        if ctx_tokens >= _session_ctx.get(session, 0):
            _session_ctx[session] = ctx_tokens
            if cur_chars > 0:
                _session_chars[session] = cur_chars
    t_p_done_wall = time.time()
    app.state.prefill_inflight[route[0]] -= 1
    if is_direct_local:
        app.state.direct_inflight[route[0]] = max(0, app.state.direct_inflight[route[0]] - 1)
    app.state.prefill_inflight_tokens[route[0]] -= p_ledger_tokens
    app.state.prefill_inflight_tail[route[0]] -= tail_charge
    app.state.leash_shadow_local[route[0]] = max(
        0, app.state.leash_shadow_local[route[0]] - local_blks
    )
    if leash_pol != "none":
        final_cold = _leash_est_cold_blocks(ctx_tokens)
        if reserved_lent is not None:
            p_r, c_r = reserved_lent
            if p_r == route[0]:
                app.state.leash_shadow_lent[p_r] = max(
                    0, app.state.leash_shadow_lent[p_r] + (final_cold - c_r)
                )
            else:
                app.state.leash_shadow_lent[p_r] = max(
                    0, app.state.leash_shadow_lent[p_r] - c_r
                )
                app.state.leash_shadow_lent[route[0]] += final_cold
            reserved_lent = None
        else:
            app.state.leash_shadow_lent[route[0]] += final_cold
        _notify_leash_gate(app)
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
            if getattr(global_args, "leash_policy", "none") != "none":
                app.state.leash_shadow_lent[route[0]] = max(
                    0,
                    app.state.leash_shadow_lent[route[0]]
                    - _leash_est_cold_blocks(ctx_tokens),
                )
                _notify_leash_gate(app)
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
            "live_p_run": list(request.app.state.live_p_run),
            "direct_inflight": list(request.app.state.direct_inflight),
            "import_inflight": list(request.app.state.import_inflight),
            "live_d_kv": list(request.app.state.live_d_kv),
            "live_d_wait": list(request.app.state.live_d_wait),
            "pair_dead": list(getattr(request.app.state, "pair_dead", ())),
            "helper_inflight": list(request.app.state.helper_inflight),
            "helper_lease_inflight": list(request.app.state.helper_lease_inflight),
            "helper_inflight_tokens": list(request.app.state.helper_inflight_tokens),
            "helper_lease_tokens": list(request.app.state.helper_lease_tokens),
            "helper_dead": list(request.app.state.helper_dead),
            "helper_idle_fit": getattr(global_args, "helper_idle_fit", False),
            "helper_fit_min_pool_blocks": getattr(global_args, "helper_fit_min_pool_blocks", 0),
            "helper_idle_fit_positions": [
                {"borrowed": p.borrowed, "quarantined": p.quarantined,
                 "unconfirmed_reserved_blocks": list(p.held_blocks.values()),
                 "sample": p.sample, "changed_mono": p.changed}
                for p in request.app.state.helper_positions
            ],
        }
    )


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
