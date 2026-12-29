# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for 4P4D DP4 two-level ledger and /metrics closed-loop routing."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

PROXY_PATH = Path("/dockerdata/ukv3m/agentx_repro/scripts3m/ukv_pair_proxy_rs.py")


def _load_proxy_module():
    spec = importlib.util.spec_from_file_location("ukv_pair_proxy_rs", PROXY_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_args(**overrides):
    defaults = dict(
        prefiller_hosts=["127.0.0.1"] * 16,
        prefiller_ports=[8100 + (i % 4) for i in range(16)],
        decoder_hosts=["127.0.0.1"] * 4,
        decoder_ports=[8200 + d for d in range(4)],
        helper_prefiller_hosts=[],
        helper_prefiller_ports=[],
        prefillers_per_decoder=4,
        pair_decode=True,
        token_aware_least_loaded=True,
        least_loaded=False,
        sticky_prefill=False,
        prefill_weight=2.0,
        decode_token_soft_cap=2_050_000,
        dp_kv_token_soft_cap=620_000,
        handoff_inflight_soft_cap=10,
        metrics_poll_interval=0.5,
        forward_prompt_token_ids=True,
        inject_thinking_high=False,
        request_log=None,
        no_require_unified_kv_handoff=False,
        ukv_max_resubmits=3,
        session_ttl=900.0,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _valid_handoff_params() -> dict:
    return {
        "do_remote_prefill": True,
        "remote_engine_id": "eng_p",
        "remote_request_id": "req_p",
        "remote_host": "127.0.0.1",
        "remote_port": 5559,
        "remote_block_ids": [1, 2],
        "unified_kv_handoff": {"slot": 0},
    }


def _setup_mock_4p4d_app(mod, p_handlers, d_handlers, **arg_overrides) -> FastAPI:
    mod.global_args = _make_args(**arg_overrides)
    app = FastAPI()
    app.post("/v1/chat/completions")(mod.handle_chat_completions)
    app.post("/v1/completions")(mod.handle_completions)
    app.get("/healthcheck")(mod.healthcheck)
    app.state.prefill = [
        httpx.AsyncClient(
            base_url=f"http://p{i}/v1",
            transport=httpx.MockTransport(p_handlers[i]),
        )
        for i in range(16)
    ]
    app.state.decode = [
        httpx.AsyncClient(
            base_url=f"http://d{d}/v1",
            transport=httpx.MockTransport(d_handlers[d]),
        )
        for d in range(4)
    ]
    app.state.helpers = []
    app.state.think_end_ids = {}
    mod._ensure_ledger_state(app)
    return app


def test_dp_decode_held_tokens_conserved_normal_error_and_preempt_reroute():
    mod = _load_proxy_module()

    async def _run():
        def make_p_handler(p_idx: int):
            def handler(request: httpx.Request) -> httpx.Response:
                _ = json.loads(request.content.decode())
                n_tok = 4000 if p_idx == 0 else 4050
                return httpx.Response(
                    200,
                    json={
                        "id": f"p-{p_idx}",
                        "choices": [{"index": 0, "message": {"content": "x"}}],
                        "prompt_token_ids": list(range(n_tok)),
                        "usage": {"prompt_tokens": n_tok, "completion_tokens": 1},
                        "kv_transfer_params": _valid_handoff_params(),
                    },
                )

            return handler

        mode = {"kind": "normal"}

        def make_d_handler(d_idx: int):
            def handler(request: httpx.Request) -> httpx.Response:
                if mode["kind"] == "error":
                    return httpx.Response(500, content=b"decode exploded")
                if mode["kind"] == "preempt_once" and d_idx == 0:
                    c1 = {
                        "id": "cmpl-1",
                        "created": 1,
                        "model": "glm-5.1",
                        "prompt_token_ids": list(range(4000)),
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": "part1 "},
                                "token_ids": [101, 102],
                                "finish_reason": "abort",
                                "stop_reason": "ukv_preempted",
                            }
                        ],
                    }
                    sse = f"data: {json.dumps(c1)}\n\ndata: [DONE]\n\n".encode()
                    return httpx.Response(200, content=sse)

                if str(request.url).endswith("/completions"):
                    c_cont = {
                        "id": "cmpl-cont",
                        "created": 1,
                        "model": "glm-5.1",
                        "choices": [
                            {
                                "index": 0,
                                "text": "part2",
                                "token_ids": [103, 104, 105],
                                "finish_reason": "stop",
                                "stop_reason": None,
                            }
                        ],
                    }
                    sse = f"data: {json.dumps(c_cont)}\n\ndata: [DONE]\n\n".encode()
                    return httpx.Response(200, content=sse)

                c_ok = {
                    "id": "cmpl-ok",
                    "created": 1,
                    "model": "glm-5.1",
                    "prompt_token_ids": list(range(4000)),
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "hello"},
                            "token_ids": [11, 12, 13],
                            "finish_reason": "stop",
                            "stop_reason": None,
                        }
                    ],
                }
                sse = f"data: {json.dumps(c_ok)}\n\ndata: [DONE]\n\n".encode()
                return httpx.Response(200, content=sse)

            return handler

        app = _setup_mock_4p4d_app(
            mod,
            [make_p_handler(i) for i in range(16)],
            [make_d_handler(d) for d in range(4)],
            metrics_poll_interval=0.0,
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy"
            ) as client:
                # 1. Normal streaming completion with new_ctx growth (+3 output tokens).
                mode["kind"] = "normal"
                r1 = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "glm-5.1",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": True,
                    },
                )
                assert r1.status_code == 200
                assert "[DONE]" in r1.text
                assert app.state.dp_decode_held_tokens == [0] * 16
                assert app.state.decode_inflight_tokens == [0] * 4
                assert app.state.decode_inflight == [0] * 4
                assert app.state.handoff_inflight_reqs == [0] * 4

                # 2. Non-streaming completion path (generate_stream).
                r1b = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "glm-5.1",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": False,
                    },
                )
                assert r1b.status_code == 200
                assert app.state.dp_decode_held_tokens == [0] * 16
                assert app.state.decode_inflight_tokens == [0] * 4

                # 3. Stream error mid-decode -> ledgers still return strictly to 0.
                mode["kind"] = "error"
                with pytest.raises(httpx.HTTPStatusError):
                    await client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "glm-5.1",
                            "messages": [{"role": "user", "content": "boom"}],
                            "stream": True,
                        },
                    )
                assert app.state.dp_decode_held_tokens == [0] * 16
                assert app.state.decode_inflight_tokens == [0] * 4
                assert app.state.decode_inflight == [0] * 4
                assert app.state.handoff_inflight_reqs == [0] * 4

                # 4. Preemption resubmit with cross-pair reroute (Pair 0 -> Pair 1).
                mode["kind"] = "preempt_once"
                app.state.rr_counter = 0
                # Simulate Pair 0 heavily loaded so resubmit jumps to Pair 1.
                app.state.decode_inflight_tokens[0] = 2_200_000
                r3 = await client.post(
                    "/v1/chat/completions",
                    headers={"X-PD-Route": "0,0"},
                    json={
                        "model": "glm-5.1",
                        "messages": [{"role": "user", "content": "long"}],
                        "stream": True,
                    },
                )
                app.state.decode_inflight_tokens[0] -= 2_200_000
                assert r3.status_code == 200
                assert "part1 " in r3.text and "part2" in r3.text
                assert app.state.dp_decode_held_tokens == [0] * 16
                assert app.state.decode_inflight_tokens == [0] * 4
                assert app.state.decode_inflight == [0] * 4
                assert app.state.handoff_inflight_reqs == [0] * 4
        finally:
            for c in app.state.prefill + app.state.decode:
                await c.aclose()

    asyncio.run(_run())


def test_single_dp_high_residency_diverts_to_sibling_dp_within_same_pair():
    mod = _load_proxy_module()
    mod.global_args = _make_args(metrics_poll_interval=0.5)
    app = FastAPI()
    app.state.prefill = [object()] * 16
    app.state.decode = [object()] * 4
    mod._ensure_ledger_state(app)

    # Case A: dp0 holds 650K (> 620K soft cap); Pairs 1..3 busy at 900K,
    # routing must 100% avoid dp0 and spread across dp1..dp3!
    app.state.dp_decode_held_tokens[0] = 650_000
    app.state.decode_inflight_tokens = [650_000, 900_000, 900_000, 900_000]
    picks_a = [mod._token_aware_pair(app) for _ in range(12)]
    assert 0 not in picks_a
    assert set(picks_a).issubset({1, 2, 3})

    # Case B: ledger low on dp0, but closed-loop /metrics has live_p_kv[0]=0.90!
    app.state.dp_decode_held_tokens[0] = 50_000
    app.state.decode_inflight_tokens = [50_000, 900_000, 900_000, 900_000]
    app.state.live_p_kv[0] = 0.90
    app.state.live_p_ts[0] = time.monotonic()
    picks_b = [mod._token_aware_pair(app) for _ in range(12)]
    assert 0 not in picks_b
    assert set(picks_b).issubset({1, 2, 3})


def test_burst_four_large_prefills_on_pair0_elevates_pair_d_committed_and_diverts():
    mod = _load_proxy_module()
    mod.global_args = _make_args(metrics_poll_interval=0.0)
    app = FastAPI()
    app.state.prefill = [object()] * 16
    app.state.decode = [object()] * 4
    mod._ensure_ledger_state(app)

    # 4 large requests (550K each = 2.2M > 2.05M decode_token_soft_cap) are currently
    # prefilling across dp0..3 of Pair 0 while decode_inflight_tokens[0] is still 0!
    for r in range(4):
        app.state.prefill_inflight_tokens[r] = 550_000

    picks = [mod._token_aware_pair(app) for _ in range(24)]
    assert all(p >= 4 for p in picks), f"Pair 0 was not bypassed: {picks}"
    assert {p // 4 for p in picks} == {1, 2, 3}


def test_metrics_polling_timeout_failure_and_staleness_fallback():
    mod = _load_proxy_module()
    mod.global_args = _make_args(metrics_poll_interval=0.5)
    app = FastAPI()
    app.state.prefill = [object()] * 16
    app.state.decode = [object()] * 4
    mod._ensure_ledger_state(app)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if ":8100/" in url:
            raise httpx.ReadTimeout("simulated metrics timeout")
        if ":8200/" in url:
            return httpx.Response(503, text="unavailable")
        if ":8101/" in url:
            return httpx.Response(
                200,
                text=(
                    "# HELP vllm:kv_cache_usage_perc KV usage\n"
                    'vllm:kv_cache_usage_perc{engine="0"} 0.92\n'
                    'vllm:num_requests_waiting{engine="0"} 5.0\n'
                ),
            )
        return httpx.Response(
            200,
            text="vllm:kv_cache_usage_perc 0.15\nvllm:num_requests_waiting 0.0\n",
        )

    async def _run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as m_client:
            await mod._poll_metrics_once(app, m_client)

    asyncio.run(_run())

    # p0 timed out -> stays at default 0.0; p1 succeeded -> 0.92 & waiting=5.0
    assert app.state.live_p_kv[0] == 0.0
    assert app.state.live_p_kv[1] == pytest.approx(0.92)
    assert app.state.live_p_wait[1] == pytest.approx(5.0)
    assert app.state.live_d_kv[0] == 0.0

    # While p1's 0.92 metric is fresh (< 5s), routing on Pair 0 avoids p1.
    app.state.decode_inflight_tokens = [0, 900_000, 900_000, 900_000]
    fresh_picks = [mod._token_aware_pair(app) for _ in range(9)]
    assert 1 not in fresh_picks

    # Once p1's timestamp is > 5s stale, closed-loop penalty expires and pure ledger
    # treats p0..p3 equally again!
    app.state.live_p_ts[1] = time.monotonic() - 6.0
    app.state.rr_counter = 0
    stale_picks = [mod._token_aware_pair(app) for _ in range(8)]
    assert 1 in stale_picks
