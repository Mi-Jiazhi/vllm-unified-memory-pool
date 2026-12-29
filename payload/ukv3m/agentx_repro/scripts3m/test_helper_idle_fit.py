# SPDX-License-Identifier: Apache-2.0
"""CPU-only admission and request-lifecycle tests; no servers or sockets."""

import asyncio
import json
import sys
import time
from contextlib import AsyncExitStack
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI
from starlette.requests import Request

import ukv_pair_proxy_leash as proxy


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["proxy"])
    args = proxy.parse_args()
    monkeypatch.setattr(proxy, "global_args", args, raising=False)
    monkeypatch.setattr(proxy, "_stats", dict.fromkeys(proxy._stats, 0))
    args.helper_idle_fit = True
    args.helper_mode = "import"
    args.leash_policy = "at_live"
    args.pair_decode = True
    args.helper_max_lease_inflight = 2
    args.helper_max_lease_tokens = 100
    args.helper_fit_min_pool_blocks = 120000
    args.helper_gate_timeout = 0
    args.ukv_max_resubmits = 0
    app = FastAPI()
    app.state.prefill, app.state.decode, app.state.helpers = [None], [None], [None, None]
    proxy._ensure_ledger_state(app)
    yield args, app
    if getattr(app.state, "helper_gate_log", None) is not None:
        app.state.helper_gate_log.close()


def held(app, h=0, count=2, tokens=80, exact=10):
    """Seed real, completed exports without altering the gate's event counters."""
    assert app.state.helper_lease_inflight[h] == 0
    claims = []
    with patch.object(proxy, "_stats", proxy._stats.copy()):
        for i in range(count):
            charged = tokens // count + int(i < tokens % count)
            claim = proxy._HelperClaim.start(app, h, charged, charged)
            if proxy.global_args.helper_idle_fit:
                claim.record_export(app, exact)
            claim.finish_compute(app)
            claims.append(claim)
    return claims


def sample(app, h=0, *, kv=0.1, wait=0, run=0, age=0):
    app.state.helper_positions[h].sample = (time.monotonic() - age, kv, wait, run)


async def gate(app, tokens=30, *, h=0, **kwargs):
    return await proxy._acquire_helper_slot(app, tokens, tail=tokens, pinned_h=h, **kwargs)


def exposition(kv="0.1", wait="0", run="0", rank=0):
    return "\n".join(f'vllm:{name}{{engine="{rank}"}} {value}' for name, value in (
        ("kv_cache_usage_perc", kv), ("num_requests_waiting", wait),
        ("num_requests_running", run)))


def request(app, pinned=None, body=None):
    async def receive():
        return {"type": "http.request", "body": json.dumps(
            body or {"model": "test", "prompt": "tiny"}).encode()}
    return Request({"type": "http", "app": app,
                    "headers": [(b"x-pd-route", pinned.encode())] if pinned else []}, receive)


def handoff():
    return {"kv_transfer_params": dict.fromkeys(proxy._HANDOFF_KEYS, True),
            "usage": {"prompt_tokens": 10}}


async def attach(stack, app, helper, receiver):
    async def decode(req):
        return httpx.Response(200, content=b"done")

    async def client(handler):
        return await stack.enter_async_context(httpx.AsyncClient(
            base_url="http://offline/v1", transport=httpx.MockTransport(handler)))

    app.state.helpers[0] = await client(helper)
    app.state.prefill[0] = await client(receiver)
    app.state.decode[0] = await client(decode)


async def drain(response):
    assert b"".join([chunk async for chunk in response.body_iterator]) == b"done"


def test_cli_default_and_verified_pool(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["proxy"])
    args = proxy.parse_args()
    assert not args.helper_idle_fit and args.helper_fit_min_pool_blocks == 0
    monkeypatch.setattr(sys, "argv", ["proxy", "--helper-mode", "import", "--leash-policy",
                                      "at_live", "--helper-idle-fit",
                                      "--helper-fit-min-pool-blocks", "120001"])
    args = proxy.parse_args()
    assert args.helper_idle_fit and args.helper_fit_min_pool_blocks == 120001


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_poll_only_while_enabled_and_only_helper_urls(setup, monkeypatch, enabled):
    args, _ = setup
    args.helper_idle_fit = enabled
    args.helper_prefiller_hosts = ["h1", "h1"]
    args.helper_prefiller_ports = [8100, 8101]
    monkeypatch.setattr(proxy, "_new_client", lambda url: AsyncMock())
    monkeypatch.setattr(proxy, "_poll_metrics_loop", AsyncMock())
    poll = AsyncMock()
    monkeypatch.setattr(proxy, "_poll_helper_loop", poll)
    async with proxy.lifespan(FastAPI()):
        await asyncio.sleep(0)
    assert [(c.args[1], c.args[2]) for c in poll.await_args_list] == (
        [(0, "http://h1:8100/metrics"), (1, "http://h1:8101/metrics")] if enabled else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["missing", "nan", "negative", "infinite", "over_one",
                                  "partial", "wrong_name", "duplicate", "mixed_series",
                                  "wrong_rank", "malformed_duplicate",
                                  "http_failure", "disconnect", "timeout"])
async def test_bad_scrape_replaces_previous_good_reading(setup, case):
    _, app = setup
    held(app)
    sample(app)
    text = {"missing": "", "nan": exposition("NaN"), "negative": exposition(wait="-1"),
            "infinite": exposition(run="inf"), "over_one": exposition("1.1"),
            "partial": exposition().split("\n", 1)[1],
            "wrong_name": exposition().replace("waiting{", "waiting_by_reason{"),
            "duplicate": exposition() + "\n" + exposition(),
            "wrong_rank": exposition().replace('engine="0"', 'engine="1"'),
            "malformed_duplicate": exposition() + "\nvllm:num_requests_running",
            "mixed_series": exposition().replace('running{engine="0"', 'running{engine="1"')
            }.get(case, exposition())

    async def respond(req):
        if case == "timeout":
            await asyncio.Event().wait()  # Exercise the actual whole-scrape deadline.
        if case == "disconnect":
            raise httpx.ReadError("closed", request=req)
        return httpx.Response(500 if case == "http_failure" else 200, text=text)

    signal = app.state.leash_gate_event
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        await proxy._poll_helper_once(app, client, 0, "http://offline/metrics")
    assert signal.is_set() and app.state.helper_positions[0].sample is None
    assert proxy._stats["helper_idle_fit_sample_errors"] == 1
    with pytest.raises(TimeoutError):
        await gate(app)
    assert app.state.helper_lease_inflight[0] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["no_sample", "expired", "wrong_position", "run", "wait",
                                  "proxy_computing", "three_held", "dead", "zero_pool",
                                  "missing_pool", "no_padding", "no_margin", "multi_prompt",
                                  "lender_gate_closed"])
async def test_gate_fails_closed(setup, case):
    args, app = setup
    held(app, count=3 if case == "three_held" else 2)
    sample(app, h=int(case == "wrong_position"), run=int(case == "run"),
           wait=int(case == "wait"), age=3 if case == "expired" else 0)
    if case == "no_sample":
        app.state.helper_positions[0].sample = None
    if case == "proxy_computing":
        app.state.helper_inflight[0] = 1
    if case == "dead":
        app.state.helper_dead[0] = True
    if case == "zero_pool":
        args.helper_fit_min_pool_blocks = 0
    if case == "missing_pool":
        del args.helper_fit_min_pool_blocks
    if case == "no_margin":
        sample(app, kv=0.45)  # Fits without the 10% reserve, not with it.
    if case == "no_padding":
        sample(app, kv=(108000 - 61440) / 120000)
    if case == "lender_gate_closed":
        args.leash_lend_frac = 0.5
        app.state.leash_lend_cap[0] = 0
    with pytest.raises((RuntimeError, TimeoutError)):
        await gate(app, tokens=1, single=case != "multi_prompt")
    assert proxy._stats["helper_idle_fit_grants"] == 0


@pytest.mark.asyncio
async def test_ordinary_route_first_and_borrow_survives_older_ack(setup):
    _, app = setup
    old, = held(app, count=1, tokens=90)  # Only the token cap is full.
    sample(app)
    app.state.direct_inflight[0] = 2
    assert proxy._leash_select_route(app, 30, None)[0] == 1
    normal = await gate(app, h=None, sticky_h=0)
    assert normal.h == 1 and not normal.extra
    # A normal entry does not consume rank 0's sample.
    app.state.helper_dead[1] = True
    assert proxy._leash_select_route(app, 30, None)[0] == 0
    borrowed = await gate(app)
    assert borrowed.extra and borrowed.h == 0
    assert app.state.helper_lease_inflight[0] == 2
    assert app.state.helper_lease_tokens[0] == 120
    # The older transfer returns, reopening the ordinary count/token gates.
    old.release(app, confirmed=True)
    with pytest.raises(TimeoutError):
        await gate(app)
    borrowed.finish_compute(app)
    sample(app)
    with pytest.raises(TimeoutError):
        await gate(app)
    borrowed.release(app, confirmed=True)
    borrowed.release(app, confirmed=True)
    assert app.state.helper_lease_tokens[0] == app.state.helper_lease_inflight[0] == 0
    assert app.state.helper_positions[0].borrowed == 0
    assert not (await gate(app)).extra


@pytest.mark.asyncio
async def test_concurrent_waiters_cannot_spend_same_sample(setup):
    _, app = setup
    held(app)
    sample(app)
    claims = await asyncio.gather(gate(app), gate(app), return_exceptions=True)
    assert sum(isinstance(c, proxy._HelperClaim) for c in claims) == 1
    assert sum(isinstance(c, TimeoutError) for c in claims) == 1
    assert app.state.helper_lease_inflight[0] == 3 and app.state.helper_inflight[0] == 1


@pytest.mark.asyncio
async def test_scrape_start_must_follow_start_and_finish_and_wakes_gate(setup):
    args, app = setup
    held(app, count=1, tokens=10)
    started, finish = asyncio.Event(), asyncio.Event()

    async def delayed(req):
        started.set()
        await finish.wait()
        return httpx.Response(200, text=exposition())

    async with httpx.AsyncClient(transport=httpx.MockTransport(delayed)) as client:
        read = asyncio.create_task(proxy._poll_helper_once(app, client, 0, "http://h/metrics"))
        await started.wait()
        claim = await gate(app)
        assert not claim.extra
        claim.record_export(app, 20)
        claim.finish_compute(app)
        finish.set()
        await read
        # The return happened after finish_compute, but GET began before it.
        with pytest.raises(TimeoutError):
            await gate(app)
        args.helper_gate_timeout = 10
        waiter = asyncio.create_task(gate(app))
        await asyncio.sleep(0)
        assert not waiter.done()
        signal = app.state.leash_gate_event
        await proxy._poll_helper_once(app, client, 0, "http://h/metrics")
        assert signal.is_set() and (await asyncio.wait_for(waiter, 0.1)).extra
    assert proxy._stats["helper_idle_fit_idle_samples"] == 1
    assert proxy._stats["helper_idle_fit_idle_samples_with_headroom"] == 1


@pytest.mark.asyncio
async def test_default_gate_still_waits_for_release_and_has_legacy_timeout(setup):
    args, app = setup
    args.helper_idle_fit = False
    first, _ = held(app)
    sample(app)
    task = asyncio.create_task(gate(app))
    await asyncio.sleep(0)
    assert not task.done() and app.state.helper_inflight[0] == 0
    first.release(app, confirmed=True)
    ordinary = await asyncio.wait_for(task, 0.1)
    assert not ordinary.extra and app.state.helper_lease_tokens[0] == 70
    # Check the original forced dispatch with a clock local to the proxy.
    with patch.object(proxy, "time", wraps=time) as clock:
        clock.monotonic.side_effect = [10.0, 10.1, 11.1]
        forced = await gate(app)
    assert not forced.extra and app.state.helper_lease_inflight[0] == 3
    assert proxy._stats["helper_gate_timeouts"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["ordinary", "pinned", "redirect"])
async def test_actual_handler_records_both_arms_and_keeps_older_exports(setup, tmp_path, mode):
    args, app = setup
    args.helper_idle_fit = mode != "ordinary"
    args.request_log = str(tmp_path / "requests.jsonl")
    app.state.helper_gate_log = proxy._open_helper_gate_log()
    if mode != "ordinary":
        held(app)
        sample(app)
    else:
        held(app, count=1, tokens=80)
    before = app.state.helper_lease_inflight[0]
    app.state.helper_dead[1] = True
    entered, finish = asyncio.Event(), asyncio.Event()
    imports = []

    async def helper(req):
        assert app.state.helper_inflight[0] == 1
        assert app.state.helper_lease_inflight[0] == before + 1
        return httpx.Response(200, json=handoff())

    async def receiver(req):
        data = json.loads(req.content)
        if mode == "redirect" and not imports:
            imports.append(False)
            return httpx.Response(200, json={"choices": [
                {"stop_reason": proxy.LEASH_REDIRECT_STOP_REASON}]})
        assert data["kv_transfer_params"]["ukv_import"]
        imports.append(True)
        entered.set()
        await finish.wait()
        return httpx.Response(200, json=handoff())

    async with AsyncExitStack() as stack:
        await attach(stack, app, helper, receiver)
        req = request(app, "0,0" if mode == "redirect" else "h0:0,0")
        task = asyncio.create_task(proxy._handle("/completions", req))
        await asyncio.wait_for(entered.wait(), 1)
        assert app.state.helper_inflight[0] == 0
        assert app.state.helper_lease_inflight[0] == before + 1
        assert app.state.helper_lease_tokens[0] == 81
        finish.set()
        await drain(await task)
    assert app.state.helper_lease_tokens[0] == 80
    assert app.state.helper_lease_inflight[0] == before
    assert app.state.helper_positions[0].borrowed == 0
    rows = [json.loads(row) for row in (tmp_path / "helper_gate.jsonl").read_text().splitlines()]
    assert [r["event"] for r in rows] == ["gate_enter", "gate_grant", "helper_return",
                                         "receiver_selected", "receiver_return"]
    assert len({r["request_id"] for r in rows}) == 1
    assert [r["mono"] for r in rows] == sorted(r["mono"] for r in rows)
    assert all(r["ok"] for r in rows)
    assert all(r["idle_fit_granted"] == (mode != "ordinary") for r in rows[1:])
    health = json.loads((await proxy.healthcheck(req)).body)
    assert health["helper_idle_fit_grants"] == (mode != "ordinary")
    assert health["in_flight"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["helper_missing_handoff", "helper_read_timeout", "helper_cancel",
                                   "helper_abort", "helper_bad_length", "receiver_abort",
                                   "receiver_redirect", "receiver_missing_handoff", "receiver_cancel",
                                   "receiver_read_timeout",
                                   "probe_cancel"])
async def test_ambiguous_helper_or_transfer_outcome_quarantines_and_reports(setup, tmp_path, stage):
    args, app = setup
    args.request_log = str(tmp_path / "requests.jsonl")
    app.state.helper_gate_log = proxy._open_helper_gate_log()
    held(app)
    sample(app)
    app.state.helper_dead[1] = True
    app.state.direct_inflight[0] = 2  # The cold-burst route uses h0.
    blocked = asyncio.Event()
    receiver_calls = []

    async def helper(req):
        if stage == "helper_read_timeout":
            raise httpx.ReadTimeout("no reply", request=req)
        if stage == "helper_cancel":
            blocked.set()
            await asyncio.Event().wait()
        if stage == "helper_missing_handoff":
            return httpx.Response(200, json={})
        if stage == "helper_abort":
            return httpx.Response(200, json=dict(handoff(), choices=[{"finish_reason": "abort"}]))
        if stage == "helper_bad_length":
            return httpx.Response(200, json=dict(handoff(), usage={"prompt_tokens": 786433}))
        if stage == "probe_cancel":
            app.state.live_p_kv[0] = 1
            blocked.set()
        return httpx.Response(200, json=handoff())

    async def receiver(req):
        receiver_calls.append(True)
        if stage == "receiver_read_timeout":
            raise httpx.ReadTimeout("no transfer acknowledgement", request=req)
        if stage == "receiver_abort":
            return httpx.Response(200, json=dict(handoff(), choices=[{"finish_reason": "error"}]))
        if stage == "receiver_cancel":
            blocked.set()
            await asyncio.Event().wait()
        if stage == "receiver_redirect":
            return httpx.Response(200, json={"choices": [
                {"stop_reason": proxy.LEASH_REDIRECT_STOP_REASON}]})
        return httpx.Response(200, json={})

    async with AsyncExitStack() as stack:
        await attach(stack, app, helper, receiver)
        task = asyncio.create_task(proxy._handle("/completions", request(app)))
        if stage.endswith("cancel"):
            await asyncio.wait_for(blocked.wait(), 1)
            task.cancel()
        with pytest.raises((asyncio.CancelledError, RuntimeError, httpx.ReadTimeout,
                            proxy.LeashRedirectError)):
            await task
    assert len(receiver_calls) == stage.startswith("receiver_")
    assert app.state.helper_inflight[0] == 0 and app.state.helper_lease_inflight[0] == 3
    assert app.state.helper_lease_tokens[0] == 81
    pos = app.state.helper_positions[0]
    assert pos.quarantined
    # Neither cancellation nor timeout acknowledges physical retirement. A lost
    # helper response retains the maximum; a lost receiver response retains the
    # exact, padded helper result. Both older claims survive unchanged.
    assert sorted(pos.held_blocks.values()) == [162, 162, 61600 if stage.startswith("helper_") else 162]
    assert app.state.import_inflight[0] == app.state.leash_shadow_lent[0] == 0
    assert proxy._stats["in_flight"] == 0
    sample(app)  # Even a fresh, low reading cannot acknowledge a lost export.
    with pytest.raises(RuntimeError):
        await gate(app)
    rows = [json.loads(row) for row in (tmp_path / "helper_gate.jsonl").read_text().splitlines()]
    assert rows[-1]["idle_fit_granted"] and not rows[-1]["ok"]


@pytest.mark.asyncio
async def test_pinned_and_redirect_timeout_never_dispatch_or_drop_old_charge(setup):
    _, app = setup
    app.state.helper_dead[1] = True
    held(app)
    app.state.helpers[0] = AsyncMock()
    with pytest.raises(TimeoutError):
        await proxy._handle("/completions", request(app, "h0:0,0"))
    with patch.object(proxy, "_prefill_ex", side_effect=proxy.LeashRedirectError()):
        with pytest.raises(TimeoutError):
            await proxy._handle("/completions", request(app, "0,0"))
    app.state.helpers[0].post.assert_not_awaited()
    assert app.state.helper_lease_inflight[0] == 2 and app.state.helper_lease_tokens[0] == 80
    assert proxy._stats["in_flight"] == proxy._stats["helper_gate_grants"] == 0
    with pytest.raises(RuntimeError, match="atomic"):
        await proxy._acquire_helper_and_lender_slot(app, 1)


@pytest.mark.asyncio
async def test_high_water_observations_are_counted_even_without_any_grant(setup):
    _, app = setup
    held(app)
    response = lambda req: httpx.Response(200, text=exposition("0.88"))
    async with httpx.AsyncClient(transport=httpx.MockTransport(response)) as client:
        await proxy._poll_helper_once(app, client, 0, "http://h/metrics")
    with pytest.raises(TimeoutError):
        await gate(app, 1)
    assert proxy._stats["helper_idle_fit_idle_samples"] == 1
    assert proxy._stats["helper_idle_fit_idle_samples_with_headroom"] == 0
    assert proxy._stats["helper_idle_fit_grants"] == 0


@pytest.mark.asyncio
async def test_exact_block_budget_edge_and_gate_wait_cancellation(setup):
    args, app = setup
    held(app)
    # ceil(788480/16) + ceil(788480/64) = 61600; reserve 12000 of 120000.
    sample(app, kv=(108000 - 61600 + 1) / 120000)
    with pytest.raises(TimeoutError):
        await gate(app, 1)
    args.helper_gate_timeout = 60
    waiter = asyncio.create_task(gate(app, 1))
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert app.state.helper_lease_tokens[0] == 80 and app.state.helper_inflight[0] == 0
    sample(app, kv=(108000 - 61600) / 120000)
    assert (await gate(app, 1)).extra


@pytest.mark.asyncio
async def test_fresh_http_return_of_old_engine_gauge_cannot_hide_two_pending_exports(setup):
    args, app = setup
    args.helper_max_lease_tokens = 0
    args.helper_max_lease_inflight = 2
    published_at = time.monotonic()
    cached_page = exposition("0.0")  # Published while the pool was empty, before dispatch.
    released = {n: asyncio.Event() for n in (320000, 400000)}
    importing = {n: asyncio.Event() for n in released}

    async def helper(req):
        n = int(json.loads(req.content)["prompt"])
        data = handoff()
        data["usage"]["prompt_tokens"] = n
        return httpx.Response(200, json=data)

    async def receiver(req):
        n = int(json.loads(req.content)["prompt"])
        importing[n].set()
        await released[n].wait()
        return httpx.Response(200, json=handoff())

    async with AsyncExitStack() as stack:
        await attach(stack, app, helper, receiver)
        tasks = {n: asyncio.create_task(proxy._handle("/completions", request(
            app, "h0:0,0", body={"prompt": str(n), "prompt_tokens": 1}))) for n in released}
        try:
            for event in importing.values():
                await asyncio.wait_for(event.wait(), 1)
            pos = app.state.helper_positions[0]
            assert app.state.helper_inflight[0] == 0 and published_at < pos.changed
            # Pad each old result separately. 25,160 + 31,410 + 61,600 > 108,000.
            assert sorted(pos.held_blocks.values()) == [25160, 31410]
            client = await stack.enter_async_context(httpx.AsyncClient(
                transport=httpx.MockTransport(lambda req: httpx.Response(200, text=cached_page))))
            await proxy._poll_helper_once(app, client, 0, "http://offline/metrics")
            assert pos.sample[0] > pos.changed and pos.sample[1] == 0
            with pytest.raises(TimeoutError):
                await gate(app, 1)
            assert proxy._stats["helper_idle_fit_idle_samples_with_headroom"] == 0
            assert proxy._stats["helper_idle_fit_grants"] == 0
            # ACK the second request first; the first result remains fully charged.
            released[400000].set()
            await drain(await tasks[400000])
            assert list(pos.held_blocks.values()) == [25160]
            args.helper_max_lease_tokens = 1  # The ordinary gate is still full.
            await proxy._poll_helper_once(app, client, 0, "http://offline/metrics")
            assert proxy._stats["helper_idle_fit_idle_samples_with_headroom"] == 1
            granted = await gate(app, 1)
            assert granted.extra and sorted(pos.held_blocks.values()) == [25160, 61600]
            granted.finish_compute(app)
            granted.release(app, confirmed=True)
            released[320000].set()
            await drain(await tasks[320000])
            assert not pos.held_blocks and app.state.helper_lease_tokens[0] == 0
        finally:
            for task in tasks.values():
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("response,old_blocks,grant", [
    ({"prompt_token_ids": [1, 2, 3], "usage": {"prompt_tokens": 3}}, 162, True),
    ({"prompt_token_ids": [1, 2, 3]}, 162, True),
    ({"usage": {"prompt_tokens": 64001}}, 5162, True),
    ({}, 61600, False),
    ({"usage": {}}, 61600, False),
])
async def test_only_trusted_result_may_reduce_its_own_worst_case(setup, response, old_blocks, grant):
    args, app = setup
    args.helper_max_lease_inflight = 1
    entered, ack = asyncio.Event(), asyncio.Event()
    async def helper(req):
        assert list(app.state.helper_positions[0].held_blocks.values()) == [61600]
        return httpx.Response(200, json=dict(kv_transfer_params=handoff()["kv_transfer_params"],
                                             **response))

    async def receiver(req):
        entered.set()
        await ack.wait()
        return httpx.Response(200, json=handoff())

    async with AsyncExitStack() as stack:
        await attach(stack, app, helper, receiver)
        task = asyncio.create_task(proxy._handle("/completions", request(app, "h0:0,0")))
        try:
            await asyncio.wait_for(entered.wait(), 1)
            assert list(app.state.helper_positions[0].held_blocks.values()) == [old_blocks]
            sample(app, kv=0)
            if grant:
                extra = await gate(app, 1)
                assert extra.extra
                extra.finish_compute(app)
                extra.release(app, confirmed=True)
            else:
                with pytest.raises(TimeoutError):
                    await gate(app, 1)
            ack.set()
            await drain(await task)
            assert not app.state.helper_positions[0].held_blocks
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    {"prompt_token_ids": [1], "usage": {"prompt_tokens": 500000}},
    {"prompt_token_ids": [[1, 2, 3]]}, {"usage": {"prompt_tokens": True}},
    {"prompt_token_ids": [False]}, {"usage": {"prompt_tokens": -1}},
])
async def test_bad_helper_length_never_reduces_reserved_blocks(setup, body):
    _, app = setup
    async def helper(req):
        return httpx.Response(200, json=dict(kv_transfer_params=handoff()["kv_transfer_params"], **body))

    async with AsyncExitStack() as stack:
        receiver = AsyncMock()
        await attach(stack, app, helper, receiver)
        with pytest.raises(RuntimeError):
            await proxy._handle("/completions", request(app, "h0:0,0"))
        receiver.assert_not_awaited()
    pos = app.state.helper_positions[0]
    assert list(pos.held_blocks.values()) == [61600]
    assert pos.quarantined and app.state.helper_lease_inflight[0] == 1


@pytest.mark.asyncio
async def test_two_held_512k_results_never_fit_at_120k_capacity(setup):
    _, app = setup
    held(app, exact=524288)
    sample(app, kv=0)
    # Even the lowest possible /metrics value cannot make this configuration fit.
    assert list(app.state.helper_positions[0].held_blocks.values()) == [41120, 41120]
    with pytest.raises(TimeoutError):
        await gate(app, 1)
    assert not proxy._stats["helper_idle_fit_grants"]


@pytest.mark.asyncio
async def test_ordinary_gate_does_not_create_unbounded_multi_sequence_lease(setup):
    _, app = setup
    app.state.helpers[0] = AsyncMock()
    req = request(app, "h0:0,0", body={"prompt": ["first", "second"]})
    with pytest.raises(RuntimeError, match="multi-sequence"):
        await proxy._handle("/completions", req)
    app.state.helpers[0].post.assert_not_awaited()
    assert not app.state.helper_positions[0].held_blocks


@pytest.mark.asyncio
async def test_grant_requires_every_old_lease_to_be_accounted_for(setup):
    _, app = setup
    held(app)
    app.state.helper_positions[0].held_blocks.popitem()
    sample(app, kv=0)
    with pytest.raises(TimeoutError):
        await gate(app, 1)


def test_metrics_parser_requires_actual_rank_and_compares_label_sets():
    text = exposition(rank=3).replace('engine="3"', 'engine="3",model_name="model,test"')
    text = text.replace('running{engine="3",model_name="model,test"',
                        'running{model_name="model,test",engine="3"')
    assert proxy._parse_helper_metrics(text, 3) == (0.1, 0., 0.)
    with pytest.raises(ValueError):
        proxy._parse_helper_metrics(text, 0)
    with pytest.raises(ValueError):
        proxy._parse_helper_metrics(text.replace('engine="3"', 'other="3"'), 3)
    with pytest.raises(ValueError):
        proxy._parse_helper_metrics(text.replace('engine="3"', 'engine="3",engine="3"'), 3)


def test_single_prompt_guards_do_not_trust_token_estimates():
    assert not proxy._single_helper_prompt("/completions", {"prompt": ["a", "b"]})
    assert not proxy._single_helper_prompt("/chat/completions", {"n": 4})
    assert proxy._single_helper_prompt("/completions", {"prompt": [1, 2]})
    assert proxy._single_helper_prompt("/chat/completions", {"prompt_tokens": 1})
