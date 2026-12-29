# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UNIFIED_KV_POST_DISPATCH: bookkeeping moved after the next dispatch.

Each item must leave the same end state as running it in place; only when it
happens changes.
"""

import copy
import dataclasses
from collections import Counter, deque
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
from vllm.v1.engine.core import EngineCore
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput
from vllm.v1.request import RequestStatus
from vllm.v1.unified_kv.config import (
    POST_DISPATCH_ITEMS,
    get_unified_kv_config,
    post_dispatch_items,
)

from .utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)

pytestmark = pytest.mark.cpu_test

BLOCK = 16


def _loaded_request(request_id, num_tokens, **kwargs):
    request = create_request(
        request_id=request_id, num_tokens=num_tokens, do_remote_prefill=True, **kwargs
    )
    # Remote block ids are per KV cache group.
    request.kv_transfer_params["remote_block_ids"] = [
        list(range(num_tokens // BLOCK + 1))
    ]
    return request


def _scheduler(items=(), require_free=False):
    scheduler = create_scheduler(create_vllm_config(block_size=BLOCK))
    scheduler._post_dispatch_items = frozenset(items)
    scheduler.kv_cache_manager.block_pool.require_free_cache_hits = require_free
    return scheduler


def _step(scheduler, **kv_output):
    """schedule() -> dispatch -> post-dispatch work -> update_from_output()."""
    scheduler_output = scheduler.schedule()
    scheduler.run_post_dispatch_work()
    scheduled = [scheduler.requests[r] for r in scheduler_output.num_scheduled_tokens]
    if scheduled:
        model_output = create_model_runner_output(scheduled, **kv_output)
    else:
        model_output = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
        if kv_output:
            model_output.kv_connector_output = KVConnectorOutput(**kv_output)
    scheduler.update_from_output(scheduler_output, model_output)
    return scheduler_output


def _state(scheduler):
    pool = scheduler.kv_cache_manager.block_pool
    blocks = tuple(
        (
            block.block_id,
            block.ref_cnt,
            frozenset(
                {
                    *((block.block_hash,) if block.block_hash is not None else ()),
                    *pool.cached_block_hashes_by_block.get(block.block_id, ()),
                }
            ),
        )
        for block in pool.blocks
    )
    free = frozenset(b.block_id for b in pool.free_block_queue.get_all_free_blocks())
    requests = {
        rid: (r.status, r.num_computed_tokens) for rid, r in scheduler.requests.items()
    }
    rows = [
        {rid: [b.block_id for b in row] for rid, row in m.req_to_blocks.items()}
        for m in scheduler.kv_cache_manager.coordinator.single_type_managers
    ]
    block_ids = {id(b): b.block_id for b in pool.blocks}
    pending = {block_ids[k]: v for k, v in pool.pending_free_refs.items()}
    return blocks, free, requests, rows, pending


def test_post_dispatch_items_parse_and_validate():
    base = {"UNIFIED_KV_CONSERVE_POOL": "0"}
    assert get_unified_kv_config(base).post_dispatch == frozenset()
    env = {
        **base,
        "UNIFIED_KV_POST_DISPATCH": " promote_keys, frees ,restore_keys,finish",
    }
    config = get_unified_kv_config(env)
    assert config.post_dispatch == POST_DISPATCH_ITEMS
    # Producer only.
    assert post_dispatch_items(config) == frozenset()
    producer = dataclasses.replace(config, role="producer")
    assert post_dispatch_items(producer) == POST_DISPATCH_ITEMS
    with pytest.raises(ValueError, match="UNIFIED_KV_POST_DISPATCH"):
        get_unified_kv_config({**base, "UNIFIED_KV_POST_DISPATCH": "frees,evict"})


def test_queue_runs_ready_work_after_dispatch_and_due_work_before_schedule():
    scheduler = _scheduler()
    ran = []
    entry = scheduler.kv_cache_manager.new_step_starts

    def new_step_starts():
        ran.append("schedule")
        entry()

    scheduler.kv_cache_manager.new_step_starts = new_step_starts
    scheduler.schedule()
    scheduler._defer_to_post_dispatch(lambda: ran.append("this"))
    scheduler._defer_to_post_dispatch(lambda: ran.append("next"), next_dispatch=True)
    scheduler.run_post_dispatch_work()
    assert ran == ["schedule", "this"]

    # Never past its deadline: undone work runs as schedule() starts.
    scheduler._defer_to_post_dispatch(lambda: ran.append("late"))
    scheduler.schedule()
    assert ran == ["schedule", "this", "late", "schedule"]
    scheduler.run_post_dispatch_work()
    assert ran[-1] == "next"

    # Without a dispatch everything runs.
    scheduler._defer_to_post_dispatch(lambda: ran.append("idle"), next_dispatch=True)
    scheduler.run_post_dispatch_work(dispatched=False)
    assert ran[-1] == "idle" and not scheduler._post_dispatch_queue


@pytest.mark.parametrize("queue_fills", [False, True])
def test_engine_runs_post_dispatch_work_between_dispatch_and_wait(queue_fills):
    calls = []

    class Future:
        def result(self):
            calls.append("wait")
            return SimpleNamespace()

    scheduler = SimpleNamespace(
        has_requests=lambda: True,
        should_drain_before_schedule=lambda: False,
        schedule=lambda throttle: calls.append("schedule")
        or SimpleNamespace(
            total_num_scheduled_tokens=1, pending_structured_output_tokens=False
        ),
        get_grammar_bitmask=lambda output: None,
        run_post_dispatch_work=lambda dispatched=True: calls.append(
            ("post_dispatch", dispatched)
        ),
        update_from_output=lambda output, model_output: calls.append("update") or {},
    )
    executor = SimpleNamespace(
        execute_model=lambda output, non_block: calls.append("execute") or Future(),
        sample_tokens=lambda grammar, non_block: calls.append("sample") or Future(),
    )
    engine = SimpleNamespace(
        batch_queue=deque(),
        batch_queue_size=1 if queue_fills else 2,
        scheduler=scheduler,
        model_executor=executor,
        is_ec_consumer=True,
        is_pooling_model=False,
        log_error_detail=lambda output: nullcontext(),
        log_iteration_details=lambda output: nullcontext(),
        _should_throttle_prefills=lambda: False,
        _process_aborts_queue=lambda: None,
        _flush_pending_peer_fetch_installs=lambda: None,
    )

    EngineCore.step_with_batch_queue(engine)

    dispatch = ["schedule", "execute", "sample", ("post_dispatch", True)]
    assert calls == (dispatch + ["wait", "update"] if queue_fills else dispatch)


def test_promote_keys_registers_after_dispatch_and_before_a_free():
    for abort in (False, True):
        states = []
        for items in ((), ("promote_keys",)):
            scheduler = _scheduler(items)
            request = _loaded_request(1, 3 * BLOCK + 8)
            scheduler.add_request(request)
            _step(scheduler)
            _step(scheduler, finished_recving={request.request_id})
            # Promote without scheduling it in the same step.
            assert scheduler._try_promote_blocked_waiting_request(request)
            pool = scheduler.kv_cache_manager.block_pool
            keyed = len(pool.cached_block_hash_to_block)
            assert keyed == (0 if items else 3)
            if abort:
                scheduler.finish_requests(
                    request.request_id, RequestStatus.FINISHED_ABORTED
                )
            scheduler.run_post_dispatch_work()
            assert len(pool.cached_block_hash_to_block) == 3
            states.append(_state(scheduler))
        assert states[0] == states[1]


@pytest.mark.parametrize("items", [(), ("promote_keys",)])
def test_promote_keys_lifecycle_end_state(items):
    deferred = []

    def run(items):
        scheduler = _scheduler(items)
        register = scheduler._register_promoted_keys

        def counted(request_id):
            deferred.append(request_id in scheduler._pending_promotions)
            register(request_id)

        scheduler._register_promoted_keys = counted
        loaded = [
            _loaded_request(i, n, common_prefix_len=2 * BLOCK)
            for i, n in ((1, 3 * BLOCK + 8), (2, 4 * BLOCK))
        ]
        local = create_request(request_id=3, num_tokens=2 * BLOCK + 3)
        for request in (*loaded, local):
            scheduler.add_request(request)
        trace = []
        _step(scheduler)
        _step(scheduler, finished_recving={r.request_id for r in loaded})
        # Promoted and scheduled in one step; a request arriving behind them
        # looks the prefix up.
        follower = create_request(
            request_id=4, num_tokens=3 * BLOCK, common_prefix_len=2 * BLOCK
        )
        scheduler.add_request(follower)
        for _ in range(4):
            output = _step(scheduler)
            trace.append(
                (
                    sorted(output.num_scheduled_tokens.items()),
                    sorted(
                        (r.req_id, r.num_computed_tokens)
                        for r in output.scheduled_new_reqs
                    ),
                )
            )
            scheduler.run_post_dispatch_work(dispatched=False)
            trace.append(_state(scheduler))
        return trace

    trace = run(items)
    # Both loaded requests had their registration queued; scheduled in the
    # same step, their own allocation registered the keys first.
    assert deferred == ([True, True] if items else [])
    assert trace == run(())


def test_frees_return_blocks_after_the_next_dispatch_with_the_same_end_state():
    def run(items):
        scheduler = _scheduler(items, require_free=True)
        pool = scheduler.kv_cache_manager.block_pool
        first = create_request(
            request_id=1,
            num_tokens=3 * BLOCK + 8,
            max_tokens=1,
            do_remote_decode=True,
            common_prefix_len=3 * BLOCK,
        )
        scheduler.add_request(first)
        _step(scheduler)
        free_before = pool.get_num_free_blocks()
        _step(scheduler, finished_sending={first.request_id})
        # The request is gone at once; with the item on its blocks still are.
        assert first.request_id not in scheduler.requests
        held = pool.get_num_free_blocks() == free_before
        assert held == bool(items)
        assert bool(pool.pending_free_refs) == bool(items)
        # The next step's prefix hit still sees those blocks as free.
        second = create_request(
            request_id=2,
            num_tokens=3 * BLOCK + 8,
            max_tokens=1,
            do_remote_decode=True,
            common_prefix_len=3 * BLOCK,
        )
        scheduler.add_request(second)
        output = _step(scheduler)
        assert not pool.pending_free_refs
        hit = output.scheduled_new_reqs[0].num_computed_tokens
        _step(scheduler, finished_sending={second.request_id})
        _step(scheduler)
        scheduler.run_post_dispatch_work(dispatched=False)
        return _state(scheduler), hit

    off, on = run(()), run(("frees",))
    assert on == off
    assert off[1] == 3 * BLOCK


def test_finish_returns_the_output_after_the_next_dispatch_with_the_same_end_state():
    def run(items):
        scheduler = _scheduler(items)
        first, second = (
            create_request(
                request_id=i, num_tokens=3 * BLOCK + 8, do_remote_decode=True
            )
            for i in (1, 2)
        )
        scheduler.add_request(first)
        returned = []
        for step in range(3):
            if step == 1:
                scheduler.add_request(second)
                # Finished, freed or not: an abort leaves it alone.
                assert not scheduler.finish_requests(
                    first.request_id, RequestStatus.FINISHED_ABORTED
                )
            scheduler_output = scheduler.schedule()
            scheduler.run_post_dispatch_work()
            scheduled = [
                scheduler.requests[r] for r in scheduler_output.num_scheduled_tokens
            ]
            outputs = scheduler.update_from_output(
                scheduler_output, create_model_runner_output(scheduled)
            )
            returned.append(
                sorted(
                    (
                        o.request_id,
                        o.finish_reason,
                        tuple(o.new_token_ids),
                        tuple(sorted(o.kv_transfer_params or {})),
                    )
                    for eco in outputs.values()
                    for o in eco.outputs
                )
            )
        scheduler.run_post_dispatch_work(dispatched=False)
        return returned, _state(scheduler)

    (returned_off, state_off), (returned_on, state_on) = run(()), run(("finish",))
    assert state_on == state_off
    assert returned_off[0] and not returned_on[0]
    # Each finish leaves one step later, with the same handoff.
    assert returned_on[1:] == returned_off[:-1]


def test_restore_keys_register_then_pin_after_dispatch():
    def run(items):
        scheduler = _scheduler(items)
        manager = scheduler.kv_cache_manager
        pool = manager.block_pool
        request = create_request(request_id=1, num_tokens=3 * BLOCK + 8, max_tokens=4)
        scheduler.add_request(request)
        _step(scheduler)
        blocks = manager.coordinator.single_type_managers[0].req_to_blocks[
            request.request_id
        ]
        for block in blocks:
            pool._remove_cached_block_hashes(block)
        log = []
        connector = scheduler.connector
        scheduler.unified_kv_archive_enabled = True
        connector.advance_unified_kv_archives = lambda kvm, requests, reserved: (
            log.append(("restored", kvm.restore_block_keys(request, [0])))
        )
        connector.take_unified_kv_finalized_prefixes = lambda: ("prefix",)
        connector.on_unified_kv_finalized = lambda prefix: log.append(
            ("pinned", prefix, len(pool.cached_block_hash_to_block))
        )
        scheduler.schedule()
        during_schedule = list(log)
        scheduler.run_post_dispatch_work()
        return during_schedule, log, _state(scheduler)

    (sched_off, log_off, state_off), (sched_on, log_on, state_on) = (
        run(()),
        run(("restore_keys",)),
    )
    assert sched_off == log_off == [("restored", 3), ("pinned", "prefix", 3)]
    # Queued: nothing during schedule(), then the same order after dispatch.
    assert sched_on == [("restored", 0)]
    assert log_on == [("restored", 0), ("pinned", "prefix", 3)]
    assert state_on == state_off


def test_captured_frees_hold_blocks_only_for_done_holders():
    pool = BlockPool(8, enable_caching=True, hash_block_size=BLOCK)
    pool.require_free_cache_hits = True
    namespace = pool.get_or_create_namespace(1, enable_caching=True)
    block, other = pool.get_new_blocks(2)
    ns_block = namespace.get_new_blocks(1)[0]
    page = BlockHash(b"p" * 32)
    pool._insert_block_hash(make_block_hash_with_group_id(page, 0), block, BLOCK)
    namespace._insert_block_hash(
        make_block_hash_with_group_id(page, 1), ns_block, BLOCK
    )
    assert pool.get_cached_block(page, [0, 1]) is None

    captured: list = []
    pool.capture_frees(captured)
    pool.free_blocks([block])
    namespace.free_blocks([ns_block])
    pool.capture_frees(None)

    assert (block.ref_cnt, ns_block.ref_cnt) == (1, 1)
    assert pool.pending_free_refs == Counter({id(block): 1, id(ns_block): 1})
    # As if already free: a hit may take them, and an export of another
    # request with that prefix finds them stable.
    assert pool.get_cached_block(page, [0, 1]) == [block, ns_block]
    coordinator = SimpleNamespace(
        single_type_managers=[
            SimpleNamespace(
                block_pool=pool, block_size=BLOCK, req_to_blocks={"r": [other]}
            ),
            SimpleNamespace(block_pool=namespace, block_size=BLOCK, req_to_blocks={}),
        ],
        _export_pins=Counter(),
        block_pool=pool,
    )
    request = SimpleNamespace(request_id="r", block_hashes=[page])
    ids, pins, relocated = KVCacheCoordinator.pin_export_blocks(
        coordinator, request, BLOCK, [[True], [True]]
    )
    assert ids == ([block.block_id], [ns_block.block_id]) and relocated == 2
    pool.touch([block])

    pool.release_captured_frees(captured)
    assert not pool.pending_free_refs
    assert (block.ref_cnt, ns_block.ref_cnt) == (2, 1)
    free_ids = {b.block_id for b in pool.free_block_queue.get_all_free_blocks()}
    assert block.block_id not in free_ids and other.block_id not in free_ids
    KVCacheCoordinator.release_export_blocks(coordinator, pins)
    assert (block.ref_cnt, ns_block.ref_cnt) == (1, 0)
