# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UNIFIED_KV_DEFER_LOAD_ADMISSION and UNIFIED_KV_HANDOFF_APPLY_ONCE (consumer).

A deferred remote-KV admission allocates after one dispatch, builds its load
metadata after the next, and registers in the schedule() after that; it must
end in the state an in-place async-load admission reaches.
"""

import copy
import dataclasses
from unittest.mock import Mock

import pytest

from vllm.v1.core.kv_cache_manager import KVCacheRequestUnschedulableError
from vllm.v1.core.sched import scheduler as scheduler_module
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput
from vllm.v1.request import RequestStatus
from vllm.v1.unified_kv.config import (
    defer_load_admission_enabled,
    get_unified_kv_config,
    handoff_apply_once_enabled,
)

from .utils import (
    assert_scheduler_empty,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)

pytestmark = pytest.mark.cpu_test

BLOCK = 16


def _loaded_request(request_id: int, num_tokens: int):
    request = create_request(
        request_id=request_id,
        num_tokens=num_tokens,
        do_remote_prefill=True,
        block_size=BLOCK,
    )
    # Remote block ids are per KV cache group.
    request.kv_transfer_params["remote_block_ids"] = [
        list(range(num_tokens // BLOCK + 1))
    ]
    return request


def _scheduler(defer: bool = True):
    scheduler = create_scheduler(create_vllm_config(block_size=BLOCK))
    scheduler._defer_load_admission = defer
    return scheduler


def _model_output(scheduler, scheduler_output, **kv_output):
    scheduled = [scheduler.requests[r] for r in scheduler_output.num_scheduled_tokens]
    if scheduled:
        return create_model_runner_output(scheduled, **kv_output)
    model_output = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    if kv_output:
        model_output.kv_connector_output = KVConnectorOutput(**kv_output)
    return model_output


def _step(scheduler, **kv_output):
    """schedule() -> dispatch -> post-dispatch work -> update_from_output()."""
    scheduler_output = scheduler.schedule()
    scheduler.run_post_dispatch_work()
    scheduler.update_from_output(
        scheduler_output, _model_output(scheduler, scheduler_output, **kv_output)
    )
    return scheduler_output


def _decoding(scheduler):
    """A scheduler with one request decoding, so steps dispatch work."""
    running = create_request(request_id=1, num_tokens=20, max_tokens=50)
    scheduler.add_request(running)
    _step(scheduler)
    assert running.status == RequestStatus.RUNNING
    return running


def _connector_scheduler(scheduler):
    return scheduler.connector.connector_scheduler


def _block_ids(scheduler, request):
    return scheduler.kv_cache_manager.get_block_ids(request.request_id)


def _finish_all(scheduler):
    scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)
    # Abort notifications for loads that never started go out with a step.
    _step(scheduler)


def test_deferred_admission_stages_and_end_state():
    scheduler = _scheduler()
    _decoding(scheduler)
    load = _loaded_request(2, 64)
    scheduler.add_request(load)
    load_id = load.request_id

    # Deferred while this step dispatches the decode; allocated after it.
    out = _step(scheduler)
    assert load_id not in out.kv_connector_metadata.reqs_to_recv
    assert load.status == RequestStatus.WAITING
    assert scheduler._deferred_loads[load_id].stage == "plan"
    assert any(_block_ids(scheduler, load))

    # Load metadata built after the next dispatch, still not sent.
    out = _step(scheduler)
    assert load_id not in out.kv_connector_metadata.reqs_to_recv
    assert scheduler._deferred_loads[load_id].stage == "ready"
    assert load_id in _connector_scheduler(scheduler)._prepared_loads

    # Registered as an ordinary async load, with the prepared metadata.
    out = scheduler.schedule()
    assert load.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert load.num_computed_tokens == 64
    assert load in scheduler._inflight_prefills
    assert load_id not in scheduler._deferred_loads
    assert _connector_scheduler(scheduler)._prepared_loads == {}
    sent = out.kv_connector_metadata.reqs_to_recv[load_id]
    connector = _connector_scheduler(scheduler)
    blocks = scheduler.kv_cache_manager.get_blocks(load_id)
    fresh = connector._recv_req_meta(
        load_id, load, connector._load_block_ids(load, blocks, 64)
    )
    fresh.local_request_generation = load.request_generation
    assert sent == fresh

    scheduler.run_post_dispatch_work()
    scheduler.update_from_output(out, _model_output(scheduler, out))
    _step(scheduler, finished_recving={load_id})
    _step(scheduler)
    assert load.status == RequestStatus.RUNNING
    _finish_all(scheduler)
    assert_scheduler_empty(scheduler)
    assert scheduler._deferred_loads == {}


@pytest.mark.parametrize("stage", ["alloc", "plan", "ready"])
def test_abort_during_deferred_admission_frees_and_notifies(stage):
    scheduler = _scheduler()
    _decoding(scheduler)
    load = _loaded_request(2, 64)
    scheduler.add_request(load)
    load_id = load.request_id

    out = None
    if stage == "alloc":
        # Aborted between the deferring schedule() and its dispatch.
        out = scheduler.schedule()
    else:
        _step(scheduler)
        if stage == "ready":
            _step(scheduler)
    assert scheduler._deferred_loads[load_id].stage == stage

    scheduler.finish_requests(load_id, RequestStatus.FINISHED_ABORTED)
    if out is not None:
        scheduler.run_post_dispatch_work()
        scheduler.update_from_output(out, _model_output(scheduler, out))
    assert scheduler._deferred_loads == {}
    assert _connector_scheduler(scheduler)._prepared_loads == {}
    # The producer is told to free the request's blocks, as for any abort
    # before its load started.
    out = _step(scheduler)
    assert out.kv_connector_metadata.reqs_to_recv[load_id].local_block_ids == []
    _finish_all(scheduler)
    assert_scheduler_empty(scheduler)


def test_prepared_handoff_load_meta_is_sent_unchanged():
    from vllm.v1.unified_kv.handoff import (
        UnifiedKVRequestHandoff,
        with_unified_kv_request_handoff,
    )

    scheduler = _scheduler(defer=False)
    connector = _connector_scheduler(scheduler)
    load = _loaded_request(2, 64)
    handoff = UnifiedKVRequestHandoff(
        request_id=load.request_id,
        warm_pages_by_layer={"layer": [0, 2]},
        logical_page_count_by_layer={"layer": 4},
        storage_page_size_by_layer={"layer": BLOCK},
        remote_owner_by_layer={"layer": "producer"},
        transfer_mode_by_layer={"layer": "partial"},
    )
    load.kv_transfer_params = with_unified_kv_request_handoff(
        load.kv_transfer_params, handoff
    )
    scheduler.add_request(load)
    scheduler.kv_cache_manager.allocate_slots(
        load, 0, num_external_computed_tokens=64, delay_cache_blocks=True
    )
    blocks = scheduler.kv_cache_manager.get_blocks(load.request_id)
    fresh = connector._recv_req_meta(
        load.request_id, load, connector._load_block_ids(load, blocks, 64)
    )
    assert fresh.static_warm_transfers

    connector.prepare_load_meta(load, blocks, 64)
    prepared = connector._prepared_loads[load.request_id][2]
    connector.update_state_after_alloc(load, blocks, 64)
    # The scheduler output is read only for host-buffer saves.
    meta = connector.build_connector_meta(Mock())

    assert meta.reqs_to_recv[load.request_id] is prepared
    fresh.local_request_generation = load.request_generation
    assert prepared == fresh
    assert connector._prepared_loads == {}


def test_admits_in_place_when_nothing_else_is_dispatched():
    scheduler = _scheduler()
    load = _loaded_request(2, 64)
    scheduler.add_request(load)

    out = scheduler.schedule()

    assert load.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert load.request_id in out.kv_connector_metadata.reqs_to_recv
    assert scheduler._deferred_loads == {}


def test_failed_deferred_allocation_falls_back_to_in_place(monkeypatch):
    scheduler = _scheduler()
    _decoding(scheduler)
    load = _loaded_request(2, 64)
    scheduler.add_request(load)
    allocate = scheduler.kv_cache_manager.allocate_slots

    def fail_once(request, *args, **kwargs):
        if request is load:
            monkeypatch.setattr(scheduler.kv_cache_manager, "allocate_slots", allocate)
            raise KVCacheRequestUnschedulableError(request.request_id, {}, {})
        return allocate(request, *args, **kwargs)

    monkeypatch.setattr(scheduler.kv_cache_manager, "allocate_slots", fail_once)
    _step(scheduler)
    assert load.request_id in scheduler._inline_loads
    assert load.request_id not in scheduler._deferred_loads

    out = scheduler.schedule()
    assert load.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert load.request_id in out.kv_connector_metadata.reqs_to_recv
    assert load.request_id not in scheduler._inline_loads


@pytest.mark.parametrize("installed", [True, False])
def test_handoff_apply_once_skips_installed_handoffs(monkeypatch, installed):
    scheduler = _scheduler(defer=False)
    scheduler._handoff_apply_once = True
    monkeypatch.setattr(
        scheduler.kv_cache_manager, "has_unified_kv_handoff", lambda rid: installed
    )
    decode = Mock(return_value=None)
    monkeypatch.setattr(scheduler_module, "get_unified_kv_request_handoff", decode)
    scheduler.add_request(_loaded_request(2, 64))

    scheduler.schedule()

    assert decode.called is not installed


def test_has_unified_kv_handoff_requires_every_partial_manager(monkeypatch):
    from vllm.v1.core.single_type_kv_cache_manager import PartialResidencyManager

    scheduler = _scheduler(defer=False)
    manager = scheduler.kv_cache_manager
    assert not manager.has_unified_kv_handoff("req")

    partial = [object.__new__(PartialResidencyManager) for _ in range(2)]
    partial[0].req_to_static_warm_pages = {"req": (0,)}
    partial[1].req_to_static_warm_pages = {}
    monkeypatch.setattr(manager, "_partial_residency_managers", tuple(partial))
    assert not manager.has_unified_kv_handoff("req")
    partial[1].req_to_static_warm_pages["req"] = (1,)
    assert manager.has_unified_kv_handoff("req")


def test_flags_parse_and_are_consumer_only():
    base = {"UNIFIED_KV_CONSERVE_POOL": "0"}
    config = get_unified_kv_config(base)
    assert not config.defer_load_admission and not config.handoff_apply_once
    env = {
        **base,
        "UNIFIED_KV_DEFER_LOAD_ADMISSION": "1",
        "UNIFIED_KV_HANDOFF_APPLY_ONCE": "1",
    }
    config = get_unified_kv_config(env)
    consumer = dataclasses.replace(config, role="consumer")
    producer = dataclasses.replace(config, role="producer")
    assert defer_load_admission_enabled(consumer)
    assert handoff_apply_once_enabled(consumer)
    assert not defer_load_admission_enabled(producer)
    assert not handoff_apply_once_enabled(producer)
