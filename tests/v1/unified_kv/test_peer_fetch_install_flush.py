# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""§5.2 eager flush of queued producer page-table installs.

``EngineCore`` drains and collective_rpc-flushes newly queued peer-fetch
installs immediately after ``update_from_output``, rather than waiting for
the next ``schedule()``/``build_connector_meta`` cycle. Both drain sites pop
the same fields, so this only needs to verify
``pop_pending_peer_fetch_installs`` pops exactly once and leaves nothing for
the fallback per-step drain to find. Handoff-export holds on the owner
binding are one of those fields: they must reach every producer worker with
the install, before the consumer can name the request.

The tests below additionally pin down that both ``EngineCore.step`` and
``EngineCore.step_with_batch_queue`` (the async/multi-batch scheduling path)
call the flush right after ``update_from_output`` — ``step_with_batch_queue``
was previously missing this call, which let a queued install race a
consumer's handoff of the same ``prefill_request_id`` whenever a server ran
with concurrent batches in flight.
"""

from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, call

from tests.v1.kv_connector.unit.utils import make_nixl_scheduler
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
    NixlBaseConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine.core import EngineCore


def _make_scheduler_stub() -> NixlBaseConnectorScheduler:
    scheduler = object.__new__(NixlBaseConnectorScheduler)
    scheduler._pending_peer_fetch_installs = {}
    scheduler._pending_peer_fetch_removals = set()
    scheduler._pending_peer_fetch_export_holds = {}
    scheduler._peer_fetch_ids_by_request = {}
    scheduler._prefill_request_ids = {}
    scheduler._unified_kv_peer_fetch_enabled = True
    return scheduler


def test_pop_returns_none_when_nothing_is_pending():
    scheduler = _make_scheduler_stub()
    assert scheduler.pop_pending_peer_fetch_installs() is None


def test_pop_drains_installs_and_removals_exactly_once():
    scheduler = _make_scheduler_stub()
    scheduler._pending_peer_fetch_installs = {7: ((1, 2), (3, 4))}
    scheduler._pending_peer_fetch_removals = {3}

    pending = scheduler.pop_pending_peer_fetch_installs()

    assert pending == ({7: ((1, 2), (3, 4))}, (3,), {})
    # Draining clears the shared state build_connector_meta() would
    # otherwise pick up next step, so nothing is applied twice.
    assert scheduler.pop_pending_peer_fetch_installs() is None


def test_pop_reports_removals_with_no_installs():
    scheduler = _make_scheduler_stub()
    scheduler._pending_peer_fetch_removals = {9}

    pending = scheduler.pop_pending_peer_fetch_installs()

    assert pending == ({}, (9,), {})


def test_pop_pending_installs_carries_holds():
    scheduler = _make_scheduler_stub()
    scheduler.record_peer_fetch_page_table("req", 7, ([1, 2], [3]))
    scheduler.hold_peer_fetch_binding("req")
    # A request without a recorded table has no binding to hold.
    scheduler.hold_peer_fetch_binding("unknown")

    pending = scheduler.pop_pending_peer_fetch_installs()

    assert pending == ({7: ((1, 2), (3,))}, (), {7: "req"})
    assert scheduler.pop_pending_peer_fetch_installs() is None


def test_build_connector_meta_carries_holds():
    scheduler = make_nixl_scheduler(heartbeat=True)
    scheduler._unified_kv_peer_fetch_enabled = True
    scheduler.record_peer_fetch_page_table("req", 7, ([1, 2], [3]))
    scheduler.hold_peer_fetch_binding("req")

    meta = scheduler.build_connector_meta(SchedulerOutput.make_empty())

    assert isinstance(meta, NixlConnectorMetadata)
    assert meta.unified_kv_peer_fetch_installs == {7: ((1, 2), (3,))}
    assert meta.unified_kv_peer_fetch_export_holds == {7: "req"}
    assert scheduler.pop_pending_peer_fetch_installs() is None
    assert not scheduler.build_connector_meta(
        SchedulerOutput.make_empty()
    ).unified_kv_peer_fetch_export_holds


def test_retire_cancels_unsent_hold():
    scheduler = _make_scheduler_stub()
    scheduler._prefill_request_ids["req"] = 7
    scheduler.record_peer_fetch_page_table("req", 7, ([1, 2], [3]))
    scheduler.hold_peer_fetch_binding("req")

    assert scheduler.retire_prefill_request_id("req") == 7
    # Never pushed: install and hold are both cancelled in place.
    assert scheduler.pop_pending_peer_fetch_installs() is None

    # Once pushed, retirement is a removal, which forgets the worker's hold.
    scheduler._prefill_request_ids["req2"] = 8
    scheduler.record_peer_fetch_page_table("req2", 8, ([4], [5]))
    scheduler.hold_peer_fetch_binding("req2")
    assert scheduler.pop_pending_peer_fetch_installs()[2] == {8: "req2"}
    scheduler.retire_prefill_request_id("req2")
    assert scheduler.pop_pending_peer_fetch_installs() == ({}, (8,), {})


class _FakeFuture:
    """A ``concurrent.futures.Future`` stand-in with a pre-set result."""

    def __init__(self, result):
        self._result = result

    def result(self):
        return self._result


def _make_engine_core_stub(pending_installs, handoff_exports=None):
    """Bare ``EngineCore`` with just enough state to drive one step.

    Bypasses ``__init__`` (which needs a real model/executor) the same way
    ``_make_scheduler_stub`` above bypasses the connector's ``__init__``.
    """
    engine_core = object.__new__(EngineCore)
    engine_core.batch_queue = deque(maxlen=1)
    engine_core.batch_queue_size = 1
    engine_core.is_ec_consumer = False
    engine_core.is_pooling_model = False
    engine_core.check_for_draft_tokens = False
    engine_core.async_scheduling = False
    engine_core.aborts_queue = Mock(empty=Mock(return_value=True))
    engine_core.vllm_config = SimpleNamespace(
        observability_config=SimpleNamespace(enable_logging_iteration_details=False)
    )
    engine_core.collective_rpc = Mock()

    scheduler_output = SimpleNamespace(total_num_scheduled_tokens=1)
    scheduler = Mock()
    scheduler.has_requests.return_value = True
    scheduler.schedule.return_value = scheduler_output
    scheduler.update_from_output.return_value = {}
    scheduler.connector = Mock()
    scheduler.connector.pop_pending_peer_fetch_installs.return_value = pending_installs
    scheduler.connector.pop_pending_handoff_exports.return_value = handoff_exports
    engine_core.scheduler = scheduler

    model_output = Mock()
    model_executor = Mock()
    model_executor.execute_model.return_value = _FakeFuture(model_output)
    engine_core.model_executor = model_executor

    return engine_core


def test_step_flushes_pending_installs_after_update_from_output():
    installs, removals, holds = {7: ((1, 2), (3, 4))}, (3,), {}
    engine_core = _make_engine_core_stub((installs, removals, holds))

    engine_core.step()

    engine_core.collective_rpc.assert_called_once_with(
        "apply_peer_fetch_installs_now", args=(installs, removals, holds)
    )


def test_step_with_batch_queue_flushes_pending_installs_after_update_from_output():
    """Regression test: this call site was missing the flush entirely.

    Without it, a page-table row queued for a request whose
    ``prefill_request_id`` is handed to a consumer in this same step's
    outputs would not reach the producer's workers until the *next* step,
    racing the id's arrival at the consumer whenever concurrent batches
    (async scheduling / ``step_with_batch_queue``) are in flight.
    """
    installs, removals, holds = {7: ((1, 2), (3, 4))}, (3,), {}
    engine_core = _make_engine_core_stub((installs, removals, holds))

    engine_core.step_with_batch_queue()

    engine_core.collective_rpc.assert_called_once_with(
        "apply_peer_fetch_installs_now", args=(installs, removals, holds)
    )


def test_step_with_batch_queue_skips_flush_when_nothing_pending():
    engine_core = _make_engine_core_stub(None)

    engine_core.step_with_batch_queue()

    engine_core.collective_rpc.assert_not_called()


def test_step_submits_handoff_exports_after_their_holds():
    installs, removals, holds = {7: ((1, 2),)}, (), {7: "req"}
    exports = ["export"]
    engine_core = _make_engine_core_stub((installs, removals, holds), exports)

    engine_core.step()

    assert engine_core.collective_rpc.call_args_list == [
        call("apply_peer_fetch_installs_now", args=(installs, removals, holds)),
        call("submit_handoff_exports_now", args=(exports,)),
    ]
