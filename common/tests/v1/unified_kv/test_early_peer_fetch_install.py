# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UNIFIED_KV_EARLY_PEER_FETCH_INSTALL: rows and holds ride the final chunk."""

from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from tests.v1.kv_connector.unit.utils import make_nixl_scheduler
from tests.v1.unified_kv.test_peer_fetch_install_flush import _make_engine_core_stub
from tests.v1.unified_kv.test_warm_release import (
    _CONSERVE_ENV,
    _FakeWorker,
    _negotiator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_scheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.unified_kv.config import (
    early_peer_fetch_install_mode,
    get_unified_kv_config,
    reset_unified_kv_config_cache,
)
from vllm.v1.unified_kv.early_install import EARLY_INSTALL_STATS, compare_early_rows
from vllm.v1.unified_kv.export_gate import (
    get_handoff_export_gate,
    reset_handoff_export_gate,
)

pytestmark = pytest.mark.cpu_test

# Group 0 is the copy engine's (C4A); group 1 a window cache.
ROWS = ((5, 6, 7), (11, 12, 13))
TRIMMED = ((5, 6, 7), (0, 12, 13))


@pytest.fixture(autouse=True)
def _fresh_stats(monkeypatch):
    monkeypatch.setattr(
        base_scheduler, "EARLY_INSTALL_STATS", type(EARLY_INSTALL_STATS)()
    )
    monkeypatch.setattr(
        base_scheduler,
        "_producer_layer_geometry",
        lambda owner: SimpleNamespace(
            partial_layers=frozenset({"c4a"}), group_id_by_layer={"c4a": 0, "swa": 1}
        ),
    )


def _stats():
    return base_scheduler.EARLY_INSTALL_STATS


def _connector(mode: str = "1"):
    sched = make_nixl_scheduler(heartbeat=True)
    sched.early_peer_fetch_install_mode = mode
    sched._unified_kv_peer_fetch_enabled = True
    sched._prefill_request_ids = {}
    sched._next_prefill_request_id = 7
    sched._early_peer_fetch_installs = {}
    sched._pending_peer_fetch_export_hold_cancels = set()
    return sched


def _meta(sched):
    return sched.build_connector_meta(SchedulerOutput.make_empty())


def _final_chunk(sched, *, export_expected: bool = True):
    """The final-chunk step: queue, then that step's metadata carries it."""
    sched.queue_early_peer_fetch_install(
        "req", [list(row) for row in ROWS], export_expected=export_expected
    )
    return _meta(sched)


def _handoff(sched, rows=TRIMMED, *, export_queued: bool = True):
    """What request_finished and _offer_unified_kv_handoff do at the handoff."""
    prefill_request_id = sched.allocate_prefill_request_id("req")
    sched.record_handoff_peer_fetch_page_table("req", prefill_request_id, rows)
    if export_queued:
        sched.hold_peer_fetch_binding("req")
    sched.settle_early_peer_fetch_install("req", export_queued)


@pytest.mark.parametrize(
    ("handoff", "expected"),
    [
        (ROWS, "same"),
        (TRIMMED, "trimmed"),
        (((5, 6, 0), (11, 12, 13)), "mismatch"),
        (((5, 6, 7), (11, 99, 13)), "mismatch"),
        (((5, 6, 7), (11, 12)), "mismatch"),
        (((5, 6, 7),), "mismatch"),
    ],
)
def test_compare_early_rows(handoff, expected):
    assert compare_early_rows(ROWS, handoff, {0}) == expected


def test_final_chunk_meta_carries_rows_and_hold():
    sched = _connector()
    meta = _final_chunk(sched)

    assert meta.unified_kv_peer_fetch_installs == {7: ROWS}
    assert meta.unified_kv_peer_fetch_export_holds == {7: "req"}
    assert meta.unified_kv_lease_exempt == ("req",)
    assert _stats().queued == 1


def test_matching_handoff_needs_no_flush():
    sched = _connector()
    _final_chunk(sched)
    _handoff(sched)

    assert sched.pop_pending_peer_fetch_installs() is None
    meta = _meta(sched)
    assert not meta.unified_kv_peer_fetch_installs
    assert not meta.unified_kv_peer_fetch_export_holds
    assert not meta.unified_kv_peer_fetch_export_hold_cancels
    assert (_stats().handoffs, _stats().trimmed, _stats().mismatches) == (1, 1, 0)
    assert _stats().fallback_flushes == 0


def test_shadow_handoff_sends_both_paths():
    sched = _connector("shadow")
    _final_chunk(sched)
    _handoff(sched)

    assert sched.pop_pending_peer_fetch_installs() == ({7: TRIMMED}, (), {7: "req"})
    assert _stats().mismatches == 0


def test_mismatched_handoff_falls_back_to_the_blocking_flush():
    sched = _connector()
    _final_chunk(sched)
    moved = ((5, 6, 8), (11, 12, 13))
    _handoff(sched, moved)

    assert sched.pop_pending_peer_fetch_installs() == ({7: moved}, (), {})
    assert (_stats().mismatches, _stats().fallback_flushes) == (1, 1)


def test_unpredicted_export_holds_with_the_blocking_flush():
    sched = _connector()
    _final_chunk(sched, export_expected=False)
    _handoff(sched)

    assert sched.pop_pending_peer_fetch_installs() == ({}, (), {7: "req"})
    assert _stats().export_unpredicted == 1


def test_unused_hold_is_cancelled_next_step():
    sched = _connector()
    _final_chunk(sched)
    _handoff(sched, export_queued=False)

    assert sched.pop_pending_peer_fetch_installs() is None
    assert _meta(sched).unified_kv_peer_fetch_export_hold_cancels == (7,)
    assert not _meta(sched).unified_kv_peer_fetch_export_hold_cancels
    assert _stats().export_held_unused == 1


def test_discard_after_final_chunk_queues_removal():
    sched = _connector()
    _final_chunk(sched)
    sched.discard_early_peer_fetch_install("req")
    sched.discard_early_peer_fetch_install("req")

    # A removal does not need the blocking flush; it forgets the hold too.
    assert sched.pop_pending_peer_fetch_installs() is None
    meta = _meta(sched)
    assert meta.unified_kv_peer_fetch_removals == (7,)
    assert not meta.unified_kv_peer_fetch_export_holds
    assert "req" not in sched._prefill_request_ids
    assert _stats().discarded == 1


def test_discard_before_the_step_is_built_cancels_in_place():
    sched = _connector()
    sched.queue_early_peer_fetch_install("req", ROWS, export_expected=True)
    sched.discard_early_peer_fetch_install("req")

    meta = _meta(sched)
    assert not meta.unified_kv_peer_fetch_installs
    assert not meta.unified_kv_peer_fetch_removals
    assert not meta.unified_kv_peer_fetch_export_holds


def test_aborted_after_final_chunk_retires_its_id():
    sched = _connector()
    _final_chunk(sched)
    request = SimpleNamespace(
        request_id="req",
        kv_transfer_params={"do_remote_decode": True},
        status=RequestStatus.FINISHED_ABORTED,
    )

    assert sched.request_finished(request, (list(ROWS[0]), list(ROWS[1]))) == (
        False,
        None,
    )
    assert _meta(sched).unified_kv_peer_fetch_removals == (7,)


def test_rerun_final_chunk_requeues_under_a_new_id():
    sched = _connector()
    _final_chunk(sched)
    sched.queue_early_peer_fetch_install("req", ((1, 2, 3), (4,)), export_expected=True)

    meta = _meta(sched)
    assert meta.unified_kv_peer_fetch_removals == (7,)
    assert meta.unified_kv_peer_fetch_installs == {8: ((1, 2, 3), (4,))}
    assert meta.unified_kv_peer_fetch_export_holds == {8: "req"}


def test_mode_zero_keeps_the_handoff_path():
    sched = _connector("0")
    sched.queue_early_peer_fetch_install("req", ROWS, export_expected=True)
    assert not _meta(sched).unified_kv_peer_fetch_installs

    sched.record_handoff_peer_fetch_page_table("req", 7, ROWS)
    sched.hold_peer_fetch_binding("req")
    assert sched.pop_pending_peer_fetch_installs() == ({7: ROWS}, (), {7: "req"})


@pytest.fixture
def gate(monkeypatch):
    for key, value in _CONSERVE_ENV.items():
        monkeypatch.setenv(key, value)
    reset_unified_kv_config_cache()
    reset_handoff_export_gate()
    yield get_handoff_export_gate()
    reset_handoff_export_gate()
    reset_unified_kv_config_cache()


def test_hold_cancel_releases_the_binding(gate):
    negotiator = _negotiator(_FakeWorker())
    negotiator.apply_page_table_updates({7: ROWS}, (), {7: "req"})
    assert not gate.may_bind(7)

    negotiator.apply_page_table_updates({}, (), None, (7,))
    assert gate.may_bind(7)
    assert negotiator._page_table[7] == ROWS


def test_retire_and_hold_again_in_one_update(gate):
    """A rerun final chunk retires the old id and holds the new one together."""
    negotiator = _negotiator(_FakeWorker())
    negotiator.apply_page_table_updates({7: ROWS}, (), {7: "req"})
    negotiator.apply_page_table_updates({8: ROWS}, (7,), {8: "req"})

    assert not gate.may_bind(8)
    assert gate.start("req")
    gate.finish("req")
    assert gate.may_bind(8)


def _early_engine_core(pending, exports, submit: Future):
    engine_core = _make_engine_core_stub(pending, exports)
    engine_core.scheduler.connector.unified_kv_early_peer_fetch_install = "1"
    engine_core.model_executor.collective_rpc.return_value = submit
    engine_core._handoff_export_submits = deque()
    return engine_core


def test_batch_queue_submits_exports_without_blocking():
    submit: Future = Future()
    engine_core = _early_engine_core(None, ["export"], submit)

    engine_core.step_with_batch_queue()

    engine_core.collective_rpc.assert_not_called()
    engine_core.model_executor.collective_rpc.assert_called_once_with(
        "submit_handoff_exports_now", args=(["export"],), non_block=True
    )
    assert list(engine_core._handoff_export_submits) == [submit]


def test_failed_export_submit_raises_at_the_next_flush():
    submit: Future = Future()
    engine_core = _early_engine_core(None, ["export"], submit)
    engine_core.step_with_batch_queue()
    submit.set_exception(RuntimeError("worker failed"))
    engine_core.scheduler.connector.pop_pending_handoff_exports.return_value = None

    with pytest.raises(RuntimeError, match="worker failed"):
        engine_core.step_with_batch_queue()


def test_fallback_rows_still_flush_synchronously():
    pending: tuple[dict, tuple, dict] = ({7: ROWS}, (), {})
    engine_core = _early_engine_core(pending, None, Future())

    engine_core.step()

    engine_core.collective_rpc.assert_called_once_with(
        "apply_peer_fetch_installs_now", args=pending
    )


@pytest.fixture
def scheduler(monkeypatch):
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
    reset_unified_kv_config_cache()
    scheduler = create_scheduler()
    connector = Mock()
    connector.expects_unified_kv_handoff_export.return_value = True
    scheduler.connector = connector
    scheduler._early_peer_fetch_install = "1"
    scheduler.unified_kv_store_export_at_handoff = True
    yield scheduler
    reset_unified_kv_config_cache()


def _producer_request(scheduler, *, max_tokens: int = 1, remote_decode: bool = True):
    [request] = create_requests(num_requests=1, num_tokens=300, max_tokens=max_tokens)
    request.kv_transfer_params = {"do_remote_decode": remote_decode}
    scheduler.add_request(request)
    return request


@pytest.mark.parametrize(
    ("num_computed", "num_new", "max_tokens", "remote_decode", "queued"),
    [
        (0, 300, 1, True, True),
        (256, 44, 1, True, True),
        (0, 256, 1, True, False),
        (0, 300, 16, True, False),
        (0, 300, 1, False, False),
    ],
)
def test_queue_early_installs_on_the_final_chunk_only(
    scheduler, num_computed, num_new, max_tokens, remote_decode, queued
):
    request = _producer_request(
        scheduler, max_tokens=max_tokens, remote_decode=remote_decode
    )
    request.num_computed_tokens = num_computed
    scheduler.kv_cache_manager.get_block_ids = lambda req_id: ([1, 2], [3])

    scheduler._queue_unified_kv_early_installs({request.request_id: num_new})

    if queued:
        scheduler.connector.queue_early_peer_fetch_install.assert_called_once_with(
            request.request_id, ([1, 2], [3]), export_expected=True
        )
        scheduler.connector.expects_unified_kv_handoff_export.assert_called_once_with(
            300
        )
    else:
        scheduler.connector.queue_early_peer_fetch_install.assert_not_called()


@pytest.mark.parametrize("export_queued", [True, False])
def test_free_request_settles_the_export_decision(scheduler, export_queued):
    request = _producer_request(scheduler)
    connector = scheduler.connector
    connector.get_unified_kv_producer_handoff.return_value = SimpleNamespace()
    connector.on_unified_kv_handoff.return_value = export_queued
    scheduler._connector_finished = lambda request: (True, None)
    request.status = RequestStatus.FINISHED_LENGTH_CAPPED

    scheduler._free_request(request)

    connector.settle_early_peer_fetch_install.assert_called_once_with(
        request.request_id, export_queued
    )


def test_preempt_discards_the_early_install(scheduler):
    request = _producer_request(scheduler)
    connector = scheduler.connector
    scheduler.connector = None
    scheduler.schedule()
    scheduler.connector = connector
    scheduler.running.remove(request)

    scheduler._preempt_request(request, 0.0)

    connector.discard_early_peer_fetch_install.assert_called_once_with(
        request.request_id
    )


_PRODUCER_ENV = {
    "UNIFIED_KV": "1",
    "UNIFIED_KV_ROLE": "producer",
    "UNIFIED_KV_PEER_FETCH": "1",
    "UNIFIED_KV_CONSERVE_POOL": "0",
    "UNIFIED_KV_EARLY_PEER_FETCH_INSTALL": "1",
}


def test_early_install_needs_a_peer_fetch_producer():
    config = get_unified_kv_config(_PRODUCER_ENV)
    assert early_peer_fetch_install_mode(config) == "1"
    for override in ({"UNIFIED_KV_ROLE": "consumer"}, {"UNIFIED_KV_PEER_FETCH": "0"}):
        config = get_unified_kv_config({**_PRODUCER_ENV, **override})
        assert early_peer_fetch_install_mode(config) == "0"


def test_c4a_permutation_keeps_early_install():
    config = get_unified_kv_config(
        {
            **_PRODUCER_ENV,
            "UNIFIED_KV_CONSERVE_POOL": "1",
            "UNIFIED_KV_PAGE_PLACEMENT": "worker",
            "UNIFIED_KV_PRODUCER_C4A_PERMUTE": "1",
        }
    )
    assert config.producer_c4a_permute
    assert early_peer_fetch_install_mode(config) == "1"


def test_negotiator_regroups_only_unbound_rows(gate):
    negotiator = _negotiator(_FakeWorker())
    negotiator.apply_page_table_updates({7: ROWS, 8: ROWS}, ())
    negotiator._request_owners[8] = ("consumer", 0, 0)

    assert negotiator.permute_page_table_rows(7, {0: ([0], [2])})
    assert negotiator._page_table[7] == ((7, 6, 5), ROWS[1])
    assert not negotiator.permute_page_table_rows(8, {0: ([0], [2])})
    assert negotiator._page_table[8] == ROWS
    assert not negotiator.permute_page_table_rows(9, {0: ([0], [2])})


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError, match="UNIFIED_KV_EARLY_PEER_FETCH_INSTALL"):
        get_unified_kv_config(
            {**_PRODUCER_ENV, "UNIFIED_KV_EARLY_PEER_FETCH_INSTALL": "2"}
        )
