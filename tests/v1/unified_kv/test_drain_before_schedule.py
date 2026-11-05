# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""UNIFIED_KV_DRAIN_BEFORE_SCHEDULE: while a KV load is in flight and the next
step would not fill its token budget, the engine takes the oldest in-flight
step's output before scheduling, so a load that output reports done is
computed in the very next step (PLAN_same_step_load_report_20261103 §3.2)."""

from collections import deque
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCore
from vllm.v1.request import Request, RequestStatus

pytestmark = pytest.mark.cpu_test

_BUDGET = 64
_BLOCK = 16


class _FakeFuture:
    def __init__(self, result):
        self._result = result

    def result(self):
        return self._result


def _make_engine_core(drain: bool) -> EngineCore:
    """Bare ``EngineCore`` with a two-deep batch queue, as under PP2."""
    engine_core = object.__new__(EngineCore)
    engine_core.batch_queue = deque(maxlen=2)
    engine_core.batch_queue_size = 2
    engine_core.is_ec_consumer = True
    engine_core.is_pooling_model = False
    engine_core.check_for_draft_tokens = False
    engine_core.async_scheduling = True
    engine_core.aborts_queue = Mock(empty=Mock(return_value=True))
    engine_core.vllm_config = SimpleNamespace(
        observability_config=SimpleNamespace(enable_logging_iteration_details=False)
    )
    engine_core.collective_rpc = Mock()

    steps = iter(range(1, 100))
    scheduler = Mock()
    scheduler.connector = None
    scheduler.has_requests.return_value = True
    scheduler.should_drain_before_schedule.return_value = drain
    scheduler.schedule.side_effect = lambda *_: SimpleNamespace(
        step=next(steps),
        total_num_scheduled_tokens=8,
        pending_structured_output_tokens=False,
    )
    scheduler.get_grammar_bitmask.return_value = None
    scheduler.update_from_output.side_effect = lambda output, model_output: {
        0: model_output
    }
    engine_core.scheduler = scheduler

    model_executor = Mock()
    model_executor.execute_model.return_value = _FakeFuture(None)
    model_executor.sample_tokens.side_effect = lambda *_, **__: _FakeFuture(
        f"output-{scheduler.schedule.call_count}"
    )
    engine_core.model_executor = model_executor
    return engine_core


def _scheduler_calls(engine_core: EngineCore) -> list[str]:
    names = {"schedule", "update_from_output"}
    return [c[0] for c in engine_core.scheduler.mock_calls if c[0] in names]


def test_full_queue_order_unchanged_when_off():
    engine_core = _make_engine_core(drain=False)

    assert engine_core.step_with_batch_queue() == (None, True)
    outputs, executed = engine_core.step_with_batch_queue()

    assert (outputs, executed) == ({0: "output-1"}, True)
    assert _scheduler_calls(engine_core) == [
        "schedule",
        "schedule",
        "update_from_output",
    ]
    assert len(engine_core.batch_queue) == 1


def test_drain_takes_the_oldest_output_before_scheduling():
    engine_core = _make_engine_core(drain=True)

    assert engine_core.step_with_batch_queue() == (None, True)
    outputs, executed = engine_core.step_with_batch_queue()

    assert (outputs, executed) == ({0: "output-1"}, False)
    assert _scheduler_calls(engine_core) == ["schedule", "update_from_output"]
    assert not engine_core.batch_queue
    (scheduled, _), _ = engine_core.scheduler.update_from_output.call_args
    assert scheduled.step == 1

    # The next call schedules with that output already applied.
    assert engine_core.step_with_batch_queue() == (None, True)
    assert _scheduler_calls(engine_core)[-1] == "schedule"
    assert len(engine_core.batch_queue) == 1


def test_empty_queue_always_schedules():
    engine_core = _make_engine_core(drain=True)

    assert engine_core.step_with_batch_queue() == (None, True)

    engine_core.scheduler.schedule.assert_called_once()
    engine_core.scheduler.should_drain_before_schedule.assert_not_called()


# ---------------------------------------------------------------- scheduler


@pytest.fixture
def drain_env(monkeypatch):
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
    monkeypatch.setenv("UNIFIED_KV_ROLE", "producer")
    monkeypatch.setenv("UNIFIED_KV_DRAIN_BEFORE_SCHEDULE", "1")


def _matched_tokens(table: dict[str, int]) -> Callable[[Request, int], tuple]:
    def get_num_new_matched_tokens(request: Request, _: int) -> tuple[int, bool]:
        matched = table.get(request.request_id, 0)
        return matched, matched > 0

    return get_num_new_matched_tokens


def _make_scheduler(async_scheduling: bool = False) -> tuple[Scheduler, dict]:
    vllm_config = create_vllm_config(
        max_num_batched_tokens=_BUDGET, block_size=_BLOCK, kv_role="kv_producer"
    )
    vllm_config.scheduler_config.async_scheduling = async_scheduling
    scheduler = create_scheduler(vllm_config)
    matched: dict[str, int] = {}
    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.side_effect = _matched_tokens(
        matched
    )
    scheduler.connector.take_events.return_value = ()
    scheduler.connector.request_finished.return_value = (False, None)
    return scheduler, matched


def _admit_load(scheduler: Scheduler, matched: dict, num_tokens: int = 160):
    """Schedule one step that admits an async load and nothing else."""
    request = create_request(
        num_tokens=num_tokens, block_size=_BLOCK, do_remote_decode=True
    )
    matched[request.request_id] = num_tokens - _BLOCK
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert request.request_id not in output.num_scheduled_tokens
    return request, output


def test_load_reported_in_step_k_runs_in_the_next_schedule(drain_env):
    scheduler, matched = _make_scheduler()
    request, step_k = _admit_load(scheduler, matched)

    assert scheduler.should_drain_before_schedule()

    scheduler.update_from_output(
        step_k,
        create_model_runner_output(reqs=[], finished_recving={request.request_id}),
    )
    assert not scheduler.should_drain_before_schedule()
    step_k1 = scheduler.schedule()

    assert step_k1.num_scheduled_tokens == {request.request_id: _BLOCK}
    assert request.status == RequestStatus.RUNNING


def test_no_drain_without_a_load_in_flight(drain_env):
    scheduler, _ = _make_scheduler()
    assert not scheduler.should_drain_before_schedule()

    scheduler.add_request(create_request(num_tokens=8, block_size=_BLOCK))
    assert not scheduler.should_drain_before_schedule()


def test_no_drain_when_off(monkeypatch, drain_env):
    monkeypatch.setenv("UNIFIED_KV_DRAIN_BEFORE_SCHEDULE", "0")
    scheduler, matched = _make_scheduler()
    _admit_load(scheduler, matched)

    assert not scheduler.should_drain_before_schedule()


def test_no_drain_on_consumer(monkeypatch, drain_env):
    monkeypatch.setenv("UNIFIED_KV_ROLE", "consumer")
    scheduler, matched = _make_scheduler()
    _admit_load(scheduler, matched)

    assert not scheduler.should_drain_before_schedule()


def test_no_drain_while_paused(drain_env):
    scheduler, matched = _make_scheduler()
    _admit_load(scheduler, matched)

    scheduler.set_pause_state(PauseState.PAUSED_NEW)
    assert not scheduler.should_drain_before_schedule()


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_running_prefill_counts_its_unscheduled_tokens(drain_env, async_scheduling):
    scheduler, matched = _make_scheduler(async_scheduling)
    _admit_load(scheduler, matched)
    prefill = create_request(num_tokens=100, block_size=_BLOCK, do_remote_decode=True)
    scheduler.add_request(prefill)

    # A new prompt counts whole: 100 tokens fill the next step.
    assert not scheduler.should_drain_before_schedule()

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {prefill.request_id: _BUDGET}
    # 36 tokens left of the prompt leave budget unused.
    assert scheduler.should_drain_before_schedule()

    other = create_request(num_tokens=40, block_size=_BLOCK)
    scheduler.add_request(other)
    # 36 + 40 fill it.
    assert not scheduler.should_drain_before_schedule()


def test_last_chunk_awaiting_its_output_counts_nothing(drain_env):
    scheduler, matched = _make_scheduler(async_scheduling=True)
    _admit_load(scheduler, matched)
    prefill = create_request(
        num_tokens=_BUDGET - 4, block_size=_BLOCK, do_remote_decode=True
    )
    scheduler.add_request(prefill)
    other = create_request(num_tokens=_BUDGET - 1, block_size=_BLOCK)

    scheduler.schedule()
    assert prefill.num_output_placeholders == 1
    scheduler.add_request(other)

    # Only the new 63-token prompt counts; the finished prefill takes none.
    assert scheduler.should_drain_before_schedule()


def test_finished_load_counts_its_remaining_tokens(drain_env):
    scheduler, matched = _make_scheduler()
    loading, step = _admit_load(scheduler, matched)
    loaded, step = _admit_load(scheduler, matched, num_tokens=_BLOCK * 6)
    scheduler.update_from_output(
        step, create_model_runner_output(reqs=[], finished_recving={loaded.request_id})
    )

    # The loaded request will compute its last block next step.
    assert scheduler.should_drain_before_schedule()

    loaded.num_computed_tokens = 0
    # Were it to recompute the whole prompt (96 tokens), the step is full.
    assert not scheduler.should_drain_before_schedule()
    assert loading.status == RequestStatus.WAITING_FOR_REMOTE_KVS
