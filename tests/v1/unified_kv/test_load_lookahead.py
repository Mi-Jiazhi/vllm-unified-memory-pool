# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""UNIFIED_KV_LOAD_LOOKAHEAD_STEPS: once a step's token budget is spent, the
producer keeps admitting async store loads while the work known for the next
steps falls short of filling them, so loads start before the GPU runs dry."""

from collections.abc import Callable
from unittest.mock import Mock

import pytest

from tests.v1.kv_connector.unit.utils import (
    create_request,
    create_scheduler,
    create_vllm_config,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus
from vllm.v1.unified_kv.config import get_unified_kv_config, load_lookahead_steps

pytestmark = pytest.mark.cpu_test

_BASE_ENV = {"UNIFIED_KV_CONSERVE_POOL": "0"}
_BUDGET = 64
_BLOCK = 16
_PROMPT = 160


@pytest.mark.parametrize(
    "role,steps,expected",
    [("producer", None, 0), ("producer", "2", 2), ("consumer", "2", 0), (None, "2", 0)],
)
def test_lookahead_steps_apply_to_producer_only(role, steps, expected):
    env = dict(_BASE_ENV)
    if role is not None:
        env["UNIFIED_KV_ROLE"] = role
    if steps is not None:
        env["UNIFIED_KV_LOAD_LOOKAHEAD_STEPS"] = steps
    assert load_lookahead_steps(get_unified_kv_config(env)) == expected


def test_lookahead_watermark_default_and_override():
    assert get_unified_kv_config(_BASE_ENV).load_lookahead_min_free_blocks == 4096
    env = {**_BASE_ENV, "UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS": "0"}
    assert get_unified_kv_config(env).load_lookahead_min_free_blocks == 0
    for name in (
        "UNIFIED_KV_LOAD_LOOKAHEAD_STEPS",
        "UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS",
    ):
        with pytest.raises(ValueError):
            get_unified_kv_config({**_BASE_ENV, name: "-1"})


@pytest.fixture
def lookahead_env(monkeypatch):
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
    monkeypatch.setenv("UNIFIED_KV_ROLE", "producer")
    monkeypatch.setenv("UNIFIED_KV_LOAD_LOOKAHEAD_STEPS", "2")
    monkeypatch.setenv("UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS", "0")


def _matched_tokens(table: dict[str, int]) -> Callable[[Request, int], tuple]:
    def get_num_new_matched_tokens(request: Request, _: int) -> tuple[int, bool]:
        matched = table.get(request.request_id, 0)
        return matched, matched > 0

    return get_num_new_matched_tokens


def _make_scheduler() -> tuple[Scheduler, dict[str, int]]:
    vllm_config = create_vllm_config(
        max_num_batched_tokens=_BUDGET, block_size=_BLOCK, kv_role="kv_producer"
    )
    scheduler = create_scheduler(vllm_config)
    matched: dict[str, int] = {}
    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.side_effect = _matched_tokens(
        matched
    )
    scheduler.connector.take_events.return_value = ()
    scheduler.connector.request_finished.return_value = (False, None)
    return scheduler, matched


def _prompt(scheduler: Scheduler, num_tokens: int) -> Request:
    request = create_request(
        num_tokens=num_tokens, block_size=_BLOCK, do_remote_decode=True
    )
    scheduler.add_request(request)
    return request


def _load(scheduler: Scheduler, matched: dict, remaining: int) -> Request:
    """A request whose prefix but ``remaining`` tokens is in the store."""
    request = _prompt(scheduler, _PROMPT)
    matched[request.request_id] = _PROMPT - remaining
    return request


def test_spent_budget_admits_no_load_when_off(monkeypatch, lookahead_env):
    monkeypatch.setenv("UNIFIED_KV_LOAD_LOOKAHEAD_STEPS", "0")
    scheduler, matched = _make_scheduler()
    prefill = _prompt(scheduler, 150)
    load = _load(scheduler, matched, remaining=32)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {prefill.request_id: _BUDGET}
    assert load.status == RequestStatus.WAITING
    seen = [
        c.args[0] for c in scheduler.connector.get_num_new_matched_tokens.call_args_list
    ]
    assert load not in seen


def test_spent_budget_admits_a_load_when_the_next_steps_fall_short(lookahead_env):
    scheduler, matched = _make_scheduler()
    # 150 - 64 = 86 tokens left, short of two full steps (128).
    prefill = _prompt(scheduler, 150)
    load = _load(scheduler, matched, remaining=32)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {prefill.request_id: _BUDGET}
    assert load.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert load.num_computed_tokens == _PROMPT - 32
    (admitted, _, num_external), _ = (
        scheduler.connector.update_state_after_alloc.call_args
    )
    assert (admitted, num_external) == (load, _PROMPT - 32)


def test_admits_the_fewest_loads_that_fill_the_next_steps(lookahead_env):
    scheduler, matched = _make_scheduler()
    _prompt(scheduler, 150)
    loads = [_load(scheduler, matched, remaining=32) for _ in range(3)]

    scheduler.schedule()

    # 128 - 86 = 42 tokens short: two 32-token loads cover it.
    assert [r.status for r in loads] == [
        RequestStatus.WAITING_FOR_REMOTE_KVS,
        RequestStatus.WAITING_FOR_REMOTE_KVS,
        RequestStatus.WAITING,
    ]


def test_no_load_when_running_work_fills_the_next_steps(lookahead_env):
    scheduler, matched = _make_scheduler()
    _prompt(scheduler, 200)
    load = _load(scheduler, matched, remaining=32)

    scheduler.schedule()

    assert load.status == RequestStatus.WAITING
    seen = [
        c.args[0] for c in scheduler.connector.get_num_new_matched_tokens.call_args_list
    ]
    assert load not in seen


def test_loads_in_flight_count_as_known_work(lookahead_env):
    scheduler, matched = _make_scheduler()
    in_flight = _load(scheduler, matched, remaining=48)
    scheduler.schedule()
    assert in_flight.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    _prompt(scheduler, 150)
    load = _load(scheduler, matched, remaining=32)
    scheduler.schedule()

    # 86 left of the prompt + 48 of the load in flight cover 128.
    assert load.status == RequestStatus.WAITING


def test_new_prompt_to_compute_keeps_its_place_ahead_of_loads(lookahead_env):
    scheduler, matched = _make_scheduler()
    _prompt(scheduler, 150)
    no_hit = _prompt(scheduler, 40)
    load = _load(scheduler, matched, remaining=32)

    scheduler.schedule()

    assert no_hit.status == RequestStatus.WAITING
    assert load.status == RequestStatus.WAITING


def test_past_compute_admits_loads_behind_a_new_prompt(monkeypatch, lookahead_env):
    monkeypatch.setenv("UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE", "1")
    scheduler, matched = _make_scheduler()
    _prompt(scheduler, 150)
    no_hit = _prompt(scheduler, 40)
    load = _load(scheduler, matched, remaining=32)

    scheduler.schedule()

    assert no_hit.status == RequestStatus.WAITING
    assert load.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    # The new prompt keeps its place at the front.
    assert scheduler.skipped_waiting.peek_request() is no_hit


def test_past_compute_needs_lookahead(monkeypatch, lookahead_env):
    monkeypatch.setenv("UNIFIED_KV_LOAD_LOOKAHEAD_PAST_COMPUTE", "1")
    monkeypatch.setenv("UNIFIED_KV_LOAD_LOOKAHEAD_STEPS", "0")
    scheduler, _ = _make_scheduler()
    assert not scheduler._load_lookahead_past_compute


def test_loaded_request_waiting_for_budget_does_not_block_loads(lookahead_env):
    scheduler, matched = _make_scheduler()
    _prompt(scheduler, 150)
    loaded = _prompt(scheduler, _PROMPT)
    loaded.num_computed_tokens = _PROMPT - 16
    load = _load(scheduler, matched, remaining=32)

    output = scheduler.schedule()

    # 86 + 16 known, 26 short.
    assert loaded.request_id not in output.num_scheduled_tokens
    assert loaded.status == RequestStatus.WAITING
    assert load.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    # The loaded request keeps its place at the front.
    assert scheduler.skipped_waiting.peek_request() is loaded


def test_load_must_leave_the_free_block_watermark(monkeypatch, lookahead_env):
    monkeypatch.setenv("UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS", "10000")
    scheduler, matched = _make_scheduler()
    prefill = _prompt(scheduler, 150)
    load = _load(scheduler, matched, remaining=32)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {prefill.request_id: _BUDGET}
    assert load.status == RequestStatus.WAITING


def test_no_lookahead_on_consumer(monkeypatch, lookahead_env):
    monkeypatch.setenv("UNIFIED_KV_ROLE", "consumer")
    scheduler, matched = _make_scheduler()
    _prompt(scheduler, 150)
    load = _load(scheduler, matched, remaining=32)

    scheduler.schedule()

    assert load.status == RequestStatus.WAITING


def test_budget_left_admits_loads_as_before(lookahead_env):
    scheduler, matched = _make_scheduler()
    prefill = _prompt(scheduler, 40)
    loads = [_load(scheduler, matched, remaining=32) for _ in range(3)]

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {prefill.request_id: 40}
    assert all(r.status == RequestStatus.WAITING_FOR_REMOTE_KVS for r in loads)
