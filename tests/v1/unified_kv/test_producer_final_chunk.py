# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""A Unified KV producer never leaves a handoff request a final prefill chunk
the sparse indexer batches as a decode row (at most `reorder_batch_threshold`
tokens): such a row records no warm top-k, which the handoff and C4A
permutation need."""

from unittest.mock import Mock

import pytest

from tests.v1.kv_connector.unit.utils import (
    create_request,
    create_scheduler,
    create_vllm_config,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test

_BUDGET = 64
_BLOCK = 16
# MTP with two drafts: decode rows are 1 + 2 tokens long.
_MTP2_MIN_FINAL = 4


@pytest.fixture
def producer_env(monkeypatch):
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
    monkeypatch.setenv("UNIFIED_KV_ROLE", "producer")
    monkeypatch.setenv("UNIFIED_KV_WARM_POLICY", "score_topk")


def _make_scheduler(
    async_scheduling: bool = False, min_final: int | None = None
) -> Scheduler:
    vllm_config = create_vllm_config(
        max_num_batched_tokens=_BUDGET, block_size=_BLOCK, kv_role="kv_producer"
    )
    vllm_config.scheduler_config.async_scheduling = async_scheduling
    scheduler = create_scheduler(vllm_config)
    if min_final is not None:
        scheduler._min_producer_final_chunk = min_final
    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.return_value = (0, False)
    scheduler.connector.take_events.return_value = ()
    return scheduler


def _add(scheduler: Scheduler, num_tokens: int, handoff: bool = True) -> Request:
    request = create_request(
        num_tokens=num_tokens, block_size=_BLOCK, do_remote_decode=handoff
    )
    scheduler.add_request(request)
    return request


def _chunks(scheduler: Scheduler, request: Request, steps: int) -> list[int]:
    return [
        scheduler.schedule().num_scheduled_tokens.get(request.request_id, 0)
        for _ in range(steps)
    ]


def test_threshold_without_drafts(producer_env):
    assert _make_scheduler()._min_producer_final_chunk == 2


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_running_chunk_leaves_two_tokens(producer_env, async_scheduling):
    scheduler = _make_scheduler(async_scheduling)
    request = _add(scheduler, 2 * _BUDGET + 1)

    assert _chunks(scheduler, request, 3) == [_BUDGET, _BUDGET - 1, 2]


@pytest.mark.parametrize("rest", [1, 2, 3])
def test_running_chunk_leaves_a_prefill_row_under_mtp(producer_env, rest):
    scheduler = _make_scheduler(min_final=_MTP2_MIN_FINAL)
    request = _add(scheduler, 2 * _BUDGET + rest)

    assert _chunks(scheduler, request, 3) == [
        _BUDGET,
        _BUDGET + rest - _MTP2_MIN_FINAL,
        _MTP2_MIN_FINAL,
    ]


def test_four_token_rest_is_kept_under_mtp(producer_env):
    scheduler = _make_scheduler(min_final=_MTP2_MIN_FINAL)
    request = _add(scheduler, 2 * _BUDGET + _MTP2_MIN_FINAL)

    assert _chunks(scheduler, request, 3) == [_BUDGET, _BUDGET, _MTP2_MIN_FINAL]


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_new_request_chunk_leaves_two_tokens(producer_env, async_scheduling):
    scheduler = _make_scheduler(async_scheduling)
    first = _add(scheduler, 40)
    second = _add(scheduler, 25)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {
        first.request_id: 40,
        second.request_id: 23,
    }
    assert _chunks(scheduler, second, 1) == [2]


def test_new_request_chunk_leaves_a_prefill_row_under_mtp(producer_env):
    scheduler = _make_scheduler(min_final=_MTP2_MIN_FINAL)
    first = _add(scheduler, 40)
    second = _add(scheduler, 26)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {
        first.request_id: 40,
        second.request_id: 22,
    }
    assert _chunks(scheduler, second, 1) == [_MTP2_MIN_FINAL]


def test_last_budget_tokens_stay_unused(producer_env):
    scheduler = _make_scheduler(min_final=_MTP2_MIN_FINAL)
    first = _add(scheduler, _BUDGET - 2)
    second = _add(scheduler, 4)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {first.request_id: _BUDGET - 2}
    assert scheduler.waiting.peek_request() is second
    assert _chunks(scheduler, second, 1) == [4]


def test_request_without_handoff_keeps_its_chunks(producer_env):
    scheduler = _make_scheduler(min_final=_MTP2_MIN_FINAL)
    request = _add(scheduler, 2 * _BUDGET + 1, handoff=False)

    assert _chunks(scheduler, request, 3) == [_BUDGET, _BUDGET, 1]


@pytest.mark.parametrize(
    "name,value", [("UNIFIED_KV_WARM_POLICY", "all"), ("UNIFIED_KV", "0")]
)
def test_off_without_partial_warm_sets(producer_env, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    scheduler = _make_scheduler()
    request = _add(scheduler, 2 * _BUDGET + 1)

    assert _chunks(scheduler, request, 3) == [_BUDGET, _BUDGET, 1]
