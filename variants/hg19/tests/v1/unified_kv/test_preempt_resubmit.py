# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A consumer finishes, rather than requeues, a preempted request that holds a
unified KV handoff (UNIFIED_KV_PREEMPT_RESUBMIT)."""

import time

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.engine import FinishReason
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.unified_kv.config import PREEMPTED_STOP_REASON
from vllm.v1.unified_kv.handoff import (
    build_unified_kv_request_handoff,
    with_unified_kv_request_handoff,
)
from vllm.v1.unified_kv.policy import UnifiedKVLayerPolicy

LAYER = "model.layers.0.self_attn"


def _attach_handoff(request: Request) -> None:
    handoff = build_unified_kv_request_handoff(
        request_id=request.request_id,
        candidates={},
        layer_policies={
            LAYER: UnifiedKVLayerPolicy(
                layer_name=LAYER, enabled=True, transfer_mode="full"
            )
        },
        logical_page_count_by_layer={LAYER: 2},
        storage_page_size_by_layer={LAYER: 16},
    )
    request.kv_transfer_params = with_unified_kv_request_handoff({}, handoff)


def _scheduler(resubmit: bool = True, **kwargs):
    scheduler = create_scheduler(enable_prefix_caching=False, **kwargs)
    scheduler._preempt_resubmit = resubmit
    # The plain scheduler has no partial-residency manager to install into.
    scheduler.kv_cache_manager.apply_unified_kv_handoff = lambda handoff: None
    return scheduler


def _output(requests: list[Request], token_id: int = 0) -> ModelRunnerOutput:
    return ModelRunnerOutput(
        req_ids=[r.request_id for r in requests],
        req_id_to_index={r.request_id: i for i, r in enumerate(requests)},
        sampled_token_ids=[[token_id] for _ in requests],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _preempt_second_request(scheduler, requests):
    """As test_preempt_during_execution: requests[1] is the victim of the third
    schedule() while its own step is still in flight."""
    scheduler.add_request(requests[0])
    output0 = scheduler.schedule()
    scheduler.add_request(requests[1])
    output1 = scheduler.schedule()
    assert len(output1.num_scheduled_tokens) == 1
    scheduler.update_from_output(output0, _output([requests[0]]))
    output2 = scheduler.schedule()
    return output1, output2


@pytest.mark.parametrize("victim_has_handoff", [True, False])
def test_running_preemption(victim_has_handoff):
    scheduler = _scheduler(max_num_batched_tokens=100, block_size=16, num_blocks=11)
    requests = create_requests(num_requests=2, num_tokens=80, block_size=16)
    for request in requests:
        _attach_handoff(request)
    if not victim_has_handoff:
        requests[1].kv_transfer_params = None
    output1, output2 = _preempt_second_request(scheduler, requests)

    assert scheduler.running == [requests[0]]
    assert requests[0].request_id in output2.num_scheduled_tokens
    victim = requests[1]
    if not victim_has_handoff:
        assert victim.status == RequestStatus.PREEMPTED
        assert victim.request_id in output2.preempted_req_ids
        assert victim in scheduler.waiting
        return

    assert victim.status == RequestStatus.FINISHED_ABORTED
    assert victim.stop_reason == PREEMPTED_STOP_REASON
    assert victim.request_id in output2.finished_req_ids
    assert victim.request_id in output2.request_error_ids
    assert victim.request_id not in (output2.preempted_req_ids or set())
    assert victim not in scheduler.waiting and victim not in scheduler.skipped_waiting
    assert victim.request_id not in scheduler.requests

    outputs = scheduler.update_from_output(output2, _output([requests[0]]))
    finished = [o for o in outputs[0].outputs if o.request_id == victim.request_id]
    assert len(finished) == 1
    assert finished[0].finish_reason == FinishReason.ABORT
    assert finished[0].stop_reason == PREEMPTED_STOP_REASON
    assert finished[0].new_token_ids == []

    # The victim's in-flight step lands after it finished: nothing is emitted.
    outputs = scheduler.update_from_output(output1, _output([victim], token_id=42))
    assert not any(
        o.request_id == victim.request_id
        for eco in outputs.values()
        for o in eco.outputs
    )
    assert victim.num_output_tokens == 0


def test_resubmit_disabled_requeues():
    scheduler = _scheduler(
        resubmit=False, max_num_batched_tokens=100, block_size=16, num_blocks=11
    )
    requests = create_requests(num_requests=2, num_tokens=80, block_size=16)
    for request in requests:
        _attach_handoff(request)
    _, output2 = _preempt_second_request(scheduler, requests)
    assert requests[1].status == RequestStatus.PREEMPTED
    assert requests[1].request_id in output2.preempted_req_ids


def test_one_finish_per_allocation_while_blocks_are_deferred():
    """Finishing frees nothing now (deferred frees): stop after one victim."""
    scheduler = _scheduler(max_num_batched_tokens=400, block_size=16, num_blocks=16)
    requests = create_requests(num_requests=3, num_tokens=80, block_size=16)
    for request in requests:
        _attach_handoff(request)
        scheduler.add_request(request)
    output0 = scheduler.schedule()
    assert len(output0.num_scheduled_tokens) == 3
    scheduler.update_from_output(output0, _output(requests))
    scheduler._num_free_blocks_all_pools = lambda: 0
    # Each request needs a new block for its next token; only one fits.
    scheduler.kv_cache_manager.block_pool.get_new_blocks(
        scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    )
    output1 = scheduler.schedule()
    finished = [r for r in requests if r.status == RequestStatus.FINISHED_ABORTED]
    assert finished == [requests[2]]
    assert scheduler.running == requests[:2]
    assert output1.request_error_ids == [requests[2].request_id]
    assert not output1.preempted_req_ids


def test_debug_preempt_every():
    scheduler = _scheduler(max_num_batched_tokens=400, block_size=16, num_blocks=100)
    (request,) = create_requests(num_requests=1, num_tokens=40, max_tokens=64)
    _attach_handoff(request)
    scheduler.add_request(request)
    scheduler._debug_preempt_every = 1
    for _ in range(17):
        assert request.status == RequestStatus.RUNNING or request.num_output_tokens == 0
        output = scheduler.schedule()
        if request.is_finished():
            break
        scheduler.update_from_output(output, _output([request]))
    assert request.status == RequestStatus.FINISHED_ABORTED
    assert request.stop_reason == PREEMPTED_STOP_REASON
    assert request.num_output_tokens == 16
    assert output.request_error_ids == [request.request_id]


def test_stalled_loaded_request_with_handoff_finishes(monkeypatch):
    scheduler = _scheduler(num_blocks=100)
    (request,) = create_requests(num_requests=1, num_tokens=64)
    _attach_handoff(request)
    scheduler.add_request(request)
    request.num_computed_tokens = 32
    scheduler._stalled_since = time.monotonic() - 3600
    request_error_ids: list[str] = []
    assert scheduler._maybe_evict_stalled_loaded_request(request_error_ids) is None
    assert request_error_ids == [request.request_id]
    assert request.status == RequestStatus.FINISHED_ABORTED
    assert request.stop_reason == PREEMPTED_STOP_REASON
    assert request not in scheduler.waiting
