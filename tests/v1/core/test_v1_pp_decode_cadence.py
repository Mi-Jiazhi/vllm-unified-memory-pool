# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler side of the V1 model runner's PP decode cadence."""

import time
from collections import deque

import pytest

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test

PP_SIZE = 2


def _cadence_scheduler(balance=False, **kwargs):
    scheduler = create_scheduler(
        async_scheduling=True,
        pipeline_parallel_size=PP_SIZE,
        use_v2_model_runner=False,
        **kwargs,
    )
    scheduler.use_v1_pp_decode_cadence = True
    scheduler.balance_pp_decode_phases = balance
    return scheduler


def _output(scheduler_output: SchedulerOutput, token_id: int = 7) -> ModelRunnerOutput:
    req_ids = list(scheduler_output.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
        sampled_token_ids=[[token_id] for _ in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _run(scheduler, arrivals: dict[int, list]) -> list[SchedulerOutput]:
    """Drive the scheduler like EngineCore with pp_size + 1 batches in flight,
    adding ``arrivals[k]`` before the k-th schedule call."""
    in_flight: deque[SchedulerOutput] = deque()
    steps: list[SchedulerOutput] = []
    while True:
        for request in arrivals.pop(len(steps), []):
            scheduler.add_request(request)
        if scheduler.has_requests() or arrivals:
            in_flight.append(scheduler.schedule())
            steps.append(in_flight[-1])
            if len(in_flight) < PP_SIZE + 1:
                continue
        if not in_flight:
            return steps
        done = in_flight.popleft()
        scheduler.update_from_output(done, _output(done))


def test_decodes_alternate_without_resending_token_ids():
    scheduler = _cadence_scheduler()
    req0, req1 = create_requests(num_requests=2, max_tokens=6)
    steps = _run(scheduler, {0: [req0], 1: [req1]})

    scheduled = [set(step.num_scheduled_tokens) for step in steps]
    # Staggered arrivals form two microbatches that alternate every step.
    assert scheduled[:6] == [{req0.request_id}, {req1.request_id}] * 3
    for prev, cur in zip(scheduled, scheduled[1:]):
        assert not prev & cur
    # A request back after exactly pp_size steps reads its token from the
    # worker's ring; nothing is resent.
    for step in steps:
        assert not step.scheduled_cached_reqs.all_token_ids
    assert req0.num_output_tokens == req1.num_output_tokens == 6
    assert req0.status == req1.status == RequestStatus.FINISHED_LENGTH_CAPPED


def test_longer_gap_resends_token_ids():
    scheduler = _cadence_scheduler()
    (req,) = create_requests(num_requests=1, max_tokens=8)
    scheduler.add_request(req)
    in_flight = deque([scheduler.schedule()])
    # Hold the request back one step longer than the cadence.
    req.next_decode_eligible_step = scheduler.current_step + PP_SIZE + 1
    for _ in range(PP_SIZE):
        in_flight.append(scheduler.schedule())
        assert not in_flight[-1].num_scheduled_tokens
        done = in_flight.popleft()
        scheduler.update_from_output(done, _output(done))

    step = scheduler.schedule()
    assert req.request_id in step.num_scheduled_tokens
    # Its token from pp_size + 1 steps ago is no longer in the ring, but the
    # scheduler has it by now and resends it.
    all_token_ids = step.scheduled_cached_reqs.all_token_ids[req.request_id]
    assert all_token_ids == list(req.all_token_ids)
    assert all_token_ids[-1] == 7
    assert req.num_output_placeholders == 1


def test_resume_waits_for_in_flight_decode():
    scheduler = _cadence_scheduler()
    (req,) = create_requests(num_requests=1, max_tokens=8)
    scheduler.add_request(req)
    first = scheduler.schedule()
    assert req.num_output_placeholders == 1

    scheduler.running.remove(req)
    scheduler._preempt_request(req, time.monotonic())
    second = scheduler.schedule()
    assert req.request_id not in second.num_scheduled_tokens
    assert req.status == RequestStatus.PREEMPTED

    scheduler.update_from_output(first, _output(first, token_id=42))
    scheduler.update_from_output(second, _output(second))
    assert req.num_output_placeholders == 0

    third = scheduler.schedule()
    cached = third.scheduled_cached_reqs
    assert req.request_id in cached.resumed_req_ids
    assert cached.all_token_ids[req.request_id][-1] == 42


@pytest.mark.parametrize("num_requests", [4, 5])
def test_phase_balance_splits_a_burst(num_requests):
    scheduler = _cadence_scheduler(balance=True)
    requests = create_requests(num_requests=num_requests, max_tokens=12)
    steps = _run(scheduler, {0: requests})

    sizes = [len(step.num_scheduled_tokens) for step in steps]
    # The burst lands in one phase; its next turn moves half of it over.
    assert sizes[0] == num_requests
    assert sizes[1] == 0
    big, small = -(-num_requests // 2), num_requests // 2
    assert sizes[2:4] == [big, small]
    scheduled = [set(step.num_scheduled_tokens) for step in steps]
    for prev, cur in zip(scheduled, scheduled[1:]):
        assert not prev & cur
    # Only the moved requests miss the token ring, once.
    resent = [set(step.scheduled_cached_reqs.all_token_ids) for step in steps]
    assert resent[3] == scheduled[3]
    assert not any(resent[:3]) and not any(resent[4:])
    for request in requests:
        assert request.num_output_tokens == 12
        assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED


def test_phase_balance_keeps_requests_about_to_finish():
    scheduler = _cadence_scheduler(balance=True)
    requests = create_requests(num_requests=4, max_tokens=4)
    steps = _run(scheduler, {0: requests})
    # Two decodes left after the first turn: not worth a move.
    assert [len(step.num_scheduled_tokens) for step in steps[:4]] == [4, 0, 4, 0]
    assert not any(step.scheduled_cached_reqs.all_token_ids for step in steps)


def test_phase_balance_off_keeps_the_burst_together():
    scheduler = _cadence_scheduler(balance=False)
    requests = create_requests(num_requests=4, max_tokens=12)
    steps = _run(scheduler, {0: requests})
    assert [len(step.num_scheduled_tokens) for step in steps[:4]] == [4, 0, 4, 0]


def test_disabled_keeps_v1_schedule():
    scheduler = create_scheduler(
        async_scheduling=True,
        pipeline_parallel_size=PP_SIZE,
        use_v2_model_runner=False,
    )
    assert not scheduler.use_v1_pp_decode_cadence
    (req,) = create_requests(num_requests=1, max_tokens=4)
    scheduler.add_request(req)
    first = scheduler.schedule()
    second = scheduler.schedule()
    assert req.request_id in first.num_scheduled_tokens
    assert req.request_id in second.num_scheduled_tokens
