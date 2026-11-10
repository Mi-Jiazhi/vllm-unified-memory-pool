# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A producer handoff request's last prefill chunk stays a prefill row.

The worker takes a chunk of at most 1 + num_speculative_tokens tokens for a
decode row, for which the sparse indexer records no warm top-k; the handoff
and the C4A permutation need that top-k for the last prompt token.
"""

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.outputs import ModelRunnerOutput

LIMIT = 3


@pytest.fixture(autouse=True)
def _no_pool_conservation(monkeypatch):
    # Conservation defaults on and requires UNIFIED_KV=1, which these plain
    # schedulers do not set.
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")


def _output(scheduler_output):
    req_ids = list(scheduler_output.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={r: i for i, r in enumerate(req_ids)},
        sampled_token_ids=[[] for _ in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _scheduler(limit):
    scheduler = create_scheduler(
        num_blocks=200, block_size=16, max_num_batched_tokens=64
    )
    scheduler._max_decode_row_tokens = limit
    return scheduler


def _requests(scheduler, lengths, handoff=True):
    requests = []
    for i, n in enumerate(lengths):
        (request,) = create_requests(
            num_requests=1, num_tokens=n, max_tokens=1, req_ids=[f"r{i}"]
        )
        if handoff:
            request.kv_transfer_params = {"do_remote_decode": True}
        scheduler.add_request(request)
        requests.append(request)
    return requests


def _chunks(scheduler, request_id, steps):
    chunks = []
    for _ in range(steps):
        out = scheduler.schedule()
        chunks.append(out.num_scheduled_tokens.get(request_id, 0))
        scheduler.update_from_output(out, _output(out))
    return chunks


@pytest.mark.parametrize(
    ("limit", "handoff", "expected"),
    [
        (LIMIT, True, [64, 62, 4]),
        (LIMIT, False, [64, 64, 2]),
        (0, True, [64, 64, 2]),
    ],
)
def test_running_request_last_chunk(limit, handoff, expected):
    scheduler = _scheduler(limit)
    _requests(scheduler, [130], handoff=handoff)
    assert _chunks(scheduler, "r0", 3) == expected


def test_waiting_request_on_leftover_budget():
    scheduler = _scheduler(LIMIT)
    _requests(scheduler, [60, 6])
    out = scheduler.schedule()
    # 4 tokens of budget left would leave 2: take 2 so the last chunk has 4.
    assert out.num_scheduled_tokens == {"r0": 60, "r1": 2}
    scheduler.update_from_output(out, _output(out))
    assert scheduler.schedule().num_scheduled_tokens == {"r1": 4}


def test_waiting_request_waits_when_no_valid_chunk_fits():
    scheduler = _scheduler(LIMIT)
    _requests(scheduler, [63, 4])
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"r0": 63}
    assert [r.request_id for r in scheduler.waiting] == ["r1"]
    scheduler.update_from_output(out, _output(out))
    assert scheduler.schedule().num_scheduled_tokens["r1"] == 4


def test_whole_compute_shorter_than_a_prefill_row_is_left_alone():
    scheduler = _scheduler(LIMIT)
    _requests(scheduler, [3])
    assert scheduler.schedule().num_scheduled_tokens == {"r0": 3}


def test_nothing_left_to_schedule_is_not_a_short_chunk(caplog):
    scheduler = _scheduler(LIMIT)
    (request,) = _requests(scheduler, [130])
    request.num_computed_tokens = 130
    assert scheduler._cap_before_short_final_chunk(request, 130, 0) == 0
    assert "computes only its last" not in caplog.text
