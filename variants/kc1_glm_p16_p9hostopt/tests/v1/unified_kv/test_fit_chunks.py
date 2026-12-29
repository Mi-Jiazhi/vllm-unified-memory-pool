# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UNIFIED_KV_FIT_CHUNKS_TO_KV: a prefill chunk that does not fit the free
blocks is cut to the largest chunk that does."""

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus


def _output(requests):
    return ModelRunnerOutput(
        req_ids=[r.request_id for r in requests],
        req_id_to_index={r.request_id: i for i, r in enumerate(requests)},
        sampled_token_ids=[[] for _ in requests],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


@pytest.mark.parametrize("fit", [False, True])
def test_waiting_prefill_cut_to_free_blocks(fit):
    # 39 free blocks of 16 tokens (60 of 99 held elsewhere); the 1000-token
    # prompt needs 63.
    scheduler = create_scheduler(
        num_blocks=100, block_size=16, max_num_batched_tokens=2048
    )
    scheduler.kv_cache_manager.block_pool.get_new_blocks(60)
    scheduler._fit_chunks_to_kv = fit
    (request,) = create_requests(num_requests=1, num_tokens=1000)
    scheduler.add_request(request)
    output = scheduler.schedule()
    if not fit:
        assert output.total_num_scheduled_tokens == 0
        return
    # Largest multiple of 64 tokens within 39 blocks: 9 * 64 = 576 (36 blocks).
    assert output.num_scheduled_tokens[request.request_id] == 576
    assert request.status == RequestStatus.RUNNING


@pytest.mark.parametrize("fit", [False, True])
def test_running_prefill_cut_instead_of_preempting(fit):
    # 59 free blocks of 16 tokens (40 of 99 held elsewhere); the 1024-token
    # prompt needs 64.
    scheduler = create_scheduler(
        num_blocks=100, block_size=16, max_num_batched_tokens=512
    )
    scheduler.kv_cache_manager.block_pool.get_new_blocks(40)
    scheduler._fit_chunks_to_kv = True
    (request,) = create_requests(num_requests=1, num_tokens=1024)
    scheduler.add_request(request)
    out0 = scheduler.schedule()
    # Only the full-sequence check failed; the 512-token chunk (32 blocks) fits.
    assert out0.num_scheduled_tokens == {request.request_id: 512}
    scheduler.update_from_output(out0, _output([request]))
    scheduler._fit_chunks_to_kv = fit
    out1 = scheduler.schedule()
    if not fit:
        assert request.request_id in out1.preempted_req_ids
        return
    # 27 blocks left: 384 tokens (24 blocks) instead of preempting.
    assert out1.num_scheduled_tokens == {request.request_id: 384}
    assert not out1.preempted_req_ids
    assert request.status == RequestStatus.RUNNING
