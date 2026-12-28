# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
from unittest.mock import patch

import pytest

from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput
from vllm.v1.request import RequestStatus

from .utils import create_request, create_scheduler, create_vllm_config

pytestmark = pytest.mark.cpu_test

SCHED = "vllm.v1.core.sched.scheduler"


def _loaded_waiting_request(num_preemptions: int):
    """A remote-prefill request whose async load has finished."""
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)
    block_size = vllm_config.cache_config.block_size
    request = create_request(
        request_id=1,
        block_size=block_size,
        num_tokens=int(block_size * 2.5),
        do_remote_prefill=True,
    )
    # The NIXL metadata takes remote block ids per KV cache group.
    params = request.kv_transfer_params
    params["remote_block_ids"] = [list(params["remote_block_ids"])]
    request.num_preemptions = num_preemptions
    free_before = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    output = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    output.kv_connector_output = KVConnectorOutput(
        finished_recving={request.request_id}
    )
    scheduler.update_from_output(scheduler_output, output)
    assert request.request_id in scheduler.finished_recving_kv_req_ids
    return scheduler, request, free_before


@pytest.mark.parametrize("num_preemptions", [0, 1])
def test_stalled_loaded_request_is_freed(num_preemptions):
    scheduler, request, free_before = _loaded_waiting_request(num_preemptions)
    block_pool = scheduler.kv_cache_manager.block_pool
    assert block_pool.get_num_free_blocks() < free_before

    with patch(f"{SCHED}._STALL_EVICT_S", 1.0), patch(f"{SCHED}.time") as clock:
        clock.monotonic.return_value = 100.0
        assert scheduler._maybe_evict_stalled_loaded_request() is None
        clock.monotonic.return_value = 100.5
        assert scheduler._maybe_evict_stalled_loaded_request() is None
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        clock.monotonic.return_value = 101.5
        reported = scheduler._maybe_evict_stalled_loaded_request()

    assert block_pool.get_num_free_blocks() == free_before
    assert request.num_computed_tokens == 0
    assert request.num_preemptions == num_preemptions
    assert request.request_id not in scheduler.finished_recving_kv_req_ids
    if num_preemptions == 0:
        # Never ran on the workers: rescheduled as a new request.
        assert reported is None
        assert request.status == RequestStatus.WAITING
    else:
        assert reported is request
        assert request.status == RequestStatus.PREEMPTED


def test_no_eviction_without_stall_budget():
    scheduler, request, _ = _loaded_waiting_request(0)
    with patch(f"{SCHED}._STALL_EVICT_S", 0.0):
        assert scheduler._maybe_evict_stalled_loaded_request() is None
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS


def test_evicted_request_reschedules_as_new():
    scheduler, request, _ = _loaded_waiting_request(0)
    with patch(f"{SCHED}._STALL_EVICT_S", 1.0), patch(f"{SCHED}.time") as clock:
        clock.monotonic.return_value = 100.0
        scheduler._maybe_evict_stalled_loaded_request()
        clock.monotonic.return_value = 102.0
        scheduler._maybe_evict_stalled_loaded_request()
    assert request.status == RequestStatus.WAITING
    scheduler_output = scheduler.schedule()
    assert request.request_id not in scheduler_output.scheduled_cached_reqs.req_ids
