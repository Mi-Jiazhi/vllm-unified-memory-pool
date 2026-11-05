# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V1 model runner PP sampled-token handling without GPUs or process groups."""

from collections import deque
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.worker.pp_token_ring import PPSampledTokens, PPTokenRing, live_ring_rows

pytestmark = pytest.mark.skip_global_cleanup


def _ring(pp_size: int) -> PPTokenRing:
    ring = PPTokenRing.__new__(PPTokenRing)
    ring.pp_size = pp_size
    ring.step = 0
    ring._entries = deque([None] * pp_size)
    return ring


def _entry(req_ids: list[str]) -> PPSampledTokens:
    return PPSampledTokens(
        token_ids=torch.arange(len(req_ids), dtype=torch.int32).unsqueeze(1),
        req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
    )


@pytest.mark.parametrize("pp_size", [2, 3])
def test_ring_returns_entry_from_pp_size_steps_ago(pp_size: int):
    ring = _ring(pp_size)
    pushed = {}
    for step in range(1, 10):
        entry = ring.advance()
        assert ring.step == step
        expected = pushed.get(step - pp_size)
        assert entry is expected
        # Every third step samples nothing a later step reads.
        if step % 3:
            pushed[step] = _entry([f"r{step}"])
            ring.put(pushed[step])


def test_live_rows_drop_superseded_finished_and_resumed():
    entry = _entry(["decode", "rescheduled", "finished", "resumed"])
    last_scheduled_step = {"decode": 5, "rescheduled": 6, "resumed": 5}
    rows = live_ring_rows(entry, last_scheduled_step, 5, exclude={"resumed"})
    assert rows == {"decode": 0}


def test_install_feeds_only_rows_last_scheduled_at_ring_step():
    runner = GPUModelRunner.__new__(GPUModelRunner)
    ring = _ring(2)
    runner._pp_token_ring = ring
    runner._pp_last_scheduled_step = {"a": 1, "b": 1, "c": 2}
    runner.input_batch = SimpleNamespace(
        prev_sampled_token_ids=None,
        prev_req_id_to_index=None,
        sampled_token_ids_cpu=None,
        async_copy_ready_event=None,
    )
    for _ in range(3):
        ring.advance()
    entry = _entry(["a", "b", "c"])
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"a": 1, "b": 1, "d": 16},
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids={"b"}),
    )

    runner._install_pp_ring_entry(entry, scheduler_output)

    assert runner.input_batch.prev_req_id_to_index == {"a": 0}
    assert runner.input_batch.prev_sampled_token_ids is entry.token_ids
    assert runner._pp_last_scheduled_step == {"a": 3, "b": 3, "c": 2, "d": 3}

    ring.advance()
    runner._install_pp_ring_entry(None, scheduler_output)
    assert runner.input_batch.prev_sampled_token_ids is None
    assert runner.input_batch.prev_req_id_to_index is None
