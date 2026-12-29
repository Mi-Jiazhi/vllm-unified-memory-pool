# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V1 model runner PP sampled-token handling without GPUs or process groups."""

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.spec_decode.utils import update_num_computed_tokens_for_batch_change
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.worker.pp_token_ring import (
    PPSampledTokens,
    PPSpecState,
    PPTokenRing,
    live_ring_rows,
)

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


def _spec_state(num_reqs: int, k: int) -> PPSpecState:
    return PPSpecState(
        valid_counts=torch.full((num_reqs,), 2, dtype=torch.int32),
        draft_token_ids=torch.arange(num_reqs * k, dtype=torch.int32).view(-1, k),
        num_computed_tokens=torch.arange(num_reqs, dtype=torch.int32) + 100,
        valid_counts_cpu=torch.full((num_reqs,), 2, dtype=torch.int32),
        valid_counts_cpu_ready=SimpleNamespace(synchronize=lambda: None),
        draft_probs=torch.zeros(num_reqs, k, 4),
        draft_prob_req_ids=[f"r{i}" for i in range(num_reqs)],
    )


def _runner(ring: PPTokenRing, num_spec_tokens: int = 0) -> GPUModelRunner:
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner._pp_token_ring = ring
    runner.num_spec_tokens = num_spec_tokens
    runner.prev_num_spec_tokens = num_spec_tokens
    runner._pp_spec_state = None
    runner._draft_token_req_ids = None
    runner.input_batch = SimpleNamespace(
        prev_sampled_token_ids=None,
        prev_req_id_to_index=None,
        sampled_token_ids_cpu=None,
        async_copy_ready_event=None,
    )
    return runner


def _scheduler_output(scheduled, resumed=(), finished=()):
    return SimpleNamespace(
        num_scheduled_tokens=scheduled,
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set(resumed)),
        finished_req_ids=set(finished),
    )


def _install(runner, entry, scheduler_output):
    runner._pp_ring_rows = runner._live_pp_ring_rows(entry, scheduler_output)
    runner._install_pp_ring_entry(entry, scheduler_output)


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
    ring = _ring(2)
    runner = _runner(ring)
    runner._pp_last_scheduled_step = {"a": 1, "b": 1, "c": 2}
    for _ in range(3):
        ring.advance()
    entry = _entry(["a", "b", "c"])
    scheduler_output = _scheduler_output({"a": 1, "b": 1, "d": 16}, resumed={"b"})

    _install(runner, entry, scheduler_output)

    assert runner.input_batch.prev_req_id_to_index == {"a": 0}
    assert runner.input_batch.prev_sampled_token_ids is entry.token_ids
    assert runner._pp_last_scheduled_step == {"a": 3, "b": 3, "c": 2, "d": 3}

    ring.advance()
    _install(runner, None, scheduler_output)
    assert runner.input_batch.prev_sampled_token_ids is None
    assert runner.input_batch.prev_req_id_to_index is None


def test_live_rows_found_before_state_update_skip_finished():
    # _update_states drops finished requests from the last-scheduled map after
    # the rows are taken, so the rows must exclude them explicitly.
    ring = _ring(2)
    runner = _runner(ring)
    runner._pp_last_scheduled_step = {"a": 1, "done": 1}
    for _ in range(3):
        ring.advance()
    scheduler_output = _scheduler_output({"a": 3}, finished={"done"})
    rows = runner._live_pp_ring_rows(_entry(["a", "done"]), scheduler_output)
    assert rows == {"a": 0}


def test_install_restores_spec_state_of_pp_size_steps_ago():
    ring = _ring(2)
    runner = _runner(ring, num_spec_tokens=2)
    runner._pp_last_scheduled_step = {"a": 1, "b": 1}
    # The stage's own last step left other drafts behind.
    runner._draft_token_ids = torch.full((5, 2), -7, dtype=torch.int32)
    runner.valid_sampled_token_count_gpu = torch.ones(5, dtype=torch.int32)
    for _ in range(3):
        ring.advance()
    entry = _entry(["a", "b"])
    entry.spec = _spec_state(2, 2)

    _install(runner, entry, _scheduler_output({"a": 3, "b": 3}))

    assert runner._pp_spec_state is entry.spec
    assert runner.valid_sampled_token_count_gpu is entry.spec.valid_counts
    assert runner._draft_token_ids is entry.spec.draft_token_ids
    assert runner.prev_num_spec_tokens == 2
    assert runner._draft_probs is entry.spec.draft_probs
    assert runner._draft_prob_req_ids == ["r0", "r1"]
    assert runner._get_valid_sampled_token_count() == [2, 2]

    ring.advance()
    _install(runner, None, _scheduler_output({"c": 16}))
    assert runner._pp_spec_state is None
    assert runner.valid_sampled_token_count_gpu is None
    assert runner._draft_token_ids is None
    assert runner._draft_probs is None


def test_install_reads_host_drafts_of_pp_size_steps_ago():
    ring = _ring(2)
    runner = _runner(ring, num_spec_tokens=2)
    runner._pp_last_scheduled_step = {"a": 1, "b": 1}
    # The stage's own last step (the other phase) copied its drafts to host.
    runner._draft_token_ids = torch.full((3, 2), -7, dtype=torch.int32)
    runner._draft_token_req_ids = ["x", "y", "z"]
    runner.draft_token_ids_cpu = torch.full((8, 2), -7, dtype=torch.int64)
    runner.draft_token_ids_event = SimpleNamespace(synchronize=lambda: None)
    for _ in range(3):
        ring.advance()
    entry = _entry(["a", "b"])
    entry.spec = _spec_state(2, 2)
    entry.spec.draft_token_ids_cpu = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    entry.spec.draft_token_ids_cpu_ready = SimpleNamespace(synchronize=lambda: None)
    entry.spec.draft_token_req_ids = ["a", "b"]

    _install(runner, entry, _scheduler_output({"a": 3, "b": 3}))
    assert runner._get_draft_token_ids_cpu() == ([[1, 2], [3, 4]], ["a", "b"])

    # This step's own drafts replace the installed ones once copied.
    runner._draft_token_ids = torch.full((1, 2), 9, dtype=torch.int32)
    runner._draft_token_req_ids = ["a"]
    assert runner._get_draft_token_ids_cpu() == ([[-7, -7]], ["a"])

    # An entry without host drafts, or none at all, leaves nothing to read.
    ring.advance()
    _install(runner, None, _scheduler_output({"c": 16}))
    assert runner._draft_token_req_ids is None
    assert runner._get_draft_token_ids_cpu() == ([], [])
    entry = _entry(["c"])
    entry.spec = _spec_state(1, 2)
    runner._pp_last_scheduled_step["c"] = ring.step
    ring.advance()
    ring.advance()
    _install(runner, entry, _scheduler_output({"c": 3}))
    assert runner._draft_token_req_ids is None


def test_last_stage_packs_tokens_counts_and_drafts():
    ring = _ring(2)
    sent = []
    ring.broadcast = sent.append
    ring.counts_to_cpu = lambda counts: (counts.clone(), None)
    runner = _runner(ring, num_spec_tokens=2)
    runner.device = torch.device("cpu")
    runner.input_batch = SimpleNamespace(
        num_reqs=2,
        prev_sampled_token_ids=torch.tensor([[11], [22]], dtype=torch.int32),
        prev_req_id_to_index={"a": 0, "b": 1},
        sampled_token_ids_cpu=None,
        async_copy_ready_event=None,
    )
    runner.valid_sampled_token_count_gpu = torch.tensor([3, 1], dtype=torch.int32)
    runner._draft_token_ids = torch.tensor([[5, 6], [7, 8]], dtype=torch.int32)
    runner.num_computed_tokens = torch.tensor([40, 50, 0, 0], dtype=torch.int32)
    runner._draft_probs = None
    runner._draft_prob_req_ids = None
    ring.advance()

    runner._put_pp_spec_ring_entry(torch.zeros(2, 3, dtype=torch.int64))

    assert sent[0].tolist() == [[11, 3, 5, 6], [22, 1, 7, 8]]
    entry = ring._entries[-1]
    assert entry.token_ids.tolist() == [[11], [22]]
    assert entry.req_id_to_index == {"a": 0, "b": 1}
    assert entry.spec.valid_counts.tolist() == [3, 1]
    assert entry.spec.draft_token_ids.tolist() == [[5, 6], [7, 8]]
    assert entry.spec.num_computed_tokens.tolist() == [40, 50]
    # The snapshot must not follow later writes to the persistent buffer.
    runner.num_computed_tokens[0] = 99
    assert entry.spec.num_computed_tokens.tolist() == [40, 50]
    assert entry.spec.draft_token_req_ids is None

    # A step that copied its drafts to host keeps them with the entry.
    ring.drafts_to_cpu = lambda drafts: (drafts.clone(), "ready")
    runner._draft_token_req_ids = ["a", "b"]
    ring.advance()
    runner._put_pp_spec_ring_entry(torch.zeros(2, 3, dtype=torch.int64))
    spec = ring._entries[-1].spec
    assert spec.draft_token_ids_cpu.tolist() == [[5, 6], [7, 8]]
    assert spec.draft_token_ids_cpu_ready == "ready"
    assert spec.draft_token_req_ids is runner._draft_token_req_ids


def test_spec_correction_adds_counts_to_the_step_that_drafted():
    # Row 0 drafted 2 tokens pp_size steps ago at 100 computed tokens and kept
    # 1 draft (2 valid tokens); the persistent buffer meanwhile holds the
    # other phase's values.
    num_computed = torch.tensor([555, 555], dtype=torch.int32)
    num_accepted = torch.ones(2, dtype=torch.int32)
    update_num_computed_tokens_for_batch_change(
        num_computed,
        num_accepted,
        prev_positions=torch.tensor([0, -1]),
        valid_sampled_token_count=torch.tensor([2], dtype=torch.int32),
        prev_num_draft_tokens=torch.tensor([2], dtype=torch.int32),
        cpu_num_computed_tokens=torch.tensor([103, 40], dtype=torch.int32),
        prev_num_computed_tokens=torch.tensor([100], dtype=torch.int32),
    )
    assert num_computed.tolist() == [102, 40]
    assert num_accepted.tolist() == [2, 1]


def test_drafting_rows_keep_the_sampled_token_broadcast():
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner._pp_skip_finishing_broadcast = True
    runner.discard_request_mask = SimpleNamespace(np=np.zeros(2, dtype=bool))
    runner.optimistic_seq_lens_cpu = torch.tensor([10, 12])
    runner.input_batch = SimpleNamespace(
        num_prompt_tokens=np.array([10, 10]), req_ids=["p", "d"]
    )
    params = SimpleNamespace(max_tokens=1)
    runner.requests = {
        "p": SimpleNamespace(sampling_params=params),
        "d": SimpleNamespace(sampling_params=params),
    }
    # Both stop on max_tokens by the optimistic count, but "d" verifies drafts.
    assert not runner._compute_pp_sampled_tokens_unused(2, {"d": [-1, -1]})
    runner.input_batch.req_ids = ["p", "q"]
    runner.requests["q"] = runner.requests["d"]
    assert runner._compute_pp_sampled_tokens_unused(2, {})
