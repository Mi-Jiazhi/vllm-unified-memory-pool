# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Backend-publish flag protocol and publish worker (plan §4, §6, §9.4).

Kernel-level coverage of the Phase B-1 machinery without an engine:

- the flag lifecycle: 0 -> release (1) -> spin passes -> reset (0);
- the flag spin's bounded wait writes the LOCAL publish-timeout fault word,
  never the shared IPC control block;
- the publish worker's flag release is stream-ordered behind the map kernel,
  so a flag read of 1 implies the map outputs are complete (P0-1);
- the flag spin bound strictly exceeds the publish kernel's slot-wait bound,
  so a slow producer surfaces as the slot timeout it is, not a local flag
  timeout (plan §4's hard constraint).
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

UKV_FAULT_LOCAL_PUBLISH_TIMEOUT = 18


@pytest.fixture(scope="module")
def ext():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
        unified_kv_mps_worker,
    )

    try:
        module = unified_kv_mps_worker.load_extension()
    except RuntimeError as error:
        pytest.skip(str(error))
    # Absorb the platform's one-shot cross-stream scheduling cold start (a
    # long-running spin kernel holds a concurrent stream's first launch until
    # the spin exits). One bounded spin + side release pair here keeps every
    # test below off that path.
    warm_ptr = module.alloc_publish_flags(1)
    warm_side = torch.cuda.Stream()
    module.spin_publish_flag(warm_ptr, 2_000_000, warm_ptr + 4)
    with torch.cuda.stream(warm_side):
        module.set_publish_flag(warm_ptr)
    torch.cuda.synchronize()
    module.free_publish_flags(warm_ptr)
    return module


def _flags(ext, num_slots=2):
    ptr = ext.alloc_publish_flags(num_slots)
    return ptr, num_slots


def test_flag_spin_passes_after_release(ext):
    ptr, num_slots = _flags(ext)
    try:
        slot0 = ptr
        fault = ext.read_publish_fault(ptr, num_slots)
        assert fault == 0
        # Launch the spin on the main stream and the release on a side
        # stream: same-stream ordering would serialize the release behind
        # the spinning kernel itself. The production topology is likewise
        # spin on the graph stream, release on the publish stream. The bound
        # is generous so a scheduling hiccup cannot flake the test.
        side = torch.cuda.Stream()
        ext.spin_publish_flag(slot0, 100_000_000, ptr + 4 * num_slots)
        with torch.cuda.stream(side):
            ext.set_publish_flag(slot0)
        torch.cuda.synchronize()
        assert ext.read_publish_fault(ptr, num_slots) == 0
        # Reset returns the flag to 0 for the next round.
        ext.reset_publish_flag(slot0)
        torch.cuda.synchronize()
    finally:
        ext.free_publish_flags(ptr)


def test_flag_spin_timeout_raises_local_fault_only(ext):
    """plan §9.4 case 1: a stuck publish must fault locally, not via IPC."""
    ptr, num_slots = _flags(ext)
    try:
        # Nobody ever releases the flag; a tiny bound trips the timeout.
        ext.spin_publish_flag(ptr, 1_000, ptr + 4 * num_slots)
        torch.cuda.synchronize()
        assert (
            ext.read_publish_fault(ptr, num_slots)
            == UKV_FAULT_LOCAL_PUBLISH_TIMEOUT
        )
    finally:
        ext.free_publish_flags(ptr)


def test_flag_reset_between_rounds(ext):
    """Multi-round lifecycle: release -> spin passes -> reset -> repeat.

    Mirrors the production protocol: the spin and reset sit on the graph's
    stream (reset ordered after the spin node), the release arrives from the
    publish stream, and the torch.cuda.synchronize at the round end stands
    in for the consumed-event chain that orders the next step's release
    behind this round's reset (plan §1).
    """
    ptr, num_slots = _flags(ext)
    side = torch.cuda.Stream()
    try:
        for _ in range(3):
            with torch.cuda.stream(side):
                ext.set_publish_flag(ptr)
            ext.spin_publish_flag(ptr, 100_000_000, ptr + 4 * num_slots)
            ext.reset_publish_flag(ptr)
            torch.cuda.synchronize()
            assert ext.read_publish_fault(ptr, num_slots) == 0
    finally:
        ext.free_publish_flags(ptr)


def test_clear_publish_flags_resets_fault_word(ext):
    ptr, num_slots = _flags(ext)
    try:
        ext.spin_publish_flag(ptr, 1_000, ptr + 4 * num_slots)
        torch.cuda.synchronize()
        assert ext.read_publish_fault(ptr, num_slots) != 0
        ext.clear_publish_flags(ptr, num_slots)
        torch.cuda.synchronize()
        assert ext.read_publish_fault(ptr, num_slots) == 0
    finally:
        ext.free_publish_flags(ptr)


def test_publish_worker_releases_flag_after_map(ext):
    """plan §9.4 case 2 (P0-1): the flag must not precede the map outputs.

    Runs a real task through the worker with a slow map and checks the
    outputs are complete once the flag reads 1.
    """
    worker = ext.PublishWorker(torch.cuda.current_device())
    try:
        n_tokens, topk, num_requests = 8, 4, 2
        device = torch.cuda.current_device()
        # Two remote pages per request, all four columns selected.
        topk_i32 = torch.arange(
            n_tokens * topk, dtype=torch.int32, device=device
        ).reshape(n_tokens, topk)
        is_remote = torch.ones((n_tokens, topk), dtype=torch.bool, device=device)
        is_valid = torch.ones((n_tokens,), dtype=torch.bool, device=device)
        token_to_request = (
            torch.arange(n_tokens, dtype=torch.int32, device=device)
            % num_requests
        )
        prefill_ids = torch.tensor([1, 2], dtype=torch.int64, device=device)
        out_indices = torch.full((n_tokens, topk), -7, dtype=torch.int32,
                                 device=device)
        out_counts = torch.full((n_tokens,), -7, dtype=torch.int32, device=device)

        flags_ptr, num_slots = _flags(ext, 1)
        try:
            wait_event = torch.cuda.Event()
            wait_event.record()
            task = ext.PublishTask()
            task.topk_i32 = topk_i32
            task.is_remote = is_remote
            task.is_valid = is_valid
            task.token_to_request = token_to_request
            task.prefill_request_ids = prefill_ids
            task.out_indices = out_indices
            task.out_counts = out_counts
            task.num_requests = num_requests
            task.storage_block_size = 16
            task.fetch_seq = 1
            task.layer_index = 0
            task.staging_slot_base = 0
            task.slot_wait_iters = 0
            # No protocol block: the publish kernel's payload write is
            # skipped, only the plan + map + flag path runs.
            task.control_ptr = 0
            task.request_ptr = 0
            task.flag_slot_ptr = flags_ptr
            task.wait_event = int(wait_event.cuda_event)
            task_id = worker.submit(task)

            # The flag read of 1 must imply complete map outputs (P0-1).
            ext.spin_publish_flag(flags_ptr, 100_000_000, flags_ptr + 4)
            torch.cuda.synchronize()
            assert ext.read_publish_fault(flags_ptr, 1) == 0
            assert (out_indices != -7).all(), (
                "flag released before the map kernel finished writing"
            )
            # Every column selected a remote page: all rows fully mapped.
            assert (out_counts == topk).all()

            offsets, page_ids, total = worker.outputs(task_id)
            assert offsets.shape[0] == num_requests + 1
            # Each request's four columns per token land on two distinct
            # pages (tokens 0..15 page 0, 16..31 page 1), so each request
            # contributes exactly two compact pages.
            assert int(total.item()) == 2 * num_requests
            assert offsets.cpu().tolist() == [0, 2, 4]
        finally:
            ext.free_publish_flags(flags_ptr)
    finally:
        worker.stop()


def test_flag_spin_bound_exceeds_slot_wait_bound():
    """plan §4 hard constraint: flag bound > publish slot-wait bound."""
    from vllm.v1.unified_kv.peer_fetch import _FLAG_SPIN_ITERS, _SLOT_WAIT_ITERS

    assert _FLAG_SPIN_ITERS > _SLOT_WAIT_ITERS
