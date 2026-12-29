# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""A request that leaves the persistent batch must carry its remaps with it.

Unified KV permutes which of a request's *own* persistent blocks backs which
logical page, and the admission worker writes that permutation straight into
the CPU block table (no GIL). ``request.block_ids`` is the only copy that
survives ``remove_request`` -> ``clear_row``, and ``add_row`` refills the row
from it when the request is scheduled again.

The failure mode this pins down is silent: without the snapshot the request
returns pointing at its *pre-remap* mapping, so attention reads another logical
page's KV out of a recycled block. No bounds check fires.
"""

import types

import numpy as np
import pytest
import torch

from vllm.v1.worker.block_table import MultiGroupBlockTable
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

BLOCK_SIZE = 64
NUM_GROUPS = 3
NUM_REQS = 4
MAX_PAGES = 8
REMOTE = -1


def _make_block_table() -> MultiGroupBlockTable:
    return MultiGroupBlockTable(
        max_num_reqs=NUM_REQS,
        max_model_len=BLOCK_SIZE * MAX_PAGES,
        max_num_batched_tokens=256,
        pin_memory=False,
        device=torch.device("cuda"),
        block_sizes=[BLOCK_SIZE] * NUM_GROUPS,
        kernel_block_sizes=[BLOCK_SIZE] * NUM_GROUPS,
        max_num_blocks=[MAX_PAGES] * NUM_GROUPS,
        stacked_group_families=[[0, 1, 2]],
    )


def _fake_runner(block_table, request, req_id, req_index):
    """Duck-typed stand-in exposing only what the snapshot helper touches."""
    return types.SimpleNamespace(
        _unified_kv_worker_lru=object(),
        requests={req_id: request},
        input_batch=types.SimpleNamespace(
            req_id_to_index={req_id: req_index},
            block_table=block_table,
        ),
    )


def _apply_worker_remap(block_table, group_idx, req_index, victim, incoming):
    """What the C++ admission worker does to the CPU row, GIL-free."""
    row = block_table.block_tables[group_idx].block_table.np[req_index]
    freed = int(row[victim])
    row[victim] = REMOTE
    row[incoming] = freed
    return freed


def test_departing_request_keeps_its_remapped_mapping():
    req_id, req_index = "req-0", 1
    block_table = _make_block_table()
    # Distinct blocks per group so a cross-group mix-up would show up.
    block_ids = [[100 * g + i for i in range(MAX_PAGES)] for g in range(NUM_GROUPS)]
    block_table.add_row(block_ids, req_index)

    # Evict page 2 and give its block to page 5, in every group.
    freed = {}
    for g in range(NUM_GROUPS):
        freed[g] = _apply_worker_remap(block_table, g, req_index, victim=2, incoming=5)

    request = types.SimpleNamespace(block_ids=[list(r) for r in block_ids])
    runner = _fake_runner(block_table, request, req_id, req_index)

    # Pre-condition: the Python copy is still the stale pre-remap mapping.
    assert request.block_ids[0][2] != REMOTE

    GPUModelRunner._snapshot_unified_kv_block_ids(runner, req_id)

    for g in range(NUM_GROUPS):
        assert request.block_ids[g][2] == REMOTE, f"group {g} victim not marked remote"
        assert request.block_ids[g][5] == freed[g], f"group {g} incoming block wrong"
        # Untouched pages must survive verbatim.
        for page in (0, 1, 3, 4, 6, 7):
            assert request.block_ids[g][page] == block_ids[g][page]

    # Leave the batch and come back: the refilled row must equal the mapping
    # the worker actually installed, not the scheduler's original one.
    expected = [
        block_table.block_tables[g].block_table.np[req_index, :MAX_PAGES].copy()
        for g in range(NUM_GROUPS)
    ]
    block_table.clear_row(req_index)
    block_table.add_row(request.block_ids, req_index)
    for g in range(NUM_GROUPS):
        got = block_table.block_tables[g].block_table.np[req_index, :MAX_PAGES]
        np.testing.assert_array_equal(got, expected[g], err_msg=f"group {g}")


def test_without_snapshot_the_mapping_is_lost():
    """Negative control: the test above must be able to fail."""
    req_index = 1
    block_table = _make_block_table()
    block_ids = [[100 * g + i for i in range(MAX_PAGES)] for g in range(NUM_GROUPS)]
    block_table.add_row(block_ids, req_index)
    for g in range(NUM_GROUPS):
        _apply_worker_remap(block_table, g, req_index, victim=2, incoming=5)

    # Skip the snapshot, then leave and return.
    stale = [list(r) for r in block_ids]
    block_table.clear_row(req_index)
    block_table.add_row(stale, req_index)

    row = block_table.block_tables[0].block_table.np[req_index]
    assert row[2] != REMOTE, "expected the eviction to be lost without a snapshot"
    assert row[5] == block_ids[0][5], "expected the admission to be lost too"


def test_hybrid_layout_group_is_skipped():
    """A group whose row is kernel-blocked is not readable as logical ids."""
    req_id, req_index = "req-0", 0
    block_table = MultiGroupBlockTable(
        max_num_reqs=NUM_REQS,
        max_model_len=BLOCK_SIZE * MAX_PAGES,
        max_num_batched_tokens=256,
        pin_memory=False,
        device=torch.device("cuda"),
        block_sizes=[BLOCK_SIZE],
        kernel_block_sizes=[BLOCK_SIZE // 2],
        max_num_blocks=[MAX_PAGES],
    )
    assert block_table.block_tables[0].blocks_per_kv_block == 2
    logical = [[10, 11, 12]]
    block_table.add_row(logical, req_index)

    request = types.SimpleNamespace(block_ids=[list(logical[0])])
    runner = _fake_runner(block_table, request, req_id, req_index)
    GPUModelRunner._snapshot_unified_kv_block_ids(runner, req_id)

    # Left alone: rewriting it from kernel-block ids would corrupt the row.
    assert request.block_ids[0] == logical[0]
