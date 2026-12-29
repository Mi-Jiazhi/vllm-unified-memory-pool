# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CarryWindowManager: window state whose chunk rows come from activations."""

import pytest
import torch

from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import (
    CarryWindowManager,
    SlidingWindowManager,
    get_manager_for_kv_cache_spec,
)
from vllm.v1.kv_cache_interface import SlidingWindowMLASpec

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 4
WINDOW = 8
MAX_BATCHED = 128


def _spec(carry: bool = True) -> SlidingWindowMLASpec:
    return SlidingWindowMLASpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
        sliding_window=WINDOW,
        carry_window_only=carry,
    )


def _manager(enable_caching=False, retention=None, checkpoint=0, scheduler_bs=16):
    pool = BlockPool(
        num_gpu_blocks=4096, enable_caching=enable_caching, hash_block_size=BLOCK_SIZE
    )
    manager = get_manager_for_kv_cache_spec(
        _spec(),
        max_num_batched_tokens=MAX_BATCHED,
        max_model_len=1 << 20,
        block_pool=pool,
        enable_caching=enable_caching,
        kv_cache_group_id=0,
        scheduler_block_size=scheduler_bs,
    )
    assert isinstance(manager, CarryWindowManager)
    manager.configure_carry(retention, checkpoint, MAX_BATCHED)
    return manager, pool


def _step(manager, request_id, computed, end):
    """One allocate_slots round for a chunk computing [computed, end)."""
    pool = manager.block_pool
    manager.remove_skipped_blocks(request_id, computed)
    need = manager.get_num_blocks_to_allocate(request_id, end, [], computed, end)
    free = pool.get_num_free_blocks()
    first = len(manager.req_to_blocks[request_id])
    row = manager.allocate_new_blocks(request_id, end, end)
    assert len(row) == cdiv(end, BLOCK_SIZE) - first
    real = [first + i for i, block in enumerate(row) if not block.is_null]
    assert free - pool.get_num_free_blocks() == need == len(real)
    return real


def _held(manager, request_id):
    return [
        i
        for i, block in enumerate(manager.req_to_blocks[request_id])
        if not block.is_null
    ]


def test_dense_spec_keeps_sliding_window_manager():
    pool = BlockPool(num_gpu_blocks=64, enable_caching=False, hash_block_size=4)
    manager = get_manager_for_kv_cache_spec(
        _spec(carry=False),
        max_num_batched_tokens=MAX_BATCHED,
        max_model_len=1 << 20,
        block_pool=pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=16,
    )
    assert type(manager) is SlidingWindowManager


def test_chunk_takes_only_the_window_tail():
    manager, pool = _manager()
    free = pool.get_num_free_blocks()
    bounds = [0, 100, 200, 237, 238, 239]
    for computed, end in zip(bounds, bounds[1:]):
        real = _step(manager, "r", computed, end)
        tail_first = (end - WINDOW + 1) // BLOCK_SIZE
        first = cdiv(computed, BLOCK_SIZE)
        assert real == list(range(max(first, tail_first), cdiv(end, BLOCK_SIZE)))
        # What the request holds: the previous tail (still in the window of
        # this chunk's first token) and the new tail.
        held = _held(manager, "r")
        assert held[0] >= (computed - WINDOW + 1) // BLOCK_SIZE
        assert len(held) <= 2 * (cdiv(WINDOW - 1, BLOCK_SIZE) + 1)
    manager.free("r")
    assert pool.get_num_free_blocks() == free


def test_previous_tail_freed_behind_nulls():
    manager, _ = _manager()
    _step(manager, "r", 0, 100)
    _step(manager, "r", 100, 200)
    manager.remove_skipped_blocks("r", 200)
    assert _held(manager, "r") == list(
        range((200 - WINDOW + 1) // BLOCK_SIZE, cdiv(200, BLOCK_SIZE))
    )


def test_checkpoint_tails_allocated_and_freed():
    retention = 32
    manager, pool = _manager(enable_caching=True, retention=retention)
    manager.note_num_prompt_tokens("r", 150)
    free = pool.get_num_free_blocks()
    real = _step(manager, "r", 0, 100)
    reach = manager.reachable_block_mask(
        0,
        cdiv(100, BLOCK_SIZE),
        16,
        manager.kv_cache_spec,
        manager.use_eagle,
        retention,
        150,
    )
    assert reach is not None
    assert {i for i, r in enumerate(reach) if r} <= set(real)
    # A tail at every 32-token boundary inside the chunk.
    for boundary in (32, 64, 96):
        assert boundary // BLOCK_SIZE - 1 in real
    _step(manager, "r", 100, 150)
    manager.remove_skipped_blocks("r", 150)
    held = _held(manager, "r")
    assert held[0] >= (150 - WINDOW + 1) // BLOCK_SIZE
    manager.free("r")
    assert pool.get_num_free_blocks() == free


def test_checkpoint_interval_tails_allocated():
    manager, _ = _manager(checkpoint=64)
    real = _step(manager, "r", 0, 128)
    assert 64 // BLOCK_SIZE - 1 in real


def test_connector_loaded_tail_counted():
    manager, pool = _manager()
    loaded, end = 50, 90
    need = manager.get_num_blocks_to_allocate("r", end, [], loaded, end)
    free = pool.get_num_free_blocks()
    manager.add_local_computed_blocks("r", [], 0, loaded)
    manager.allocate_external_computed_blocks("r", 0, loaded)
    manager.allocate_new_blocks("r", end, end)
    assert free - pool.get_num_free_blocks() == need
    manager.remove_skipped_blocks("r", end)
    assert _held(manager, "r") == list(
        range((end - WINDOW + 1) // BLOCK_SIZE, cdiv(end, BLOCK_SIZE))
    )


def test_admission_cap_is_per_chunk_not_per_prompt():
    manager, _ = _manager(enable_caching=True, retention=32)
    manager.note_num_prompt_tokens("r", 100_000)
    need = manager.get_num_blocks_to_allocate(
        "r", 100_000, [], 0, 100_000, apply_admission_cap=True
    )
    dense = _spec(carry=False).max_admission_blocks_per_request(MAX_BATCHED, 1 << 20)
    assert 0 < need < dense
    window_blocks = cdiv(WINDOW - 1, BLOCK_SIZE) + 1
    assert need <= (2 + cdiv(MAX_BATCHED, 32) + 3) * window_blocks


def test_deepseek_v4_swa_geometry():
    """DeepSeek V4 SWA (VLLM_DSV4_SWA_HALO): window 128, 64-token blocks, 8K
    chunks; a chunk keeps at most the three blocks of its window tail."""
    block, window, batched = 64, 128, 8192
    spec = SlidingWindowMLASpec(
        block_size=block,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        sliding_window=window,
        carry_window_only=True,
    )
    pool = BlockPool(num_gpu_blocks=4096, enable_caching=False, hash_block_size=block)
    manager = get_manager_for_kv_cache_spec(
        spec,
        max_num_batched_tokens=batched,
        max_model_len=1 << 20,
        block_pool=pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=256,
    )
    assert isinstance(manager, CarryWindowManager)
    manager.configure_carry(None, 0, batched)
    free = pool.get_num_free_blocks()

    def step(computed, end):
        manager.remove_skipped_blocks("r", computed)
        manager.allocate_new_blocks("r", end, end)
        return _held(manager, "r")

    assert step(0, 300) == [2, 3, 4]
    # The next chunk reads [300 - 127, 300) before its first token.
    assert step(300, 8492) == [2, 3, 4, 130, 131, 132]
    assert step(8492, 16684) == [130, 131, 132, 258, 259, 260]
    manager.remove_skipped_blocks("r", 16684)
    assert _held(manager, "r") == [258, 259, 260]
    manager.free("r")
    assert pool.get_num_free_blocks() == free
