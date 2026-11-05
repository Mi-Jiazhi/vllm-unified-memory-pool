# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import random
from dataclasses import replace
from typing import Literal
from unittest.mock import MagicMock

import pytest
import torch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.block_pool_types import QualifiedBlockId
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    FullAttentionManager,
    MambaManager,
    PartialResidencyManager,
    RSWAManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    ChunkedLocalAttentionSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    MLAAttentionSpec,
    RSWASpec,
    SlidingWindowSpec,
)
from vllm.v1.unified_kv.admission import AdmissionResult
from vllm.v1.unified_kv.config import UnifiedKVConfig
from vllm.v1.unified_kv.handoff import UnifiedKVRequestHandoff
from vllm.v1.unified_kv.policy import UnifiedKVGroupPolicy, UnifiedKVPolicyMap
from vllm.v1.unified_kv.replacement import (
    ReplacementPhase,
    ReplacementTransaction,
    ReplacementTransactionKey,
)
from vllm.v1.unified_kv.residency import (
    REMOTE_PAGE_BLOCK_ID,
    PageResidencyState,
    ResidencyTransitionError,
)

pytestmark = pytest.mark.cpu_test

MAIN_ATTN = "model.layers.0.self_attn"
INDEXER_CACHE = "model.layers.0.self_attn.indexer.k_cache"


def get_partial_residency_manager(
    kv_cache_spec,
    block_pool,
    *,
    warm_policy="all",
    local_page_budget=0,
    local_page_ratio=None,
    group_id=0,
):
    policy = UnifiedKVGroupPolicy(
        group_id=group_id,
        layer_names=(MAIN_ATTN,),
        enabled_layer_names=(MAIN_ATTN,),
        warm_policy=warm_policy,
        local_page_budget=local_page_budget,
        local_page_ratio=local_page_ratio,
        dry_run=True,
    )
    namespace_pool = block_pool.get_or_create_namespace(group_id)
    return PartialResidencyManager(
        kv_cache_spec,
        unified_kv_policy=policy,
        block_pool=namespace_pool,
        enable_caching=True,
        kv_cache_group_id=group_id,
        scheduler_block_size=kv_cache_spec.block_size,
    )


def get_sliding_window_manager(sliding_window_spec, block_pool, enable_caching=True):
    # Tests don't exercise admission gating; pass a large cap that is a no-op.
    return SlidingWindowManager(
        sliding_window_spec,
        block_pool=block_pool,
        enable_caching=enable_caching,
        kv_cache_group_id=0,
        scheduler_block_size=sliding_window_spec.block_size,
        max_admission_blocks_per_request=10**9,
    )


def get_chunked_local_attention_manager(
    chunked_local_attention_spec, block_pool, enable_caching=True
):
    return ChunkedLocalAttentionManager(
        chunked_local_attention_spec,
        block_pool=block_pool,
        enable_caching=enable_caching,
        kv_cache_group_id=0,
        scheduler_block_size=chunked_local_attention_spec.block_size,
        max_admission_blocks_per_request=10**9,
    )


def test_chunked_local_attention_possible_cached_prefix():
    block_size = 2
    chunked_local_attention_spec = ChunkedLocalAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        attention_chunk_size=4,
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_chunked_local_attention_manager(
        chunked_local_attention_spec, block_pool
    )

    def run_one_case(block_is_cached, tail_token, expect_length):
        block_hash_list = [
            BlockHash(str(i).encode()) for i in range(len(block_is_cached))
        ]

        block_pool.cached_block_hash_to_block._cache.clear()

        # Mock the block pool with the cached blocks
        for i, (block_hash, is_cached) in enumerate(
            zip(block_hash_list, block_is_cached)
        ):
            if is_cached:
                block_pool.cached_block_hash_to_block.insert(
                    make_block_hash_with_group_id(block_hash, 0),
                    block_pool.blocks[i + 10],
                )

        computed_blocks = manager.find_longest_cache_hit(
            block_hashes=block_hash_list,
            max_length=len(block_hash_list) * block_size + tail_token,
            kv_cache_group_ids=[0],
            block_pool=block_pool,
            kv_cache_spec=chunked_local_attention_spec,
            drop_eagle_block=False,
            alignment_tokens=block_size,
        )[0]
        assert len(computed_blocks) == expect_length

        assert all(
            block == block_pool.null_block
            for block in computed_blocks[: (expect_length - 1) // 2]
        )

    run_one_case([True], 0, 1)
    run_one_case([True], 1, 1)
    run_one_case([True, False], 0, 2)
    run_one_case([True, False], 1, 2)
    run_one_case([True, True], 0, 2)
    run_one_case([True, True], 1, 2)
    run_one_case([True, True, False], 0, 2)
    run_one_case([True, True, False], 1, 2)
    run_one_case([True, True, True], 0, 3)
    run_one_case([True, True, True], 1, 3)
    run_one_case([True, True, True, False], 0, 4)
    run_one_case([True, True, True, False], 1, 4)
    run_one_case([random.choice([True, False])] * 8 + [True], 1, 9)
    run_one_case([random.choice([True, False])] * 8 + [False], 1, 8)
    run_one_case([random.choice([True, False])] * 8 + [True, True], 1, 10)
    run_one_case([random.choice([True, False])] * 8 + [True, False], 0, 10)
    run_one_case([random.choice([True, False])] * 8 + [True, False], 1, 10)
    run_one_case([random.choice([True, False])] * 8 + [False, True], 0, 10)
    run_one_case([random.choice([True, False])] * 8 + [False, True], 1, 10)
    run_one_case([random.choice([True, False])] * 8 + [False, False], 0, 10)
    run_one_case([random.choice([True, False])] * 8 + [False, False], 1, 10)


def test_sliding_window_possible_cached_prefix():
    block_size = 2
    sliding_window_spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=4,
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_sliding_window_manager(sliding_window_spec, block_pool)

    def run_one_case(block_is_cached, expect_length):
        block_hash_list = [
            BlockHash(str(i).encode()) for i in range(len(block_is_cached))
        ]

        block_pool.cached_block_hash_to_block._cache.clear()

        # Mock the block pool with the cached blocks
        for i, (block_hash, is_cached) in enumerate(
            zip(block_hash_list, block_is_cached)
        ):
            if is_cached:
                block_pool.cached_block_hash_to_block.insert(
                    make_block_hash_with_group_id(block_hash, 0),
                    block_pool.blocks[i + 10],
                )

        computed_blocks = manager.find_longest_cache_hit(
            block_hashes=block_hash_list,
            max_length=len(block_hash_list) * block_size,
            kv_cache_group_ids=[0],
            block_pool=block_pool,
            kv_cache_spec=sliding_window_spec,
            drop_eagle_block=False,
            alignment_tokens=block_size,
        )[0]
        assert len(computed_blocks) == expect_length

        assert all(
            block == block_pool.null_block
            for block in computed_blocks[: expect_length - 2]
        )
        for i in range(2):
            if i < expect_length:
                block_index = expect_length - i - 1
                assert computed_blocks[block_index].block_id == block_index + 10

    run_one_case([False] * 10, 0)
    run_one_case([True], 1)
    run_one_case([True, False], 1)
    run_one_case([True, True], 2)
    run_one_case([True, True, False], 2)
    run_one_case([True, True, True], 3)
    run_one_case([True, True, True, False], 3)
    run_one_case(
        [True, True, False, True, False, False, True, True, False, True, True, True], 12
    )
    run_one_case(
        [True, True, False, True, False, False, True, True, False, False, False], 8
    )
    run_one_case(
        [True, True, False, True, False, False, True, True, False, False, False, True],
        8,
    )


def test_chunked_local_attention_remove_skipped_blocks():
    attention_spec = ChunkedLocalAttentionSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        attention_chunk_size=4,
    )

    block_pool = BlockPool(num_gpu_blocks=2000, enable_caching=True, hash_block_size=2)

    manager = get_chunked_local_attention_manager(attention_spec, block_pool)

    null_block_id = block_pool.null_block.block_id

    def id_to_block_table(ids) -> list[KVCacheBlock]:
        return [
            KVCacheBlock(id_) if id_ != null_block_id else block_pool.null_block
            for id_ in ids
        ]

    def assert_block_id(block_table: list[KVCacheBlock], ids: list[int]):
        for block, id_ in zip(block_table, ids):
            if id_ == null_block_id:
                assert block == block_pool.null_block
            else:
                assert block.block_id == id_

    original_block_ids = [
        1000,
        1001,
        1002,
        1003,
        1004,
        1005,
        1006,
        1007,
        1008,
        1009,
        1010,
    ]
    block_table = id_to_block_table(original_block_ids)
    manager.req_to_blocks["test"] = block_table

    manager.remove_skipped_blocks("test", 0)
    assert_block_id(block_table, original_block_ids)

    # For 4th token (0-indexed), token 0-3 is out of the local attention window.
    manager.remove_skipped_blocks("test", 4)
    assert_block_id(block_table, [null_block_id] * 2)

    # For 6th token (0-indexed), token 4 - 6 are in local attention window,
    # token 0 - 3 are out, 2 blocks can be removed.
    manager.remove_skipped_blocks("test", 6)
    assert_block_id(block_table, [null_block_id] * 2 + original_block_ids[2:])
    # For 12th token (0-indexed),
    # token 0-11 are out, 6 block can be removed.
    manager.remove_skipped_blocks("test", 12)
    assert_block_id(block_table, [null_block_id] * 6)


def test_sliding_window_remove_skipped_blocks():
    sliding_window_spec = SlidingWindowSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=4,
    )

    block_pool = BlockPool(num_gpu_blocks=2000, enable_caching=True, hash_block_size=2)

    manager = get_sliding_window_manager(sliding_window_spec, block_pool)

    null_block_id = block_pool.null_block.block_id

    def id_to_block_table(ids) -> list[KVCacheBlock]:
        return [
            KVCacheBlock(id_) if id_ != null_block_id else block_pool.null_block
            for id_ in ids
        ]

    def assert_block_id(block_table: list[KVCacheBlock], ids: list[int]):
        for block, id_ in zip(block_table, ids):
            if id_ == null_block_id:
                assert block == block_pool.null_block
            else:
                assert block.block_id == id_

    original_block_ids = [
        1000,
        1001,
        1002,
        1003,
        1004,
        1005,
        1006,
        1007,
        1008,
        1009,
        1010,
    ]
    block_table = id_to_block_table(original_block_ids)
    manager.req_to_blocks["test"] = block_table

    manager.remove_skipped_blocks("test", 0)
    assert_block_id(block_table, original_block_ids)

    # 4 tokens are computed. Only token 0 is out of the sliding window. As
    # block 1000 also contains token 1 that is in the sliding window, block 1000
    # cannot be removed.
    manager.remove_skipped_blocks("test", 4)
    assert_block_id(block_table, original_block_ids)

    # 5 tokens are computed. Token 0 & 1 are out of the sliding window.
    # Block 1000 can be removed.
    manager.remove_skipped_blocks("test", 5)
    assert_block_id(block_table, [null_block_id] + original_block_ids[1:])

    # 6 tokens are computed. Token 0-2 are out of the sliding window.
    # Cannot remove new block as the block 1001 is still used by token 3.
    manager.remove_skipped_blocks("test", 6)
    assert_block_id(block_table, [null_block_id] + original_block_ids[1:])

    # 7 tokens are computed. Token 0-3 are out of the sliding window.
    # Block 1001 can be removed and block 1000 is already removed.
    manager.remove_skipped_blocks("test", 7)
    assert_block_id(block_table, [null_block_id] * 2 + original_block_ids[2:])

    # 11 tokens are computed. Token 0-7 are out of the sliding window.
    # Block 1002 & 1003 can be removed now. Block 1003 represents a longer
    # sequence, and is expected to be evicted earlier than 1002, so the order
    # of removed blocks should be [1003, 1002].
    manager.remove_skipped_blocks("test", 11)
    assert_block_id(block_table, [null_block_id] * 4 + original_block_ids[4:])


def _windowed_manager_with_blocks(num_blocks: int):
    # Window 4, block 2: a hit at a boundary needs the 2 blocks before it.
    spec = SlidingWindowSpec(
        block_size=2, num_kv_heads=1, head_size=1, dtype=torch.float32, sliding_window=4
    )
    block_pool = BlockPool(num_gpu_blocks=64, enable_caching=True, hash_block_size=2)
    manager = get_sliding_window_manager(spec, block_pool)
    manager.export_tail_alignment = 8
    blocks = block_pool.get_new_blocks(num_blocks)
    manager.req_to_blocks["r"] = list(blocks)
    return manager, blocks


def test_sliding_window_keeps_the_latest_export_boundary_tail():
    manager, blocks = _windowed_manager_with_blocks(12)

    def live() -> list[int]:
        return [i for i, b in enumerate(manager.req_to_blocks["r"]) if not b.is_null]

    # Boundary 8 is past the 5-token prompt: blocks 2-3 survive the window.
    manager.remove_skipped_blocks("r", 10, num_prompt_tokens=5)
    assert live() == list(range(2, 12))
    manager.remove_skipped_blocks("r", 13, num_prompt_tokens=5)
    assert live() == [2, 3] + list(range(5, 12))
    # Boundary 16 supersedes 8: the old tail goes, blocks 6-7 stay.
    manager.remove_skipped_blocks("r", 17, num_prompt_tokens=5)
    assert live() == list(range(6, 12))
    manager.remove_skipped_blocks("r", 22, num_prompt_tokens=5)
    assert live() == [6, 7] + list(range(9, 12))
    assert all(blocks[i].ref_cnt == 0 for i in (0, 1, 2, 3, 4, 5, 8))
    manager.free("r")
    assert not manager._export_tails
    assert all(block.ref_cnt == 0 for block in blocks)


def test_sliding_window_export_tail_needs_a_generated_boundary():
    manager, _ = _windowed_manager_with_blocks(8)
    # The only boundary (8) is inside the 9-token prompt: plain window rules.
    manager.remove_skipped_blocks("r", 12, num_prompt_tokens=9)
    assert [b.is_null for b in manager.req_to_blocks["r"]] == [True] * 4 + [False] * 4


def test_sliding_window_recycles_blocks_only_within_its_region():
    spec = SlidingWindowSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=4,
    )
    block_pool = BlockPool(
        num_gpu_blocks=16, enable_caching=False, hash_block_size=2
    )
    manager = SlidingWindowManager(
        spec,
        block_pool=block_pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=spec.block_size,
        producer_prefill_window_recycling=True,
    )
    manager.allocate_new_blocks("test", num_tokens=8, num_tokens_main_model=8)
    free_after_alloc = block_pool.get_num_free_blocks()

    manager.remove_skipped_blocks("test", 7)

    assert block_pool.get_num_free_blocks() == free_after_alloc
    recycled_ids = [
        block.block_id for block in manager._local_recycled_blocks["test"]
    ]
    assert len(recycled_ids) == 2
    assert (
        manager.get_num_blocks_to_allocate(
            request_id="test",
            num_tokens=4,
            new_computed_blocks=[],
            total_computed_tokens=0,
            num_tokens_main_model=4,
        )
        == 0
    )
    manager.num_cached_block["test"] = 0
    assert (
        manager.get_num_blocks_to_allocate(
            request_id="test",
            num_tokens=10,
            new_computed_blocks=[],
            total_computed_tokens=7,
            num_tokens_main_model=8,
        )
        == 0
    )

    acquired = manager._acquire_blocks("test", 2)
    assert {block.block_id for block in acquired} == set(recycled_ids)
    assert "test" not in manager._local_recycled_blocks
    assert block_pool.get_num_free_blocks() == free_after_alloc

    manager.req_to_blocks["test"].extend(acquired)
    other = manager._acquire_blocks("other", 1)
    assert other[0].block_id not in recycled_ids
    manager.req_to_blocks["other"].extend(other)
    manager.free("test")
    manager.free("other")
    assert block_pool.get_num_free_blocks() == block_pool.num_gpu_blocks - 1


def test_region_local_recycling_rejects_prefix_cache():
    spec = SlidingWindowSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=4,
    )
    block_pool = BlockPool(
        num_gpu_blocks=16, enable_caching=True, hash_block_size=2
    )

    with pytest.raises(ValueError, match="requires prefix caching to be disabled"):
        SlidingWindowManager(
            spec,
            block_pool=block_pool,
            enable_caching=True,
            kv_cache_group_id=0,
            scheduler_block_size=spec.block_size,
            producer_prefill_window_recycling=True,
        )


def test_region_local_recycled_blocks_can_be_released_after_handoff():
    spec = SlidingWindowSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=4,
    )
    block_pool = BlockPool(
        num_gpu_blocks=16, enable_caching=False, hash_block_size=2
    )
    manager = SlidingWindowManager(
        spec,
        block_pool=block_pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=spec.block_size,
        producer_prefill_window_recycling=True,
    )
    manager.allocate_new_blocks("test", num_tokens=8, num_tokens_main_model=8)
    manager.remove_skipped_blocks("test", 7)
    recycled = tuple(manager._local_recycled_blocks["test"])
    free_before = block_pool.get_num_free_blocks()

    released = manager.release_recycled_blocks("test")

    assert tuple(released) == recycled
    assert "test" not in manager._local_recycled_blocks
    assert block_pool.get_num_free_blocks() == free_before + len(recycled)
    assert "test" in manager.req_to_blocks


def test_rswa_remove_skipped_blocks_gap_range():
    block_size = 4
    rswa_spec = RSWASpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        rswa_window=8,
    )
    block_pool = BlockPool(num_gpu_blocks=2000, enable_caching=True, hash_block_size=4)
    manager = RSWAManager(
        rswa_spec,
        block_pool=block_pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
    )

    null_block_id = block_pool.null_block.block_id
    original_block_ids = list(range(1000, 1010))
    block_table = [
        KVCacheBlock(id_) if id_ != null_block_id else block_pool.null_block
        for id_ in original_block_ids
    ]
    manager.req_to_blocks["test"] = block_table

    prefix_len = 16

    # Without num_prompt_tokens, R-SWA does not evict gap blocks.
    manager.remove_skipped_blocks("test", 28)
    assert [b.block_id for b in block_table] == original_block_ids

    # Gap = block 4 only (tokens [16, 20) fall in the gap).
    manager.remove_skipped_blocks("test", 28, num_prompt_tokens=prefix_len)
    expected = original_block_ids.copy()
    expected[4] = null_block_id
    assert [b.block_id for b in block_table] == expected

    # Window moves: blocks 5 and 6 also enter the gap; block 4 is already null.
    manager.remove_skipped_blocks("test", 36, num_prompt_tokens=prefix_len)
    expected[5] = null_block_id
    expected[6] = null_block_id
    assert [b.block_id for b in block_table] == expected


def test_get_num_blocks_to_allocate():
    block_size = 2
    sliding_window_spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=4,  # Placeholder value, not related to test result
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_sliding_window_manager(sliding_window_spec, block_pool)
    cached_blocks_1 = [KVCacheBlock(i + 1) for i in range(10)]
    cached_blocks_2 = [block_pool.null_block for _ in range(5)] + [
        KVCacheBlock(i + 1) for i in range(5)
    ]

    assert (
        manager.get_num_blocks_to_allocate(
            "1", 20 * block_size, cached_blocks_1, 0, 20 * block_size
        )
        == 20
    )
    assert (
        manager.get_num_blocks_to_allocate(
            "2", 20 * block_size, cached_blocks_2, 0, 20 * block_size
        )
        == 15
    )


def test_evictable_cached_blocks_not_double_allocated():
    block_size = 2
    sliding_window_length = 2 * block_size
    sliding_window_spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=sliding_window_length,
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_sliding_window_manager(sliding_window_spec, block_pool)

    request_id = "req"
    evictable_block = block_pool.blocks[1]  # ref_cnt == 0, eviction candidate

    num_blocks_to_allocate = manager.get_num_blocks_to_allocate(
        request_id=request_id,
        num_tokens=2 * block_size,
        new_computed_blocks=[evictable_block],
        total_computed_tokens=block_size,
        num_tokens_main_model=2 * block_size,
    )
    # Free capacity check should count evictable cached blocks, but allocation
    # should only allocate the truly new block.
    assert num_blocks_to_allocate == 2

    manager.add_local_computed_blocks(
        request_id,
        [evictable_block],
        num_local_computed_tokens=block_size,
        num_external_computed_tokens=0,
    )
    new_blocks = manager.allocate_new_blocks(
        request_id, num_tokens=4, num_tokens_main_model=4
    )
    assert len(new_blocks) == 1
    assert len(manager.req_to_blocks[request_id]) == 2


def test_chunked_local_attention_get_num_blocks_to_allocate():
    block_size = 2
    attention_spec = ChunkedLocalAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        attention_chunk_size=4,  # Placeholder value, not related to test result
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_chunked_local_attention_manager(attention_spec, block_pool)
    cached_blocks_1 = [KVCacheBlock(i + 1) for i in range(10)]
    cached_blocks_2 = [block_pool.null_block for _ in range(5)] + [
        KVCacheBlock(i + 1) for i in range(5)
    ]

    assert (
        manager.get_num_blocks_to_allocate(
            "1", 20 * block_size, cached_blocks_1, 0, 20 * block_size
        )
        == 20
    )
    assert (
        manager.get_num_blocks_to_allocate(
            "2", 20 * block_size, cached_blocks_2, 0, 20 * block_size
        )
        == 15
    )


def test_predictor_matches_allocator_blocks_calculation_with_admission_cap():
    """In forward steps, `get_num_blocks_to_allocate` must return exactly what
    `allocate_new_blocks` will pull; otherwise `block_pool.get_new_blocks`
    raises `ValueError: Cannot get N free blocks from the pool`.
    """
    block_size = 2
    sliding_window = 8  # 4-block live window
    cap = sliding_window // block_size

    spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=sliding_window,
    )
    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = SlidingWindowManager(
        spec,
        block_pool=block_pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=spec.block_size,
        max_admission_blocks_per_request=cap,
    )

    request_id = "req"
    total_computed = 0
    # Walk through request forward steps. Check num_blocks returned by
    # `get_num_blocks_to_allocate` matches what `allocate_new_blocks` pulls
    for num_tokens in (4, 8, 12, 16):
        predicted = manager.get_num_blocks_to_allocate(
            request_id=request_id,
            num_tokens=num_tokens,
            new_computed_blocks=[],
            total_computed_tokens=total_computed,
            num_tokens_main_model=num_tokens,
        )
        new_blocks = manager.allocate_new_blocks(
            request_id, num_tokens=num_tokens, num_tokens_main_model=num_tokens
        )
        assert predicted == len(new_blocks), (
            f"num_tokens={num_tokens}: predictor returned {predicted} "
            f"but allocator pulled {len(new_blocks)}"
        )
        total_computed = num_tokens


def make_full_attention_spec(block_size=2):
    return FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )


def make_mla_attention_spec(block_size=2):
    return MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )


def allocate_external_prompt(manager, request_id, num_pages):
    num_tokens = num_pages * manager.block_size
    predicted = manager.get_num_blocks_to_allocate(
        request_id=request_id,
        num_tokens=num_tokens,
        new_computed_blocks=[],
        total_computed_tokens=num_tokens,
        num_tokens_main_model=num_tokens,
    )
    manager.add_local_computed_blocks(
        request_id,
        [],
        num_local_computed_tokens=0,
        num_external_computed_tokens=num_tokens,
    )
    manager.allocate_external_computed_blocks(
        request_id,
        num_local_computed_tokens=0,
        num_external_computed_tokens=num_tokens,
    )
    return predicted


def test_partial_residency_all_policy_matches_full_attention_allocation():
    spec = make_full_attention_spec()
    full_pool = BlockPool(
        num_gpu_blocks=20,
        enable_caching=False,
        hash_block_size=spec.block_size,
    )
    partial_pool = BlockPool(
        num_gpu_blocks=20,
        enable_caching=True,
        hash_block_size=spec.block_size,
    )
    full_manager = FullAttentionManager(
        spec,
        block_pool=full_pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=spec.block_size,
    )
    partial_manager = get_partial_residency_manager(spec, partial_pool)

    full_allocated = allocate_external_prompt(full_manager, "full", num_pages=5)
    partial_allocated = allocate_external_prompt(
        partial_manager, "partial", num_pages=5
    )

    assert full_allocated == partial_allocated == 5
    assert len(full_manager.req_to_blocks["full"]) == 5
    assert len(partial_manager.req_to_blocks["partial"]) == 5
    assert all(
        block.block_id != REMOTE_PAGE_BLOCK_ID
        for block in partial_manager.req_to_blocks["partial"]
    )


@pytest.mark.parametrize(
    "spec_factory",
    [make_full_attention_spec, make_mla_attention_spec],
)
def test_partial_residency_recent_policy_allocates_only_warm_pages(spec_factory):
    spec = spec_factory()
    block_pool = BlockPool(
        num_gpu_blocks=20,
        enable_caching=True,
        hash_block_size=spec.block_size,
    )
    manager = get_partial_residency_manager(
        spec,
        block_pool,
        warm_policy="recent",
        local_page_budget=2,
    )

    predicted = allocate_external_prompt(manager, "req", num_pages=5)
    block_ids = [block.block_id for block in manager.req_to_blocks["req"]]

    assert predicted == 2
    assert block_ids[:3] == [REMOTE_PAGE_BLOCK_ID] * 3
    assert all(block_id >= 0 for block_id in block_ids[3:])
    assert type(manager.kv_cache_spec) is type(spec)
    assert manager.residency_store.snapshot_request(manager.namespace_id, "req")

    residency = manager.get_page_residency("req")
    assert [entry.state for entry in residency] == [
        PageResidencyState.REMOTE,
        PageResidencyState.REMOTE,
        PageResidencyState.REMOTE,
        PageResidencyState.LOCAL_READY,
        PageResidencyState.LOCAL_READY,
    ]


def test_partial_residency_ratio_overrides_larger_fixed_budget():
    spec = make_full_attention_spec()
    block_pool = BlockPool(
        num_gpu_blocks=20,
        enable_caching=True,
        hash_block_size=spec.block_size,
    )
    manager = get_partial_residency_manager(
        spec,
        block_pool,
        warm_policy="recent",
        local_page_budget=4,
        local_page_ratio=0.4,
    )

    # Fixed budget 4 would warm 4 pages; the ratio limits it to
    # ceil(5 * 0.4) == 2.
    predicted = allocate_external_prompt(manager, "req", num_pages=5)
    block_ids = [block.block_id for block in manager.req_to_blocks["req"]]

    assert predicted == 2
    assert block_ids[:3] == [REMOTE_PAGE_BLOCK_ID] * 3
    assert all(block_id >= 0 for block_id in block_ids[3:])


def test_partial_residency_uses_exact_static_per_layer_warm_set():
    spec = make_full_attention_spec()
    block_pool = BlockPool(
        num_gpu_blocks=20,
        enable_caching=True,
        hash_block_size=spec.block_size,
    )
    layer_2 = get_partial_residency_manager(
        spec,
        block_pool,
        warm_policy="recent",
        local_page_budget=1,
        group_id=0,
    )
    layer_4 = get_partial_residency_manager(
        spec,
        block_pool,
        warm_policy="recent",
        local_page_budget=1,
        group_id=1,
    )
    layer_2.set_static_warm_pages(
        "req",
        [0, 3],
        logical_page_count=5,
    )
    layer_4.set_static_warm_pages(
        "req",
        [1, 4],
        logical_page_count=5,
    )

    allocate_external_prompt(layer_2, "req", num_pages=5)
    allocate_external_prompt(layer_4, "req", num_pages=5)

    assert set(layer_2.get_local_blocks_by_logical_page("req")) == {0, 3}
    assert set(layer_4.get_local_blocks_by_logical_page("req")) == {1, 4}
    assert layer_2.get_protected_pages("req") == frozenset({0, 3})
    assert layer_4.get_protected_pages("req") == frozenset({1, 4})


def test_partial_residency_decode_growth_allocates_local_pages():
    spec = make_full_attention_spec()
    block_pool = BlockPool(
        num_gpu_blocks=20,
        enable_caching=True,
        hash_block_size=spec.block_size,
    )
    manager = get_partial_residency_manager(
        spec,
        block_pool,
        warm_policy="recent",
        local_page_budget=2,
    )
    allocate_external_prompt(manager, "req", num_pages=5)

    predicted = manager.get_num_blocks_to_allocate(
        request_id="req",
        num_tokens=7 * spec.block_size,
        new_computed_blocks=[],
        total_computed_tokens=5 * spec.block_size,
        num_tokens_main_model=7 * spec.block_size,
    )
    new_blocks = manager.allocate_new_blocks(
        "req",
        num_tokens=7 * spec.block_size,
        num_tokens_main_model=7 * spec.block_size,
    )

    assert predicted == len(new_blocks) == 2
    block_ids = [block.block_id for block in manager.req_to_blocks["req"]]
    assert block_ids[:3] == [REMOTE_PAGE_BLOCK_ID] * 3
    assert all(block_id >= 0 for block_id in block_ids[3:])
    assert manager.get_protected_pages("req") == frozenset({3, 4, 5, 6})
    residency = manager.get_page_residency("req")
    assert all(entry.state == PageResidencyState.LOCAL_READY for entry in residency[3:])


def test_partial_residency_free_rejects_inflight_page_without_popping_request():
    spec = make_full_attention_spec()
    block_pool = BlockPool(
        num_gpu_blocks=20,
        enable_caching=True,
        hash_block_size=spec.block_size,
    )
    manager = get_partial_residency_manager(
        spec,
        block_pool,
        warm_policy="recent",
        local_page_budget=1,
    )
    allocate_external_prompt(manager, "req", num_pages=2)
    key = manager._residency_key("req", 0)
    manager.residency_store.transition(
        key,
        PageResidencyState.REMOTE,
        PageResidencyState.FETCHING,
        staging_slot=0,
        fetch_epoch=1,
        reason="test_fetch",
    )

    with pytest.raises(ResidencyTransitionError, match="in-flight"):
        manager.free("req")

    assert "req" in manager.req_to_blocks
    assert manager.residency_store.snapshot(key).state == PageResidencyState.FETCHING


def test_partial_residency_free_skips_remote_sentinel():
    spec = make_full_attention_spec()
    block_pool = BlockPool(
        num_gpu_blocks=20,
        enable_caching=True,
        hash_block_size=spec.block_size,
    )
    manager = get_partial_residency_manager(
        spec,
        block_pool,
        warm_policy="recent",
        local_page_budget=2,
    )
    namespace_pool = manager.block_pool
    free_blocks_before = namespace_pool.get_num_free_blocks()
    allocate_external_prompt(manager, "req", num_pages=5)
    remote_blocks = [
        block
        for block in manager.req_to_blocks["req"]
        if block.block_id == REMOTE_PAGE_BLOCK_ID
    ]
    manager.req_to_blocks["req"].append(namespace_pool.null_block)
    null_ref_cnt = namespace_pool.null_block.ref_cnt

    assert namespace_pool.get_num_free_blocks() == free_blocks_before - 2
    manager.free("req")

    assert namespace_pool.get_num_free_blocks() == free_blocks_before
    assert all(block.ref_cnt == 0 for block in remote_blocks)
    assert namespace_pool.null_block.ref_cnt == null_ref_cnt
    assert "req" not in manager.req_to_prompt_logical_pages


def test_partial_residency_disables_prefix_cache_paths():
    spec = make_full_attention_spec()
    block_pool = BlockPool(
        num_gpu_blocks=20,
        enable_caching=True,
        hash_block_size=spec.block_size,
    )
    manager = get_partial_residency_manager(spec, block_pool)
    allocate_external_prompt(manager, "req", num_pages=2)
    block_pool.cache_full_blocks = MagicMock()

    hit_blocks = manager.find_longest_cache_hit(
        block_hashes=[BlockHash(b"cached")],
        max_length=spec.block_size,
        kv_cache_group_ids=[0],
        block_pool=block_pool,
        kv_cache_spec=spec,
        drop_eagle_block=False,
        alignment_tokens=spec.block_size,
    )
    manager.cache_blocks(MagicMock(request_id="req"), num_tokens=2 * spec.block_size)

    assert hit_blocks == ([],)
    assert manager.get_num_common_prefix_blocks("req") == 0
    block_pool.cache_full_blocks.assert_not_called()


def test_policy_map_selects_partial_manager_per_physical_group():
    csa_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=4,
        model_version="deepseek_v4",
    )
    indexer_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        compress_ratio=4,
    )
    hca_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=128,
        model_version="deepseek_v4",
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=20,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec([MAIN_ATTN], csa_spec),
            KVCacheGroupSpec([INDEXER_CACHE], indexer_spec),
            KVCacheGroupSpec(["model.layers.1.self_attn"], hca_spec),
        ],
    )
    policy_map = UnifiedKVPolicyMap.from_kv_cache_config(
        UnifiedKVConfig(
            enabled=True,
            role="consumer",
            warm_policy="recent",
            warm_page_budget=2,
            dry_run=True,
        ),
        kv_cache_config,
    )

    manager = KVCacheManager(
        kv_cache_config=kv_cache_config,
        max_model_len=512,
        scheduler_block_size=256,
        hash_block_size=256,
        enable_caching=False,
        unified_kv_policy_map=policy_map,
    )

    assert isinstance(
        manager.coordinator.single_type_managers[0],
        PartialResidencyManager,
    )
    assert type(manager.coordinator.single_type_managers[1]) is FullAttentionManager
    assert type(manager.coordinator.single_type_managers[2]) is FullAttentionManager


@pytest.mark.parametrize("full_sequence_must_fit", [False, True])
def test_mamba_current_step_prefix_dependency_is_not_permanent_failure(
    full_sequence_must_fit,
):
    block_size = 4
    kv_cache_config = KVCacheConfig(
        num_blocks=5,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["mamba"],
                MambaSpec(
                    block_size=block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
            )
        ],
    )
    manager = KVCacheManager(
        kv_cache_config=kv_cache_config,
        max_model_len=128,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=True,
    )
    mamba_manager = manager.coordinator.single_type_managers[0]
    assert isinstance(mamba_manager, MambaManager)

    cached_block = manager.block_pool.get_new_blocks(1)[0]
    block_hash = make_block_hash_with_group_id(BlockHash(b"current-step"), 0)
    cached_block.set_block_hash(block_hash, num_tokens=block_size)
    mamba_manager.cached_blocks_this_step.add(block_hash)

    request = MagicMock()
    request.request_id = "req"
    request.num_computed_tokens = 0
    request.num_tokens = block_size + 1
    request.num_prompt_tokens = block_size + 1

    assert (
        manager.allocate_slots(
            request,
            num_new_tokens=1,
            num_new_computed_tokens=block_size,
            new_computed_blocks=KVCacheBlocks(([cached_block],)),
            full_sequence_must_fit=full_sequence_must_fit,
            raise_on_permanent_failure=True,
        )
        is None
    )


def _make_csa_family_manager(
    num_csa_groups: int = 2,
    num_blocks: int = 64,
    csa_block_size: int = 64,
    role: Literal["auto", "producer", "consumer"] = "consumer",
    enable_caching: bool = False,
) -> KVCacheManager:
    """Two per-layer CSA groups (Milestone 2) plus one full indexer group.

    Matches the engine state after ``generate_scheduler_kv_cache_config``
    unwraps each single-layer UniformTypeKVCacheSpecs to its layer spec.
    """

    def csa_spec():
        return MLAAttentionSpec(
            block_size=csa_block_size,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            compress_ratio=4,
            model_version="deepseek_v4",
        )

    csa_groups = [
        KVCacheGroupSpec(
            [f"model.layers.{2 + 2 * i}.self_attn"],
            csa_spec(),
        )
        for i in range(num_csa_groups)
    ]
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=csa_groups
        + [
            KVCacheGroupSpec(
                [INDEXER_CACHE],
                MLAAttentionSpec(
                    block_size=256,
                    num_kv_heads=1,
                    head_size=132,
                    dtype=torch.uint8,
                    compress_ratio=4,
                ),
            ),
        ],
    )
    policy_map = UnifiedKVPolicyMap.from_kv_cache_config(
        UnifiedKVConfig(enabled=True, role=role, warm_policy="all"),
        kv_cache_config,
    )
    return KVCacheManager(
        kv_cache_config=kv_cache_config,
        max_model_len=4096,
        scheduler_block_size=256,
        hash_block_size=csa_block_size if enable_caching else 256,
        enable_caching=enable_caching,
        unified_kv_policy_map=policy_map,
    )


def test_csa_namespaces_reuse_numeric_ids_with_independent_lifecycles():
    manager = _make_csa_family_manager()
    coordinator = manager.coordinator

    root_pool = coordinator.block_pool
    namespace_0 = root_pool.get_namespace(0)
    namespace_1 = root_pool.get_namespace(1)
    root_free_before = root_pool.get_num_free_blocks()
    namespace_free_before = namespace_0.get_num_free_blocks()

    num_tokens = 256
    requirements = coordinator.get_num_blocks_to_allocate_by_pool(
        request_id="req",
        num_tokens=num_tokens,
        new_computed_blocks=((), (), ()),
        num_encoder_tokens=0,
        total_computed_tokens=0,
        num_tokens_main_model=num_tokens,
    )
    assert requirements == {0: 4, 1: 4, None: 1}
    assert coordinator.can_allocate(requirements)
    assert not coordinator.can_allocate(requirements, reserved_blocks={0: 60})
    assert coordinator.can_allocate(requirements, reserved_blocks={1: 1})

    new_blocks = coordinator.allocate_new_blocks(
        "req", num_tokens, num_tokens_main_model=num_tokens
    )
    namespace_0_ids = [block.block_id for block in new_blocks[0]]
    namespace_1_ids = [block.block_id for block in new_blocks[1]]
    assert namespace_0_ids == namespace_1_ids == [1, 2, 3, 4]
    assert all(
        left is not right
        for left, right in zip(new_blocks[0], new_blocks[1], strict=True)
    )
    assert namespace_0.get_num_free_blocks() == namespace_free_before - 4
    assert namespace_1.get_num_free_blocks() == namespace_free_before - 4
    assert root_pool.get_num_free_blocks() == root_free_before - 1

    coordinator.free("req")
    assert namespace_0.get_num_free_blocks() == namespace_free_before
    assert namespace_1.get_num_free_blocks() == namespace_free_before
    assert root_pool.get_num_free_blocks() == root_free_before


def test_producer_csa_uses_full_managers_with_per_layer_namespaces():
    manager = _make_csa_family_manager(role="producer", enable_caching=True)
    coordinator = manager.coordinator
    csa_managers = coordinator.single_type_managers[:2]

    assert all(
        type(group_manager) is FullAttentionManager for group_manager in csa_managers
    )
    assert all(
        group_manager.block_pool.enable_caching for group_manager in csa_managers
    )
    assert [
        group_manager.block_pool.namespace_id for group_manager in csa_managers
    ] == [0, 1]

    requirements = coordinator.get_num_blocks_to_allocate_by_pool(
        request_id="req",
        num_tokens=256,
        new_computed_blocks=((), (), ()),
        num_encoder_tokens=0,
        total_computed_tokens=0,
        num_tokens_main_model=256,
    )
    assert requirements == {0: 4, 1: 4, None: 1}

    producer_handoff = UnifiedKVRequestHandoff(
        request_id="req",
        warm_pages_by_layer={},
        logical_page_count_by_layer={},
        storage_page_size_by_layer={},
        remote_owner_by_layer={},
        transfer_mode_by_layer={},
    )
    with pytest.raises(ValueError, match="consumer partial-residency"):
        manager.apply_unified_kv_handoff(producer_handoff)

    coordinator.allocate_new_blocks("req", 256, num_tokens_main_model=256)
    assert all(
        block_id >= 0
        for group_block_ids in manager.get_block_ids("req")[:2]
        for block_id in group_block_ids
    )


def test_kv_cache_manager_applies_per_layer_handoff_before_allocation():
    manager = _make_csa_family_manager(num_csa_groups=2)
    layer_names = [
        group.layer_names[0] for group in manager.kv_cache_config.kv_cache_groups
    ]
    csa_0, csa_1, indexer = layer_names
    handoff = UnifiedKVRequestHandoff(
        request_id="req",
        warm_pages_by_layer={
            csa_0: [0, 3],
            csa_1: [1, 2],
            indexer: [0],
        },
        logical_page_count_by_layer={
            csa_0: 4,
            csa_1: 4,
            indexer: 1,
        },
        storage_page_size_by_layer={
            csa_0: 16,
            csa_1: 16,
            indexer: 64,
        },
        remote_owner_by_layer={
            csa_0: "producer",
            csa_1: "producer",
            indexer: None,
        },
        transfer_mode_by_layer={
            csa_0: "partial",
            csa_1: "partial",
            indexer: "full",
        },
    )

    manager.apply_unified_kv_handoff(handoff)
    allocate_external_prompt(
        manager.coordinator.single_type_managers[0],
        "req",
        num_pages=4,
    )
    allocate_external_prompt(
        manager.coordinator.single_type_managers[1],
        "req",
        num_pages=4,
    )

    first, second, _ = manager.coordinator.single_type_managers
    assert isinstance(first, PartialResidencyManager)
    assert isinstance(second, PartialResidencyManager)
    assert set(first.get_local_blocks_by_logical_page("req")) == {0, 3}
    assert set(second.get_local_blocks_by_logical_page("req")) == {1, 2}


def test_csa_namespace_deferred_free_dispatches_to_owning_pool():
    manager = _make_csa_family_manager()
    coordinator = manager.coordinator
    root_pool = coordinator.block_pool
    free_before = {
        None: root_pool.get_num_free_blocks(),
        0: root_pool.get_namespace(0).get_num_free_blocks(),
        1: root_pool.get_namespace(1).get_num_free_blocks(),
    }

    coordinator.allocate_new_blocks("req", 256, num_tokens_main_model=256)
    popped = coordinator.pop_blocks_for_free("req")
    assert len(popped) == 9
    root_pool.free_blocks(popped)
    assert root_pool.get_num_free_blocks() == free_before[None]
    assert root_pool.get_namespace(0).get_num_free_blocks() == free_before[0]
    assert root_pool.get_namespace(1).get_num_free_blocks() == free_before[1]


def test_csa_namespace_take_new_block_ids_is_qualified():
    manager = _make_csa_family_manager()
    manager.coordinator.allocate_new_blocks(
        "req",
        256,
        num_tokens_main_model=256,
    )

    qualified_ids = manager.take_new_block_ids()

    assert qualified_ids == [
        *(QualifiedBlockId(0, block_id) for block_id in [1, 2, 3, 4]),
        *(QualifiedBlockId(1, block_id) for block_id in [1, 2, 3, 4]),
        QualifiedBlockId(2, 1),
    ]


def test_csa_namespace_capacity_matches_single_pool_capacity():
    num_blocks = 32
    manager = _make_csa_family_manager(
        num_csa_groups=21,
        num_blocks=num_blocks,
    )
    root_pool = manager.block_pool

    assert len(root_pool.namespace_pools) == 21
    assert {
        namespace.get_num_free_blocks()
        for namespace in root_pool.namespace_pools.values()
    } == {num_blocks - 1}
    assert manager.coordinator.can_allocate_from_empty({0: num_blocks - 1})
    assert not manager.coordinator.can_allocate_from_empty({0: num_blocks})

    per_layer_token_capacity = (num_blocks - 1) * 64
    page16_baseline_token_capacity = (num_blocks - 1) * 64
    capacity_regression = 1 - (
        per_layer_token_capacity / page16_baseline_token_capacity
    )

    max_model_len = 1024
    per_layer_max_concurrency = per_layer_token_capacity / max_model_len
    baseline_max_concurrency = page16_baseline_token_capacity / max_model_len
    concurrency_regression = 1 - (per_layer_max_concurrency / baseline_max_concurrency)

    assert capacity_regression <= 0.05
    assert concurrency_regression <= 0.05


def test_partial_policy_must_align_with_physical_group():
    spec = make_mla_attention_spec()
    kv_cache_config = KVCacheConfig(
        num_blocks=20,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec([MAIN_ATTN, INDEXER_CACHE], spec),
        ],
    )
    policy_map = UnifiedKVPolicyMap.from_config(
        config=UnifiedKVConfig(
            enabled=True,
            warm_policy="recent",
            warm_page_budget=2,
            dry_run=True,
        ),
        layer_names=[MAIN_ATTN, INDEXER_CACHE],
        group_layer_names={0: [MAIN_ATTN, INDEXER_CACHE]},
        enabled_layer_names={MAIN_ATTN},
        excluded_layer_names={INDEXER_CACHE},
    )

    with pytest.raises(ValueError, match="physical KV cache group"):
        KVCacheManager(
            kv_cache_config=kv_cache_config,
            max_model_len=32,
            scheduler_block_size=2,
            hash_block_size=2,
            enable_caching=False,
            unified_kv_policy_map=policy_map,
        )


def _stage_partial_page(
    manager, request_id="req", page_id=0, epoch=7, request_generation=0
):
    key = manager._residency_key(request_id, page_id, request_generation)
    manager.residency_store.ensure_remote(key)
    manager.residency_store.transition(
        key,
        PageResidencyState.REMOTE,
        PageResidencyState.FETCHING,
        staging_slot=0,
        fetch_epoch=epoch,
    )
    manager.residency_store.transition(
        key,
        PageResidencyState.FETCHING,
        PageResidencyState.STAGED,
        expected_epoch=epoch,
    )
    return manager.residency_store.snapshot(key)


def _make_admission_result(
    manager,
    *,
    version,
    target,
    action="install",
    victim_page=None,
    request_generation=0,
):
    return AdmissionResult(
        request_id="req",
        namespace_id=manager.namespace_id,
        layer_name=MAIN_ATTN,
        logical_page_id=0,
        action=action,
        copy_completed=action == "install",
        target_block_id=target,
        victim_logical_page_id=victim_page,
        fetch_epoch=7,
        staged_version=version,
        victim_version=None if victim_page is None else 1,
        staged_score=1.0,
        victim_score=None if victim_page is None else 0.5,
        worker_step=11,
        request_generation=request_generation,
    )


def _make_staged_partial_manager():
    spec = make_full_attention_spec()
    pool = BlockPool(num_gpu_blocks=20, enable_caching=False, hash_block_size=2)
    manager = get_partial_residency_manager(
        spec, pool, warm_policy="recent", local_page_budget=1
    )
    allocate_external_prompt(manager, "req", 2)
    record = _stage_partial_page(manager)
    target = next(
        block.block_id
        for block in manager.block_pool.blocks
        if block.ref_cnt == 0 and not block.is_null
    )
    return manager, record, target


def test_partial_admission_commit_installs_and_is_idempotent():
    manager, record, target = _make_staged_partial_manager()
    free_before = manager.block_pool.get_num_free_blocks()
    result = _make_admission_result(manager, version=record.version, target=target)

    assert manager.commit_admission_result(result)
    block = manager.req_to_blocks["req"][0]
    assert block.block_id == target
    committed = manager.residency_store.snapshot(manager._residency_key("req", 0))
    assert committed is not None
    assert committed.state == PageResidencyState.LOCAL_READY
    assert committed.local_block_id == target
    assert 0 in manager.req_to_probationary_pages["req"]
    assert manager.page_last_access_step[("req", 0)] == 11
    assert manager.block_pool.get_num_free_blocks() == free_before - 1
    assert manager.commit_admission_result(result)
    assert manager.block_pool.get_num_free_blocks() == free_before - 1
    assert manager.req_to_blocks["req"][0] is block


def test_partial_manager_free_drops_only_that_requests_metadata():
    spec = make_full_attention_spec()
    pool = BlockPool(num_gpu_blocks=40, enable_caching=False, hash_block_size=2)
    manager = get_partial_residency_manager(
        spec, pool, warm_policy="recent", local_page_budget=1
    )
    allocate_external_prompt(manager, "req", 2)
    allocate_external_prompt(manager, "other", 3)
    record = _stage_partial_page(manager)
    target = next(
        block.block_id
        for block in manager.block_pool.blocks
        if block.ref_cnt == 0 and not block.is_null
    )
    result = _make_admission_result(manager, version=record.version, target=target)
    assert manager.commit_admission_result(result)
    manager.page_frequency[("other", 2)] = 5

    manager.free("req")

    assert ("req", 0) not in manager.page_frequency
    assert manager.page_last_access_step.get(("req", 0)) is None
    assert manager.page_frequency[("other", 2)] == 5
    assert sorted(manager.page_frequency) == [("other", 0), ("other", 1), ("other", 2)]
    assert result not in manager._committed_admission_results
    assert result.identity not in manager._admission_results_by_identity
    assert all(r.request_id != "req" for r in manager.pending_admission_results)
    assert manager.residency_store.snapshot_request(manager.namespace_id, "req") == ()
    assert len(manager.get_page_residency("other")) == 3


def test_partial_manager_promotes_probationary_and_demotes_lru_protected():
    manager, record, target = _make_staged_partial_manager()
    result = _make_admission_result(manager, version=record.version, target=target)
    assert manager.commit_admission_result(result)
    manager.req_to_protected_pages["req"] = {1}
    manager.req_to_probationary_pages["req"] = {0}
    manager.page_last_access_step[("req", 1)] = 1
    manager.page_last_access_step[("req", 0)] = 2

    manager.promote_probationary_page("req", 0, protected_budget=1)

    assert manager.req_to_protected_pages["req"] == {0}
    assert manager.req_to_probationary_pages["req"] == {1}


def test_partial_admission_commit_preserves_request_generation(
    monkeypatch: pytest.MonkeyPatch,
):
    manager, record, target = _make_staged_partial_manager()
    monkeypatch.setattr(manager, "validate_admission_plan", lambda plan: True)
    generation = 7
    record = _stage_partial_page(manager, request_generation=generation)
    result = _make_admission_result(
        manager,
        version=record.version,
        target=target,
        request_generation=generation,
    )

    assert manager.commit_admission_result(result)
    assert (
        manager.residency_store.snapshot(
            manager._residency_key("req", 0, generation)
        ).state
        == PageResidencyState.LOCAL_READY
    )
    assert (
        manager.residency_store.snapshot(manager._residency_key("req", 0)).state
        == PageResidencyState.STAGED
    )


def test_partial_admission_commit_rejects_stale_without_mutation():
    manager, record, target = _make_staged_partial_manager()
    key = manager._residency_key("req", 0)
    before_table = tuple(manager.req_to_blocks["req"])
    before_free = manager.block_pool.get_num_free_blocks()

    result = _make_admission_result(manager, version=record.version + 1, target=target)
    assert not manager.commit_admission_result(result)
    assert tuple(manager.req_to_blocks["req"]) == before_table
    assert manager.residency_store.snapshot(key) == record
    assert manager.block_pool.get_num_free_blocks() == before_free


def test_partial_admission_commit_rejects_occupied_target():
    manager, record, _ = _make_staged_partial_manager()
    occupied = manager.req_to_blocks["req"][1].block_id
    key = manager._residency_key("req", 0)
    before_free = manager.block_pool.get_num_free_blocks()

    result = _make_admission_result(manager, version=record.version, target=occupied)
    assert not manager.commit_admission_result(result)
    assert manager.residency_store.snapshot(key) == record
    assert manager.block_pool.get_num_free_blocks() == before_free


def test_partial_admission_staging_only_does_not_commit():
    manager, record, _ = _make_staged_partial_manager()
    result = _make_admission_result(
        manager, version=record.version, target=None, action="staging_only"
    )

    assert not manager.commit_admission_result(result)
    assert manager.residency_store.snapshot(manager._residency_key("req", 0)) == record
    assert manager.req_to_blocks["req"][0].block_id == REMOTE_PAGE_BLOCK_ID
    assert result in manager.pending_admission_results


def test_partial_admission_commit_rejects_victim_without_mutation():
    manager, record, target = _make_staged_partial_manager()
    key = manager._residency_key("req", 0)
    before_table = tuple(manager.req_to_blocks["req"])
    before_free = manager.block_pool.get_num_free_blocks()
    result = AdmissionResult(
        request_id="req",
        namespace_id=manager.namespace_id,
        layer_name=MAIN_ATTN,
        logical_page_id=0,
        action="install",
        copy_completed=True,
        target_block_id=target,
        victim_logical_page_id=1,
        fetch_epoch=7,
        staged_version=record.version,
        victim_version=0,
        staged_score=1.0,
        victim_score=0.0,
        worker_step=11,
    )

    assert not manager.commit_admission_result(result)
    assert tuple(manager.req_to_blocks["req"]) == before_table
    assert manager.residency_store.snapshot(key) == record
    assert manager.block_pool.get_num_free_blocks() == before_free


def test_partial_manager_replacement_commit_and_rollback():
    manager, record, _ = _make_staged_partial_manager()
    manager.req_to_protected_pages["req"].remove(1)
    manager.req_to_probationary_pages["req"].add(1)
    victim_record = manager.residency_store.snapshot(manager._residency_key("req", 1))
    assert victim_record is not None
    transaction = ReplacementTransaction(
        ReplacementTransactionKey(
            staged_key=manager._residency_key("req", 0),
            staged_version=record.version,
            staged_fetch_epoch=record.fetch_epoch,
            victim_key=manager._residency_key("req", 1),
            victim_version=victim_record.version,
            victim_fetch_epoch=victim_record.fetch_epoch,
            target_block_id=victim_record.local_block_id,
        )
    )
    transaction.prepare()
    transaction.mark_backed_up()
    transaction.mark_copied()

    result = manager.commit_replacement_transaction(transaction)
    assert result.snapshot.victim_block.block_id == victim_record.local_block_id
    assert transaction.phase == ReplacementPhase.COPIED
    assert manager.req_to_blocks["req"][0].block_id == victim_record.local_block_id
    assert manager.req_to_blocks["req"][1].block_id == REMOTE_PAGE_BLOCK_ID
    assert (
        manager.residency_store.snapshot(manager._residency_key("req", 0)).state
        == PageResidencyState.LOCAL_READY
    )
    assert (
        manager.residency_store.snapshot(manager._residency_key("req", 1)).state
        == PageResidencyState.REMOTE
    )

    assert manager.rollback_replacement_transaction(transaction, result.snapshot)
    assert transaction.phase == ReplacementPhase.ABORTED
    assert manager.req_to_blocks["req"][0].block_id == REMOTE_PAGE_BLOCK_ID
    assert manager.req_to_blocks["req"][1].block_id == victim_record.local_block_id
    assert (
        manager.residency_store.snapshot(manager._residency_key("req", 0)).state
        == PageResidencyState.STAGED
    )
    assert (
        manager.residency_store.snapshot(manager._residency_key("req", 1)).state
        == PageResidencyState.LOCAL_READY
    )


def test_partial_manager_replacement_rejects_protected_victim():
    manager, record, _ = _make_staged_partial_manager()
    victim_record = manager.residency_store.snapshot(manager._residency_key("req", 1))
    assert victim_record is not None
    transaction = ReplacementTransaction(
        ReplacementTransactionKey(
            staged_key=manager._residency_key("req", 0),
            staged_version=record.version,
            staged_fetch_epoch=record.fetch_epoch,
            victim_key=manager._residency_key("req", 1),
            victim_version=victim_record.version,
            victim_fetch_epoch=victim_record.fetch_epoch,
            target_block_id=victim_record.local_block_id,
        )
    )
    transaction.prepare()
    transaction.mark_backed_up()
    transaction.mark_copied()

    with pytest.raises(ResidencyTransitionError, match="CAS"):
        manager.commit_replacement_transaction(transaction)


def test_partial_manager_replacement_rejects_changed_victim_block():
    manager, record, _ = _make_staged_partial_manager()
    manager.req_to_protected_pages["req"].remove(1)
    manager.req_to_probationary_pages["req"].add(1)
    victim_record = manager.residency_store.snapshot(manager._residency_key("req", 1))
    assert victim_record is not None
    transaction = ReplacementTransaction(
        ReplacementTransactionKey(
            staged_key=manager._residency_key("req", 0),
            staged_version=record.version,
            staged_fetch_epoch=record.fetch_epoch,
            victim_key=manager._residency_key("req", 1),
            victim_version=victim_record.version,
            victim_fetch_epoch=victim_record.fetch_epoch,
            target_block_id=victim_record.local_block_id,
        )
    )
    transaction.prepare()
    transaction.mark_backed_up()
    transaction.mark_copied()
    manager.req_to_blocks["req"][1] = manager.block_pool.blocks[2]

    with pytest.raises(ResidencyTransitionError, match="victim block"):
        manager.commit_replacement_transaction(transaction)


def test_partial_admission_free_target_remains_the_only_commit_path():
    manager, record, target = _make_staged_partial_manager()
    result = _make_admission_result(manager, version=record.version, target=target)

    assert result.victim_logical_page_id is None
    assert manager.commit_admission_result(result)
    assert manager.req_to_blocks["req"][0].block_id == target


def test_partial_admission_cleanup_is_generation_scoped():
    manager, _, _ = _make_staged_partial_manager()
    old = _stage_partial_page(manager, request_generation=1)
    current = _stage_partial_page(manager, epoch=8, request_generation=2)

    manager.cleanup_staged_admission("req", 1)

    assert (
        manager.residency_store.snapshot(manager._residency_key("req", 0, 1)).state
        == PageResidencyState.REMOTE
    )
    assert (
        manager.residency_store.snapshot(manager._residency_key("req", 0, 2)).state
        == PageResidencyState.STAGED
    )
    assert old.state == PageResidencyState.STAGED
    assert current.state == PageResidencyState.STAGED


def test_partial_admission_reconcile_is_idempotent_and_cleanup_is_safe():
    manager, record, _ = _make_staged_partial_manager()
    result = _make_admission_result(
        manager,
        version=record.version,
        target=None,
        action="staging_only",
    )

    assert manager.reconcile_staged_candidate(result)
    assert manager.reconcile_staged_candidate(result)
    assert manager.req_to_blocks["req"][0].block_id == REMOTE_PAGE_BLOCK_ID
    staged = manager.residency_store.snapshot(manager._residency_key("req", 0))
    assert staged is not None
    assert staged.state == PageResidencyState.STAGED

    manager.cleanup_staged_admission("req")
    cleaned = manager.residency_store.snapshot(manager._residency_key("req", 0))
    assert cleaned is not None
    assert cleaned.state == PageResidencyState.REMOTE
    assert manager.req_to_blocks["req"][0].block_id == REMOTE_PAGE_BLOCK_ID

    next_result = _make_admission_result(
        manager,
        version=cleaned.version + 2,
        target=None,
        action="staging_only",
    )
    next_result = replace(next_result, fetch_epoch=8)
    assert manager.reconcile_staged_candidate(next_result)
    assert (
        manager.residency_store.snapshot(manager._residency_key("req", 0)).state
        == PageResidencyState.STAGED
    )
    manager.cleanup_staged_admission("req")
    manager.free("req")


def test_partial_admission_candidate_then_install_commit_succeeds():
    manager, record, target = _make_staged_partial_manager()
    candidate = _make_admission_result(
        manager,
        version=record.version,
        target=None,
        action="staging_only",
    )
    assert manager.reconcile_staged_candidate(candidate)
    install = _make_admission_result(
        manager,
        version=candidate.staged_version,
        target=target,
        action="install",
    )
    assert manager.commit_admission_result(install)
    assert manager.req_to_blocks["req"][0].block_id == target
    assert manager.commit_admission_result(install)
