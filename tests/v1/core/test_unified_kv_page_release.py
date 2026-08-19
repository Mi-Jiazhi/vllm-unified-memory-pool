# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    PartialResidencyManager,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
)
from vllm.v1.unified_kv.policy import UnifiedKVGroupPolicy
from vllm.v1.unified_kv.residency import REMOTE_PAGE_BLOCK_ID

pytestmark = pytest.mark.cpu_test


def _spec() -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )


def _partial_manager() -> PartialResidencyManager:
    spec = _spec()
    pool = BlockPool(num_gpu_blocks=12, enable_caching=False, hash_block_size=4)
    namespace = pool.get_or_create_namespace(0)
    policy = UnifiedKVGroupPolicy(
        group_id=0,
        layer_names=("layer",),
        enabled_layer_names=("layer",),
        dry_run=True,
    )
    return PartialResidencyManager(
        spec,
        unified_kv_policy=policy,
        block_pool=namespace,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=4,
    )


def _allocate(manager: PartialResidencyManager | FullAttentionManager) -> None:
    request_id = "req"
    manager.add_local_computed_blocks(request_id, [], 0, 12)
    manager.allocate_external_computed_blocks(request_id, 0, 12)


def test_partial_manager_scatter_release_preserves_request_and_marks_remote():
    manager = _partial_manager()
    _allocate(manager)
    blocks_before = list(manager.req_to_blocks["req"])
    free_before = manager.block_pool.get_num_free_blocks()

    released = manager.release_logical_pages("req", [0, 2])

    assert [block.block_id for block in released] == [
        blocks_before[0].block_id,
        blocks_before[2].block_id,
    ]
    assert manager.req_to_blocks["req"][0].block_id == REMOTE_PAGE_BLOCK_ID
    assert manager.req_to_blocks["req"][2].block_id == REMOTE_PAGE_BLOCK_ID
    assert manager.req_to_blocks["req"][1] == blocks_before[1]
    assert len(manager.req_to_blocks["req"]) == len(blocks_before) == 3
    assert manager.block_pool.get_num_free_blocks() == free_before + 2


def test_scatter_release_rejects_duplicate_out_of_range_and_released_pages():
    manager = _partial_manager()
    _allocate(manager)

    with pytest.raises(ValueError, match="unique"):
        manager.release_logical_pages("req", [0, 0])
    with pytest.raises(IndexError, match="outside"):
        manager.release_logical_pages("req", [99])

    manager.release_logical_pages("req", [0])
    with pytest.raises(ValueError, match="released or null"):
        manager.release_logical_pages("req", [0])


def test_full_manager_scatter_release_replaces_with_null_block():
    spec = _spec()
    pool = BlockPool(num_gpu_blocks=12, enable_caching=False, hash_block_size=4)
    manager = FullAttentionManager(
        spec,
        block_pool=pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=4,
    )
    manager.req_to_blocks["req"] = pool.get_new_blocks(3)
    free_before = pool.get_num_free_blocks()

    manager.release_logical_pages("req", [1])

    assert manager.req_to_blocks["req"][1].is_null
    assert pool.get_num_free_blocks() == free_before + 1
