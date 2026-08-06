# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id

pytestmark = pytest.mark.cpu_test


def make_pool(
    num_gpu_blocks: int = 8,
    metrics_collector: KVCacheMetricsCollector | None = None,
) -> BlockPool:
    return BlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=True,
        hash_block_size=16,
        enable_kv_cache_events=True,
        metrics_collector=metrics_collector,
    )


def test_same_numeric_block_id_across_namespaces():
    pool = make_pool()
    namespace_2 = pool.get_or_create_namespace(2)
    namespace_4 = pool.get_or_create_namespace(4)

    block_2 = namespace_2.get_new_blocks(1)[0]
    block_4 = namespace_4.get_new_blocks(1)[0]

    assert block_2.block_id == block_4.block_id == 1
    assert block_2 is not block_4
    assert block_2.ref_cnt == block_4.ref_cnt == 1


def test_namespace_free_isolation_and_root_dispatch():
    pool = make_pool()
    namespace_2 = pool.get_or_create_namespace(2)
    namespace_4 = pool.get_or_create_namespace(4)
    free_before = namespace_2.get_num_free_blocks()

    block_2 = namespace_2.get_new_blocks(1)[0]
    block_4 = namespace_4.get_new_blocks(1)[0]
    pool.free_blocks([block_2])

    assert namespace_2.get_num_free_blocks() == free_before
    assert namespace_4.get_num_free_blocks() == free_before - 1
    assert block_2.ref_cnt == 0
    assert block_4.ref_cnt == 1


def test_namespace_local_capacity_is_not_globally_summed():
    pool = make_pool(num_gpu_blocks=5)
    namespace_2 = pool.get_or_create_namespace(2)
    namespace_4 = pool.get_or_create_namespace(4)

    namespace_2.get_new_blocks(4)

    assert namespace_2.get_num_free_blocks() == 0
    assert namespace_4.get_num_free_blocks() == 4
    assert pool.get_num_free_blocks() == 4
    with pytest.raises(ValueError, match="namespace 2"):
        namespace_2.get_new_blocks(1)
    assert len(namespace_4.get_new_blocks(4)) == 4


def test_namespace_metrics_use_qualified_identity():
    metrics = KVCacheMetricsCollector(sample_rate=1.0)
    pool = make_pool(metrics_collector=metrics)
    namespace_2 = pool.get_or_create_namespace(2)
    namespace_4 = pool.get_or_create_namespace(4)

    block_2 = namespace_2.get_new_blocks(1)[0]
    block_4 = namespace_4.get_new_blocks(1)[0]

    assert block_2.block_id == block_4.block_id
    assert (2, block_2.block_id) in metrics.block_metrics
    assert (4, block_4.block_id) in metrics.block_metrics
    assert len(metrics.block_metrics) == 2

    namespace_2.free_blocks([block_2])
    namespace_2.get_new_blocks(1)
    [event] = metrics.drain_events()
    assert event.namespace_id == 2
    assert event.block_id == block_2.block_id


def test_full_local_namespace_supports_prefix_cache_and_root_lookup():
    pool = make_pool(num_gpu_blocks=2)
    namespace = pool.get_or_create_namespace(2, enable_caching=True)
    block = namespace.get_new_blocks(1)[0]
    block_hash = BlockHash(b"namespace-prefix")
    qualified_hash = make_block_hash_with_group_id(block_hash, 2)
    block.set_block_hash(qualified_hash, num_tokens=16)
    namespace.cached_block_hash_to_block.insert(qualified_hash, block)

    namespace.free_blocks([block])
    assert pool.get_cached_block(block_hash, [2]) == [block]

    pool.evict_blocks({block.block_id})
    assert block.block_hash is None
    assert pool.get_cached_block(block_hash, [2]) is None


def test_namespace_prefix_cache_is_disabled_fail_closed():
    pool = make_pool()
    namespace = pool.get_or_create_namespace(2)
    block = namespace.get_new_blocks(1)[0]

    assert namespace.get_cached_block(b"hash", [2]) is None
    assert namespace.take_events() == []
    with pytest.raises(RuntimeError, match="Prefix caching is disabled"):
        namespace.cache_full_blocks(block)
    with pytest.raises(RuntimeError, match="Prefix caching is disabled"):
        namespace.cache_partial_block(block)
