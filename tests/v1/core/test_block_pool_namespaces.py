# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


def make_pool(
    num_gpu_blocks: int = 8,
    metrics_collector: KVCacheMetricsCollector | None = None,
    *,
    require_free_cache_hits: bool = False,
) -> BlockPool:
    return BlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=True,
        hash_block_size=16,
        enable_kv_cache_events=True,
        metrics_collector=metrics_collector,
        require_free_cache_hits=require_free_cache_hits,
    )


@pytest.fixture
def cached_prefix_request():
    init_none_hash(sha256)
    return Request(
        request_id="cached-prefix",
        prompt_token_ids=list(range(16)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(16, sha256),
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


@pytest.mark.parametrize("require_free_cache_hits", [False, True])
@pytest.mark.parametrize("num_copies", [1, 2])
def test_namespace_cached_hits_respect_ownership(
    cached_prefix_request, require_free_cache_hits, num_copies
):
    pool = make_pool(require_free_cache_hits=require_free_cache_hits)
    namespace = pool.get_or_create_namespace(2, enable_caching=True)
    assert namespace.require_free_cache_hits is require_free_cache_hits
    blocks = namespace.get_new_blocks(num_copies)
    for block in blocks:
        namespace.cache_full_blocks(
            request=cached_prefix_request,
            blocks=[block],
            num_cached_blocks=0,
            num_full_blocks=1,
            block_size=16,
            kv_cache_group_id=2,
        )
    block_hash = cached_prefix_request.block_hashes[0]
    qualified_hash = make_block_hash_with_group_id(block_hash, 2)

    for lookup_pool in (pool, namespace):
        expected = None if require_free_cache_hits else [blocks[0]]
        assert lookup_pool.get_cached_block(block_hash, [2]) == expected
    assert [block.ref_cnt for block in blocks] == [1] * num_copies
    assert namespace.get_num_free_blocks() == 7 - num_copies

    # The earliest copy stays busy when two copies share the same hash.
    pool.free_blocks([blocks[-1]])
    selected = blocks[-1] if require_free_cache_hits else blocks[0]
    free_before = namespace.free_block_queue.get_all_free_blocks()
    for lookup_pool in (pool, namespace):
        assert lookup_pool.get_cached_block(block_hash, [2]) == [selected]
    assert namespace.free_block_queue.get_all_free_blocks() == free_before
    assert [block.ref_cnt for block in blocks] == [1] * (num_copies - 1) + [0]
    assert all(block.block_hash == qualified_hash for block in blocks)
    assert all(
        namespace.cached_block_hash_to_block.contain(qualified_hash, block.block_id)
        for block in blocks
    )
    assert namespace.cached_block_count == num_copies


def test_only_a_duplicate_copy_is_uncached(cached_prefix_request):
    pool = make_pool()
    namespace = pool.get_or_create_namespace(2, enable_caching=True)
    blocks = namespace.get_new_blocks(2)
    for block in blocks:
        namespace.cache_full_blocks(
            request=cached_prefix_request,
            blocks=[block],
            num_cached_blocks=0,
            num_full_blocks=1,
            block_size=16,
            kv_cache_group_id=2,
        )
    qualified_hash = make_block_hash_with_group_id(
        cached_prefix_request.block_hashes[0], 2
    )

    assert namespace.uncache_if_duplicate(blocks[1])
    assert blocks[1].block_hash is None
    # The last copy keeps the key.
    assert not namespace.uncache_if_duplicate(blocks[0])
    assert namespace.cached_block_hash_to_block.get_all_blocks(qualified_hash) == [
        blocks[0]
    ]
    assert namespace.cached_block_count == 1
    # Uncached, the copy is the first block reused once freed.
    namespace.free_blocks(blocks[::-1])
    assert namespace.free_block_queue.get_all_free_blocks()[0] is blocks[1]


@pytest.mark.parametrize("group_ids", [[0, 2], [2, 4]])
@pytest.mark.parametrize("busy_index", [0, 1])
def test_cross_group_busy_cache_miss_does_not_mutate_pool(
    cached_prefix_request, group_ids, busy_index
):
    pool = make_pool(require_free_cache_hits=True)
    group_pools = [
        (
            pool
            if group_id == 0
            else pool.get_or_create_namespace(group_id, enable_caching=True)
        )
        for group_id in group_ids
    ]
    blocks = []
    for group_id, group_pool in zip(group_ids, group_pools, strict=True):
        block = group_pool.get_new_blocks(1)[0]
        group_pool.cache_full_blocks(
            request=cached_prefix_request,
            blocks=[block],
            num_cached_blocks=0,
            num_full_blocks=1,
            block_size=16,
            kv_cache_group_id=group_id,
        )
        blocks.append(block)
    pool.free_blocks([blocks[1 - busy_index]])
    block_hash = cached_prefix_request.block_hashes[0]
    free_before = [
        group_pool.free_block_queue.get_all_free_blocks() for group_pool in group_pools
    ]
    hashes_before = [block.block_hash for block in blocks]
    refs_before = [block.ref_cnt for block in blocks]
    pool.take_events()

    assert pool.get_cached_block(block_hash, group_ids) is None

    assert [block.ref_cnt for block in blocks] == refs_before
    assert [block.block_hash for block in blocks] == hashes_before
    assert [
        group_pool.free_block_queue.get_all_free_blocks() for group_pool in group_pools
    ] == free_before
    for group_id, group_pool, block in zip(group_ids, group_pools, blocks, strict=True):
        assert (
            group_pool.cached_block_hash_to_block.get_one_block(
                make_block_hash_with_group_id(block_hash, group_id)
            )
            is block
        )
        assert len(group_pool.cached_block_hash_to_block) == 1
        assert group_pool.cached_block_count == 1
        assert group_pool.cached_block_hashes_by_block == {}
    assert pool.take_events() == []

    pool.free_blocks([blocks[busy_index]])
    assert pool.get_cached_block(block_hash, group_ids) == blocks
    assert all(block.ref_cnt == 0 for block in blocks)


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


def _bundle_keys(pool, request, blocks, group_ids):
    """Register every sibling group's key for each page on one shared block."""
    for page, block in enumerate(blocks):
        for group_id in group_ids:
            pool.cache_full_blocks(request, blocks, page, page + 1, 16, group_id)


def _keys_on(pool, block):
    keys = set(pool.cached_block_hashes_by_block.get(block.block_id, ()))
    if block.block_hash is not None:
        keys.add(block.block_hash)
    return keys


def _assert_key_bookkeeping(pool):
    owners = {}
    for block in pool.blocks:
        for key in _keys_on(pool, block):
            assert pool.cached_block_hash_to_block.contain(key, block.block_id)
            owners.setdefault(key, set()).add(block.block_id)
    assert len(owners) == len(pool.cached_block_hash_to_block)
    assert pool.cached_block_count == sum(
        bool(_keys_on(pool, block)) for block in pool.blocks
    )


def test_relocate_block_keys_swaps_one_group_between_bundle_blocks():
    init_none_hash(sha256)
    request = Request(
        request_id="bundle",
        prompt_token_ids=list(range(32)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(16, sha256),
    )
    pool = make_pool()
    blocks = pool.get_new_blocks(2)
    _bundle_keys(pool, request, blocks, (0, 1, 2))
    a, b = blocks

    def key(page, group):
        return make_block_hash_with_group_id(request.block_hashes[page], group)

    # Group 0 registered first, so its keys are the blocks' primary keys.
    assert a.block_hash == key(0, 0) and b.block_hash == key(1, 0)

    moved = pool.relocate_block_keys([(key(0, 0), a, b), (key(1, 0), b, a)])

    assert moved == 2
    assert _keys_on(pool, a) == {key(1, 0), key(0, 1), key(0, 2)}
    assert _keys_on(pool, b) == {key(0, 0), key(1, 1), key(1, 2)}
    assert pool.get_cached_block(request.block_hashes[0], [0]) == [b]
    assert pool.get_cached_block(request.block_hashes[0], [1]) == [a]
    _assert_key_bookkeeping(pool)


def test_relocate_block_keys_into_an_unkeyed_block_and_skips_missing_keys():
    init_none_hash(sha256)
    request = Request(
        request_id="tail",
        prompt_token_ids=list(range(16)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(16, sha256),
    )
    pool = make_pool()
    full, partial = pool.get_new_blocks(2)
    _bundle_keys(pool, request, [full], (0, 1))
    key = make_block_hash_with_group_id(request.block_hashes[0], 0)
    count_before = pool.cached_block_count
    stale = make_block_hash_with_group_id(BlockHash(b"\x01" * 32), 0)

    moved = pool.relocate_block_keys([(key, full, partial), (stale, partial, full)])

    assert moved == 1
    assert _keys_on(pool, partial) == {key}
    assert partial.block_hash == key
    assert pool.cached_block_count == count_before + 1
    _assert_key_bookkeeping(pool)
    # The last key leaving a block takes it out of the cache residency count.
    other = make_block_hash_with_group_id(request.block_hashes[0], 1)
    pool.relocate_block_keys([(other, full, partial)])
    assert full.block_hash is None
    assert pool.cached_block_count == count_before
    _assert_key_bookkeeping(pool)


def test_evict_block_group_keys_spares_bundle_siblings():
    init_none_hash(sha256)
    request = Request(
        request_id="overwritten",
        prompt_token_ids=list(range(32)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(16, sha256),
    )
    pool = make_pool()
    blocks = pool.get_new_blocks(2)
    _bundle_keys(pool, request, blocks, (0, 1, 2))
    a, b = blocks
    pool.take_events()
    count_before = pool.cached_block_count

    def key(page, group):
        return make_block_hash_with_group_id(request.block_hashes[page], group)

    # Group 0 holds the primary key, so a sibling key is promoted in its place.
    assert pool.evict_block_group_keys(a.block_id, 0)
    assert _keys_on(pool, a) == {key(0, 1), key(0, 2)}
    assert a.block_hash in (key(0, 1), key(0, 2))
    assert _keys_on(pool, b) == {key(1, 0), key(1, 1), key(1, 2)}
    assert pool.get_cached_block(request.block_hashes[0], [0]) is None
    assert pool.get_cached_block(request.block_hashes[0], [1, 2]) == [a, a]
    [event] = pool.take_events()
    assert event.group_idx == 0
    _assert_key_bookkeeping(pool)

    assert not pool.evict_block_group_keys(a.block_id, 0)
    assert pool.take_events() == []
    assert pool.evict_block_group_keys(a.block_id, 2)
    assert pool.evict_block_group_keys(a.block_id, 1)
    assert a.block_hash is None
    assert pool.cached_block_count == count_before - 1
    _assert_key_bookkeeping(pool)
