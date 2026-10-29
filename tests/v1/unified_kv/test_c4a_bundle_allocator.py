# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Bundle allocation for the partial-residency CSA layers."""

import pytest

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.unified_kv.bundle_allocator import (
    BundleConsistencyError,
    C4ABundleAllocator,
)

NUM_LAYERS = 21


def make_allocator(num_gpu_blocks: int = 64):
    pool = BlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=False,
        hash_block_size=4,
    )
    return pool, C4ABundleAllocator(pool)


def ids(blocks):
    return [block.block_id for block in blocks]


def test_layers_in_lockstep_share_the_same_blocks():
    """The k-th page of every layer must land in bundle block k."""
    _, allocator = make_allocator()

    first = allocator.acquire("req", 0, 5)
    for namespace_id in range(1, NUM_LAYERS):
        assert ids(allocator.acquire("req", namespace_id, 5)) == ids(first)

    assert allocator.bundle_size("req") == 5
    assert len(set(ids(first))) == 5, "bundle indices must map to distinct blocks"
    for index in range(5):
        assert allocator.occupancy("req", index) == NUM_LAYERS


def test_occupancy_is_the_pool_reference_count():
    """One occupied slot is exactly one pool reference."""
    _, allocator = make_allocator()

    blocks = allocator.acquire("req", 0, 3)
    assert [block.ref_cnt for block in blocks] == [1, 1, 1]

    for namespace_id in range(1, NUM_LAYERS):
        allocator.acquire("req", namespace_id, 3)
    assert [block.ref_cnt for block in blocks] == [NUM_LAYERS] * 3


def test_a_layer_never_receives_the_same_block_twice():
    """A block holds at most one page per layer, so slots stay unique."""
    _, allocator = make_allocator()

    first = allocator.acquire("req", 0, 2)
    second = allocator.acquire("req", 0, 2)

    assert not set(ids(first)) & set(ids(second))
    assert allocator.bundle_size("req") == 4


def test_pairing_is_positional_not_gap_filling():
    """A lagging layer keeps its own index sequence; it must not fill gaps.

    The consumer's page-to-block pairing has to match the order the producer
    built its warm set in, so index k must always mean "the layer's k-th
    page" -- never "the lowest block this layer has not taken yet".
    """
    _, allocator = make_allocator()

    ahead = allocator.acquire("req", 0, 4)
    behind = allocator.acquire("req", 1, 2)

    # The lagging layer takes indices 0 and 1, the same ones its sibling did.
    assert ids(behind) == ids(ahead)[:2]
    assert allocator.bundle_size("req") == 4
    assert [allocator.occupancy("req", i) for i in range(4)] == [2, 2, 1, 1]

    # Catching up continues from its own cursor, so index 2 and 3 -- the same
    # blocks the sibling put its 3rd and 4th pages in.
    assert ids(allocator.acquire("req", 1, 2)) == ids(ahead)[2:]
    assert allocator.bundle_size("req") == 4


def test_acquire_order_does_not_change_the_pairing():
    """Interleaving the layers' acquisitions must not change the outcome."""
    _, lockstep = make_allocator()
    for namespace_id in range(3):
        lockstep.acquire("req", namespace_id, 3)
    lockstep_ids = [
        [lockstep.blocks_for(namespace_id) for namespace_id in range(3)]
    ]

    _, interleaved = make_allocator()
    for _ in range(3):
        for namespace_id in range(3):
            interleaved.acquire("req", namespace_id, 1)
    interleaved_ids = [
        [interleaved.blocks_for(namespace_id) for namespace_id in range(3)]
    ]

    assert lockstep_ids == interleaved_ids


def test_block_returns_to_the_pool_only_when_its_last_slot_empties():
    """Refcount reaching zero is what releases a bundle block."""
    pool, allocator = make_allocator()

    blocks = [allocator.acquire("req", ns, 1)[0] for ns in range(NUM_LAYERS)]
    block = blocks[0]
    assert all(other is block for other in blocks)

    free_before = pool.get_num_free_blocks()
    for namespace_id in range(NUM_LAYERS - 1):
        allocator.release("req", namespace_id, [block])
        pool.free_blocks([block])
        assert pool.get_num_free_blocks() == free_before
        assert block.ref_cnt == NUM_LAYERS - 1 - namespace_id

    allocator.release("req", NUM_LAYERS - 1, [block])
    pool.free_blocks([block])
    assert block.ref_cnt == 0
    assert pool.get_num_free_blocks() == free_before + 1


def test_a_fully_released_index_is_reallocated_not_resurrected():
    """A freed block is back in the pool; the bundle must not touch it.

    The cursor is monotonic, so the next acquire takes a fresh index rather
    than reusing the released one -- reuse would make the pairing depend on
    release timing.
    """
    pool, allocator = make_allocator()

    block = allocator.acquire("req", 0, 1)[0]
    allocator.release("req", 0, [block])
    pool.free_blocks([block])
    assert block.ref_cnt == 0
    assert allocator.occupancy("req", 0) == 0

    again = allocator.acquire("req", 0, 1)[0]
    assert again.ref_cnt == 1
    assert allocator.occupancy("req", 1) == 1


def test_free_request_drops_every_slot_the_layer_held():
    pool, allocator = make_allocator()

    for namespace_id in range(NUM_LAYERS):
        allocator.acquire("req", namespace_id, 3)
    blocks = [allocator.acquire("other", 0, 1)[0]]

    for namespace_id in range(NUM_LAYERS):
        allocator.free_request("req", namespace_id)
    assert allocator.bundle_size("req") == 0
    # An unrelated request keeps its own bundle.
    assert allocator.bundle_size("other") == 1
    assert blocks[0].ref_cnt == 1


def test_release_ignores_blocks_the_bundle_never_handed_out():
    """Admission installs pick their own free target; that is not a bundle block."""
    pool, allocator = make_allocator()

    bundled = allocator.acquire("req", 0, 1)[0]
    foreign = pool.get_new_blocks(1)[0]
    assert foreign is not bundled

    allocator.release("req", 0, [foreign])
    assert allocator.occupancy("req", 0) == 1


def test_bypassed_release_fails_closed():
    """Occupancy drifting from the refcount must raise, not hand out bytes."""
    pool, allocator = make_allocator()

    block = allocator.acquire("req", 0, 1)[0]
    # Simulate a release path that forgot to notify the allocator.
    pool.free_blocks([block])

    with pytest.raises(BundleConsistencyError):
        allocator.acquire("req", 1, 1)


def test_acquire_of_zero_blocks_is_a_noop():
    _, allocator = make_allocator()
    assert allocator.acquire("req", 0, 0) == []
    assert allocator.bundle_size("req") == 0


def make_cached_pool(num_gpu_blocks: int = 64):
    """A pool with caching on, mirroring producer APC configuration."""
    return BlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=True,
        hash_block_size=4,
    )


def test_install_hit_blocks_takes_the_leading_indices():
    """Hit blocks are the request's first bundle pages; acquire continues."""
    pool = make_cached_pool()
    allocator = C4ABundleAllocator(pool)

    # Blocks freed with their content alive (ref_cnt 0, pool-owned) behave
    # like cache-hit candidates.
    hits = pool.get_new_blocks(3)
    pool.free_blocks(list(reversed(hits)))

    installed = allocator.install_hit_blocks("req", 0, hits)
    assert ids(installed) == ids(hits)
    assert allocator.bundle_size("req") == 3
    assert [allocator.occupancy("req", i) for i in range(3)] == [1, 1, 1]
    # Eviction candidates left the free queue on touch.
    assert all(block.ref_cnt == 1 for block in hits)

    # Acquire continues from the advanced cursor, never re-issuing index 0..2.
    fresh = allocator.acquire("req", 0, 2)
    assert not set(ids(fresh)) & set(ids(hits))
    assert allocator.bundle_size("req") == 5


def test_install_hit_blocks_siblings_must_agree_on_the_block():
    """Every sibling resolves the same prefix hit to the same physical block."""
    pool = make_cached_pool()
    allocator = C4ABundleAllocator(pool)

    hits = pool.get_new_blocks(2)
    pool.free_blocks(list(reversed(hits)))

    for namespace_id in range(NUM_LAYERS):
        assert ids(allocator.install_hit_blocks("req", namespace_id, hits)) == ids(
            hits
        )
    assert [hit.ref_cnt for hit in hits] == [NUM_LAYERS] * 2
    for index in range(2):
        assert allocator.occupancy("req", index) == NUM_LAYERS

    # A sibling whose hash chain resolves to a different block must fail
    # closed instead of pairing two layers onto different bytes.
    divergent = pool.get_new_blocks(1)
    pool.free_blocks(list(reversed(hits[1:])))  # keep hits[0] untouched
    with pytest.raises(BundleConsistencyError, match="diverged"):
        allocator.install_hit_blocks("req", NUM_LAYERS, [hits[0], divergent[0]])


def test_install_hit_blocks_sharable_across_requests():
    """Concurrent requests hitting the same prefix share blocks legitimately.

    The bundle occupancy counts one request's layers; the pool refcount counts
    every request's, so install must not assert their equality (unlike
    acquire's exclusive-block invariant).
    """
    pool = make_cached_pool()
    allocator = C4ABundleAllocator(pool)

    hits = pool.get_new_blocks(2)
    pool.free_blocks(list(reversed(hits)))

    for namespace_id in range(NUM_LAYERS):
        allocator.install_hit_blocks("req1", namespace_id, hits)
    for namespace_id in range(NUM_LAYERS):
        allocator.install_hit_blocks("req2", namespace_id, hits)
    assert [hit.ref_cnt for hit in hits] == [2 * NUM_LAYERS] * 2
    assert allocator.occupancy("req1", 0) == NUM_LAYERS
    assert allocator.occupancy("req2", 0) == NUM_LAYERS

    # Freeing one request leaves the other fully intact. The manager frees
    # once per group (each group's block list holds the shared block once).
    for namespace_id in range(NUM_LAYERS):
        allocator.free_request("req1", namespace_id)
        pool.free_blocks(list(reversed(hits)))
    assert [hit.ref_cnt for hit in hits] == [NUM_LAYERS] * 2
    assert allocator.occupancy("req2", 0) == NUM_LAYERS


def test_install_hit_blocks_skips_nulls_without_consuming_an_index():
    pool = make_cached_pool()
    allocator = C4ABundleAllocator(pool)

    hits = pool.get_new_blocks(2)
    pool.free_blocks(list(reversed(hits)))
    null = pool.null_block

    installed = allocator.install_hit_blocks("req", 0, [hits[0], null, hits[1]])
    assert ids(installed) == ids(hits)
    assert allocator.bundle_size("req") == 2


def make_external_allocator(num_gpu_blocks: int = 64):
    pool = BlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=False,
        hash_block_size=4,
    )
    return pool, C4ABundleAllocator(pool, external_hits=True)


def test_external_hits_may_differ_per_layer_and_cursor_starts_after_them():
    """A permuted prefix resolves page k to a different block in each layer."""
    pool, allocator = make_external_allocator()
    hits = pool.get_new_blocks(4)
    pool.free_blocks(hits)
    rows = {0: [hits[0], hits[1]], 1: [hits[2], hits[0]], 2: [hits[1], hits[3]]}

    for namespace_id, row in rows.items():
        assert allocator.install_hit_blocks("req", namespace_id, row) == row
    assert allocator.hit_prefix("req") == 2
    assert [block.ref_cnt for block in hits] == [2, 2, 1, 1]

    suffixes = [allocator.acquire("req", ns, 3) for ns in rows]
    assert ids(suffixes[0]) == ids(suffixes[1]) == ids(suffixes[2])
    assert not set(ids(suffixes[0])) & set(ids(hits))
    assert allocator.bundle_size("req") == 5
    for index in range(2):
        assert allocator.occupancy("req", index) == 0
    for index in range(2, 5):
        assert allocator.occupancy("req", index) == 3


def test_external_hits_require_equal_lengths_across_siblings():
    pool, allocator = make_external_allocator()
    hits = pool.get_new_blocks(2)
    pool.free_blocks(hits)
    allocator.install_hit_blocks("req", 0, hits)

    with pytest.raises(BundleConsistencyError, match="sibling hit 2"):
        allocator.install_hit_blocks("req", 1, hits[:1])


def test_external_hit_blocks_are_ignored_by_release_and_free():
    """The pool refcount, not the bundle, accounts for hit blocks."""
    pool, allocator = make_external_allocator()
    hits = pool.get_new_blocks(1)
    pool.free_blocks(hits)
    for namespace_id in range(2):
        allocator.install_hit_blocks("req", namespace_id, hits)
        allocator.acquire("req", namespace_id, 1)

    allocator.release("req", 0, hits)
    assert hits[0].ref_cnt == 2
    for namespace_id in range(2):
        allocator.free_request("req", namespace_id)
    assert allocator.bundle_size("req") == 0
