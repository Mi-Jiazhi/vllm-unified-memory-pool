# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Bundle allocation seen through the partial-residency managers.

The point of the bundle is that a request's CSA footprint scales with its
resident page count, not with the layer count. These tests assert that
property against the real manager allocation paths rather than the allocator
alone.
"""

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    PartialResidencyManager,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.request import Request
from vllm.v1.unified_kv.bundle_allocator import C4ABundleAllocator
from vllm.v1.unified_kv.policy import UnifiedKVGroupPolicy

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 4
NUM_LAYERS = 21
PROMPT_TOKENS = 40  # 10 logical pages
NUM_PAGES = PROMPT_TOKENS // BLOCK_SIZE


def _spec() -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )


def _policy(
    group_id: int,
    *,
    warm_policy: str,
    page_ratio: float | None,
    token_buffer_blocks: int = 0,
):
    layer = f"layer{group_id}"
    return UnifiedKVGroupPolicy(
        group_id=group_id,
        layer_names=(layer,),
        enabled_layer_names=(layer,),
        dry_run=True,
        warm_policy=warm_policy,
        local_page_ratio=page_ratio,
        token_buffer_blocks=token_buffer_blocks,
    )


def _bundle_managers(
    num_layers: int = NUM_LAYERS,
    *,
    num_gpu_blocks: int = 512,
    warm_policy: str = "all",
    page_ratio: float | None = None,
    token_buffer_blocks: int = 0,
):
    pool = BlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=False,
        hash_block_size=BLOCK_SIZE,
    )
    allocator = C4ABundleAllocator(pool)
    managers = [
        PartialResidencyManager(
            _spec(),
            unified_kv_policy=_policy(
                group_id,
                warm_policy=warm_policy,
                page_ratio=page_ratio,
                token_buffer_blocks=token_buffer_blocks,
            ),
            block_pool=pool,
            bundle_allocator=allocator,
            enable_caching=False,
            kv_cache_group_id=group_id,
            scheduler_block_size=BLOCK_SIZE,
        )
        for group_id in range(num_layers)
    ]
    return pool, allocator, managers


def _namespace_managers(num_layers: int = NUM_LAYERS, num_gpu_blocks: int = 512):
    """The pre-bundle arrangement: one namespace pool per layer."""
    pool = BlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=False,
        hash_block_size=BLOCK_SIZE,
    )
    managers = [
        PartialResidencyManager(
            _spec(),
            unified_kv_policy=_policy(group_id, warm_policy="all", page_ratio=None),
            block_pool=pool.get_or_create_namespace(group_id),
            enable_caching=False,
            kv_cache_group_id=group_id,
            scheduler_block_size=BLOCK_SIZE,
        )
        for group_id in range(num_layers)
    ]
    return pool, managers


def _full_transfer_managers(
    num_layers: int = NUM_LAYERS,
    num_gpu_blocks: int = 512,
    *,
    enable_caching=False,
    require_free_cache_hits=False,
):
    """The producer arrangement: bundle allocator, but full-transfer managers.

    ``get_manager_for_kv_cache_spec`` only builds a ``PartialResidencyManager``
    when the group policy's transfer mode is "partial", and the producer pins
    that to "full" (``vllm/v1/unified_kv/policy.py``). Its CSA groups therefore
    run a plain ``FullAttentionManager`` no matter which pool they are given.
    """
    pool = BlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=enable_caching,
        hash_block_size=BLOCK_SIZE,
        require_free_cache_hits=require_free_cache_hits,
    )
    allocator = C4ABundleAllocator(pool)
    managers = [
        FullAttentionManager(
            _spec(),
            block_pool=pool,
            bundle_allocator=allocator,
            enable_caching=enable_caching,
            kv_cache_group_id=group_id,
            scheduler_block_size=BLOCK_SIZE,
        )
        for group_id in range(num_layers)
    ]
    return pool, allocator, managers


def _allocate_prompt(manager, request_id: str = "req"):
    manager.add_local_computed_blocks(request_id, [], 0, PROMPT_TOKENS)
    manager.allocate_external_computed_blocks(request_id, 0, PROMPT_TOKENS)


def _table(manager, request_id: str = "req"):
    return [block.block_id for block in manager.req_to_blocks[request_id]]


def test_every_layer_lands_on_the_same_blocks():
    _, _, managers = _bundle_managers()
    for manager in managers:
        _allocate_prompt(manager)

    reference = _table(managers[0])
    assert len(reference) == NUM_PAGES
    for manager in managers[1:]:
        assert _table(manager) == reference


def test_footprint_scales_with_pages_not_layers():
    """The whole point: 21 layers cost w blocks, not 21 * w."""
    pool, _, managers = _bundle_managers()
    free_before = pool.get_num_free_blocks()
    for manager in managers:
        _allocate_prompt(manager)
    bundled_used = free_before - pool.get_num_free_blocks()

    ns_pool, ns_managers = _namespace_managers()
    namespaces = [ns_pool.get_or_create_namespace(i) for i in range(NUM_LAYERS)]
    ns_free_before = [ns.get_num_free_blocks() for ns in namespaces]
    for manager in ns_managers:
        _allocate_prompt(manager)
    namespace_used = sum(
        before - ns.get_num_free_blocks()
        for before, ns in zip(ns_free_before, namespaces, strict=True)
    )

    assert bundled_used == NUM_PAGES
    assert namespace_used == NUM_LAYERS * NUM_PAGES
    assert bundled_used * NUM_LAYERS == namespace_used


def test_each_bundle_block_is_referenced_once_per_layer():
    _, allocator, managers = _bundle_managers()
    for manager in managers:
        _allocate_prompt(manager)

    for index, block in enumerate(managers[0].req_to_blocks["req"]):
        assert allocator.occupancy("req", index) == NUM_LAYERS
        assert block.ref_cnt == NUM_LAYERS


def test_decode_growth_stays_bundled():
    """Pages appended during decode share blocks too."""
    pool, allocator, managers = _bundle_managers()
    for manager in managers:
        _allocate_prompt(manager)
    free_after_prompt = pool.get_num_free_blocks()

    for manager in managers:
        manager.allocate_new_blocks("req", PROMPT_TOKENS + BLOCK_SIZE, 0)

    assert pool.get_num_free_blocks() == free_after_prompt - 1
    reference = _table(managers[0])
    assert len(reference) == NUM_PAGES + 1
    for manager in managers[1:]:
        assert _table(manager) == reference


def test_producer_prefix_hit_installs_into_the_bundle():
    """A producer APC hit keeps the bundle pairing intact.

    The hit blocks ARE the request's leading bundle pages: every group's
    table starts with them, and the suffix allocation continues from the
    advanced cursor instead of re-issuing those indices.
    """
    pool, allocator, managers = _full_transfer_managers(
        num_layers=3, enable_caching=True
    )
    # Pool-owned blocks (ref_cnt 0) behave like cache-hit candidates.
    hits = pool.get_new_blocks(2)
    pool.free_blocks(list(reversed(hits)))
    hit_tokens = 2 * BLOCK_SIZE

    for manager in managers:
        manager.add_local_computed_blocks("B", hits, hit_tokens, 0)

    for manager in managers:
        assert [b.block_id for b in manager.req_to_blocks["B"]] == [
            b.block_id for b in hits
        ]
    for index in range(2):
        assert allocator.occupancy("B", index) == 3

    # Suffix allocation continues from bundle index 2 in every group.
    for manager in managers:
        manager.allocate_new_blocks("B", PROMPT_TOKENS, 0)
    tables = [_table(manager, "B") for manager in managers]
    assert all(t[:2] == [b.block_id for b in hits] for t in tables)
    assert tables[0] == tables[1] == tables[2]
    assert len(tables[0]) == NUM_PAGES
    assert allocator.bundle_size("B") == NUM_PAGES
    # The hit pages are shared by all three groups; each holds one ref.
    assert [hit.ref_cnt for hit in hits] == [3, 3]


def test_producer_cached_bundle_is_reused_only_after_last_sibling_frees():
    init_none_hash(sha256)
    pool, allocator, managers = _full_transfer_managers(
        num_layers=3,
        num_gpu_blocks=32,
        enable_caching=True,
        require_free_cache_hits=True,
    )
    seed, request_a, request_b = [
        Request(
            request_id=request_id,
            prompt_token_ids=list(range(num_tokens)),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            cache_salt="shared-bundle-prefix",
            block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
        )
        for request_id, num_tokens in (
            ("seed", 2 * BLOCK_SIZE),
            ("A", PROMPT_TOKENS),
            ("B", PROMPT_TOKENS),
        )
    ]
    hit_tokens = seed.num_prompt_tokens
    group_ids = [manager.kv_cache_group_id for manager in managers]
    free_before = pool.get_num_free_blocks()
    for manager in managers:
        manager.allocate_new_blocks(seed.request_id, hit_tokens, hit_tokens)
        manager.cache_blocks(seed, hit_tokens)
    cached_blocks = list(managers[0].req_to_blocks[seed.request_id])
    assert len(pool.cached_block_hash_to_block) == 2 * len(managers)
    for manager in managers:
        manager.free(seed.request_id)
    assert pool.get_num_free_blocks() == free_before
    assert all(block.ref_cnt == 0 for block in cached_blocks)

    def find_hits(request):
        return FullAttentionManager.find_longest_cache_hit(
            block_hashes=request.block_hashes,
            max_length=request.num_prompt_tokens - 1,
            kv_cache_group_ids=group_ids,
            block_pool=pool,
            kv_cache_spec=_spec(),
            drop_eagle_block=False,
            alignment_tokens=BLOCK_SIZE,
        )

    # Resolve every group before the first sibling touches any physical block.
    hits_a = find_hits(request_a)
    assert hits_a == tuple(cached_blocks for _ in managers)
    assert all(block.ref_cnt == 0 for block in cached_blocks)
    assert pool.get_num_free_blocks() == free_before
    for installed_count, (manager, hits) in enumerate(
        zip(managers, hits_a, strict=True), start=1
    ):
        manager.add_local_computed_blocks(request_a.request_id, hits, hit_tokens, 0)
        assert all(block.ref_cnt == installed_count for block in cached_blocks)
        # Later siblings may install their saved hits, but no new request may hit.
        assert find_hits(request_b) == tuple([] for _ in managers)
    assert pool.get_num_free_blocks() == free_before - len(cached_blocks)
    for index in range(len(cached_blocks)):
        assert allocator.occupancy(request_a.request_id, index) == len(managers)

    for freed_count, manager in enumerate(managers[:-1], start=1):
        manager.free(request_a.request_id)
        remaining = len(managers) - freed_count
        assert all(block.ref_cnt == remaining for block in cached_blocks)
        assert find_hits(request_b) == tuple([] for _ in managers)
        assert pool.get_num_free_blocks() == free_before - len(cached_blocks)
        assert len(pool.cached_block_hash_to_block) == 2 * len(managers)

    managers[-1].free(request_a.request_id)
    assert allocator.bundle_size(request_a.request_id) == 0
    assert pool.get_num_free_blocks() == free_before
    hits_b = find_hits(request_b)
    assert hits_b == hits_a
    assert all(block.ref_cnt == 0 for block in cached_blocks)
    for manager, hits in zip(managers, hits_b, strict=True):
        manager.add_local_computed_blocks(request_b.request_id, hits, hit_tokens, 0)
    for manager in managers:
        manager.allocate_new_blocks(request_b.request_id, PROMPT_TOKENS, 0)

    tables = [_table(manager, request_b.request_id) for manager in managers]
    assert tables[0] == tables[1] == tables[2]
    assert tables[0][:2] == [block.block_id for block in cached_blocks]
    assert len(tables[0]) == len(set(tables[0])) == NUM_PAGES
    assert allocator.bundle_size(request_b.request_id) == NUM_PAGES
    assert pool.get_num_free_blocks() == free_before - NUM_PAGES
    for index, block in enumerate(managers[0].req_to_blocks[request_b.request_id]):
        assert allocator.occupancy(request_b.request_id, index) == len(managers)
        assert block.ref_cnt == len(managers)
    for manager in managers:
        manager.free(request_b.request_id)
    assert pool.get_num_free_blocks() == free_before
    assert allocator.bundle_size(request_b.request_id) == 0


def test_freeing_every_layer_returns_the_whole_bundle():
    pool, allocator, managers = _bundle_managers()
    free_before = pool.get_num_free_blocks()
    for manager in managers:
        _allocate_prompt(manager)

    for position, manager in enumerate(managers):
        manager.free("req")
        remaining = NUM_LAYERS - 1 - position
        if remaining:
            # Blocks stay out of the pool until their last slot empties.
            assert pool.get_num_free_blocks() == free_before - NUM_PAGES

    assert pool.get_num_free_blocks() == free_before
    assert allocator.bundle_size("req") == 0


def test_partial_warm_sets_still_share_blocks():
    """Layers select different pages; the k-th selection still shares a block."""
    _, allocator, managers = _bundle_managers(
        num_layers=3, warm_policy="score_topk", page_ratio=0.4
    )
    warm_sets = [(0, 1, 5, 9), (2, 3, 4, 8), (1, 4, 6, 7)]
    for manager, pages in zip(managers, warm_sets, strict=True):
        manager.set_static_warm_pages("req", pages, logical_page_count=NUM_PAGES)
        _allocate_prompt(manager)

    tables = [_table(manager) for manager in managers]
    for k in range(len(warm_sets[0])):
        # Layer L's k-th warm page occupies bundle block k.
        block_ids = {
            table[pages[k]] for table, pages in zip(tables, warm_sets, strict=True)
        }
        assert len(block_ids) == 1, f"k={k} must be one shared block"
        assert allocator.occupancy("req", k) == 3


def test_release_frees_a_bundle_block_only_after_the_last_layer():
    pool, allocator, managers = _bundle_managers(num_layers=3)
    for manager in managers:
        _allocate_prompt(manager)
    free_before = pool.get_num_free_blocks()

    managers[0].release_logical_pages("req", [2])
    assert pool.get_num_free_blocks() == free_before
    assert allocator.occupancy("req", 2) == 2

    managers[1].release_logical_pages("req", [2])
    managers[2].release_logical_pages("req", [2])
    assert allocator.occupancy("req", 2) == 0
    assert pool.get_num_free_blocks() == free_before + 1


def test_csa_and_main_blocks_never_collide():
    """The two regions overlap in bytes; disjoint block ids is what saves us.

    A block belongs to exactly one region for its lifetime, so the CSA layers
    and the main groups must never hold the same block id at the same time.
    That only holds because both draw from a single free list.
    """
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    pool, _, managers = _bundle_managers(num_layers=3, num_gpu_blocks=64)
    main = FullAttentionManager(
        _spec(),
        block_pool=pool,
        enable_caching=False,
        kv_cache_group_id=99,
        scheduler_block_size=BLOCK_SIZE,
    )

    for manager in managers:
        _allocate_prompt(manager)
    main.allocate_new_blocks("req", PROMPT_TOKENS, 0)

    csa_ids = {block.block_id for block in managers[0].req_to_blocks["req"]}
    main_ids = {block.block_id for block in main.req_to_blocks["req"]}
    assert csa_ids and main_ids
    assert not (csa_ids & main_ids), "overlapping regions must not share a block"


@pytest.mark.parametrize(
    ("label", "region_base", "stride"),
    [
        # Consumer: the CSA slots own a region, whose offsets restart at 0,
        # and the block is as wide as the widest region.
        ("consumer_multi_region", 0, 216000),
        # Producer today: one region holds every slot, so the CSA slots follow
        # the 20x1728 window and 21x8640 indexer slots and the block is their
        # sum. Peer fetch addresses both with the same flat formula, so both
        # have to tile.
        ("producer_single_region", 20 * 1728 + 21 * 8640, 608832),
    ],
)
def test_layer_views_tile_their_region_without_overlap(label, region_base, stride):
    """Layer L reads at ``base + L * page_size`` with the shared stride.

    This mirrors the worker's per-layer strided view construction, which is
    also what the peer-fetch copy engine reproduces as
    ``block_id * frame_stride_bytes + layer_offsets[L]``: the block stride is
    common to every layer and the region-local offset separates them, so two
    layers of one region can never read the same bytes. Both packed geometries
    in production have to satisfy it, because the producer and the consumer
    size their blocks independently.
    """
    page_size = 9792
    num_blocks = 4
    offsets = [region_base + layer * page_size for layer in range(NUM_LAYERS)]
    assert offsets[-1] + page_size <= stride, label

    seen: dict[int, tuple[int, int]] = {}
    for block in range(num_blocks):
        for layer, offset in enumerate(offsets):
            start = block * stride + offset
            for byte in (start, start + page_size - 1):
                assert byte not in seen, (
                    f"layer {layer} block {block} overlaps {seen.get(byte)}"
                )
                seen[byte] = (layer, block)


def test_full_transfer_layers_also_share_the_bundle_blocks():
    """A bundled group must bundle whichever manager type it runs.

    Handing the allocator to the manager is not enough on its own: the
    coordinator drops a bundled group's namespace pool, so if the manager then
    allocates straight from the shared pool the layers stop sharing blocks and
    the CSA footprint goes back to scaling with the layer count -- while the
    CSA slots still sit in a region that overlaps the main one. This is the
    producer's arrangement, and it is what the symmetric-layout experiment
    (``REPORT_universal_block_session.md`` §7, "方案 A") ran into.
    """
    pool, _, managers = _full_transfer_managers()
    free_before = pool.get_num_free_blocks()
    for manager in managers:
        manager.allocate_new_blocks("req", PROMPT_TOKENS, PROMPT_TOKENS)

    reference = _table(managers[0])
    assert len(reference) == NUM_PAGES
    for manager in managers[1:]:
        assert _table(manager) == reference
    assert pool.get_num_free_blocks() == free_before - NUM_PAGES


TOKBUF_BLOCKS = 2


def _tokbuf_managers(num_layers: int = NUM_LAYERS, **kwargs):
    return _bundle_managers(num_layers, token_buffer_blocks=TOKBUF_BLOCKS, **kwargs)


def _tokbuf_ids(manager, request_id: str = "req"):
    return manager.get_tokbuf_block_ids(request_id)


def test_token_buffer_blocks_are_shared_and_outside_the_table():
    pool, allocator, managers = _tokbuf_managers()
    free_before = pool.get_num_free_blocks()
    for manager in managers:
        _allocate_prompt(manager)

    reference = _tokbuf_ids(managers[0])
    assert reference is not None and len(reference) == TOKBUF_BLOCKS
    for manager in managers[1:]:
        assert _tokbuf_ids(manager) == reference
    # The logical table still maps only logical pages.
    assert not set(reference) & set(_table(managers[0]))
    assert len(_table(managers[0])) == NUM_PAGES
    assert pool.get_num_free_blocks() == free_before - NUM_PAGES - TOKBUF_BLOCKS
    for block in managers[0].req_to_tokbuf_blocks["req"]:
        assert block.ref_cnt == NUM_LAYERS


def test_token_buffer_blocks_are_counted_at_admission():
    _, _, managers = _tokbuf_managers(num_layers=1)
    manager = managers[0]
    # External prompt: warm pages plus the buffer.
    assert (
        manager.get_num_blocks_to_allocate("req", PROMPT_TOKENS, [], PROMPT_TOKENS, 0)
        == NUM_PAGES + TOKBUF_BLOCKS
    )
    # No computed prompt: nothing triggers the buffer allocation.
    assert (
        manager.get_num_blocks_to_allocate("req", PROMPT_TOKENS, [], 0, 0) == NUM_PAGES
    )
    _allocate_prompt(manager)
    assert (
        manager.get_num_blocks_to_allocate("req", PROMPT_TOKENS + BLOCK_SIZE, [], 0, 0)
        == 1
    )


def test_token_buffer_blocks_return_with_the_request():
    pool, allocator, managers = _tokbuf_managers()
    free_before = pool.get_num_free_blocks()
    for manager in managers:
        _allocate_prompt(manager)
    for manager in managers:
        manager.free("req")
        assert _tokbuf_ids(manager) is None
    assert pool.get_num_free_blocks() == free_before
    assert allocator.bundle_size("req") == 0


def test_decode_growth_after_token_buffer_stays_bundled():
    pool, _, managers = _tokbuf_managers(
        num_layers=3, warm_policy="score_topk", page_ratio=0.4
    )
    warm_sets = [(0, 1, 5, 9), (2, 3, 4, 8), (1, 4, 6, 7)]
    for manager, pages in zip(managers, warm_sets, strict=True):
        manager.set_static_warm_pages("req", pages, logical_page_count=NUM_PAGES)
        _allocate_prompt(manager)
    assert (
        _tokbuf_ids(managers[0]) == _tokbuf_ids(managers[1]) == _tokbuf_ids(managers[2])
    )
    for manager in managers:
        manager.allocate_new_blocks("req", PROMPT_TOKENS + BLOCK_SIZE, 0)
    tails = {_table(manager)[-1] for manager in managers}
    assert len(tails) == 1
    assert not tails & set(_tokbuf_ids(managers[0]))


def test_token_buffer_blocks_count_as_held_and_return_after_preemption():
    from types import SimpleNamespace

    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator

    pool, allocator, managers = _tokbuf_managers(num_layers=3)
    coordinator = SimpleNamespace(single_type_managers=managers)
    free_before = pool.get_num_free_blocks()
    for manager in managers:
        _allocate_prompt(manager)
    assert KVCacheCoordinator.get_num_held_blocks_by_pool(coordinator, "req") == {
        None: NUM_PAGES + TOKBUF_BLOCKS
    }

    # Preemption frees the request through the same path as completion.
    for manager in managers:
        manager.free("req")
    assert KVCacheCoordinator.get_num_held_blocks_by_pool(coordinator, "req") == {}
    assert pool.get_num_free_blocks() == free_before

    # Resumption allocates a fresh, still layer-aligned buffer.
    for manager in managers:
        _allocate_prompt(manager)
    resumed = [_tokbuf_ids(manager) for manager in managers]
    assert resumed[0] is not None and resumed.count(resumed[0]) == 3
    assert allocator.occupancy("req", NUM_PAGES) == 3


def test_kv_cache_manager_returns_one_tokbuf_list_and_rejects_misalignment():
    from types import SimpleNamespace

    from vllm.v1.core.kv_cache_manager import KVCacheManager

    _, _, managers = _tokbuf_managers(num_layers=3)
    kv_manager = KVCacheManager.__new__(KVCacheManager)
    kv_manager.coordinator = SimpleNamespace(single_type_managers=managers)
    assert kv_manager.get_unified_kv_tokbuf_block_ids("req") is None

    for manager in managers:
        _allocate_prompt(manager)
    assert kv_manager.get_unified_kv_tokbuf_block_ids("req") == _tokbuf_ids(managers[0])

    managers[2].req_to_tokbuf_blocks["req"] = list(
        reversed(managers[2].req_to_tokbuf_blocks["req"])
    )
    with pytest.raises(RuntimeError, match="differ across CSA layers"):
        kv_manager.get_unified_kv_tokbuf_block_ids("req")


def test_bundle_manager_rejects_a_namespace_pool():
    """A namespace free list would alias the overlapping region's bytes."""
    pool = BlockPool(
        num_gpu_blocks=64, enable_caching=False, hash_block_size=BLOCK_SIZE
    )
    with pytest.raises(ValueError, match="shared block pool"):
        PartialResidencyManager(
            _spec(),
            unified_kv_policy=_policy(0, warm_policy="all", page_ratio=None),
            block_pool=pool.get_or_create_namespace(0),
            bundle_allocator=C4ABundleAllocator(pool),
            enable_caching=False,
            kv_cache_group_id=0,
            scheduler_block_size=BLOCK_SIZE,
        )
