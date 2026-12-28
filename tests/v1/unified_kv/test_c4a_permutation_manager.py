# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Producer C4A permutation against the real producer KV cache manager.

The tests model each (group, block) slot's bytes as the logical page it holds,
move them the way the worker would, and check that block tables, prefix-cache
keys and bundle bookkeeping keep naming the right bytes.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.unified_kv.c4a_permutation import (
    C4APermutationMismatch,
    C4APermuteSpec,
    plan_c4a_permutation,
)
from vllm.v1.unified_kv.config import UnifiedKVConfig
from vllm.v1.unified_kv.policy import UnifiedKVPolicyMap

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 64
NUM_LAYERS = 5
C4A_GROUPS = tuple(range(NUM_LAYERS))
LAYERS = [f"model.layers.{2 * index}.attn" for index in range(NUM_LAYERS)]


def _manager(monkeypatch, *, caching: bool, permute: bool = True, num_blocks=256):
    config = UnifiedKVConfig(
        enabled=True,
        role="producer",
        producer_apc=caching,
        conserve_pool=True,
        peer_fetch_enabled=True,
        csa_storage_page_size=16,
        producer_c4a_permute=permute,
    )
    monkeypatch.setattr(
        "vllm.v1.core.kv_cache_coordinator.get_unified_kv_config", lambda: config
    )
    c4a = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=4,
        model_version="deepseek_v4",
    )
    indexer = FullAttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec([layer], c4a) for layer in LAYERS]
        + [KVCacheGroupSpec(["indexer"], indexer)],
    )
    manager = KVCacheManager(
        cache_config,
        max_model_len=1 << 17,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        enable_caching=caching,
        unified_kv_policy_map=UnifiedKVPolicyMap.from_kv_cache_config(
            config, cache_config
        ),
    )
    assert manager.coordinator.bundle_allocator is not None
    assert manager.coordinator.bundle_allocator.external_hits is permute
    return manager


@pytest.fixture(autouse=True, scope="module")
def _hash_seed():
    init_none_hash(sha256)


def _request(
    request_id: str,
    num_tokens: int,
    *,
    max_tokens: int = 1,
    tokens: list[int] | None = None,
) -> Request:
    request = Request(
        request_id=request_id,
        prompt_token_ids=tokens if tokens is not None else list(range(num_tokens)),
        sampling_params=SamplingParams(max_tokens=max_tokens),
        pooling_params=None,
        cache_salt="shared",
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )
    request.kv_transfer_params = {"do_remote_decode": True}
    return request


def _admit(manager, request):
    hits, hit_tokens = manager.get_computed_blocks(request)
    allocated = manager.allocate_slots(
        request, request.num_prompt_tokens - hit_tokens, hit_tokens, hits
    )
    assert allocated is not None
    request.num_computed_tokens = request.num_prompt_tokens
    return hit_tokens // BLOCK_SIZE


def _rows(manager, request_id):
    return manager.coordinator.get_blocks(request_id)


def _random_warm(rng, num_pages, ratio=0.4):
    budget = max(1, int(np.ceil(num_pages * ratio)))
    return {
        layer: sorted(rng.choice(num_pages, size=budget, replace=False).tolist())
        for layer in LAYERS
    }


class SlotBytes:
    """(group, block id) -> logical page, standing in for the slot contents."""

    def __init__(self) -> None:
        self.page: dict[tuple[int, int], int] = {}

    def write_prompt(self, manager, request_id):
        for group, row in enumerate(_rows(manager, request_id)[:NUM_LAYERS]):
            for page, block in enumerate(row):
                self.page.setdefault((group, block.block_id), page)

    def permute(self, plan, block_ids, first):
        """What the worker does: swap the two slots of every transposition."""
        for group, layer in enumerate(LAYERS):
            for a, b in zip(plan.swap_a[layer].tolist(), plan.swap_b[layer].tolist()):
                ka = (group, block_ids[a - first])
                kb = (group, block_ids[b - first])
                self.page[ka], self.page[kb] = self.page[kb], self.page[ka]

    def assert_tables(self, manager, request_id, num_pages):
        for group, row in enumerate(_rows(manager, request_id)[:NUM_LAYERS]):
            for page in range(num_pages):
                if not row[page].is_null:
                    assert self.page[(group, row[page].block_id)] == page

    def assert_keys(self, manager, request):
        pool = manager.block_pool
        for group in C4A_GROUPS:
            for page, block_hash in enumerate(request.block_hashes):
                key = pool.cached_block_hash_to_block._cache.get(
                    block_hash + group.to_bytes(4, "big")
                )
                if key is None:
                    continue
                for block in key.values() if isinstance(key, dict) else (key,):
                    assert self.page[(group, block.block_id)] == page


def _permute(manager, request, rng, slots, warm=None):
    layout = manager.get_unified_kv_c4a_layout(
        request.request_id, request.num_prompt_tokens
    )
    assert layout is not None
    first, num_pages, block_ids = layout
    warm = warm or _random_warm(rng, num_pages)
    plan = plan_c4a_permutation(warm, num_pages, first)
    slots.permute(plan, block_ids, first)
    manager.permute_unified_kv_pages(request, plan)
    return plan, warm


def _release_warm(manager, request, warm):
    return manager.release_unified_kv_pages(
        request.request_id,
        {group: warm[layer] for group, layer in enumerate(LAYERS)},
    )


@pytest.mark.parametrize("permute", [False, True])
def test_warm_release_returns_whole_bundle_blocks(monkeypatch, permute):
    manager = _manager(monkeypatch, caching=False)
    pool = manager.block_pool
    rng = np.random.default_rng(0)
    request = _request("A", 47 * BLOCK_SIZE + 5)
    _admit(manager, request)
    num_pages = 48
    warm = _random_warm(rng, num_pages)
    slots = SlotBytes()
    slots.write_prompt(manager, "A")
    plan = None
    if permute:
        plan, _ = _permute(manager, request, rng, slots, warm)
        slots.assert_tables(manager, "A", num_pages)
        for index in range(num_pages):
            assert manager.coordinator.bundle_allocator.occupancy("A", index) == (
                NUM_LAYERS
            )

    free_before = pool.get_num_free_blocks()
    _release_warm(manager, request, warm)
    freed = pool.get_num_free_blocks() - free_before

    all_warm = set.intersection(*(set(pages) for pages in warm.values()))
    if permute:
        assert freed == num_pages - plan.freed_from
        assert freed == min(len(pages) for pages in warm.values())
        assert freed > len(all_warm)
    else:
        assert freed == len(all_warm)
    manager.free(request)
    assert manager.coordinator.bundle_allocator.bundle_size("A") == 0


def test_permuted_keys_follow_bytes_across_generations(monkeypatch):
    manager = _manager(monkeypatch, caching=True)
    pool = manager.block_pool
    rng = np.random.default_rng(1)
    slots = SlotBytes()
    num_tokens = 30 * BLOCK_SIZE + 17
    free_before = pool.get_num_free_blocks()

    first = _request("A", num_tokens)
    assert _admit(manager, first) == 0
    slots.write_prompt(manager, "A")
    _, warm = _permute(manager, first, rng, slots)
    slots.assert_tables(manager, "A", 31)
    slots.assert_keys(manager, first)
    _release_warm(manager, first, warm)
    manager.free(first)
    assert pool.get_num_free_blocks() == free_before

    # The next request hits the permuted prefix: page k of each layer sits in
    # a different block, so it must be installed per layer.
    second = _request("B", num_tokens)
    hit_pages = _admit(manager, second)
    assert hit_pages == 30
    slots.assert_tables(manager, "B", hit_pages)
    slots.write_prompt(manager, "B")
    first_page, num_pages, _ = manager.get_unified_kv_c4a_layout(
        "B", second.num_prompt_tokens
    )
    assert (first_page, num_pages) == (30, 31)
    _permute(manager, second, rng, slots)
    slots.assert_tables(manager, "B", 31)
    manager.free(second)
    slots.assert_keys(manager, second)

    pool_blocks = [block for block in pool.blocks if not block.is_null]
    keyed = sum(
        block.block_hash is not None
        or bool(pool.cached_block_hashes_by_block.get(block.block_id))
        for block in pool_blocks
    )
    assert pool.cached_block_count == keyed


def test_admission_counts_every_block_a_permuted_hit_takes(monkeypatch):
    """Per-layer hits on a permuted prefix pull a union of blocks off the queue."""
    manager = _manager(monkeypatch, caching=True)
    pool = manager.block_pool
    rng = np.random.default_rng(5)
    first = _request("A", 30 * BLOCK_SIZE + 17)
    _admit(manager, first)
    slots = SlotBytes()
    slots.write_prompt(manager, "A")
    _permute(manager, first, rng, slots)
    manager.free(first)

    shared = list(range(15 * BLOCK_SIZE))
    tokens = shared + list(range(10**6, 10**6 + 10 * BLOCK_SIZE))
    second = _request("B", len(tokens), tokens=tokens)
    hits, hit_tokens = manager.get_computed_blocks(second)
    assert hit_tokens == 15 * BLOCK_SIZE
    distinct = {b.block_id for row in hits.blocks[:NUM_LAYERS] for b in row}
    assert len(distinct) > 15
    required = manager.coordinator.get_num_blocks_to_allocate(
        request_id="B",
        num_tokens=len(tokens),
        new_computed_blocks=hits.blocks,
        num_encoder_tokens=0,
        total_computed_tokens=hit_tokens,
        num_tokens_main_model=len(tokens),
    )
    free_before = pool.get_num_free_blocks()

    assert (
        manager.allocate_slots(second, len(tokens) - hit_tokens, hit_tokens, hits)
        is not None
    )
    assert free_before - pool.get_num_free_blocks() == required
    slots.assert_tables(manager, "B", 15)


def test_bundle_hit_stops_at_the_first_permuted_page(monkeypatch):
    """Without external hits, a permuted prefix hits only up to its first swap."""
    manager = _manager(monkeypatch, caching=True, permute=False)
    rng = np.random.default_rng(2)
    first = _request("A", 8 * BLOCK_SIZE + 1)
    _admit(manager, first)
    slots = SlotBytes()
    slots.write_prompt(manager, "A")
    plan, _ = _permute(manager, first, rng, slots)
    manager.free(first)
    swapped = [
        page
        for layer in LAYERS
        for page in plan.swap_a[layer].tolist() + plan.swap_b[layer].tolist()
    ]
    expected = min(swapped, default=8)
    assert expected < 8

    assert _admit(manager, _request("B", 8 * BLOCK_SIZE + 1)) == expected
    slots.assert_tables(manager, "B", expected)


@pytest.mark.parametrize("restore", [False, True])
def test_bundle_hit_resolves_divergent_sibling_copies_to_one_block(
    monkeypatch, restore
):
    """Duplicate copies plus one overwritten slot must not split a bundle hit."""
    manager = _manager(monkeypatch, caching=True, permute=False)
    num_tokens = 12 * BLOCK_SIZE + 5
    first, second = _request("A", num_tokens), _request("B", num_tokens)
    # B cannot hit A's held blocks, so both cache a copy of every page.
    assert _admit(manager, first) == 0
    assert _admit(manager, second) == 0
    slots = SlotBytes()
    slots.write_prompt(manager, "A")
    slots.write_prompt(manager, "B")
    overwritten = _rows(manager, "A")[2][7].block_id
    assert manager.evict_block_keys([(2, overwritten)]) == 1
    if restore:
        # Re-registered last: layer 2's copies are now ordered B, A.
        assert manager.restore_block_keys(first, C4A_GROUPS) == 1
    manager.free(first)
    manager.free(second)

    assert _admit(manager, _request("C", num_tokens)) == 12
    rows = _rows(manager, "C")
    for page in range(12):
        assert len({rows[group][page].block_id for group in C4A_GROUPS}) == 1
    slots.assert_tables(manager, "C", 12)


def test_layout_refuses_shared_or_hit_only_bundles(monkeypatch):
    manager = _manager(monkeypatch, caching=True)
    request = _request("A", 4 * BLOCK_SIZE)
    _admit(manager, request)
    first, num_pages, block_ids = manager.get_unified_kv_c4a_layout("A", 256)
    assert (first, num_pages, len(block_ids)) == (0, 4, 4)

    shared = _rows(manager, "A")[0][2]
    manager.block_pool.touch([shared])
    assert manager.get_unified_kv_c4a_layout("A", 256) is None
    manager.block_pool.free_blocks([shared])
    assert manager.get_unified_kv_c4a_layout("A", 256) is not None


def test_evicting_unpublished_permutation_drops_only_its_keys(monkeypatch):
    manager = _manager(monkeypatch, caching=True)
    pool = manager.block_pool
    request = _request("A", 6 * BLOCK_SIZE + 3)
    _admit(manager, request)
    rows = _rows(manager, "A")
    assert all(rows[0][page].block_hash is not None for page in range(6))
    index_key_holder = rows[NUM_LAYERS][0]

    touched = manager.evict_unified_kv_c4a_keys("A", 0, 7)

    assert touched == 7
    assert all(rows[0][page].block_hash is None for page in range(7))
    assert index_key_holder.block_hash is not None
    manager.free(request)
    assert manager.get_computed_blocks(_request("B", 6 * BLOCK_SIZE + 3))[1] == 0
    assert pool.cached_block_count == sum(
        block.block_hash is not None for block in pool.blocks
    )


# --- Scheduler hooks --------------------------------------------------------


class FakeConnector:
    unified_kv_c4a_permute_enabled = True

    def __init__(self):
        self.specs: dict[str, C4APermuteSpec] = {}
        self.plans: dict[str, object] = {}

    def queue_unified_kv_c4a_permute(self, request_id, **kwargs):
        spec = C4APermuteSpec(request_id=request_id, epoch=1, **kwargs)
        self.specs[request_id] = spec
        return spec

    def discard_unified_kv_c4a_permute(self, request_id):
        return self.specs.pop(request_id, None)

    def plan_unified_kv_producer_layout(self, request):
        spec = self.specs.pop(request.request_id, None)
        plan = self.plans.pop(request.request_id, None)
        if spec is not None and plan is None:
            raise C4APermutationMismatch("no digests", spec)
        return plan


def _scheduler(manager, requests):
    scheduler = object.__new__(Scheduler)
    scheduler._c4a_permute_enabled = True
    scheduler.connector = FakeConnector()
    scheduler.kv_cache_manager = manager
    scheduler.requests = {request.request_id: request for request in requests}
    return scheduler


def test_scheduler_queues_only_producer_requests_ending_now(monkeypatch):
    manager = _manager(monkeypatch, caching=False)
    final = _request("final", 3 * BLOCK_SIZE)
    chunked = _request("chunked", 6 * BLOCK_SIZE)
    decode = _request("decode", 3 * BLOCK_SIZE, max_tokens=4)
    local = _request("local", 3 * BLOCK_SIZE)
    local.kv_transfer_params = None
    for request in (final, chunked, decode, local):
        _admit(manager, request)
        request.num_computed_tokens = 0
    scheduler = _scheduler(manager, (final, chunked, decode, local))

    scheduler._queue_unified_kv_c4a_permutations(
        {"final": 192, "chunked": 128, "decode": 192, "local": 192}
    )

    assert set(scheduler.connector.specs) == {"final"}
    spec = scheduler.connector.specs["final"]
    assert (spec.first_private_page, spec.num_pages) == (0, 3)
    assert spec.block_ids == tuple(b.block_id for b in _rows(manager, "final")[0])


def test_scheduler_settles_by_permuting_or_failing_closed(monkeypatch):
    manager = _manager(monkeypatch, caching=True)
    rng = np.random.default_rng(4)
    good, bad, aborted = (_request(name, 5 * BLOCK_SIZE) for name in "GBA")
    for request in (good, bad, aborted):
        _admit(manager, request)
        request.num_computed_tokens = 0
    scheduler = _scheduler(manager, (good, bad, aborted))
    scheduler._queue_unified_kv_c4a_permutations(
        {request.request_id: 5 * BLOCK_SIZE for request in (good, bad, aborted)}
    )
    good_spec = scheduler.connector.specs["G"]
    plan = plan_c4a_permutation(
        _random_warm(rng, 5), good_spec.num_pages, good_spec.first_private_page
    )
    scheduler.connector.plans["G"] = plan
    before = [list(row) for row in _rows(manager, "G")]

    good.status = RequestStatus.FINISHED_LENGTH_CAPPED
    assert scheduler._settle_unified_kv_c4a_permutation(good)
    after = _rows(manager, "G")
    for group, layer in enumerate(LAYERS):
        expected = list(before[group])
        for a, b in zip(plan.swap_a[layer].tolist(), plan.swap_b[layer].tolist()):
            expected[a], expected[b] = expected[b], expected[a]
        assert after[group] == expected

    bad.status = RequestStatus.FINISHED_STOPPED
    assert not scheduler._settle_unified_kv_c4a_permutation(bad)
    assert all(block.block_hash is None for block in _rows(manager, "B")[0][:5])

    aborted.status = RequestStatus.FINISHED_ABORTED
    assert scheduler._settle_unified_kv_c4a_permutation(aborted)
    assert "A" not in scheduler.connector.specs
    assert all(block.block_hash is None for block in _rows(manager, "A")[0][:5])


def test_preemption_discards_a_pending_permutation(monkeypatch):
    manager = _manager(monkeypatch, caching=True)
    request = _request("P", 4 * BLOCK_SIZE)
    _admit(manager, request)
    request.num_computed_tokens = 0
    scheduler = _scheduler(manager, (request,))
    scheduler._queue_unified_kv_c4a_permutations({"P": 4 * BLOCK_SIZE})
    rows = _rows(manager, "P")

    scheduler._discard_unified_kv_c4a_permutation(request)

    assert not scheduler.connector.specs
    assert all(block.block_hash is None for block in rows[0][:4])
    # Discarding twice is harmless: the spec is gone.
    scheduler._discard_unified_kv_c4a_permutation(SimpleNamespace(request_id="P"))


def _keys_on_block(pool, block_id):
    block = pool.blocks[block_id]
    keys = set(pool.cached_block_hashes_by_block.get(block_id, ()))
    if block.block_hash is not None:
        keys.add(block.block_hash)
    return keys


@pytest.mark.parametrize("restore", [False, True])
@pytest.mark.parametrize("permute", [False, True])
def test_overwritten_slot_loses_only_its_key_until_restored(
    monkeypatch, permute, restore
):
    manager = _manager(monkeypatch, caching=True, permute=permute)
    pool = manager.block_pool
    num_tokens = 20 * BLOCK_SIZE + 9
    request = _request("A", num_tokens)
    _admit(manager, request)
    slots = SlotBytes()
    slots.write_prompt(manager, "A")
    if permute:
        _permute(manager, request, np.random.default_rng(2), slots)

    # A consumer writeback replaces page 7 of layer 2 and nothing else.
    overwritten = _rows(manager, "A")[2][7].block_id
    siblings = _keys_on_block(pool, overwritten)
    assert len(siblings) == NUM_LAYERS
    assert manager.evict_block_keys([(2, overwritten)]) == 1
    assert manager.evict_block_keys([(2, overwritten)]) == 0
    assert len(_keys_on_block(pool, overwritten)) == NUM_LAYERS - 1
    if restore:
        assert manager.restore_block_keys(request, C4A_GROUPS) == 1
        assert _keys_on_block(pool, overwritten) == siblings
    manager.free(request)

    probe = _request("B", num_tokens)
    _, hit_tokens = manager.coordinator.find_longest_cache_hit(
        probe.block_hashes, num_tokens - 1
    )
    assert hit_tokens == (20 if restore else 7) * BLOCK_SIZE


def _all_pages(manager):
    return [None] * len(manager.coordinator.single_type_managers)


@pytest.mark.parametrize("whole_bundle", [True, False])
def test_export_pins_surviving_warm_pages_once_per_block(monkeypatch, whole_bundle):
    manager = _manager(monkeypatch, caching=True, permute=False)
    num_pages = 20
    request = _request("A", num_pages * BLOCK_SIZE + 9)
    _admit(manager, request)
    warm_block = _rows(manager, "A")[0][3]
    # A page handed to the consumer leaves the table but keeps its keyed block:
    # free when every layer released it, else held by the sibling layers.
    released_groups = C4A_GROUPS if whole_bundle else (0,)
    manager.release_unified_kv_pages("A", {group: [3] for group in released_groups})
    assert _rows(manager, "A")[0][3].is_null
    assert warm_block.ref_cnt == (0 if whole_bundle else NUM_LAYERS - 1)

    block_ids, pins, relocated = manager.pin_export_blocks(
        request, num_pages * BLOCK_SIZE, _all_pages(manager)
    )
    assert relocated == len(released_groups)
    assert all(block_ids[group][3] == warm_block.block_id for group in C4A_GROUPS)
    # One pin per physical block: the shared bundle blocks plus the indexer's.
    assert len(pins) == 2 * num_pages
    manager.free(request)
    assert warm_block.ref_cnt == 1
    manager.release_export_blocks(pins)
    assert warm_block.ref_cnt == 0
    probe = _request("B", num_pages * BLOCK_SIZE + 9)
    _, hit_tokens = manager.coordinator.find_longest_cache_hit(
        probe.block_hashes, num_pages * BLOCK_SIZE
    )
    assert hit_tokens == num_pages * BLOCK_SIZE


def test_export_refuses_a_page_whose_block_was_reallocated(monkeypatch):
    manager = _manager(monkeypatch, caching=True, permute=False)
    pool = manager.block_pool
    request = _request("A", 8 * BLOCK_SIZE + 9)
    _admit(manager, request)
    manager.release_unified_kv_pages("A", {group: [3] for group in C4A_GROUPS})
    # Reallocation evicts the released block's keys.
    taken = pool.get_new_blocks(pool.get_num_free_blocks())
    refs = [block.ref_cnt for row in _rows(manager, "A") for block in row]
    with pytest.raises(ValueError, match="unpinnable_page"):
        manager.pin_export_blocks(request, 8 * BLOCK_SIZE, _all_pages(manager))
    assert [block.ref_cnt for row in _rows(manager, "A") for block in row] == refs
    # Pages outside the mask are not needed.
    masks = [[page != 3 for page in range(8)] for _ in _all_pages(manager)]
    block_ids, pins, relocated = manager.pin_export_blocks(
        request, 8 * BLOCK_SIZE, masks
    )
    assert relocated == 0
    assert all(ids[3] == 0 for ids in block_ids)
    manager.release_export_blocks(pins)
    pool.free_blocks(taken)
    manager.free(request)


def test_export_pins_only_blocks_no_writer_can_reach(monkeypatch):
    manager = _manager(monkeypatch, caching=True, permute=False)
    pool = manager.block_pool
    request = _request("A", 8 * BLOCK_SIZE + 9)
    _admit(manager, request)
    warm_block = _rows(manager, "A")[0][3]
    manager.release_unified_kv_pages("A", {group: [3] for group in C4A_GROUPS})
    # Another holder (e.g. a live request that hit it) may have it rewritten.
    pool.touch([warm_block])
    with pytest.raises(ValueError, match="unpinnable_page"):
        manager.pin_export_blocks(request, 8 * BLOCK_SIZE, _all_pages(manager))
    pool.free_blocks([warm_block])
    # A concurrent export of the same prefix only reads.
    _, first, _ = manager.pin_export_blocks(
        request, 8 * BLOCK_SIZE, _all_pages(manager)
    )
    _, second, _ = manager.pin_export_blocks(
        request, 8 * BLOCK_SIZE, _all_pages(manager)
    )
    assert warm_block.ref_cnt == 2
    manager.release_export_blocks(first)
    manager.release_export_blocks(second)
    assert warm_block.ref_cnt == 0
    manager.free(request)


INDEXER_GROUP = NUM_LAYERS


def _export_controller(monkeypatch, manager):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import archive_scheduler

    cfg = SimpleNamespace(
        enabled=True,
        role="producer",
        archive_enabled=False,
        apc_restore=True,
        producer_apc=True,
        store_export=True,
        store_generated="auto",
        store_export_share=False,
        archive_max_blocks=8192,
        archive_max_inflight=1,
        archive_timeout_s=3.0,
        apc_restore_max_inflight=4,
        apc_restore_timeout_s=10.0,
    )
    monkeypatch.setattr(archive_scheduler, "get_unified_kv_config", lambda: cfg)
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    owner = SimpleNamespace(
        engine_id="producer",
        kv_cache_config=manager.coordinator.kv_cache_config,
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(prefix_caching_hash_algo="sha256"),
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            speculative_config=None,
        ),
    )
    controller = archive_scheduler.NixlArchiveScheduler(owner)
    controller._manager, controller._reserved = manager, 0
    txn = archive_scheduler._Transaction("x", "A", True, 0.0, kind="restore")
    return controller, txn


def _tail_plan(tokens, num_prompt):
    # block_hashes is the chain the producer should arrive at, for checks.
    return SimpleNamespace(
        num_tokens=len(tokens),
        token_ids=tuple(tokens[num_prompt:]),
        block_hashes=tuple(_request("hashes", 0, tokens=tokens).block_hashes),
    )


def _generated_export(monkeypatch, *, share, lost_indexer_page=None):
    manager = _manager(monkeypatch, caching=True, permute=False)
    controller, txn = _export_controller(monkeypatch, manager)
    controller.cfg.store_export_share = share
    prompt = list(range(4 * BLOCK_SIZE + 9))
    original = _request("A", 0, tokens=prompt)
    _admit(manager, original)
    indexer_row = [b.block_id for b in _rows(manager, "A")[INDEXER_GROUP][:4]]
    if lost_indexer_page is not None:
        # Released after the handoff and reallocated before the restore.
        manager.release_unified_kv_pages("A", {INDEXER_GROUP: [lost_indexer_page]})
        pool = manager.block_pool
        pool.free_blocks(pool.get_new_blocks(pool.get_num_free_blocks()))
        indexer_row[lost_indexer_page] = 0
    tokens = prompt + list(range(1000, 1000 + 7 * BLOCK_SIZE - len(prompt)))
    plan = _tail_plan(tokens, len(prompt))
    fields = controller._prepare_export(txn, original, plan, set(LAYERS))
    # The producer hashed the tokens past the prompt itself.
    assert tuple(txn.synthetic.block_hashes) == plan.block_hashes
    # Only the indexer's full prompt pages come from producer blocks; the rest
    # follow engine rows (restore layers) or come from the consumer.
    assert fields["sources"] == {"indexer": (*indexer_row, 0, 0, 0)}
    txn.events = {("done", 0): {"export_ok": True}}
    assert controller._commit_export(txn, original)
    [finalized] = controller.take_finalized()
    assert (finalized.num_tokens, finalized.num_prompt_tokens) == (448, 449)
    return manager, controller, txn, original, plan, fields, finalized


def _targeted_pages(fields):
    return {(t["layer_name"], t["logical_page"]) for t in fields["targets"]}


def test_export_of_generated_tokens_shares_the_original_prompt_pages(monkeypatch):
    manager, controller, txn, original, plan, fields, finalized = _generated_export(
        monkeypatch, share=True
    )
    assert txn.export == dict(kind="generated", boundary=448, replay=449, shared=256)
    # Fresh blocks only past the prompt's replay boundary.
    assert _targeted_pages(fields) == {
        (layer, page) for layer in [*LAYERS, "indexer"] for page in range(4, 7)
    }
    synthetic_rows = _rows(manager, finalized.request.request_id)
    assert all(block.is_null for row in synthetic_rows for block in row[:4])
    assert finalized.co_owner is original
    # The original's blocks pin for the shared pages.
    lease = finalized.pin(448, [None] * (NUM_LAYERS + 1))
    controller._free_synthetics(manager)
    manager.release_export_blocks(txn.export_pins)
    lease.release()
    manager.free(original)
    _, hit = manager.coordinator.find_longest_cache_hit(plan.block_hashes, 448)
    assert hit == 448


@pytest.mark.parametrize(
    "share,lost,keyed",
    [
        (False, None, [False] * 4 + [True] * 3),
        # Sharing falls back to a copy when a prompt page was lost.
        (True, 2, [False, False, True, False, True, True, True]),
    ],
)
def test_export_of_generated_tokens_copies_the_prompt(monkeypatch, share, lost, keyed):
    manager, controller, txn, original, plan, fields, finalized = _generated_export(
        monkeypatch, share=share, lost_indexer_page=lost
    )
    assert txn.export == dict(kind="generated", boundary=448, replay=449, shared=0)
    assert _targeted_pages(fields) == {
        (layer, page) for layer in [*LAYERS, "indexer"] for page in range(7)
    }
    assert finalized.co_owner is None
    lease = finalized.pin(448, [None] * (NUM_LAYERS + 1))
    synthetic_rows = _rows(manager, finalized.request.request_id)
    controller._free_synthetics(manager)
    manager.release_export_blocks(txn.export_pins)
    lease.release()
    # Copies of pages the original keeps cached lose their keys; a lost page
    # and the generated pages keep theirs.
    indexer = synthetic_rows[INDEXER_GROUP]
    assert [b.block_hash is not None for b in indexer] == keyed
    manager.free(original)
    _, hit = manager.coordinator.find_longest_cache_hit(plan.block_hashes, 448)
    assert hit == 448


def test_export_rejects_a_generated_tail_off_the_hit_alignment(monkeypatch):
    manager = _manager(monkeypatch, caching=True, permute=False)
    controller, txn = _export_controller(monkeypatch, manager)
    prompt = list(range(4 * BLOCK_SIZE + 9))
    original = _request("A", 0, tokens=prompt)
    _admit(manager, original)
    tokens = prompt + list(range(1000, 1000 + 7 * BLOCK_SIZE + 1 - len(prompt)))
    with pytest.raises(ValueError, match="generated_tail_boundary"):
        controller._prepare_export(
            txn, original, _tail_plan(tokens, len(prompt)), set(LAYERS)
        )
    assert txn.synthetic is None and not txn.export_pins


def test_export_repairs_a_prompt_only_when_a_page_cannot_be_pinned(monkeypatch):
    manager = _manager(monkeypatch, caching=True, permute=False)
    controller, txn = _export_controller(monkeypatch, manager)
    prompt = list(range(4 * BLOCK_SIZE + 9))
    original = _request("A", 0, tokens=prompt)
    _admit(manager, original)
    plan = _tail_plan(prompt, len(prompt))
    assert controller._prepare_export(txn, original, plan, set(LAYERS)) == {}
    assert txn.synthetic is None and not txn.export_pins

    # The producer released indexer page 2 after the handoff and reallocated it.
    row = _rows(manager, "A")[INDEXER_GROUP]
    kept = [row[page].block_id for page in (0, 1, 3)]
    manager.release_unified_kv_pages("A", {INDEXER_GROUP: [2]})
    pool = manager.block_pool
    pool.free_blocks(pool.get_new_blocks(pool.get_num_free_blocks()))
    fields = controller._prepare_export(txn, original, plan, set(LAYERS))
    assert txn.export == dict(kind="repair", boundary=256, replay=len(prompt), shared=0)
    assert fields["sources"] == {"indexer": (kept[0], kept[1], 0, kept[2])}
    assert len(fields["targets"]) == (NUM_LAYERS + 1) * 4
    controller._drop_export(txn)


@pytest.mark.parametrize("key_mode", ["swap", "evict"])
def test_scheduler_settles_with_post_dispatch_keys_and_evict_mode(
    monkeypatch, key_mode
):
    from collections import deque

    manager = _manager(monkeypatch, caching=True)
    rng = np.random.default_rng(7)
    req = _request("R", 6 * BLOCK_SIZE)
    _admit(manager, req)
    slots = SlotBytes()
    slots.write_prompt(manager, "R")
    req.num_computed_tokens = 0

    scheduler = _scheduler(manager, (req,))
    scheduler._num_schedules = 1
    scheduler._post_dispatch_queue = deque()
    scheduler._c4a_permute_keys = key_mode
    scheduler._post_dispatch_items = frozenset({"swap_block_keys", "evict_c4a_keys"})

    scheduler._queue_unified_kv_c4a_permutations({"R": 6 * BLOCK_SIZE})
    spec = scheduler.connector.specs["R"]
    plan = plan_c4a_permutation(
        _random_warm(rng, 6), spec.num_pages, spec.first_private_page
    )
    slots.permute(plan, spec.block_ids, spec.first_private_page)
    scheduler.connector.plans["R"] = plan

    req.status = RequestStatus.FINISHED_LENGTH_CAPPED
    assert scheduler._settle_unified_kv_c4a_permutation(req)

    # Row tables updated synchronously before NIXL handoff reads block_ids!
    slots.assert_tables(manager, "R", 6)
    # Key maintenance is queued for post-dispatch (after next schedule dispatch).
    assert len(scheduler._post_dispatch_queue) == 1

    scheduler._num_schedules = 2
    scheduler.run_post_dispatch_work()
    assert not scheduler._post_dispatch_queue

    if key_mode == "swap":
        slots.assert_keys(manager, req)
    else:
        assert all(block.block_hash is None for block in _rows(manager, "R")[0][:6])
        # Non-C4A indexer keys remain intact!
        assert _rows(manager, "R")[INDEXER_GROUP][0].block_hash is not None

