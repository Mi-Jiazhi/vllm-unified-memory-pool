# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batched prefix-cache key paths against their per-slot originals.

Each test builds the same pool state twice, runs the original algorithm
(copied here) on one copy and the production code on the other, and compares
which keys sit on which blocks. Which key of a block is its primary is not
compared: promoting an extra key pops an arbitrary set member either way.
"""

import copy
import random
from collections import Counter
from types import SimpleNamespace

import pytest

from vllm.v1.core import kv_cache_coordinator
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashListWithBlockSize,
    get_group_id,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import SlidingWindowSpec

pytestmark = pytest.mark.cpu_test

NUM_BLOCKS = 96
BUNDLE_GROUPS = tuple(range(15))
NAMESPACE_GROUPS = (15, 16)
NUM_GROUPS = len(BUNDLE_GROUPS) + len(NAMESPACE_GROUPS)


class _Metrics:
    def __init__(self) -> None:
        self.evicted: list[tuple[int, int]] = []

    def on_block_evicted(self, block, namespace_id) -> None:
        self.evicted.append(
            (-1 if namespace_id is None else namespace_id, block.block_id)
        )


def _hash(rng: random.Random, space: int) -> BlockHash:
    return BlockHash(rng.randrange(space).to_bytes(32, "big"))


def _build(seed: int):
    """Bundle groups share the root pool's blocks; two groups own namespaces.

    Every block carries keys of a random subset of its groups, some groups
    two keys (a partial and a full entry), and hashes repeat across blocks
    so a key can map to several blocks.
    """
    rng = random.Random(seed)
    metrics = _Metrics()
    root = BlockPool(
        NUM_BLOCKS,
        enable_caching=True,
        hash_block_size=16,
        enable_kv_cache_events=True,
        metrics_collector=metrics,
    )
    pools = {group_id: root for group_id in BUNDLE_GROUPS}
    for group_id in NAMESPACE_GROUPS:
        pools[group_id] = root.get_or_create_namespace(group_id, enable_caching=True)
    for pool in {id(p): p for p in pools.values()}.values():
        groups = [g for g, p in pools.items() if p is pool]
        for block in pool.blocks[1:]:
            if rng.random() < 0.3:
                continue
            for group_id in rng.sample(groups, rng.randint(1, len(groups))):
                for _ in range(2 if rng.random() < 0.1 else 1):
                    key = make_block_hash_with_group_id(_hash(rng, 40), group_id)
                    pool._insert_block_hash(key, block, num_tokens=16)
    root.take_events()
    coordinator = SimpleNamespace(
        single_type_managers=[
            SimpleNamespace(block_pool=pools[g]) for g in range(NUM_GROUPS)
        ]
    )
    return coordinator, pools, metrics


def _snapshot(pools):
    state = []
    for pool in {id(p): p for p in pools.values()}.values():
        mapping = {}
        for key, blocks in pool.cached_block_hash_to_block._cache.items():
            ids = (
                [blocks.block_id]
                if not isinstance(blocks, dict)
                else [b.block_id for b in blocks.values()]
            )
            assert ids
            mapping[key] = sorted(ids)
        keys_by_block = {}
        for block in pool.blocks:
            extras = pool.cached_block_hashes_by_block.get(block.block_id, set())
            assert block.block_hash is not None or not extras
            assert block.block_hash not in extras
            keys = set(extras)
            if block.block_hash is not None:
                keys.add(block.block_hash)
            if keys:
                keys_by_block[block.block_id] = frozenset(keys)
                for key in keys:
                    assert block.block_id in mapping[key]
        assert pool.cached_block_count == len(keys_by_block)
        state.append((pool.namespace_id, mapping, keys_by_block))
    return state


def _events(pool):
    return Counter(
        (event.group_idx, event.block_hashes[0]) for event in pool.take_events()
    )


def _evict_slot_reference(pool: BlockPool, block_id: int, group_id: int) -> bool:
    block = pool.blocks[block_id]
    keys = [
        key
        for key in (
            block.block_hash,
            *pool.cached_block_hashes_by_block.get(block_id, ()),
        )
        if key is not None and get_group_id(key) == group_id
    ]
    live = [
        key for key in keys if pool.cached_block_hash_to_block.contain(key, block_id)
    ]
    for key in keys:
        pool._detach_block_key(key, block)
    if keys and block.block_hash is None and pool.metrics_collector:
        pool.metrics_collector.on_block_evicted(block, pool.namespace_id)
    pool._emit_block_removed_events(live)
    return bool(live)


def _evict_block_keys_reference(coordinator, slots) -> int:
    evicted = 0
    for group_id, block_id in slots:
        if not 0 <= group_id < len(coordinator.single_type_managers):
            raise IndexError(f"unknown KV cache group {group_id}")
        pool = coordinator.single_type_managers[group_id].block_pool
        if not 0 <= block_id < len(pool.blocks):
            raise IndexError(
                f"block {block_id} is outside KV cache group {group_id}'s pool"
            )
        evicted += _evict_slot_reference(pool, block_id, group_id)
    return evicted


def _random_slots(rng: random.Random, count: int) -> list[tuple[int, int]]:
    slots = []
    while len(slots) < count:
        block_id = rng.randrange(NUM_BLOCKS)
        if rng.random() < 0.5:
            # A whole bundle write-back: every bundle group's slot of a block.
            slots.extend((g, block_id) for g in BUNDLE_GROUPS)
        else:
            slots.append((rng.randrange(NUM_GROUPS), block_id))
    slots += rng.sample(slots, len(slots) // 10)
    rng.shuffle(slots)
    return slots


@pytest.mark.parametrize("as_set", [False, True])
@pytest.mark.parametrize("seed", range(8))
def test_batched_slot_eviction_matches_per_slot(seed, as_set):
    rng = random.Random(1000 + seed)
    slots = _random_slots(rng, rng.choice([1, 20, 400, 1500]))
    if as_set:
        slots = set(slots)
    ref_coord, ref_pools, ref_metrics = _build(seed)
    new_coord, new_pools, new_metrics = _build(seed)
    assert _snapshot(ref_pools) == _snapshot(new_pools)

    expected = _evict_block_keys_reference(ref_coord, slots)
    actual = KVCacheCoordinator.evict_block_keys(new_coord, slots)

    assert actual == expected
    assert _snapshot(new_pools) == _snapshot(ref_pools)
    assert sorted(new_metrics.evicted) == sorted(ref_metrics.evicted)
    assert len(set(new_metrics.evicted)) == len(new_metrics.evicted)
    assert _events(new_pools[0]) == _events(ref_pools[0])


@pytest.mark.parametrize(
    "bad", [(NUM_GROUPS, 3), (-1, 3), (0, NUM_BLOCKS), (15, -1), (16, NUM_BLOCKS)]
)
def test_batched_slot_eviction_stops_at_the_same_invalid_slot(bad):
    rng = random.Random(7)
    slots = _random_slots(rng, 200)
    slots.insert(len(slots) // 2, bad)
    ref_coord, ref_pools, ref_metrics = _build(3)
    new_coord, new_pools, new_metrics = _build(3)

    with pytest.raises(IndexError) as ref_error:
        _evict_block_keys_reference(ref_coord, slots)
    with pytest.raises(IndexError) as new_error:
        KVCacheCoordinator.evict_block_keys(new_coord, slots)

    assert str(new_error.value) == str(ref_error.value)
    assert _snapshot(new_pools) == _snapshot(ref_pools)
    assert sorted(new_metrics.evicted) == sorted(ref_metrics.evicted)


def test_group_eviction_of_a_keyless_block_is_a_no_op():
    _, pools, metrics = _build(0)
    root = pools[0]
    block = next(b for b in root.blocks[1:] if b.block_hash is None)
    before = _snapshot(pools)

    assert root.evict_block_groups_keys(block.block_id, BUNDLE_GROUPS) == 0
    assert not root.evict_block_group_keys(block.block_id, 0)
    assert _snapshot(pools) == before
    assert metrics.evicted == []
    assert root.take_events() == []


@pytest.mark.parametrize("backing", [list, tuple])
@pytest.mark.parametrize("scale", [1, 2, 3, 16])
def test_coarse_hash_slices_match_per_index_lookup(scale, backing):
    hashes = backing(BlockHash(i.to_bytes(2, "big")) for i in range(50))
    coarse = BlockHashListWithBlockSize(hashes, 4, 4 * scale)
    n = len(coarse)
    bounds = [None, -60, -3, -1, 0, 1, 2, n - 1, n, n + 5]
    for start in bounds:
        for stop in bounds:
            for step in (None, 1, 2, 3, -1, -2):
                indices = range(*slice(start, stop, step).indices(n))
                assert coarse[start:stop:step] == [coarse[i] for i in indices]


def _coarse(hashes, scale):
    return [hashes[(i + 1) * scale - 1] for i in range(len(hashes) // scale)]


def _cache_full_blocks_reference(
    pool, request, blocks, num_cached, num_full, block_size, group_id, block_mask=None
):
    """``BlockPool.cache_full_blocks`` before K3, without quota and events."""
    if num_cached >= num_full:
        return
    new_full_blocks = blocks[num_cached:num_full]
    assert block_mask is None or len(block_mask) == len(new_full_blocks)
    block_hashes = _coarse(request.block_hashes, block_size // pool.hash_block_size)
    new_block_hashes = block_hashes[num_cached:]
    for i, blk in enumerate(new_full_blocks):
        if blk.is_null or (block_mask is not None and not block_mask[i]):
            continue
        num_hash_tokens = (num_cached + i + 1) * block_size
        key = make_block_hash_with_group_id(new_block_hashes[i], group_id)
        if blk.block_hash is not None:
            if blk.block_hash == key:
                continue
            if get_group_id(blk.block_hash) == get_group_id(key):
                assert (
                    blk.block_hash_num_tokens is not None
                    and blk.block_hash_num_tokens < num_hash_tokens
                )
                pool._remove_cached_block_hashes(blk)
        pool._insert_block_hash(key, blk, num_tokens=num_hash_tokens)


CACHE_BLOCK = 64
CACHE_GROUPS = tuple(range(6))
CACHE_POOL_BLOCKS = 128


def _cache_scenario(seed: int):
    """A table shared by bundle groups plus a 16-token group's own table."""
    rng = random.Random(seed)
    pool = BlockPool(CACHE_POOL_BLOCKS, enable_caching=True, hash_block_size=16)
    request = SimpleNamespace(
        request_id="req",
        block_hashes=[_hash(rng, 1 << 30) for _ in range(4 * 20)],
        num_prompt_tokens=20 * CACHE_BLOCK,
    )
    bundle = pool.get_new_blocks(20)
    for page in rng.sample(range(20), 4):
        bundle[page] = pool.null_block
    fine = pool.get_new_blocks(80)
    return rng, pool, request, bundle, fine


@pytest.mark.parametrize("seed", range(6))
def test_cache_full_blocks_matches_original_registration(seed):
    ops = []
    rng = random.Random(seed)
    for _ in range(40):
        kind = rng.random()
        group_id = rng.choice(CACHE_GROUPS)
        if kind < 0.3:
            # A partial entry, later promoted by the same group's full one.
            ops.append(("partial", group_id, rng.randrange(20), rng.randint(1, 3)))
        elif kind < 0.85:
            start = rng.randrange(20)
            end = rng.randint(start, 20)
            mask = (
                [rng.random() < 0.7 for _ in range(end - start)]
                if rng.random() < 0.3
                else None
            )
            ops.append(("full", group_id, start, end, mask))
        else:
            start = rng.randrange(80)
            ops.append(("fine", rng.randint(start, 80), start))

    states = []
    for impl in ("reference", "new"):
        _, pool, request, bundle, fine = _cache_scenario(seed)
        trace = []
        for op in ops:
            if op[0] == "partial":
                _, group_id, page, quarter = op
                pool.cache_partial_block(
                    request,
                    bundle[page],
                    page * CACHE_BLOCK + 16 * quarter,
                    group_id,
                    CACHE_BLOCK,
                )
            elif op[0] == "full":
                _, group_id, start, end, mask = op
                args = (request, bundle, start, end, CACHE_BLOCK, group_id, mask)
                if impl == "reference":
                    _cache_full_blocks_reference(pool, *args)
                else:
                    pool.cache_full_blocks(*args)
            else:
                _, end, start = op
                args = (request, fine, start, end, 16, 7)
                if impl == "reference":
                    _cache_full_blocks_reference(pool, *args)
                else:
                    pool.cache_full_blocks(*args)
            trace.append(_snapshot({0: pool}))
        states.append(trace)
    assert states[0] == states[1]


def _restore_block_keys_reference(coordinator, request, group_ids) -> int:
    restored = 0
    for group_id in group_ids:
        manager = coordinator.single_type_managers[group_id]
        pool = manager.block_pool
        blocks = manager.req_to_blocks.get(request.request_id, [])
        num_full = min(len(blocks), request.num_prompt_tokens // manager.block_size)
        if num_full == 0:
            continue
        hashes = (
            request.block_hashes
            if manager.block_size == pool.hash_block_size
            else BlockHashListWithBlockSize(
                request.block_hashes, pool.hash_block_size, manager.block_size
            )
        )
        mask = [
            not block.is_null
            and block.block_id > 0
            and not pool.cached_block_hash_to_block.contain(
                make_block_hash_with_group_id(hashes[page], group_id),
                block.block_id,
            )
            for page, block in enumerate(blocks[:num_full])
        ]
        if any(mask):
            pool.cache_full_blocks(
                request, blocks, 0, num_full, manager.block_size, group_id, mask
            )
            restored += sum(mask)
    return restored


@pytest.mark.parametrize("seed", range(6))
def test_restore_block_keys_matches_original(seed):
    results = []
    for impl in ("reference", "new"):
        rng, pool, request, bundle, fine = _cache_scenario(seed)
        for group_id in CACHE_GROUPS:
            pool.cache_full_blocks(request, bundle, 0, 20, CACHE_BLOCK, group_id)
        pool.cache_full_blocks(request, fine, 0, 80, 16, 7)
        slots = [(g, rng.randrange(1, CACHE_POOL_BLOCKS)) for g in (*CACHE_GROUPS, 7)]
        slots += [(rng.choice(CACHE_GROUPS), b.block_id) for b in rng.sample(bundle, 8)]
        slots += [(7, b.block_id) for b in rng.sample(fine, 20)]
        managers = [
            SimpleNamespace(
                block_pool=pool,
                req_to_blocks={"req": fine if g == 7 else bundle},
                block_size=16 if g == 7 else CACHE_BLOCK,
            )
            for g in range(8)
        ]
        coordinator = SimpleNamespace(single_type_managers=managers)
        KVCacheCoordinator.evict_block_keys(coordinator, slots)
        group_ids = sorted({7, *rng.sample(range(7), rng.randint(1, 7))})
        if impl == "reference":
            restored = _restore_block_keys_reference(coordinator, request, group_ids)
        else:
            restored = KVCacheCoordinator.restore_block_keys(
                coordinator, request, group_ids
            )
        results.append((restored, _snapshot({0: pool})))
    assert results[0] == results[1]
    assert results[0][0] > 0


def _pin_export_blocks_reference(
    self, request, num_tokens, page_masks, allow_missing=False, co_owner=None
):
    """``KVCacheCoordinator.pin_export_blocks`` before K4."""
    rows = [
        manager.req_to_blocks.get(request.request_id, [])
        for manager in self.single_type_managers
    ]
    if not any(rows):
        raise ValueError("request_released")
    own = Counter(id(block) for row in rows for block in row if not block.is_null)
    if co_owner is not None:
        own.update(
            id(block)
            for manager in self.single_type_managers
            for block in manager.req_to_blocks.get(co_owner.request_id, ())
            if not block.is_null
        )

    def stable(block):
        return not block.is_null and block.ref_cnt == (
            own[id(block)] + self._export_pins[id(block)]
        )

    chosen = {}
    block_ids = []
    relocated = 0
    for group_id, (manager, row, mask) in enumerate(
        zip(self.single_type_managers, rows, page_masks, strict=True)
    ):
        pool = manager.block_pool
        num_pages = num_tokens // manager.block_size
        hashes = (
            request.block_hashes
            if manager.block_size == pool.hash_block_size
            else BlockHashListWithBlockSize(
                request.block_hashes, pool.hash_block_size, manager.block_size
            )
        )
        if len(hashes) < num_pages and not allow_missing:
            raise ValueError("incomplete_hash_chain")
        ids = [0] * num_pages
        for page in range(min(num_pages, len(hashes))):
            if mask is not None and not mask[page]:
                continue
            key = make_block_hash_with_group_id(hashes[page], group_id)
            block = row[page] if page < len(row) else None
            if not (
                block is not None
                and stable(block)
                and pool.cached_block_hash_to_block.contain(key, block.block_id)
            ):
                block = next(
                    (
                        candidate
                        for candidate in pool.cached_block_hash_to_block.get_all_blocks(
                            key
                        )
                        if stable(candidate)
                    ),
                    None,
                )
                if block is None:
                    if allow_missing:
                        continue
                    raise ValueError(f"unpinnable_page:group={group_id}")
                relocated += 1
            ids[page] = block.block_id
            chosen.setdefault(id(block), (pool, block))
        block_ids.append(ids)
    pins = list(chosen.values())
    for pool, block in pins:
        pool.touch([block])
        self._export_pins[id(block)] += 1
    return tuple(block_ids), pins, relocated


# (block size, pool): six bundle groups share the root pool's blocks.
PIN_GROUPS = [(64, None)] * 6 + [(16, 6), (32, 7)]
PIN_POOL_BLOCKS = 256


def _pin_scenario(seed: int):
    """A finished request's tables with every hazard pin_export_blocks handles:
    null pages, blocks another request or an export also holds, keys evicted
    from the request's block but alive on a copy (free, or held elsewhere),
    a co-owner whose references count as the request's own. Every third
    scenario has only the hazards a co-owner or a free copy resolves."""
    rng = random.Random(seed)
    mild = seed % 3 == 0
    root = BlockPool(PIN_POOL_BLOCKS, enable_caching=True, hash_block_size=16)
    pools = [
        root if ns is None else root.get_or_create_namespace(ns, enable_caching=True)
        for _, ns in PIN_GROUPS
    ]
    hashes = [_hash(rng, 1 << 30) for _ in range(80)]
    request = SimpleNamespace(request_id="req", block_hashes=hashes)
    co_owner = SimpleNamespace(request_id="co", block_hashes=hashes)
    bundle = root.get_new_blocks(20)
    for block in bundle:
        block.ref_cnt = 6
    rows = [
        list(bundle) if ns is None else pool.get_new_blocks(1280 // size)
        for (size, ns), pool in zip(PIN_GROUPS, pools)
    ]
    for group_id, ((size, _), pool, row) in enumerate(zip(PIN_GROUPS, pools, rows)):
        pool.cache_full_blocks(request, row, 0, len(row), size, group_id)
    held = {id(p): p.get_new_blocks(30) for p in pools}
    co_rows: list[list] = [[] for _ in PIN_GROUPS]
    export_pins: Counter = Counter()
    for group_id, ((size, _), pool, row) in enumerate(zip(PIN_GROUPS, pools, rows)):
        for page in rng.sample(range(len(row)), 0 if mild else len(row) // 8):
            if not row[page].is_null:
                pool.free_blocks([row[page]])
                row[page] = pool.null_block
        live = [p for p, b in enumerate(row) if not b.is_null]
        for page in rng.sample(live, 0 if mild else len(live) // 6):
            row[page].ref_cnt += 1  # held by another request
        for page in rng.sample(live, len(live) // 6):
            row[page].ref_cnt += 1  # held by an export
            export_pins[id(row[page])] += 1
        for page in rng.sample(live, len(live) // 6):
            co_rows[group_id].append(row[page])
            row[page].ref_cnt += 1  # held by the co-owner
        free = [b for b in pool.free_block_queue.get_all_free_blocks() if not b.is_null]
        for page in rng.sample(range(len(row)), len(row) // 4):
            # The page's key lives (also) on a copy outside the table.
            key = make_block_hash_with_group_id(
                hashes[(page + 1) * (size // 16) - 1], group_id
            )
            copy = rng.choice(free if mild or rng.random() < 0.5 else held[id(pool)])
            pool._insert_block_hash(key, copy, num_tokens=size)
            block = row[page]
            if (
                rng.random() < 0.5
                and not block.is_null
                and pool.cached_block_hash_to_block.contain(key, block.block_id)
            ):
                pool._detach_block_key(key, block)
    managers = [
        SimpleNamespace(
            block_pool=pool,
            block_size=size,
            req_to_blocks={"req": row, "co": co_row},
        )
        for (size, _), pool, row, co_row in zip(PIN_GROUPS, pools, rows, co_rows)
    ]
    coordinator = SimpleNamespace(
        single_type_managers=managers, _export_pins=export_pins, block_pool=root
    )
    return rng, coordinator, request, co_owner, pools


def _pin_state(coordinator, pools):
    return (
        sorted(
            (p.namespace_id or -1, b.block_id, b.ref_cnt)
            for p in {id(p): p for p in pools}.values()
            for b in p.blocks
        ),
        sorted(coordinator._export_pins.values()),
    )


def _pin_result(out):
    block_ids, pins, relocated = out
    return (
        block_ids,
        [(pool.namespace_id or -1, block.block_id) for pool, block in pins],
        relocated,
    )


@pytest.mark.parametrize("seed", range(24))
def test_pin_export_blocks_matches_original(seed):
    rng = random.Random(seed)
    num_tokens = rng.choice([1280, 1280, 1279, 640, 700, 64, 1344, 2000])
    allow_missing = rng.random() < 0.5
    with_co_owner = seed % 3 == 0 or rng.random() < 0.5
    masks = []
    for size, _ in PIN_GROUPS:
        num_pages = num_tokens // size
        masks.append(
            None
            if rng.random() < 0.4
            else [rng.random() < 0.6 for _ in range(num_pages)]
        )
    outcomes = []
    for impl in (_pin_export_blocks_reference, KVCacheCoordinator.pin_export_blocks):
        _, coordinator, request, co_owner, pools = _pin_scenario(seed)
        try:
            out = _pin_result(
                impl(
                    coordinator,
                    request,
                    num_tokens,
                    masks,
                    allow_missing,
                    co_owner if with_co_owner else None,
                )
            )
        except ValueError as exc:
            out = repr(exc)
        outcomes.append((out, _pin_state(coordinator, pools)))
    assert outcomes[0] == outcomes[1]


def test_pin_export_blocks_scenarios_cover_every_outcome():
    kinds = Counter()
    for seed in range(24):
        for allow_missing in (False, True):
            _, coordinator, request, co_owner, _ = _pin_scenario(seed)
            try:
                _, pins, relocated = KVCacheCoordinator.pin_export_blocks(
                    coordinator,
                    request,
                    1280,
                    [None] * len(PIN_GROUPS),
                    allow_missing,
                    co_owner,
                )
            except ValueError:
                kinds["unpinnable"] += 1
                continue
            kinds["pinned"] += 1
            kinds["strict"] += not allow_missing
            kinds["relocated"] += relocated > 0
    assert all(kinds[k] for k in ("unpinnable", "pinned", "strict", "relocated"))


def _swa_reachable_mask_reference(
    start_block,
    end_block,
    alignment_tokens,
    kv_cache_spec,
    use_eagle,
    retention_interval=None,
    num_prompt_tokens=None,
):
    """``SlidingWindowManager.reachable_block_mask`` before K4."""
    if alignment_tokens is None:
        return None
    block_size = kv_cache_spec.block_size
    need = SlidingWindowManager._contiguous_blocks_for_hit(
        window_size=kv_cache_spec.sliding_window,
        block_size=block_size,
        use_eagle=use_eagle,
    )
    shift = 1 if use_eagle else 0
    mask = [False] * (end_block - start_block)
    segment_tokens = (
        alignment_tokens
        if retention_interval is None
        else (None if retention_interval == 0 else retention_interval)
    )
    if segment_tokens is not None:
        per_segment = segment_tokens // block_size
        if need >= per_segment:
            return None
        for i in range(start_block, end_block):
            if i >= shift and (i - shift) % per_segment >= per_segment - need:
                mask[i - start_block] = True
    if retention_interval is not None and num_prompt_tokens is not None:
        latest = (num_prompt_tokens - 1) // alignment_tokens * alignment_tokens
        prompt_end = num_prompt_tokens // alignment_tokens * alignment_tokens
        for boundary in {latest, prompt_end}:
            prompt_end_block = boundary // block_size + shift
            for i in range(
                max(start_block, prompt_end_block - need),
                min(end_block, prompt_end_block),
            ):
                mask[i - start_block] = True
    return mask


@pytest.mark.parametrize("use_eagle", [False, True])
@pytest.mark.parametrize("block_size,window", [(4, 8), (8, 128), (64, 128), (16, 64)])
def test_window_reachable_mask_matches_per_block_original(
    block_size, window, use_eagle
):
    spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=8,
        dtype=None,
        sliding_window=window,
    )
    rng = random.Random(block_size * 1000 + window + use_eagle)
    for alignment in (None, 256, 1024):
        for retention in (None, 0, 1024, 4096):
            if alignment is None and retention:
                continue
            for _ in range(40):
                end = rng.randint(0, 3000)
                start = rng.choice([0, rng.randint(0, end)])
                args = dict(
                    start_block=start,
                    end_block=end,
                    alignment_tokens=alignment,
                    kv_cache_spec=spec,
                    use_eagle=use_eagle,
                    retention_interval=retention,
                    num_prompt_tokens=rng.choice(
                        [None, rng.randint(1, end * block_size + 1)]
                    ),
                )
                assert SlidingWindowManager.reachable_block_mask(
                    **args
                ) == _swa_reachable_mask_reference(**args)


# (block size, namespace or None for the root pool) per group; groups 0-5
# share each page's block in the root pool.
IDX_GROUPS = [(64, None)] * 6 + [(16, None), (32, 7), (16, 8)]
IDX_BUNDLE = tuple(range(6))
IDX_BLOCKS = 72


class _IndexMetrics(_Metrics):
    def on_block_allocated(self, block, namespace_id) -> None:
        pass

    def on_block_accessed(self, block, namespace_id) -> None:
        pass

    def reset(self) -> None:
        pass


def _keys_on(pool, block):
    keys = set(pool.cached_block_hashes_by_block.get(block.block_id, ()))
    if block.block_hash is not None:
        keys.add(block.block_hash)
    return keys


def _unique_pools(pools):
    return list({id(p): p for p in pools.values()}.values())


def _assert_key_index(pools) -> None:
    for pool in _unique_pools(pools):
        for groups in pool.key_groups_by_block.values():
            assert groups
            for suffix, held in groups.items():
                # One key is held bare, several in a set.
                if isinstance(held, set):
                    assert len(held) >= 2
                    assert all(key[-4:] == suffix for key in held)
                else:
                    assert held[-4:] == suffix
        for block in pool.blocks:
            assert pool.indexed_block_key_groups(
                block.block_id
            ) == pool.recount_block_key_groups(block.block_id), (
                pool.namespace_id,
                block.block_id,
            )


def _index_coordinator(pools):
    return SimpleNamespace(
        single_type_managers=[
            SimpleNamespace(block_pool=pools[g]) for g in range(len(IDX_GROUPS))
        ]
    )


class _IndexSim:
    """Random walk over every entry point that changes a block's keys."""

    def __init__(self, seed: int, quota: float) -> None:
        self.rng = random.Random(seed)
        self.root = BlockPool(
            IDX_BLOCKS,
            enable_caching=True,
            hash_block_size=16,
            metrics_collector=_IndexMetrics(),
            prefix_cache_ratio=quota,
        )
        self.pools = {
            g: self.root
            if ns is None
            else self.root.get_or_create_namespace(ns, enable_caching=True)
            for g, (_, ns) in enumerate(IDX_GROUPS)
        }
        # (request, row per group, blocks to free per pool)
        self.requests: list = []
        self.num_requests = 0
        self.counts: Counter = Counter()

    def _pick_block(self, pool):
        return self.rng.choice(pool.blocks[1:])

    def _pick_key(self, pool, block, p_known: float = 0.85):
        keys = sorted(_keys_on(pool, block))
        if keys and self.rng.random() < p_known:
            return self.rng.choice(keys)
        return make_block_hash_with_group_id(
            _hash(self.rng, 24), self.rng.randrange(len(IDX_GROUPS))
        )

    def new_request(self) -> None:
        rng = self.rng
        pages = rng.randint(1, 4)
        root, ns7, ns8 = self.pools[0], self.pools[7], self.pools[8]
        if (
            root.get_num_free_blocks() < 5 * pages
            or ns7.get_num_free_blocks() < 2 * pages
            or ns8.get_num_free_blocks() < 4 * pages
        ):
            if self.requests:
                self.free_request(0)
            return
        # Hashes from a small space repeat, so a key can sit on several blocks.
        request = SimpleNamespace(
            request_id=f"r{self.num_requests}",
            block_hashes=[_hash(rng, 24) for _ in range(4 * pages)],
            num_prompt_tokens=64 * pages,
        )
        self.num_requests += 1
        bundle = root.get_new_blocks(pages)
        fine = root.get_new_blocks(4 * pages)
        rows = [list(bundle) for _ in IDX_BUNDLE]
        rows += [fine, ns7.get_new_blocks(2 * pages), ns8.get_new_blocks(4 * pages)]
        owned = [(root, bundle), (root, fine), (ns7, rows[7]), (ns8, rows[8])]
        self.requests.append((request, rows, owned))

    def free_request(self, index: int | None = None) -> None:
        if not self.requests:
            return
        if index is None:
            index = self.rng.randrange(len(self.requests))
        _, _, owned = self.requests.pop(index)
        for pool, blocks in owned:
            pool.free_blocks(blocks[::-1])

    def full(self) -> None:
        if not self.requests:
            return
        rng = self.rng
        request, rows, _ = rng.choice(self.requests)
        group_id = rng.randrange(len(IDX_GROUPS))
        size = IDX_GROUPS[group_id][0]
        row = rows[group_id]
        hashes = _coarse(request.block_hashes, size // 16)
        start = rng.randrange(len(row) + 1)
        end = rng.randint(start, len(row))
        suffix = group_id.to_bytes(4, "big")
        mask = []
        for page in range(start, end):
            primary = row[page].block_hash
            # cache_full_blocks asserts that a same-group primary key it
            # replaces is a shorter (partial) entry.
            replaceable = (
                primary is None
                or primary == hashes[page] + suffix
                or primary[-4:] != suffix
                or (
                    row[page].block_hash_num_tokens is not None
                    and row[page].block_hash_num_tokens < (page + 1) * size
                )
            )
            mask.append(replaceable and rng.random() < 0.9)
        self.pools[group_id].cache_full_blocks(
            request,
            row,
            start,
            end,
            size,
            group_id,
            None if all(mask) and rng.random() < 0.5 else mask,
        )

    def partial(self) -> None:
        if not self.requests:
            return
        rng = self.rng
        request, rows, _ = rng.choice(self.requests)
        group_id = rng.choice([*IDX_BUNDLE, 7])
        size = IDX_GROUPS[group_id][0]
        page = rng.randrange(len(rows[group_id]))
        self.pools[group_id].cache_partial_block(
            request,
            rows[group_id][page],
            page * size + 16 * rng.randint(1, size // 16 - 1),
            group_id,
            size,
        )

    def _random_slots(self) -> list[tuple[int, int]]:
        rng = self.rng
        slots = []
        for _ in range(rng.randint(1, 30)):
            block_id = rng.randrange(IDX_BLOCKS)
            if rng.random() < 0.4:
                slots.extend((g, block_id) for g in IDX_BUNDLE)
            else:
                slots.append((rng.randrange(len(IDX_GROUPS)), block_id))
        slots += rng.sample(slots, len(slots) // 5)
        rng.shuffle(slots)
        return slots

    def evict_slots(self) -> None:
        slots = self._random_slots()
        ref_pools = copy.deepcopy(self.pools)
        expected = _evict_block_keys_reference(_index_coordinator(ref_pools), slots)
        actual = KVCacheCoordinator.evict_block_keys(
            _index_coordinator(self.pools), slots
        )
        assert actual == expected
        assert _snapshot(self.pools) == _snapshot(ref_pools)
        assert sorted(self.root.metrics_collector.evicted) == sorted(
            ref_pools[0].metrics_collector.evicted
        )
        self.counts["evicted"] += actual

    def evict_groups(self) -> None:
        rng = self.rng
        pool = rng.choice(_unique_pools(self.pools))
        block_id = self._pick_block(pool).block_id
        group_ids = rng.sample(range(len(IDX_GROUPS)), rng.randint(1, 4))
        ref_pools = copy.deepcopy(self.pools)
        ref_pool = ref_pools[next(g for g, p in self.pools.items() if p is pool)]
        expected = sum(_evict_slot_reference(ref_pool, block_id, g) for g in group_ids)
        assert pool.evict_block_groups_keys(block_id, group_ids) == expected
        assert _snapshot(self.pools) == _snapshot(ref_pools)

    def relocate(self) -> None:
        pool = self.rng.choice(_unique_pools(self.pools))
        moves = []
        for _ in range(self.rng.randint(1, 6)):
            src, dst = self._pick_block(pool), self._pick_block(pool)
            moves.append((self._pick_key(pool, src), src, dst))
        self.counts["relocated"] += pool.relocate_block_keys(moves)

    def swap(self) -> None:
        pool = self.rng.choice(_unique_pools(self.pools))
        swaps = []
        for _ in range(self.rng.randint(1, 6)):
            # Production pairs are distinct pages of a private bundle.
            a, b = self.rng.sample(pool.blocks[1:], 2)
            key_a = self._pick_key(pool, a) if self.rng.random() < 0.9 else None
            key_b = self._pick_key(pool, b) if self.rng.random() < 0.9 else None
            swaps.append((key_a, a, key_b, b))
        self.counts["swapped"] += pool.swap_block_keys(swaps)

    def uncache_duplicate(self) -> None:
        pool = self.rng.choice(_unique_pools(self.pools))
        self.counts["uncached"] += pool.uncache_if_duplicate(self._pick_block(pool))

    def evict_blocks(self) -> None:
        self.root.evict_blocks(
            set(self.rng.sample(range(1, IDX_BLOCKS), self.rng.randint(1, 8)))
        )

    def evict_all(self) -> None:
        self.root.evict_all_cached_blocks()

    def reset(self) -> None:
        if self.rng.random() < 0.5:
            while self.requests:
                self.free_request()
        if self.root.reset_prefix_cache():
            assert all(not p.key_groups_by_block for p in _unique_pools(self.pools))
            self.counts["reset"] += 1

    def step(self) -> str:
        ops = [
            (self.new_request, 10),
            (self.free_request, 4),
            (self.full, 22),
            (self.partial, 8),
            (self.evict_slots, 14),
            (self.evict_groups, 6),
            (self.relocate, 8),
            (self.swap, 10),
            (self.uncache_duplicate, 6),
            (self.evict_blocks, 3),
            (self.evict_all, 0.5),
            (self.reset, 0.5),
        ]
        op = self.rng.choices([o for o, _ in ops], weights=[w for _, w in ops])[0]
        op()
        return op.__name__


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("quota", [0.0, 0.4])
@pytest.mark.parametrize("seed", range(6))
def test_key_index_matches_block_keys_after_every_mutation(
    seed, quota, check, monkeypatch
):
    monkeypatch.setattr(kv_cache_coordinator, "_KEY_INDEX_CHECK", check)
    mismatched = kv_cache_coordinator._key_index_check_stats["mismatched_calls"]
    sim = _IndexSim(seed, quota)
    ops: Counter = Counter()
    for _ in range(500):
        ops[sim.step()] += 1
        _assert_key_index(sim.pools)
        _snapshot(sim.pools)
    stats = kv_cache_coordinator._key_index_check_stats
    assert stats["mismatched_calls"] == mismatched
    # The walk reaches every entry point and leaves keys to evict.
    assert all(sim.counts[k] for k in ("evicted", "relocated", "swapped"))
    assert len(ops) >= 10


@pytest.mark.parametrize("group_b", [1, 2])
@pytest.mark.parametrize("primary", [False, True])
def test_swap_fast_path_moves_indexed_keys(primary, group_b):
    pool = BlockPool(8, enable_caching=True, hash_block_size=16)
    a, b = pool.get_new_blocks(2)
    key_a = make_block_hash_with_group_id(BlockHash(b"a" * 32), 1)
    key_b = make_block_hash_with_group_id(BlockHash(b"b" * 32), group_b)
    # Same-group partial and full keys on one block share an index entry.
    twin = make_block_hash_with_group_id(BlockHash(b"t" * 32), 1)
    if not primary:
        pool._insert_block_hash(
            make_block_hash_with_group_id(BlockHash(b"p" * 32), 3), a, 16
        )
        pool._insert_block_hash(
            make_block_hash_with_group_id(BlockHash(b"q" * 32), 3), b, 16
        )
    pool._insert_block_hash(key_a, a, num_tokens=16)
    pool._insert_block_hash(key_b, b, num_tokens=16)
    pool._insert_block_hash(twin, b, num_tokens=8)

    assert pool.swap_block_keys([(key_a, a, key_b, b)]) == 2

    assert key_b in _keys_on(pool, a) and key_a in _keys_on(pool, b)
    assert (a.block_hash == key_b) is primary
    _assert_key_index({0: pool})


def test_key_index_check_repairs_drift_and_evicts_without_the_index(monkeypatch):
    monkeypatch.setattr(kv_cache_coordinator, "_KEY_INDEX_CHECK", True)
    errors = []
    monkeypatch.setattr(
        kv_cache_coordinator.logger,
        "error",
        lambda msg, *args: errors.append(msg % args),
    )
    ref_coord, ref_pools, ref_metrics = _build(5)
    new_coord, new_pools, new_metrics = _build(5)
    root = new_pools[0]
    block = next(b for b in root.blocks[1:] if len(_keys_on(root, b)) >= 2)
    group_id = get_group_id(block.block_hash)
    # Drift that would make the index skip a slot whose key must go.
    del root.key_groups_by_block[block.block_id]
    slots = [(group_id, block.block_id), (0, 1), (16, 2)]

    expected = _evict_block_keys_reference(ref_coord, slots)
    actual = KVCacheCoordinator.evict_block_keys(new_coord, slots)

    assert actual == expected
    assert _snapshot(new_pools) == _snapshot(ref_pools)
    assert sorted(new_metrics.evicted) == sorted(ref_metrics.evicted)
    assert len(errors) == 1 and "mismatch on 1 of" in errors[0]
    _assert_key_index(new_pools)
