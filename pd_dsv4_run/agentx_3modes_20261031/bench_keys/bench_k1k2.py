"""Offline microbenchmark for K1 (worker metadata merge) and K2 (slot eviction).

Old = the pre-change code, copied here; new = the code in the tree on
PYTHONPATH. Both run on identically built pools and the results are compared.

    .venv/bin/python bench_k1k2.py [--slots 100000] [--keyless 0.5] [--multi 0.5]
"""

import argparse
import random
import time
from types import SimpleNamespace

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_group_id,
    make_block_hash_with_group_id,
)
from vllm.v1.unified_kv.warm_metadata import UnifiedKVWarmPageWorkerMetadata

C4A = tuple(range(1, 16))


def build(num_blocks, keyed_blocks, seed):
    """Root pool shared by group 0 and the 15 C4A groups; C4A blocks keyed for
    all 15 groups (one key per group), some hashes duplicated on other blocks."""
    rng = random.Random(seed)
    pool = BlockPool(num_blocks, enable_caching=True, hash_block_size=4)
    for block_id in keyed_blocks:
        block = pool.blocks[block_id]
        page_hash = BlockHash(rng.randrange(1 << 40).to_bytes(32, "big"))
        for g in C4A:
            pool._insert_block_hash(
                make_block_hash_with_group_id(page_hash, g), block, num_tokens=64
            )
    coord = SimpleNamespace(
        single_type_managers=[SimpleNamespace(block_pool=pool) for _ in range(48)]
    )
    return pool, coord


def snapshot(pool):
    keys = {}
    for block in pool.blocks:
        ks = set(pool.cached_block_hashes_by_block.get(block.block_id, ()))
        if block.block_hash is not None:
            ks.add(block.block_hash)
        if ks:
            keys[block.block_id] = frozenset(ks)
    return keys, len(pool.cached_block_hash_to_block), pool.cached_block_count


def old_evict_slot(pool, block_id, group_id):
    block = pool.blocks[block_id]
    keys = [
        key
        for key in (block.block_hash, *pool.cached_block_hashes_by_block.get(block_id, ()))
        if key is not None and get_group_id(key) == group_id
    ]
    live = [k for k in keys if pool.cached_block_hash_to_block.contain(k, block_id)]
    for key in keys:
        pool._detach_block_key(key, block)
    if keys and block.block_hash is None and pool.metrics_collector:
        pool.metrics_collector.on_block_evicted(block, pool.namespace_id)
    pool._emit_block_removed_events(live)
    return bool(live)


def old_evict_block_keys(coord, slots):
    evicted = 0
    for group_id, block_id in slots:
        if not 0 <= group_id < len(coord.single_type_managers):
            raise IndexError
        pool = coord.single_type_managers[group_id].block_pool
        if not 0 <= block_id < len(pool.blocks):
            raise IndexError
        evicted += old_evict_slot(pool, block_id, group_id)
    return evicted


def old_aggregate_swapped(a, b):
    return tuple(sorted(set(a) | set(b)))


def bench_k2(args):
    rng = random.Random(0)
    num_blocks = args.blocks
    # Slots: a fraction `multi` from whole-bundle write-backs (15 groups of
    # one block), the rest single C4A slots; blocks are keyless with
    # probability `keyless`.
    slots = set()
    blocks_used = set()
    while len(slots) < args.slots:
        block_id = rng.randrange(1, num_blocks)
        blocks_used.add(block_id)
        if rng.random() < args.multi:
            slots.update((g, block_id) for g in C4A)
        else:
            slots.add((rng.choice(C4A), block_id))
    keyed = [b for b in sorted(blocks_used) if rng.random() >= args.keyless]
    # Plus unrelated keyed blocks the eviction must leave alone.
    others = rng.sample(range(1, num_blocks), num_blocks // 4)
    keyed = sorted(set(keyed) | set(others))
    print(
        f"K2: {len(slots)} slots on {len(blocks_used)} blocks, "
        f"{len(keyed)} keyed blocks in a {num_blocks}-block pool"
    )
    res = {}
    for name, fn in (
        ("old", old_evict_block_keys),
        ("new", KVCacheCoordinator.evict_block_keys),
    ):
        times = []
        for rep in range(args.reps):
            pool, coord = build(num_blocks, keyed, 1)
            t0 = time.perf_counter()
            ret = fn(coord, slots)
            times.append(time.perf_counter() - t0)
        res[name] = (ret, snapshot(pool))
        print(f"  {name}: {min(times) * 1e3:8.1f} ms (min of {args.reps}), ret={ret}")
    assert res["old"] == res["new"], "K2 results differ"
    print("  results identical")


def bench_k1(args):
    rng = random.Random(1)
    shared = [(rng.choice(C4A), rng.randrange(1, args.blocks)) for _ in range(args.k1_slots)]
    metas = []
    for rank in range(8):
        slots = tuple(rng.sample(shared, len(shared)))
        metas.append(
            UnifiedKVWarmPageWorkerMetadata.from_candidates(
                {}, worker_ranks=(rank,), expected_workers=8, swapped_blocks=slots
            )
        )
    t0 = time.perf_counter()
    merged = metas[0].swapped_blocks
    for meta in metas[1:]:
        merged = old_aggregate_swapped(merged, meta.swapped_blocks)
    old_s = time.perf_counter() - t0
    old_set = set(merged)
    t0 = time.perf_counter()
    out = metas[0]
    for meta in metas[1:]:
        out = out.aggregate(meta)
    new_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pending = set()
    pending.update(out.swapped_blocks)
    update_s = time.perf_counter() - t0
    assert pending == old_set
    print(
        f"K1: 8 x {args.k1_slots} slots: old merge {old_s * 1e3:.1f} ms, "
        f"new merge {new_s * 1e3:.1f} ms (+ scheduler set.update "
        f"{update_s * 1e3:.1f} ms over {len(out.swapped_blocks)} entries); "
        "slot sets identical"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slots", type=int, default=100_000)
    parser.add_argument("--blocks", type=int, default=60_000)
    parser.add_argument("--keyless", type=float, default=0.5)
    parser.add_argument("--multi", type=float, default=0.5)
    parser.add_argument("--k1-slots", type=int, default=25_000)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    bench_k1(args)
    bench_k2(args)


if __name__ == "__main__":
    main()
