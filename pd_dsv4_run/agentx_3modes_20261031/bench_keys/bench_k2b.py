"""Offline microbenchmark for K2b (per-(block, group) key index) at the online
eviction shape of k1_keys_m3_p64.

Old = K2 (block_pool / kv_cache_coordinator of trees/headrb1_keys), new = the
code on PYTHONPATH. Both run on identically built pools; the return value and
every block's key set are compared.

Shape (7.1.5): ~73k slots on ~18k blocks (about 4 slots per block), 30 C4A
groups (both PP stages) on one pool, ~27 keys on a keyed block, 10% keyless
blocks, 9.5% of the slots hit a live key.

    KEYS_ORIG_DIR=/dockerdata/agentx_repro/trees/headrb1_keys \
        .venv/bin/python bench_k2b.py [--blocks 18000] [--hit 0.095]
"""

import argparse
import os
import random
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("KEYS_ORIG_DIR", "/dockerdata/agentx_repro/trees/headrb1_keys")
os.environ.setdefault("KEYS_ORIG_TREE", os.environ["KEYS_ORIG_DIR"])

import orig_modules  # noqa: E402

from vllm.v1.core import block_pool as new_block_pool  # noqa: E402
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    BlockHash,
    make_block_hash_with_group_id,
)

# Two PP stages of 24 groups each; groups 1-15 of each stage are C4A.
C4A = tuple(range(1, 16)) + tuple(range(25, 40))
NUM_GROUPS = 48


def plan(args):
    """Which keys sit on which block, and the overwritten slots."""
    rng = random.Random(0)
    block_ids = rng.sample(range(1, args.pool_blocks), args.blocks)
    keys: dict[int, list[int]] = {}
    slots: set[tuple[int, int]] = set()
    for block_id in block_ids:
        slot_groups = rng.sample(C4A, args.slots_per_block)
        slots.update((g, block_id) for g in slot_groups)
        if rng.random() < args.keyless:
            continue
        missing = {g for g in slot_groups if rng.random() >= args.hit / 0.9}
        keys[block_id] = [g for g in C4A if g not in missing]
    others = set(rng.sample(range(1, args.pool_blocks), args.others)) - set(keys)
    for block_id in others:
        keys[block_id] = list(C4A)
    hashes = {
        block_id: BlockHash(rng.randrange(1 << 60).to_bytes(32, "big"))
        for block_id in keys
    }
    return keys, hashes, slots


def build(module, args, keys, hashes):
    pool = module.BlockPool(args.pool_blocks, enable_caching=True, hash_block_size=4)
    for block_id, groups in keys.items():
        block = pool.blocks[block_id]
        for g in groups:
            pool._insert_block_hash(
                make_block_hash_with_group_id(hashes[block_id], g),
                block,
                num_tokens=64,
            )
    coord = SimpleNamespace(
        single_type_managers=[
            SimpleNamespace(block_pool=pool) for _ in range(NUM_GROUPS)
        ]
    )
    return pool, coord


def snapshot(pool):
    out = {}
    for block in pool.blocks:
        ks = set(pool.cached_block_hashes_by_block.get(block.block_id, ()))
        if block.block_hash is not None:
            ks.add(block.block_hash)
        if ks:
            out[block.block_id] = frozenset(ks)
    return out, len(pool.cached_block_hash_to_block), pool.cached_block_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-blocks", type=int, default=60_000)
    parser.add_argument("--blocks", type=int, default=18_000)
    parser.add_argument("--slots-per-block", type=int, default=4)
    parser.add_argument("--keyless", type=float, default=0.10)
    parser.add_argument("--hit", type=float, default=0.095)
    parser.add_argument("--others", type=int, default=6_000)
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()

    old_pool_mod = orig_modules.old_block_pool()
    old_coord_mod = orig_modules.old_coordinator(old_pool_mod)
    keys, hashes, slots = plan(args)
    keyed = sum(1 for g in keys.values() if g)
    num_keys = sum(len(g) for g in keys.values())
    hits = sum(1 for g, b in slots if g in keys.get(b, ()))
    print(
        f"K2b: {len(slots)} slots on {args.blocks} blocks; {keyed} keyed blocks "
        f"({num_keys / max(keyed, 1):.1f} keys each); slots hitting a live key "
        f"{hits / len(slots):.1%}"
    )
    results = {}
    for name, module, evict in (
        ("K2 ", old_pool_mod, old_coord_mod.KVCacheCoordinator.evict_block_keys),
        ("K2b", new_block_pool, KVCacheCoordinator.evict_block_keys),
    ):
        times = []
        for _ in range(args.reps):
            pool, coord = build(module, args, keys, hashes)
            t0 = time.perf_counter()
            ret = evict(coord, slots)
            times.append(time.perf_counter() - t0)
        results[name.strip()] = (ret, snapshot(pool))
        times.sort()
        print(
            f"  {name}: min {times[0] * 1e3:7.1f} ms  median "
            f"{times[len(times) // 2] * 1e3:7.1f} ms  ret={ret}"
        )
    assert results["K2"] == results["K2b"], "K2 and K2b results differ"
    print("  results identical")


if __name__ == "__main__":
    main()
