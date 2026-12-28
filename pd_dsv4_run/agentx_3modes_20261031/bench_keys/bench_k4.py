"""Offline microbenchmark for K4: pin_export_blocks of one handoff export.

A finished ~100k-token request in P's group layout (hash block 4 tokens):
group 0 (256-token blocks) and 15 bundled C4A groups (64-token blocks, one
shared physical block per page) select every page; 4 SWA groups (64) and 5
state groups (4 / 8) select sparse checkpoint tails whose own blocks the
window already freed, half of them keyed on a surviving copy. Old = the
original coordinator / BlockHashListWithBlockSize.
"""

import random
import time
from collections import Counter
from types import SimpleNamespace

import orig_modules

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id

HASH_BLOCK = 4
NUM_TOKENS = 100_000
GROUPS = (
    [(0, 256, "root", None)]
    + [(g, 64, "root", None) for g in range(1, 16)]
    + [(g, 64, "ns", "swa") for g in range(16, 20)]
    + [(g, 4 if g % 2 else 8, "ns", "state") for g in range(20, 25)]
)
CHECKPOINT = 4096


def build(seed=0):
    rng = random.Random(seed)
    root = BlockPool(70_000, enable_caching=True, hash_block_size=HASH_BLOCK)
    hashes = [
        BlockHash(rng.randrange(1 << 64).to_bytes(32, "big"))
        for _ in range(NUM_TOKENS // HASH_BLOCK)
    ]
    request = SimpleNamespace(request_id="req", block_hashes=hashes)
    bundle = root.get_new_blocks(NUM_TOKENS // 64)
    for block in bundle:
        block.ref_cnt = 15
    managers, masks = [], []
    for g, size, where, kind in GROUPS:
        pages = NUM_TOKENS // size
        pool = root if where == "root" else root.get_or_create_namespace(
            g, enable_caching=True
        )
        if g == 0:
            row = root.get_new_blocks(pages)
        elif where == "root":
            row = list(bundle)
        else:
            keep = 3 if kind == "swa" else 2
            row = [pool.null_block] * (pages - keep) + pool.get_new_blocks(keep)
        pool.cache_full_blocks(request, row, 0, pages, size, g)
        mask = None
        if kind is not None:
            per = CHECKPOINT // size
            need = 2
            mask = [i % per >= per - need or i >= pages - need for i in range(pages)]
            # Half the freed tails survive on a keyed copy.
            free = pool.free_block_queue.get_all_free_blocks()[1:]
            for i in range(pages):
                if mask[i] and row[i].is_null and rng.random() < 0.5:
                    key = make_block_hash_with_group_id(
                        hashes[(i + 1) * (size // HASH_BLOCK) - 1], g
                    )
                    pool._insert_block_hash(key, rng.choice(free), num_tokens=size)
        managers.append(
            SimpleNamespace(block_pool=pool, block_size=size, req_to_blocks={"req": row})
        )
        masks.append(mask)
    coordinator = SimpleNamespace(single_type_managers=managers, _export_pins=Counter())
    return coordinator, request, masks


def main():
    old_coord = orig_modules.old_coordinator()
    res = {}
    for name, fn in (
        ("old", old_coord.KVCacheCoordinator.pin_export_blocks),
        ("new", KVCacheCoordinator.pin_export_blocks),
    ):
        times = []
        for _ in range(7):
            coordinator, request, masks = build()
            t0 = time.perf_counter()
            block_ids, pins, relocated = fn(
                coordinator, request, NUM_TOKENS, masks, True
            )
            times.append(time.perf_counter() - t0)
        res[name] = (
            block_ids,
            [(p.namespace_id, b.block_id) for p, b in pins],
            relocated,
        )
        print(
            f"K4 pin_export_blocks: {name} {min(times) * 1e3:7.1f} ms "
            f"(pins={len(pins)}, relocated={relocated})"
        )
    assert res["old"] == res["new"], "K4 results differ"
    print("  results identical (block ids, pin order, relocated)")


if __name__ == "__main__":
    main()
