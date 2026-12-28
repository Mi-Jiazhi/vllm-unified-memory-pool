"""Offline microbenchmark for K3: cache_full_blocks registration.

Registers every full page of one ~100k-token request in P's group layout
(hash block 4 tokens): group 0 with 256-token blocks, 15 bundled C4A groups
with 64-token blocks sharing one physical block per page, 4 SWA groups with
64-token blocks keeping only a tail window, and 5 state groups with 4/8-token
blocks keeping only retention checkpoints. Old = original block_pool.py.
"""

import random
import time
from types import SimpleNamespace

import orig_modules

from vllm.v1.core import block_pool as new_bp
from vllm.v1.core.kv_cache_utils import BlockHash

HASH_BLOCK = 4
NUM_TOKENS = 100_000
NUM_BLOCKS = 70_000
GROUPS = (
    [(0, 256, "root", None)]
    + [(g, 64, "root", None) for g in range(1, 16)]
    + [(g, 64, "ns", "swa") for g in range(16, 20)]
    + [(g, 4 if g % 2 else 8, "ns", "ckpt") for g in range(20, 25)]
)


def build(bp_mod, seed=0):
    rng = random.Random(seed)
    root = bp_mod.BlockPool(NUM_BLOCKS, enable_caching=True, hash_block_size=HASH_BLOCK)
    hashes = [
        BlockHash(rng.randrange(1 << 64).to_bytes(32, "big"))
        for _ in range(NUM_TOKENS // HASH_BLOCK)
    ]
    request = SimpleNamespace(block_hashes=hashes)
    tables = {}
    root_pages = NUM_TOKENS // 256
    c4a_pages = NUM_TOKENS // 64
    tables[0] = root.get_new_blocks(root_pages)
    bundle = root.get_new_blocks(c4a_pages)
    for g, size, where, kind in GROUPS[1:]:
        pages = NUM_TOKENS // size
        if where == "root":
            tables[g] = bundle
        else:
            ns = root.get_or_create_namespace(g, enable_caching=True)
            if kind == "swa":
                keep = 16
            else:
                keep = pages // 64
            row = [ns.null_block] * (pages - keep) + ns.get_new_blocks(keep)
            tables[g] = row
    return root, request, tables


def masks():
    out = {}
    for g, size, where, kind in GROUPS:
        pages = NUM_TOKENS // size
        if kind == "ckpt":
            out[g] = [i % 64 == 63 for i in range(pages)]
        else:
            out[g] = None
    return out


def run(bp_mod):
    root, request, tables = build(bp_mod)
    mask_by_group = masks()
    t0 = time.perf_counter()
    for g, size, where, kind in GROUPS:
        pool = root if where == "root" else root.get_namespace(g)
        pages = NUM_TOKENS // size
        pool.cache_full_blocks(
            request, tables[g], 0, pages, size, g, block_mask=mask_by_group[g]
        )
    spent = time.perf_counter() - t0
    state = []
    for pool in (root, *root.namespace_pools.values()):
        state.append(
            (
                {
                    k: sorted(
                        [v.block_id] if not isinstance(v, dict) else list(v)
                    )
                    for k, v in pool.cached_block_hash_to_block._cache.items()
                },
                {
                    b.block_id: frozenset(
                        {b.block_hash}
                        | pool.cached_block_hashes_by_block.get(b.block_id, set())
                    )
                    for b in pool.blocks
                    if b.block_hash is not None
                },
                pool.cached_block_count,
            )
        )
    return spent, state


def main():
    old_bp = orig_modules.old_block_pool()
    res = {}
    for name, mod in (("old", old_bp), ("new", new_bp)):
        times = []
        for _ in range(3):
            spent, state = run(mod)
            times.append(spent)
        res[name] = state
        print(f"K3 cache_full_blocks, all groups: {name} {min(times) * 1e3:7.1f} ms")
    assert res["old"] == res["new"], "K3 results differ"
    print("  results identical")


if __name__ == "__main__":
    main()
