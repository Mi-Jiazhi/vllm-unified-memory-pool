"""Offline microbenchmark for K5: permute_unified_kv_pages of one finished
~100k-token producer request, with the real KVCacheManager and C4A bundle
allocator: 30 bundled C4A groups (64-token blocks, both pipeline stages) plus
one indexer group, every prompt page keyed, ~40% warm pages per layer.
Old = the original coordinator and BlockPool.swap/relocate_block_keys."""

import time
from unittest import mock

import numpy as np
import orig_modules
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
)
from vllm.v1.request import Request
from vllm.v1.unified_kv.c4a_permutation import plan_c4a_permutation
from vllm.v1.unified_kv.config import UnifiedKVConfig
from vllm.v1.unified_kv.policy import UnifiedKVPolicyMap

BLOCK = 64
HASH_BLOCK = 4
NUM_LAYERS = 30
LAYERS = [f"model.layers.{i}.attn" for i in range(NUM_LAYERS)]
NUM_TOKENS = 100_000


def make_manager():
    config = UnifiedKVConfig(
        enabled=True,
        role="producer",
        producer_apc=True,
        conserve_pool=True,
        peer_fetch_enabled=True,
        csa_storage_page_size=16,
        producer_c4a_permute=True,
    )
    c4a = MLAAttentionSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=4,
        model_version="deepseek_v4",
    )
    indexer = FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    cache_config = KVCacheConfig(
        num_blocks=8000,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec([layer], c4a) for layer in LAYERS]
        + [KVCacheGroupSpec(["indexer"], indexer)],
    )
    with mock.patch(
        "vllm.v1.core.kv_cache_coordinator.get_unified_kv_config", lambda: config
    ):
        manager = KVCacheManager(
            cache_config,
            max_model_len=1 << 18,
            scheduler_block_size=BLOCK,
            hash_block_size=HASH_BLOCK,
            enable_caching=True,
            unified_kv_policy_map=UnifiedKVPolicyMap.from_kv_cache_config(
                config, cache_config
            ),
        )
    return manager


def setup(seed):
    manager = make_manager()
    request = Request(
        request_id="A",
        prompt_token_ids=list(range(NUM_TOKENS)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        cache_salt="shared",
        block_hasher=get_request_block_hasher(HASH_BLOCK, sha256),
    )
    request.kv_transfer_params = {"do_remote_decode": True}
    hits, hit_tokens = manager.get_computed_blocks(request)
    assert manager.allocate_slots(
        request, request.num_prompt_tokens - hit_tokens, hit_tokens, hits
    )
    request.num_computed_tokens = request.num_prompt_tokens
    first, num_pages, _ = manager.get_unified_kv_c4a_layout(
        "A", request.num_prompt_tokens
    )
    rng = np.random.default_rng(seed)
    budget = int(np.ceil(num_pages * 0.4))
    warm = {
        layer: sorted(rng.choice(num_pages, size=budget, replace=False).tolist())
        for layer in LAYERS
    }
    plan = plan_c4a_permutation(warm, num_pages, first)
    return manager, request, plan


def state(manager):
    pool = manager.block_pool
    rows = [
        [b.block_id for b in row] for row in manager.coordinator.get_blocks("A")
    ]
    keys = {
        b.block_id: frozenset(
            {b.block_hash} | pool.cached_block_hashes_by_block.get(b.block_id, set())
        )
        for b in pool.blocks
        if b.block_hash is not None
    }
    mapping = {
        k: sorted([v.block_id] if not isinstance(v, dict) else list(v))
        for k, v in pool.cached_block_hash_to_block._cache.items()
    }
    return rows, keys, mapping, pool.cached_block_count


def main():
    init_none_hash(sha256)
    old_bp = orig_modules.old_block_pool()
    old_coord = orig_modules.old_coordinator()
    res = {}
    for name in ("old", "new"):
        times = []
        for rep in range(3):
            manager, request, plan = setup(rep)
            coord = manager.coordinator
            if name == "old":
                with mock.patch.object(
                    BlockPool, "swap_block_keys", old_bp.BlockPool.swap_block_keys
                ), mock.patch.object(
                    BlockPool, "relocate_block_keys", old_bp.BlockPool.relocate_block_keys
                ), mock.patch.object(
                    KVCacheCoordinator,
                    "_private_bundle",
                    old_coord.KVCacheCoordinator._private_bundle,
                ):
                    t0 = time.perf_counter()
                    old_coord.KVCacheCoordinator.permute_unified_kv_pages(
                        coord, request, plan
                    )
                    times.append(time.perf_counter() - t0)
            else:
                t0 = time.perf_counter()
                KVCacheCoordinator.permute_unified_kv_pages(coord, request, plan)
                times.append(time.perf_counter() - t0)
            if rep == 0:
                res[name] = state(manager)
                slots = plan.num_swapped_slots
        print(f"K5 permute ({slots} swapped slots): {name} {min(times) * 1e3:7.1f} ms")
    assert res["old"] == res["new"], "K5 results differ"
    print("  results identical (rows, keys per block, key map, cached count)")


if __name__ == "__main__":
    main()
