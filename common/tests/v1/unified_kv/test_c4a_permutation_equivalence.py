# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Producer C4A permutation against its original implementation (copied here).

Both run on identically built producer KV cache managers; the block tables,
the keys on every block and the key map must come out the same. Which key of
a block is its primary is not compared.
"""

from unittest import mock

import numpy as np
import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashListWithBlockSize,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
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

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 64
NUM_LAYERS = 6
LAYERS = [f"model.layers.{2 * index}.attn" for index in range(NUM_LAYERS)]


@pytest.fixture(autouse=True, scope="module")
def _hash_seed():
    init_none_hash(sha256)


def _manager(hash_block_size: int) -> KVCacheManager:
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
        num_blocks=512,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec([layer], c4a) for layer in LAYERS]
        + [KVCacheGroupSpec(["indexer"], indexer)],
    )
    with mock.patch(
        "vllm.v1.core.kv_cache_coordinator.get_unified_kv_config", lambda: config
    ):
        return KVCacheManager(
            cache_config,
            max_model_len=1 << 17,
            scheduler_block_size=BLOCK_SIZE,
            hash_block_size=hash_block_size,
            enable_caching=True,
            unified_kv_policy_map=UnifiedKVPolicyMap.from_kv_cache_config(
                config, cache_config
            ),
        )


def _admit(manager, request_id, num_tokens, hash_block_size):
    request = Request(
        request_id=request_id,
        prompt_token_ids=list(range(num_tokens)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        cache_salt="shared",
        block_hasher=get_request_block_hasher(hash_block_size, sha256),
    )
    request.kv_transfer_params = {"do_remote_decode": True}
    hits, hit_tokens = manager.get_computed_blocks(request)
    assert manager.allocate_slots(
        request, request.num_prompt_tokens - hit_tokens, hit_tokens, hits
    )
    request.num_computed_tokens = request.num_prompt_tokens
    return request


def _swap_block_keys_reference(pool, swaps):
    cache = pool.cached_block_hash_to_block._cache
    extras_by_block = pool.cached_block_hashes_by_block
    fallback = []
    moved = 0
    for key_a, a, key_b, b in swaps:
        if (
            key_a is not None
            and key_b is not None
            and cache.get(key_a) is a
            and cache.get(key_b) is b
        ):
            a_primary = a.block_hash == key_a
            if a_primary == (b.block_hash == key_b):
                cache[key_a] = b
                cache[key_b] = a
                if a_primary:
                    a._block_hash, b._block_hash = key_b, key_a
                    a._block_hash_num_tokens, b._block_hash_num_tokens = (
                        b._block_hash_num_tokens,
                        a._block_hash_num_tokens,
                    )
                else:
                    extras_a = extras_by_block[a.block_id]
                    extras_b = extras_by_block[b.block_id]
                    extras_a.remove(key_a)
                    extras_a.add(key_b)
                    extras_b.remove(key_b)
                    extras_b.add(key_a)
                moved += 2
                continue
        if key_a is not None:
            fallback.append((key_a, a, b))
        if key_b is not None:
            fallback.append((key_b, b, a))
    return moved + pool.relocate_block_keys(fallback)


def _permute_reference(self, request, plan):
    """``KVCacheCoordinator.permute_unified_kv_pages`` before K5."""
    request_id = request.request_id
    h, n = plan.first_private_page, plan.num_pages
    group_by_layer = {
        layer_name: group_id
        for group_id, group in enumerate(self.kv_cache_config.kv_cache_groups)
        for layer_name in group.layer_names
    }
    managers = self._bundled_managers()
    targets = [
        self.single_type_managers[group_by_layer[layer_name]]
        for layer_name in plan.swap_a
    ]
    if {id(manager) for manager in targets} != {id(m) for m in managers}:
        raise ValueError("C4A permutation must cover exactly the bundled groups")
    rows = [manager.req_to_blocks.get(request_id, ()) for manager in managers]
    if (
        any(len(row) < n for row in rows)
        or any(
            any(a is not b for a, b in zip(row[h:n], rows[0][h:n])) for row in rows[1:]
        )
        or any(
            block.is_null or block.ref_cnt != len(managers) for block in rows[0][h:n]
        )
    ):
        raise ValueError("not private")
    key_swaps = []
    row_swaps = []
    for layer_name, manager in zip(plan.swap_a, targets):
        row = manager.req_to_blocks[request_id]
        swap_a = plan.swap_a[layer_name].tolist()
        swap_b = plan.swap_b[layer_name].tolist()
        row_swaps.append((row, swap_a, swap_b))
        num_cached = manager.num_cached_block.get(request_id, 0)
        if not manager.enable_caching or not num_cached:
            continue
        block_hashes = request.block_hashes
        if manager.block_size != self.block_pool.hash_block_size:
            block_hashes = BlockHashListWithBlockSize(
                request.block_hashes,
                self.block_pool.hash_block_size,
                manager.block_size,
            )
        suffix = make_block_hash_with_group_id(
            BlockHash(b""), manager.kv_cache_group_id
        )
        for a, b in zip(swap_a, swap_b):
            key_swaps.append(
                (
                    block_hashes[a] + suffix if a < num_cached else None,
                    row[a],
                    block_hashes[b] + suffix if b < num_cached else None,
                    row[b],
                )
            )
    for row, swap_a, swap_b in row_swaps:
        for a, b in zip(swap_a, swap_b):
            row[a], row[b] = row[b], row[a]
    if key_swaps:
        _swap_block_keys_reference(self.block_pool, key_swaps)


def _state(manager, request_ids):
    pool = manager.block_pool
    rows = {
        rid: [[b.block_id for b in row] for row in manager.coordinator.get_blocks(rid)]
        for rid in request_ids
    }
    keys = {}
    for block in pool.blocks:
        extras = pool.cached_block_hashes_by_block.get(block.block_id, set())
        assert block.block_hash is not None or not extras
        if block.block_hash is not None:
            keys[block.block_id] = frozenset({block.block_hash} | extras)
    mapping = {
        key: sorted([v.block_id] if not isinstance(v, dict) else list(v))
        for key, v in pool.cached_block_hash_to_block._cache.items()
    }
    return rows, keys, mapping, pool.cached_block_count


def _scenario(seed, hash_block_size, permute):
    """Request A is permuted and freed; B shares a prefix with A (so its
    private range starts past the hit) and is permuted while A's cached copy
    of the prefix keeps keys on other blocks."""
    rng = np.random.default_rng(seed)
    manager = _manager(hash_block_size)
    first = _admit(
        manager, "A", int(rng.integers(5, 40)) * BLOCK_SIZE + 7, hash_block_size
    )
    plans = []
    for request in (first,):
        layout = manager.get_unified_kv_c4a_layout(
            request.request_id, request.num_prompt_tokens
        )
        h, num_pages, _ = layout
        warm = {
            layer: sorted(
                rng.choice(
                    num_pages, size=max(1, num_pages // 3), replace=False
                ).tolist()
            )
            for layer in LAYERS
        }
        plan = plan_c4a_permutation(warm, num_pages, h)
        permute(manager.coordinator, request, plan)
        plans.append(plan)
    manager.free(first)
    second = _admit(
        manager, "B", first.num_prompt_tokens + 5 * BLOCK_SIZE, hash_block_size
    )
    layout = manager.get_unified_kv_c4a_layout("B", second.num_prompt_tokens)
    assert layout is not None
    h, num_pages, _ = layout
    warm = {
        layer: sorted(
            rng.choice(num_pages, size=max(1, num_pages // 2), replace=False).tolist()
        )
        for layer in LAYERS
    }
    permute(manager.coordinator, second, plan_c4a_permutation(warm, num_pages, h))
    return _state(manager, ["B"])


@pytest.mark.parametrize("hash_block_size", [16, BLOCK_SIZE])
@pytest.mark.parametrize("seed", range(6))
def test_permutation_keys_and_tables_match_original(seed, hash_block_size):
    with mock.patch.object(BlockPool, "swap_block_keys", _swap_block_keys_reference):
        expected = _scenario(seed, hash_block_size, _permute_reference)
    actual = _scenario(
        seed, hash_block_size, KVCacheCoordinator.permute_unified_kv_pages
    )
    assert actual == expected
    assert expected[1], "the scenario must leave keyed blocks"
