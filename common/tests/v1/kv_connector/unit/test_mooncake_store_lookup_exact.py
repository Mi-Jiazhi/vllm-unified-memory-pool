# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MooncakeStoreWorker.lookup checks the window groups only near the
full-attention hit; its result must always equal checking every candidate
block (_lookup_all), whatever the store holds."""

import hashlib
import random
from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.coordinator import (  # noqa: E501
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (
    BlobBlockHashes,
    PoolKey,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker import (
    MooncakeStoreWorker,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import (
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)

_ALIGN, _HASH_BLOCK = 256, 4


def _full(block_size):
    return MLAAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
    )


def _window(block_size, window):
    return SlidingWindowMLASpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.bfloat16,
        sliding_window=window,
    )


def _m3_stage():
    """One PP stage of the M3 Unified KV layout (window/state groups shrunk)."""
    return (
        [_full(256)]
        + [_full(64)] * 3
        + [_window(64, 128)] * 2
        + [_window(8, 128), _window(4, 8)]
    )


class _Store:
    def __init__(self, keys: set[str], fail: bool = False):
        self.keys = keys
        self.fail = fail
        self.queried = 0

    def batch_is_exist(self, keys):
        if self.fail:
            raise RuntimeError("master unreachable")
        self.queried += len(keys)
        return [1 if k in self.keys else 0 for k in keys]


def _worker(specs, *, use_eagle, retention, namespaces=1) -> MooncakeStoreWorker:
    groups = [KVCacheGroupSpec([f"l{i}"], s) for i, s in enumerate(specs)]
    worker = object.__new__(MooncakeStoreWorker)
    worker.coord = MooncakeStoreCoordinator(
        groups,
        scheduler_block_size=_ALIGN,
        hash_block_size=_HASH_BLOCK,
        use_eagle=use_eagle,
        retention_interval=retention,
    )
    worker._kv_cache_groups = worker.coord.kv_cache_groups
    worker.token_dbs = [SimpleNamespace(block_size=s.block_size) for s in specs]
    worker._lookup_key_prefixes = tuple(
        tuple(
            f"m@tp_rank:{tp}@pp_rank:{2 * g // len(specs)}@group:{g}"
            for tp in range(namespaces)
        )
        for g in range(len(specs))
    )
    worker._record_kv_connector_operation = lambda *args, **kwargs: None
    return worker


def _hashes(num_tokens: int, seed: int) -> BlobBlockHashes:
    blob = b"".join(
        hashlib.sha256(f"{seed}:{i}".encode()).digest()
        for i in range(num_tokens // _HASH_BLOCK)
    )
    return BlobBlockHashes(memoryview(blob), 32)


def _keys(worker, hashes, g, chunks):
    spec = worker._kv_cache_groups[g].kv_cache_spec
    view = worker.coord.block_hashes_for_spec(hashes, spec)
    prefixes = worker._lookup_key_prefixes[g]
    return {
        PoolKey.build_key_string(p, view[c].hex()) for c in chunks for p in prefixes
    }


def _exported(worker, hashes, length: int, tail_segments: int) -> set[str]:
    """Keys an export of the first ``length`` tokens stores."""
    masks = worker.coord.tail_mask(length, length, tail_segments)
    keys: set[str] = set()
    for g, mask in enumerate(masks):
        n = length // worker._kv_cache_groups[g].kv_cache_spec.block_size
        keys |= _keys(
            worker, hashes, g, [c for c in range(n) if mask is None or mask[c]]
        )
    return keys


_LAYOUTS = {
    "m3_sparse": dict(specs=_m3_stage() * 2, use_eagle=False, retention=4096),
    "m3_dense": dict(specs=_m3_stage() * 2, use_eagle=False, retention=None),
    "m3_eagle": dict(specs=_m3_stage() * 2, use_eagle=True, retention=4096),
    "tp2": dict(
        specs=[_full(256), _full(64), _window(64, 128), _window(8, 128)],
        use_eagle=False,
        retention=1024,
        namespaces=2,
    ),
}


@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
def test_lookup_equals_checking_every_candidate_block(layout):
    cfg = _LAYOUTS[layout]
    worker = _worker(**cfg)
    rng = random.Random(layout)
    for case in range(60):
        token_len = rng.randrange(1, 40) * _ALIGN
        hashes = _hashes(token_len + rng.choice([0, 3, 100]), seed=case)
        keys: set[str] = set()
        for _ in range(rng.randrange(0, 4)):
            length = rng.randrange(1, token_len // _ALIGN + 3) * _ALIGN
            length = min(length, len(hashes) * _HASH_BLOCK // _ALIGN * _ALIGN)
            keys |= _exported(worker, hashes, length, rng.choice([-1, 0, 2]))
        evict = rng.choice([0.0, 0.0, 0.01, 0.2])
        keys = {k for k in keys if rng.random() >= evict}
        if cfg.get("namespaces", 1) > 1 and keys and rng.random() < 0.3:
            keys -= set(rng.sample(sorted(keys), max(1, len(keys) // 10)))

        worker.store = _Store(keys)
        expected = (
            worker._lookup_all(token_len, hashes)
            if worker._first_chunks_exist(token_len, hashes)
            else 0
        )
        assert worker.lookup(token_len, hashes) == expected, (layout, case, evict)


@pytest.mark.parametrize("layout", ["m3_sparse", "m3_eagle", "m3_dense"])
def test_lookup_checks_every_block_when_the_window_hit_is_far_below(layout):
    worker = _worker(**_LAYOUTS[layout])
    token_len = 60 * _ALIGN
    hashes = _hashes(token_len, seed=11)
    # Window tails only at 20 * 256, full-attention blocks up to the end.
    keys = _exported(worker, hashes, 20 * _ALIGN, 0)
    for g in worker.coord.prefix_group_ids:
        block_size = worker._kv_cache_groups[g].kv_cache_spec.block_size
        keys |= _keys(worker, hashes, g, range(token_len // block_size))
    worker.store = _Store(keys)
    expected = worker._lookup_all(token_len, hashes)
    assert 0 < expected <= 20 * _ALIGN

    calls = []
    orig = worker._lookup_all
    worker._lookup_all = lambda *a: calls.append(a) or orig(*a)
    assert worker.lookup(token_len, hashes) == expected
    assert calls


def test_lookup_checks_far_fewer_keys_than_every_candidate():
    worker = _worker(**_LAYOUTS["m3_sparse"])
    token_len = 64 * _ALIGN
    hashes = _hashes(token_len, seed=7)
    keys = _exported(worker, hashes, token_len - 8 * _ALIGN, 2)

    worker.store = _Store(keys)
    assert worker.lookup(token_len, hashes) == token_len - 8 * _ALIGN
    fast = worker.store.queried
    worker.store = _Store(keys)
    assert worker._lookup_all(token_len, hashes) == token_len - 8 * _ALIGN
    assert fast < 0.75 * worker.store.queried


def test_lookup_reports_no_hit_when_the_store_fails():
    worker = _worker(**_LAYOUTS["m3_sparse"])
    hashes = _hashes(16 * _ALIGN, seed=3)
    worker.store = _Store(_exported(worker, hashes, 16 * _ALIGN, 2), fail=True)
    assert worker.lookup(16 * _ALIGN, hashes) == 0


@pytest.mark.parametrize("use_eagle", [False, True])
def test_lookup_mask_range_is_a_slice_of_lookup_mask(use_eagle):
    worker = _worker(_m3_stage(), use_eagle=use_eagle, retention=4096)
    coord = worker.coord
    token_len = 40 * _ALIGN
    full = coord.lookup_mask(token_len)
    rng = random.Random(use_eagle)
    for _ in range(50):
        end = rng.randrange(1, token_len // _ALIGN + 1) * _ALIGN
        start = rng.randrange(0, end + 1)
        groups = range(len(coord.kv_cache_groups))
        for g, mask in coord.lookup_mask_range(start, end, groups).items():
            block_size = coord.kv_cache_groups[g].kv_cache_spec.block_size
            first = min(end // block_size, cdiv(start, block_size))
            if full[g] is None:
                assert mask is None
            else:
                assert mask == full[g][first : end // block_size]
