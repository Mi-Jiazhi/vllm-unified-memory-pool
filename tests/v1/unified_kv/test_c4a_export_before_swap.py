# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for C4A export-before-swap (WP1) and key control plane (WP3/WP4)."""

from __future__ import annotations

import queue
import re
import threading
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.v1.unified_kv.test_c4a_permutation_manager import (
    BLOCK_SIZE,
    LAYERS,
    NUM_LAYERS,
    _admit,
    _manager,
    _random_warm,
    _request,
    _rows,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.coordinator import (
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (
    ChunkedTokenDatabase,
    KeyMetadata,
    LoadSpec,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.scheduler import (
    MooncakeStoreScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker import (
    KVCacheStoreRecvingThread,
    KVCacheStoreSendingThread,
    MooncakeStoreWorker,
    _build_coalesced_bundles,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
)
from vllm.v1.request import RequestStatus
from vllm.v1.unified_kv.c4a_permutation import (
    C4A_PERMUTATION_STATS,
    C4APermuteSpec,
    PackedSlotRegion,
    build_producer_layer_geometry,
    packed_storage_bytes,
    plan_c4a_permutation,
)
from vllm.v1.unified_kv.config import (
    POST_DISPATCH_ITEMS,
    defer_c4a_swap_until_handoff,
    get_unified_kv_config,
)
from vllm.v1.unified_kv.export_gate import reset_handoff_export_gate
from vllm.v1.unified_kv.handoff import UnifiedKVRequestHandoff
from vllm.v1.unified_kv.warm_metadata import (
    UnifiedKVWarmPageCandidate,
    UnifiedKVWarmPageWorkerMetadata,
)

_BASE_PRODUCER_ENV = {
    "UNIFIED_KV": "1",
    "UNIFIED_KV_ROLE": "producer",
    "UNIFIED_KV_CONSERVE_POOL": "1",
    "UNIFIED_KV_PEER_FETCH": "1",
    "UNIFIED_KV_PRODUCER_APC": "1",
    "UNIFIED_KV_APC_RESTORE": "1",
    "UNIFIED_KV_STORE_EXPORT": "1",
}


@pytest.fixture(autouse=True, scope="module")
def _hash_seed():
    init_none_hash(sha256)


def test_config_post_dispatch_and_c4a_keys_and_coalesce_gate():
    assert {
        "swap_block_keys",
        "evict_c4a_keys",
        "permute_keys",
    } <= POST_DISPATCH_ITEMS

    cfg = get_unified_kv_config(
        {
            **_BASE_PRODUCER_ENV,
            "UNIFIED_KV_PRODUCER_C4A_PERMUTE": "1",
            "UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK": "1",
            "UNIFIED_KV_POST_DISPATCH": (
                "promote_keys,frees,swap_block_keys,evict_c4a_keys"
            ),
            "UNIFIED_KV_C4A_PERMUTE_KEYS": "evict",
            "UNIFIED_KV_C4A_PERMUTE_KEYS_AUTO_THRESHOLD": "0.005",
        }
    )
    assert cfg.producer_c4a_permute
    assert cfg.store_export_at_handoff
    assert cfg.c4a_export_before_swap
    assert defer_c4a_swap_until_handoff(cfg)
    assert cfg.c4a_permute_keys == "evict"
    assert cfg.c4a_permute_keys_auto_threshold == pytest.approx(0.005)
    assert {"swap_block_keys", "evict_c4a_keys"} <= cfg.post_dispatch

    with pytest.raises(ValueError, match="UNIFIED_KV_C4A_EXPORT_BEFORE_SWAP=1"):
        get_unified_kv_config(
            {
                **_BASE_PRODUCER_ENV,
                "UNIFIED_KV_PRODUCER_C4A_PERMUTE": "1",
                "UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK": "1",
                "UNIFIED_KV_STORE_EXPORT_AT_HANDOFF": "1",
                "UNIFIED_KV_C4A_EXPORT_BEFORE_SWAP": "0",
            }
        )

    with pytest.raises(ValueError, match="UNIFIED_KV_C4A_PERMUTE_KEYS"):
        get_unified_kv_config(
            {**_BASE_PRODUCER_ENV, "UNIFIED_KV_C4A_PERMUTE_KEYS": "bogus"}
        )


def test_wp3_post_dispatch_swap_block_keys_overlaps_and_succeeds(monkeypatch):
    manager = _manager(monkeypatch, caching=True, permute=True)
    rng = np.random.default_rng(11)
    req = _request("R1", 6 * BLOCK_SIZE)
    _admit(manager, req)
    req.num_computed_tokens = 6 * BLOCK_SIZE
    manager.cache_blocks(req, 6 * BLOCK_SIZE)

    layout = manager.get_unified_kv_c4a_layout("R1", 6 * BLOCK_SIZE)
    assert layout is not None
    h, n, _ = layout
    warm = _random_warm(rng, n)
    plan = plan_c4a_permutation(warm, n, h)
    assert plan.num_swapped_slots > 0

    before_rows = [list(r) for r in _rows(manager, "R1")]
    deferred_fn = manager.permute_unified_kv_pages(
        req, plan, key_mode="swap", defer_keys=True
    )
    assert deferred_fn is not None

    # Rows are ALREADY permuted synchronously for NIXL handoff:
    after_rows = _rows(manager, "R1")
    for g_idx, layer in enumerate(LAYERS):
        expected = list(before_rows[g_idx])
        for a, b in zip(plan.swap_a[layer].tolist(), plan.swap_b[layer].tolist()):
            expected[a], expected[b] = expected[b], expected[a]
        assert after_rows[g_idx] == expected

    # Keys are still in pre-swap positions until post_dispatch executes:
    deferred_fn()

    # After post_dispatch runs, every C4A key points to its post-swap block:
    pool = manager.block_pool
    for g_idx in range(NUM_LAYERS):
        suffix = make_block_hash_with_group_id(BlockHash(b""), g_idx)
        for p in range(n):
            key = req.block_hashes[p] + suffix
            assert pool.cached_block_hash_to_block.contain(
                key, after_rows[g_idx][p].block_id
            )


def test_wp3_post_dispatch_swap_fails_closed_on_intermediate_eviction(monkeypatch):
    """Mandatory WP3 invariant: if evict_blocks or writeback eviction happens
    between row swap and post_dispatch key swap, the closure MUST NOT resurrect
    stale keys onto evicted/overwritten blocks."""
    manager = _manager(monkeypatch, caching=True, permute=True)
    rng = np.random.default_rng(19)
    req = _request("R_race", 6 * BLOCK_SIZE)
    _admit(manager, req)
    req.num_computed_tokens = 6 * BLOCK_SIZE
    manager.cache_blocks(req, 6 * BLOCK_SIZE)

    h, n, _ = manager.get_unified_kv_c4a_layout("R_race", 6 * BLOCK_SIZE)
    plan = plan_c4a_permutation(_random_warm(rng, n), n, h)
    assert plan.num_swapped_slots > 0

    deferred_fn = manager.permute_unified_kv_pages(
        req, plan, key_mode="swap", defer_keys=True
    )
    assert deferred_fn is not None

    # Pick a swapped destination block b and evict it BEFORE deferred_fn runs:
    first_layer = next(lyr for lyr in LAYERS if plan.swap_a[lyr].size > 0)
    pos_a = int(plan.swap_a[first_layer][0])
    # After row swap, after_rows[0][pos_a] holds the old block b!
    victim_block = _rows(manager, "R_race")[0][pos_a]
    manager.block_pool.evict_blocks({victim_block.block_id})

    aborted_before = C4A_PERMUTATION_STATS.swap_keys_aborted_to_evict
    deferred_fn()
    assert C4A_PERMUTATION_STATS.swap_keys_aborted_to_evict == aborted_before + 1

    # No C4A key may point to victim_block (or any private C4A block of R_race):
    pool = manager.block_pool
    for g_idx in range(NUM_LAYERS):
        suffix = make_block_hash_with_group_id(BlockHash(b""), g_idx)
        for p in range(h, n):
            key = req.block_hashes[p] + suffix
            assert pool.cached_block_hash_to_block.get_one_block(key) is None
    # Meanwhile non-C4A group (index group NUM_LAYERS) keeps its keys intact!
    idx_suffix = make_block_hash_with_group_id(BlockHash(b""), NUM_LAYERS)
    idx_block = _rows(manager, "R_race")[NUM_LAYERS][0]
    assert pool.cached_block_hash_to_block.contain(
        req.block_hashes[0] + idx_suffix, idx_block.block_id
    )


@pytest.mark.parametrize("defer_keys", [False, True])
def test_wp4_evict_and_auto_modes_skip_swap_block_keys(monkeypatch, defer_keys):
    manager = _manager(monkeypatch, caching=True, permute=True)
    rng = np.random.default_rng(23)
    req = _request("R_evict", 6 * BLOCK_SIZE)
    _admit(manager, req)
    req.num_computed_tokens = 6 * BLOCK_SIZE
    manager.cache_blocks(req, 6 * BLOCK_SIZE)

    h, n, _ = manager.get_unified_kv_c4a_layout("R_evict", 6 * BLOCK_SIZE)
    warm = _random_warm(rng, n)
    plan = plan_c4a_permutation(warm, n, h)

    swap_spy = MagicMock(wraps=manager.block_pool.swap_block_keys)
    monkeypatch.setattr(manager.block_pool, "swap_block_keys", swap_spy)

    fn = manager.permute_unified_kv_pages(
        req, plan, key_mode="evict", defer_keys=defer_keys
    )
    if defer_keys:
        assert fn is not None
        fn()
    else:
        assert fn is None

    swap_spy.assert_not_called()

    # C4A keys in [h, n) are evicted, while warm_release still frees whole blocks!
    pool = manager.block_pool
    for g_idx in range(NUM_LAYERS):
        suffix = make_block_hash_with_group_id(BlockHash(b""), g_idx)
        for p in range(h, n):
            assert (
                pool.cached_block_hash_to_block.get_one_block(
                    req.block_hashes[p] + suffix
                )
                is None
            )

    pages_by_group = {g_idx: list(warm[layer]) for g_idx, layer in enumerate(LAYERS)}
    released = manager.release_unified_kv_pages("R_evict", pages_by_group)
    freed_whole = {
        b.block_id
        for g_idx, blks in released.items()
        if g_idx < NUM_LAYERS
        for b in blks
        if b.ref_cnt == 0
    }
    assert len(freed_whole) == n - plan.freed_from

    # Verify Scheduler auto heuristic:
    sched = object.__new__(Scheduler)
    sched._c4a_permute_keys_mode = "auto"
    sched._c4a_permute_keys_auto_threshold = 0.01
    sched._c4a_local_hit_window = deque([(0, 10000)] * 10, maxlen=64)
    assert sched._effective_c4a_permute_key_mode() == "evict"
    sched._c4a_local_hit_window = deque([(2000, 10000)] * 10, maxlen=64)
    assert sched._effective_c4a_permute_key_mode() == "swap"


def test_wp1_scheduler_pins_pre_swap_blocks_then_publishes_post_swap(
    monkeypatch, caplog
):
    """Scheduler settle order reversal: handoff export pins pre-permutation
    homogeneous bundle blocks (relocated_pages == 0), then row swap runs so
    NIXL request_finished_all_groups receives post-permutation block_ids."""
    manager = _manager(monkeypatch, caching=True, permute=True)
    rng = np.random.default_rng(31)
    num_pages = 8  # 8 * 64 = 512 tokens (2 full 256-token lcm segments)
    req = _request("R_ho", num_pages * BLOCK_SIZE)
    _admit(manager, req)
    req.num_computed_tokens = num_pages * BLOCK_SIZE
    manager.cache_blocks(req, num_pages * BLOCK_SIZE)

    pre_swap_ids = manager.get_block_ids("R_ho")
    # Before permutation, all C4A groups have identical block_ids:
    for g in range(1, NUM_LAYERS):
        assert pre_swap_ids[g] == pre_swap_ids[0]

    warm = _random_warm(rng, num_pages)
    plan = plan_c4a_permutation(warm, num_pages, 0)
    assert plan.num_swapped_slots > 0

    pinned_in_export: list[tuple[list[int], ...]] = []
    held_leases: list[object] = []
    published_in_nixl: list[tuple[list[int], ...]] = []
    committed_reqs: list[str] = []

    from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA

    class _OrderCheckingConnector(SupportsHMA):
        unified_kv_c4a_permute_enabled = True

        def plan_unified_kv_producer_layout(self, r):
            assert r is req
            return plan

        def prepare_unified_kv_producer_handoff(self, r):
            return UnifiedKVRequestHandoff(
                request_id=r.request_id,
                warm_pages_by_layer={lyr: list(warm[lyr]) for lyr in LAYERS},
                transfer_mode_by_layer={lyr: "partial" for lyr in LAYERS},
                logical_page_count_by_layer={lyr: num_pages for lyr in LAYERS},
                storage_page_size_by_layer={lyr: 16 for lyr in LAYERS},
                remote_owner_by_layer={lyr: "eng0" for lyr in LAYERS},
            )

        def on_unified_kv_handoff(self, prefix):
            masks = [None] * len(pre_swap_ids)
            lease = prefix.pin(num_pages * BLOCK_SIZE, masks, allow_missing=False)
            assert lease.relocated_pages == 0
            pinned_in_export.append(lease.block_ids)
            assert prefix.c4a_first_private_page == 0
            # Keep lease HELD across permute_unified_kv_pages (as in real
            # MooncakeStoreScheduler) to verify _private_bundle subtracts
            # _export_pins!
            held_leases.append(lease)
            return True

        def commit_unified_kv_c4a_permute(self, request_id, **_kwargs):
            committed_reqs.append(request_id)

        def request_finished(self, r, block_ids):
            return True, {"remote_block_ids": (block_ids,)}

        def request_finished_all_groups(self, r, block_ids):
            published_in_nixl.append(block_ids)
            return True, {"remote_block_ids": block_ids}

        def hold_peer_fetch_binding(self, request_id):
            pass

    sched = object.__new__(Scheduler)
    sched._c4a_permute_enabled = True
    sched._c4a_export_before_swap = True
    sched.unified_kv_store_export_at_handoff = True
    sched._c4a_permute_keys_mode = "evict"
    sched._post_dispatch_items = frozenset({"evict_c4a_keys"})
    sched._post_dispatch_queue = deque()
    sched._num_schedules = 1
    sched._in_dispatched_ahead = True
    sched.connector = _OrderCheckingConnector()
    sched.kv_cache_manager = manager
    sched.kv_cache_config = manager.coordinator.kv_cache_config
    sched.requests = {"R_ho": req}
    sched._ukv_trace = None
    sched._pending_promotions = {}
    sched._inflight_prefills = set()
    sched._queued_admission_command_identities = set()
    sched._queued_admission_target_by_identity = {}
    sched._queued_admission_targets = set()
    sched._early_peer_fetch_install = "0"
    sched.encoder_cache_manager = MagicMock()
    sched._admission_result_identities = set()
    sched._staged_candidate_identities = set()
    sched._pending_admission_results = deque()
    sched.finished_req_ids = set()
    sched.finished_req_ids_dict = None

    req.status = RequestStatus.FINISHED_LENGTH_CAPPED
    xfer_params = sched._free_request(req)

    assert xfer_params is not None
    assert xfer_params.get("ukv_prompt_exported") is True
    assert committed_reqs == ["R_ho"]
    assert len(pinned_in_export) == 1
    assert len(published_in_nixl) == 1

    # Export got PRE-swap homogeneous block_ids:
    for g in range(NUM_LAYERS):
        assert pinned_in_export[0][g] == pre_swap_ids[g]

    # NIXL got POST-swap diverged block_ids:
    assert any(published_in_nixl[0][g] != pre_swap_ids[g] for g in range(NUM_LAYERS))
    assert len(sched._post_dispatch_queue) == 1
    sched.run_post_dispatch_work()
    assert len(sched._post_dispatch_queue) == 0
    for lease in held_leases:
        lease.release()  # type: ignore[attr-defined]


class _InMemoryMooncakeStore:
    """Real byte-copying in-memory Mooncake store double for coalesced IO tests."""

    def __init__(self) -> None:
        self.registered: list[tuple[int, int]] = []
        self.kv: dict[str, bytes] = {}
        self.put_segment_counts: list[int] = []
        self._lock = threading.Lock()

    def register_buffer(self, addr: int, length: int) -> int:
        self.registered.append((int(addr), int(length)))
        return 0

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        with self._lock:
            return [1 if k in self.kv else 0 for k in keys]

    def batch_put_from_multi_buffers(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *_args,
        **_kwargs,
    ) -> list[int]:
        import ctypes

        out: list[int] = []
        with self._lock:
            for k, seg_addrs, seg_sizes in zip(keys, addrs, sizes, strict=True):
                self.put_segment_counts.append(len(seg_addrs))
                parts = [
                    ctypes.string_at(a, s)
                    for a, s in zip(seg_addrs, seg_sizes, strict=True)
                ]
                blob = b"".join(parts)
                self.kv[k] = blob
                out.append(len(blob))
        return out

    def batch_get_into_multi_buffers(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
    ) -> list[int]:
        import ctypes

        out: list[int] = []
        with self._lock:
            for k, seg_addrs, seg_sizes in zip(keys, addrs, sizes, strict=True):
                blob = self.kv.get(k)
                if blob is None:
                    out.append(-1)
                    continue
                offset = 0
                for a, s in zip(seg_addrs, seg_sizes, strict=True):
                    ctypes.memmove(a, blob[offset : offset + s], s)
                    offset += s
                out.append(len(blob))
        return out


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_wp1_e2e_coalesced_export_before_swap_preserves_both_views(
    monkeypatch, caplog, device
):
    """End-to-end verification on CPU and CUDA:
    With COALESCE=1 and PERMUTE=1 (defer_swap=True):
    1. Mooncake export queued timestamp < C4A swap_packed_slots timestamp;
    2. Mooncake exports single-segment coalesced ``cprefix`` keys containing
       the exact PRE-swap bytes even though ``batch_put`` runs AFTER
       ``swap_packed_slots`` modified GPU memory in place;
    3. GPU memory holds the exact POST-swap bytes for NIXL / warm_release;
    4. Loading the coalesced keys back into fresh blocks restores every layer's
       original logical page byte-for-byte;
    5. Pinned host slab slots return cleanly to the free pool (0 leak).
    """
    reset_handoff_export_gate()
    monkeypatch.setenv("UNIFIED_KV_PERMUTE_VERIFY", "1")
    import vllm.v1.unified_kv.c4a_permutation as c4a_mod

    monkeypatch.setattr(c4a_mod, "PERMUTE_VERIFY", True)

    num_c4a = 4
    slot_bytes = 256  # multiple of 8 bytes
    idx_bytes = 512
    frame_stride = num_c4a * slot_bytes + idx_bytes
    num_blocks = 16
    num_pages = 8  # 8 * 64 = 512 tokens

    c4a_names = [f"model.layers.{i}.self_attn.attn" for i in range(num_c4a)]
    idx_name = "model.layers.0.self_attn.indexer"
    c4a_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=4,
        model_version="deepseek_v4",
    )
    idx_spec = FullAttentionSpec(
        block_size=256, num_kv_heads=1, head_size=16, dtype=torch.uint8
    )
    groups = [KVCacheGroupSpec([name], c4a_spec) for name in c4a_names] + [
        KVCacheGroupSpec([idx_name], idx_spec)
    ]
    kv_cfg = KVCacheConfig(
        num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
    )
    ukv_cfg = get_unified_kv_config(
        {
            **_BASE_PRODUCER_ENV,
            "UNIFIED_KV_WARM_POLICY": "score_topk",
            "UNIFIED_KV_RESIDENT_PAGE_RATIO": "0.4",
            "UNIFIED_KV_PRODUCER_C4A_PERMUTE": "1",
            "UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK": "1",
        }
    )
    geometry = build_producer_layer_geometry(ukv_cfg, kv_cfg)
    regions = {
        name: PackedSlotRegion(
            layer_offset_bytes=i * slot_bytes,
            slot_bytes=slot_bytes,
            frame_stride_bytes=frame_stride,
        )
        for i, name in enumerate(c4a_names)
    }

    rng = np.random.default_rng(77)
    raw_np = rng.integers(0, 256, size=num_blocks * frame_stride, dtype=np.uint8)
    gpu_tensor = torch.from_numpy(raw_np.copy()).to(device=device)
    before_cpu = gpu_tensor.cpu().clone()
    storage_view = packed_storage_bytes(gpu_tensor.untyped_storage())

    # Set up Nixl worker stub with deferred swap support:
    nixl_worker = object.__new__(NixlBaseConnectorWorker)
    nixl_worker._c4a_permute_state = (geometry, storage_view, regions)
    nixl_worker._pending_c4a_swaps = {}
    nixl_worker._pending_c4a_swaps_lock = threading.Lock()
    nixl_worker._c4a_swap_stream = None
    nixl_worker._peer_fetch_negotiator = None
    nixl_worker.tp_size = 1
    nixl_worker.world_size = 1
    nixl_worker.tp_rank = 0
    nixl_worker.rank = 0
    nixl_worker._gather_unified_kv_c4a_topk = lambda local: [local]

    block_ids_c4a = list(range(1, 1 + num_pages))
    block_ids_idx = [1, 2]
    all_pre_swap_block_ids = tuple(
        [list(block_ids_c4a) for _ in range(num_c4a)] + [list(block_ids_idx)]
    )

    spec = C4APermuteSpec(
        request_id="req-wp1",
        epoch=1,
        num_prompt_tokens=num_pages * 64,
        first_private_page=0,
        num_pages=num_pages,
        block_ids=tuple(block_ids_c4a),
        defer_swap=True,
    )
    topk = {
        name: rng.integers(0, num_pages * 16, size=32, dtype=np.int64)
        for name in c4a_names
    }
    candidates = {
        "req-wp1": {
            name: UnifiedKVWarmPageCandidate(
                request_id="req-wp1",
                layer_name=name,
                compressed_topk_indices=torch.from_numpy(topk[name]),
                storage_page_size=16,
                prompt_logical_pages=num_pages,
            )
            for name in c4a_names
        }
    }
    rank_meta = UnifiedKVWarmPageWorkerMetadata.from_candidates(
        candidates, worker_ranks=(0,), expected_workers=1
    )

    # Step 1: Final chunk builds digest WITHOUT mutating GPU storage yet!
    reports = nixl_worker._apply_unified_kv_c4a_permutations(
        {"req-wp1": spec}, rank_meta.candidates
    )
    assert len(reports) == 1
    assert torch.equal(gpu_tensor.cpu(), before_cpu)

    warm_pages = geometry.finalize_partial_warm_pages(
        topk, num_prompt_tokens=num_pages * 64
    )
    plan = plan_c4a_permutation(warm_pages, num_pages, 0)
    assert plan.num_swapped_slots > 0

    # Set up Mooncake store worker + coalesced bundles + C4A host slab:
    store = _InMemoryMooncakeStore()
    coord = MooncakeStoreCoordinator(
        kv_cfg.kv_cache_groups,
        scheduler_block_size=256,
        hash_block_size=64,
        use_eagle=False,
        retention_interval=None,
    )
    token_dbs: list[ChunkedTokenDatabase] = []
    base_ptr = int(gpu_tensor.data_ptr())
    for g_idx, g_spec in enumerate(groups):
        g_meta = KeyMetadata("dsv4", 0, 0, 0, 0, group_id=g_idx)
        db = ChunkedTokenDatabase(g_meta, g_spec.kv_cache_spec.block_size, 64)
        db.set_kv_caches_base_addr([base_ptr])
        db.set_block_len([frame_stride])
        if g_idx < num_c4a:
            db.set_layer_slices(
                [(base_ptr + g_idx * slot_bytes, frame_stride, slot_bytes)]
            )
        else:
            db.set_layer_slices(
                [(base_ptr + num_c4a * slot_bytes, frame_stride, idx_bytes)]
            )
        token_dbs.append(db)

    bundles, group_to_bundle = _build_coalesced_bundles(coord, token_dbs)
    assert len(bundles) == 1
    assert bundles[0].local_member_groups == (0, 1, 2, 3)

    mc_worker = object.__new__(MooncakeStoreWorker)
    mc_worker.store = store
    mc_worker.coord = coord
    mc_worker.token_dbs = token_dbs
    mc_worker.block_size = 256
    mc_worker.hash_block_size = 64
    mc_worker.tp_rank = 0
    mc_worker.put_step = 1
    mc_worker.kv_role = "kv_both"
    mc_worker._kv_cache_config = kv_cfg
    mc_worker._coalesced_bundles = bundles
    mc_worker._group_to_bundle = group_to_bundle
    mc_worker._kv_storage_bytes = {base_ptr: storage_view}
    mc_worker._c4a_group_ids = frozenset()
    mc_worker._c4a_export_slab = None
    mc_worker._export_ids = set()
    mc_worker._export_ids_lock = threading.Lock()
    mc_worker._submitted_handoff_export_ids = deque(maxlen=4096)

    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_ROLE", "producer")
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "1")
    monkeypatch.setenv("UNIFIED_KV_PEER_FETCH", "1")
    monkeypatch.setenv("UNIFIED_KV_PRODUCER_APC", "1")
    monkeypatch.setenv("UNIFIED_KV_APC_RESTORE", "1")
    monkeypatch.setenv("UNIFIED_KV_STORE_EXPORT", "1")
    monkeypatch.setenv("UNIFIED_KV_WARM_POLICY", "score_topk")
    monkeypatch.setenv("UNIFIED_KV_RESIDENT_PAGE_RATIO", "0.4")
    monkeypatch.setenv("UNIFIED_KV_PRODUCER_C4A_PERMUTE", "1")
    monkeypatch.setenv("UNIFIED_KV_STORE_COALESCE_PACKED_BLOCK", "1")
    monkeypatch.setenv("UNIFIED_KV_C4A_EXPORT_SLAB_MB", "4")

    # Note: Mooncake ctypes memmove in _InMemoryMooncakeStore reads host RAM for
    # C4A (staged slab) and for idx group let's stage on CPU or copy idx via CPU
    # if device=="cuda" by pointing idx group to a CPU mirror for the mock store:
    idx_cpu_mirror = gpu_tensor.cpu().clone()
    if device == "cuda":
        token_dbs[num_c4a].set_layer_slices(
            [
                (
                    int(idx_cpu_mirror.data_ptr()) + num_c4a * slot_bytes,
                    frame_stride,
                    idx_bytes,
                )
            ]
        )

    mc_worker._init_c4a_export_slab()
    assert mc_worker._c4a_export_slab is not None
    initial_free_slots = len(mc_worker._c4a_export_slab._free)

    ready_send = threading.Event()
    mc_worker.kv_send_thread = KVCacheStoreSendingThread(
        store=store,
        coord=coord,
        token_databases=token_dbs,
        block_size=256,
        tp_rank=0,
        put_step=1,
        kv_role="kv_both",
        ready_event=ready_send,
        enable_kv_event=False,
        replicate_config=SimpleNamespace(),
        group_to_bundle=group_to_bundle,
        c4a_export_slab=mc_worker._c4a_export_slab,
    )
    # Pause send thread briefly until swap_packed_slots finishes to PROVE
    # batch_put running AFTER GPU in-place swap still writes PRE-swap bytes!
    hold_send = threading.Event()
    orig_is_exist = store.batch_is_exist

    def delayed_is_exist(keys):
        hold_send.wait(timeout=5.0)
        return orig_is_exist(keys)

    store.batch_is_exist = delayed_is_exist  # type: ignore[method-assign]
    mc_worker.kv_send_thread.start()
    ready_send.wait(timeout=5.0)

    try:
        block_hashes = [
            BlockHash(hash_idx.to_bytes(16, "big"))
            for hash_idx in range(1, num_pages + 1)
        ]
        caplog.set_level("INFO")

        # Queue export via MooncakeStoreScheduler to record export_ts_ns log:
        mc_sched = object.__new__(MooncakeStoreScheduler)
        mc_sched._export_coord = coord
        mc_sched._export_tail_segments = 2
        mc_sched._exports = {}
        mc_sched._pending_handoff_exports = []
        mc_sched._pending_exports = []
        mc_sched._handoff_exports = {}

        fake_lease = SimpleNamespace(
            block_ids=all_pre_swap_block_ids,
            num_pinned_blocks=num_pages,
            relocated_pages=0,
            release=lambda: None,
        )
        fake_prefix = SimpleNamespace(
            request_id="req-wp1",
            num_tokens=num_pages * 64,
            num_prompt_tokens=num_pages * 64,
            block_hashes=block_hashes,
            c4a_first_private_page=0,
            pin=lambda *a, **kw: fake_lease,
        )
        assert mc_sched.on_unified_kv_handoff(fake_prefix)  # type: ignore[arg-type]
        exports = mc_sched.pop_pending_handoff_exports()
        assert exports is not None and len(exports) == 1

        nixl_conn = SimpleNamespace(
            get_c4a_swap_stream=nixl_worker.get_c4a_swap_stream,
            commit_c4a_permutations_now=nixl_worker.commit_c4a_permutations_now,
            submit_handoff_exports_now=lambda *a, **kw: (set(), False),
        )
        mc_conn = SimpleNamespace(
            submit_handoff_exports_now=mc_worker.submit_handoff_exports_now,
        )
        multi = object.__new__(MultiConnector)
        multi._connectors = [nixl_conn, mc_conn]  # type: ignore[list-item]

        # Execute WP1 handoff staging + GPU C4A swap while send thread is held!
        multi.submit_handoff_and_c4a_swaps_now((None, exports), (("req-wp1", 1),), ())

        # GPU storage is ALREADY permuted for NIXL / warm_release BEFORE batch_put runs:
        after_cpu = gpu_tensor.cpu()
        assert not torch.equal(after_cpu, before_cpu)
        for layer_idx, name in enumerate(c4a_names):
            reg = regions[name]
            inv = list(range(num_pages))
            for a, b in zip(plan.swap_a[name].tolist(), plan.swap_b[name].tolist()):
                inv[a], inv[b] = inv[b], inv[a]
            for pos in range(num_pages):
                dst_blk = block_ids_c4a[pos]
                src_blk = block_ids_c4a[inv[pos]]
                dst_off = dst_blk * frame_stride + reg.layer_offset_bytes
                src_off = src_blk * frame_stride + reg.layer_offset_bytes
                assert torch.equal(
                    after_cpu[dst_off : dst_off + slot_bytes],
                    before_cpu[src_off : src_off + slot_bytes],
                )

        # Now release send thread to execute batch_put AFTER GPU bytes swapped!
        hold_send.set()
        mc_worker.kv_send_thread.request_queue.join()

        # Verify probe timestamps: export_ts_ns < swap_ts_ns!
        m_exp = re.search(r"Mooncake export queued: .*export_ts_ns=(\d+)", caplog.text)
        m_swp = re.search(r"UKV C4A swap_packed_slots: .*swap_ts_ns=(\d+)", caplog.text)
        assert m_exp is not None and m_swp is not None
        assert int(m_exp.group(1)) < int(m_swp.group(1))

        # Every coalesced cprefix key + idx key was written as 1 contiguous segment!
        assert all(cnt == 1 for cnt in store.put_segment_counts)
        assert any("@group:cprefix" in k for k in store.kv)

        # Slab slots 100% returned to free pool:
        assert len(mc_worker._c4a_export_slab._free) == initial_free_slots

        # Load the coalesced keys back into a fresh CPU buffer and verify EVERY
        # C4A layer page matches the PRE-swap logical page byte-for-byte!
        dst_buf = torch.zeros_like(before_cpu)
        dst_ptr = int(dst_buf.data_ptr())
        recv_dbs: list[ChunkedTokenDatabase] = []
        for g_idx, g_spec in enumerate(groups):
            g_meta = KeyMetadata("dsv4", 0, 0, 0, 0, group_id=g_idx)
            db = ChunkedTokenDatabase(g_meta, g_spec.kv_cache_spec.block_size, 64)
            db.set_kv_caches_base_addr([dst_ptr])
            db.set_block_len([frame_stride])
            if g_idx < num_c4a:
                db.set_layer_slices(
                    [(dst_ptr + g_idx * slot_bytes, frame_stride, slot_bytes)]
                )
            else:
                db.set_layer_slices(
                    [(dst_ptr + num_c4a * slot_bytes, frame_stride, idx_bytes)]
                )
            recv_dbs.append(db)
        _, recv_g2b = _build_coalesced_bundles(coord, recv_dbs)

        ready_recv = threading.Event()
        recv_q: queue.Queue = queue.Queue()
        recv_thread = KVCacheStoreRecvingThread(
            store=store,
            coord=coord,
            token_databases=recv_dbs,
            block_size=256,
            tp_rank=0,
            ready_event=ready_recv,
            request_queue=recv_q,
            group_to_bundle=recv_g2b,
        )
        recv_thread.start()
        ready_recv.wait(timeout=5.0)
        try:
            load_meta = ReqMeta(
                req_id="req-load",
                token_len_chunk=num_pages * 64,
                block_ids=all_pre_swap_block_ids,
                block_hashes=block_hashes,
                load_spec=LoadSpec(
                    vllm_cached_tokens=0,
                    kvpool_cached_tokens=num_pages * 64,
                    can_load=True,
                    token_len=num_pages * 64,
                ),
            )
            recv_q.put(load_meta)
            recv_q.join()
        finally:
            recv_q.put(None)
            recv_thread.join(timeout=5.0)

        for layer_idx in range(num_c4a):
            for pos in range(num_pages):
                blk = block_ids_c4a[pos]
                off = blk * frame_stride + layer_idx * slot_bytes
                assert torch.equal(
                    dst_buf[off : off + slot_bytes],
                    before_cpu[off : off + slot_bytes],
                )
    finally:
        hold_send.set()
        mc_worker.kv_send_thread.request_queue.put(None)
        mc_worker.kv_send_thread.join(timeout=5.0)
        reset_handoff_export_gate()


@pytest.mark.parametrize("whole_frame", [False, True])
def test_worker_side_nixl_c4a_swap_ready_barrier(monkeypatch, whole_frame):
    """Verify worker-side NIXL swap-ready barrier:
    1. Non-C4A (full/window) warm pieces are posted IMMEDIATELY without waiting
       for Producer's C4A swap;
    2. C4A (partial) warm pieces are held in ``_pending_c4a_swap_reads`` (and
       ``req_id`` stays out of ``done_recving``) until Producer marks ``pfid``
       ready in ``C4ASwapReadyTable``;
    3. As soon as Producer marks ``pfid`` ready, Consumer posts the C4A pieces
       and finishes ``done_recving``.
    """
    from collections import defaultdict

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import pull_worker
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlPackedLayerRegion,
        RemoteMeta,
        StaticWarmTransferSpec,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        ReqMeta as NixlReqMeta,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
        NixlPullConnectorWorker,
    )
    from vllm.v1.unified_kv.c4a_permutation import (
        C4ASwapReadyTable,
        c4a_swap_shm_path,
    )

    monkeypatch.setattr(pull_worker, "_WARM_WHOLE_FRAME_GROUPS", whole_frame)
    eng_id = f"unit-prod-b3-{int(whole_frame)}"
    pfid = 42
    shm_path = c4a_swap_shm_path(eng_id, 0, 0)
    prod_shm = C4ASwapReadyTable(shm_path, create=True)
    try:
        assert not prod_shm.is_ready(pfid)

        posted_xfers: list[tuple[int, int, list[int], list[int]]] = []
        handle_seq = 0

        class _FakeNixlWrapper:
            def make_prepped_xfer(self, op, lh, lids, rh, rids, notif_msg=""):
                nonlocal handle_seq
                assert op == "READ"
                handle_seq += 1
                posted_xfers.append((lh, rh, list(lids), list(rids)))
                return handle_seq

            def transfer(self, handle):
                return "DONE"

            def check_xfer_state(self, handle):
                return "DONE"

            def get_xfer_telemetry(self, handle):
                return {}

            def release_xfer_handle(self, handle):
                pass

        idx_spec = FullAttentionSpec(
            block_size=256, num_kv_heads=1, head_size=16, dtype=torch.uint8
        )
        c4a_spec = MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            compress_ratio=4,
            model_version="deepseek_v4",
        )
        groups = [
            KVCacheGroupSpec(["idx.0", "idx.1"], idx_spec),
            KVCacheGroupSpec(["c4a.0"], c4a_spec),
        ]
        kv_cfg = KVCacheConfig(
            num_blocks=32, kv_cache_tensors=[], kv_cache_groups=groups
        )
        reg_idx0 = NixlPackedLayerRegion("idx.0", 0, 0, 512, 512, 2048, 0, 32)
        reg_idx1 = NixlPackedLayerRegion("idx.1", 0, 1, 512, 512, 2048, 512, 32)
        reg_c4a0 = NixlPackedLayerRegion("c4a.0", 1, 2, 256, 256, 2048, 1024, 32)
        regions_map = {"idx.0": reg_idx0, "idx.1": reg_idx1, "c4a.0": reg_c4a0}

        cons = object.__new__(NixlPullConnectorWorker)
        cons.engine_id = "unit-cons-b3"
        cons.world_size = 1
        cons.tp_rank = 0
        cons.pp_rank = 0
        cons.pp_size = 1
        cons.block_size = 256
        cons.kv_cache_config = kv_cfg
        cons.nixl_wrapper = _FakeNixlWrapper()  # type: ignore[assignment]
        cons.xfer_stats = MagicMock()
        cons.transfer_topo = SimpleNamespace(
            get_engine_info=lambda _eid: SimpleNamespace(remote_tp_size=1)
        )
        cons.local_packed_layer_xfer_handle = 11
        cons.remote_packed_layer_xfer_handles = {eng_id: {0: 22}}
        cons.local_packed_layer_regions = regions_map
        cons.remote_packed_layer_regions = {eng_id: {0: regions_map}}
        cons.src_xfer_handles_by_block_size = {256: 101}
        cons.dst_xfer_side_handles = {eng_id: {0: 202}}
        cons._packed_stride_matches = {eng_id: True}
        cons._recving_transfers = defaultdict(list)
        cons._pending_warm_posts = None
        cons._pending_c4a_swap_reads = None
        cons._producer_c4a_swap_shms = None
        cons._pending_warm_releases = {}
        cons._peer_fetch_negotiator = None

        meta = NixlReqMeta(
            local_block_ids=([1, 2], [3, 4]),
            local_physical_block_ids=([1, 2], [3, 4]),
            tp_size=1,
            remote=RemoteMeta(
                block_ids=((5, 6), (7, 8)),
                host="127.0.0.1",
                port=5559,
                engine_id=eng_id,
                request_id="req-b3",
                prefill_request_id=pfid,
                request_generation=1,
            ),
            static_warm_transfers=(
                StaticWarmTransferSpec(
                    request_id="req-b3",
                    layer_name="idx.0",
                    namespace_id=0,
                    transfer_mode="full",
                    storage_page_size=256,
                    logical_page_ids=(0, 1),
                    source_block_ids=(5, 6),
                    target_block_ids=(1, 2),
                ),
                StaticWarmTransferSpec(
                    request_id="req-b3",
                    layer_name="c4a.0",
                    namespace_id=1,
                    transfer_mode="partial",
                    storage_page_size=16,
                    logical_page_ids=(0, 1),
                    source_block_ids=(7, 8),
                    target_block_ids=(3, 4),
                ),
            ),
            c4a_swap_pending=True,
        )

        # 1. Start load BEFORE producer C4A swap finished:
        cons._read_static_warm_blocks("req-b3", meta)

        # Non-C4A group posted IMMEDIATELY (whole-frame 101/202 or layer 11/22)!
        assert len(posted_xfers) == 1
        if whole_frame:
            assert posted_xfers[0][:2] == (101, 202)
            assert posted_xfers[0][2:] == ([1, 2], [5, 6])
        else:
            assert posted_xfers[0][:2] == (11, 22)
            assert posted_xfers[0][2:] == ([1, 2, 33, 34], [5, 6, 37, 38])

        # C4A partial group is held in _pending_c4a_swap_reads, NOT posted yet!
        assert cons._pending_c4a_swap_reads is not None
        assert "req-b3" in cons._pending_c4a_swap_reads
        assert cons._pop_done_transfers(cons._recving_transfers) == set()
        assert "req-b3" in cons._recving_transfers
        assert len(posted_xfers) == 1

        # 2. Producer finishes swap_packed_slots and marks pfid ready in /dev/shm:
        prod_shm.mark_ready(pfid)

        # Next poll immediately promotes & posts C4A partial pieces (handles 11, 22)!
        done_first_poll = cons._pop_done_transfers(cons._recving_transfers)
        assert len(posted_xfers) == 2
        assert posted_xfers[1][:2] == (11, 22)
        assert "req-b3" not in (cons._pending_c4a_swap_reads or {})
        # Either completed in the same poll or the next poll once handle checked:
        if "req-b3" not in done_first_poll:
            done_second_poll = cons._pop_done_transfers(cons._recving_transfers)
            assert "req-b3" in done_second_poll
    finally:
        prod_shm.unlink()
