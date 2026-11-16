# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit tests for Standalone P3/P4 Homogeneous APC + C4A Copy-on-Write (WP4)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
)
from vllm.v1.request import Request
from vllm.v1.unified_kv.c4a_permutation import (
    C4APermuteSpec,
    PackedSlotRegion,
    build_slot_swap_offsets,
    move_packed_slots,
    plan_c4a_permutation,
    swap_packed_slots,
)
from vllm.v1.unified_kv.config import (
    UnifiedKVConfig,
    defer_c4a_swap_until_handoff,
)
from vllm.v1.unified_kv.policy import UnifiedKVPolicyMap

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 64
NUM_LAYERS = 4
LAYERS = [f"model.layers.{2 * i}.attn" for i in range(NUM_LAYERS)]


@pytest.fixture(autouse=True, scope="module")
def _hash_seed():
    init_none_hash(sha256)


def _standalone_manager(monkeypatch, *, num_blocks: int = 128) -> KVCacheManager:
    cfg = UnifiedKVConfig(
        enabled=True,
        role="producer",
        producer_apc=True,
        producer_c4a_apc=True,
        conserve_pool=False,
        peer_fetch_enabled=False,
        csa_storage_page_size=16,
        producer_c4a_permute=True,
        standalone_c4a_permute=True,
        c4a_export_before_swap=True,
        c4a_permute_keys="evict",
    )
    assert defer_c4a_swap_until_handoff(cfg) is True
    monkeypatch.setattr(
        "vllm.v1.core.kv_cache_coordinator.get_unified_kv_config", lambda: cfg
    )
    c4a = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=4,
        model_version="deepseek_v4",
    )
    full = FullAttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=64, dtype=torch.uint8
    )
    cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec([ln], c4a) for ln in LAYERS]
        + [KVCacheGroupSpec(["full.0"], full)],
    )
    mgr = KVCacheManager(
        cache_config,
        max_model_len=1 << 17,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        enable_caching=True,
        unified_kv_policy_map=UnifiedKVPolicyMap.from_kv_cache_config(cfg, cache_config),
    )
    assert mgr.coordinator.bundle_allocator is not None
    # Standalone helper keeps local HBM APC homogeneous (external_hits=False)!
    assert mgr.coordinator.bundle_allocator.external_hits is False
    return mgr


def _make_req(req_id: str, tokens: list[int]) -> Request:
    req = Request(
        request_id=req_id,
        prompt_token_ids=list(tokens),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )
    req.kv_transfer_params = {"do_remote_decode": True}
    return req


def _admit_with_apc(mgr: KVCacheManager, req: Request) -> int:
    computed, num_hit = mgr.get_computed_blocks(req)
    allocated = mgr.allocate_slots(
        req,
        num_new_tokens=len(req.prompt_token_ids) - num_hit,
        num_new_computed_tokens=num_hit,
        new_computed_blocks=computed,
    )
    assert allocated is not None
    req.num_computed_tokens = len(req.prompt_token_ids)
    mgr.cache_blocks(req, req.num_computed_tokens)
    return num_hit


def test_sequential_local_hbm_apc_hit_and_cow_export(monkeypatch):
    mgr = _standalone_manager(monkeypatch, num_blocks=128)
    shared_prefix = list(range(100, 100 + 4 * BLOCK_SIZE))
    req1 = _make_req("r1", shared_prefix + list(range(1000, 1000 + 2 * BLOCK_SIZE)))
    hit1 = _admit_with_apc(mgr, req1)
    assert hit1 == 0

    layout1 = mgr.get_unified_kv_c4a_layout(
        "r1", req1.num_prompt_tokens, allow_shared_for_deferred_cow=True
    )
    assert layout1 is not None
    h1, n1, orig_bids1 = layout1
    assert (h1, n1) == (0, 6)

    # CoW clones the cached blocks so APC retains pristine homogeneous frames!
    cow1 = mgr.privatize_c4a_bundle_if_shared("r1", h1, n1, clone_cached=True)
    assert cow1 is not None and len(cow1) == 6
    warm1 = {ln: np.array([0, 3, 5], dtype=np.int64) for ln in LAYERS}
    plan1 = plan_c4a_permutation(warm1, n1, h1)
    mgr.permute_unified_kv_pages(req1, plan1, key_mode="evict", defer_keys=False)
    mgr.free(req1)

    # Turn 2 arrives with the same 4-block prefix + new 2-block suffix:
    # MUST get 100% local HBM APC hit (4 * 64 = 256 tokens) AND homogeneous bundle!
    req2 = _make_req("r2", shared_prefix + list(range(2000, 2000 + 2 * BLOCK_SIZE)))
    hit2 = _admit_with_apc(mgr, req2)
    assert hit2 == 4 * BLOCK_SIZE

    layout2 = mgr.get_unified_kv_c4a_layout(
        "r2", req2.num_prompt_tokens, allow_shared_for_deferred_cow=True
    )
    assert layout2 is not None
    h2, n2, bids2 = layout2
    assert (h2, n2) == (0, 6)
    # Prefix blocks in Turn 2 hit the original cached homogeneous blocks!
    assert bids2[:4] == orig_bids1[:4]
    mgr.free(req2)


def test_concurrent_same_prefix_storm_zero_corruption(monkeypatch):
    mgr = _standalone_manager(monkeypatch, num_blocks=160)
    slot_bytes = 64
    frame_stride = NUM_LAYERS * slot_bytes
    storage = torch.zeros(160 * frame_stride, dtype=torch.uint8)
    regions = {
        ln: PackedSlotRegion(
            layer_offset_bytes=idx * slot_bytes,
            slot_bytes=slot_bytes,
            frame_stride_bytes=frame_stride,
        )
        for idx, ln in enumerate(LAYERS)
    }

    prefix = list(range(500, 500 + 3 * BLOCK_SIZE))
    # First warm prefix into APC so 4 concurrent requests all share the same 3 blocks!
    seed_req = _make_req("seed", prefix + list(range(9000, 9000 + BLOCK_SIZE)))
    _admit_with_apc(mgr, seed_req)
    seed_bids = [b.block_id for b in mgr.coordinator._bundled_managers()[0].req_to_blocks["seed"]]
    # Stamp deterministic per-(layer, logical_page) byte signatures into storage.
    for p, bid in enumerate(seed_bids[:3]):
        for l_idx in range(NUM_LAYERS):
            off = bid * frame_stride + l_idx * slot_bytes
            storage[off : off + slot_bytes] = (p * 17 + l_idx * 3 + 1) & 0xFF
    mgr.free(seed_req)

    # Launch 4 concurrent requests hitting the 3-block prefix with distinct suffixes
    # and distinct warm-page selections!
    reqs = []
    for k in range(4):
        r = _make_req(
            f"conc-{k}",
            prefix + list(range(3000 + k * 200, 3000 + k * 200 + 2 * BLOCK_SIZE)),
        )
        hit = _admit_with_apc(mgr, r)
        assert hit == 3 * BLOCK_SIZE
        # Stamp suffix bytes for pages 3 and 4.
        rbids = [b.block_id for b in mgr.coordinator._bundled_managers()[0].req_to_blocks[r.request_id]]
        for p in (3, 4):
            for l_idx in range(NUM_LAYERS):
                off = rbids[p] * frame_stride + l_idx * slot_bytes
                storage[off : off + slot_bytes] = (100 + k * 31 + p * 7 + l_idx) & 0xFF
        reqs.append(r)

    # Settle each concurrent request with a DIFFERENT C4A permutation!
    warm_choices = [
        [0, 3],
        [1, 4],
        [2, 3],
        [0, 1, 4],
    ]
    for k, r in enumerate(reqs):
        layout = mgr.get_unified_kv_c4a_layout(
            r.request_id, r.num_prompt_tokens, allow_shared_for_deferred_cow=True
        )
        assert layout == (0, 5, tuple(
            b.block_id for b in mgr.coordinator._bundled_managers()[0].req_to_blocks[r.request_id]
        ))
        cow = mgr.privatize_c4a_bundle_if_shared(r.request_id, 0, 5, clone_cached=True)
        assert cow is not None and len(cow) > 0
        priv_frames = tuple(
            b.block_id
            for b in mgr.coordinator._bundled_managers()[0].req_to_blocks[r.request_id]
        )
        # Execute GPU/CPU CoW copy + swap_packed_slots as NixlBaseConnectorWorker does!
        src_off = np.asarray([s * frame_stride for s, _ in cow], dtype=np.int64)
        dst_off = np.asarray([d * frame_stride for _, d in cow], dtype=np.int64)
        move_packed_slots(storage, src_off, dst_off, frame_stride)

        warm = {
            ln: np.asarray(warm_choices[(k + l_idx) % len(warm_choices)], dtype=np.int64)
            for l_idx, ln in enumerate(LAYERS)
        }
        plan = plan_c4a_permutation(warm, 5, 0)
        spec = C4APermuteSpec(
            request_id=r.request_id,
            epoch=k + 1,
            prefill_request_id=0,
            num_prompt_tokens=r.num_prompt_tokens,
            first_private_page=0,
            num_pages=5,
            block_ids=priv_frames,
        )
        oa, ob, sb = build_slot_swap_offsets(plan, spec, regions)
        swap_packed_slots(storage, oa, ob, sb)
        mgr.permute_unified_kv_pages(r, plan, key_mode="evict", defer_keys=False)

        # Verify EVERY layer's post-permutation row points to its exact logical page bytes!
        for l_idx, ln in enumerate(LAYERS):
            row = mgr.coordinator._bundled_managers()[l_idx].req_to_blocks[r.request_id]
            for p in range(5):
                bid = row[p].block_id
                off = bid * frame_stride + l_idx * slot_bytes
                expected_byte = (
                    (p * 17 + l_idx * 3 + 1) & 0xFF
                    if p < 3
                    else (100 + k * 31 + p * 7 + l_idx) & 0xFF
                )
                assert int(storage[off].item()) == expected_byte

    # Verify original APC prefix blocks in storage were NEVER mutated!
    for p, bid in enumerate(seed_bids[:3]):
        for l_idx in range(NUM_LAYERS):
            off = bid * frame_stride + l_idx * slot_bytes
            assert int(storage[off].item()) == ((p * 17 + l_idx * 3 + 1) & 0xFF)

    for r in reqs:
        mgr.free(r)
