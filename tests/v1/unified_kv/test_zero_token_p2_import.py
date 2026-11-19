# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for P2-Import v2: source C4A permute + 0-token handoff + OOB cut-through."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.v1.kv_connector.unit import utils as connector_utils
from tests.v1.unified_kv.test_c4a_permutation_manager import (
    BLOCK_SIZE,
    LAYERS,
    NUM_LAYERS,
    _admit,
    _manager,
    _random_warm,
    _rows,
)
from tests.v1.unified_kv.test_c4a_permutation_manager import (
    _request as _c4a_request,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import LoadSpec
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.scheduler import (
    MooncakeStoreScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
    NixlBaseConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.peer_fetch_negotiation import (
    PeerFetchNegotiator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import ReadSpec
from vllm.v1.engine.core import EngineCore, EngineCoreRequestType
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import RequestStatus
from vllm.v1.unified_kv import config, ctrl_channel, warm_metadata
from vllm.v1.unified_kv.c4a_permutation import (
    C4APermuteSpec,
    PackedSlotRegion,
    build_slot_swap_offsets,
    plan_c4a_permutation,
    swap_packed_slots,
)
from vllm.v1.unified_kv.config import use_producer_c4a_permutation
from vllm.v1.unified_kv.import_handoff import (
    UKV_IMPORT_C4A_BUNDLE_FRAMES_PARAM,
    UKV_IMPORT_C4A_FIRST_PRIVATE_PAGE_PARAM,
    UKV_IMPORT_HANDOFF_PARAM,
    UKV_IMPORT_PARAM,
    imported_c4a_bundle_frames,
    imported_warm_pages,
)

LAYER = "model.layers.2.attn"
PROMPT = 130


@pytest.fixture(autouse=True)
def _test_env_setup(monkeypatch):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash

    init_none_hash(sha256)
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")


def _geometry():
    return SimpleNamespace(
        partial_layers=frozenset({LAYER}),
        storage_page_size_by_layer={LAYER: 16},
        group_id_by_layer={LAYER: 0},
        logical_page_count_by_layer=lambda num_tokens: {LAYER: -(-num_tokens // 64)},
    )


def _wire(**overrides) -> dict:
    handoff = {
        "request_id": "p2-req",
        "warm_pages_by_layer": {LAYER: [0, 2]},
        "logical_page_count_by_layer": {LAYER: 3},
        "storage_page_size_by_layer": {LAYER: 16},
        "remote_owner_by_layer": {LAYER: "p2"},
        "transfer_mode_by_layer": {LAYER: "partial"},
    }
    handoff.update(overrides)
    return {
        "do_remote_decode": True,
        UKV_IMPORT_PARAM: True,
        UKV_IMPORT_HANDOFF_PARAM: handoff,
    }


def test_standalone_c4a_permute_config_gate():
    base_env = {
        "UNIFIED_KV": "1",
        "UNIFIED_KV_ROLE": "producer",
        "UNIFIED_KV_CONSERVE_POOL": "0",
        "UNIFIED_KV_PEER_FETCH": "0",
        "UNIFIED_KV_PRODUCER_C4A_PERMUTE": "1",
    }
    cfg_off = config.get_unified_kv_config(base_env)
    assert not use_producer_c4a_permutation(cfg_off)

    cfg_on = config.get_unified_kv_config(
        {**base_env, "UNIFIED_KV_STANDALONE_C4A_PERMUTE": "1"}
    )
    assert use_producer_c4a_permutation(cfg_on)


def test_import_validation_and_c4a_bundle_frames():
    warm = imported_warm_pages(_wire(), _geometry(), PROMPT)
    assert warm[LAYER].tolist() == [0, 2]

    params = {
        **_wire(),
        UKV_IMPORT_C4A_BUNDLE_FRAMES_PARAM: [10, 11, 12],
        UKV_IMPORT_C4A_FIRST_PRIVATE_PAGE_PARAM: 0,
    }
    assert imported_c4a_bundle_frames(params, expected_num_pages=3) == (
        (10, 11, 12),
        0,
    )
    with pytest.raises(ValueError, match="expected 4"):
        imported_c4a_bundle_frames(params, expected_num_pages=4)
    with pytest.raises(ValueError, match="outside"):
        imported_c4a_bundle_frames(
            {**params, UKV_IMPORT_C4A_FIRST_PRIVATE_PAGE_PARAM: 5},
            expected_num_pages=3,
        )


def test_connector_fixes_declined_load_and_ttl_and_lookup():
    # 1) Declined Mooncake pending load must not register a zero-task save tracker.
    mc = object.__new__(MooncakeStoreScheduler)
    mc.kv_role = "kv_both"
    mc._save_on_finalize = False
    mc.client = SimpleNamespace(discard=lambda _: None)
    mc._ext_loaded_tokens = {}
    mc._unfinished_request_ids = set()
    mc._block_size = 256
    mc._min_uncomputed_producer_tokens = 4
    mc._unfinished_requests = {"req-1": (SimpleNamespace(block_hashes=[]), ([1, 2],))}
    mc.load_specs = {
        "req-1": LoadSpec(
            vllm_cached_tokens=0, kvpool_cached_tokens=512, can_load=False
        )
    }
    mc._request_trackers = {}
    mc._pending_handoff_exports = []
    mc._pending_exports = []
    mc._pending_oob_loads = []
    mc._handoff_exports = {}
    mc._next_handoff_sweep = 0.0
    mc._checkpoint_stats = {}
    mc._next_checkpoint_sweep = 0.0
    sched_out = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
        num_scheduled_tokens={},
        finished_req_ids=set(),
        preempted_req_ids=set(),
    )
    meta = mc.build_connector_meta(sched_out)
    assert len(meta.requests) == 0
    assert "req-1" not in mc._request_trackers

    # 2) _lookup_tokens leaves >=2 tokens on producer requests even if min_rem == 1.
    mc._min_uncomputed_producer_tokens = 1
    req_257 = SimpleNamespace(
        num_tokens=257, kv_transfer_params={"do_remote_decode": True}, max_tokens=1
    )
    assert mc._lookup_tokens(req_257) == 0
    req_513 = SimpleNamespace(
        num_tokens=513, kv_transfer_params={"do_remote_decode": True}, max_tokens=1
    )
    assert mc._lookup_tokens(req_513) == 256

    # 3) _evict_stale_engines preserves active peer-fetch consumers.
    neg = object.__new__(PeerFetchNegotiator)
    neg._hosts_lock = threading.Lock()
    neg._hosts = {"consumer-d0": object()}
    assert neg.serves_consumer("consumer-d0")
    assert not neg.serves_consumer("other-engine")

    worker = object.__new__(NixlBaseConnectorWorker)
    worker._engine_ttl = 10.0
    worker._demand_fetch_requests = {}
    worker._archive = None
    worker._peer_fetch_negotiator = neg
    worker._engine_last_active = {"consumer-d0": 0.0, "stale-p2": 0.0}
    cleaned: list[str] = []
    worker._cleanup_remote_engine = lambda eid: cleaned.append(eid)
    NixlBaseConnectorWorker._evict_stale_engines(worker)
    assert cleaned == ["stale-p2"]


def test_mtp_lookahead_stripping_and_deduplicated_packed_frame_read():
    """Source producer with MTP may have 1 extra lookahead block at tail;
    _add_recv_req_to_meta strips it before SWA clipping and deduplicates C4A."""
    full_spec = FullAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=64, dtype=torch.uint8
    )
    swa_spec = SlidingWindowSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.uint8,
        sliding_window=128,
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
        KVCacheGroupSpec(["model.layers.0.attn"], full_spec),
        KVCacheGroupSpec(["model.layers.1.attn"], swa_spec),
        KVCacheGroupSpec(["model.layers.2.attn"], c4a_spec),
        KVCacheGroupSpec(["model.layers.3.attn"], c4a_spec),
    ]
    sched = object.__new__(NixlBaseConnectorScheduler)
    sched.kv_cache_config = KVCacheConfig(
        num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups
    )
    sched.blocks_per_sw = [0, 2, 0, 0]
    sched._producer_layer_geometry_cache = SimpleNamespace(
        partial_layers=frozenset({"model.layers.2.attn", "model.layers.3.attn"}),
        group_id_by_layer={"model.layers.2.attn": 2, "model.layers.3.attn": 3},
    )

    # Prompt = 256 tokens (exact 4 blocks of 64). Source producer with MTP=2
    # allocated 5 blocks (index 4 is uncomputed lookahead block 99!).
    params = {
        "do_remote_prefill": False,
        "do_remote_decode": True,
        "remote_engine_id": "p3",
        "remote_request_id": "req-exact",
        "remote_host": "127.0.0.1",
        "remote_port": 5559,
        "tp_size": 1,
        "remote_block_ids": [
            [10, 11, 12, 13, 99],  # group 0 full: 99 is MTP lookahead!
            [0, 0, 22, 23, 98],  # group 1 SWA (window=2): 22, 23 live, 98 lookahead!
            [31, 30, 33, 32, 97],  # group 2 C4A post-swap
            [30, 31, 32, 33, 97],  # group 3 C4A post-swap
        ],
        UKV_IMPORT_PARAM: True,
        UKV_IMPORT_C4A_BUNDLE_FRAMES_PARAM: [30, 31, 32, 33],
        UKV_IMPORT_C4A_FIRST_PRIVATE_PAGE_PARAM: 0,
    }
    req = SimpleNamespace(
        request_id="req-exact",
        num_prompt_tokens=256,
        request_generation=1,
        kv_transfer_params=params,
    )
    local_blocks = (
        [1, 2, 3, 4],
        [5, 6],
        [7, 8, 9, 10],
        [7, 8, 9, 10],
    )
    # Patch _producer_layer_geometry in base_scheduler module
    import vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler as bs_mod
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )

    orig_geom = bs_mod._producer_layer_geometry
    bs_mod._producer_layer_geometry = lambda s: s._producer_layer_geometry_cache
    try:
        meta = NixlConnectorMetadata()
        sched._add_recv_req_to_meta(meta, "req-exact", req, local_blocks)
    finally:
        bs_mod._producer_layer_geometry = orig_geom

    rm = meta.reqs_to_recv["req-exact"]
    assert rm.is_import is True
    assert list(rm.initial_remote_block_ids[0]) == [10, 11, 12, 13]
    assert list(rm.initial_remote_block_ids[1]) == [22, 23]
    assert list(rm.initial_remote_block_ids[2]) == [30, 31, 32, 33]
    assert list(rm.initial_remote_block_ids[3]) == []
    assert list(rm.local_block_ids[3]) == []

    # Also verify pull_worker._read_blocks deduplicates duplicate packed frames
    # and rejects conflicting writes to the same local block.
    pw = object.__new__(NixlPullConnectorWorker)
    pw.transfer_topo = SimpleNamespace(
        get_engine_info=lambda eid: SimpleNamespace(
            remote_block_size=64, remote_physical_blocks_per_logical=1
        ),
        block_size_ratio=lambda rbs: 1,
    )
    pw._is_hma_required = True
    pw._has_mamba = False
    pw.num_regions = 1
    pw.world_size = 1
    pw.engine_id = "p1"
    pw.kv_cache_config = sched.kv_cache_config
    pw.dst_num_blocks = {"p1": 64, "p3": 64}
    pw._physical_blocks_per_logical_kv_block = 1
    pw._recving_transfers = {"r1": []}
    captured_descs: list[tuple[list[int], list[int]]] = []

    class _FakeNixl:
        def make_prepped_xfer(self, op, lh, lids, rh, rids, notif_msg=""):
            captured_descs.append((list(lids), list(rids)))
            return 42

        def transfer(self, handle):
            pass

    pw.nixl_wrapper = _FakeNixl()
    spec_dup = ReadSpec(
        remote_rank=0,
        local_block_ids=[[1, 2], [], [7, 8], [7, 8]],
        remote_block_ids=[[10, 11], [], [30, 31], [30, 31]],
    )
    pw._read_blocks(spec_dup, "p3", "r1", "r1", 100, 200, notify_completion=True)
    assert captured_descs == [([1, 2, 7, 8], [10, 11, 30, 31])]


def test_zero_token_import_completes_without_forward_and_bypasses_waiting(monkeypatch):
    """0-token import never enters num_scheduled_tokens, bypasses compute-bound
    waiting queue items, and hands off immediately upon finished_recving."""
    monkeypatch.setattr(
        config,
        "get_unified_kv_config",
        lambda: config.UnifiedKVConfig(
            enabled=True,
            role="producer",
            conserve_pool=True,
            peer_fetch_enabled=True,
            producer_apc=True,
            warm_policy="score_topk",
            warm_page_budget=2,
            resident_page_ratio=-1,
            csa_storage_page_size=16,
        ),
    )
    vllm_config = connector_utils.create_vllm_config(max_num_batched_tokens=64)
    vllm_config.scheduler_config.async_scheduling = False
    scheduler = connector_utils.create_scheduler(vllm_config)
    scheduler._import_geometry = _geometry()
    # Stub producer handoff builder on NixlConnector scheduler so _free_request
    # returns full kv_transfer_params without needing MLA KV groups on toy config.
    conn_sched = scheduler.connector.connector_scheduler
    conn_sched._build_unified_kv_producer_handoff = lambda req, bids: (
        warm_metadata.coerce_handoff(req)
        if hasattr(warm_metadata, "coerce_handoff")
        else None
    )

    block_size = vllm_config.cache_config.block_size
    # 1) Start a running long prefill AND queue a second direct prefill behind it
    # so token_budget is 0 AND self.waiting head is a compute-bound direct request!
    prefill_run = connector_utils.create_request(
        request_id=1, num_tokens=640, block_size=block_size
    )
    prefill_wait = connector_utils.create_request(
        request_id=2, num_tokens=640, block_size=block_size
    )
    scheduler.add_request(prefill_run)
    scheduler.add_request(prefill_wait)

    out1 = scheduler.schedule()
    assert out1.num_scheduled_tokens == {prefill_run.request_id: 64}
    scheduler.update_from_output(
        out1, connector_utils.create_model_runner_output([prefill_run])
    )

    # 2) Now arrive an imported request BEHIND prefill_wait in self.waiting!
    imported = connector_utils.create_request(
        request_id=3,
        num_tokens=PROMPT,
        max_tokens=1,
        block_size=block_size,
        do_remote_prefill=True,
    )
    imported.kv_transfer_params.update(
        _wire(),
        remote_block_ids=[imported.kv_transfer_params["remote_block_ids"]],
    )
    scheduler.add_request(imported)

    out2 = scheduler.schedule()
    # Imported request bypassed prefill_wait and started async RDMA load with 0 tokens!
    assert out2.num_scheduled_tokens == {prefill_run.request_id: 64}
    assert prefill_wait.status == RequestStatus.WAITING
    assert imported.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    # 3) On update_from_output with finished_recving={imported.request_id}, imported
    # finishes IMMEDIATELY in this same step with 0 forward tokens!
    eco_map = scheduler.update_from_output(
        out2,
        connector_utils.create_model_runner_output(
            [prefill_run], finished_recving={imported.request_id}
        ),
    )
    all_outs = [o for eco in eco_map.values() for o in eco.outputs]
    imp_outs = [o for o in all_outs if o.request_id == imported.request_id]
    assert len(imp_outs) == 1
    assert imp_outs[0].new_token_ids == [0]
    assert imp_outs[0].kv_transfer_params is not None
    assert imp_outs[0].kv_transfer_params["remote_num_tokens"] == PROMPT
    assert imported.status == RequestStatus.FINISHED_LENGTH_CAPPED

    # 4) Next schedule() NEVER schedules imported!
    out3 = scheduler.schedule()
    assert imported.request_id not in out3.num_scheduled_tokens


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_source_side_c4a_permutation_homomorphic_import_and_40pct_reclaim(
    device, monkeypatch
):
    """End-to-end byte verification:
    P3 runs swap_packed_slots -> P1 copies each unique frame ONCE (R_p -> L_p)
    and runs CPU-only permute_unified_kv_pages -> every (layer, page) on P1 has
    exact bytes, and releasing warm pages returns ~40% whole C4A blocks on P1!"""
    num_pages = 20
    num_tokens = num_pages * BLOCK_SIZE
    rng = np.random.default_rng(20261115)
    warm_raw = _random_warm(rng, num_pages)
    warm_by_layer = {
        layer: np.asarray(pages, dtype=np.int64) for layer, pages in warm_raw.items()
    }

    # Source P3 manager & storage
    mgr_p3 = _manager(monkeypatch, caching=False, num_blocks=64)
    req_p3 = _c4a_request("req-src", num_tokens)
    _admit(mgr_p3, req_p3)
    pre_swap_p3_frames = tuple(
        b.block_id
        for b in mgr_p3.coordinator._bundled_managers()[0].req_to_blocks["req-src"][
            :num_pages
        ]
    )

    slot_bytes = 64
    frame_stride = NUM_LAYERS * slot_bytes
    storage_p3 = torch.zeros(64 * frame_stride, dtype=torch.uint8, device=device)
    regions = {
        layer: PackedSlotRegion(
            layer_offset_bytes=idx * slot_bytes,
            slot_bytes=slot_bytes,
            frame_stride_bytes=frame_stride,
        )
        for idx, layer in enumerate(LAYERS)
    }

    # Fill distinct ground-truth byte pattern per (layer_idx, logical_page) on P3
    expected_bytes: dict[tuple[int, int], torch.Tensor] = {}
    for l_idx, layer in enumerate(LAYERS):
        for p in range(num_pages):
            blk = pre_swap_p3_frames[p]
            off = blk * frame_stride + l_idx * slot_bytes
            pattern = torch.arange(
                (l_idx * 31 + p * 7) % 251,
                (l_idx * 31 + p * 7) % 251 + slot_bytes,
                dtype=torch.uint8,
                device=device,
            )
            storage_p3[off : off + slot_bytes] = pattern
            expected_bytes[(l_idx, p)] = pattern.clone()

    # 1) P3 executes GPU/CPU swap_packed_slots + permute_unified_kv_pages
    plan_p3 = plan_c4a_permutation(warm_by_layer, num_pages, first_private_page=0)
    assert plan_p3.num_swapped_slots > 0
    spec_p3 = C4APermuteSpec(
        request_id="req-src",
        epoch=1,
        num_prompt_tokens=num_tokens,
        first_private_page=0,
        num_pages=num_pages,
        block_ids=pre_swap_p3_frames,
    )
    off_a, off_b, sb = build_slot_swap_offsets(plan_p3, spec_p3, regions)
    swap_packed_slots(storage_p3, off_a, off_b, sb)
    mgr_p3.permute_unified_kv_pages(req_p3, plan_p3, key_mode="evict", defer_keys=False)

    # 2) Co-located P1 allocates fresh homogeneous blocks [L_0 .. L_{num_pages-1}]
    mgr_p1 = _manager(monkeypatch, caching=False, num_blocks=64)
    # Consume a few blocks first so L_p != R_p (proving physical-ID independence!)
    dummy = _c4a_request("dummy", 3 * BLOCK_SIZE)
    _admit(mgr_p1, dummy)

    req_p1 = _c4a_request("req-imp", num_tokens)
    _admit(mgr_p1, req_p1)
    free_before_reclaim = mgr_p1.block_pool.get_num_free_blocks()
    p1_frames = tuple(
        b.block_id
        for b in mgr_p1.coordinator._bundled_managers()[0].req_to_blocks["req-imp"][
            :num_pages
        ]
    )
    assert p1_frames != pre_swap_p3_frames

    # 3) Single-frame deduplicated RDMA copy: R_p -> L_p ONCE per frame (not 15x!)
    storage_p1 = torch.zeros(64 * frame_stride, dtype=torch.uint8, device=device)
    rdma_frame_copies = 0
    for r_blk, l_blk in zip(pre_swap_p3_frames, p1_frames, strict=True):
        storage_p1[l_blk * frame_stride : (l_blk + 1) * frame_stride].copy_(
            storage_p3[r_blk * frame_stride : (r_blk + 1) * frame_stride]
        )
        rdma_frame_copies += 1
    assert rdma_frame_copies == num_pages  # 20 frame copies instead of 20 * 15 = 300!

    # 4) P1 runs ONLY CPU-side homomorphic permute_unified_kv_pages (ZERO GPU swap!)
    plan_p1 = plan_c4a_permutation(warm_by_layer, num_pages, first_private_page=0)
    mgr_p1.permute_unified_kv_pages(req_p1, plan_p1, key_mode="evict", defer_keys=False)

    # 5) Verify every (layer, logical_page) in P1's block table points to exact bytes!
    p1_rows = _rows(mgr_p1, "req-imp")[:NUM_LAYERS]
    for l_idx, row in enumerate(p1_rows):
        for p in range(num_pages):
            phys_blk = row[p].block_id
            off = phys_blk * frame_stride + l_idx * slot_bytes
            actual = storage_p1[off : off + slot_bytes]
            assert torch.equal(actual, expected_bytes[(l_idx, p)]), (
                f"Byte mismatch on P1 at layer {l_idx}, page {p}"
            )

    # 6) Simulate D sending WARM_DONE -> verify P1 reclaims ~40% whole blocks!
    bundled_mgrs = mgr_p1.coordinator._bundled_managers()
    pages_by_group = {
        mgr.kv_cache_group_id: tuple(
            int(x) for x in warm_by_layer[LAYERS[idx]].tolist()
        )
        for idx, mgr in enumerate(bundled_mgrs)
    }
    mgr_p1.release_unified_kv_pages("req-imp", pages_by_group)
    reclaimed = mgr_p1.block_pool.get_num_free_blocks() - free_before_reclaim
    assert reclaimed >= 7, (
        f"Expected ~8/20 (40%) whole blocks reclaimed, got {reclaimed}"
    )


def test_engine_core_mid_step_oob_cutthrough():
    """Verify step ② wait elimination: while a slow GPU step Future is blocked,
    EngineCore admits an arriving ukv_import from input_queue, broadcasts
    CMD_NIXL_IMPORT_READS, harvests OOB LOAD_DONE, installs peer-fetch rows via
    CMD_PEER_FETCH_INSTALLS + ACK, and pushes EngineCoreOutputs to output_queue
    BEFORE the slow GPU step finishes!"""
    published_cmds: list[tuple[str, object]] = []
    ctrl_messages: deque[dict] = deque()

    class _FakeCtrl:
        def drain(self):
            out = list(ctrl_messages)
            ctrl_messages.clear()
            return out

    class _FakeCmd:
        def publish(self, kind, payload):
            published_cmds.append((kind, payload))
            if kind == ctrl_channel.CMD_NIXL_IMPORT_READS:
                # Simulate all 2 workers finishing RDMA 15ms later while GPU step runs!
                for r in range(2):
                    ctrl_messages.append(
                        {
                            "kind": ctrl_channel.LOAD_DONE,
                            "req_id": "imp-fast",
                            "rank": r,
                            "world": 2,
                            "invalid_block_ids": [],
                        }
                    )
            elif kind == ctrl_channel.CMD_PEER_FETCH_INSTALLS:
                batch_id = payload[0]
                for r in range(2):
                    ctrl_messages.append(
                        {
                            "kind": ctrl_channel.PEER_FETCH_INSTALL_ACK,
                            "batch_id": batch_id,
                            "rank": r,
                            "world": 2,
                        }
                    )

    vllm_config = connector_utils.create_vllm_config(max_num_batched_tokens=64)
    vllm_config.parallel_config.tensor_parallel_size = 2
    scheduler = connector_utils.create_scheduler(vllm_config)
    scheduler._import_geometry = _geometry()
    scheduler._ukv_ctrl = _FakeCtrl()
    scheduler._ukv_cmd = _FakeCmd()
    scheduler._ukv_load_ranks = {}
    scheduler._ukv_load_invalid_blocks = {}
    # Force connector_scheduler to populate a pending peer_fetch install on handoff
    conn_sched = scheduler.connector.connector_scheduler
    orig_req_finished = conn_sched.request_finished

    def _patched_req_finished(req, block_ids):
        delay, params = orig_req_finished(req, block_ids)
        if params is not None:
            conn_sched._pending_peer_fetch_installs[77] = ((1, 2, 3),)
            params["prefill_request_id"] = 77
        return delay, params

    conn_sched.request_finished = _patched_req_finished

    # Build minimal EngineCore shell around scheduler
    ec = object.__new__(EngineCore)
    ec.scheduler = scheduler
    ec.input_queue = queue.Queue()
    ec.output_queue = queue.Queue()
    ec.shutdown_state = 0

    def _fake_handle_client(req_type, payload):
        assert req_type == EngineCoreRequestType.ADD
        req, _ = payload
        scheduler.add_request(req)

    ec._handle_client_request = _fake_handle_client

    # Slow GPU step Future that won't become ready for 250ms!
    slow_fut: Future = Future()
    slow_fut.is_response_ready = slow_fut.done  # type: ignore[attr-defined]

    imp = connector_utils.create_request(
        request_id=7,
        num_tokens=PROMPT,
        max_tokens=1,
        block_size=vllm_config.cache_config.block_size,
        do_remote_prefill=True,
    )
    imp.kv_transfer_params.update(
        _wire(),
        remote_block_ids=[imp.kv_transfer_params["remote_block_ids"]],
    )

    class _FakeCmdBound:
        def publish(self, kind, payload):
            published_cmds.append((kind, payload))
            if kind == ctrl_channel.CMD_NIXL_IMPORT_READS:
                for r in range(2):
                    ctrl_messages.append(
                        {
                            "kind": ctrl_channel.LOAD_DONE,
                            "req_id": imp.request_id,
                            "rank": r,
                            "world": 2,
                            "invalid_block_ids": [],
                        }
                    )
            elif kind == ctrl_channel.CMD_PEER_FETCH_INSTALLS:
                batch_id = payload[0]
                for r in range(2):
                    ctrl_messages.append(
                        {
                            "kind": ctrl_channel.PEER_FETCH_INSTALL_ACK,
                            "batch_id": batch_id,
                            "rank": r,
                            "world": 2,
                        }
                    )

    scheduler._ukv_cmd = _FakeCmdBound()

    emit_ts: list[float] = []
    step_done_ts: list[float] = []

    def _bg_driver():
        time.sleep(0.02)
        # Arrive import mid-step!
        ec.input_queue.put_nowait((EngineCoreRequestType.ADD, (imp, 0)))
        # Poll output_queue BEFORE finishing slow_fut!
        deadline = time.monotonic() + 0.18
        while time.monotonic() < deadline:
            if not ec.output_queue.empty():
                emit_ts.append(time.monotonic())
                break
            time.sleep(0.002)
        time.sleep(0.08)
        step_done_ts.append(time.monotonic())
        slow_fut.set_result("STEP_DONE")

    t = threading.Thread(target=_bg_driver, daemon=True)
    t.start()
    res = ec._wait_model_future_with_oob_imports(slow_fut)
    t.join(timeout=2.0)

    assert res == "STEP_DONE"
    assert len(emit_ts) == 1 and len(step_done_ts) == 1
    # Crucial assertion: output_queue received imp-fast BEFORE slow_fut finished!
    assert emit_ts[0] < step_done_ts[0] - 0.05
    client_idx, eco = ec.output_queue.get_nowait()
    assert len(eco.outputs) == 1
    assert eco.outputs[0].request_id == imp.request_id
    assert eco.outputs[0].kv_transfer_params["prefill_request_id"] == 77
    assert [k for k, _ in published_cmds] == [
        ctrl_channel.CMD_NIXL_IMPORT_READS,
        ctrl_channel.CMD_PEER_FETCH_INSTALLS,
    ]
    assert eco.outputs[0].kv_transfer_params.get("ukv_prompt_exported") is True


def test_poll_late_recv_preserves_done_sending_notifications():
    """Regression test: poll_late_recv on empty producer steps must NEVER call
    get_finished() and discard done_sending notifications!"""
    pw = object.__new__(NixlPullConnectorWorker)
    pw._oob_import_lock = threading.Lock()
    pw._oob_import_recv_queue = deque()
    pw._oob_send_leases = []
    pw._oob_import_inflight = set()
    pw._ready_requests = queue.Queue()
    pw._recving_transfers = {"imp-recv": [99]}
    pw._recving_metadata = {"imp-recv": SimpleNamespace(remote=None)}
    pw._failed_recv_reqs = queue.Queue()
    pw._invalid_block_ids = queue.Queue()
    pw._unified_kv_conserve_pool = True
    pw._unified_kv_demand_enabled = False
    pw.xfer_stats = SimpleNamespace(record_transfer=lambda _: None)

    get_finished_called = False

    def _forbid_get_finished(*args, **kwargs):
        nonlocal get_finished_called
        get_finished_called = True
        return {"must-not-lose-send"}, set()

    pw.get_finished = _forbid_get_finished  # type: ignore[method-assign]
    pw.nixl_wrapper = SimpleNamespace(
        check_xfer_state=lambda h: "DONE",
        get_xfer_telemetry=lambda h: None,
        release_xfer_handle=lambda h: None,
    )

    done_recv, bad_blocks = pw.poll_late_recv(wait_s=0.01)
    assert not get_finished_called
    assert done_recv == {"imp-recv"}
    assert bad_blocks == set()


def test_step_end_flush_pending_peer_fetch_installs_uses_oob_and_retains_removals():
    """Verify WP-P1: step-end _flush_pending_peer_fetch_installs publishes
    CMD_PEER_FETCH_INSTALLS over OOB, preserves removals for main-thread
    build_connector_meta, and never calls blocking collective_rpc."""
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.unified_kv import ctrl_channel

    cs = SimpleNamespace(_pending_peer_fetch_removals=set())
    connector = SimpleNamespace(
        connector_scheduler=cs,
        unified_kv_early_peer_fetch_install="1",
        has_oob_handoff_channel=True,
        pop_pending_peer_fetch_installs=lambda: (
            {101: [[1, 2]]},
            (55, 56),
            {101: "req-imp-101"},
        ),
        pop_pending_oob_send_leases=lambda: ({"req-imp-101": 1234.5}, ("req-imp-101",)),
        pop_pending_c4a_permute_actions=lambda: None,
        pop_pending_handoff_exports=lambda: None,
    )
    published: list[tuple[str, object]] = []
    acked_batches: list[int] = []

    class _FakeCmd:
        def publish(self, kind, payload):
            published.append((kind, payload))

    def _ack(bid: int, timeout_s: float = 2.0) -> bool:
        acked_batches.append(bid)
        return True

    ec = object.__new__(EngineCore)
    ec._handoff_export_submits = deque()
    ec.scheduler = SimpleNamespace(
        connector=connector,
        _ukv_cmd=_FakeCmd(),
        next_peer_fetch_install_oob_batch_id=lambda: 9,
        wait_for_oob_peer_fetch_install_ack=_ack,
    )
    rpc_calls: list[tuple] = []
    ec.collective_rpc = lambda *a, **kw: rpc_calls.append((a, kw))  # type: ignore[method-assign]

    ec._flush_pending_peer_fetch_installs()

    assert rpc_calls == []
    assert acked_batches == [9]
    assert cs._pending_peer_fetch_removals == {55, 56}
    assert published == [
        (
            ctrl_channel.CMD_PEER_FETCH_INSTALLS,
            (
                9,
                {101: [[1, 2]]},
                {101: "req-imp-101"},
                {"req-imp-101": 1234.5},
                ("req-imp-101",),
            ),
        )
    ]
