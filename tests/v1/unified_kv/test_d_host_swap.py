# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit tests for Consumer in-place Host Swap (WP1/WP2) and Proxy quota split (WP3)."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.single_type_kv_cache_manager import PartialResidencyManager
from vllm.v1.engine import FinishReason
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.unified_kv.config import (
    PREEMPTED_STOP_REASON,
    UnifiedKVConfig,
    get_unified_kv_config,
)
from vllm.v1.unified_kv.d_host_swap import (
    ConsumerHostSwapPool,
    HostSwapExtentAllocator,
    coalesce_block_runs,
)
from vllm.v1.unified_kv.handoff import (
    UnifiedKVRequestHandoff,
    build_unified_kv_request_handoff,
    with_unified_kv_request_handoff,
)
from vllm.v1.unified_kv.policy import UnifiedKVLayerPolicy, UnifiedKVPolicyMap
from vllm.v1.unified_kv.residency import PageResidencyState

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 64


def test_d_host_swap_config_defaults_and_node_gb():
    c_cfg = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_ROLE": "consumer",
            "UNIFIED_KV_PAGE_PLACEMENT": "worker",
            "UNIFIED_KV_PEER_FETCH": "1",
        }
    )
    assert c_cfg.d_host_swap_enabled is True
    assert c_cfg.d_host_swap_blocks_per_gpu == 85504
    # 85,504 * 157,248 * 4 GPUs/node ~= 50.09 GiB per 4-GPU D node.
    node_gib = c_cfg.d_host_swap_blocks_per_gpu * 157248 * 4 / (1024**3)
    assert 49.5 <= node_gib <= 51.0

    p_cfg = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_ROLE": "producer",
            "UNIFIED_KV_PEER_FETCH": "1",
        }
    )
    assert p_cfg.d_host_swap_enabled is False

    custom_gb = get_unified_kv_config(
        {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_ROLE": "consumer",
            "UNIFIED_KV_PAGE_PLACEMENT": "worker",
            "UNIFIED_KV_PEER_FETCH": "1",
            "UNIFIED_KV_D_HOST_SWAP_NODE_GB": "64",
        }
    )
    expected_blocks = int(64.0 * (1024**3) / 4 / 157248)
    assert custom_gb.d_host_swap_blocks_per_gpu == expected_blocks


def test_extent_allocator_coalescing_and_bounds():
    alloc = HostSwapExtentAllocator(100)
    a = alloc.allocate(30)
    b = alloc.allocate(40)
    c = alloc.allocate(30)
    assert a == tuple(range(0, 30))
    assert b == tuple(range(30, 70))
    assert c == tuple(range(70, 100))
    assert alloc.num_free == 0
    assert alloc.allocate(1) is None

    # Free out-of-order fragmented slices and verify full merge back to 1 extent.
    alloc.free(b[10:30])
    alloc.free(a)
    alloc.free(b[:10])
    alloc.free(c)
    alloc.free(b[30:])
    assert alloc.num_free == 100
    full = alloc.allocate(100)
    assert full == tuple(range(0, 100))

    runs = coalesce_block_runs([10, 11, 12, 20, 21, 99], [0, 1, 2, 3, 4, 10])
    assert runs == [(10, 0, 3), (20, 3, 2), (99, 10, 1)]


def test_consumer_host_swap_pool_byte_exact_roundtrip():
    num_gpu = 64
    bpb = 512
    gpu_buf = torch.zeros((num_gpu, bpb), dtype=torch.uint8)
    rng = np.random.default_rng(1234)
    src_blocks = [3, 4, 5, 17, 29, 30, 41, 60]
    expected_payloads = {}
    for b in src_blocks:
        data = torch.from_numpy(rng.integers(0, 256, size=(bpb,), dtype=np.uint8))
        gpu_buf[b].copy_(data)
        expected_payloads[b] = data.clone()

    pool = ConsumerHostSwapPool(gpu_buf, num_swap_blocks=32, max_direct_runs=2)
    host_slots = [10, 11, 12, 13, 14, 15, 16, 17]
    pool.submit_swap_out("req-1", src_blocks, host_slots)
    pool.retire_completed_swap_outs()

    # Clobber original GPU blocks completely to simulate reuse by other streams.
    gpu_buf.fill_(0xAA)

    new_blocks = [61, 12, 13, 1, 48, 49, 22, 9]
    pool.submit_swap_in("req-1", new_blocks, host_slots)

    for old_b, new_b in zip(src_blocks, new_blocks, strict=True):
        assert torch.equal(gpu_buf[new_b], expected_payloads[old_b])


def test_consumer_kv_manager_bijective_detach_reattach(monkeypatch):
    cfg = UnifiedKVConfig(
        enabled=True,
        role="consumer",
        page_placement="worker",
        worker_placement_fast_path=True,
        conserve_pool=True,
        peer_fetch_enabled=True,
        csa_storage_page_size=16,
        warm_policy="score_topk",
        resident_page_ratio=0.5,
        token_buffer_slots=128,
        d_host_swap_enabled=True,
    )
    monkeypatch.setattr(
        "vllm.v1.core.kv_cache_coordinator.get_unified_kv_config", lambda: cfg
    )
    c4a_layers = [f"model.layers.{i}.attn" for i in range(3)]
    c4a_spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=4,
        model_version="deepseek_v4",
    )
    full_spec = FullAttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=64, dtype=torch.uint8
    )
    swa_spec = SlidingWindowSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.uint8,
        sliding_window=128,
    )
    cache_config = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["full.0"], full_spec),
            KVCacheGroupSpec(["swa.0"], swa_spec),
            *[KVCacheGroupSpec([ln], c4a_spec) for ln in c4a_layers],
        ],
    )
    mgr = KVCacheManager(
        cache_config,
        max_model_len=32768,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        enable_caching=False,
        unified_kv_policy_map=UnifiedKVPolicyMap.from_kv_cache_config(
            cfg, cache_config
        ),
    )

    free_initial = mgr.block_pool.get_num_free_blocks()
    handoff = UnifiedKVRequestHandoff(
        request_id="req-swap",
        warm_pages_by_layer={
            "full.0": (0, 1, 2, 3),
            "swa.0": (2, 3),
            c4a_layers[0]: (0, 2),
            c4a_layers[1]: (1, 3),
            c4a_layers[2]: (0, 3),
        },
        logical_page_count_by_layer={
            "full.0": 4,
            "swa.0": 4,
            **{ln: 4 for ln in c4a_layers},
        },
        storage_page_size_by_layer={
            "full.0": 64,
            "swa.0": 64,
            **{ln: 16 for ln in c4a_layers},
        },
        remote_owner_by_layer={
            "full.0": "p0",
            "swa.0": "p0",
            **{ln: "p0" for ln in c4a_layers},
        },
        transfer_mode_by_layer={
            "full.0": "full",
            "swa.0": "full",
            **{ln: "partial" for ln in c4a_layers},
        },
    )
    mgr.apply_unified_kv_handoff(handoff)
    (req,) = create_requests(num_requests=1, num_tokens=256, block_size=BLOCK_SIZE)
    req.request_id = "req-swap"
    empty_hits = tuple([] for _ in cache_config.kv_cache_groups)
    mgr.coordinator.allocate_new_computed_blocks("req-swap", empty_hits, 0, 256)
    mgr.coordinator.allocate_new_blocks("req-swap", 257, 257)

    # Simulate worker-side dynamic page replacement having moved logical pages
    # among the same physical C4A bundle blocks.
    sched_before = mgr.get_block_ids("req-swap")
    c4a_phys = [b for b in sched_before[2] if b > 0]
    assert len(c4a_phys) == 3  # 2 warm + 1 generated page
    worker_block_ids = list(list(row) for row in sched_before)
    # Worker moved c4a_phys[0] from page 0 to page 1 in layer 0 via writeback!
    worker_block_ids[2][0], worker_block_ids[2][1] = (
        worker_block_ids[2][1],
        worker_block_ids[2][0],
    )

    counts = mgr.count_ukv_swap_blocks("req-swap")
    assert counts is not None
    num_data, num_tokbuf = counts
    assert num_tokbuf > 0

    old_ids, data_refs, tokbuf_refs = mgr.detach_blocks_for_ukv_swap("req-swap")
    assert len(old_ids) == num_data
    mgr.block_pool.free_blocks(reversed(tokbuf_refs))
    mgr.block_pool.free_blocks(reversed(data_refs))
    # Every single block is back in free_pool while metadata stays suspended!
    assert mgr.block_pool.get_num_free_blocks() == free_initial

    # Allocate dummy blocks to scramble physical IDs before swap-in.
    dummy = mgr.block_pool.get_new_blocks(7)
    old_to_new, new_gpu_ids = mgr.reattach_blocks_for_ukv_swap("req-swap")
    assert set(old_to_new.keys()) == set(old_ids)
    assert set(old_to_new.values()) == set(new_gpu_ids)
    assert set(new_gpu_ids).isdisjoint({b.block_id for b in dummy})

    # Verify residency_store local_block_id remapped cleanly.
    for smgr in mgr.coordinator.single_type_managers:
        if isinstance(smgr, PartialResidencyManager):
            snap = smgr.residency_store.snapshot()
            for rec in snap.values():
                if rec.state == PageResidencyState.LOCAL_READY:
                    assert rec.local_block_id in set(new_gpu_ids)

    # Verify worker-side bijective remap preserves dynamic writeback positions!
    remapped_worker = [
        [old_to_new.get(b, b) if b >= 0 else b for b in row]
        for row in worker_block_ids
    ]
    assert remapped_worker[2][1] == old_to_new[c4a_phys[0]]
    assert remapped_worker[2][0] == -1
    assert mgr.get_unified_kv_tokbuf_block_ids("req-swap") is not None

    # Finally free request + dummy blocks and verify 0 block leak.
    mgr.block_pool.free_blocks(dummy)
    mgr.free(req)
    assert mgr.block_pool.get_num_free_blocks() == free_initial


def _handoff_scheduler(
    *,
    swap_enabled: bool = True,
    swap_blocks: int = 64,
    watermark: int = 0,
    max_hold_s: float = 90.0,
    num_blocks: int = 12,
):
    os.environ["UNIFIED_KV_CONSERVE_POOL"] = "0"
    scheduler = create_scheduler(
        enable_prefix_caching=False,
        max_num_batched_tokens=200,
        block_size=16,
        num_blocks=num_blocks,
    )
    scheduler._preempt_resubmit = True
    scheduler._d_host_swap_enabled = swap_enabled
    scheduler._d_host_swap_allocator = HostSwapExtentAllocator(
        swap_blocks if swap_enabled else 0
    )
    scheduler._d_host_swap_watermark = watermark
    scheduler._d_host_swap_max_hold_s = max_hold_s
    scheduler.kv_cache_manager.apply_unified_kv_handoff = lambda handoff: None
    return scheduler


def _attach_simple_handoff(request: Request) -> None:
    layer = "model.layers.0.self_attn"
    handoff = build_unified_kv_request_handoff(
        request_id=request.request_id,
        candidates={},
        layer_policies={
            layer: UnifiedKVLayerPolicy(
                layer_name=layer, enabled=True, transfer_mode="full"
            )
        },
        logical_page_count_by_layer={layer: 2},
        storage_page_size_by_layer={layer: 16},
    )
    request.kv_transfer_params = with_unified_kv_request_handoff({}, handoff)


def _runner_output(requests: list[Request], token_id: int = 7) -> ModelRunnerOutput:
    return ModelRunnerOutput(
        req_ids=[r.request_id for r in requests],
        req_id_to_index={r.request_id: i for i, r in enumerate(requests)},
        sampled_token_ids=[[token_id] for _ in requests],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def test_scheduler_in_place_swap_out_and_swap_in_lifecycle():
    scheduler = _handoff_scheduler(num_blocks=11, swap_blocks=32, watermark=0)
    free_at_start = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    reqs = create_requests(num_requests=2, num_tokens=80, block_size=16, max_tokens=4)
    for r in reqs:
        _attach_simple_handoff(r)

    scheduler.add_request(reqs[0])
    out0 = scheduler.schedule()
    scheduler.add_request(reqs[1])
    out1 = scheduler.schedule()
    scheduler.update_from_output(out0, _runner_output([reqs[0]]))

    # Step 2: reqs[0] needs a 6th block for token 81 -> swaps out reqs[1] (NOT aborted!).
    out2 = scheduler.schedule()
    victim = reqs[1]
    assert victim.status == RequestStatus.PREEMPTED
    assert victim.request_id not in out2.finished_req_ids
    assert victim.request_id not in out2.request_error_ids
    assert out2.ukv_swap_out_cmds is not None
    assert victim.request_id in out2.ukv_swap_out_cmds
    assert len(scheduler.ukv_swapped_waiting) == 1

    # Retire out1 and out2 (fenced D2H blocks return to pool on out2 retirement).
    scheduler.update_from_output(out1, _runner_output([victim]))
    scheduler.update_from_output(out2, _runner_output([reqs[0]]))
    assert victim.request_id not in scheduler._pending_swap_out_frees

    # Finish reqs[0] so HBM recovers, then verify victim swaps right back in!
    scheduler.finish_requests(reqs[0].request_id, RequestStatus.FINISHED_STOPPED)
    out3 = scheduler.schedule()
    assert len(scheduler.ukv_swapped_waiting) == 0
    assert victim.status == RequestStatus.RUNNING
    assert out3.ukv_swap_in_cmds is not None
    assert victim.request_id in out3.ukv_swap_in_cmds
    assert victim.request_id not in out3.scheduled_cached_reqs.resumed_req_ids

    scheduler.update_from_output(out3, _runner_output([victim]))
    assert scheduler._d_host_swap_allocator.num_free == 32
    scheduler.finish_requests(victim.request_id, RequestStatus.FINISHED_STOPPED)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free_at_start


def test_scheduler_swap_abort_and_timeout_escape_hatch():
    # Case 1: Slab full -> degrades cleanly to ukv_preempted abort.
    scheduler_small = _handoff_scheduler(num_blocks=11, swap_blocks=2, watermark=0)
    reqs = create_requests(num_requests=2, num_tokens=80, block_size=16)
    for r in reqs:
        _attach_simple_handoff(r)
    scheduler_small.add_request(reqs[0])
    out0 = scheduler_small.schedule()
    scheduler_small.add_request(reqs[1])
    scheduler_small.schedule()
    scheduler_small.update_from_output(out0, _runner_output([reqs[0]]))
    out2 = scheduler_small.schedule()
    assert reqs[1].status == RequestStatus.FINISHED_ABORTED
    assert reqs[1].stop_reason == PREEMPTED_STOP_REASON
    assert reqs[1].request_id in out2.request_error_ids

    # Case 2: Client abort while suspended in ukv_swapped_waiting leaks 0 blocks/slots.
    scheduler = _handoff_scheduler(num_blocks=11, swap_blocks=32, watermark=10)
    free_init = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    reqs2 = create_requests(num_requests=2, num_tokens=80, block_size=16)
    for r in reqs2:
        _attach_simple_handoff(r)
    scheduler.add_request(reqs2[0])
    o0 = scheduler.schedule()
    scheduler.add_request(reqs2[1])
    o1 = scheduler.schedule()
    scheduler.update_from_output(o0, _runner_output([reqs2[0]]))
    o2 = scheduler.schedule()
    assert len(scheduler.ukv_swapped_waiting) == 1
    # Abort reqs2[1] while D2H is still fenced in _pending_swap_out_frees!
    scheduler.finish_requests(reqs2[1].request_id, RequestStatus.FINISHED_ABORTED)
    assert len(scheduler.ukv_swapped_waiting) == 0
    scheduler.update_from_output(o1, _runner_output([reqs2[1]]))
    scheduler.update_from_output(o2, _runner_output([reqs2[0]]))
    scheduler.finish_requests(reqs2[0].request_id, RequestStatus.FINISHED_STOPPED)
    assert scheduler._d_host_swap_allocator.num_free == 32
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free_init


def test_proxy_compute_vs_lease_quota_decoupling():
    proxy_path = (
        Path(__file__).resolve().parents[3]
        / "pd_dsv4_run/scripts3m_p2imp/ukv_pair_proxy_rs.py"
    )
    spec = importlib.util.spec_from_file_location("ukv_pair_proxy_rs_test", proxy_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mod.global_args = SimpleNamespace(
        pair_decode=True,
        helper_mode="import",
        helper_max_inflight=0,
        helper_max_compute_inflight=14,
        helper_max_lease_inflight=36,
        helper_min_tokens=2048,
        helper_hop_overhead_tokens=100_000,
        prefill_weight=2.0,
        decode_token_soft_cap=5_000_000,
        handoff_inflight_soft_cap=12,
    )
    fake_app = SimpleNamespace(
        state=SimpleNamespace(
            prefill=[object(), object(), object()],
            decode=[object(), object(), object()],
            helpers=[object(), object()],
            prefill_inflight=[4, 4, 4],
            prefill_inflight_tokens=[400_000, 400_000, 400_000],
            decode_inflight=[10, 10, 10],
            decode_inflight_tokens=[1_000_000, 1_000_000, 1_000_000],
            handoff_inflight_reqs=[0, 0, 0],
            pair_dead=[False, False, False],
            helper_dead=[False, False],
            # Helper 0 has 20 held RDMA leases (>14!) but only 5 active computes!
            helper_inflight=[5, 14],
            helper_lease_inflight=[20, 20],
            helper_inflight_tokens=[50_000, 200_000],
            rr_counter=0,
            helper_rr_counter=0,
        )
    )
    h_idx, _, _, reason = mod._select_helper_or_direct(fake_app, 32768)
    # Previously helper 0 would be blocked at 14 even while idle on compute;
    # now helper 0 (compute=5 < 14, lease=20 < 36) is admitted!
    assert h_idx == 0
    assert reason == "helper_0"

    # Once lease reaches 36, helper 0 is gated to protect P3/P4 HBM (<40%).
    fake_app.state.helper_lease_inflight[0] = 36
    h_idx2, _, _, _ = mod._select_helper_or_direct(fake_app, 32768)
    assert h_idx2 is None


def test_pp_phase_batch_condenses_non_current_batch_on_swap_out():
    """Regression test: removing a swapped-out request from the non-selected
    PP phase batch must immediately condense its _req_ids gaps so the next
    turn's prev_sampled_token_ids indices never exceed [num_reqs, 1]."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
    from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    def make_batch() -> InputBatch:
        return InputBatch(
            max_num_reqs=8,
            max_model_len=64,
            max_num_batched_tokens=16,
            device=torch.device("cpu"),
            vocab_size=32,
            block_sizes=[16],
            kernel_block_sizes=[16],
        )

    b0, b1 = make_batch(), make_batch()
    b1.block_table.share_device_buffers(b0.block_table)
    runner = object.__new__(GPUModelRunner)
    runner._pp_phase_batches = [b0, b1]
    runner._pp_device_batch = b0
    runner.input_batch = b0
    runner._unified_kv_worker_lru = None
    runner.requests = {}

    for batch, rids in ((b0, ("a0", "a1")), (b1, ("b0", "b1", "b2"))):
        for idx, rid in enumerate(rids):
            st = CachedRequestState(
                req_id=rid,
                prompt_token_ids=[1, 2, 3],
                sampling_params=SamplingParams(),
                pooling_params=None,
                mm_features=[],
                block_ids=([idx + 1],),
                generator=None,
                num_computed_tokens=3,
                output_token_ids=[4],
            )
            runner.requests[rid] = st
            batch.add_request(st)
        batch.condense()
        batch.refresh_metadata()

    # Step on phase batch b0 swaps out "b0" (held in non-current batch b1 at row 0).
    sched_out = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData(
            req_ids=["a0", "a1"],
            resumed_req_ids=set(),
            new_token_ids=[],
            all_token_ids={},
            new_block_ids=[None, None],
            num_computed_tokens=[4, 4],
            num_output_tokens=[1, 1],
        ),
        num_scheduled_tokens={"a0": 1, "a1": 1},
        total_num_scheduled_tokens=2,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[0],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        ukv_swap_out_cmds={"b0": ((1,), (0,))},
    )
    GPUModelRunner._select_pp_phase_batch(runner, sched_out)
    assert runner.input_batch is b0
    # b1 must have no None gaps in _req_ids and len(_req_ids) == b1.num_reqs == 2!
    assert b1.num_reqs == 2
    assert len(b1.req_ids) == 2
    assert None not in b1.req_ids
    assert set(b1.req_ids) == {"b1", "b2"}
    assert set(b1.req_id_to_index.values()) == {0, 1}
    assert not b1.batch_update_builder.has_removed()


def test_async_scheduler_swap_out_preserves_shared_spec_placeholders():
    """Regression test: swapping out a request in AsyncScheduler with MTP/spec
    decoding must never mutate _spec_token_placeholders in place, so peer
    requests never schedule num_new_tokens=1 with 2 draft tokens."""
    os.environ["UNIFIED_KV_CONSERVE_POOL"] = "0"
    scheduler = create_scheduler(
        enable_prefix_caching=False,
        max_num_batched_tokens=200,
        block_size=16,
        num_blocks=13,
        async_scheduling=True,
    )
    scheduler.num_spec_tokens = 2
    scheduler.num_lookahead_tokens = 2
    scheduler._spec_token_placeholders = [-1, -1]
    scheduler._preempt_resubmit = True
    scheduler._d_host_swap_enabled = True
    scheduler._d_host_swap_allocator = HostSwapExtentAllocator(64)
    scheduler._d_host_swap_watermark = 0
    scheduler._d_host_swap_max_hold_s = 90.0
    scheduler.kv_cache_manager.apply_unified_kv_handoff = lambda handoff: None

    reqs = create_requests(num_requests=3, num_tokens=62, block_size=16, max_tokens=20)
    for r in reqs:
        _attach_simple_handoff(r)
        scheduler.add_request(r)

    # Prefill step for all 3 requests (4 blocks each = 12 blocks used; 0 free + null).
    out0 = scheduler.schedule()
    assert len(out0.scheduled_new_reqs) == 3
    assert scheduler._spec_token_placeholders == [-1, -1]
    for r in reqs:
        assert r.spec_token_ids == [-1, -1]
        assert r.spec_token_ids is not scheduler._spec_token_placeholders

    # Next step needs lookahead block -> swaps out reqs[2]!
    # Remaining scheduled request(s) MUST NOT have spec_token_ids wiped in-place!
    scheduler.update_from_output(out0, _runner_output(reqs))
    out1 = scheduler.schedule()
    assert out1.ukv_swap_out_cmds is not None
    assert scheduler._spec_token_placeholders == [-1, -1]
    assert sum(out1.num_scheduled_tokens.values()) == out1.total_num_scheduled_tokens
    for rid, spec_toks in out1.scheduled_spec_decode_tokens.items():
        assert out1.num_scheduled_tokens[rid] == 1 + len(spec_toks)


def test_parked_request_swap_out_syncs_post_writeback_block_ids():
    """Regression test: when a request was parked by PP phase-batch cadence
    after native writebacks mutated its CPU block-table row, swapping it out
    while holding_batch is None must sync parked_block_rows into block_ids
    before clearing parked_block_rows."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

    batch = InputBatch(
        max_num_reqs=4,
        max_model_len=128,
        max_num_batched_tokens=16,
        device=torch.device("cpu"),
        vocab_size=32,
        block_sizes=[16],
        kernel_block_sizes=[16],
    )
    st = CachedRequestState(
        req_id="r-parked",
        prompt_token_ids=list(range(48)),
        sampling_params=SamplingParams(),
        pooling_params=None,
        mm_features=[],
        # Initial pre-writeback warm layout: pages 0,1 resident (blocks 10, 11), page 2 remote (-1).
        block_ids=([10, 11, -1],),
        generator=None,
        num_computed_tokens=48,
        output_token_ids=[5],
    )
    batch.add_request(st)
    batch.condense()
    batch.refresh_metadata()

    # Simulate C++ native writeback permuting the live CPU block table row
    # WITHOUT touching Python st.block_ids: page 1 evicted (-1), page 2 admitted (11).
    row_idx = batch.req_id_to_index["r-parked"]
    batch.block_table[0].block_table.np[row_idx, :3] = [10, -1, 11]

    # Park the request (as happens between PP cadence turns): holding_batch becomes None!
    batch.park_requests([st])
    batch.condense()
    batch.refresh_metadata()
    assert "r-parked" not in batch.req_id_to_index
    assert st.parked_block_rows is not None
    # Python list is still stale pre-writeback [10, 11, -1] while parked!
    assert st.block_ids == ([10, 11, -1],)

    # Swap-out sync + Swap-in bijective remap {10: 20, 11: 21}:
    batch.sync_parked_block_ids(st)
    assert st.parked_block_rows is None
    assert st.block_ids == ([10, -1, 11],)

    storage = torch.zeros((32, 64), dtype=torch.uint8)
    pool = ConsumerHostSwapPool(storage, num_swap_blocks=16)
    st.block_ids = pool.remap_block_id_rows(st.block_ids, {10: 20, 11: 21})
    assert st.block_ids == ([20, -1, 21],)


