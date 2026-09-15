# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Per-layer writeback slots, the per-layer drain barrier, and the
background copy worker — control-plane tests without a GPU.

General principle under test: one descriptor slot per layer plus a
step-granularity barrier bounds each layer to at most one in-flight
writeback batch, so a layer's reservation never contends with another
layer's, and a layer's drain must not block on another layer's pending
writeback (page namespaces are per-layer).
"""

from __future__ import annotations

import threading

import pytest
import torch

from vllm.v1.unified_kv.replacement import (
    PendingRemapCoordinator,
    PendingRemapKey,
    ReplacementScratchArena,
)
from vllm.v1.unified_kv.writeback_worker import BgCopyWorker


def _key(layer: str, request: str = "req") -> PendingRemapKey:
    return PendingRemapKey(
        request_id=request,
        request_generation=0,
        layer_name=layer,
        group_idx=0,
        incoming_page_id=1,
        victim_page_id=2,
        target_block_id=0,
    )


def _coordinator() -> PendingRemapCoordinator:
    scratch = ReplacementScratchArena(
        num_slots=8, storage_block_size=2, payload_width=4
    )
    return PendingRemapCoordinator(scratch)


class _FakeSession:
    """Minimal stand-in for the peer-fetch session's slot accounting."""

    def __init__(self, slots: int = 24) -> None:
        self.slots = slots
        self.inflight: dict[int, int] = {}
        self.next_seq = 0
        self.cancelled: list[int] = []

    def reserve_writeback_descriptor(self, layer_index=None):
        if layer_index is not None:
            slot = layer_index % self.slots
            if slot in self.inflight:
                return None
        else:
            free = [i for i in range(self.slots) if i not in self.inflight]
            if not free:
                return None
            slot = free[0]
        self.next_seq += 1
        self.inflight[slot] = self.next_seq
        return slot, self.next_seq

    def cancel_writeback_descriptor(self, slot, seq) -> None:
        self.cancelled.append(slot)
        self.inflight.pop(slot, None)

    def retire(self, slot: int) -> None:
        self.inflight.pop(slot, None)


# --- per-layer slot reservation ---------------------------------------- #


def test_per_layer_reservation_uses_own_slot():
    session = _FakeSession(slots=24)
    assert session.reserve_writeback_descriptor(3) == (3, 1)
    assert session.reserve_writeback_descriptor(5) == (5, 2)
    # The same layer's slot is occupied until completion: transient None.
    assert session.reserve_writeback_descriptor(3) is None
    # Other layers are unaffected.
    assert session.reserve_writeback_descriptor(6) == (6, 3)
    # Retiring the layer's descriptor frees exactly that slot.
    session.retire(3)
    assert session.reserve_writeback_descriptor(3) == (3, 4)


def test_per_layer_reservation_wraps_below_slot_count():
    session = _FakeSession(slots=4)
    assert session.reserve_writeback_descriptor(7)[0] == 3


# --- per-layer drain barrier ------------------------------------------- #


def _reserve_and_execute(
    coordinator: PendingRemapCoordinator,
    key: PendingRemapKey,
    *,
    writeback_seq: int,
) -> None:
    """Full reserve→bind→execute flow so the item can legally complete."""
    persistent = torch.zeros(2, 2, 4, dtype=torch.uint8)
    staging = torch.full_like(persistent, 99)
    item = coordinator.reserve(
        key,
        required_fetch_seq=1,
        writeback_seq=writeback_seq,
        on_commit=lambda _: None,
    )
    assert item is not None
    backup, overwrite = coordinator.bind_pending_source(
        key,
        source_cache=staging,
        source_slot=0,
        persistent_cache=persistent,
    )
    backup()
    overwrite()


def test_drain_waits_only_for_target_layer():
    coordinator = _coordinator()
    _reserve_and_execute(coordinator, _key("layer.a"), writeback_seq=2)

    # No completion ever arrives for layer.a; the barrier for layer.b must
    # return immediately despite layer.a's pending remap.
    coordinator.drain(
        poll=lambda: (),
        wait=lambda: None,
        timeout_s=0.05,
        layer_name="layer.b",
    )
    assert coordinator.has_pending

    # The barrier for layer.a itself must time out (bounded wait expiry).
    with pytest.raises(RuntimeError, match="layer.a"):
        coordinator.drain(
            poll=lambda: (),
            wait=lambda: None,
            timeout_s=0.05,
            layer_name="layer.a",
        )


def test_drain_layer_completes_after_poll():
    coordinator = _coordinator()
    committed: list[str] = []
    key = _key("layer.a")
    persistent = torch.zeros(2, 2, 4, dtype=torch.uint8)
    staging = torch.full_like(persistent, 99)
    coordinator.reserve(
        key,
        required_fetch_seq=1,
        writeback_seq=2,
        on_commit=lambda _: committed.append(key.layer_name),
    )
    # Execute via bind: a reserved remap without execution cannot commit.
    backup, overwrite = coordinator.bind_pending_source(
        key,
        source_cache=staging,
        source_slot=0,
        persistent_cache=persistent,
    )
    backup()
    overwrite()
    coordinator.drain(
        poll=lambda: ((key, True),),
        wait=lambda: None,
        timeout_s=0.05,
        layer_name="layer.a",
    )
    assert committed == ["layer.a"]
    assert not coordinator.has_pending


def test_drain_retires_other_layers_opportunistically():
    coordinator = _coordinator()
    key_a = _key("layer.a")
    key_b = _key("layer.b")
    _reserve_and_execute(coordinator, key_a, writeback_seq=2)
    _reserve_and_execute(coordinator, key_b, writeback_seq=3)
    # Both completions ride in the same one-shot poll (like the real
    # descriptor-key registry): layer.a's barrier retires layer.b's item
    # opportunistically even though it only waits for layer.a.
    results = [(key_a, True), (key_b, True)]

    def poll():
        out = tuple(results)
        results.clear()
        return out

    coordinator.drain(
        poll=poll,
        wait=lambda: None,
        timeout_s=0.05,
        layer_name="layer.a",
    )
    assert not coordinator.has_pending


# --- background copy worker -------------------------------------------- #


def test_bg_copy_worker_runs_jobs_and_drains():
    worker = BgCopyWorker()
    done: list[int] = []
    lock = threading.Lock()

    def job(i: int):
        def run() -> None:
            with lock:
                done.append(i)

        return run

    for i in range(8):
        worker.submit(job(i))
    worker.drain(timeout_s=10.0)
    assert sorted(done) == list(range(8))
    worker.close()


def test_bg_copy_worker_preserves_fifo_order():
    worker = BgCopyWorker()
    order: list[int] = []
    lock = threading.Lock()

    def job(i: int):
        def run() -> None:
            # A tiny sleep makes ordering violations observable.
            import time

            time.sleep(0.001)
            with lock:
                order.append(i)

        return run

    for i in range(16):
        worker.submit(job(i))
    worker.drain(timeout_s=10.0)
    assert order == list(range(16))
    worker.close()


def test_bg_copy_worker_job_exception_does_not_hang_drain():
    worker = BgCopyWorker()

    def bad() -> None:
        raise RuntimeError("copy failed")

    worker.submit(bad)
    worker.drain(timeout_s=10.0)  # must not raise nor hang
    worker.close()


# --- deferred reserve + bind + execute --------------------------------- #


def test_reserve_bind_execute_matches_synchronous_path():
    persistent = torch.arange(2 * 2 * 4, dtype=torch.uint8).view(2, 2, 4)
    staging = torch.full_like(persistent, 99)
    coordinator = _coordinator()
    key = _key("layer.a")

    item = coordinator.reserve(
        key,
        required_fetch_seq=1,
        writeback_seq=2,
        on_commit=lambda _: None,
    )
    assert item is not None
    backup, overwrite = coordinator.bind_pending_source(
        key,
        source_cache=staging,
        source_slot=0,
        persistent_cache=persistent,
    )
    # Deferred execution: nothing copied yet.
    assert not torch.equal(persistent[0], staging[0])
    backup()
    overwrite()
    assert torch.equal(persistent[0], staging[0])


def test_reserve_then_complete_without_bind_is_rejected():
    coordinator = _coordinator()
    key = _key("layer.a")
    coordinator.reserve(
        key,
        required_fetch_seq=1,
        writeback_seq=2,
        on_commit=lambda _: None,
    )
    # Completing a remap whose source was never bound is a bug.
    with pytest.raises(RuntimeError):
        coordinator.complete(key)


@pytest.mark.parametrize("has_consumed_event", [False, True])
def test_conserved_forward_signals_consumed_before_admission(
    monkeypatch, has_consumed_event
):
    from types import SimpleNamespace

    from vllm.models.deepseek_v4.nvidia import flashmla
    from vllm.v1.unified_kv import writeback_worker

    order = []
    stream = object()
    tensor = torch.zeros((1, 1), dtype=torch.int32)
    session = object()
    event = SimpleNamespace(
        record=lambda current: order.append(("consumed", current))
    )
    prepared = SimpleNamespace(
        consumed_event=event if has_consumed_event else None,
        compact_slots=True,
        ticket=SimpleNamespace(
            session=session,
            supports_in_graph_wait=True,
            mark_ordered_in_graph=lambda: None,
            arm_snapshot=lambda: None,
        ),
        remote_indices=tensor,
        remote_lens=tensor,
        staging_cache=tensor,
    )
    provider = SimpleNamespace(
        submit=lambda **kwargs: prepared,
        wait_host=lambda item: order.append("wait"),
        release_after_current_stream=lambda item: order.append("release"),
    )
    attention = SimpleNamespace(
        prefix="model.layers.2.attn",
        compress_ratio=4,
        _remote_staging_provider=provider,
        _fused_session=session,
        _fused_split_prefused=lambda *args: True,
        _backend_publish_ok=lambda: False,
        _fused_scratch_slices_for=lambda *args: (tensor, tensor),
        _fused_split_fn=object(),
        _fused_split_graph=SimpleNamespace(
            run=lambda *args, **kwargs: order.append("attention")
        ),
        _admit_worker_pages_fast=lambda **kwargs: order.append("admit"),
    )
    swa_metadata = SimpleNamespace(
        unified_kv_request_ids=("req",),
        seq_lens=torch.tensor([1]),
        token_to_req_indices=torch.tensor([0]),
        is_valid_token=torch.tensor([True]),
        decode_swa_lens=tensor,
        decode_swa_indices=tensor,
    )
    attn_metadata = SimpleNamespace(
        req_id_per_token=torch.tensor([0]),
        unified_kv_worker_lru=object(),
        unified_kv_worker_row=object(),
        unified_kv_worker_patch=object(),
        unified_kv_group_idx=0,
    )
    monkeypatch.setattr(flashmla, "_MISS_TRACE_ENABLED", False)
    monkeypatch.setattr(flashmla, "_log_fused_split_default_path", lambda *args: None)
    monkeypatch.setattr(
        flashmla, "get_forward_context", lambda: SimpleNamespace(additional_kwargs={})
    )
    monkeypatch.setattr(
        flashmla,
        "get_unified_kv_config",
        lambda: SimpleNamespace(
            conserve_pool=True,
            worker_page_placement=True,
            worker_placement_fast_path=True,
        ),
    )
    monkeypatch.setattr(
        flashmla, "_pad_request_sequences", lambda *args: (("req",), (0,), None, (1,))
    )
    monkeypatch.setattr(writeback_worker, "get_bg_copy_worker", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)

    flashmla.DeepseekV4FlashMLAAttention._forward_decode_split(
        attention,
        q=tensor.unsqueeze(-1),
        swa_cache=tensor,
        kv_cache=tensor,
        persistent_kv_cache=tensor,
        swa_metadata=swa_metadata,
        attn_metadata=attn_metadata,
        split_miss=SimpleNamespace(is_remote=tensor),
        num_decodes=1,
        num_decode_tokens=1,
        block_size=16,
        topk_indices=tensor,
        global_local=tensor,
        local_lens=tensor,
        tile_metadata=None,
        output=tensor,
    )
    expected = ["attention"]
    if has_consumed_event:
        expected.append(("consumed", stream))
    assert order == expected + ["wait", "admit", "release"]


@pytest.mark.parametrize(
    ("compact_slots", "staging_slot_base"),
    [(True, 0), (True, 4), (False, 4)],
    ids=["compact-base0", "compact-base4", "noncompact-absolute-base4"],
)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_conserved_admission_copies_partition_bytes_before_commit(
    monkeypatch, compact_slots, staging_slot_base, device
):
    from types import SimpleNamespace

    from vllm.models.deepseek_v4.nvidia import flashmla
    from vllm.v1.unified_kv import worker_placement, writeback_worker
    from vllm.v1.unified_kv.worker_lru import WorkerKVLRU

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for device-byte coverage")
    layer_name = "model.layers.2.attn"
    group_idx = 1
    request_ids = ("partition-bytes-a", "partition-bytes-b")
    generations = dict(zip(request_ids, (7, 11), strict=True))
    rows = {
        request_ids[0]: [1, 2, -1, -1, 3],
        request_ids[1]: [4, -1, 5],
    }
    rows_before = {request: row.copy() for request, row in rows.items()}
    row_indices = {request: index for index, request in enumerate(request_ids)}
    block_table = torch.full((3, 5), -9, dtype=torch.int32)
    for request, row in rows.items():
        block_table[row_indices[request], : len(row)] = torch.tensor(row)
    block_table_before = block_table.clone()
    lru = WorkerKVLRU(protected_sink_pages=0)
    patched = []

    def worker_row(request, generation, group):
        assert generation == generations[request]
        assert group == group_idx
        return rows[request]

    def worker_patch(remap):
        row = worker_row(remap.request_id, remap.request_generation, remap.group_idx)
        assert row[remap.victim_logical_page_id] == remap.target_block_id
        assert row[remap.logical_page_id] == -1
        row[remap.victim_logical_page_id] = -1
        row[remap.logical_page_id] = remap.target_block_id
        index = row_indices[remap.request_id]
        block_table[index, remap.victim_logical_page_id] = -1
        block_table[index, remap.logical_page_id] = remap.target_block_id
        patched.append(remap)

    # Guard slots and payload-column padding catch writes outside each view.
    staging_backing = torch.full((10, 2, 6), 231, dtype=torch.uint8, device=device)
    staging = staging_backing[1:-1, :, 1:-1]
    persistent_backing = torch.full_like(staging_backing, 233)
    persistent = persistent_backing[1:-1, :, 1:-1]
    pattern = torch.arange(8, dtype=torch.uint8, device=device).view(2, 4)
    for slot in range(8):
        staging[slot].fill_(181 + slot)
        persistent[slot].copy_(pattern + 80 + 8 * slot)
    incoming_pages = [
        (request_ids[0], 2),
        (request_ids[0], 3),
        (request_ids[1], 1),
    ]
    incoming_bytes = {}
    for position, identity in enumerate(incoming_pages):
        payload = pattern + 17 + 41 * position
        incoming_bytes[identity] = payload
        staging[staging_slot_base + position].copy_(payload)
    staging_before = staging_backing.clone()
    persistent_before = persistent_backing.clone()
    expected_persistent = persistent_before.clone()

    scratch_backing = torch.full((6, 2, 6), 237, dtype=torch.uint8, device=device)
    scratch = ReplacementScratchArena(
        num_slots=4,
        storage_block_size=2,
        payload_width=4,
        buffer=scratch_backing[1:-1, :, 1:-1],
    )
    expected_scratch = scratch_backing.clone()
    coordinator = PendingRemapCoordinator(scratch)
    published = []

    class Session(_FakeSession):
        writeback_entries_per_desc = 3

        def layer_index(self, layer):
            assert layer == layer_name
            return 2

        def publish_reserved_writeback(self, **descriptor):
            assert (
                self.inflight[descriptor["descriptor_slot"]]
                == descriptor["writeback_seq"]
            )
            published.append(descriptor)

    session = Session()
    producer_ids = dict(zip(request_ids, (101, 102), strict=True))
    provider = SimpleNamespace(
        _peer_fetch=session,
        pending_remap_coordinator=lambda: coordinator,
        peer_fetch_request_id=producer_ids.__getitem__,
        register_pending_descriptor=coordinator.register_descriptor,
    )
    attention = SimpleNamespace(
        prefix=layer_name,
        compress_ratio=4,
        _remote_staging_provider=provider,
        _resolve_page_slots=flashmla.DeepseekV4FlashMLAAttention._resolve_page_slots,
    )
    prepared = SimpleNamespace(
        compact_slots=compact_slots,
        staging_slot_base=staging_slot_base,
        staging_cache=staging,
        fetch_seq=13,
    )
    if not compact_slots:
        prepared.page_slots = tuple(
            (
                SimpleNamespace(request_id=request, logical_page_id=page),
                staging_slot_base + position,
            )
            for position, (request, page) in enumerate(incoming_pages)
        )
    metadata = SimpleNamespace(
        unified_kv_request_ids=request_ids,
        unified_kv_request_generations=tuple(generations.values()),
        unified_kv_prompt_lens=(40, 24),
        unified_kv_seq_lens_cpu=(48, 32),
        seq_lens=torch.tensor([48, 32, 0]),
    )
    # Sorting/deduplication yields CSR slots [0, 1] for A and [2] for B.
    # Invalid tokens must neither consume slots nor protect A's victims.
    pages = torch.tensor(
        [[3, 2, 3, -1], [1, 1, -1, -1], [0, 1, 2, 3], [0, 1, 4, 2]],
        dtype=torch.int32,
    )
    monkeypatch.setattr(worker_placement, "cpp_worker_lru_module", lambda: None)
    monkeypatch.setattr(writeback_worker, "get_bg_copy_worker", lambda: None)
    monkeypatch.setattr(
        flashmla, "get_unified_kv_config", lambda: SimpleNamespace(conserve_pool=True)
    )
    monkeypatch.delenv("UNIFIED_KV_WB_TRACE", raising=False)

    flashmla.DeepseekV4FlashMLAAttention._admit_worker_pages_fast(
        attention,
        prepared=prepared,
        persistent_kv_cache=persistent,
        swa_metadata=metadata,
        attn_metadata=SimpleNamespace(),
        split_miss=SimpleNamespace(page_ids=pages, remote_pages=pages.clone()),
        num_decodes=3,
        block_size=2,
        token_to_req=torch.tensor([0, 1, 2, 0], dtype=torch.int32),
        is_valid=torch.tensor([True, True, False, False]),
        worker_lru=lru,
        worker_row=worker_row,
        worker_patch=worker_patch,
        worker_group_idx=group_idx,
    )

    items = coordinator.pending
    assert [
        (
            item.key.request_id,
            item.key.incoming_page_id,
            item.key.victim_page_id,
            item.key.target_block_id,
        )
        for item in items
    ] == [
        (request_ids[0], 2, 0, 1),
        (request_ids[0], 3, 1, 2),
        (request_ids[1], 1, 0, 4),
    ]
    assert len(published) == 1
    descriptor = published[0]
    assert descriptor == {
        "descriptor_slot": 2,
        "layer_index": 2,
        "required_fetch_seq": 13,
        "writeback_seq": 1,
        "entries": tuple(
            (
                producer_ids[item.key.request_id],
                item.key.request_generation,
                item.key.victim_page_id,
                item.key.incoming_page_id,
                item.scratch_slot,
            )
            for item in items
        ),
    }
    assert coordinator.descriptor_snapshot() == {(2, 1): 3}
    assert scratch.free_slots == 1
    assert len(coordinator.pinned_page_keys) == 6
    assert coordinator.committed_writebacks == 0
    assert patched == []
    assert rows == rows_before
    torch.testing.assert_close(block_table, block_table_before)
    states = {}
    for request in request_ids:
        state = lru.state(
            request_id=request,
            request_generation=generations[request],
            layer_name=layer_name,
            group_idx=group_idx,
        )
        assert state is not None
        states[request] = state
        assert state.version == 0
        assert state.logical_to_block == {
            page: block for page, block in enumerate(rows_before[request]) if block >= 0
        }
        assert state.protected_pages == {len(rows_before[request]) - 1}

    for item in items:
        key = item.key
        expected_scratch[item.scratch_slot + 1, :, 1:-1] = persistent_before[
            key.target_block_id + 1, :, 1:-1
        ]
        expected_persistent[key.target_block_id + 1, :, 1:-1] = incoming_bytes[
            key.request_id, key.incoming_page_id
        ]
    torch.testing.assert_close(scratch_backing, expected_scratch)
    torch.testing.assert_close(staging_backing, staging_before)
    torch.testing.assert_close(persistent_backing, expected_persistent)

    # Publishing/copying is not producer completion; only the latter commits.
    keys = coordinator.take_descriptor_keys(2, 1)
    assert keys == tuple(item.key for item in items)
    session.retire(2)
    coordinator.drain(poll=lambda: tuple((key, True) for key in keys))
    assert rows == {
        request_ids[0]: [-1, -1, 1, 2, 3],
        request_ids[1]: [-1, 4, 5],
    }
    expected_table = block_table_before.clone()
    for request, row in rows.items():
        expected_table[row_indices[request], : len(row)] = torch.tensor(row)
        state = states[request]
        assert state.logical_to_block == {
            page: block for page, block in enumerate(row) if block >= 0
        }
        assert state.row_snapshot == row
    assert states[request_ids[0]].version == 2
    assert states[request_ids[1]].version == 1
    assert len(patched) == 3
    assert coordinator.committed_writebacks == 3
    assert not coordinator.has_pending
    assert not coordinator.pinned_page_keys
    assert coordinator.descriptor_snapshot() == {}
    assert scratch.free_slots == 4
    assert session.inflight == {}
    torch.testing.assert_close(block_table, expected_table)
    torch.testing.assert_close(persistent_backing, expected_persistent)
    torch.testing.assert_close(scratch_backing, expected_scratch)
    torch.testing.assert_close(staging_backing, staging_before)


@pytest.mark.parametrize(
    ("failure", "accepted_count", "plan_count"),
    [
        ("descriptor-occupied", 0, 2),
        ("descriptor-budget", 1, 2),
        ("pending-budget", 1, 2),
        ("worker-row-error", 2, 1),
        ("worker-plan-error", 2, 2),
        ("bind-first-error", 0, 1),
        ("bind-third-error", 2, 2),
    ],
)
def test_conserved_admission_partial_flush_and_reservation_cleanup(
    monkeypatch, failure, accepted_count, plan_count
):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from vllm.models.deepseek_v4.nvidia import flashmla
    from vllm.v1.unified_kv import worker_placement, writeback_worker
    from vllm.v1.unified_kv.worker_lru import WorkerKVLRU

    requests = ("partial-a", "partial-b")
    layer = "model.layers.2.attn"
    rows = {requests[0]: [1, 2, -1, -1, 3], requests[1]: [4, -1, 5]}
    rows_before = {request: row.copy() for request, row in rows.items()}
    plan_calls = []
    row_calls = []
    patches = []
    published = []

    class CountingLRU(WorkerKVLRU):
        def plan(self, **kwargs):
            request = kwargs["request_id"]
            plan_calls.append(request)
            if failure == "worker-plan-error" and request == requests[1]:
                raise RuntimeError("injected worker plan failure")
            return super().plan(**kwargs)

    class Session(_FakeSession):
        writeback_entries_per_desc = 1 if failure == "descriptor-budget" else 3

        def layer_index(self, layer_name):
            assert layer_name == layer
            return 2

        def publish_reserved_writeback(self, **descriptor):
            published.append(descriptor)

    def worker_row(request, generation, group):
        assert generation == 0 and group == 0
        row_calls.append(request)
        if failure == "worker-row-error" and request == requests[1]:
            raise RuntimeError("injected worker row failure")
        return rows[request]

    def worker_patch(remap):
        row = rows[remap.request_id]
        assert row[remap.victim_logical_page_id] == remap.target_block_id
        assert row[remap.logical_page_id] == -1
        row[remap.victim_logical_page_id] = -1
        row[remap.logical_page_id] = remap.target_block_id
        patches.append(remap)

    persistent = torch.arange(7 * 2 * 4, dtype=torch.uint8).view(7, 2, 4)
    staging = torch.arange(8 * 2 * 4, dtype=torch.uint8).view(8, 2, 4) + 100
    persistent_before = persistent.clone()
    staging_before = staging.clone()
    scratch = ReplacementScratchArena(
        num_slots=4, storage_block_size=2, payload_width=4
    )
    scratch.buffer.fill_(239)
    expected_scratch = scratch.buffer.clone()
    coordinator = PendingRemapCoordinator(
        scratch, max_pending=1 if failure == "pending-budget" else None
    )
    lru = CountingLRU(protected_sink_pages=0)
    session = Session()
    if failure == "descriptor-occupied":
        assert session.reserve_writeback_descriptor(2) == (2, 1)
    provider = SimpleNamespace(
        _peer_fetch=session,
        pending_remap_coordinator=lambda: coordinator,
        peer_fetch_request_id={requests[0]: 101, requests[1]: 102}.__getitem__,
        register_pending_descriptor=coordinator.register_descriptor,
    )
    source = staging
    if failure == "bind-first-error":
        source = staging[:4]
    elif failure == "bind-third-error":
        source = staging[:6]
    prepared = SimpleNamespace(
        compact_slots=True,
        staging_slot_base=4,
        staging_cache=source,
        fetch_seq=13,
    )
    pages = torch.tensor([[2, 3], [1, -1]], dtype=torch.int32)
    monkeypatch.setattr(worker_placement, "cpp_worker_lru_module", lambda: None)
    monkeypatch.setattr(writeback_worker, "get_bg_copy_worker", lambda: None)
    monkeypatch.setattr(
        flashmla, "get_unified_kv_config", lambda: SimpleNamespace(conserve_pool=True)
    )
    monkeypatch.delenv("UNIFIED_KV_WB_TRACE", raising=False)
    if failure.startswith("bind-"):
        error = pytest.raises(ValueError, match="source_slot is outside")
    elif failure.startswith("worker-"):
        error = pytest.raises(RuntimeError, match="injected worker")
    else:
        error = nullcontext()
    with error:
        flashmla.DeepseekV4FlashMLAAttention._admit_worker_pages_fast(
            SimpleNamespace(prefix=layer, _remote_staging_provider=provider),
            prepared=prepared,
            persistent_kv_cache=persistent,
            swa_metadata=SimpleNamespace(
                unified_kv_request_ids=requests,
                seq_lens=torch.tensor([12, 8]),
            ),
            attn_metadata=SimpleNamespace(),
            split_miss=SimpleNamespace(page_ids=pages, remote_pages=pages.clone()),
            num_decodes=2,
            block_size=2,
            token_to_req=torch.tensor([0, 1], dtype=torch.int32),
            is_valid=torch.tensor([True, True]),
            worker_lru=lru,
            worker_row=worker_row,
            worker_patch=worker_patch,
            worker_group_idx=0,
        )

    expected = [
        (requests[0], 2, 0, 1),
        (requests[0], 3, 1, 2),
        (requests[1], 1, 0, 4),
    ][:accepted_count]
    assert plan_calls == list(requests[:plan_count])
    assert row_calls == list(requests[: 1 if failure == "bind-first-error" else 2])
    assert rows == rows_before
    assert patches == []
    assert coordinator.committed_writebacks == 0
    assert len(published) == bool(accepted_count)
    items = coordinator.pending
    assert len(items) == accepted_count
    assert [
        (
            item.key.request_id,
            item.key.incoming_page_id,
            item.key.victim_page_id,
            item.key.target_block_id,
        )
        for item in items
    ] == expected
    assert scratch.free_slots == 4 - accepted_count
    assert len(coordinator.pinned_page_keys) == 2 * accepted_count
    expected_persistent = persistent_before.clone()
    for position, item in enumerate(items):
        target = item.key.target_block_id
        expected_persistent[target] = staging_before[4 + position]
        expected_scratch[item.scratch_slot] = persistent_before[target]
    torch.testing.assert_close(persistent, expected_persistent)
    torch.testing.assert_close(scratch.buffer, expected_scratch)
    torch.testing.assert_close(staging, staging_before)
    for request in requests:
        state = lru.state(
            request_id=request, request_generation=0, layer_name=layer, group_idx=0
        )
        if state is not None:
            assert state.version == 0
            assert state.logical_to_block == {
                page: block
                for page, block in enumerate(rows_before[request])
                if block >= 0
            }

    if accepted_count:
        descriptor = published[0]
        assert descriptor["descriptor_slot"] == descriptor["layer_index"] == 2
        assert descriptor["required_fetch_seq"] == 13
        assert len(descriptor["entries"]) == accepted_count
        keys = coordinator.take_descriptor_keys(2, descriptor["writeback_seq"])
        assert keys == tuple(item.key for item in items)
        session.retire(2)
        coordinator.drain(poll=lambda: tuple((key, True) for key in keys))
    for request, incoming, victim, target in expected:
        rows_before[request][victim] = -1
        rows_before[request][incoming] = target
    assert rows == rows_before
    for request in plan_calls:
        state = lru.state(
            request_id=request, request_generation=0, layer_name=layer, group_idx=0
        )
        assert state.version == sum(item[0] == request for item in expected)
        assert state.logical_to_block == {
            page: block for page, block in enumerate(rows[request]) if block >= 0
        }
    assert len(patches) == accepted_count
    assert coordinator.committed_writebacks == accepted_count
    assert not coordinator.has_pending
    assert not coordinator.pinned_page_keys
    assert coordinator.descriptor_snapshot() == {}
    assert scratch.free_slots == 4
    assert session.inflight == ({2: 1} if failure == "descriptor-occupied" else {})
    assert session.cancelled == ([2] if failure == "bind-first-error" else [])
    torch.testing.assert_close(persistent, expected_persistent)
    torch.testing.assert_close(scratch.buffer, expected_scratch)
    torch.testing.assert_close(staging, staging_before)


def _conserved_plan_forward_case(
    monkeypatch,
    *,
    compact_slots=True,
    ready=True,
    has_session=True,
    plan_enabled=True,
    prefused=True,
    failure=None,
    discard_fails=False,
    peer_fault=False,
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.models.deepseek_v4.nvidia import flashmla
    from vllm.v1.unified_kv import warm_pins, writeback_worker

    order = []
    tensor = torch.zeros((1, 1), dtype=torch.int32)
    layer = "model.layers.2.attn"
    stream = object()
    session = SimpleNamespace(ready=ready)
    lru = object()
    pending_pin = ("req", 3, layer, 0, 2)
    warm_pin = ("req", 3, layer, 0, 4)

    def step(name):
        order.append(name)
        if failure == name:
            if peer_fault:
                raise flashmla.PeerFetchFault(7, 13)
            raise RuntimeError(f"injected {name}")

    def consume(current):
        assert current is stream
        step("consumed")

    prepared = SimpleNamespace(
        admission_plan_discard=None,
        consumed_event=SimpleNamespace(record=consume),
        compact_slots=compact_slots,
        ticket=SimpleNamespace(
            session=session,
            supports_in_graph_wait=True,
            mark_ordered_in_graph=lambda: step("mark_ordered_in_graph"),
            arm_snapshot=lambda: step("arm_snapshot"),
        ),
        remote_indices=tensor,
        remote_lens=tensor,
        staging_cache=tensor,
    )
    pipeline = SimpleNamespace(
        _plan_ticket=None,
        submit=Mock(side_effect=AssertionError("automatic admission is forbidden")),
    )
    plan = SimpleNamespace(prepared=prepared)

    def finish():
        step("finish")
        pipeline._plan_ticket = None
        prepared.admission_plan_discard = None

    def discard():
        step("discard")
        if discard_fails:
            raise RuntimeError("injected unretired discard")
        pipeline._plan_ticket = None
        prepared.admission_plan_discard = None

    plan.wait = lambda: step("wait_plan")
    plan.finish = finish
    plan.discard = discard
    submit_arguments = []

    def submit_plan(**kwargs):
        assert kwargs["prepared"] is prepared
        pipeline._plan_ticket = plan
        prepared.admission_plan_discard = plan.discard
        submit_arguments.append(kwargs)
        step("submit_plan")
        return plan

    def select_pipeline(worker_lru):
        assert worker_lru is lru
        step("select_pipeline")
        return pipeline if plan_enabled else None

    def mark_inputs_ready(layer_name):
        assert layer_name == layer
        step("mark")

    pipeline.submit_plan = submit_plan
    pipeline.mark_inputs_ready = mark_inputs_ready
    bg = SimpleNamespace(queued=False)

    def drain():
        step("drain")
        bg.queued = False

    bg.drain = drain
    bg.wait_event_on_current_stream = lambda: step("wait_copy_event")

    def prepare(**kwargs):
        step("prepare")
        return prepared

    def release(item):
        assert item is prepared
        assert prepared.admission_plan_discard is None
        assert pipeline._plan_ticket is None
        step("release")

    def abort(item):
        assert item is prepared
        assert prepared.admission_plan_discard is None
        assert not bg.queued
        step("abort")

    provider = SimpleNamespace(
        _peer_fetch=session if has_session else None,
        submit=prepare,
        wait_host=lambda item: step("wait_host"),
        wait_stream=lambda item: step("wait_stream"),
        release_after_current_stream=release,
        abort=abort,
        pending_remap_coordinator=lambda: SimpleNamespace(
            pinned_page_keys={pending_pin}
        ),
    )

    def admit(**kwargs):
        assert kwargs["prepared"] is prepared
        ticket = kwargs["admission_plan"]
        if ticket is None:
            step("sync_admit")
            return
        assert ticket is plan
        assert prepared.admission_plan_discard == ticket.discard
        ticket.wait()
        step("accept")
        if failure == "partial_accept":
            bg.queued = True
            step("enqueue_copy")
            step("partial_accept")
        ticket.finish()

    attention = SimpleNamespace(
        prefix=layer,
        compress_ratio=4,
        _remote_staging_provider=provider,
        _fused_session=session,
        _fused_split_prefused=lambda *args: prefused,
        _backend_publish_ok=lambda: False,
        _fused_scratch_slices_for=lambda *args: (tensor, tensor),
        _fused_split_fn=object(),
        _fused_split_graph=SimpleNamespace(
            run=lambda *args, **kwargs: step("attention")
        ),
        _local_head_graph=SimpleNamespace(
            run=lambda *args, **kwargs: step("local_attention") or tensor
        ),
        _local_head=object(),
        _remote_tail_graph=SimpleNamespace(
            run=lambda *args, **kwargs: step("attention")
        ),
        _remote_tail=object(),
        _remote_tail_scratch_for=lambda *args: (tensor, tensor, tensor),
        _admit_worker_pages_fast=admit,
    )
    swa_metadata = SimpleNamespace(
        unified_kv_request_ids=("req",),
        unified_kv_request_generations=(3,),
        seq_lens=torch.tensor([65]),
        token_to_req_indices=torch.tensor([0]),
        is_valid_token=torch.tensor([True]),
        decode_swa_lens=tensor,
        decode_swa_indices=tensor,
    )
    metadata = SimpleNamespace(
        req_id_per_token=torch.tensor([0]),
        unified_kv_worker_lru=lru,
        unified_kv_worker_row=object(),
        unified_kv_worker_patch=object(),
        unified_kv_group_idx=0,
        unified_kv_block_table_cpu=tensor,
        unified_kv_block_table_row_lens=torch.tensor([1]),
        unified_kv_row_index_map={"req": 0},
        unified_kv_mirror_requests={"req": object()},
    )
    monkeypatch.setattr(flashmla, "_MISS_TRACE_ENABLED", False)
    monkeypatch.setattr(flashmla, "_BT_PROBE_ENABLED", False)
    monkeypatch.setattr(flashmla, "EARLY_INPUTS_READY", True)
    monkeypatch.setattr(flashmla, "_REMOTE_TAIL_GRAPH_MODE", "1")
    monkeypatch.setattr(flashmla, "_local_out_buf", lambda *args: tensor)
    monkeypatch.setattr(
        flashmla, "_log_fused_split_default_path", lambda *args: step("fused_setup")
    )
    context = SimpleNamespace(additional_kwargs={})
    monkeypatch.setattr(flashmla, "get_forward_context", lambda: context)
    monkeypatch.setattr(
        flashmla,
        "get_unified_kv_config",
        lambda: SimpleNamespace(
            conserve_pool=True,
            worker_page_placement=True,
            worker_placement_fast_path=True,
        ),
    )
    monkeypatch.setattr(
        flashmla,
        "_pad_request_sequences",
        lambda *args: (("req",), (3,), (64,), (65,)),
    )
    monkeypatch.setattr(flashmla, "get_conserve_admission_pipeline", select_pipeline)
    monkeypatch.setattr(warm_pins, "warm_pin_keys", lambda **kwargs: {warm_pin})
    monkeypatch.setattr(writeback_worker, "get_bg_copy_worker", lambda: bg)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: step("synchronize"))

    def run():
        flashmla.DeepseekV4FlashMLAAttention._forward_decode_split(
            attention,
            q=tensor.unsqueeze(-1),
            swa_cache=tensor,
            kv_cache=tensor,
            persistent_kv_cache=tensor,
            swa_metadata=swa_metadata,
            attn_metadata=metadata,
            split_miss=SimpleNamespace(
                is_remote=tensor, page_ids=tensor, remote_pages=tensor
            ),
            num_decodes=1,
            num_decode_tokens=1,
            block_size=16,
            topk_indices=tensor,
            global_local=tensor,
            local_lens=tensor,
            tile_metadata=None,
            output=tensor,
        )

    return SimpleNamespace(
        run=run,
        order=order,
        prepared=prepared,
        plan=plan,
        pipeline=pipeline,
        bg=bg,
        tensor=tensor,
        submit_arguments=submit_arguments,
        metadata=metadata,
        pins={pending_pin, warm_pin},
        context=context,
        fault_key=flashmla.UKV_PEER_FETCH_FAULT_CTX_KEY,
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("prefused", [False, True])
def test_conserved_plan_forward_joins_before_same_layer_release(monkeypatch, prefused):
    case = _conserved_plan_forward_case(monkeypatch, prefused=prefused)
    case.run()
    expected = ["select_pipeline", "mark", "wait_copy_event", "prepare", "submit_plan"]
    expected.append("fused_setup")
    if not prefused:
        expected += ["local_attention", "wait_stream"]
    expected.append("attention")
    if prefused:
        expected += ["mark_ordered_in_graph", "arm_snapshot"]
    expected += ["consumed", "wait_host", "wait_plan", "accept", "finish", "release"]
    assert case.order == expected
    assert case.prepared.admission_plan_discard is None
    assert case.pipeline._plan_ticket is None
    case.pipeline.submit.assert_not_called()
    (kwargs,) = case.submit_arguments
    assert kwargs["page_ids"] is case.tensor
    assert kwargs["remote_pages"] is case.tensor
    assert kwargs["block_table_cpu"] is case.metadata.unified_kv_block_table_cpu
    assert kwargs["block_table_row_lens"] is (
        case.metadata.unified_kv_block_table_row_lens
    )
    assert kwargs["row_index_map"] is case.metadata.unified_kv_row_index_map
    assert kwargs["request_ids"] == ("req",)
    assert kwargs["request_generations"] == (3,)
    assert kwargs["prompt_lens"] == (16,)
    assert kwargs["access_steps"] == [65]
    assert kwargs["pending_remap_keys"] == case.pins
    assert "provider" not in kwargs and "persistent_kv_cache" not in kwargs


@pytest.mark.cpu_test
def test_conserved_plan_forward_probe_allows_no_gpu_table(monkeypatch, capsys):
    from vllm.models.deepseek_v4.nvidia import flashmla

    case = _conserved_plan_forward_case(monkeypatch)
    monkeypatch.setattr(flashmla, "_BT_PROBE_ENABLED", True)
    monkeypatch.setattr(flashmla, "_BT_PROBE_SEEN", set())
    monkeypatch.setattr(flashmla, "_BT_PROBE_PTRS", set())
    case.run()
    assert "gpu_ptr=0x0" in capsys.readouterr().out
    assert case.order[-1] == "release"


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "fallback", ["noncompact", "not-ready", "no-session", "disabled"]
)
def test_conserved_plan_forward_sync_fallback_never_automatically_submits(
    monkeypatch, fallback
):
    case = _conserved_plan_forward_case(
        monkeypatch,
        compact_slots=fallback != "noncompact",
        ready=fallback != "not-ready",
        has_session=fallback != "no-session",
        plan_enabled=fallback != "disabled",
    )
    case.run()
    assert case.order[-4:] == ["consumed", "wait_host", "sync_admit", "release"]
    assert ("select_pipeline" in case.order) == (fallback in ("noncompact", "disabled"))
    assert ("mark" in case.order) == (fallback == "noncompact")
    assert case.submit_arguments == []
    assert case.prepared.admission_plan_discard is None
    assert case.pipeline._plan_ticket is None
    case.pipeline.submit.assert_not_called()


@pytest.mark.cpu_test
@pytest.mark.parametrize("discard_fails", [False, True], ids=["retired", "unretired"])
@pytest.mark.parametrize(
    "failure",
    [
        "submit_plan",
        "fused_setup",
        "attention",
        "wait_host",
        "wait_stream",
        "wait_plan",
        "partial_accept",
    ],
)
def test_conserved_plan_forward_failure_retires_before_releasing(
    monkeypatch, failure, discard_fails
):
    case = _conserved_plan_forward_case(
        monkeypatch,
        prefused=failure != "wait_stream",
        failure=failure,
        discard_fails=discard_fails,
    )
    error = "unretired discard" if discard_fails else failure
    with pytest.raises(RuntimeError, match=f"injected {error}"):
        case.run()
    assert case.order.index("mark") < case.order.index("prepare")
    assert case.order.index("submit_plan") <= case.order.index(failure)
    assert case.order.index(failure) < case.order.index("discard")
    assert "release" not in case.order and "finish" not in case.order
    case.pipeline.submit.assert_not_called()
    if failure == "partial_accept":
        assert case.order.index("wait_plan") < case.order.index("accept")
        assert case.order.index("accept") < case.order.index("enqueue_copy")
    else:
        assert "accept" not in case.order
    if discard_fails:
        assert case.order[-1] == "discard"
        assert all(name not in case.order for name in ("drain", "synchronize", "abort"))
        assert case.pipeline._plan_ticket is case.plan
        assert case.prepared.admission_plan_discard == case.plan.discard
        assert case.plan.prepared is case.prepared
        assert case.prepared.staging_cache is case.tensor
        assert case.bg.queued == (failure == "partial_accept")
    else:
        assert case.order[-4:] == ["discard", "drain", "synchronize", "abort"]
        assert case.pipeline._plan_ticket is None
        assert case.prepared.admission_plan_discard is None
        assert not case.bg.queued


@pytest.mark.cpu_test
@pytest.mark.parametrize("discard_fails", [False, True], ids=["retired", "unretired"])
def test_conserved_plan_forward_peer_fault_retires_before_deferred_abort(
    monkeypatch, discard_fails
):
    case = _conserved_plan_forward_case(
        monkeypatch,
        failure="wait_host",
        discard_fails=discard_fails,
        peer_fault=True,
    )
    if discard_fails:
        with pytest.raises(RuntimeError, match="injected unretired discard"):
            case.run()
        assert case.order[-1] == "discard"
        assert all(name not in case.order for name in ("drain", "synchronize", "abort"))
        assert case.pipeline._plan_ticket is case.plan
        assert case.prepared.admission_plan_discard == case.plan.discard
        assert case.context.additional_kwargs == {}
    else:
        case.run()
        assert case.order[-4:] == ["discard", "drain", "synchronize", "abort"]
        assert case.pipeline._plan_ticket is None
        assert case.prepared.admission_plan_discard is None
        assert case.context.additional_kwargs == {case.fault_key: (7, 13)}
    assert case.order.index("consumed") < case.order.index("wait_host")
    assert all(name not in case.order for name in ("wait_plan", "accept", "release"))
    case.pipeline.submit.assert_not_called()
