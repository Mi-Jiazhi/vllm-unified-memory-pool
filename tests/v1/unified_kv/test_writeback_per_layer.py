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
