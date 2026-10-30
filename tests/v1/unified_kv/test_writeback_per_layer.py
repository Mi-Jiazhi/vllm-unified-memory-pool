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
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.unified_kv.peer_fetch import PeerFetchGeometry, PeerFetchSession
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


@pytest.mark.parametrize(
    ("tokens_per_page", "token_bytes"),
    [(16, 584), (64, 656)],
    ids=["deepseek_v4_page16", "deepseek_v32_page64"],
)
def test_scratch_token_width_follows_page_geometry(tokens_per_page, token_bytes):
    payload = tokens_per_page * token_bytes
    session = SimpleNamespace(
        _geometry=PeerFetchGeometry(
            storage_block_size=tokens_per_page,
            payload_bytes=payload,
            destination_slot_bytes=payload,
        )
    )
    assert PeerFetchSession.writeback_token_bytes.fget(session) == token_bytes


def test_scratch_token_width_rejects_partial_rows():
    session = SimpleNamespace(
        _geometry=PeerFetchGeometry(
            storage_block_size=64,
            payload_bytes=64 * 656 + 8,
            destination_slot_bytes=64 * 656 + 8,
        )
    )
    with pytest.raises(RuntimeError, match="whole number"):
        PeerFetchSession.writeback_token_bytes.fget(session)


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


def test_writeback_capacity_follows_extension_abi():
    from vllm.v1.unified_kv.peer_fetch import _fit_writeback_capacity

    assert _fit_writeback_capacity(300, 7200, 24, 512, {}) == (300, 7200)
    # An older 32-entry build keeps its pre-raise 32 / 768 defaults.
    assert _fit_writeback_capacity(300, 7200, 24, 32, {}) == (32, 768)
    scratch = {"UNIFIED_KV_WRITEBACK_SCRATCH_PAGES": "7200"}
    assert _fit_writeback_capacity(300, 7200, 24, 32, scratch) == (32, 7200)
    explicit = {"UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC": "300"}
    with pytest.raises(ValueError, match="descriptor capacity 32"):
        _fit_writeback_capacity(300, 7200, 24, 32, explicit)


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


@pytest.mark.cpu_test
def test_native_drain_waits_only_the_named_layer(monkeypatch):
    # The native ledger adapter used to drop layer_name and wait for every
    # tracked task, so a layer's barrier blocked on the newest layer's ACK
    # instead of its own previous step.
    from types import SimpleNamespace

    from vllm.v1.unified_kv import config, staging_provider, writeback_worker
    from vllm.v1.unified_kv.writeback_worker import NativeCopyWorker

    monkeypatch.setattr(
        config,
        "get_unified_kv_config",
        lambda: SimpleNamespace(writeback_drain_timeout_ms=0),
    )
    ledger = object()
    worker = object.__new__(NativeCopyWorker)
    worker._owner_thread = threading.get_ident()
    worker._failure = None
    worker._ledger = ledger
    first = SimpleNamespace(layer_name="layer.a", terminal_consumed=False)
    second = SimpleNamespace(layer_name="layer.b", terminal_consumed=False)
    worker._native_tasks = {1: first, 2: second}
    waits, retires = [], []
    monkeypatch.setattr(
        worker,
        "wait",
        lambda tasks=None, *, phase, timeout_s: waits.append((tasks, phase)),
    )
    monkeypatch.setattr(worker, "reap", lambda: retires.append(True))
    monkeypatch.setattr(writeback_worker, "get_bg_copy_worker", lambda: worker)

    provider = object.__new__(staging_provider.UnifiedKVStagingProvider)
    provider._pending_remap_coordinator = SimpleNamespace(
        _native_writeback_ledger=ledger,
        has_pending=True,
    )
    provider._peer_fetch = SimpleNamespace()

    provider.drain_pending_remaps(wait=True, layer_name="layer.a")
    # An idle layer waits for nothing even though layer.b is still in flight.
    provider.drain_pending_remaps(wait=True, layer_name="layer.idle")
    # No layer keeps the historical global barrier.
    provider.drain_pending_remaps(wait=True)
    assert waits == [
        ((first,), "terminal"),
        ((), "terminal"),
        (None, "terminal"),
    ]
    # Only the drain with no layer is a step boundary, so only it retires
    # records: a per-layer barrier has no reader for what retiring produces.
    assert retires == [True]


def _native_submit_case(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.v1.unified_kv import replacement
    from vllm.v1.unified_kv.writeback_worker import NativeCopyWorker

    monkeypatch.setattr(replacement, "_ARCHIVE_SOURCE_MIRRORS", {})
    worker = NativeCopyWorker()
    previous = SimpleNamespace(
        ticket=SimpleNamespace(incarnation=7, sequence=1),
        layer_name="layer.a",
        terminal_consumed=False,
    )
    unrelated = SimpleNamespace(
        ticket=SimpleNamespace(incarnation=7, sequence=2),
        layer_name="layer.unrelated",
        terminal_consumed=False,
    )
    worker._native_tasks = {1: previous, 2: unrelated}
    states = {
        1: {"armed": True, "cancelled": False, "inputs_retired": False},
        2: {"armed": False, "cancelled": False, "inputs_retired": False},
    }
    worker._ledger = SimpleNamespace(
        incarnation=7,
        task_state=Mock(side_effect=lambda ticket: states[ticket.sequence]),
        results=Mock(return_value=()),
        confirm_result=Mock(),
        # Retiring a record now reports what it freed instead of replaying
        # remaps, so the submit retry path goes through here.
        release_finished_bulk=Mock(return_value=([], "")),
    )
    worker._native = SimpleNamespace(wait_native=Mock())
    spec = SimpleNamespace(
        layer_name="layer.b",
        group_idx=0,
        request_ids=("req",),
        request_generations=(0,),
        row_indices=(0,),
        row_lens=(3,),
    )
    metadata = SimpleNamespace(
        unified_kv_mirror_requests={
            "req": SimpleNamespace(request_generation=0, block_ids=[[1, -1, 2]])
        },
        unified_kv_row_index_map={"req": 0},
        unified_kv_block_table_row_lens=torch.tensor([3], dtype=torch.int32),
        # A record keeps the live table so retirement can re-read the row.
        unified_kv_block_table_cpu=torch.tensor([[1, -1, 2]], dtype=torch.int32),
    )
    pending = SimpleNamespace(
        status="predecessor_pending",
        predecessor=SimpleNamespace(incarnation=7, sequence=1),
        wait_phase="host_enqueued",
    )
    accepted = SimpleNamespace(
        status="accepted",
        ticket=SimpleNamespace(incarnation=7, sequence=3),
    )
    # A finite response list fails immediately if submission unexpectedly spins.
    submit = Mock(side_effect=[pending, accepted])
    return SimpleNamespace(
        worker=worker,
        previous=previous,
        unrelated=unrelated,
        states=states,
        pending=pending,
        accepted=accepted,
        submit=submit,
        run=lambda: worker._submit_ledger(spec, metadata, submit, timeout_s=30.0),
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("phase", ["host_enqueued", "inputs_retired"])
def test_native_submit_waits_only_for_reported_predecessor(monkeypatch, phase):
    case = _native_submit_case(monkeypatch)
    case.pending.wait_phase = phase
    task = case.run()
    assert task.ticket is case.accepted.ticket
    assert case.worker._native_tasks[3] is task
    assert case.worker._submission_owner is None
    assert case.submit.call_count == 2
    case.worker._native.wait_native.assert_called_once()
    args, kwargs = case.worker._native.wait_native.call_args
    assert args == (case.previous.ticket,)
    assert kwargs["phase"] == phase
    assert 0 < kwargs["timeout_s"] <= 30.0
    # The unrelated unarmed task must neither be queried nor joined.
    assert all(
        call.args == (case.previous.ticket,)
        for call in case.worker._ledger.task_state.call_args_list
    )
    assert case.worker._native_tasks[2] is case.unrelated
    assert not case.unrelated.terminal_consumed


@pytest.mark.cpu_test
@pytest.mark.parametrize("phase", ["host_enqueued", "inputs_retired"])
def test_native_submit_rejects_unarmed_predecessor(monkeypatch, phase):
    case = _native_submit_case(monkeypatch)
    case.pending.wait_phase = phase
    case.states[1]["armed"] = False
    with pytest.raises(RuntimeError, match="predecessor still needs arm"):
        case.run()
    case.submit.assert_called_once()
    case.worker._native.wait_native.assert_not_called()
    assert case.worker._submission_owner is None
    assert not case.worker._closing


@pytest.mark.cpu_test
@pytest.mark.parametrize("phase", ["host_enqueued", "inputs_retired"])
def test_native_submit_cancelled_predecessor_waits_for_input_retirement(
    monkeypatch, phase
):
    case = _native_submit_case(monkeypatch)
    case.pending.wait_phase = phase
    case.states[1].update(armed=False, cancelled=True)

    def retire(ticket, *, phase, timeout_s):
        assert ticket is case.previous.ticket
        assert phase == "inputs_retired"
        case.states[1]["inputs_retired"] = True

    case.worker._native.wait_native.side_effect = retire
    task = case.run()
    assert task.ticket is case.accepted.ticket
    assert case.states[1]["inputs_retired"]
    case.worker._native.wait_native.assert_called_once()
    assert case.submit.call_count == 2


@pytest.mark.cpu_test
@pytest.mark.parametrize("phase", ["host_enqueued", "inputs_retired"])
def test_native_submit_retries_after_reaping_predecessor(monkeypatch, phase):
    case = _native_submit_case(monkeypatch)
    case.pending.wait_phase = phase
    # Retiring neither replays remaps nor refreshes rows, so the rejection path
    # just frees the predecessor and the retry then succeeds.
    case.worker._ledger.release_finished_bulk.side_effect = [
        ([case.previous.ticket.sequence], "")
    ]
    task = case.run()
    assert task.ticket is case.accepted.ticket
    assert case.previous.terminal_consumed
    assert 1 not in case.worker._native_tasks
    assert case.worker._native_tasks[2] is case.unrelated
    # The retry path is the only retirement inside a layer, and it reports
    # freed records rather than confirming per-remap cursors.
    case.worker._ledger.release_finished_bulk.assert_called_once_with()
    case.worker._ledger.confirm_result.assert_not_called()
    case.worker._ledger.results.assert_not_called()
    case.worker._ledger.task_state.assert_not_called()
    case.worker._native.wait_native.assert_not_called()
    assert case.submit.call_count == 2


@pytest.mark.cpu_test
@pytest.mark.parametrize("identity_field", ["sequence", "incarnation"])
def test_native_submit_rejects_unknown_predecessor(monkeypatch, identity_field):
    case = _native_submit_case(monkeypatch)
    setattr(case.pending.predecessor, identity_field, 99)
    with pytest.raises(RuntimeError, match="predecessor has no tracked owner"):
        case.run()
    case.submit.assert_called_once()
    case.worker._ledger.task_state.assert_not_called()
    case.worker._native.wait_native.assert_not_called()
    assert case.worker._submission_owner is None
    assert not case.worker._closing


def _native_release_case(monkeypatch, *, replay=False, released=(1,), error=""):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.v1.unified_kv import replacement, writeback_worker
    from vllm.v1.unified_kv.writeback_worker import NativeCopyWorker

    monkeypatch.setattr(replacement, "_ARCHIVE_SOURCE_MIRRORS", {})
    monkeypatch.setattr(writeback_worker, "_MIRROR_REPLAY", replay)
    worker = NativeCopyWorker()
    worker._native = SimpleNamespace()
    row = [1, 2, 3]
    # The executor already moved page 0's block to page 1 in the live table.
    table = torch.tensor([[-1, 1, 3]], dtype=torch.int32)
    request = SimpleNamespace(block_ids=[row])
    task = SimpleNamespace(
        ticket=SimpleNamespace(incarnation=7, sequence=1),
        terminal_consumed=False,
        group_idx=0,
        requests={"req": request},
        row_map={"req": 0},
        table_cpu=table,
        rows={"req": row},
        row_spans={"req": (0, 3)},
    )
    other = SimpleNamespace(
        ticket=SimpleNamespace(incarnation=7, sequence=2),
        terminal_consumed=False,
    )
    worker._native_tasks = {1: task, 2: other}
    worker._ledger = SimpleNamespace(
        incarnation=7,
        release_finished_bulk=Mock(return_value=(list(released), error)),
    )
    return SimpleNamespace(worker=worker, task=task, other=other, row=row)


@pytest.mark.cpu_test
@pytest.mark.parametrize("replay", [False, True])
def test_native_release_refreshes_rows_only_under_mirror_replay(monkeypatch, replay):
    case = _native_release_case(monkeypatch, replay=replay)
    case.worker.release_finished()
    assert case.task.terminal_consumed
    assert case.worker._native_tasks == {2: case.other}
    assert not case.other.terminal_consumed
    # Without replay the list keeps trailing the table: nothing reads it until
    # the request leaves the batch, and that departure snapshots the table.
    assert case.row == ([-1, 1, 3] if replay else [1, 2, 3])


@pytest.mark.cpu_test
def test_native_release_raises_failure_after_releasing_finished(monkeypatch):
    case = _native_release_case(monkeypatch, error="executor fault")
    with pytest.raises(RuntimeError, match="executor fault"):
        case.worker.release_finished()
    assert case.task.terminal_consumed
    assert case.worker._native_tasks == {2: case.other}
    assert case.worker._failure is not None


@pytest.mark.cpu_test
@pytest.mark.parametrize("stale", ["sequence", "incarnation"])
def test_native_release_rejects_untracked_record(monkeypatch, stale):
    case = _native_release_case(
        monkeypatch,
        released=(3,) if stale == "sequence" else (1,),
    )
    if stale == "incarnation":
        case.task.ticket.incarnation = 6
    with pytest.raises(RuntimeError, match="release has no tracked owner"):
        case.worker.release_finished()
    assert not case.task.terminal_consumed
    assert case.worker._failure is not None


@pytest.mark.cpu_test
@pytest.mark.parametrize("phase", ["", "gpu_retired", "terminal"])
def test_native_submit_rejects_invalid_predecessor_phase(monkeypatch, phase):
    case = _native_submit_case(monkeypatch)
    case.pending.wait_phase = phase
    with pytest.raises(RuntimeError, match="invalid .* predecessor phase"):
        case.run()
    case.submit.assert_called_once()
    case.worker._ledger.task_state.assert_not_called()
    case.worker._native.wait_native.assert_not_called()
    assert case.worker._submission_owner is None
    assert not case.worker._closing


def _provider_writeback_case(monkeypatch, device="cpu"):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.v1.unified_kv import (
        config,
        replacement,
        staging_provider,
        writeback_worker,
    )

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for device-byte coverage")
    monkeypatch.setattr(replacement, "_ARCHIVE_SOURCE_MIRRORS", {})
    monkeypatch.delenv("UNIFIED_KV_WB_TRACE", raising=False)
    monkeypatch.setattr(
        config,
        "get_unified_kv_config",
        lambda: SimpleNamespace(writeback_drain_timeout_ms=0),
    )
    join = Mock()
    monkeypatch.setattr(
        writeback_worker,
        "get_bg_copy_worker",
        lambda: SimpleNamespace(drain=join),
    )
    scratch_backing = torch.full((6, 2, 6), 239, dtype=torch.uint8, device=device)
    scratch = ReplacementScratchArena(
        num_slots=4,
        storage_block_size=2,
        payload_width=4,
        buffer=scratch_backing[1:-1, :, 1:-1],
    )
    coordinator = PendingRemapCoordinator(scratch)
    expected_scratch = scratch_backing.clone()
    persistent = {}
    staging = {}
    expected_persistent = {}
    staging_before = {}
    pattern = torch.arange(24, dtype=torch.uint8, device=device).view(3, 2, 4)
    for index, layer in enumerate(("layer.a", "layer.b")):
        persistent[layer] = torch.full((5, 2, 6), 233, dtype=torch.uint8, device=device)
        staging[layer] = torch.full_like(persistent[layer], 237)
        persistent[layer][1:-1, :, 1:-1].copy_(pattern + 17 + 41 * index)
        staging[layer][1:-1, :, 1:-1].copy_(pattern + 121 + 41 * index)
        expected_persistent[layer] = persistent[layer].clone()
        staging_before[layer] = staging[layer].clone()
    victims = {}
    received = {}
    committed = []
    descriptors = {}

    class Session(_FakeSession):
        def __init__(self):
            super().__init__(slots=2)
            self.polls = []

        def poll_writeback_completions(self):
            statuses = self.polls.pop(0) if self.polls else ()
            for slot, seq, fault, _ in statuses:
                # Model P reading scratch before acknowledgement; this is not IPC.
                if not fault:
                    for item in descriptors.get((slot, seq), ()):
                        assert item in coordinator.pending
                        received[item.key] = scratch.buffer[item.scratch_slot].clone()
                        torch.testing.assert_close(
                            received[item.key], victims[item.key]
                        )
                if self.inflight.get(slot) == seq:
                    self.retire(slot)
            if device == "cuda":
                torch.accelerator.synchronize()
            return statuses

        def read_writeback_descriptors(self):
            return ()

        def read_control(self):
            return {}

    session = Session()
    provider = object.__new__(staging_provider.UnifiedKVStagingProvider)
    provider._pending_remap_coordinator = coordinator
    provider._peer_fetch = session
    provider._pending_descriptor_keys = {}

    def reserve(key, source_slot, seq):
        layer = key.layer_name
        target = key.target_block_id
        victims[key] = persistent[layer][target + 1, :, 1:-1].clone()

        def commit(item):
            torch.testing.assert_close(received[item.key], victims[item.key])
            committed.append(item.key)

        item = coordinator.reserve_and_overwrite(
            key,
            source_cache=staging[layer][1:-1, :, 1:-1],
            source_slot=source_slot,
            persistent_cache=persistent[layer][1:-1, :, 1:-1],
            required_fetch_seq=13,
            writeback_seq=seq,
            on_commit=commit,
        )
        assert item is not None
        expected_scratch[item.scratch_slot + 1, :, 1:-1] = victims[key]
        expected_persistent[layer][target + 1, :, 1:-1] = staging[layer][
            source_slot + 1, :, 1:-1
        ]
        return item

    def register(identity, items):
        descriptors[identity] = items
        provider.register_pending_descriptor(
            *identity, tuple(item.key for item in items)
        )

    def assert_bytes():
        torch.testing.assert_close(scratch_backing, expected_scratch)
        for layer in persistent:
            torch.testing.assert_close(persistent[layer], expected_persistent[layer])
            torch.testing.assert_close(staging[layer], staging_before[layer])

    descriptor_a = session.reserve_writeback_descriptor(0)
    descriptor_b = session.reserve_writeback_descriptor(1)
    first = reserve(_key("layer.a"), 0, descriptor_a[1])
    other = reserve(_key("layer.b"), 0, descriptor_b[1])
    second = reserve(
        _key("layer.a")._replace(
            incoming_page_id=3, victim_page_id=4, target_block_id=1
        ),
        1,
        descriptor_a[1],
    )
    assert [item.scratch_slot for item in (first, other, second)] == [0, 1, 2]
    # Release A in reverse slot order to exercise smallest-slot reuse.
    register(descriptor_a, (second, first))
    register(descriptor_b, (other,))
    assert_bytes()
    return SimpleNamespace(
        provider=provider,
        coordinator=coordinator,
        scratch=scratch,
        session=session,
        join=join,
        descriptor_a=descriptor_a,
        descriptor_b=descriptor_b,
        items=(first, other, second),
        reserve=reserve,
        register=register,
        assert_bytes=assert_bytes,
        received=received,
        committed=committed,
    )


@pytest.mark.parametrize(
    "device", [pytest.param("cpu", marks=pytest.mark.cpu_test), "cuda"]
)
def test_provider_drain_releases_only_acknowledged_descriptor_bytes(
    monkeypatch, device
):
    case = _provider_writeback_case(monkeypatch, device)
    coordinator, scratch = case.coordinator, case.scratch
    first, other, second = case.items
    pins = coordinator.pinned_page_keys
    assert len(pins) == 6
    assert scratch.free_slots == 1

    case.provider.drain_pending_remaps()
    case.join.assert_not_called()
    # Joining host work for an idle layer cannot acknowledge P's writebacks.
    case.provider.drain_pending_remaps(wait=True, layer_name="layer.idle")
    case.join.assert_called_once_with()
    assert coordinator.pending == case.items
    assert coordinator.pinned_page_keys == pins
    assert scratch.free_slots == 1
    assert coordinator.bounded_wait_count == 0
    assert case.received == {} and case.committed == []
    case.assert_bytes()

    case.session.polls.extend([(), ((*case.descriptor_a, 0, 0),)])
    case.provider.drain_pending_remaps(wait=True, layer_name="layer.a")
    assert coordinator.bounded_wait_count == 1
    assert coordinator.pending == (other,)
    assert coordinator.pinned_page_keys == frozenset(
        (*other.key[:4], page)
        for page in (other.key.incoming_page_id, other.key.victim_page_id)
    )
    assert coordinator.descriptor_snapshot() == {case.descriptor_b: 1}
    assert case.session.inflight == {case.descriptor_b[0]: case.descriptor_b[1]}
    assert case.committed == [second.key, first.key]
    assert coordinator.committed_writebacks == 2
    assert set(case.received) == {first.key, second.key}
    assert scratch.free_slots == 3
    assert [backup.scratch_slot for backup in scratch.active_backups] == [1]
    case.assert_bytes()

    # Reuse a freed slot while B still owns its only victim copy.
    descriptor_new = case.session.reserve_writeback_descriptor(0)
    new_key = first.key._replace(incoming_page_id=5, victim_page_id=6)
    new = case.reserve(new_key, 2, descriptor_new[1])
    case.register(descriptor_new, (new,))
    assert new.scratch_slot == min(first.scratch_slot, second.scratch_slot) == 0
    assert coordinator.pending == (other, new)
    assert len(coordinator.pinned_page_keys) == 4
    assert scratch.free_slots == 2
    case.assert_bytes()
    case.session.polls.append(((*descriptor_new, 0, 0),))
    case.provider.drain_pending_remaps(wait=True, layer_name="layer.a")
    assert coordinator.pending == (other,)
    assert coordinator.bounded_wait_count == 1
    assert coordinator.descriptor_snapshot() == {case.descriptor_b: 1}
    assert scratch.free_slots == 3
    assert other.key not in case.received
    case.assert_bytes()

    case.session.polls.append(((*case.descriptor_b, 0, 0),))
    case.provider.drain_pending_remaps(wait=True, layer_name="layer.b")
    assert case.committed == [second.key, first.key, new.key, other.key]
    assert coordinator.committed_writebacks == 4
    assert not coordinator.pending and not coordinator.pinned_page_keys
    assert coordinator.descriptor_snapshot() == {}
    assert scratch.free_slots == 4 and not scratch.active_backups
    assert case.session.inflight == {}
    case.assert_bytes()


@pytest.mark.cpu_test
def test_provider_drain_fault_does_not_retire_success_prefix(monkeypatch):
    from unittest.mock import Mock

    from vllm.v1.unified_kv.peer_fetch import PeerFetchFault

    case = _provider_writeback_case(monkeypatch)
    coordinator = case.coordinator
    pins = coordinator.pinned_page_keys
    backups = case.scratch.active_backups
    phases = tuple(item.phase for item in case.items)
    complete_many = Mock(wraps=coordinator.complete_many)
    monkeypatch.setattr(coordinator, "complete_many", complete_many)
    case.session.polls.append(((*case.descriptor_a, 0, 0), (*case.descriptor_b, 7, 23)))
    with pytest.raises(PeerFetchFault) as error:
        case.provider.drain_pending_remaps(wait=True, layer_name="layer.a")
    assert (error.value.fault_code, error.value.fault_detail) == (7, 23)
    case.join.assert_called_once_with()
    # A copied its victims, but the provider poll never returned a ready list.
    assert set(case.received) == {case.items[0].key, case.items[2].key}
    complete_many.assert_not_called()
    assert case.committed == [] and coordinator.committed_writebacks == 0
    assert coordinator.pending == case.items
    assert tuple(item.phase for item in case.items) == phases
    assert coordinator.pinned_page_keys == pins
    assert case.scratch.active_backups == backups
    assert case.scratch.free_slots == 1
    case.assert_bytes()


@pytest.mark.cpu_test
@pytest.mark.parametrize("sequence_delta", [-1, 1])
def test_provider_drain_wrong_sequence_retains_current_descriptor(
    monkeypatch, sequence_delta
):
    from vllm.v1.unified_kv.peer_fetch import PeerFetchSession

    case = _provider_writeback_case(monkeypatch)
    coordinator = case.coordinator
    pins = coordinator.pinned_page_keys
    descriptors = coordinator.descriptor_snapshot()
    backups = case.scratch.active_backups
    slot, seq = case.descriptor_a
    session = object.__new__(PeerFetchSession)
    session._closed = True
    session._writeback_enabled = True
    session._writeback_inflight = {slot: seq}
    monkeypatch.setattr(
        session,
        "read_writeback_descriptors_selected",
        lambda slots: {slot: (0, seq, seq + sequence_delta, 0, 0, 13, 0)},
    )
    case.provider._peer_fetch = session
    case.provider.drain_pending_remaps()
    assert coordinator.pending == case.items
    assert coordinator.pinned_page_keys == pins
    assert coordinator.descriptor_snapshot() == descriptors
    assert case.scratch.active_backups == backups
    assert case.scratch.free_slots == 1
    # The session accepts a future seq, but the provider cannot match its keys.
    # Only a stale seq remains inflight; neither may release current scratch.
    assert session._writeback_inflight == ({slot: seq} if sequence_delta < 0 else {})
    assert case.received == {} and case.committed == []
    assert coordinator.committed_writebacks == 0
    case.assert_bytes()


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
    event = SimpleNamespace(record=lambda current: order.append(("consumed", current)))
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
@pytest.mark.parametrize("publish_mode", ["inline", "queued", "mirror-error"])
def test_conserved_admission_copies_partition_bytes_before_commit(
    monkeypatch, compact_slots, staging_slot_base, device, publish_mode
):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.models.deepseek_v4.nvidia import flashmla
    from vllm.v1.unified_kv import replacement, worker_placement, writeback_worker
    from vllm.v1.unified_kv.archive import ArchiveSourceMirror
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
    mirrors = {}
    for request, row in rows.items():
        mirror = ArchiveSourceMirror(
            request_generation=generations[request],
            handoff_epoch=1,
            producer_pages_by_layer={
                layer_name: tuple(100 + page for page in range(len(row)))
            },
            conserve_pool=True,
        )
        mirror.mark_decode_owned(
            layer_name,
            tuple(page for page, block in enumerate(row) if block >= 0),
            request_generation=generations[request],
            handoff_epoch=1,
        )
        mirror.complete_swap = Mock(wraps=mirror.complete_swap)
        mirrors[request] = mirror
    monkeypatch.setattr(replacement, "_ARCHIVE_SOURCE_MIRRORS", mirrors)
    sources_before = {request: mirror.snapshot() for request, mirror in mirrors.items()}
    if publish_mode == "mirror-error":
        mirrors[request_ids[0]].complete_swap.side_effect = RuntimeError(
            "injected mirror publish failure"
        )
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
            expected_sources = {
                request: list(source[layer_name])
                for request, source in sources_before.items()
            }
            for item in coordinator.pending:
                key = item.key
                row = expected_sources[key.request_id]
                row[key.victim_page_id] = row[key.incoming_page_id]
                row[key.incoming_page_id] = -1
            for request, mirror in mirrors.items():
                assert mirror.valid
                assert mirror.snapshot()[layer_name] == tuple(expected_sources[request])
            assert scratch.free_slots == 1
            assert len(coordinator.pinned_page_keys) == 6
            assert coordinator.committed_writebacks == 0
            assert len(patched) == 3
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
    jobs = []
    background = (
        SimpleNamespace(submit=jobs.append) if publish_mode == "queued" else None
    )
    monkeypatch.setattr(writeback_worker, "get_bg_copy_worker", lambda: background)
    monkeypatch.setattr(
        flashmla, "get_unified_kv_config", lambda: SimpleNamespace(conserve_pool=True)
    )
    monkeypatch.delenv("UNIFIED_KV_WB_TRACE", raising=False)
    error = (
        pytest.raises(RuntimeError, match="injected mirror publish failure")
        if publish_mode == "mirror-error"
        else nullcontext()
    )
    with error:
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
    if publish_mode == "queued":
        assert len(jobs) == 1 and not published
        assert rows == rows_before
        assert {
            request: mirror.snapshot() for request, mirror in mirrors.items()
        } == sources_before
        assert scratch.free_slots == 1
        jobs[0]()
    if publish_mode == "mirror-error":
        assert not published
        assert len(patched) == 3
        assert coordinator.has_pending
        assert len(coordinator.pinned_page_keys) == 6
        assert scratch.free_slots == 1
        assert coordinator.committed_writebacks == 0
        with pytest.raises(RuntimeError, match="bounded wait"):
            coordinator.drain(poll=lambda: (), wait=lambda: None, timeout_s=0)
        assert scratch.free_slots == 1
        return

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
    # The D-side flip is applied at publish time; the producer completion
    # only confirms and releases the scratch slot.
    assert coordinator.committed_writebacks == 0
    assert len(patched) == 3
    assert rows == {
        request_ids[0]: [-1, -1, 1, 2, 3],
        request_ids[1]: [-1, 4, 5],
    }
    expected_table = block_table_before.clone()
    for request, row in rows.items():
        expected_table[row_indices[request], : len(row)] = torch.tensor(row)
    torch.testing.assert_close(block_table, expected_table)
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
        assert state.version == len(
            [item for item in items if item.key.request_id == request]
        )
        assert state.logical_to_block == {
            page: block for page, block in enumerate(rows[request]) if block >= 0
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

    # The copies and the D-side flips both happened at publish time; the
    # producer completion only confirms and releases the scratch slot.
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
    assert sum(mirror.complete_swap.call_count for mirror in mirrors.values()) == 3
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
    archive_swaps = []
    publish_archive_swaps = flashmla.publish_archive_swaps

    def record_archive_swaps(keys, sequence):
        archive_swaps.extend(keys)
        publish_archive_swaps(keys, sequence)

    monkeypatch.setattr(flashmla, "publish_archive_swaps", record_archive_swaps)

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
    flipped = {request: row.copy() for request, row in rows_before.items()}
    for request, incoming, victim, target in expected:
        flipped[request][victim] = -1
        flipped[request][incoming] = target
    # The D-side flip is applied inside the admission call's pending_flush;
    # completion only confirms and releases.
    assert rows == flipped
    assert [
        (
            remap.request_id,
            remap.logical_page_id,
            remap.victim_logical_page_id,
            remap.target_block_id,
        )
        for remap in patches
    ] == expected
    assert coordinator.committed_writebacks == 0
    assert len(published) == bool(accepted_count)
    items = coordinator.pending
    assert len(items) == accepted_count
    assert archive_swaps == [item.key for item in items]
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
    for request in plan_calls:
        state = lru.state(
            request_id=request, request_generation=0, layer_name=layer, group_idx=0
        )
        if state is not None:
            # The D-side flip and its LRU commit happen at publish time.
            assert state.version == sum(item[0] == request for item in expected)
            assert state.logical_to_block == {
                page: block for page, block in enumerate(flipped[request]) if block >= 0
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
    retired_partitions = []

    def retire_staging_partition(partition):
        # S5: a deferred writeback keeps reading its staging partition, so the
        # fetch about to claim that partition is where it must retire and
        # release. The fake provider exposes no arena, hence partition 0.
        retired_partitions.append(partition)
        step("retire_partition")

    pipeline.retire_staging_partition = retire_staging_partition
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
        unified_kv_prompt_lens=(64,),
        unified_kv_seq_lens_cpu=(65,),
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
        retired_partitions=retired_partitions,
        pins={pending_pin, warm_pin},
        context=context,
        fault_key=flashmla.UKV_PEER_FETCH_FAULT_CTX_KEY,
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("prefused", [False, True])
def test_conserved_plan_forward_joins_before_same_layer_release(monkeypatch, prefused):
    case = _conserved_plan_forward_case(monkeypatch, prefused=prefused)
    case.run()
    # No "wait_copy_event": the partition-scoped retirement above is already
    # this fetch's wait and release, and the copy worker's global barrier
    # would additionally block on writebacks reading other partitions.
    expected = ["select_pipeline", "mark", "retire_partition", "prepare", "submit_plan"]
    expected.append("fused_setup")
    if not prefused:
        expected += ["local_attention", "wait_stream"]
    expected.append("attention")
    if prefused:
        expected += ["mark_ordered_in_graph", "arm_snapshot"]
    expected += ["consumed", "wait_host", "wait_plan", "accept", "finish", "release"]
    assert case.order == expected
    assert "wait_copy_event" not in case.order
    # The retirement must precede the fetch that claims the partition.
    assert case.retired_partitions == [0]
    assert case.order.index("retire_partition") < case.order.index("prepare")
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
    assert tuple(kwargs["access_steps"]) == (65,)
    assert kwargs["pending_remap_keys"] == case.pins
    assert "provider" not in kwargs and "persistent_kv_cache" not in kwargs


@pytest.mark.cpu_test
def test_conserved_plan_forward_keeps_copy_barrier_without_plan_pipeline(monkeypatch):
    # Without a plan pipeline nothing retires the partition this fetch is
    # about to claim, so the copy worker's own barrier is the only thing
    # standing between a deferred overwrite and the fetch. It must stay, and
    # it must still land before the fetch.
    case = _conserved_plan_forward_case(monkeypatch, plan_enabled=False)
    case.run()
    assert "wait_copy_event" in case.order
    assert case.retired_partitions == []
    assert case.order.index("wait_copy_event") < case.order.index("prepare")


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


def _native_replay_case(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.v1.unified_kv import replacement
    from vllm.v1.unified_kv.writeback_worker import NativeCopyWorker

    monkeypatch.setattr(replacement, "_ARCHIVE_SOURCE_MIRRORS", {})
    monkeypatch.delenv("UNIFIED_KV_WB_TRACE", raising=False)
    coordinator = _coordinator()
    key = _key("layer.native")
    item = coordinator.reserve(key, required_fetch_seq=3, writeback_seq=7)
    cache = torch.zeros(3, 2, 4, dtype=torch.uint8)
    coordinator.bind_native_source(
        key, source_cache=cache, source_slot=0, persistent_cache=cache
    )
    remap = SimpleNamespace(
        request_id=key.request_id,
        request_generation=key.request_generation,
        group_idx=0,
        victim_logical_page_id=2,
        logical_page_id=1,
        target_block_id=0,
    )
    request = SimpleNamespace(request_generation=0, block_ids=[[4, -1, 0]])
    worker = NativeCopyWorker()
    native = Mock()
    native.completed.side_effect = [[1], []]
    worker._native = native
    worker._batches[1] = (
        coordinator,
        (key,),
        (remap,),
        {key.request_id: request},
        {key.request_id: 0},
        (0,),
        7,
        2,
        ((101, 0, 2, 1, item.scratch_slot),),
    )
    return worker, native, coordinator, key, request


@pytest.mark.cpu_test
def test_native_ack_replays_publication_before_scratch_release(monkeypatch):
    from vllm.v1.unified_kv.replacement import ReplacementPhase

    worker, native, coordinator, key, request = _native_replay_case(monkeypatch)
    pointer = coordinator.scratch.buffer.data_ptr()
    free = coordinator.scratch.free_slots
    assert coordinator._transactions[key].phase == ReplacementPhase.PREPARED
    worker.reap_completions(coordinator, ((2, 7, 0, 0),))
    native.drain.assert_called_once_with(1)
    assert request.block_ids == [[4, 0, -1]]
    assert coordinator._transactions[key].phase == ReplacementPhase.COPIED
    assert coordinator.scratch.free_slots == free
    coordinator.complete(key)
    assert coordinator.scratch.free_slots == free + 1
    assert coordinator.scratch.buffer.data_ptr() == pointer
    worker.reap()
    assert not worker._batches


@pytest.mark.cpu_test
@pytest.mark.parametrize("change", ["generation", "row"])
def test_native_replay_rejects_reassigned_request(monkeypatch, change):
    worker, _, coordinator, key, request = _native_replay_case(monkeypatch)
    if change == "generation":
        request.request_generation = 1
    else:
        worker._batches[1][4][key.request_id] = 1
    with pytest.raises(RuntimeError, match="outlived"):
        worker.reap()
    assert request.block_ids == [[4, -1, 0]]
    assert coordinator.has_pending
    assert coordinator.scratch.free_slots == 7
    with pytest.raises(RuntimeError, match="replay failed"):
        worker.reap()


@pytest.mark.cpu_test
def test_native_wrong_ack_does_not_join_unrelated_ticket(monkeypatch):
    worker, native, coordinator, _, _ = _native_replay_case(monkeypatch)
    native.completed.side_effect = [[], []]
    worker.reap_completions(coordinator, ((2, 6, 0, 0),))
    native.drain.assert_not_called()
    assert coordinator.has_pending
    assert coordinator.scratch.free_slots == 7


def test_conserved_forward_submits_native_writeback_and_replays(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.models.deepseek_v4.nvidia import flashmla
    from vllm.v1.unified_kv import replacement, writeback_worker
    from vllm.v1.unified_kv.worker_lru import cpp_worker_lru_module

    cpp = cpp_worker_lru_module()
    if (
        not torch.cuda.is_available()
        or cpp is None
        or not hasattr(cpp, "WritebackWorker")
    ):
        pytest.skip("native WritebackWorker and CUDA are required")
    peer = pytest.importorskip("unified_kv_peer_fetch")
    monkeypatch.setattr(replacement, "_ARCHIVE_SOURCE_MIRRORS", {})
    monkeypatch.delenv("UNIFIED_KV_WB_TRACE", raising=False)
    monkeypatch.setattr(
        flashmla, "get_unified_kv_config", lambda: SimpleNamespace(conserve_pool=True)
    )
    layer = "layer.native"
    lru = cpp.WorkerLru(protected_sink_pages=0)
    lru.sync_row("req", 0, layer, 0, [1, -1, 2], 6, 2, 1)
    remaps, fallback = lru.plan("req", 0, layer, 0, [1], [1], 2, [])
    assert len(remaps) == 1 and not fallback
    remaps[0].compact_slot = 0
    device = torch.device("cuda", torch.accelerator.current_device_index())
    persistent = torch.arange(24, dtype=torch.uint8, device=device).view(3, 2, 4)
    source = torch.full_like(persistent, 99)
    old_victim = persistent[1].clone()
    scratch = ReplacementScratchArena(
        num_slots=2, storage_block_size=2, payload_width=4, device=device
    )
    coordinator = PendingRemapCoordinator(scratch)
    descriptor = torch.zeros(
        peer.writeback_descriptor_bytes(), dtype=torch.uint8, device=device
    )
    worker = writeback_worker.NativeCopyWorker()
    worker.initialize(lru, device.index)
    worker._native.pause_for_test(True)
    monkeypatch.setattr(writeback_worker, "get_bg_copy_worker", lambda: worker)
    session = SimpleNamespace(
        writeback_entries_per_desc=32,
        layer_index=lambda name: 0,
        reserve_writeback_descriptor=lambda layer_index: (0, 1),
        native_writeback_parameters=lambda slot, seq: {
            "descriptor_ptr": descriptor.data_ptr(),
            "descriptor_slots": 1,
            "descriptor_slot": slot,
            "writeback_seq": seq,
        },
    )
    provider = SimpleNamespace(
        _peer_fetch=session,
        pending_remap_coordinator=lambda: coordinator,
        peer_fetch_request_id=lambda request: 101,
        register_pending_descriptor=coordinator.register_descriptor,
    )
    request = SimpleNamespace(request_generation=0, block_ids=[[1, -1, 2]])
    cpu_table = torch.tensor([[1, -1, 2]], dtype=torch.int32)
    gpu_table = cpu_table.to(device)
    metadata = SimpleNamespace(
        unified_kv_mirror_requests={"req": request},
        unified_kv_row_index_map={"req": 0},
        unified_kv_block_table_cpu=cpu_table,
        unified_kv_block_table_gpu=gpu_table,
        unified_kv_block_table_row_lens=torch.tensor([3], dtype=torch.int32),
    )
    plan = SimpleNamespace(
        validate_remap=Mock(),
        validate_results=Mock(),
        finish=Mock(),
        wait=lambda: [SimpleNamespace(remaps=remaps, access_step=2)],
    )
    try:
        flashmla.DeepseekV4FlashMLAAttention._admit_worker_pages_fast(
            SimpleNamespace(prefix=layer, _remote_staging_provider=provider),
            prepared=SimpleNamespace(
                compact_slots=True,
                staging_cache=source,
                staging_slot_base=1,
                fetch_seq=3,
            ),
            persistent_kv_cache=persistent,
            swa_metadata=None,
            attn_metadata=metadata,
            split_miss=None,
            num_decodes=1,
            block_size=2,
            token_to_req=None,
            is_valid=None,
            worker_lru=lru,
            worker_row=None,
            worker_patch=Mock(side_effect=AssertionError("Python patch callback used")),
            worker_group_idx=0,
            admission_plan=plan,
        )
        assert worker._native.last_submitted == 1
        assert request.block_ids == [[1, -1, 2]]
        assert coordinator.scratch.free_slots == 1
        worker._native.wait_host_done_holding_gil_for_test(1, 5.0)
        worker.drain()
        torch.accelerator.synchronize()
        assert request.block_ids == [[-1, 1, 2]]
        torch.testing.assert_close(
            cpu_table, torch.tensor([[-1, 1, 2]], dtype=torch.int32)
        )
        torch.testing.assert_close(gpu_table.cpu(), cpu_table)
        torch.testing.assert_close(scratch.buffer[0], old_victim)
        torch.testing.assert_close(persistent[1], source[1])
        assert int(descriptor[:4].view(torch.int32).item()) == 1
        assert coordinator.scratch.free_slots == 1
        keys = coordinator.take_descriptor_keys(0, 1)
        coordinator.complete_many([(key, True) for key in keys])
        assert coordinator.scratch.free_slots == 2
        plan.finish.assert_called_once()
    finally:
        worker._native.pause_for_test(False)
        worker.close()


# --- isolated S1 native ledger control plane (no CUDA operations) -------- #


@pytest.fixture
def _s1_ledger_cpp():
    from vllm.v1.unified_kv.worker_lru import cpp_worker_lru_module

    cpp = cpp_worker_lru_module()
    if cpp is None or not hasattr(cpp, "WritebackLedger"):
        pytest.skip("private extension with WritebackLedger is required")
    return cpp


@pytest.fixture
def _s1_sessions(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.v1.unified_kv import replacement, writeback_worker
    from vllm.v1.unified_kv.peer_fetch import PeerFetchGeometry, PeerFetchSession

    monkeypatch.setattr(replacement, "_ACTIVE_COORDINATORS", [])
    close_worker = Mock()
    monkeypatch.setattr(writeback_worker, "close_bg_copy_worker", close_worker)
    cases = []

    def create():
        cache = torch.full((4, 2, 584), 37, dtype=torch.uint8)
        # S1 only records this address; neither the ledger nor fake IPC reads it.
        descriptor_storage = torch.zeros(2 * 1152 + 127, dtype=torch.uint8)
        offset = (-descriptor_storage.data_ptr()) % 128
        descriptor = descriptor_storage[offset : offset + 2 * 1152]
        session = object.__new__(PeerFetchSession)
        session._closed = False
        session._ready = False
        session._rejected = None
        session._capabilities = {}
        # Accessing the unnegotiated table must fail, not silently use {}.
        session._layer_index_by_name = None
        session._use_tma = False
        session._device = 0
        session._geometry = PeerFetchGeometry(
            storage_block_size=2,
            payload_bytes=2 * 584,
            destination_slot_bytes=2 * 584,
        )
        session._writeback_enabled = True
        session._writeback_descriptor_slots = 2
        session._writeback_entries_per_desc = 2
        session._writeback_scratch_pages = 4
        session._writeback_descriptor_ptr = descriptor.data_ptr()
        session._writeback_scratch_ptr = cache.data_ptr()
        session._writeback_next_seq = 0
        session._writeback_inflight = {}
        session._native_writeback_ledger = None
        session._reference_writeback_bound = False
        session._control_ptr = 101
        session._request_ptr = 102
        session._publish_flags_ptr = 103
        session._publish_worker = Mock()
        session._ext = Mock()

        def view_bytes(pointer, size, device):
            assert pointer == cache.data_ptr()
            assert size == cache.numel() and device == 0
            return cache.view(-1)

        session._ext.view_bytes.side_effect = view_bytes
        session._maybe_start_writeback_watchdog = Mock()
        session._maybe_start_pf_watchdog = Mock()
        case = SimpleNamespace(
            session=session,
            cache=cache,
            descriptor=descriptor,
            ext=session._ext,
            publish_worker=session._publish_worker,
            close_worker=close_worker,
        )
        cases.append(case)
        return case

    yield create
    for case in cases:
        ledger = case.session._native_writeback_ledger
        if ledger is not None:
            # These CPU-only sessions never exported IPC or started a remote peer.
            ledger.close(remote_stopped=True)
        case.session.close()


@pytest.fixture
def _s1_binding_pause(monkeypatch, _s1_ledger_cpp):
    from threading import Event
    from types import SimpleNamespace

    from vllm.v1.unified_kv import worker_lru

    def pause_at(stage):
        entered = Event()
        resume = Event()
        ledgers = []

        def pause(where):
            if stage == where:
                entered.set()
                assert resume.wait(5), "binding was not resumed"

        class PausedLedger:
            def __init__(self, *args, **kwargs):
                pause("construct")
                self.inner = _s1_ledger_cpp.WritebackLedger(*args, **kwargs)
                ledgers.append(self.inner)

            def activate(self, layers):
                pause("activate")
                self.inner.activate(layers)

            def __getattr__(self, name):
                return getattr(self.inner, name)

        monkeypatch.setattr(
            worker_lru,
            "cpp_worker_lru_module",
            lambda: SimpleNamespace(WritebackLedger=PausedLedger),
        )
        return SimpleNamespace(
            entered=entered, resume=resume, ledgers=ledgers, pause=pause
        )

    return pause_at


@pytest.mark.cpu_test
@pytest.mark.parametrize("bind_after_ready", [False, True])
def test_s1_native_ledger_owner_and_ready(
    _s1_ledger_cpp, _s1_sessions, bind_after_ready
):
    from vllm.v1.unified_kv.staging_registry import _create_pending_remap_coordinator

    case = _s1_sessions()
    session = case.session
    layers = {"layer.a": 0, "layer.b": 1}
    if bind_after_ready:
        session.mark_ready(capabilities={"test": True}, layer_index_by_name=layers)
        session._maybe_start_writeback_watchdog.reset_mock()
        session._maybe_start_pf_watchdog.reset_mock()
    coordinator = _create_pending_remap_coordinator(
        session,
        storage_block_size=2,
        device="cpu",
        native_ledger=True,
        task_capacity=1,
        completion_capacity=2,
    )
    ledger = session._native_writeback_ledger
    assert isinstance(ledger, _s1_ledger_cpp.WritebackLedger)
    assert isinstance(ledger.incarnation, int)
    assert coordinator._native_writeback_ledger is ledger
    assert coordinator.scratch._native_writeback_ledger is ledger
    assert coordinator._native_writeback_session is session
    assert coordinator.scratch.buffer.data_ptr() == case.cache.data_ptr()
    assert coordinator.scratch._free_slots == []
    assert coordinator.scratch.free_slots == 4
    assert ledger.snapshot().ready == bind_after_ready
    assert not ledger.snapshot().closed
    case.ext.view_bytes.assert_called_once()
    case.ext.reset_mock()

    session.mark_ready(capabilities={"test": True}, layer_index_by_name=layers)
    assert session.ready and ledger.snapshot().ready
    incarnation = ledger.incarnation
    session.mark_ready(capabilities={"test": True}, layer_index_by_name=dict(layers))
    assert ledger.incarnation == incarnation
    with pytest.raises(RuntimeError):
        session.mark_ready(
            capabilities={"changed": True},
            layer_index_by_name={"layer.a": 1, "layer.b": 0},
        )
    assert session._layer_index_by_name == layers
    assert session.capabilities == {"test": True}
    assert session.ready and ledger.snapshot().ready
    assert case.ext.mock_calls == []
    session._maybe_start_writeback_watchdog.assert_not_called()
    session._maybe_start_pf_watchdog.assert_not_called()


@pytest.mark.cpu_test
@pytest.mark.parametrize("second_native", [False, True])
def test_s1_native_ledger_rejects_duplicate_factory_before_allocation(
    monkeypatch, _s1_ledger_cpp, _s1_sessions, second_native
):
    from unittest.mock import Mock

    from vllm.v1.unified_kv import staging_registry

    case = _s1_sessions()
    session = case.session
    coordinator = staging_registry._create_pending_remap_coordinator(
        session, storage_block_size=2, device="cpu", native_ledger=True
    )
    ledger = session._native_writeback_ledger
    allocate = Mock(side_effect=AssertionError("must reject before allocation"))
    monkeypatch.setattr(staging_registry, "ReplacementScratchArena", allocate)
    case.ext.reset_mock()
    with pytest.raises(RuntimeError, match="already has a native"):
        staging_registry._create_pending_remap_coordinator(
            session, storage_block_size=2, device="cpu", native_ledger=second_native
        )
    with pytest.raises(RuntimeError, match="already has a native"):
        session._bind_native_writeback_ledger(
            coordinator, task_capacity=32, completion_capacity=64
        )
    other = _s1_sessions().session
    with pytest.raises(RuntimeError, match="already has a native owner"):
        other._bind_native_writeback_ledger(
            coordinator, task_capacity=32, completion_capacity=64
        )
    allocate.assert_not_called()
    assert case.ext.mock_calls == []
    assert session._native_writeback_ledger is ledger
    assert coordinator._native_writeback_session is session
    assert other._native_writeback_ledger is None
    assert coordinator.scratch.free_slots == 4


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("stage", "contender"),
    [
        ("construct", "native"),
        ("construct", "reference"),
        ("construct", "ready"),
        ("construct", "close"),
        ("activate", "native"),
        ("activate", "reference"),
        ("activate", "ready"),
        ("activate", "close"),
        ("allocate", "native"),
    ],
)
def test_s1_binding_serializes_factory_ready_and_close(
    monkeypatch, _s1_sessions, _s1_binding_pause, stage, contender
):
    from threading import Event, Thread, current_thread

    from vllm.v1.unified_kv import peer_fetch, replacement, staging_registry

    case = _s1_sessions()
    session = case.session
    layers = {"layer.a": 0, "layer.b": 1}
    if stage == "activate":
        session.mark_ready(capabilities={}, layer_index_by_name=layers)
    paused = _s1_binding_pause(stage)
    lock = peer_fetch._WRITEBACK_BINDING_LOCK
    contender_at_lock = Event()

    class ObservedLock:
        def __enter__(self):
            if current_thread().name == "s1-contender":
                contender_at_lock.set()
            lock.acquire()

        def __exit__(self, *args):
            lock.release()

    monkeypatch.setattr(peer_fetch, "_WRITEBACK_BINDING_LOCK", ObservedLock())
    allocations = []
    allocate = staging_registry.ReplacementScratchArena

    def tracked_allocate(*args, **kwargs):
        scratch = allocate(*args, **kwargs)
        allocations.append(scratch)
        paused.pause("allocate")
        return scratch

    monkeypatch.setattr(staging_registry, "ReplacementScratchArena", tracked_allocate)
    results = {}
    failures = {}

    def create(native):
        return staging_registry._create_pending_remap_coordinator(
            session, storage_block_size=2, device="cpu", native_ledger=native
        )

    def run(name, operation):
        try:
            results[name] = operation()
        except BaseException as exc:
            failures[name] = exc

    def operation():
        if contender in ("native", "reference"):
            return create(contender == "native")
        if contender == "ready":
            return session.mark_ready(capabilities={}, layer_index_by_name=layers)
        return session.close()

    first = Thread(target=run, args=("first", lambda: create(stage != "allocate")))
    second = Thread(target=run, args=("second", operation), name="s1-contender")
    first.start()
    try:
        assert paused.entered.wait(5), "first factory did not reach the pause"
        second.start()
        assert contender_at_lock.wait(5), "contender did not take the cold-path lock"
        assert len(allocations) == 1
        assert "second" not in results and "second" not in failures
        assert session._native_writeback_ledger is None
        assert not session._closed
        case.ext.free_device.assert_not_called()
        case.close_worker.assert_not_called()
    finally:
        paused.resume.set()
        first.join(5)
        if second.ident is not None:
            second.join(5)
    assert not first.is_alive() and not second.is_alive()
    assert "first" not in failures
    assert len(allocations) == 1
    coordinator = results["first"]
    assert coordinator.scratch is allocations[0]
    assert [ref() for ref in replacement._ACTIVE_COORDINATORS] == [coordinator]
    if contender == "ready":
        assert "second" not in failures
        assert session.ready and session._native_writeback_ledger.snapshot().ready
    else:
        assert "second" not in results
        assert isinstance(failures["second"], RuntimeError)
    if stage == "allocate":
        assert not paused.ledgers
        assert session._native_writeback_ledger is None
        assert session._reference_writeback_bound
        assert coordinator.scratch._free_slots == [0, 1, 2, 3]
    else:
        assert len(paused.ledgers) == 1
        assert coordinator._native_writeback_ledger is session._native_writeback_ledger
        assert (
            coordinator.scratch._native_writeback_ledger
            is coordinator._native_writeback_ledger
        )
        assert coordinator.scratch._free_slots == []
        assert coordinator.scratch.free_slots == 4
    assert not session._closed
    case.ext.free_device.assert_not_called()
    case.close_worker.assert_not_called()


@pytest.mark.cpu_test
@pytest.mark.parametrize("stage", ["construct", "activate"])
def test_s1_binding_rejects_legacy_writes_before_side_effects(
    _s1_sessions, _s1_binding_pause, stage
):
    from threading import Thread

    case = _s1_sessions()
    session = case.session
    if stage == "activate":
        session.mark_ready(capabilities={}, layer_index_by_name={"layer.a": 0})
    scratch = ReplacementScratchArena(
        num_slots=4, storage_block_size=2, buffer=case.cache
    )
    coordinator = PendingRemapCoordinator(scratch)
    paused = _s1_binding_pause(stage)
    failures = []

    def bind():
        try:
            session._bind_native_writeback_ledger(
                coordinator, task_capacity=32, completion_capacity=64
            )
        except BaseException as exc:
            failures.append(exc)

    thread = Thread(target=bind)
    thread.start()
    try:
        assert paused.entered.wait(5), "binding did not reach the pause"
        assert session._native_writeback_binding
        assert coordinator._native_writeback_binding
        assert scratch._native_writeback_binding
        assert session._native_writeback_ledger is None
        key = _key("layer.a")
        operations = [
            lambda: session.reserve_writeback_descriptor(0),
            lambda: session.cancel_writeback_descriptor(0, 1),
            lambda: session.publish_writeback(
                descriptor_slot=0,
                layer_index=0,
                required_fetch_seq=0,
                writeback_seq=1,
                entries=((101, 0, 2, 1, 0),),
            ),
            lambda: session.publish_writeback_entries(
                layer_index=0, required_fetch_seq=0, entries=((101, 0, 2, 1, 0),)
            ),
            session.poll_writeback_completions,
            lambda: coordinator.reserve(key, required_fetch_seq=0, writeback_seq=1),
            lambda: coordinator.register_descriptor(0, 1, (key,)),
            lambda: scratch.reserve(None, layer_name="layer.a"),
        ]
        case.ext.reset_mock()
        for operation in operations:
            with pytest.raises(RuntimeError, match="native writeback ledger"):
                operation()
            assert not session._writeback_inflight and session._writeback_next_seq == 0
            assert not coordinator._pending and not coordinator._descriptor_keys
            assert not coordinator._transactions and not coordinator._backups
            assert not scratch._backups and scratch._slot_backups == [None] * 4
            assert scratch._free_slots == [0, 1, 2, 3]
            assert not case.ext.mock_calls
    finally:
        paused.resume.set()
        thread.join(5)
    assert not thread.is_alive() and not failures
    assert not session._native_writeback_binding
    assert not coordinator._native_writeback_binding
    assert not scratch._native_writeback_binding
    assert session._native_writeback_ledger is coordinator._native_writeback_ledger
    assert scratch._native_writeback_ledger is coordinator._native_writeback_ledger
    assert scratch._free_slots == []


@pytest.mark.cpu_test
def test_s1_reference_writer_rechecks_owner_after_waiting(
    monkeypatch, _s1_ledger_cpp, _s1_sessions
):
    from threading import Event, Thread

    case = _s1_sessions()
    scratch = ReplacementScratchArena(
        num_slots=4, storage_block_size=2, buffer=case.cache
    )
    coordinator = PendingRemapCoordinator(scratch)
    checked = Event()
    resume = Event()
    require_reference = coordinator._require_reference_writeback

    def pause_after_check(operation):
        require_reference(operation)
        if not checked.is_set():
            checked.set()
            assert resume.wait(5), "reference writer was not resumed"

    monkeypatch.setattr(coordinator, "_require_reference_writeback", pause_after_check)
    failures = []

    def register():
        try:
            coordinator.register_descriptor(0, 1, (_key("layer.a"),))
        except BaseException as exc:
            failures.append(exc)

    thread = Thread(target=register)
    thread.start()
    try:
        assert checked.wait(5), "reference writer did not pass its first guard"
        case.session._bind_native_writeback_ledger(
            coordinator, task_capacity=32, completion_capacity=64
        )
    finally:
        resume.set()
        thread.join(5)
    assert not thread.is_alive()
    assert len(failures) == 1
    assert isinstance(failures[0], RuntimeError)
    assert "native writeback ledger" in str(failures[0])
    assert not coordinator._descriptor_keys
    assert not case.session._writeback_inflight
    assert case.session._writeback_next_seq == 0
    assert scratch._free_slots == []


@pytest.mark.cpu_test
@pytest.mark.parametrize("operation", ["reserve", "publish"])
def test_s1_first_legacy_use_fixes_reference_mode_before_side_effects(
    monkeypatch, _s1_sessions, operation
):
    from threading import Event, Thread
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.v1.unified_kv import peer_fetch, staging_registry, worker_lru

    case = _s1_sessions()
    session = case.session
    scratch = ReplacementScratchArena(
        num_slots=4, storage_block_size=2, buffer=case.cache
    )
    coordinator = PendingRemapCoordinator(scratch)
    checked = Event()
    resume = Event()
    require_reference = session._require_reference_writeback

    def pause_after_check(name):
        require_reference(name)
        checked.set()
        assert resume.wait(5), "legacy operation was not resumed"

    monkeypatch.setattr(session, "_require_reference_writeback", pause_after_check)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=123)
    )
    allocate = Mock(side_effect=AssertionError("must reject before allocation"))
    load_cpp = Mock(side_effect=AssertionError("must reject before loading ledger"))
    monkeypatch.setattr(staging_registry, "ReplacementScratchArena", allocate)
    monkeypatch.setattr(worker_lru, "cpp_worker_lru_module", load_cpp)
    results = []
    failures = []

    def legacy():
        try:
            if operation == "reserve":
                results.append(session.reserve_writeback_descriptor(0))
            else:
                results.append(
                    session.publish_writeback(
                        descriptor_slot=0,
                        layer_index=0,
                        required_fetch_seq=0,
                        writeback_seq=1,
                        entries=((101, 0, 2, 1, 0),),
                    )
                )
        except BaseException as exc:
            failures.append(exc)

    thread = Thread(target=legacy)
    thread.start()
    try:
        assert checked.wait(5), "legacy operation did not pass its guard"
        assert session._reference_writeback_bound
        assert session._writeback_next_seq == 0 and not session._writeback_inflight
        assert not case.ext.mock_calls
        with pytest.raises(RuntimeError, match="reference writeback coordinator"):
            staging_registry._create_pending_remap_coordinator(
                session, storage_block_size=2, device="cpu", native_ledger=True
            )
        with pytest.raises(RuntimeError, match="reference writeback coordinator"):
            session._bind_native_writeback_ledger(
                coordinator, task_capacity=32, completion_capacity=64
            )
        allocate.assert_not_called()
        load_cpp.assert_not_called()
        assert session._native_writeback_ledger is None
        assert coordinator._native_writeback_ledger is None
        assert scratch._native_writeback_ledger is None
        assert scratch._free_slots == [0, 1, 2, 3]
        assert not case.ext.mock_calls
    finally:
        resume.set()
        thread.join(5)
    assert not thread.is_alive() and not failures
    if operation == "reserve":
        assert results == [(0, 1)]
        assert session._writeback_inflight == {0: 1}
        assert session._writeback_next_seq == 1
        case.ext.publish_writeback_descriptor.assert_not_called()
    else:
        assert results == [None]
        assert not session._writeback_inflight and session._writeback_next_seq == 0
        case.ext.publish_writeback_descriptor.assert_called_once()

    class UnexpectedLock:
        def __enter__(self):
            pytest.fail("reference hot path must not acquire the cold-path lock")

        def __exit__(self, *args):
            pass

    with monkeypatch.context() as patch:
        patch.setattr(peer_fetch, "_WRITEBACK_BINDING_LOCK", UnexpectedLock())
        assert session.reserve_writeback_descriptor(1) == (
            1,
            2 if operation == "reserve" else 1,
        )


@pytest.mark.cpu_test
def test_s1_factory_default_preserves_reference_allocator(monkeypatch, _s1_sessions):
    from unittest.mock import Mock

    from vllm.v1.unified_kv import replacement, staging_registry, worker_lru

    load_cpp = Mock(side_effect=AssertionError("reference path must not load ledger"))
    monkeypatch.setattr(worker_lru, "cpp_worker_lru_module", load_cpp)
    case = _s1_sessions()
    session = case.session
    coordinator = staging_registry._create_pending_remap_coordinator(
        session, storage_block_size=2, device="cpu"
    )
    assert session._native_writeback_ledger is None
    assert coordinator._native_writeback_ledger is None
    assert coordinator.scratch._native_writeback_ledger is None
    assert coordinator.scratch._free_slots == [0, 1, 2, 3]
    assert session.reserve_writeback_descriptor(0) == (0, 1)
    key = _key("layer.a")
    item = coordinator.reserve(key, required_fetch_seq=0, writeback_seq=1)
    assert item.scratch_slot == 0
    assert replacement.pending_writeback_request_ids() == {key.request_id}
    assert coordinator.scratch.free_slots == 3
    coordinator.abort_all()
    session.cancel_writeback_descriptor(0, 1)
    assert not coordinator.has_pending and not session._writeback_inflight
    assert coordinator.scratch.free_slots == 4
    # Repeated reference registration retains the historical behavior.
    staging_registry._create_pending_remap_coordinator(
        session, storage_block_size=2, device="cpu"
    )
    case.ext.reset_mock()
    with pytest.raises(RuntimeError, match="reference writeback coordinator"):
        staging_registry._create_pending_remap_coordinator(
            session, storage_block_size=2, device="cpu", native_ledger=True
        )
    with pytest.raises(RuntimeError, match="reference writeback coordinator"):
        session._bind_native_writeback_ledger(
            coordinator, task_capacity=32, completion_capacity=64
        )
    assert case.ext.mock_calls == []
    load_cpp.assert_not_called()


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "activity",
    ["inflight", "sequence", "pending", "descriptor", "scratch", "free-list"],
)
def test_s1_native_binding_rejects_legacy_activity(
    monkeypatch, _s1_ledger_cpp, _s1_sessions, activity
):
    from unittest.mock import Mock

    from vllm.v1.unified_kv import worker_lru

    case = _s1_sessions()
    session = case.session
    scratch = ReplacementScratchArena(
        num_slots=4, storage_block_size=2, buffer=case.cache
    )
    coordinator = PendingRemapCoordinator(scratch)
    key = _key("layer.a")
    if activity == "inflight":
        session._writeback_inflight[0] = 1
    elif activity == "sequence":
        session._writeback_next_seq = 1
    elif activity == "pending":
        coordinator.reserve(key, required_fetch_seq=0, writeback_seq=1)
    elif activity == "descriptor":
        coordinator.register_descriptor(0, 1, ())
    elif activity == "scratch":
        scratch._slot_backups[0] = object()
    else:
        scratch._free_slots.pop()
    before = (
        dict(session._writeback_inflight),
        session._writeback_next_seq,
        list(scratch._free_slots),
        tuple(scratch._slot_backups),
        dict(coordinator._pending),
        coordinator.descriptor_snapshot(),
    )
    load_cpp = Mock(wraps=worker_lru.cpp_worker_lru_module)
    monkeypatch.setattr(worker_lru, "cpp_worker_lru_module", load_cpp)
    with pytest.raises(
        RuntimeError, match="requires (unused descriptors|inactive scratch)"
    ):
        session._bind_native_writeback_ledger(
            coordinator, task_capacity=32, completion_capacity=64
        )
    assert before == (
        session._writeback_inflight,
        session._writeback_next_seq,
        scratch._free_slots,
        tuple(scratch._slot_backups),
        coordinator._pending,
        coordinator.descriptor_snapshot(),
    )
    assert session._native_writeback_ledger is None
    assert coordinator._native_writeback_ledger is None
    assert scratch._native_writeback_ledger is None
    load_cpp.assert_not_called()


@pytest.mark.cpu_test
@pytest.mark.parametrize("failure_stage", ["construct", "activate"])
def test_s1_native_construction_failure_does_not_transfer_owner(
    _s1_ledger_cpp, _s1_sessions, failure_stage
):
    case = _s1_sessions()
    scratch = ReplacementScratchArena(
        num_slots=4, storage_block_size=2, buffer=case.cache
    )
    coordinator = PendingRemapCoordinator(scratch)
    if failure_stage == "activate":
        case.session.mark_ready(
            capabilities={}, layer_index_by_name={"layer.a": 0, "layer.b": 0}
        )
    with pytest.raises((ValueError, RuntimeError)):
        case.session._bind_native_writeback_ledger(
            coordinator,
            task_capacity=0 if failure_stage == "construct" else 32,
            completion_capacity=64,
        )
    assert case.session._native_writeback_ledger is None
    assert coordinator._native_writeback_ledger is None
    assert coordinator._native_writeback_session is None
    assert scratch._native_writeback_ledger is None
    assert not case.session._native_writeback_binding
    assert not coordinator._native_writeback_binding
    assert not scratch._native_writeback_binding
    assert scratch._free_slots == [0, 1, 2, 3]
    case.ext.free_device.assert_not_called()
    if failure_stage == "activate":
        case.session.mark_ready(
            capabilities={}, layer_index_by_name={"layer.a": 0, "layer.b": 1}
        )
    case.session._bind_native_writeback_ledger(
        coordinator, task_capacity=32, completion_capacity=64
    )
    assert isinstance(
        case.session._native_writeback_ledger, _s1_ledger_cpp.WritebackLedger
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("ready", [False, True])
def test_s1_native_rejects_all_legacy_writes_without_side_effects(
    _s1_ledger_cpp, _s1_sessions, ready
):
    from vllm.v1.unified_kv.staging_registry import _create_pending_remap_coordinator

    case = _s1_sessions()
    session = case.session
    coordinator = _create_pending_remap_coordinator(
        session, storage_block_size=2, device="cpu", native_ledger=True
    )
    if ready:
        session.mark_ready(capabilities={}, layer_index_by_name={"layer.a": 0})
    ledger = session._native_writeback_ledger
    scratch = coordinator.scratch
    cache_before = case.cache.clone()
    key = _key("layer.a")
    callbacks = []

    def unexpected_callback():
        callbacks.append("called")
        return ()

    def unexpected_iterator():
        callbacks.append("iterated")
        yield None

    descriptor = dict(
        descriptor_slot=0,
        layer_index=0,
        required_fetch_seq=0,
        writeback_seq=1,
        entries=((101, 0, 2, 1, 0),),
    )
    source = dict(source_cache=case.cache, source_slot=0, persistent_cache=case.cache)
    operations = [
        lambda: session.reserve_writeback_descriptor(0),
        lambda: session.cancel_writeback_descriptor(0, 1),
        lambda: session.native_writeback_parameters(0, 1),
        lambda: session.publish_writeback(**descriptor),
        lambda: session.publish_reserved_writeback(**descriptor),
        lambda: session.publish_writeback_entries(
            layer_index=0, required_fetch_seq=0, entries=descriptor["entries"]
        ),
        session.poll_writeback_completions,
        lambda: coordinator.reserve(key, required_fetch_seq=0, writeback_seq=1),
        lambda: coordinator.reserve_and_overwrite(
            key, required_fetch_seq=0, writeback_seq=1, **source
        ),
        lambda: coordinator.register_descriptor(0, 1, (key,)),
        lambda: coordinator.take_descriptor_keys(0, 1),
        lambda: coordinator.complete(key),
        lambda: coordinator.complete_many(((key, True),)),
        lambda: coordinator.complete_many(()),
        lambda: tuple(coordinator._complete_ready(((key, True),))),
        lambda: coordinator._discard(key),
        lambda: coordinator.bind_pending_source(key, **source),
        lambda: coordinator.bind_native_source(key, **source),
        lambda: coordinator.mark_native_copies_enqueued((key,)),
        lambda: coordinator.drain(poll=unexpected_callback, wait=unexpected_callback),
        coordinator.abort_all,
        lambda: scratch.reserve(None, layer_name="layer.a"),
        lambda: scratch.release(None, None),
        lambda: scratch.release_many(unexpected_iterator()),
        lambda: scratch.backup(None, None, case.cache, layer_name="layer.a"),
        lambda: scratch.restore(None, None, case.cache, layer_name="layer.a"),
    ]
    before = ledger.snapshot()
    case.ext.reset_mock()
    for operation in operations:
        with pytest.raises(RuntimeError, match="native writeback ledger"):
            operation()
        assert not session._writeback_inflight and session._writeback_next_seq == 0
        assert not coordinator._pending and not coordinator._descriptor_keys
        assert not coordinator._transactions and not coordinator._backups
        assert not scratch._backups and scratch._slot_backups == [None] * 4
        assert scratch._free_slots == [] and scratch.free_slots == 4
        assert coordinator.transient_fallbacks == coordinator.committed_writebacks == 0
        assert coordinator.bounded_wait_count == coordinator.bounded_wait_time_ns == 0
        snapshot = ledger.snapshot()
        assert snapshot.metrics == before.metrics
        assert snapshot.pending_request_ids == before.pending_request_ids
        assert snapshot.pins == before.pins
        assert snapshot.descriptors == before.descriptors
        assert snapshot.has_inflight == before.has_inflight
        assert snapshot.ready == before.ready and snapshot.closed == before.closed
        assert not callbacks and case.ext.mock_calls == []
        torch.testing.assert_close(case.cache, cache_before)


@pytest.mark.cpu_test
def test_s1_native_queries_ignore_python_shadow_state(
    monkeypatch, _s1_ledger_cpp, _s1_sessions
):
    from types import SimpleNamespace

    from vllm.v1.unified_kv import replacement
    from vllm.v1.unified_kv.staging_registry import _create_pending_remap_coordinator

    case = _s1_sessions()
    coordinator = _create_pending_remap_coordinator(
        case.session, storage_block_size=2, device="cpu", native_ledger=True
    )
    ledger = case.session._native_writeback_ledger
    snapshot = ledger.snapshot()
    assert snapshot.metrics == {
        "pending": 0,
        "committed": 0,
        "transient_fallbacks": 0,
        "descriptor_fallbacks": 0,
        "bounded_wait_count": 0,
        "bounded_wait_time_ns": 0,
    }
    key = _key("layer.shadow", request="not-native")
    monkeypatch.setattr(coordinator, "_pending", {key: SimpleNamespace(key=key)})
    monkeypatch.setattr(coordinator, "_descriptor_keys", {(0, 99): (key,)})
    for name in (
        "committed_writebacks",
        "transient_fallbacks",
        "bounded_wait_count",
        "bounded_wait_time_ns",
    ):
        monkeypatch.setattr(coordinator, name, 99)
    assert coordinator.pending_request_ids == frozenset(snapshot.pending_request_ids)
    assert coordinator.pinned_page_keys == frozenset(snapshot.pins)
    assert coordinator.has_pending == snapshot.has_inflight
    assert coordinator.descriptor_snapshot() == snapshot.descriptors
    assert coordinator.scratch.free_slots == snapshot.free_scratch_slots == 4
    assert replacement.pending_writeback_request_ids() == snapshot.pending_request_ids
    assert replacement.pending_writeback_metrics() == snapshot.metrics
    with pytest.raises(RuntimeError, match="native snapshot"):
        _ = coordinator.pending
    with pytest.raises(RuntimeError, match="native snapshot"):
        _ = coordinator.scratch.active_backups

    reference = _coordinator()
    reference.reserve(
        _key("layer.reference", "reference"), required_fetch_seq=0, writeback_seq=1
    )
    replacement.register_pending_coordinator(reference)
    assert replacement.pending_writeback_request_ids() == {"reference"}
    assert replacement.pending_writeback_metrics() == {**snapshot.metrics, "pending": 1}


@pytest.mark.cpu_test
@pytest.mark.parametrize("ready", [False, True])
def test_s1_native_close_requires_remote_stop_before_free(
    _s1_ledger_cpp, _s1_sessions, ready
):
    from vllm.v1.unified_kv.staging_registry import _create_pending_remap_coordinator

    case = _s1_sessions()
    session = case.session
    coordinator = _create_pending_remap_coordinator(
        session, storage_block_size=2, device="cpu", native_ledger=True
    )
    ledger = session._native_writeback_ledger
    if ready:
        session.mark_ready(capabilities={}, layer_index_by_name={"layer.a": 0})
    assert not ledger.snapshot().has_inflight
    pointers = (
        session._control_ptr,
        session._request_ptr,
        session._writeback_descriptor_ptr,
        session._writeback_scratch_ptr,
    )
    buffer = coordinator.scratch.buffer
    for _ in range(2):
        with pytest.raises(RuntimeError):
            session.close()
        assert not session._closed and session.ready == ready
        assert session._native_writeback_ledger is ledger
        assert coordinator._native_writeback_ledger is ledger
        assert coordinator.scratch._native_writeback_ledger is ledger
        assert coordinator._native_writeback_session is session
        assert coordinator.scratch.buffer is buffer
        assert not ledger.snapshot().closed and ledger.snapshot().ready == ready
        assert pointers == (
            session._control_ptr,
            session._request_ptr,
            session._writeback_descriptor_ptr,
            session._writeback_scratch_ptr,
        )
        case.ext.free_device.assert_not_called()
        case.ext.free_publish_flags.assert_not_called()
        case.publish_worker.stop.assert_not_called()
        case.close_worker.assert_not_called()
    # READY may still be in flight after the peer started scanning exported IPC.
    ledger.close(remote_stopped=True)
    session.close()
    assert ledger.snapshot().closed
    assert session._closed and not session.ready
    assert session._control_ptr == session._request_ptr == 0
    assert session._writeback_descriptor_ptr == session._writeback_scratch_ptr == 0
    assert [call.args[0] for call in case.ext.free_device.call_args_list] == list(
        pointers
    )
    case.ext.free_publish_flags.assert_called_once_with(103)
    case.publish_worker.stop.assert_called_once_with()
    # The proof now travels to the worker, which is the only path that may
    # close a bound ledger. This session's ledger was closed directly above,
    # so the worker here owns no ledger and needs no proof.
    case.close_worker.assert_called_once_with(remote_stopped=False)
    calls = list(case.ext.mock_calls)
    session.close()
    ledger.close(remote_stopped=False)
    assert case.ext.mock_calls == calls


@pytest.mark.cpu_test
@pytest.mark.parametrize("cancelled", [False, True])
def test_s1_native_lifecycle_queries_include_queued_and_unreplayed(
    _s1_ledger_cpp,
    _s1_sessions,
    cancelled,
):
    from vllm.v1.unified_kv import replacement
    from vllm.v1.unified_kv.staging_registry import _create_pending_remap_coordinator

    cpp = _s1_ledger_cpp
    case = _s1_sessions()
    coordinator = _create_pending_remap_coordinator(
        case.session, storage_block_size=2, device="cpu", native_ledger=True
    )
    case.session.mark_ready(capabilities={}, layer_index_by_name={"layer.a": 0})
    ledger = case.session._native_writeback_ledger
    spec = cpp.WritebackTaskSpec()
    spec.layer_name = "layer.a"
    spec.request_ids = ["live"]
    spec.request_generations = [2]
    spec.producer_ids = [123]
    spec.row_indices = [0]
    spec.row_lens = [2]
    spec.table_cpu = torch.tensor([[0, -1]], dtype=torch.int32)
    spec.source_cache = case.cache.clone()
    spec.persistent_cache = case.cache.clone()
    spec.staging_slot_count = 4
    submission = ledger.try_submit(spec)
    assert submission.status == "accepted"
    ticket = submission.ticket
    assert replacement.pending_writeback_request_ids() == {"live"}
    assert coordinator.has_pending
    assert replacement.pending_writeback_metrics()["pending"] == 0
    if cancelled:
        with pytest.raises(RuntimeError, match="in-flight"):
            case.session.close()
        assert case.session._native_writeback_ledger is ledger
        case.ext.free_device.assert_not_called()
        # Closing stops new submissions but permits cancellation/retirement.
        ledger.cancel(ticket)
        ledger.mark_inputs_retired(ticket)
    else:
        remap = cpp.WorkerLRURemapEntry()
        remap.request_id = "live"
        remap.request_generation = 2
        remap.layer_name = "layer.a"
        remap.group_idx = 0
        remap.victim_logical_page_id = 0
        remap.logical_page_id = 1
        remap.target_block_id = 0
        remap.compact_slot = 0
        ledger.set_plan(
            ticket,
            [
                cpp.AdmitPlanResult(
                    "live",
                    2,
                    1,
                    [remap],
                    [],
                    0,
                    2,
                )
            ],
        )
        ledger.mark_armed(ticket)
        batch = ledger.reserve(ticket)
        assert replacement.pending_writeback_metrics()["pending"] == 1
        assert coordinator.scratch.free_slots == 3
        assert coordinator.pinned_page_keys == {
            ("live", 2, "layer.a", 0, 0),
            ("live", 2, "layer.a", 0, 1),
        }
        assert coordinator.descriptor_snapshot() == {(0, batch.writeback_seq): 1}
        ledger.mark_started(ticket)
        ledger.mark_host_enqueued(ticket)
        ledger.mark_gpu_retired(ticket)
        ledger.mark_inputs_retired(ticket)
        ledger.observe_ack(
            ledger.incarnation, 0, batch.writeback_seq, 0, batch.writeback_seq
        )
        assert coordinator.scratch.free_slots == 4
        assert replacement.pending_writeback_metrics()["committed"] == 1
    result = ledger.results()[0]
    assert coordinator.has_pending
    assert replacement.pending_writeback_metrics()["pending"] == 0
    assert replacement.pending_writeback_request_ids() == {"live"}
    applied = 0 if cancelled else 1
    ledger.confirm_result(result.order, applied, applied, terminal_consumed=True)
    assert not coordinator.has_pending
    assert not replacement.pending_writeback_request_ids()
