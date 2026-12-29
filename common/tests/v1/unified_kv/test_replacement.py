# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace

import pytest
import torch

from vllm.v1.unified_kv.replacement import (
    PendingRemapCoordinator,
    PendingRemapKey,
    PendingRemapPhase,
    ReplacementPhase,
    ReplacementReservationTable,
    ReplacementScratchArena,
    ReplacementTransaction,
    ReplacementTransactionKey,
    ReplacementWorkerExecutor,
    ScratchBackup,
    validate_replacement_cas,
)
from vllm.v1.unified_kv.residency import (
    PageResidencyState,
    ResidencyKey,
    ResidencyRecord,
)

pytestmark = pytest.mark.cpu_test


def _key(page: int, generation: int = 0) -> ResidencyKey:
    return ResidencyKey(2, "request", page, generation)


def _transaction() -> ReplacementTransactionKey:
    return ReplacementTransactionKey(
        staged_key=_key(4),
        staged_version=3,
        staged_fetch_epoch=7,
        victim_key=_key(2),
        victim_version=5,
        victim_fetch_epoch=None,
        target_block_id=11,
    )


def _small_transaction() -> ReplacementTransactionKey:
    key = _transaction()
    return ReplacementTransactionKey(
        staged_key=key.staged_key,
        staged_version=key.staged_version,
        staged_fetch_epoch=key.staged_fetch_epoch,
        victim_key=key.victim_key,
        victim_version=key.victim_version,
        victim_fetch_epoch=key.victim_fetch_epoch,
        target_block_id=1,
    )


def _pending_key() -> PendingRemapKey:
    return PendingRemapKey(
        request_id="request",
        request_generation=3,
        layer_name="layer.0",
        group_idx=0,
        incoming_page_id=4,
        victim_page_id=2,
        target_block_id=1,
    )


def test_pending_key_uses_tuple_hash_and_preserves_named_fields():
    key = _pending_key()
    positional = PendingRemapKey("request", 3, "layer.0", 0, 4, 2, 1)
    assert type(key).__hash__ is tuple.__hash__
    assert key == positional and hash(key) == hash(positional)
    assert {key: "pending"}[positional] == "pending"
    assert key.request_id == "request" and key.request_generation == 3
    assert key.layer_name == "layer.0" and key.target_block_id == 1
    with pytest.raises(AttributeError):
        key.request_generation = 4


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("request_id", "other"),
        ("request_generation", 4),
        ("layer_name", "layer.1"),
        ("group_idx", 1),
        ("incoming_page_id", 5),
        ("victim_page_id", 3),
        ("target_block_id", 2),
    ],
)
def test_pending_key_keeps_every_identity_field(field, value):
    key = _pending_key()
    values = key._asdict()
    values[field] = value
    other = PendingRemapKey(**values)
    assert key != other
    assert len({key: 1, other: 2}) == 2


@pytest.mark.parametrize(
    "field",
    [
        "request_generation", "group_idx", "incoming_page_id",
        "victim_page_id", "target_block_id",
    ],
)
@pytest.mark.parametrize("value", [-1, True, 1.5, "1"])
def test_pending_key_rejects_invalid_integer_fields(field, value):
    values = _pending_key()._asdict()
    values[field] = value
    with pytest.raises(ValueError, match=f"{field} must be a non-negative integer"):
        PendingRemapKey(**values)


@pytest.mark.parametrize("field", ["request_id", "layer_name"])
@pytest.mark.parametrize("value", ["", None])
def test_pending_key_rejects_empty_names(field, value):
    values = _pending_key()._asdict()
    values[field] = value
    with pytest.raises(ValueError, match="must be non-empty"):
        PendingRemapKey(**values)


def test_pending_key_rejects_same_incoming_and_victim():
    with pytest.raises(ValueError, match="incoming and victim pages must differ"):
        PendingRemapKey("request", 3, "layer.0", 0, 2, 2, 1)


def test_pending_descriptor_identity_includes_sequence_on_slot_reuse():
    scratch = ReplacementScratchArena(
        num_slots=1, storage_block_size=2, payload_width=4
    )
    coordinator = PendingRemapCoordinator(scratch)
    key = _pending_key()
    coordinator.register_descriptor(0, 8, (key,))
    assert coordinator.take_descriptor_keys(0, 8) == (key,)
    coordinator.register_descriptor(0, 9, (PendingRemapKey(*key),))
    assert coordinator.take_descriptor_keys(0, 8) == ()
    assert coordinator.take_descriptor_keys(0, 9) == (key,)


def test_pending_remap_reserves_before_overwrite_and_waits_for_completion():
    persistent = torch.arange(2 * 2 * 4, dtype=torch.uint8).view(2, 2, 4)
    original = persistent.clone()
    staging = torch.full_like(persistent, 99)
    scratch = ReplacementScratchArena(
        num_slots=1,
        storage_block_size=2,
        payload_width=4,
    )
    coordinator = PendingRemapCoordinator(scratch)
    commits: list[int] = []

    pending = coordinator.reserve_and_overwrite(
        _pending_key(),
        source_cache=staging,
        source_slot=0,
        persistent_cache=persistent,
        required_fetch_seq=8,
        writeback_seq=9,
        on_commit=lambda item: commits.append(item.key.incoming_page_id),
    )

    assert pending is not None
    assert pending.phase == PendingRemapPhase.OVERWRITTEN
    assert torch.equal(scratch.buffer[0], original[1])
    assert torch.equal(persistent[1], staging[0])
    assert commits == []
    assert coordinator.pinned_page_keys == {
        ("request", 3, "layer.0", 0, 2),
        # The incoming page is pinned too: re-planning it with a different
        # victim would publish a descriptor the producer must reject.
        ("request", 3, "layer.0", 0, 4),
    }

    coordinator.drain(poll=lambda: ())
    assert coordinator.pending
    coordinator.complete(_pending_key())
    assert commits == [4]
    assert coordinator.pending == ()
    assert scratch.free_slots == 1


def test_pending_remap_failure_is_terminal_and_releases_scratch():
    persistent = torch.arange(2 * 2 * 4, dtype=torch.uint8).view(2, 2, 4)
    staging = torch.full_like(persistent, 77)
    scratch = ReplacementScratchArena(
        num_slots=1,
        storage_block_size=2,
        payload_width=4,
    )
    coordinator = PendingRemapCoordinator(scratch)
    aborted: list[int] = []
    coordinator.reserve_and_overwrite(
        _pending_key(),
        source_cache=staging,
        source_slot=0,
        persistent_cache=persistent,
        required_fetch_seq=1,
        writeback_seq=2,
        on_commit=lambda _: pytest.fail("commit callback must not run"),
        on_abort=lambda item: aborted.append(item.key.victim_page_id),
    )

    coordinator.complete(_pending_key(), success=False)
    # The D block was overwritten before producer completion. A post-overwrite
    # failure is terminal and must not expose a stale restored mapping.
    assert torch.equal(persistent[1], staging[0])
    assert aborted == [2]
    assert coordinator.pending == ()
    assert scratch.free_slots == 1


def test_pending_remap_capacity_becomes_transient_fallback():
    scratch = ReplacementScratchArena(
        num_slots=1,
        storage_block_size=2,
        payload_width=4,
    )
    coordinator = PendingRemapCoordinator(scratch, max_pending=1)
    cache = torch.zeros((2, 2, 4), dtype=torch.uint8)
    first = coordinator.reserve_and_overwrite(
        _pending_key(),
        source_cache=cache,
        source_slot=0,
        persistent_cache=cache,
        required_fetch_seq=1,
        writeback_seq=1,
        on_commit=lambda _: None,
    )
    assert first is not None
    second_key = PendingRemapKey(
        request_id="request",
        request_generation=3,
        layer_name="layer.0",
        group_idx=0,
        incoming_page_id=5,
        victim_page_id=3,
        target_block_id=0,
    )
    assert (
        coordinator.reserve_and_overwrite(
            second_key,
            source_cache=cache,
            source_slot=0,
            persistent_cache=cache,
            required_fetch_seq=2,
            writeback_seq=2,
            on_commit=lambda _: None,
        )
        is None
    )
    assert coordinator.transient_fallbacks == 1


@pytest.fixture
def pending_batch():
    scratch = ReplacementScratchArena(
        num_slots=3, storage_block_size=2, payload_width=4
    )
    coordinator = PendingRemapCoordinator(scratch)
    persistent = torch.arange(24, dtype=torch.uint8).view(3, 2, 4)
    staging = torch.full_like(persistent, 99)
    keys = tuple(
        PendingRemapKey("request", 3, "layer.0", 0, 10 + i, i, i)
        for i in range(3)
    )
    for key in keys:
        coordinator.reserve_and_overwrite(
            key,
            source_cache=staging,
            source_slot=0,
            persistent_cache=persistent,
            required_fetch_seq=1,
            writeback_seq=2,
        )
    return coordinator, keys


def test_complete_many_retires_each_item_before_next_callback(pending_batch):
    coordinator, keys = pending_batch
    items = coordinator.pending
    transactions = tuple(coordinator._transactions[key] for key in keys)
    seen = []

    def callback(item):
        index = keys.index(item.key)
        assert coordinator.scratch.free_slots == index
        assert tuple(p.key for p in coordinator.pending) == keys[index:]
        assert len(coordinator.pinned_page_keys) == 2 * (3 - index)
        seen.append(item.key)

    for item in items:
        item.on_commit = item.on_abort = callback
    coordinator.drain(poll=lambda: ((keys[0], True), (keys[1], False), (keys[2], True)))
    assert seen == list(keys)
    assert not coordinator.has_pending and not coordinator.pinned_page_keys
    assert coordinator.scratch.free_slots == 3
    assert coordinator.scratch.active_backups == ()
    assert coordinator.committed_writebacks == 2
    assert tuple(t.phase for t in transactions) == (
        ReplacementPhase.COMMITTED, ReplacementPhase.ABORTED, ReplacementPhase.COMMITTED
    )


def test_complete_many_takes_each_lock_once(pending_batch):
    from threading import RLock

    class CountingLock:
        def __init__(self):
            self.lock = RLock()
            self.entries = 0

        def __enter__(self):
            self.lock.acquire()
            self.entries += 1

        def __exit__(self, *args):
            self.lock.release()

    coordinator, keys = pending_batch
    coordinator._lock = CountingLock()
    coordinator.scratch._lock = CountingLock()
    coordinator.complete_many(tuple((key, True) for key in keys))
    assert coordinator._lock.entries == 1
    assert coordinator.scratch._lock.entries == 1
    coordinator.complete_many(())
    assert coordinator._lock.entries == 1
    assert coordinator.scratch._lock.entries == 1


def test_complete_many_duplicate_stops_after_successful_prefix(pending_batch):
    coordinator, keys = pending_batch
    with pytest.raises(KeyError, match="unknown pending remap"):
        coordinator.complete_many(((keys[0], True), (keys[0], True), (keys[1], True)))
    assert tuple(p.key for p in coordinator.pending) == keys[1:]
    assert coordinator.scratch.free_slots == 1
    assert coordinator.committed_writebacks == 1
    assert all(p.phase == PendingRemapPhase.OVERWRITTEN for p in coordinator.pending)


@pytest.mark.parametrize("success", [False, True])
def test_complete_many_callback_error_preserves_unfinished_suffix(
    pending_batch, success
):
    coordinator, keys = pending_batch
    items = coordinator.pending
    transactions = tuple(coordinator._transactions[key] for key in keys)

    def fail(item):
        assert coordinator.scratch.free_slots == 1
        raise ValueError("callback failed")

    items[1].on_commit = items[1].on_abort = fail
    with pytest.raises(ValueError, match="callback failed"):
        coordinator.complete_many(
            ((keys[0], True), (keys[1], success), (keys[2], True))
        )
    assert tuple(p.key for p in coordinator.pending) == keys[1:]
    assert coordinator.scratch.free_slots == 1
    assert coordinator.committed_writebacks == 1
    assert len(coordinator.pinned_page_keys) == 4
    assert items[1].phase == (
        PendingRemapPhase.P_COMMITTED if success else PendingRemapPhase.ABORTED
    )
    assert items[2].phase == PendingRemapPhase.OVERWRITTEN
    assert all(t.phase == ReplacementPhase.COPIED for t in transactions[1:])
    # Preserve the existing abort-callback failure semantics: no implicit cleanup.
    if not success:
        coordinator.complete(keys[1], success=False)
        assert coordinator.scratch.free_slots == 1
        assert tuple(p.key for p in coordinator.pending) == keys[1:]


def test_complete_many_release_error_keeps_current_and_later_pending(pending_batch):
    coordinator, keys = pending_batch
    backup = coordinator._backups[keys[1]]
    coordinator._backups[keys[1]] = replace(backup, scratch_slot=3)
    with pytest.raises(RuntimeError, match="not actively reserved"):
        coordinator.complete_many(tuple((key, True) for key in keys))
    assert tuple(p.key for p in coordinator.pending) == keys[1:]
    assert coordinator.scratch.free_slots == 1
    assert coordinator.pending[0].phase == PendingRemapPhase.COMMITTED
    assert coordinator.pending[1].phase == PendingRemapPhase.OVERWRITTEN
    assert len(coordinator.scratch.active_backups) == 2


def test_complete_many_callback_can_reenter_and_reuse_retired_slot(pending_batch):
    coordinator, keys = pending_batch
    new_key = PendingRemapKey("new", 4, "layer.1", 1, 7, 3, 0)
    third_bytes = coordinator.scratch.buffer[2].clone()
    cache = torch.full((1, 2, 4), 71, dtype=torch.uint8)

    def reenter(item):
        assert coordinator.scratch.free_slots == 1
        new_item = coordinator.reserve_and_overwrite(
            new_key,
            source_cache=cache,
            source_slot=0,
            persistent_cache=cache,
            required_fetch_seq=3,
            writeback_seq=4,
        )
        assert new_item.scratch_slot == 0
        torch.testing.assert_close(coordinator.scratch.buffer[2], third_bytes)
        coordinator.complete(keys[2])
        assert coordinator.scratch.free_slots == 1

    coordinator.pending[1].on_commit = reenter
    coordinator.complete_many(((keys[0], True), (keys[1], True)))
    assert tuple(p.key for p in coordinator.pending) == (new_key,)
    assert coordinator.scratch.free_slots == 2
    assert coordinator.committed_writebacks == 3
    coordinator.complete(new_key)
    assert coordinator.scratch.free_slots == 3


def test_drain_materializes_poll_before_retiring_any_item(pending_batch):
    coordinator, keys = pending_batch

    def poll():
        yield keys[0], True
        raise RuntimeError("poll failed after a completion")

    with pytest.raises(RuntimeError, match="poll failed"):
        coordinator.drain(poll=poll)
    assert tuple(p.key for p in coordinator.pending) == keys
    assert coordinator.scratch.free_slots == 0
    assert coordinator.committed_writebacks == 0


def _records() -> tuple[ResidencyRecord, ResidencyRecord]:
    staged = ResidencyRecord(
        key=_key(4),
        state=PageResidencyState.STAGED,
        staging_slot=9,
        fetch_epoch=7,
        version=3,
    )
    victim = ResidencyRecord(
        key=_key(2),
        state=PageResidencyState.LOCAL_READY,
        local_block_id=11,
        version=5,
    )
    return staged, victim


def test_replacement_cas_accepts_matching_probationary_snapshot():
    staged, victim = _records()

    assert validate_replacement_cas(
        _transaction(),
        staged,
        victim,
        victim_probationary=True,
        victim_protected=False,
        victim_pinned=False,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"staged_version": 4},
        {"staged_fetch_epoch": 8},
        {"victim_version": 6},
        {"target_block_id": 12},
    ],
)
def test_replacement_cas_rejects_stale_or_changed_snapshot(changes):
    staged, victim = _records()
    values = {
        "staged_key": _key(4),
        "staged_version": 3,
        "staged_fetch_epoch": 7,
        "victim_key": _key(2),
        "victim_version": 5,
        "victim_fetch_epoch": None,
        "target_block_id": 11,
    }
    values.update(changes)
    transaction = ReplacementTransactionKey(**values)

    assert not validate_replacement_cas(
        transaction,
        staged,
        victim,
        victim_probationary=True,
        victim_protected=False,
        victim_pinned=False,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"victim_probationary": False},
        {"victim_protected": True},
        {"victim_pinned": True},
        {"victim_selected": True},
    ],
)
def test_replacement_cas_rejects_ineligible_victim(kwargs):
    staged, victim = _records()
    values = {
        "victim_probationary": True,
        "victim_protected": False,
        "victim_pinned": False,
        "victim_selected": False,
    }
    values.update(kwargs)
    assert not validate_replacement_cas(
        _transaction(),
        staged,
        victim,
        **values,
    )


def test_transaction_phases_are_monotonic_and_terminal_operations_idempotent():
    transaction = ReplacementTransaction(_transaction())

    assert transaction.phase == ReplacementPhase.NEW
    assert transaction.prepare()
    assert not transaction.prepare()
    assert transaction.mark_backed_up()
    assert not transaction.mark_backed_up()
    assert transaction.mark_copied()
    assert not transaction.mark_copied()
    assert transaction.commit()
    assert not transaction.commit()
    with pytest.raises(RuntimeError):
        transaction.abort("too late")


def test_transaction_abort_is_idempotent():
    transaction = ReplacementTransaction(_transaction())

    assert transaction.abort("stale generation")
    assert not transaction.abort("duplicate abort")
    assert transaction.phase == ReplacementPhase.ABORTED
    assert transaction.abort_reason == "stale generation"
    with pytest.raises(RuntimeError):
        transaction.prepare()


def test_reservation_table_prevents_staged_victim_and_target_conflicts():
    table = ReplacementReservationTable()
    first = ReplacementTransaction(_transaction())
    table.reserve(first)

    conflict = ReplacementTransaction(
        ReplacementTransactionKey(
            staged_key=_key(5),
            staged_version=1,
            staged_fetch_epoch=2,
            victim_key=_key(2),
            victim_version=5,
            victim_fetch_epoch=None,
            target_block_id=11,
        )
    )
    with pytest.raises(ValueError, match="conflicts"):
        table.reserve(conflict)


def test_reservation_table_releases_only_terminal_transactions():
    table = ReplacementReservationTable()
    transaction = table.reserve(ReplacementTransaction(_transaction()))

    with pytest.raises(RuntimeError, match="NEW"):
        table.release(transaction.key)

    transaction.abort("test")
    assert table.release(transaction.key)
    assert table.get(transaction.key) is None
    assert table.active() == ()


def test_scratch_backup_and_restore_round_trip():
    arena = ReplacementScratchArena(
        num_slots=1,
        storage_block_size=2,
        payload_width=4,
    )
    persistent = torch.arange(2 * 2 * 4, dtype=torch.uint8).view(2, 2, 4)
    original = persistent.clone()
    transaction = ReplacementTransaction(_small_transaction())
    transaction.prepare()
    backup = arena.reserve(transaction, layer_name="layer.0")

    arena.backup(transaction, backup, persistent, layer_name="layer.0")
    assert transaction.phase == ReplacementPhase.BACKED_UP
    persistent[1].fill_(0)
    arena.restore(transaction, backup, persistent, layer_name="layer.0")
    assert torch.equal(persistent, original)

    transaction.mark_copied()
    transaction.abort("rollback")
    arena.release(transaction, backup)
    assert arena.free_slots == 1


def test_scratch_backup_rejects_wrong_layer_and_exhaustion():
    first = ReplacementTransaction(_small_transaction())
    first.prepare()
    arena = ReplacementScratchArena(
        num_slots=1,
        storage_block_size=2,
        payload_width=4,
    )
    persistent = torch.zeros((2, 2, 4), dtype=torch.uint8)
    backup = arena.reserve(first, layer_name="layer.0")
    with pytest.raises(ValueError, match="belongs to layer"):
        arena.backup(first, backup, persistent, layer_name="layer.1")

    second = ReplacementTransaction(
        ReplacementTransactionKey(
            staged_key=_key(5),
            staged_version=1,
            staged_fetch_epoch=2,
            victim_key=_key(3),
            victim_version=1,
            victim_fetch_epoch=None,
            target_block_id=10,
        )
    )
    second.prepare()
    with pytest.raises(RuntimeError, match="exhausted"):
        arena.reserve(second, layer_name="layer.0")


def test_scratch_release_requires_terminal_transaction():
    transaction = ReplacementTransaction(_transaction())
    transaction.prepare()
    arena = ReplacementScratchArena(
        num_slots=1,
        storage_block_size=2,
        payload_width=4,
    )
    backup = arena.reserve(transaction, layer_name="layer.0")

    with pytest.raises(RuntimeError, match="terminal"):
        arena.release(transaction, backup)


def test_scratch_accepts_equal_reconstructed_backup():
    arena = ReplacementScratchArena(
        num_slots=1, storage_block_size=2, payload_width=4
    )
    transaction = ReplacementTransaction(_small_transaction())
    transaction.prepare()
    backup = arena.reserve(transaction, layer_name="layer.0")
    assert arena.reserve(transaction, layer_name="layer.0") is backup
    equal = ScratchBackup(
        replace(transaction.key), backup.layer_name, backup.scratch_slot
    )
    assert equal == backup and equal is not backup
    persistent = torch.arange(16, dtype=torch.uint8).view(2, 2, 4)
    arena.backup(transaction, equal, persistent, layer_name="layer.0")
    transaction.abort("test")
    arena.release_many(((transaction, equal),))
    assert arena.free_slots == 1 and not arena.active_backups


@pytest.mark.parametrize(
    "invalid", ["transaction", "layer", "free-slot", "out-of-range"]
)
def test_scratch_slot_lookup_preserves_identity_checks(invalid):
    arena = ReplacementScratchArena(
        num_slots=2, storage_block_size=2, payload_width=4
    )
    transaction = ReplacementTransaction(_small_transaction())
    transaction.prepare()
    backup = arena.reserve(transaction, layer_name="layer.0")
    layer_name = "layer.0"
    if invalid == "transaction":
        transaction = ReplacementTransaction(
            replace(transaction.key, staged_version=99)
        )
    elif invalid == "layer":
        layer_name = "layer.1"
    else:
        backup = replace(backup, scratch_slot=1 if invalid == "free-slot" else 2)
    error = ValueError if invalid in ("transaction", "layer") else RuntimeError
    with pytest.raises(error):
        arena.backup(
            transaction, backup, torch.zeros((2, 2, 4), dtype=torch.uint8),
            layer_name=layer_name,
        )
    assert arena.free_slots == 1 and len(arena.active_backups) == 1


def test_scratch_rejects_stale_backup_after_slot_reuse():
    arena = ReplacementScratchArena(
        num_slots=1, storage_block_size=2, payload_width=4
    )
    old = ReplacementTransaction(_small_transaction())
    old.prepare()
    stale = arena.reserve(old, layer_name="layer.0")
    old.abort("retired")
    arena.release(old, stale)
    current = ReplacementTransaction(replace(old.key, staged_version=99))
    current.prepare()
    active = arena.reserve(current, layer_name="layer.0")
    assert active.scratch_slot == stale.scratch_slot
    with pytest.raises(RuntimeError, match="not actively reserved"):
        arena.release(old, stale)
    assert arena.free_slots == 0 and arena.active_backups == (active,)


@pytest.mark.parametrize("duplicate", [False, True])
def test_scratch_release_many_stops_after_successful_prefix(duplicate):
    arena = ReplacementScratchArena(
        num_slots=3, storage_block_size=2, payload_width=4
    )
    pairs = []
    for i in range(3):
        transaction = ReplacementTransaction(
            replace(_small_transaction(), staged_version=i)
        )
        transaction.prepare()
        backup = arena.reserve(transaction, layer_name="layer.0")
        if i != 1 or duplicate:
            transaction.abort("test")
        pairs.append((transaction, backup))
    entries = [pairs[0], pairs[0], pairs[2]] if duplicate else pairs
    message = "not actively reserved" if duplicate else "terminal"
    with pytest.raises(RuntimeError, match=message):
        arena.release_many(entries)
    assert arena.free_slots == 1
    assert arena.active_backups == tuple(backup for _, backup in pairs[1:])


def test_scratch_release_many_requires_backing_buffer():
    arena = ReplacementScratchArena(
        num_slots=1, storage_block_size=2, payload_width=4, allocate=False
    )
    transaction = ReplacementTransaction(_small_transaction())
    transaction.prepare()
    backup = arena.reserve(transaction, layer_name="layer.0")
    transaction.abort("test")
    with pytest.raises(RuntimeError, match="no backing buffer"):
        arena.release_many(((transaction, backup),))
    assert arena.free_slots == 0 and arena.active_backups == (backup,)


def test_scratch_heap_preserves_smallest_free_slot_order():
    arena = ReplacementScratchArena(
        num_slots=5, storage_block_size=2, payload_width=4
    )
    pairs = []
    for i in range(5):
        transaction = ReplacementTransaction(_small_transaction())
        transaction.prepare()
        backup = arena.reserve(transaction, layer_name=f"layer.{i}")
        assert backup.scratch_slot == i
        transaction.abort("test")
        pairs.append((transaction, backup))
    arena.release_many(pairs[i] for i in (3, 1, 4))
    slots = []
    for i in range(5, 8):
        transaction = ReplacementTransaction(_small_transaction())
        transaction.prepare()
        slots.append(arena.reserve(transaction, layer_name=f"layer.{i}").scratch_slot)
    assert slots == [1, 3, 4]
    assert arena.free_slots == 0
    assert len({backup.scratch_slot for backup in arena.active_backups}) == 5


def test_scratch_concurrent_release_validates_under_lock(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    arena = ReplacementScratchArena(
        num_slots=1, storage_block_size=2, payload_width=4
    )
    transaction = ReplacementTransaction(_small_transaction())
    transaction.prepare()
    backup = arena.reserve(transaction, layer_name="layer.0")
    transaction.abort("test")
    validate = arena._validate_backup

    def locked_validate(*args, **kwargs):
        assert arena._lock._is_owned()
        return validate(*args, **kwargs)

    monkeypatch.setattr(arena, "_validate_backup", locked_validate)
    start = Barrier(2)

    def release():
        start.wait(timeout=5)
        try:
            arena.release(transaction, backup)
            return "released"
        except RuntimeError as error:
            assert "not actively reserved" in str(error)
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(release) for _ in range(2)]
        assert sorted(f.result(timeout=5) for f in futures) == ["rejected", "released"]
    assert arena.free_slots == 1 and not arena.active_backups


def test_worker_prepare_copy_and_abort_restores_victim_bytes():
    transaction = ReplacementTransaction(_small_transaction())
    scratch = ReplacementScratchArena(
        num_slots=1,
        storage_block_size=2,
        payload_width=4,
    )
    worker = ReplacementWorkerExecutor(scratch, layer_name="layer.0")
    source = torch.full((1, 2, 4), 9, dtype=torch.uint8)
    persistent = torch.arange(2 * 2 * 4, dtype=torch.uint8).view(2, 2, 4)
    original_victim = persistent[1].clone()

    worker.prepare(transaction, persistent)
    worker.copy_staged_page(transaction, source, 0, persistent)
    assert torch.equal(persistent[1], source[0])
    worker.abort(transaction, persistent)

    assert transaction.phase == ReplacementPhase.ABORTED
    assert torch.equal(persistent[1], original_victim)
    assert scratch.free_slots == 1


def test_worker_commit_releases_scratch_without_scheduler_mutation():
    transaction = ReplacementTransaction(_small_transaction())
    scratch = ReplacementScratchArena(
        num_slots=1,
        storage_block_size=2,
        payload_width=4,
    )
    worker = ReplacementWorkerExecutor(scratch, layer_name="layer.0")
    source = torch.full((1, 2, 4), 7, dtype=torch.uint8)
    persistent = torch.zeros((2, 2, 4), dtype=torch.uint8)

    worker.prepare(transaction, persistent)
    worker.copy_staged_page(transaction, source, 0, persistent)
    worker.commit(transaction)

    assert transaction.phase == ReplacementPhase.COMMITTED
    assert torch.equal(persistent[1], source[0])
    assert scratch.free_slots == 1


def test_worker_rejects_copy_before_backup():
    transaction = ReplacementTransaction(_small_transaction())
    scratch = ReplacementScratchArena(
        num_slots=1,
        storage_block_size=2,
        payload_width=4,
    )
    worker = ReplacementWorkerExecutor(scratch, layer_name="layer.0")
    source = torch.zeros((1, 2, 4), dtype=torch.uint8)
    persistent = torch.zeros((2, 2, 4), dtype=torch.uint8)

    with pytest.raises(RuntimeError, match="no scratch backup"):
        worker.copy_staged_page(transaction, source, 0, persistent)


def test_pending_writeback_registry_tracks_requests():
    """A request's terminal notification keys off the live registry."""
    from vllm.v1.unified_kv.replacement import (
        pending_writeback_request_ids,
        register_pending_coordinator,
    )

    scratch = ReplacementScratchArena(
        num_slots=1, storage_block_size=2, payload_width=4
    )
    coordinator = PendingRemapCoordinator(scratch)
    register_pending_coordinator(coordinator)
    persistent = torch.arange(2 * 2 * 4, dtype=torch.uint8).view(2, 2, 4)
    staging = torch.full_like(persistent, 99)

    assert "request" not in pending_writeback_request_ids()
    coordinator.reserve_and_overwrite(
        _pending_key(),
        source_cache=staging,
        source_slot=0,
        persistent_cache=persistent,
        required_fetch_seq=8,
        writeback_seq=9,
        on_commit=lambda item: None,
    )
    assert "request" in pending_writeback_request_ids()
    coordinator.complete(_pending_key())
    assert "request" not in pending_writeback_request_ids()


def test_drain_waits_and_raises_after_bounded_wait_expiry():
    """An incomplete writeback must fault, never continue with a stale map."""
    scratch = ReplacementScratchArena(
        num_slots=1, storage_block_size=2, payload_width=4
    )
    coordinator = PendingRemapCoordinator(scratch)
    persistent = torch.arange(2 * 2 * 4, dtype=torch.uint8).view(2, 2, 4)
    staging = torch.full_like(persistent, 99)
    coordinator.reserve_and_overwrite(
        _pending_key(),
        source_cache=staging,
        source_slot=0,
        persistent_cache=persistent,
        required_fetch_seq=8,
        writeback_seq=9,
        on_commit=lambda item: None,
    )

    # No wait callable: the boundary defers to the next layer use.
    coordinator.drain(poll=lambda: ())
    assert coordinator.has_pending

    # A bounded wait that never observes completion is terminal.
    with pytest.raises(RuntimeError, match="did not complete"):
        coordinator.drain(poll=lambda: (), wait=lambda: None, timeout_s=0.0)
    assert coordinator.bounded_wait_count == 1
    assert coordinator.has_pending


def test_drain_commits_completion_delayed_across_steps():
    """A completion observed several decode steps later commits normally."""
    scratch = ReplacementScratchArena(
        num_slots=1, storage_block_size=2, payload_width=4
    )
    coordinator = PendingRemapCoordinator(scratch)
    persistent = torch.arange(2 * 2 * 4, dtype=torch.uint8).view(2, 2, 4)
    staging = torch.full_like(persistent, 99)
    commits: list[int] = []
    coordinator.reserve_and_overwrite(
        _pending_key(),
        source_cache=staging,
        source_slot=0,
        persistent_cache=persistent,
        required_fetch_seq=8,
        writeback_seq=9,
        on_commit=lambda item: commits.append(item.key.incoming_page_id),
    )

    # Steps pass with no completion; the remap stays pending and pinned.
    for _ in range(3):
        coordinator.drain(poll=lambda: ())
    assert commits == []
    assert coordinator.has_pending

    coordinator.drain(poll=lambda: ((_pending_key(), True),))
    assert commits == [4]
    assert not coordinator.has_pending
    assert scratch.free_slots == 1


def test_missing_staged_page_leaves_victim_untouched():
    """A failed capture leaves B_D with Y and generates no writeback."""
    persistent = torch.arange(2 * 2 * 4, dtype=torch.uint8).view(2, 2, 4)
    original = persistent.clone()
    staging = torch.full_like(persistent, 99)
    scratch = ReplacementScratchArena(
        num_slots=1, storage_block_size=2, payload_width=4
    )
    coordinator = PendingRemapCoordinator(scratch)

    with pytest.raises(ValueError, match="source_slot"):
        coordinator.reserve_and_overwrite(
            _pending_key(),
            source_cache=staging,
            source_slot=7,  # outside the staging cache
            persistent_cache=persistent,
            required_fetch_seq=1,
            writeback_seq=2,
            on_commit=lambda _: pytest.fail("commit callback must not run"),
        )
    assert torch.equal(persistent, original)
    assert coordinator.pending == ()
    assert scratch.free_slots == 1
