# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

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
