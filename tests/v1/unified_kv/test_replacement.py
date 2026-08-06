# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.v1.unified_kv.replacement import (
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
