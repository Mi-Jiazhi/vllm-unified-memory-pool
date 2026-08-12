# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Transaction and scratch primitives for future Unified KV victim replacement.

The transaction model is CPU-only, while :class:`ReplacementScratchArena`
provides an isolated tensor for R2 backup/restore tests.  Neither is wired into
the production admission path yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from threading import RLock

import torch

from vllm.v1.unified_kv.residency import (
    PageResidencyState,
    ResidencyKey,
    ResidencyRecord,
)


class ReplacementPhase(IntEnum):
    """Monotonic phases of one victim replacement transaction."""

    NEW = 0
    PREPARED = 1
    BACKED_UP = 2
    COPIED = 3
    COMMITTED = 4
    ABORTED = 5


@dataclass(frozen=True, slots=True)
class ReplacementTransactionKey:
    """Identity and CAS inputs for one replacement attempt."""

    staged_key: ResidencyKey
    staged_version: int
    staged_fetch_epoch: int
    victim_key: ResidencyKey
    victim_version: int
    victim_fetch_epoch: int | None
    target_block_id: int

    def __post_init__(self) -> None:
        if self.staged_key == self.victim_key:
            raise ValueError("staged and victim pages must be different")
        for name, value in (
            ("staged_version", self.staged_version),
            ("staged_fetch_epoch", self.staged_fetch_epoch),
            ("victim_version", self.victim_version),
            ("target_block_id", self.target_block_id),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.victim_fetch_epoch is not None and (
            isinstance(self.victim_fetch_epoch, bool)
            or not isinstance(self.victim_fetch_epoch, int)
            or self.victim_fetch_epoch < 0
        ):
            raise ValueError(
                "victim_fetch_epoch must be None or a non-negative integer"
            )

    @classmethod
    def from_command(cls, command) -> ReplacementTransactionKey:
        """Build a transaction key from a victim admission command."""
        victim_request_id = getattr(command, "victim_request_id", None)
        victim_page = getattr(command, "victim_logical_page_id", None)
        victim_version = getattr(command, "victim_version", None)
        if victim_request_id is None or victim_page is None or victim_version is None:
            raise ValueError("command does not contain victim replacement metadata")
        return cls(
            staged_key=ResidencyKey(
                command.namespace_id,
                command.request_id,
                command.logical_page_id,
                command.request_generation,
            ),
            staged_version=command.staged_version,
            staged_fetch_epoch=command.staging_fetch_epoch,
            victim_key=ResidencyKey(
                command.namespace_id,
                victim_request_id,
                victim_page,
                getattr(command, "victim_request_generation", 0),
            ),
            victim_version=victim_version,
            victim_fetch_epoch=command.victim_fetch_epoch,
            target_block_id=command.target_block_id,
        )

    @classmethod
    def from_result(cls, result) -> ReplacementTransactionKey:
        """Build a transaction key from a worker result."""
        victim_request_id = getattr(result, "victim_request_id", None)
        victim_page = getattr(result, "victim_logical_page_id", None)
        victim_version = getattr(result, "victim_version", None)
        if victim_request_id is None or victim_page is None or victim_version is None:
            raise ValueError("result does not contain victim replacement metadata")
        return cls(
            staged_key=ResidencyKey(
                result.namespace_id,
                result.request_id,
                result.logical_page_id,
                result.request_generation,
            ),
            staged_version=result.staged_version,
            staged_fetch_epoch=result.fetch_epoch,
            victim_key=ResidencyKey(
                result.namespace_id,
                victim_request_id,
                victim_page,
                getattr(result, "victim_request_generation", 0),
            ),
            victim_version=victim_version,
            victim_fetch_epoch=result.victim_fetch_epoch,
            target_block_id=result.target_block_id,
        )


def validate_replacement_cas(
    transaction: ReplacementTransactionKey,
    staged: ResidencyRecord,
    victim: ResidencyRecord,
    *,
    victim_probationary: bool,
    victim_protected: bool,
    victim_pinned: bool,
    victim_selected: bool = False,
) -> bool:
    """Validate a replacement transaction against a CPU residency snapshot.

    The function has no side effects.  It is intended to run before prepare and
    again before commit, so a caller can reject a stale plan without mutating a
    block table or residency store.
    """
    if staged.key != transaction.staged_key:
        return False
    if victim.key != transaction.victim_key:
        return False
    if staged.state != PageResidencyState.STAGED:
        return False
    if staged.version != transaction.staged_version:
        return False
    if staged.fetch_epoch != transaction.staged_fetch_epoch:
        return False
    if victim.state != PageResidencyState.LOCAL_READY:
        return False
    if victim.version != transaction.victim_version:
        return False
    if victim.fetch_epoch != transaction.victim_fetch_epoch:
        return False
    if victim.local_block_id != transaction.target_block_id:
        return False
    if not victim_probationary or victim_protected or victim_pinned:
        return False
    return not victim_selected


class ReplacementTransaction:
    """A monotonic CPU transaction with idempotent terminal operations."""

    def __init__(self, key: ReplacementTransactionKey):
        self.key = key
        self.phase = ReplacementPhase.NEW
        self.abort_reason: str | None = None

    def prepare(self) -> bool:
        """Advance NEW to PREPARED, returning whether state changed."""
        if self.phase == ReplacementPhase.NEW:
            self.phase = ReplacementPhase.PREPARED
            return True
        if self.phase == ReplacementPhase.PREPARED:
            return False
        raise RuntimeError(f"cannot prepare transaction in {self.phase.name}")

    def mark_copied(self) -> bool:
        """Advance BACKED_UP to COPIED, returning whether state changed."""
        if self.phase == ReplacementPhase.BACKED_UP:
            self.phase = ReplacementPhase.COPIED
            return True
        if self.phase == ReplacementPhase.COPIED:
            return False
        raise RuntimeError(f"cannot mark copied in {self.phase.name}")

    def mark_backed_up(self) -> bool:
        """Advance PREPARED to BACKED_UP, returning whether state changed."""
        if self.phase == ReplacementPhase.PREPARED:
            self.phase = ReplacementPhase.BACKED_UP
            return True
        if self.phase == ReplacementPhase.BACKED_UP:
            return False
        raise RuntimeError(f"cannot back up transaction in {self.phase.name}")

    def commit(self) -> bool:
        """Advance COPIED to COMMITTED, returning whether state changed."""
        if self.phase == ReplacementPhase.COPIED:
            self.phase = ReplacementPhase.COMMITTED
            return True
        if self.phase == ReplacementPhase.COMMITTED:
            return False
        raise RuntimeError(f"cannot commit transaction in {self.phase.name}")

    def finalize(self) -> bool:
        """Finalize a scheduler-committed transaction."""
        return self.commit()

    def abort(self, reason: str) -> bool:
        """Abort a non-committed transaction, idempotently."""
        if not reason:
            raise ValueError("abort reason must be non-empty")
        if self.phase == ReplacementPhase.ABORTED:
            return False
        if self.phase == ReplacementPhase.COMMITTED:
            raise RuntimeError("cannot abort a committed transaction")
        self.phase = ReplacementPhase.ABORTED
        self.abort_reason = reason
        return True


@dataclass(frozen=True, slots=True)
class ReplacementStateSnapshot:
    """Scheduler-side snapshot required to undo a replacement commit."""

    staged_record: ResidencyRecord
    victim_record: ResidencyRecord
    staged_block: object
    victim_block: object
    staged_protected: bool
    staged_probationary: bool
    victim_protected: bool
    victim_probationary: bool


@dataclass(frozen=True, slots=True)
class ReplacementCommitResult:
    """Result of an atomic scheduler-side replacement commit."""

    transaction_key: ReplacementTransactionKey
    snapshot: ReplacementStateSnapshot


class ReplacementReservationTable:
    """Thread-safe reservation table for staged pages, victims, and targets."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._transactions: dict[ReplacementTransactionKey, ReplacementTransaction] = {}
        self._staged: dict[ResidencyKey, ReplacementTransactionKey] = {}
        self._victims: dict[ResidencyKey, ReplacementTransactionKey] = {}
        self._targets: dict[tuple[int, int], ReplacementTransactionKey] = {}

    def reserve(self, transaction: ReplacementTransaction) -> ReplacementTransaction:
        """Reserve all resources for a transaction or raise on conflict."""
        key = transaction.key
        target = (key.victim_key.namespace_id, key.target_block_id)
        with self._lock:
            if key in self._transactions:
                raise ValueError("replacement transaction is already reserved")
            conflicts = (
                self._staged.get(key.staged_key),
                self._victims.get(key.victim_key),
                self._targets.get(target),
            )
            if any(conflict is not None for conflict in conflicts):
                raise ValueError("replacement transaction reservation conflicts")
            self._transactions[key] = transaction
            self._staged[key.staged_key] = key
            self._victims[key.victim_key] = key
            self._targets[target] = key
            return transaction

    def get(self, key: ReplacementTransactionKey) -> ReplacementTransaction | None:
        """Return a reserved transaction, if present."""
        with self._lock:
            return self._transactions.get(key)

    def release(self, key: ReplacementTransactionKey) -> bool:
        """Release a terminal reservation and return whether it existed."""
        with self._lock:
            transaction = self._transactions.get(key)
            if transaction is None:
                return False
            if transaction.phase not in (
                ReplacementPhase.COMMITTED,
                ReplacementPhase.ABORTED,
            ):
                raise RuntimeError(
                    f"cannot release transaction in {transaction.phase.name}"
                )
            del self._transactions[key]
            self._staged.pop(key.staged_key, None)
            self._victims.pop(key.victim_key, None)
            self._targets.pop((key.victim_key.namespace_id, key.target_block_id), None)
            return True

    def active(self) -> tuple[ReplacementTransaction, ...]:
        """Return a stable snapshot of non-terminal reservations."""
        with self._lock:
            return tuple(
                transaction
                for transaction in self._transactions.values()
                if transaction.phase
                not in (ReplacementPhase.COMMITTED, ReplacementPhase.ABORTED)
            )


@dataclass(frozen=True, slots=True)
class ScratchBackup:
    """Ownership record for one victim page backup."""

    transaction_key: ReplacementTransactionKey
    layer_name: str
    scratch_slot: int

    def __post_init__(self) -> None:
        if not self.layer_name:
            raise ValueError("layer_name must be non-empty")
        if (
            isinstance(self.scratch_slot, bool)
            or not isinstance(self.scratch_slot, int)
            or self.scratch_slot < 0
        ):
            raise ValueError("scratch_slot must be a non-negative integer")


class ReplacementScratchArena:
    """A bounded tensor arena for victim backup and rollback.

    Scratch slots are not KV-cache block ids and are not exposed through any
    attention block table.  The arena is deliberately explicit about shape,
    layer, transaction, and terminal release so a later worker integration
    cannot silently back up or restore the wrong page.
    """

    def __init__(
        self,
        *,
        num_slots: int,
        storage_block_size: int,
        payload_width: int = 584,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.uint8,
        allocate: bool = True,
    ) -> None:
        for name, value in (
            ("num_slots", num_slots),
            ("storage_block_size", storage_block_size),
            ("payload_width", payload_width),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.num_slots = num_slots
        self.storage_block_size = storage_block_size
        self.payload_width = payload_width
        self.buffer = (
            torch.empty(
                (num_slots, storage_block_size, payload_width),
                dtype=dtype,
                device=device,
            )
            if allocate
            else None
        )
        self._free_slots = list(range(num_slots))
        self._backups: dict[ReplacementTransactionKey, ScratchBackup] = {}
        self._slot_to_key: dict[int, ReplacementTransactionKey] = {}
        self._lock = RLock()

    @property
    def free_slots(self) -> int:
        """Return the number of unreserved scratch slots."""
        return len(self._free_slots)

    @property
    def total_bytes(self) -> int:
        """Return the backing allocation size reserved by scratch storage."""
        return self.num_slots * self.storage_block_size * self.payload_width

    @property
    def active_backups(self) -> tuple[ScratchBackup, ...]:
        """Return a stable snapshot of reserved scratch slots."""
        with self._lock:
            return tuple(self._backups.values())

    def _validate_cache(self, cache: torch.Tensor, label: str) -> None:
        expected = (-1, self.storage_block_size, self.payload_width)
        if cache.ndim != 3 or tuple(cache.shape[1:]) != expected[1:]:
            raise ValueError(
                f"{label} must have shape [blocks, "
                f"{self.storage_block_size}, {self.payload_width}], got "
                f"{tuple(cache.shape)}."
            )
        if self.buffer is not None and cache.dtype != self.buffer.dtype:
            raise ValueError(
                f"{label} dtype {cache.dtype} does not match scratch dtype "
                f"{self.buffer.dtype}."
            )

    def reserve(
        self,
        transaction: ReplacementTransaction,
        *,
        layer_name: str,
    ) -> ScratchBackup:
        """Reserve one scratch slot for a prepared transaction."""
        if transaction.phase != ReplacementPhase.PREPARED:
            raise RuntimeError(
                "scratch backup requires a PREPARED transaction, got "
                f"{transaction.phase.name}"
            )
        key = transaction.key
        with self._lock:
            existing = self._backups.get(key)
            if existing is not None:
                if existing.layer_name != layer_name:
                    raise ValueError("transaction is reserved for another layer")
                return existing
            if not self._free_slots:
                raise RuntimeError("replacement scratch arena is exhausted")
            slot = self._free_slots.pop(0)
            backup = ScratchBackup(key, layer_name, slot)
            self._backups[key] = backup
            self._slot_to_key[slot] = key
            return backup

    def _validate_backup(
        self,
        transaction: ReplacementTransaction,
        backup: ScratchBackup,
        *,
        layer_name: str,
    ) -> None:
        if backup.transaction_key != transaction.key:
            raise ValueError("scratch backup belongs to another transaction")
        if backup.layer_name != layer_name:
            raise ValueError(
                f"scratch backup belongs to layer {backup.layer_name!r}, "
                f"not {layer_name!r}"
            )
        if self._backups.get(transaction.key) != backup:
            raise RuntimeError("scratch backup is not actively reserved")
        if self.buffer is None:
            raise RuntimeError("scratch arena has no backing buffer")

    def backup(
        self,
        transaction: ReplacementTransaction,
        backup: ScratchBackup,
        persistent_cache: torch.Tensor,
        *,
        layer_name: str,
    ) -> None:
        """Copy the victim page into scratch without changing cache metadata."""
        self._validate_backup(transaction, backup, layer_name=layer_name)
        self._validate_cache(persistent_cache, "persistent_cache")
        target_block_id = transaction.key.target_block_id
        if target_block_id >= persistent_cache.shape[0]:
            raise ValueError("victim target block exceeds persistent cache")
        self.buffer[backup.scratch_slot].copy_(
            persistent_cache[target_block_id],
            non_blocking=True,
        )
        transaction.mark_backed_up()

    def restore(
        self,
        transaction: ReplacementTransaction,
        backup: ScratchBackup,
        persistent_cache: torch.Tensor,
        *,
        layer_name: str,
    ) -> None:
        """Restore the victim page from scratch after a failed replacement."""
        self._validate_backup(transaction, backup, layer_name=layer_name)
        self._validate_cache(persistent_cache, "persistent_cache")
        target_block_id = transaction.key.target_block_id
        if target_block_id >= persistent_cache.shape[0]:
            raise ValueError("victim target block exceeds persistent cache")
        persistent_cache[target_block_id].copy_(
            self.buffer[backup.scratch_slot],
            non_blocking=True,
        )

    def release(
        self,
        transaction: ReplacementTransaction,
        backup: ScratchBackup,
    ) -> None:
        """Release a backup only after commit or abort."""
        self._validate_backup(transaction, backup, layer_name=backup.layer_name)
        if transaction.phase not in (
            ReplacementPhase.COMMITTED,
            ReplacementPhase.ABORTED,
        ):
            raise RuntimeError(
                "scratch backup can only be released after a terminal "
                f"transaction phase, got {transaction.phase.name}"
            )
        with self._lock:
            self._backups.pop(transaction.key, None)
            self._slot_to_key.pop(backup.scratch_slot, None)
            self._free_slots.append(backup.scratch_slot)
            self._free_slots.sort()


class ReplacementWorkerExecutor:
    """Execute the R3 worker-side backup/copy/abort protocol.

    The executor deliberately does not mutate scheduler block tables or
    residency state.  It owns only GPU/CPU page bytes and the scratch
    transaction phase; R4 supplies the scheduler-side commit coordinator.
    """

    def __init__(
        self,
        scratch: ReplacementScratchArena,
        *,
        layer_name: str,
    ) -> None:
        if not layer_name:
            raise ValueError("layer_name must be non-empty")
        self.scratch = scratch
        self.layer_name = layer_name
        self._backups: dict[ReplacementTransactionKey, ScratchBackup] = {}

    def prepare(
        self,
        transaction: ReplacementTransaction,
        persistent_cache: torch.Tensor,
    ) -> ScratchBackup:
        """Reserve scratch and back up the victim persistent page."""
        transaction.prepare()
        backup = self.scratch.reserve(transaction, layer_name=self.layer_name)
        try:
            self.scratch.backup(
                transaction,
                backup,
                persistent_cache,
                layer_name=self.layer_name,
            )
        except Exception:
            transaction.abort("victim backup failed")
            self.scratch.release(transaction, backup)
            raise
        self._backups[transaction.key] = backup
        return backup

    def copy_staged_page(
        self,
        transaction: ReplacementTransaction,
        source_cache: torch.Tensor,
        source_slot: int,
        persistent_cache: torch.Tensor,
    ) -> None:
        """Copy one staged page into the victim block after backup."""
        backup = self._backups.get(transaction.key)
        if backup is None:
            raise RuntimeError("replacement transaction has no scratch backup")
        if transaction.phase != ReplacementPhase.BACKED_UP:
            raise RuntimeError(
                "staged copy requires a BACKED_UP transaction, got "
                f"{transaction.phase.name}"
            )
        self.scratch._validate_cache(source_cache, "source_cache")
        self.scratch._validate_cache(persistent_cache, "persistent_cache")
        if (
            isinstance(source_slot, bool)
            or not isinstance(source_slot, int)
            or source_slot < 0
            or source_slot >= source_cache.shape[0]
        ):
            raise ValueError("source_slot is outside the staging cache")
        target_block_id = transaction.key.target_block_id
        if target_block_id >= persistent_cache.shape[0]:
            raise ValueError("victim target block exceeds persistent cache")
        persistent_cache[target_block_id].copy_(
            source_cache[source_slot],
            non_blocking=True,
        )
        transaction.mark_copied()

    def abort(
        self,
        transaction: ReplacementTransaction,
        persistent_cache: torch.Tensor,
    ) -> None:
        """Restore victim bytes and release scratch for an aborted transaction."""
        backup = self._backups.get(transaction.key)
        if backup is None:
            if transaction.phase != ReplacementPhase.ABORTED:
                transaction.abort("worker abort")
            return
        if transaction.phase in (
            ReplacementPhase.BACKED_UP,
            ReplacementPhase.COPIED,
        ):
            self.scratch.restore(
                transaction,
                backup,
                persistent_cache,
                layer_name=self.layer_name,
            )
        transaction.abort("worker abort")
        self.scratch.release(transaction, backup)
        self._backups.pop(transaction.key, None)

    def commit(self, transaction: ReplacementTransaction) -> None:
        """Finalize a copied transaction after scheduler commit."""
        backup = self._backups.get(transaction.key)
        if backup is None:
            raise RuntimeError("replacement transaction has no scratch backup")
        transaction.commit()
        self.scratch.release(transaction, backup)
        self._backups.pop(transaction.key, None)
