# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Transaction and scratch primitives for Unified KV victim replacement.

The transaction model is CPU-only, while :class:`ReplacementScratchArena`
provides an isolated tensor for victim capture and rollback tests.  The
pending-remap coordinator is deliberately callback-driven so CUDA transport
implementations can publish completion without introducing host RPCs into the
decode path.
"""

from __future__ import annotations

import time
import weakref
from collections.abc import Callable, Sequence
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


class PendingRemapPhase(IntEnum):
    """Lifecycle of a decode remap after its D block was overwritten."""

    PREPARED = 0
    OVERWRITTEN = 1
    P_COMMITTED = 2
    COMMITTED = 3
    ABORTED = 4


@dataclass(frozen=True, slots=True)
class PendingRemapKey:
    """Stable identity of one worker-side remap."""

    request_id: str
    request_generation: int
    layer_name: str
    group_idx: int
    incoming_page_id: int
    victim_page_id: int
    target_block_id: int

    def __post_init__(self) -> None:
        if not self.request_id or not self.layer_name:
            raise ValueError("request_id and layer_name must be non-empty")
        for name in (
            "request_generation",
            "group_idx",
            "incoming_page_id",
            "victim_page_id",
            "target_block_id",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.incoming_page_id == self.victim_page_id:
            raise ValueError("incoming and victim pages must differ")


@dataclass
class PendingRemap:
    """One reserved remap whose D-side commit awaits producer completion."""

    key: PendingRemapKey
    scratch_slot: int
    required_fetch_seq: int
    writeback_seq: int
    phase: PendingRemapPhase = PendingRemapPhase.PREPARED
    on_commit: Callable[[PendingRemap], None] | None = None
    on_abort: Callable[[PendingRemap], None] | None = None
    persistent_cache: torch.Tensor | None = None


class PendingRemapCoordinator:
    """Bounded D-side pending-remap state machine.

    The coordinator owns the ordering boundary between payload movement and
    logical block-table publication.  It captures the victim before replacing
    the D block, exposes the victim only through a reserved scratch slot, and
    invokes the caller's commit callback only after the producer reports that
    the writeback completed.  A missing completion therefore leaves the victim
    pinned rather than silently committing stale state.
    """

    def __init__(
        self,
        scratch: ReplacementScratchArena,
        *,
        max_pending: int | None = None,
    ) -> None:
        self.scratch = scratch
        self.max_pending = (
            scratch.num_slots if max_pending is None else int(max_pending)
        )
        if self.max_pending <= 0:
            raise ValueError("max_pending must be positive")
        self._pending: dict[PendingRemapKey, PendingRemap] = {}
        self._backups: dict[PendingRemapKey, ScratchBackup] = {}
        self._transactions: dict[PendingRemapKey, ReplacementTransaction] = {}
        self._descriptor_keys: dict[tuple[int, int], tuple[PendingRemapKey, ...]] = {}
        self._lock = RLock()
        self.transient_fallbacks = 0
        self.bounded_wait_count = 0
        self.bounded_wait_time_ns = 0
        self.committed_writebacks = 0

    @property
    def pending(self) -> tuple[PendingRemap, ...]:
        with self._lock:
            return tuple(self._pending.values())

    @property
    def pending_request_ids(self) -> frozenset[str]:
        with self._lock:
            return frozenset(item.key.request_id for item in self._pending.values())

    @property
    def pinned_page_keys(self) -> frozenset[tuple[str, int, str, int, int]]:
        with self._lock:
            keys: set[tuple[str, int, str, int, int]] = set()
            for item in self._pending.values():
                # The victim is pinned because its only copy lives in scratch;
                # the incoming page is pinned because re-planning it with a
                # different victim would publish a second descriptor that the
                # producer's expected-old validation must reject.
                keys.add(
                    (
                        item.key.request_id,
                        item.key.request_generation,
                        item.key.layer_name,
                        item.key.group_idx,
                        item.key.victim_page_id,
                    )
                )
                keys.add(
                    (
                        item.key.request_id,
                        item.key.request_generation,
                        item.key.layer_name,
                        item.key.group_idx,
                        item.key.incoming_page_id,
                    )
                )
            return frozenset(keys)

    def register_descriptor(
        self,
        descriptor_slot: int,
        writeback_seq: int,
        keys: Sequence[PendingRemapKey],
    ) -> None:
        """Associate one producer descriptor with its pending remaps."""
        with self._lock:
            identity = (int(descriptor_slot), int(writeback_seq))
            if identity in self._descriptor_keys:
                raise RuntimeError("writeback descriptor is already registered")
            self._descriptor_keys[identity] = tuple(keys)

    def take_descriptor_keys(
        self,
        descriptor_slot: int,
        writeback_seq: int,
    ) -> tuple[PendingRemapKey, ...]:
        """Remove and return remaps associated with a completed descriptor."""
        with self._lock:
            return self._descriptor_keys.pop(
                (int(descriptor_slot), int(writeback_seq)), ()
            )

    def descriptor_snapshot(self) -> dict[tuple[int, int], int]:
        """Registered (slot, writeback_seq) -> key count, for stall dumps."""
        with self._lock:
            return {
                identity: len(keys) for identity, keys in self._descriptor_keys.items()
            }

    def reserve(
        self,
        key: PendingRemapKey,
        *,
        required_fetch_seq: int,
        writeback_seq: int,
        on_commit: Callable[[PendingRemap], None],
        on_abort: Callable[[PendingRemap], None] | None = None,
    ) -> PendingRemap | None:
        """Book one pending remap without enqueueing any device copy.

        Host-only. The caller must subsequently call
        :meth:`bind_pending_source` to obtain the deferred copy thunks and
        run them (backup first, then overwrite — they touch the same block)
        before publishing the descriptor. Returning None is the designed
        transient fallback (too many pending remaps).

        ``on_commit`` must patch the D block table and commit the worker LRU.
        It is intentionally not called until :meth:`complete` receives the
        producer completion for this remap.
        """
        if required_fetch_seq < 0 or writeback_seq < 0:
            raise ValueError("writeback sequences must be non-negative")
        with self._lock:
            if key in self._pending:
                raise RuntimeError("pending remap is already reserved")
            if len(self._pending) >= self.max_pending:
                self.transient_fallbacks += 1
                return None
            transaction = ReplacementTransaction(
                ReplacementTransactionKey(
                    staged_key=ResidencyKey(
                        key.group_idx,
                        key.request_id,
                        key.incoming_page_id,
                        key.request_generation,
                    ),
                    staged_version=0,
                    staged_fetch_epoch=required_fetch_seq,
                    victim_key=ResidencyKey(
                        key.group_idx,
                        key.request_id,
                        key.victim_page_id,
                        key.request_generation,
                    ),
                    victim_version=0,
                    victim_fetch_epoch=None,
                    target_block_id=key.target_block_id,
                )
            )
            transaction.prepare()
            backup = self.scratch.reserve(transaction, layer_name=key.layer_name)
            item = PendingRemap(
                key=key,
                scratch_slot=backup.scratch_slot,
                required_fetch_seq=required_fetch_seq,
                writeback_seq=writeback_seq,
                phase=PendingRemapPhase.OVERWRITTEN,
                persistent_cache=None,
            )
            self._pending[key] = item
            self._backups[key] = backup
            self._transactions[key] = transaction
            item.on_commit = on_commit
            item.on_abort = on_abort
            return item

    def bind_pending_source(
        self,
        key: PendingRemapKey,
        *,
        source_cache: torch.Tensor,
        source_slot: int,
        persistent_cache: torch.Tensor,
    ) -> tuple[Callable[[], None], Callable[[], None]]:
        """Attach the staged source to a reserved remap.

        Returns the deferred ``(backup_victim, overwrite)`` thunks with the
        overwrite actually enqueued; the caller runs them (in order) either
        inline or on the background copy worker before publishing.
        """
        with self._lock:
            item = self._pending.get(key)
            if item is None:
                raise KeyError(f"unknown pending remap {key!r}")
            if item.persistent_cache is not None:
                raise RuntimeError("pending remap source is already bound")
            self._validate_source(source_cache, source_slot)
            item.persistent_cache = persistent_cache
            transaction = self._transactions[key]
            backup = self._backups[key]

            def backup_victim() -> None:
                self.scratch.backup(
                    transaction,
                    backup,
                    persistent_cache,
                    layer_name=key.layer_name,
                )

            def overwrite_victim() -> None:
                persistent_cache[key.target_block_id].copy_(
                    source_cache[source_slot],
                    non_blocking=True,
                )
                transaction.mark_copied()

            return backup_victim, overwrite_victim

    def reserve_and_overwrite(
        self,
        key: PendingRemapKey,
        *,
        source_cache: torch.Tensor,
        source_slot: int,
        persistent_cache: torch.Tensor,
        required_fetch_seq: int,
        writeback_seq: int,
        on_commit: Callable[[PendingRemap], None],
        on_abort: Callable[[PendingRemap], None] | None = None,
    ) -> PendingRemap | None:
        """Capture Y, overwrite B_D with X, and reserve the remap.

        Synchronous composition of :meth:`reserve` + :meth:`bind_pending_source`
        with inline copy execution — the historical behaviour, kept for the
        synchronous (non-background) path and for tests.

        ``on_commit`` must patch the D block table and commit the worker LRU.
        It is intentionally not called until :meth:`complete` receives the
        producer completion for this remap.
        """
        reserved = self.reserve(
            key,
            required_fetch_seq=required_fetch_seq,
            writeback_seq=writeback_seq,
            on_commit=on_commit,
            on_abort=on_abort,
        )
        if reserved is None:
            return None
        item = reserved
        try:
            backup_victim, overwrite_victim = self.bind_pending_source(
                key,
                source_cache=source_cache,
                source_slot=source_slot,
                persistent_cache=persistent_cache,
            )
            backup_victim()
            overwrite_victim()
        except Exception:
            transaction = self._transactions.get(key)
            if transaction is not None:
                transaction.abort("pending remap overwrite failed")
                backup = self._backups.get(key)
                if backup is not None:
                    self.scratch.release(transaction, backup)
            self._discard(key)
            raise
        return item

    def _discard(self, key: PendingRemapKey) -> None:
        """Drop one pending remap's bookkeeping (lock-taking)."""
        with self._lock:
            self._pending.pop(key, None)
            self._backups.pop(key, None)
            self._transactions.pop(key, None)

    def complete(self, key: PendingRemapKey, *, success: bool = True) -> None:
        """Apply or abort one producer completion, idempotently."""
        with self._lock:
            item = self._pending.get(key)
            if item is None:
                raise KeyError(f"unknown pending remap {key!r}")
            if item.phase == PendingRemapPhase.COMMITTED:
                return
            if item.phase == PendingRemapPhase.ABORTED:
                return
            backup = self._backups[key]
            if not success:
                item.phase = PendingRemapPhase.ABORTED
                callback = item.on_abort
                if callback is not None:
                    callback(item)
                transaction = self._transactions[key]
                # The D block was already overwritten before this state was
                # published. Restoring the victim here would expose Y under
                # the stale D mapping while P may have already observed the
                # descriptor. Post-overwrite faults are terminal; retain the
                # caller's abort path as the authority for request teardown.
                transaction.abort("producer writeback failed")
                self.scratch.release(transaction, backup)
                del self._pending[key]
                del self._backups[key]
                del self._transactions[key]
                return
            item.phase = PendingRemapPhase.P_COMMITTED
            if item.on_commit is None:
                raise RuntimeError("pending remap has no commit callback")
            item.on_commit(item)
            mirror = _ARCHIVE_SOURCE_MIRRORS.get(key.request_id)
            if (
                mirror is not None
                and mirror.request_generation == key.request_generation
            ):
                mirror.complete_swap(
                    key.layer_name,
                    key.incoming_page_id,
                    key.victim_page_id,
                    item.writeback_seq,
                    request_generation=key.request_generation,
                )
            item.phase = PendingRemapPhase.COMMITTED
            self.committed_writebacks += 1
            import os as _os

            if _os.environ.get("UNIFIED_KV_WB_TRACE"):
                import json as _json
                import time as _time

                with open(
                    _os.environ["UNIFIED_KV_WB_TRACE"], "a", encoding="utf-8"
                ) as _out:
                    _out.write(
                        _json.dumps(
                            {
                                "ts": _time.time(),
                                "kind": "commit",
                                "layer": item.key.layer_name,
                                "req": item.key.request_id,
                                "pid": _os.getpid(),
                                "gen": item.key.request_generation,
                                "victim": item.key.victim_page_id,
                                "incoming": item.key.incoming_page_id,
                                "target": item.key.target_block_id,
                                "seq": item.writeback_seq,
                            },
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
            transaction = self._transactions[key]
            transaction.commit()
            self.scratch.release(transaction, backup)
            del self._pending[key]
            del self._backups[key]
            del self._transactions[key]

    @property
    def has_pending(self) -> bool:
        with self._lock:
            return bool(self._pending)

    def drain(
        self,
        *,
        poll: Callable[[], Sequence[tuple[PendingRemapKey, bool]]],
        wait: Callable[[], None] | None = None,
        timeout_s: float = 2.0,
        layer_name: str | None = None,
    ) -> None:
        """Retire completed remaps, optionally bounded-waiting on one layer.

        A layer with unresolved remaps must not be planned or executed again:
        its block table still maps the victim while the block already holds
        the incoming page. The bounded wait is expected to be zero-duration in
        steady state; expiry is a terminal writeback fault, not a reason to
        continue with stale mappings.

        With ``layer_name`` the wait applies only to that layer's pending
        remaps — the per-layer barrier. Pages are per-layer namespaces, so a
        pending remap of layer k never blocks layer j's detect or attention;
        completed remaps of ANY layer are still retired opportunistically.
        Without it, the wait covers every pending remap (the historical
        global barrier).
        """

        def _blocked() -> bool:
            with self._lock:
                if layer_name is None:
                    return bool(self._pending)
                return any(
                    key.layer_name == layer_name for key in self._pending
                )

        completed = tuple(poll())
        for key, success in completed:
            self.complete(key, success=bool(success))
        if not _blocked():
            return
        if wait is None:
            return
        start = time.monotonic_ns()
        self.bounded_wait_count += 1
        deadline = start + int(timeout_s * 1e9)
        try:
            while _blocked():
                wait()
                for key, success in tuple(poll()):
                    self.complete(key, success=bool(success))
                if not _blocked():
                    break
                if time.monotonic_ns() >= deadline:
                    with self._lock:
                        stuck = [
                            key
                            for key in self._pending
                            if layer_name is None
                            or key.layer_name == layer_name
                        ]
                    raise RuntimeError(
                        "Unified KV writebacks did not complete within the "
                        f"bounded wait ({timeout_s}s); "
                        f"{len(stuck)} remap(s) still pending for "
                        f"layer={layer_name!r}"
                    )
                time.sleep(0)
        finally:
            self.bounded_wait_time_ns += time.monotonic_ns() - start

    def abort_all(self, *, reason: str = "pending remap aborted") -> None:
        """Restore every overwritten victim and release all reservations."""
        del reason
        for key in tuple(self._pending):
            self.complete(key, success=False)

    @staticmethod
    def _validate_source(source_cache: torch.Tensor, source_slot: int) -> None:
        if source_cache.ndim != 3:
            raise ValueError("source_cache must be [blocks, storage, payload]")
        if source_slot < 0 or source_slot >= source_cache.shape[0]:
            raise ValueError("source_slot is outside source_cache")


# Live coordinators, tracked weakly so a request's terminal notification can be
# held until its writebacks have retired. Without this the producer could tear
# down the request's rows while a swap for it is still in flight.
_ACTIVE_COORDINATORS: list[weakref.ReferenceType[PendingRemapCoordinator]] = []
_ARCHIVE_SOURCE_MIRRORS: dict[str, object] = {}


def register_archive_source(request_id: str, mirror) -> None:
    previous = _ARCHIVE_SOURCE_MIRRORS.get(request_id)
    if previous is not None and previous is not mirror:
        if mirror.request_generation < previous.request_generation:
            mirror.invalidate("stale_registration")
            return
        previous.invalidate("replaced_registration")
        if mirror.request_generation == previous.request_generation:
            mirror.invalidate("duplicate_registration")
    _ARCHIVE_SOURCE_MIRRORS[request_id] = mirror


def release_archive_source(request_id: str) -> None:
    _ARCHIVE_SOURCE_MIRRORS.pop(request_id, None)


def invalidate_archive_sources(reason: str = "unmatched_writeback_descriptor") -> None:
    for mirror in _ARCHIVE_SOURCE_MIRRORS.values():
        mirror.invalidate(reason)


def register_pending_coordinator(coordinator: PendingRemapCoordinator) -> None:
    _ACTIVE_COORDINATORS.append(weakref.ref(coordinator))


def pending_writeback_request_ids() -> frozenset[str]:
    """Request ids with an unretired writeback in any live coordinator."""
    request_ids: set[str] = set()
    alive = []
    for reference in _ACTIVE_COORDINATORS:
        coordinator = reference()
        if coordinator is None:
            continue
        alive.append(reference)
        request_ids.update(coordinator.pending_request_ids)
    _ACTIVE_COORDINATORS[:] = alive
    return frozenset(request_ids)


def pending_writeback_metrics() -> dict[str, int]:
    """Aggregate acceptance-reporting counters across live coordinators."""
    totals = {
        "pending": 0,
        "committed": 0,
        "transient_fallbacks": 0,
        "bounded_wait_count": 0,
        "bounded_wait_time_ns": 0,
    }
    alive = []
    for reference in _ACTIVE_COORDINATORS:
        coordinator = reference()
        if coordinator is None:
            continue
        alive.append(reference)
        with coordinator._lock:
            totals["pending"] += len(coordinator._pending)
            totals["committed"] += coordinator.committed_writebacks
            totals["transient_fallbacks"] += coordinator.transient_fallbacks
            totals["bounded_wait_count"] += coordinator.bounded_wait_count
            totals["bounded_wait_time_ns"] += coordinator.bounded_wait_time_ns
    _ACTIVE_COORDINATORS[:] = alive
    return totals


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
        buffer: torch.Tensor | None = None,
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
        if buffer is not None:
            expected = (num_slots, storage_block_size, payload_width)
            if tuple(buffer.shape) != expected:
                raise ValueError(
                    f"buffer must have shape {expected}, got {tuple(buffer.shape)}"
                )
            if buffer.dtype != dtype:
                raise ValueError(f"buffer dtype {buffer.dtype} does not match {dtype}")
        self.buffer = (
            buffer
            if buffer is not None
            else (
                torch.empty(
                    (num_slots, storage_block_size, payload_width),
                    dtype=dtype,
                    device=device,
                )
                if allocate
                else None
            )
        )
        self._free_slots = list(range(num_slots))
        # Keyed by (transaction key, layer name): the same logical page can
        # be remapped concurrently in several layers under the per-layer
        # drain barrier (page namespaces are per-layer), and each layer's
        # backup is an independent scratch slot.
        self._backups: dict[tuple[ReplacementTransactionKey, str], ScratchBackup] = {}
        self._slot_to_key: dict[int, tuple[ReplacementTransactionKey, str]] = {}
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
        key = (transaction.key, layer_name)
        with self._lock:
            existing = self._backups.get(key)
            if existing is not None:
                return existing
            if not self._free_slots:
                raise RuntimeError("replacement scratch arena is exhausted")
            slot = self._free_slots.pop(0)
            backup = ScratchBackup(transaction.key, layer_name, slot)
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
        if self._backups.get((transaction.key, layer_name)) != backup:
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
            self._backups.pop((transaction.key, backup.layer_name), None)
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


@dataclass(frozen=True, slots=True)
class ShadowWritebackEntry:
    """One scratch-backed remap in the shadow writeback protocol."""

    transaction_key: ReplacementTransactionKey
    layer_name: str
    scratch_slot: int
    required_fetch_seq: int
    writeback_seq: int

    def __post_init__(self) -> None:
        if not self.layer_name:
            raise ValueError("layer_name must be non-empty")
        if self.scratch_slot < 0:
            raise ValueError("scratch_slot must be non-negative")
        if self.required_fetch_seq < 0 or self.writeback_seq < 0:
            raise ValueError("writeback sequences must be non-negative")


@dataclass(frozen=True, slots=True)
class ShadowWritebackDescriptor:
    """A bounded descriptor record published to the producer shadow path."""

    descriptor_slot: int
    entries: tuple[ShadowWritebackEntry, ...]
    ready: bool = False


@dataclass(frozen=True, slots=True)
class ShadowWritebackReservation:
    """Resources reserved before any victim bytes are captured."""

    descriptor_slot: int
    transactions: tuple[ReplacementTransaction, ...]
    backups: tuple[ScratchBackup, ...]


@dataclass(frozen=True, slots=True)
class WritebackRegionGeometry:
    """Byte layout for one bounded descriptor/scratch transport."""

    descriptor_slots: int
    entries_per_descriptor: int
    scratch_pages: int
    descriptor_bytes: int
    scratch_page_bytes: int
    control_bytes: int = 0

    def __post_init__(self) -> None:
        for name in (
            "descriptor_slots",
            "entries_per_descriptor",
            "scratch_pages",
            "descriptor_bytes",
            "scratch_page_bytes",
            "control_bytes",
        ):
            value = getattr(self, name)
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.descriptor_slots <= 0:
            raise ValueError("descriptor_slots must be positive")
        if self.entries_per_descriptor <= 0:
            raise ValueError("entries_per_descriptor must be positive")
        if self.scratch_pages <= 0:
            raise ValueError("scratch_pages must be positive")
        if self.descriptor_bytes <= 0 or self.scratch_page_bytes <= 0:
            raise ValueError("descriptor and scratch bytes must be positive")
        if self.entries_per_descriptor > self.scratch_pages:
            raise ValueError("entries_per_descriptor exceeds scratch_pages")

    @property
    def descriptor_region_bytes(self) -> int:
        return self.descriptor_slots * self.descriptor_bytes

    @property
    def scratch_region_bytes(self) -> int:
        return self.scratch_pages * self.scratch_page_bytes

    @property
    def total_bytes(self) -> int:
        return (
            self.descriptor_region_bytes
            + self.scratch_region_bytes
            + self.control_bytes
        )


class ShadowWritebackTransport:
    """CPU-testable bounded shadow writeback transport.

    The transport models the ordering contract for Phase 2 without modifying
    a live D block table or producer packed cache. Victims are captured into
    reserved scratch before a descriptor is published. The producer-side
    consumer copies those bytes into a dedicated verification buffer only
    after the required fetch sequence has completed.
    """

    def __init__(
        self,
        scratch: ReplacementScratchArena,
        *,
        descriptor_slots: int,
        entries_per_descriptor: int,
        descriptor_bytes: int = 1,
        scratch_page_bytes: int | None = None,
        control_bytes: int = 0,
    ) -> None:
        if descriptor_slots <= 0:
            raise ValueError("descriptor_slots must be positive")
        if entries_per_descriptor <= 0:
            raise ValueError("entries_per_descriptor must be positive")
        if entries_per_descriptor > scratch.num_slots:
            raise ValueError("entries_per_descriptor exceeds scratch capacity")
        if scratch_page_bytes is None:
            scratch_page_bytes = scratch.storage_block_size * scratch.payload_width
        self.geometry = WritebackRegionGeometry(
            descriptor_slots=descriptor_slots,
            entries_per_descriptor=entries_per_descriptor,
            scratch_pages=scratch.num_slots,
            descriptor_bytes=descriptor_bytes,
            scratch_page_bytes=scratch_page_bytes,
            control_bytes=control_bytes,
        )
        self.scratch = scratch
        self.descriptor_slots = descriptor_slots
        self.entries_per_descriptor = entries_per_descriptor
        self._free_descriptors = list(range(descriptor_slots))
        self._reservations: dict[int, ShadowWritebackReservation] = {}
        self._published: dict[int, ShadowWritebackDescriptor] = {}
        self._retired: set[int] = set()
        self._last_published_writeback_seq = -1
        self.transient_fallbacks = 0
        self._lock = RLock()

    @property
    def free_descriptor_slots(self) -> int:
        return len(self._free_descriptors)

    @property
    def pending_descriptors(self) -> tuple[ShadowWritebackDescriptor, ...]:
        with self._lock:
            return tuple(self._published.values())

    @property
    def memory_bytes(self) -> int:
        """Return descriptor, scratch, and control-region bytes."""
        return self.geometry.total_bytes

    def try_reserve(
        self,
        transactions: Sequence[ReplacementTransaction],
        *,
        layer_name: str,
        persistent_cache: torch.Tensor,
    ) -> ShadowWritebackReservation | None:
        """Reserve descriptor and scratch capacity before victim capture."""
        if not transactions:
            raise ValueError("at least one transaction is required")
        if len(transactions) > self.entries_per_descriptor:
            self.transient_fallbacks += len(transactions)
            return None
        if self.free_descriptor_slots == 0 or self.scratch.free_slots < len(
            transactions
        ):
            self.transient_fallbacks += len(transactions)
            return None

        backups: list[ScratchBackup] = []
        descriptor_slot = self._free_descriptors.pop(0)
        prepared: list[ReplacementTransaction] = []
        try:
            for transaction in transactions:
                transaction.prepare()
                prepared.append(transaction)
                backup = self.scratch.reserve(transaction, layer_name=layer_name)
                self.scratch.backup(
                    transaction,
                    backup,
                    persistent_cache,
                    layer_name=layer_name,
                )
                backups.append(backup)
        except Exception:
            for transaction, backup in zip(prepared, backups, strict=False):
                if transaction.phase != ReplacementPhase.ABORTED:
                    transaction.abort("shadow reservation failed")
                self.scratch.release(transaction, backup)
            self._free_descriptors.append(descriptor_slot)
            self._free_descriptors.sort()
            raise

        reservation = ShadowWritebackReservation(
            descriptor_slot=descriptor_slot,
            transactions=tuple(transactions),
            backups=tuple(backups),
        )
        with self._lock:
            self._reservations[descriptor_slot] = reservation
        return reservation

    def publish(
        self,
        reservation: ShadowWritebackReservation,
        *,
        required_fetch_seq: int,
        writeback_seq: int,
    ) -> ShadowWritebackDescriptor:
        """Publish captured entries after the worker stream has ordered them."""
        if required_fetch_seq < 0 or writeback_seq < 0:
            raise ValueError("writeback sequences must be non-negative")
        if writeback_seq < required_fetch_seq:
            raise ValueError("writeback_seq must be at least required_fetch_seq")
        with self._lock:
            current = self._reservations.get(reservation.descriptor_slot)
            if current != reservation:
                raise RuntimeError("shadow reservation is not active")
            if reservation.descriptor_slot in self._published:
                raise RuntimeError("shadow descriptor is already published")
            if writeback_seq <= self._last_published_writeback_seq:
                raise ValueError("writeback_seq must increase monotonically")
            entries = tuple(
                ShadowWritebackEntry(
                    transaction_key=transaction.key,
                    layer_name=backup.layer_name,
                    scratch_slot=backup.scratch_slot,
                    required_fetch_seq=required_fetch_seq,
                    writeback_seq=writeback_seq,
                )
                for transaction, backup in zip(
                    reservation.transactions, reservation.backups, strict=True
                )
            )
            descriptor = ShadowWritebackDescriptor(
                descriptor_slot=reservation.descriptor_slot,
                entries=entries,
                ready=True,
            )
            self._published[descriptor.descriptor_slot] = descriptor
            self._last_published_writeback_seq = writeback_seq
            return descriptor

    def consume_ready(
        self,
        completed_fetch_seq: int,
        verification_cache: torch.Tensor,
    ) -> tuple[ShadowWritebackDescriptor, ...]:
        """Consume descriptors whose required fetch sequence has completed."""
        if completed_fetch_seq < 0:
            raise ValueError("completed_fetch_seq must be non-negative")
        self.scratch._validate_cache(verification_cache, "verification_cache")
        consumed: list[ShadowWritebackDescriptor] = []
        with self._lock:
            for descriptor in tuple(self._published.values()):
                if any(
                    entry.required_fetch_seq > completed_fetch_seq
                    for entry in descriptor.entries
                ):
                    continue
                for entry in descriptor.entries:
                    target = entry.transaction_key.target_block_id
                    if target >= verification_cache.shape[0]:
                        raise ValueError(
                            "writeback verification target exceeds cache capacity"
                        )
                    verification_cache[target].copy_(
                        self.scratch.buffer[entry.scratch_slot],
                        non_blocking=True,
                    )
                consumed.append(descriptor)
                del self._published[descriptor.descriptor_slot]
        return tuple(consumed)

    def retire(self, descriptor: ShadowWritebackDescriptor) -> None:
        """Release scratch and descriptor capacity after verification."""
        with self._lock:
            if descriptor.descriptor_slot in self._retired:
                return
            reservation = self._reservations.pop(descriptor.descriptor_slot, None)
            if reservation is None:
                raise RuntimeError("shadow descriptor reservation is missing")
            if descriptor.descriptor_slot in self._published:
                raise RuntimeError("cannot retire an unconsumed descriptor")
            for transaction, backup in zip(
                reservation.transactions, reservation.backups, strict=True
            ):
                transaction.abort("shadow writeback retired")
                self.scratch.release(transaction, backup)
            self._free_descriptors.append(descriptor.descriptor_slot)
            self._free_descriptors.sort()
            self._retired.add(descriptor.descriptor_slot)

    def abort(self, reservation: ShadowWritebackReservation) -> None:
        """Abort a reservation before publication and return its resources."""
        with self._lock:
            if reservation.descriptor_slot in self._published:
                raise RuntimeError("published shadow descriptor must be consumed first")
            active = self._reservations.pop(reservation.descriptor_slot, None)
            if active is None:
                return
            for transaction, backup in zip(
                active.transactions, active.backups, strict=True
            ):
                transaction.abort("shadow reservation aborted")
                self.scratch.release(transaction, backup)
            self._free_descriptors.append(active.descriptor_slot)
            self._free_descriptors.sort()
