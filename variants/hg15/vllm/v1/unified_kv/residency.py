# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Backend-agnostic Unified KV page residency metadata."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from threading import RLock
from typing import Any

REMOTE_PAGE_BLOCK_ID = -1


class PageResidencyState(IntEnum):
    """Decode-side residency state for one logical KV page."""

    REMOTE = 0
    FETCHING = 1
    LOCAL_READY = 2
    EVICTING = 3
    STAGED = 4


@dataclass(frozen=True, slots=True)
class ResidencyKey:
    """Identity of a logical page in a request namespace."""

    namespace_id: int
    request_id: str
    logical_page_id: int
    request_generation: int = 0

    @classmethod
    def _unchecked(
        cls, namespace_id: int, request_id: str, logical_page_id: int
    ) -> ResidencyKey:
        key = _new(cls)
        _set_field(key, "namespace_id", namespace_id)
        _set_field(key, "request_id", request_id)
        _set_field(key, "logical_page_id", logical_page_id)
        _set_field(key, "request_generation", 0)
        return key


class ResidencyTransitionError(RuntimeError):
    """Raised when a residency compare-and-swap cannot be applied."""


_UNSET = object()
_new = object.__new__
_set_field = object.__setattr__


@dataclass(frozen=True, slots=True)
class ResidencyRecord:
    """Immutable state and payload for one logical page."""

    key: ResidencyKey
    state: PageResidencyState
    local_block_id: int | None = None
    staging_slot: int | None = None
    fetch_epoch: int | None = None
    version: int = 0
    last_reason: str = "init"

    @classmethod
    def _unchecked(
        cls,
        key: ResidencyKey,
        state: PageResidencyState,
        local_block_id: int | None,
        last_reason: str,
    ) -> ResidencyRecord:
        """Build an initial REMOTE or LOCAL_READY record the caller validated."""
        record = _new(cls)
        _set_field(record, "key", key)
        _set_field(record, "state", state)
        _set_field(record, "local_block_id", local_block_id)
        _set_field(record, "staging_slot", None)
        _set_field(record, "fetch_epoch", None)
        _set_field(record, "version", 0)
        _set_field(record, "last_reason", last_reason)
        return record

    def __post_init__(self) -> None:
        try:
            state = PageResidencyState(self.state)
        except ValueError as exc:
            raise ValueError(f"unknown residency state: {self.state!r}") from exc
        object.__setattr__(self, "state", state)
        if state in (
            PageResidencyState.REMOTE,
            PageResidencyState.STAGED,
            PageResidencyState.FETCHING,
        ):
            if state == PageResidencyState.REMOTE:
                if self.local_block_id is not None or self.staging_slot is not None:
                    raise ValueError(
                        "REMOTE pages cannot carry local or staging payload"
                    )
            elif self.staging_slot is None or self.fetch_epoch is None:
                raise ValueError(
                    f"{state.name} pages require staging_slot and fetch_epoch"
                )
            if self.local_block_id is not None:
                raise ValueError(f"{state.name} pages cannot carry local payload")
        elif state == PageResidencyState.LOCAL_READY:
            if self.local_block_id is None or self.staging_slot is not None:
                raise ValueError(
                    "LOCAL_READY pages require local_block_id and no staging_slot"
                )
        elif state == PageResidencyState.EVICTING:
            if self.local_block_id is None or self.staging_slot is not None:
                raise ValueError(
                    "EVICTING pages require local_block_id and no staging_slot"
                )


_INITIAL_STATES = frozenset((PageResidencyState.REMOTE, PageResidencyState.LOCAL_READY))
# Batches below this size create records eagerly: a decode step grows a table
# by a page or two, and every segment adds a range test to absent-page lookups.
_LAZY_MIN_PAGES = 64


def _initial_record(
    namespace_id: int,
    request_id: str,
    page: int,
    block_id: int,
    remote_reason: str,
    local_reason: str,
) -> ResidencyRecord:
    key = ResidencyKey._unchecked(namespace_id, request_id, page)
    if block_id == REMOTE_PAGE_BLOCK_ID:
        return ResidencyRecord._unchecked(
            key, PageResidencyState.REMOTE, None, remote_reason
        )
    return ResidencyRecord._unchecked(
        key, PageResidencyState.LOCAL_READY, block_id, local_reason
    )


class _InitialPages:
    """Not-yet-materialized initial records of one generation-0 bucket.

    Segments are ``(start, end, block_ids, remote_reason, local_reason)``,
    pairwise disjoint and created only above every page the bucket already
    covered. A page of a segment that is in the bucket dict has been
    materialized and the dict entry wins.
    """

    __slots__ = ("segments", "end", "materialized")

    def __init__(self) -> None:
        self.segments: list[tuple[int, int, tuple[int, ...], str, str]] = []
        self.end = 0
        self.materialized = 0

    def covers(self, page: int) -> bool:
        return any(start <= page < end for start, end, *_ in self.segments)

    def find(
        self, bucket_key: tuple[int, str, int], page: int
    ) -> ResidencyRecord | None:
        for start, end, block_ids, remote_reason, local_reason in self.segments:
            if start <= page < end:
                return _initial_record(
                    bucket_key[0],
                    bucket_key[1],
                    page,
                    block_ids[page - start],
                    remote_reason,
                    local_reason,
                )
        return None

    def unmaterialized(
        self, bucket_key: tuple[int, str, int], bucket: Mapping[int, ResidencyRecord]
    ) -> Iterable[ResidencyRecord]:
        namespace_id, request_id, _ = bucket_key
        for start, _, block_ids, remote_reason, local_reason in self.segments:
            for page, block_id in enumerate(block_ids, start):
                if page not in bucket:
                    yield _initial_record(
                        namespace_id,
                        request_id,
                        page,
                        block_id,
                        remote_reason,
                        local_reason,
                    )

    def unmaterialized_count(self) -> int:
        covered = sum(end - start for start, end, *_ in self.segments)
        return covered - self.materialized


@dataclass(frozen=True, slots=True)
class _TransitionRequest:
    key: ResidencyKey
    expected_state: PageResidencyState
    target_state: PageResidencyState
    expected_epoch: object = _UNSET
    local_block_id: object = _UNSET
    staging_slot: object = _UNSET
    fetch_epoch: object = _UNSET
    reason: str = "transition"


class ResidencyStateStore:
    """Thread-safe compare-and-swap store for page residency state."""

    _ALLOWED_TRANSITIONS = frozenset(
        {
            (PageResidencyState.REMOTE, PageResidencyState.FETCHING),
            (PageResidencyState.FETCHING, PageResidencyState.STAGED),
            (PageResidencyState.FETCHING, PageResidencyState.REMOTE),
            (PageResidencyState.STAGED, PageResidencyState.REMOTE),
            (PageResidencyState.STAGED, PageResidencyState.LOCAL_READY),
            (PageResidencyState.REMOTE, PageResidencyState.LOCAL_READY),
            (PageResidencyState.LOCAL_READY, PageResidencyState.EVICTING),
            (PageResidencyState.EVICTING, PageResidencyState.REMOTE),
            (PageResidencyState.EVICTING, PageResidencyState.LOCAL_READY),
        }
    )

    def __init__(self, *, history_limit: int = 32, record_history: bool = True) -> None:
        """Create an empty store.

        Args:
            history_limit: Number of past records kept per page for ``trace``.
                A decode step transitions every fetched page several times, so
                an unbounded trace grows for the lifetime of the process. Use
                ``0`` for unbounded.
            record_history: Keep the per-page history read by ``trace``. It
                costs one hashed insert per record change; ``trace`` returns
                nothing when disabled. Without history, large
                ``initialize_absent_pages`` batches are kept as initial-state
                segments and a page's record is built on first access.
        """
        if history_limit < 0:
            raise ValueError(
                f"history_limit must be non-negative, got {history_limit}."
            )
        self._records: dict[tuple[int, str, int], dict[int, ResidencyRecord]] = {}
        # (namespace_id, request_id) -> bucket keys, so per-request lookups do
        # not scan every live request's buckets.
        self._buckets_by_request: dict[
            tuple[int, str], dict[tuple[int, str, int], None]
        ] = {}
        self._initial: dict[tuple[int, str, int], _InitialPages] = {}
        self._history: dict[ResidencyKey, deque[ResidencyRecord]] = {}
        self._history_maxlen = history_limit or None
        self._record_history = record_history
        self._lock = RLock()

    # Records are bucketed per (namespace_id, request_id, request_generation)
    # with an int logical-page-id inner dict. The projection-sync hot path
    # used to pay a frozen-dataclass __init__/__hash__/__eq__ per page; tuple
    # and int keys keep the common lookups in C. The public API still speaks
    # ResidencyKey everywhere.

    @staticmethod
    def _bucket_key(key: ResidencyKey) -> tuple[int, str, int]:
        return (key.namespace_id, key.request_id, key.request_generation)

    def _get(
        self, records: dict[tuple[int, str, int], dict[int, ResidencyRecord]],
        key: ResidencyKey,
    ) -> ResidencyRecord | None:
        bucket_key = self._bucket_key(key)
        bucket = records.get(bucket_key)
        if bucket is None:
            return None
        page = key.logical_page_id
        record = bucket.get(page)
        if record is None:
            initial = self._initial.get(bucket_key)
            if initial is not None:
                record = initial.find(bucket_key, page)
                if record is not None:
                    bucket[page] = record
                    initial.materialized += 1
        return record

    def _bucket_records(
        self, bucket_key: tuple[int, str, int]
    ) -> Iterable[ResidencyRecord]:
        bucket = self._records[bucket_key]
        yield from bucket.values()
        initial = self._initial.get(bucket_key)
        if initial is not None:
            yield from initial.unmaterialized(bucket_key, bucket)

    def _set(
        self, records: dict[tuple[int, str, int], dict[int, ResidencyRecord]],
        key: ResidencyKey,
        record: ResidencyRecord,
    ) -> None:
        bucket_key = self._bucket_key(key)
        bucket = records.get(bucket_key)
        if bucket is None:
            bucket = self._new_bucket(bucket_key)
        bucket[key.logical_page_id] = record

    def _new_bucket(
        self, bucket_key: tuple[int, str, int]
    ) -> dict[int, ResidencyRecord]:
        bucket = self._records[bucket_key] = {}
        self._buckets_by_request.setdefault(bucket_key[:2], {})[bucket_key] = None
        return bucket

    def _append_history(self, records: Iterable[ResidencyRecord]) -> None:
        if not self._record_history:
            return
        for record in records:
            entries = self._history.get(record.key)
            if entries is None:
                self._history[record.key] = deque(
                    (record,), maxlen=self._history_maxlen
                )
            else:
                entries.append(record)

    def ensure_remote(
        self, key: ResidencyKey, *, reason: str = "init"
    ) -> ResidencyRecord:
        """Create a remote record, or return an existing remote record."""
        with self._lock:
            record = self._get(self._records, key)
            if record is not None:
                if record.state != PageResidencyState.REMOTE:
                    raise ResidencyTransitionError(
                        f"{key!r} is {record.state.name}, not REMOTE"
                    )
                return record
            record = ResidencyRecord(
                key=key, state=PageResidencyState.REMOTE, last_reason=reason
            )
            self._set(self._records, key, record)
            self._append_history((record,))
            return record

    def ensure_remote_many(
        self,
        keys: Sequence[ResidencyKey],
        *,
        reason: str = "init",
    ) -> tuple[ResidencyRecord, ...]:
        """Create several REMOTE records under one lock acquisition."""
        with self._lock:
            records: list[ResidencyRecord] = []
            for key in keys:
                record = self._get(self._records, key)
                if record is not None:
                    if record.state != PageResidencyState.REMOTE:
                        raise ResidencyTransitionError(
                            f"{key!r} is {record.state.name}, not REMOTE"
                        )
                    records.append(record)
                    continue
                record = ResidencyRecord(
                    key=key, state=PageResidencyState.REMOTE, last_reason=reason
                )
                self._set(self._records, key, record)
                self._append_history((record,))
                records.append(record)
            return tuple(records)

    def initialize_local(
        self, key: ResidencyKey, local_block_id: int, *, reason: str = "init"
    ) -> ResidencyRecord:
        """Create an initially resident local record."""
        if local_block_id == REMOTE_PAGE_BLOCK_ID:
            raise ValueError("local block id uses the remote sentinel")
        with self._lock:
            if self._get(self._records, key) is not None:
                raise ResidencyTransitionError(f"record already exists for {key!r}")
            record = ResidencyRecord(
                key=key,
                state=PageResidencyState.LOCAL_READY,
                local_block_id=local_block_id,
                last_reason=reason,
            )
            self._set(self._records, key, record)
            self._append_history((record,))
            return record

    def initialize_absent_pages(
        self,
        namespace_id: int,
        request_id: str,
        block_ids: Sequence[int],
        *,
        start_page: int = 0,
        remote_reason: str = "init",
        local_reason: str = "init",
    ) -> list[int]:
        """Create the initial record of every page that has none, in one lock.

        ``block_ids[i]`` describes logical page ``start_page + i``: the remote
        sentinel creates a REMOTE record, any other id a LOCAL_READY record
        owning that block. Pages that already have a record are left untouched
        and returned, so the caller can reconcile them one by one.
        """
        with self._lock:
            bucket_key = (namespace_id, request_id, 0)
            bucket = self._records.get(bucket_key)
            if bucket is None:
                bucket = self._new_bucket(bucket_key)
            initial = self._initial.get(bucket_key)
            if (
                not self._record_history
                and len(block_ids) >= _LAZY_MIN_PAGES
                and start_page >= (initial.end if initial is not None else 0)
                and start_page > max(bucket, default=-1)
            ):
                if initial is None:
                    initial = self._initial[bucket_key] = _InitialPages()
                end_page = start_page + len(block_ids)
                initial.segments.append(
                    (
                        start_page,
                        end_page,
                        tuple(block_ids),
                        remote_reason,
                        local_reason,
                    )
                )
                initial.end = end_page
                return []
            existing: list[int] = []
            created: list[ResidencyRecord] = []
            for offset, block_id in enumerate(block_ids):
                page = start_page + offset
                if page in bucket or (
                    initial is not None and page < initial.end and initial.covers(page)
                ):
                    existing.append(page)
                    continue
                key = ResidencyKey._unchecked(namespace_id, request_id, page)
                if block_id == REMOTE_PAGE_BLOCK_ID:
                    record = ResidencyRecord._unchecked(
                        key, PageResidencyState.REMOTE, None, remote_reason
                    )
                else:
                    record = ResidencyRecord._unchecked(
                        key, PageResidencyState.LOCAL_READY, block_id, local_reason
                    )
                bucket[page] = record
                created.append(record)
            self._append_history(created)
            return existing

    def transition(
        self,
        key: ResidencyKey,
        expected_state: PageResidencyState,
        target_state: PageResidencyState,
        expected_epoch: object = _UNSET,
        *,
        local_block_id: object = _UNSET,
        staging_slot: object = _UNSET,
        fetch_epoch: object = _UNSET,
        reason: str = "transition",
    ) -> ResidencyRecord:
        """Atomically transition one page after validating state and epoch."""
        request = _TransitionRequest(
            key=key,
            expected_state=PageResidencyState(expected_state),
            target_state=PageResidencyState(target_state),
            expected_epoch=expected_epoch,
            local_block_id=local_block_id,
            staging_slot=staging_slot,
            fetch_epoch=fetch_epoch,
            reason=reason,
        )
        with self._lock:
            record = self._get(self._records, key)
            if record is None:
                raise ResidencyTransitionError(f"no record for {key!r}")
            updated = self._validate_and_apply(record, request)
            self._set(self._records, key, updated)
            self._append_history((updated,))
            return updated

    def remap_request_local_blocks(
        self,
        namespace_id: int,
        request_id: str,
        block_remap: Mapping[int, int],
    ) -> None:
        """Bijectively remap local physical block IDs of a swapped request."""
        if not block_remap:
            return
        with self._lock:
            bucket_key = (namespace_id, request_id, 0)
            bucket = self._records.get(bucket_key)
            if bucket:
                mutated: list[ResidencyRecord] = []
                for page, record in list(bucket.items()):
                    lbid = record.local_block_id
                    if lbid is not None and lbid in block_remap:
                        updated = replace(
                            record,
                            local_block_id=block_remap[lbid],
                            last_reason="d_host_swap_remap",
                        )
                        bucket[page] = updated
                        mutated.append(updated)
                if mutated:
                    self._append_history(mutated)
            initial = self._initial.get(bucket_key)
            if initial is not None and initial.segments:
                initial.segments = [
                    (
                        s,
                        e,
                        tuple(
                            block_remap.get(bid, bid)
                            if bid != REMOTE_PAGE_BLOCK_ID
                            else bid
                            for bid in seg_ids
                        ),
                        r_reason,
                        l_reason,
                    )
                    for s, e, seg_ids, r_reason, l_reason in initial.segments
                ]

    def transition_many(
        self,
        transitions: Sequence[Mapping[str, Any] | Sequence[Any]],
        *,
        reason: str = "transition_many",
    ) -> tuple[ResidencyRecord, ...]:
        """Apply transitions atomically; no record changes on any failure.

        Atomicity comes from an undo journal rather than from copying the record
        table, because the table holds every page of every live request while a
        batch touches only the pages of one fetch.
        """
        requests = tuple(self._parse_transition(item, reason) for item in transitions)
        with self._lock:
            records = self._records
            journal: list[tuple[ResidencyKey, ResidencyRecord]] = []
            updated: list[ResidencyRecord] = []
            try:
                for request in requests:
                    record = self._get(records, request.key)
                    if record is None:
                        raise ResidencyTransitionError(
                            f"no record for {request.key!r}"
                        )
                    next_record = self._validate_and_apply(record, request)
                    journal.append((request.key, record))
                    self._set(records, request.key, next_record)
                    updated.append(next_record)
            except Exception:
                # Reverse order matters: a batch may transition one key twice,
                # and only the oldest journal entry holds the pre-batch record.
                for key, previous in reversed(journal):
                    self._set(records, key, previous)
                raise
            self._append_history(updated)
            return tuple(updated)

    def snapshot(
        self, key: ResidencyKey | None = None
    ) -> ResidencyRecord | dict[ResidencyKey, ResidencyRecord] | None:
        """Return an immutable record, or a copy of all records."""
        with self._lock:
            if key is not None:
                return self._get(self._records, key)
            return {
                record.key: record
                for bucket_key in self._records
                for record in self._bucket_records(bucket_key)
            }

    def snapshot_many(
        self, keys: Sequence[ResidencyKey]
    ) -> dict[ResidencyKey, ResidencyRecord | None]:
        """Return several records under one lock acquisition."""
        with self._lock:
            return {key: self._get(self._records, key) for key in keys}

    def snapshot_request(
        self, namespace_id: int, request_id: str
    ) -> tuple[ResidencyRecord, ...]:
        """Return a stable logical-page-ordered snapshot for one request."""
        with self._lock:
            records = [
                record
                for bucket_key in self._buckets_by_request.get(
                    (namespace_id, request_id), ()
                )
                for record in self._bucket_records(bucket_key)
            ]
            return tuple(
                sorted(records, key=lambda record: record.key.logical_page_id)
            )

    def snapshot_request_in_states(
        self,
        namespace_id: int,
        request_id: str,
        states: Iterable[PageResidencyState],
    ) -> tuple[ResidencyRecord, ...]:
        """``snapshot_request`` restricted to records in ``states``.

        Without REMOTE or LOCAL_READY in ``states`` this reads only records
        that changed since initialization, not every page of the request.
        """
        wanted = frozenset(states)
        with self._lock:
            bucket_keys = self._buckets_by_request.get((namespace_id, request_id), ())
            if wanted.isdisjoint(_INITIAL_STATES):
                records = [
                    record
                    for bucket_key in bucket_keys
                    for record in self._records[bucket_key].values()
                    if record.state in wanted
                ]
            else:
                records = [
                    record
                    for bucket_key in bucket_keys
                    for record in self._bucket_records(bucket_key)
                    if record.state in wanted
                ]
            return tuple(sorted(records, key=lambda record: record.key.logical_page_id))

    def discard_request(self, namespace_id: int, request_id: str) -> int:
        """Discard all records for a request and return the number removed."""
        with self._lock:
            removed = 0
            for bucket_key in self._buckets_by_request.pop(
                (namespace_id, request_id), ()
            ):
                bucket = self._records.pop(bucket_key)
                if self._history:
                    for record in bucket.values():
                        self._history.pop(record.key, None)
                removed += len(bucket)
                initial = self._initial.pop(bucket_key, None)
                if initial is not None:
                    removed += initial.unmaterialized_count()
            return removed

    def trace(
        self, key: ResidencyKey | None = None
    ) -> tuple[ResidencyRecord, ...] | dict[ResidencyKey, tuple[ResidencyRecord, ...]]:
        """Return immutable state history for one key or all keys."""
        with self._lock:
            if key is not None:
                return tuple(self._history.get(key, ()))
            return {item: tuple(history) for item, history in self._history.items()}

    def restore_snapshot(
        self,
        records: Mapping[ResidencyKey, ResidencyRecord],
        *,
        reason: str,
    ) -> tuple[ResidencyRecord, ...]:
        """Restore transaction records without moving versions backwards.

        This is intentionally narrower than a general mutation API: callers
        provide an exact transaction snapshot, and every existing record is
        restored to the snapshot payload with a fresh monotonically increasing
        version.  It is used only for aborting a multi-object replacement after
        another object has already been changed.
        """
        if not reason:
            raise ValueError("reason must be non-empty")
        with self._lock:
            updated: list[ResidencyRecord] = []
            for key, snapshot in records.items():
                current = self._get(self._records, key)
                if current is None:
                    raise ResidencyTransitionError(
                        f"cannot restore missing residency record {key!r}"
                    )
                restored = replace(
                    snapshot,
                    version=max(current.version, snapshot.version) + 1,
                    last_reason=reason,
                )
                self._set(self._records, key, restored)
                self._append_history((restored,))
                updated.append(restored)
            return tuple(updated)

    def _validate_and_apply(
        self, record: ResidencyRecord, request: _TransitionRequest
    ) -> ResidencyRecord:
        if record.state != request.expected_state:
            raise ResidencyTransitionError(
                f"{record.key!r} expected {request.expected_state.name}, "
                f"found {record.state.name}"
            )
        if (
            request.expected_epoch is not _UNSET
            and record.fetch_epoch != request.expected_epoch
        ):
            raise ResidencyTransitionError(
                f"stale fetch epoch for {record.key!r}: expected "
                f"{request.expected_epoch!r}, found {record.fetch_epoch!r}"
            )
        pair = (record.state, request.target_state)
        if pair not in self._ALLOWED_TRANSITIONS:
            raise ResidencyTransitionError(
                f"illegal residency transition {record.state.name} -> "
                f"{request.target_state.name} for {record.key!r}"
            )

        local = (
            record.local_block_id
            if request.local_block_id is _UNSET
            else request.local_block_id
        )
        slot = (
            record.staging_slot
            if request.staging_slot is _UNSET
            else request.staging_slot
        )
        epoch = (
            record.fetch_epoch if request.fetch_epoch is _UNSET else request.fetch_epoch
        )
        target = request.target_state
        if target == PageResidencyState.REMOTE:
            local = slot = epoch = None
        elif target in (PageResidencyState.FETCHING, PageResidencyState.STAGED):
            local = None
        elif target == PageResidencyState.LOCAL_READY:
            slot = epoch = None
            if local is None and record.state == PageResidencyState.EVICTING:
                local = record.local_block_id
        elif target == PageResidencyState.EVICTING:
            slot = epoch = None
            if local is None:
                local = record.local_block_id
        try:
            return ResidencyRecord(
                key=record.key,
                state=target,
                local_block_id=local,
                staging_slot=slot,
                fetch_epoch=epoch,
                version=record.version + 1,
                last_reason=request.reason,
            )
        except (TypeError, ValueError) as exc:
            raise ResidencyTransitionError(str(exc)) from exc

    @staticmethod
    def _parse_transition(
        item: Mapping[str, Any] | Sequence[Any], default_reason: str
    ) -> _TransitionRequest:
        if isinstance(item, Mapping):
            values = dict(item)
            key = values.pop("key")
            values.setdefault("reason", default_reason)
            return _TransitionRequest(
                key=key,
                expected_state=PageResidencyState(values.pop("expected_state")),
                target_state=PageResidencyState(values.pop("target_state")),
                **values,
            )
        values = tuple(item)
        if len(values) < 3:
            raise ValueError(
                "each transition needs key, expected_state, and target_state"
            )
        key, expected_state, target_state = values[:3]
        extras = values[3:]
        if len(extras) == 1 and isinstance(extras[0], Mapping):
            fields = dict(extras[0])
        else:
            names = (
                "expected_epoch",
                "local_block_id",
                "staging_slot",
                "fetch_epoch",
                "reason",
            )
            if len(extras) > len(names):
                raise ValueError("too many positional transition fields")
            fields = dict(zip(names, extras))
        fields.setdefault("reason", default_reason)
        return _TransitionRequest(
            key=key,
            expected_state=PageResidencyState(expected_state),
            target_state=PageResidencyState(target_state),
            **fields,
        )


@dataclass(frozen=True, kw_only=True)
class LogicalPageEntry:
    """Metadata for one logical KV page under partial residency."""

    logical_page_id: int
    state: PageResidencyState
    local_block_id: int | None
    remote_owner_rank: int | None = None
    score: float | None = None
    last_access_step: int = 0

    @property
    def is_local(self) -> bool:
        return self.state == PageResidencyState.LOCAL_READY

    @property
    def block_id_or_remote(self) -> int:
        if self.local_block_id is None:
            return REMOTE_PAGE_BLOCK_ID
        return self.local_block_id


def build_page_residency(
    num_pages: int,
    local_block_ids_by_page: Mapping[int, int],
    *,
    remote_owner_rank: int | None = None,
    scores: Sequence[float] | None = None,
) -> list[LogicalPageEntry]:
    """Build explicit residency entries for logical KV pages.

    Args:
        num_pages: Number of logical pages in the request/layer.
        local_block_ids_by_page: Mapping from logical page id to local physical
            block id. Pages absent from the mapping are marked remote.
        remote_owner_rank: Optional prefill/producer rank that owns remote pages.
        scores: Optional page scores carried as metadata.

    Returns:
        One residency entry per logical page, in logical-page order.
    """
    entries: list[LogicalPageEntry] = []
    for logical_page_id in range(max(0, num_pages)):
        local_block_id = local_block_ids_by_page.get(logical_page_id)
        if local_block_id == REMOTE_PAGE_BLOCK_ID:
            raise ValueError(
                f"Local block id for logical page {logical_page_id} uses the "
                f"remote sentinel {REMOTE_PAGE_BLOCK_ID}."
            )
        state = (
            PageResidencyState.LOCAL_READY
            if local_block_id is not None
            else PageResidencyState.REMOTE
        )
        score = (
            scores[logical_page_id]
            if scores is not None and logical_page_id < len(scores)
            else None
        )
        entries.append(
            LogicalPageEntry(
                logical_page_id=logical_page_id,
                state=state,
                local_block_id=local_block_id,
                remote_owner_rank=remote_owner_rank,
                score=score,
            )
        )
    return entries
