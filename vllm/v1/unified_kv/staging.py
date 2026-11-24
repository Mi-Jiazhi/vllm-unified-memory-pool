# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Transient staging arena for Unified KV remote page fetch.

A demand-paging tier needs two independent capacity budgets: the *resident set*
(pages kept across steps) and the *working set* of one operation (pages that
must be materialized to complete the current access). This module owns only the
second. Because DeepSeek V4 selects pages by top-k, the per-operation working
set is bounded by the selector width rather than by context length, which is why
the arena is small enough to be a standalone allocation.

The arena is a single contiguous tensor with its own slot space. It deliberately
reserves no KV block ids: split attention gives the remote pass its own cache
pointer, so staging bytes never need to be addressable through a namespace block
table. An earlier design reserved block-id windows instead; that cost
``S * num_csa_layers`` pages of persistent capacity and reduced every layer's
mappable page count. Do not reintroduce it.

Arena slot ids and KV block ids are *different address spaces*: the same numeric
value in each refers to unrelated memory.

See docs/design/unified-kv-staging-workspace.md.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace

import torch

from vllm.utils.math_utils import cdiv

# Sentinel for "this page has no arena slot". Distinct from a valid slot id,
# which is always >= 0.
NO_STAGING_SLOT = -1

# Debug-only: fill fresh KV and staging memory with bf16 30.0 instead of zeros,
# so attention over a page that was never written is loud garbage rather than
# a silently diluted softmax.
_POISON_KV = os.environ.get("UNIFIED_KV_DEBUG_POISON_KV") == "1"
_POISON_BF16 = 0x41F0
_DRAIN_DEBUG = os.environ.get("UNIFIED_KV_DRAIN_DEBUG") == "1"


def maybe_poison_(tensor: torch.Tensor) -> torch.Tensor:
    if _POISON_KV:
        tensor.view(torch.int16).fill_(_POISON_BF16)
    return tensor


class StagingOverflowError(RuntimeError):
    """A single layer event needs more arena slots than the arena holds.

    Raised instead of evicting, because every page in the request is needed by
    the event that is currently running: evicting one to admit another cannot
    make the event completable, it only makes the failure silent.
    """

    def __init__(self, *, required_pages: int, capacity_pages: int, page_bytes: int):
        self.required_pages = required_pages
        self.capacity_pages = capacity_pages
        self.page_bytes = page_bytes
        super().__init__(
            f"Unified KV staging arena cannot serve one layer event: needs "
            f"{required_pages} pages ({required_pages * page_bytes} bytes) but "
            f"holds {capacity_pages} ({capacity_pages * page_bytes} bytes). "
            f"Raise UNIFIED_KV_STAGING_MAX_BYTES to at least "
            f"{required_pages * page_bytes}."
        )


class RetainedCapacityError(RuntimeError):
    """Raised when no inactive retained page can satisfy the budget."""


@dataclass(frozen=True, kw_only=True)
class StagingArenaGeometry:
    """Resolved arena shape, derived once at startup.

    ``capacity_pages`` is the number of pages the arena holds; it is *not*
    divided by the number of CSA layers, because the arena is one tensor reused
    by sequentially executed layers rather than a per-layer reservation.
    """

    capacity_pages: int
    page_bytes: int
    storage_block_size: int
    required_pages: int
    cap_pages: int
    # Per-request static miss-page bound after capping by the request's own
    # logical page count: a request can never miss more pages than it has.
    # The eligibility check must use this same capped bound — the arena was
    # sized by it, so checking with the uncapped index_topk bound would
    # reject batches the arena was deliberately built to serve.
    max_pages_per_request: int = 0
    # "token": slots hold the event's staged rows (see staging_rows_bound),
    # so a slot is no longer one miss page and an event's miss pages
    # (``event_pages``) outnumber its slots.
    addressing: str = "page"
    max_rows_per_request: int = 0
    event_pages: int = 0

    @property
    def total_bytes(self) -> int:
        return self.capacity_pages * self.page_bytes

    @property
    def token_rows(self) -> bool:
        return self.addressing == "token"


def staging_rows_bound(
    *, topk: int, page_rows: int, full_pages: int, max_pages: int
) -> int:
    """Most rows one request's rows stage in one layer event (token-addressed).

    At most ``full_pages`` pages are staged whole, each with at least one
    selected token, and every other staged row is a selected token:
    ``16 * K + (topk - K) = topk + 15 * K`` for 16-row pages, and never more
    than the request's pages hold.
    """
    return min(topk + (page_rows - 1) * full_pages, max_pages * page_rows)


def compute_staging_geometry(
    *,
    page_bytes: int,
    storage_block_size: int,
    csa_main_block_size: int,
    max_model_len: int,
    index_topk: int,
    staging_max_bytes: int | None,
    max_decode_rows: int = 1,
    num_speculative_tokens: int = 0,
    addressing: str = "page",
    full_pages_per_request: int = 0,
) -> StagingArenaGeometry:
    """Resolve arena capacity, failing closed if one event cannot be served.

    The requirement is the exact worst case for ``max_decode_rows`` requests
    in one layer event: a top-k over ``index_topk`` compressed tokens can
    touch at most ``index_topk`` distinct pages per query row, and never more
    pages than the request actually has. Speculative decode submits ``1 +
    num_speculative_tokens`` query rows per request and each row carries its
    own top-k.

    With ``addressing="token"`` the slots hold staged rows instead (copy_mode
    9): per request at most :func:`staging_rows_bound` rows with
    ``full_pages_per_request`` whole pages, plus one slot of alignment between
    the event's whole pages and its packed rows.

    Args:
        staging_max_bytes: Byte cap on the arena; None sizes it to the
            requirement of ``max_decode_rows``.

    Raises:
        StagingOverflowError: If the byte cap cannot cover ``max_decode_rows``.
        ValueError: On non-positive geometry.
    """
    for name, value in (
        ("page_bytes", page_bytes),
        ("storage_block_size", storage_block_size),
        ("csa_main_block_size", csa_main_block_size),
        ("max_model_len", max_model_len),
        ("index_topk", index_topk),
        ("max_decode_rows", max_decode_rows),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}.")
    if staging_max_bytes is not None and staging_max_bytes <= 0:
        raise ValueError(
            f"staging_max_bytes must be positive, got {staging_max_bytes}."
        )
    if num_speculative_tokens < 0:
        raise ValueError(
            f"num_speculative_tokens must be non-negative, got "
            f"{num_speculative_tokens}."
        )
    if addressing not in ("page", "token"):
        raise ValueError(f"addressing must be page or token, got {addressing!r}.")

    max_logical_pages = cdiv(max_model_len, csa_main_block_size)
    query_rows = 1 + num_speculative_tokens
    event_pages = min(
        index_topk * query_rows * max_decode_rows,
        max_logical_pages * max_decode_rows,
    )
    rows_per_request = 0
    if addressing == "token":
        if full_pages_per_request <= 0:
            raise ValueError(
                "token-addressed staging needs a positive full_pages_per_request, "
                f"got {full_pages_per_request}."
            )
        rows_per_request = staging_rows_bound(
            topk=index_topk * query_rows,
            page_rows=storage_block_size,
            full_pages=full_pages_per_request,
            max_pages=max_logical_pages,
        )
        event_rows = max_decode_rows * rows_per_request + storage_block_size - 1
        required_pages = cdiv(event_rows, storage_block_size)
    else:
        required_pages = event_pages
    cap_pages = (
        required_pages if staging_max_bytes is None else staging_max_bytes // page_bytes
    )

    if required_pages > cap_pages:
        raise StagingOverflowError(
            required_pages=required_pages,
            capacity_pages=cap_pages,
            page_bytes=page_bytes,
        )

    return StagingArenaGeometry(
        capacity_pages=required_pages,
        page_bytes=page_bytes,
        storage_block_size=storage_block_size,
        required_pages=required_pages,
        cap_pages=cap_pages,
        max_pages_per_request=min(index_topk, max_logical_pages),
        addressing=addressing,
        max_rows_per_request=rows_per_request,
        event_pages=event_pages if addressing == "token" else 0,
    )


def bucketed_rows(
    buffers: dict,
    key: tuple,
    rows: int,
    alloc: Callable[[int], torch.Tensor],
) -> torch.Tensor:
    """The first ``rows`` rows of a persistent per-call-site buffer.

    Decode batch sizes change from step to step, and a buffer per exact row
    count keeps one allocation per batch size ever seen. Row counts share one
    ``alloc(capacity)`` buffer per power-of-two bucket instead. Buffers are
    never freed: captured CUDA graphs keep their addresses.
    """
    capacity = 1 << max(rows - 1, 0).bit_length()
    bucket_key = (*key, capacity)
    buffer = buffers.get(bucket_key)
    if buffer is None:
        buffer = alloc(capacity)
        buffers[bucket_key] = buffer
    return buffer[:rows]


@dataclass(frozen=True, kw_only=True)
class StagingEntry:
    """One occupied arena slot.

    ``(namespace_id, request_id, logical_page_id)`` identifies the page, and
    ``fetch_epoch`` identifies the event that claimed it. A reply carrying a
    stale epoch refers to a slot that has since been recycled and must be
    discarded rather than applied.
    """

    namespace_id: int
    request_id: str
    logical_page_id: int
    staging_block_id: int
    fetch_epoch: int
    request_generation: int = 0


@dataclass(frozen=True, slots=True)
class RetainedStagingKey:
    """Layer-safe identity for a page retained after its fetch event."""

    namespace_id: int
    layer_name: str
    request_id: str
    logical_page_id: int
    fetch_epoch: int
    request_generation: int = 0


@dataclass(frozen=True, slots=True)
class RetainedStagingEntry:
    """A retained reference to a slot in the shared staging arena."""

    key: RetainedStagingKey
    staging_block_id: int
    last_access_tick: int = 0


@dataclass
class _NamespaceState:
    fetch_epoch: int = 0
    entries: dict[tuple[str, int], StagingEntry] = field(default_factory=dict)
    by_slot: dict[int, StagingEntry] = field(default_factory=dict)


def worker_workspace_layout(
    event_pages: int, partitions: int, units: int = 0
) -> tuple[int, int]:
    """``(capacity_pages, partitions)`` of a multi-buffered worker workspace.

    The workspace holds ``partitions`` events of ``event_pages`` (the worst
    case one event needs) and is split into ``units`` equal partitions (0:
    ``partitions``). Finer units let a smaller event claim fewer slots, so
    more events fit in flight in the same memory; the capacity is rounded up
    to a multiple of ``units``.
    """
    units = units or partitions
    if units < 1 or partitions < 1:
        raise ValueError(
            f"partitions ({partitions}) and units ({units}) must be positive."
        )
    unit_pages = -(-event_pages * partitions // units)
    return unit_pages * units, units


class WorkerStagingWorkspace:
    """Cursor allocator for one worker's sequential staging events.

    The backing tensor is stable for the workspace lifetime. With the default
    single partition one event owns the whole arena at a time, so reservations
    need only advance a cursor and event release resets that cursor in
    constant time.

    With ``partitions=N`` (N >= 2) the buffer is multi-buffered: events rotate
    through the N partitions, each with its own owner and cursor, and a new
    event only waits for the event N layers back (the previous user of the
    same partition) instead of the immediately preceding layer. Slot ids stay
    absolute over the whole buffer, so registered regions (NIXL descriptors,
    the peer-fetch IPC region) and every consumer of ``buffer`` keep working
    unchanged; only the producer's write base moves per event.

    An event may claim several consecutive partitions (``units``) when one
    partition cannot hold its miss pages. A span never wraps: one that would
    run past the last partition starts over at partition 0. The span's first
    partition identifies the event.
    """

    def __init__(
        self,
        geometry: StagingArenaGeometry,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.uint8,
        allocate: bool = True,
        partitions: int = 1,
        buffer: torch.Tensor | None = None,
        vmm_alloc_bytes: int = 0,
    ):
        if partitions < 1:
            raise ValueError(f"partitions must be positive, got {partitions}.")
        if geometry.capacity_pages % partitions != 0:
            raise ValueError(
                f"capacity_pages {geometry.capacity_pages} is not divisible "
                f"by partitions {partitions}."
            )
        self.geometry = geometry
        self.partitions = partitions
        self._epochs: dict[int, int] = {}
        self._active_owners: list[tuple[int, int] | None] = [None] * partitions
        self._cursors: list[int] = [0] * partitions
        # Per-partition device fence of a stream-ordered release: the last
        # reader of the partition on the releasing stream (see
        # release_after_stream). Reused, re-recorded only after the next
        # begin_event of the partition consumed it.
        self._fence_events: list[torch.cuda.Event | None] = [None] * partitions
        self._fence_pending: list[bool] = [False] * partitions
        # Partitions claimed by the event whose span starts here.
        self._span_units: list[int] = [1] * partitions
        self._next_partition = 0
        # Guards owner/cursor state against the release race between the main
        # thread's drain and the admission worker's completion callback: the
        # idempotent prepared.released check is only atomic under this lock.
        self._lock = threading.Lock()
        # Partition of the most recent begin_event; the fetch publisher reads
        # it to derive the producer's staging slot base for the event.
        self.current_partition = 0
        self.buffer: torch.Tensor | None = None
        # Route 2 NVLS: VMM-backed staging carries its rounded allocation size
        # (multicast granularity) separately from the logical arena bytes.
        self.vmm_alloc_bytes = int(vmm_alloc_bytes)
        if buffer is not None:
            if allocate:
                raise ValueError("pass allocate=False when supplying a buffer")
            expected = geometry.capacity_pages * geometry.page_bytes
            if buffer.numel() * buffer.element_size() < expected:
                raise ValueError(
                    f"staging buffer holds {buffer.numel() * buffer.element_size()} "
                    f"bytes, geometry needs {expected}"
                )
            self.buffer = buffer
        elif allocate:
            self.buffer = maybe_poison_(
                torch.zeros(
                    (geometry.capacity_pages, geometry.page_bytes),
                    dtype=dtype,
                    device=device,
                )
            )

    @property
    def capacity_pages(self) -> int:
        return self.geometry.capacity_pages

    @property
    def event_capacity_pages(self) -> int:
        """Slots one event may occupy: the whole buffer per partition."""
        return self.geometry.capacity_pages // self.partitions

    @property
    def event_page_capacity(self) -> int:
        """Miss pages one partition's event may stage: one per slot, or with
        token-addressed staging the geometry's per-event page bound."""
        if self.geometry.token_rows:
            return self.geometry.event_pages
        return self.event_capacity_pages

    def partition_page_base(self, partition: int) -> int:
        """First per-page plan entry (row masks, whole flags, staging rows)
        of the event whose span starts at ``partition``."""
        return partition * self.event_page_capacity

    @property
    def total_bytes(self) -> int:
        return self.geometry.total_bytes

    @property
    def next_partition(self) -> int:
        """Partition the next begin_event will claim (peek, no side effect)."""
        return self._next_partition

    def units_for_pages(self, page_count: int) -> int:
        """Partitions an event with ``page_count`` miss pages claims.

        At most every partition: a larger event is rejected by the fetch's
        capacity check, not here.
        """
        units = -(-page_count // self.event_capacity_pages)
        return min(self.partitions, max(1, units))

    def next_span(self, units: int = 1) -> range:
        """Partitions begin_event(units=units) will claim (peek)."""
        first = self._next_partition
        if first + units > self.partitions:
            first = 0
        return range(first, first + units)

    def span_pages(self, partition: int) -> int:
        """Slots of the event whose span starts at ``partition``."""
        return self._span_units[partition] * self.event_capacity_pages

    def partition_slot_base(self, partition: int) -> int:
        return partition * self.event_capacity_pages

    @property
    def free_pages(self) -> int:
        """Free slots in partition 0 (the only partition unless doubled)."""
        partition = 0
        base = self.partition_slot_base(partition)
        return self.event_capacity_pages - (self._cursors[partition] - base)

    def begin_event(
        self, namespace_id: int, *, stream_ordered: bool = False, units: int = 1
    ) -> int:
        """Claim the next ``units`` partitions for a new event; return its epoch.

        ``stream_ordered``: every write of the new event is ordered behind the
        current stream (a peer fetch published from it), so a pending release
        fence of the partition becomes a stream wait instead of a host wait.
        """
        with self._lock:
            span = self.next_span(units)
            partition = span.start
            for unit in span:
                if self._active_owners[unit] is not None:
                    raise RuntimeError(
                        f"Unified KV worker staging workspace partition {unit} "
                        f"is already owned by event {self._active_owners[unit]} "
                        f"(begin ns={namespace_id} epochs={self._epochs} "
                        f"owners={self._active_owners})."
                    )
            if self.partitions > 1:
                self._next_partition = span.stop % self.partitions
            for unit in span:
                if self._fence_pending[unit]:
                    fence = self._fence_events[unit]
                    assert fence is not None
                    if stream_ordered:
                        dev_idx = (
                            0
                            if self.buffer is None or self.buffer.device.index is None
                            else self.buffer.device.index
                        )
                        raw = torch._C._cuda_getCurrentRawStream(dev_idx)
                        memo = getattr(self, "_stream_memo", None)
                        if memo is None or memo[0] != raw:
                            memo = (raw, torch.cuda.current_stream(dev_idx))
                            self._stream_memo = memo
                        memo[1].wait_event(fence)
                    else:
                        fence.synchronize()
                    self._fence_pending[unit] = False
            epoch = self._epochs.get(namespace_id, 0) + 1
            self._epochs[namespace_id] = epoch
            for unit in span:
                self._active_owners[unit] = (namespace_id, epoch)
            self._span_units[partition] = units
            self._cursors[partition] = self.partition_slot_base(partition)
            self.current_partition = partition
            if _DRAIN_DEBUG:
                print(
                    f"ukv-drain: begin ns={namespace_id} epoch={epoch} p={partition}",
                    flush=True,
                )
            return epoch

    def reserve(self, namespace_id: int, fetch_epoch: int, page_count: int) -> range:
        """Reserve consecutive slots for the active event."""
        if page_count < 0:
            raise ValueError(f"page_count must be non-negative, got {page_count}.")
        owner = (namespace_id, fetch_epoch)
        matches = [p for p in range(self.partitions) if self._active_owners[p] == owner]
        if not matches:
            raise RuntimeError(
                "Unified KV worker staging reservation does not own the arena: "
                f"expected owner {owner}."
            )
        partition = matches[0]
        stop = self._cursors[partition] + page_count
        if stop > self.partition_slot_base(partition) + self.span_pages(partition):
            raise StagingOverflowError(
                required_pages=stop,
                capacity_pages=self.capacity_pages,
                page_bytes=self.geometry.page_bytes,
            )
        slots = range(self._cursors[partition], stop)
        self._cursors[partition] = stop
        return slots

    def is_stale(self, namespace_id: int, epoch: int) -> bool:
        """Whether ``epoch`` is no longer current for its namespace."""
        return epoch != self._epochs.get(namespace_id, 0)

    def release_event(self, namespace_id: int, epoch: int) -> int:
        """Reset the active event in constant time if its owner token matches."""
        with self._lock:
            return self._release_event_locked(namespace_id, epoch)

    def _release_event_locked(self, namespace_id: int, epoch: int) -> int:
        owner = (namespace_id, epoch)
        matches = [p for p in range(self.partitions) if self._active_owners[p] == owner]
        if not matches:
            raise RuntimeError(
                "Unified KV worker staging release does not own the arena: "
                f"expected owner {owner} (owners={self._active_owners})."
            )
        partition = matches[0]
        released = self._cursors[partition]
        self._cursors[partition] = self.partition_slot_base(partition)
        for unit in matches:
            self._active_owners[unit] = None
        if _DRAIN_DEBUG:
            print(
                f"ukv-drain: release ns={namespace_id} epoch={epoch} p={partition}",
                flush=True,
            )
        return released

    def release_after_event(
        self,
        namespace_id: int,
        event: torch.cuda.Event,
        epoch: int,
    ) -> None:
        """Wait for device consumption, then reset the matching event."""
        event.synchronize()
        self.release_event(namespace_id, epoch)

    def release_after_stream(
        self, namespace_id: int, epoch: int, stream: torch.cuda.Stream
    ) -> None:
        """Reset the matching event now; its readers are queued on ``stream``.

        The partition's next :meth:`begin_event` orders behind them: on the
        device when that event's writes are stream-ordered, else on the host.
        """
        with self._lock:
            owner = (namespace_id, epoch)
            span = [
                p for p in range(self.partitions) if self._active_owners[p] == owner
            ]
            if not span:
                raise RuntimeError(
                    "Unified KV worker staging release does not own the arena: "
                    f"expected owner {owner} (owners={self._active_owners})."
                )
            for unit in span:
                fence = self._fence_events[unit]
                if fence is None:
                    fence = torch.cuda.Event()
                    self._fence_events[unit] = fence
                fence.record(stream)
                self._fence_pending[unit] = True
            self._release_event_locked(namespace_id, epoch)

    def drain_fences_on_stream(self, stream: torch.cuda.Stream) -> None:
        """Order ``stream`` behind all pending partition release fences."""
        with self._lock:
            for unit in range(self.partitions):
                if self._fence_pending[unit]:
                    fence = self._fence_events[unit]
                    if fence is not None:
                        stream.wait_event(fence)
                    self._fence_pending[unit] = False


class StagingArena:
    """Slot allocator over one contiguous tensor, with per-namespace epochs.

    Ownership rules that are load-bearing for correctness:

    - A page is claimed at most once per event, so several query rows of the
      same request that select it share one slot and one transfer.
    - Slots are recycled, never reused in place: a stale entry is dropped and
      its slot returned to the free list, so a late reply cannot land in a slot
      that now belongs to a different page.
    - Release is gated on a CUDA event, not on host return from the launch. The
      consuming kernel reads staging bytes asynchronously, so freeing a slot
      when the host returns would let the next event overwrite bytes still in
      flight.
    """

    def __init__(
        self,
        geometry: StagingArenaGeometry,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.uint8,
        allocate: bool = True,
        retained_max_pages: int = 0,
        retained_ttl_events: int = 0,
        retained_eviction_sink: Callable[[RetainedStagingEntry], None] | None = None,
    ):
        if retained_max_pages < 0:
            raise ValueError(
                f"retained_max_pages must be non-negative, got {retained_max_pages}."
            )
        if retained_ttl_events < 0:
            raise ValueError(
                f"retained_ttl_events must be non-negative, got {retained_ttl_events}."
            )
        self.geometry = geometry
        self.retained_max_pages = retained_max_pages
        self.retained_ttl_events = retained_ttl_events
        self._retained_eviction_sink = retained_eviction_sink
        self._event_tick = 0
        self._namespaces: dict[int, _NamespaceState] = {}
        self._free_slots: list[int] = list(range(geometry.capacity_pages))
        self._retained: dict[RetainedStagingKey, RetainedStagingEntry] = {}
        self._retained_by_slot: dict[int, set[RetainedStagingKey]] = {}
        self._retained_keys_by_namespace_layer: dict[
            tuple[int, str], set[RetainedStagingKey]
        ] = {}
        self._retained_keys_by_namespace_layer_epoch: dict[
            tuple[int, str, int], set[RetainedStagingKey]
        ] = {}
        self._retained_count_by_namespace_layer: dict[tuple[int, str], int] = {}
        self._retained_by_page: dict[
            tuple[int, str, str, int, int],
            dict[int, RetainedStagingKey],
        ] = {}
        self._pending_release: list[tuple[int, int, torch.cuda.Event]] = []
        self.buffer: torch.Tensor | None = None
        if allocate:
            self.buffer = maybe_poison_(
                torch.zeros(
                    (geometry.capacity_pages, geometry.page_bytes),
                    dtype=dtype,
                    device=device,
                )
            )

    # -- capacity -----------------------------------------------------------

    @property
    def capacity_pages(self) -> int:
        return self.geometry.capacity_pages

    @property
    def total_bytes(self) -> int:
        """Return the backing allocation size reserved by the arena."""
        return self.geometry.total_bytes

    @property
    def free_pages(self) -> int:
        return len(self._free_slots)

    @property
    def retained_pages(self) -> int:
        """Return the number of retained ownership entries."""
        return len(self._retained)

    def retained_pages_for(self, namespace_id: int, layer_name: str) -> int:
        """Count retained entries for one namespace/layer without materializing."""
        return self._retained_count_by_namespace_layer.get(
            (namespace_id, layer_name), 0
        )

    def _state(self, namespace_id: int) -> _NamespaceState:
        return self._namespaces.setdefault(namespace_id, _NamespaceState())

    def current_epoch(self, namespace_id: int) -> int:
        return self._state(namespace_id).fetch_epoch

    def begin_event(self, namespace_id: int) -> int:
        """Bump and return the namespace epoch for a new layer event."""
        self._event_tick += 1
        self.expire_retained()
        state = self._state(namespace_id)
        state.fetch_epoch += 1
        return state.fetch_epoch

    def _slot_is_retained(self, staging_block_id: int) -> bool:
        return staging_block_id in self._retained_by_slot

    def set_retained_eviction_sink(
        self, sink: Callable[[RetainedStagingEntry], None] | None
    ) -> None:
        """Install a callback for budget/TTL eviction."""
        self._retained_eviction_sink = sink

    def _evict_retained(self, key: RetainedStagingKey) -> bool:
        entry = self._retained.get(key)
        if entry is None:
            return False
        if self._retained_eviction_sink is not None:
            self._retained_eviction_sink(entry)
        return self._remove_retained(key)

    def _retained_entry_is_active(self, entry: RetainedStagingEntry) -> bool:
        state = self._state(entry.key.namespace_id)
        transient = state.by_slot.get(entry.staging_block_id)
        return transient is not None and transient.fetch_epoch == state.fetch_epoch

    def _remove_retained(self, key: RetainedStagingKey) -> bool:
        entry = self._retained.pop(key, None)
        if entry is None:
            return False
        namespace_layer = (key.namespace_id, key.layer_name)
        namespace_layer_keys = self._retained_keys_by_namespace_layer[namespace_layer]
        namespace_layer_keys.remove(key)
        if not namespace_layer_keys:
            del self._retained_keys_by_namespace_layer[namespace_layer]
        count = self._retained_count_by_namespace_layer[namespace_layer] - 1
        if count:
            self._retained_count_by_namespace_layer[namespace_layer] = count
        else:
            del self._retained_count_by_namespace_layer[namespace_layer]
        namespace_layer_epoch = (
            key.namespace_id,
            key.layer_name,
            key.fetch_epoch,
        )
        epoch_keys = self._retained_keys_by_namespace_layer_epoch[namespace_layer_epoch]
        epoch_keys.remove(key)
        if not epoch_keys:
            del self._retained_keys_by_namespace_layer_epoch[namespace_layer_epoch]
        page_index = (
            key.namespace_id,
            key.layer_name,
            key.request_id,
            key.logical_page_id,
            key.request_generation,
        )
        page_epochs = self._retained_by_page[page_index]
        page_epochs.pop(key.fetch_epoch, None)
        if not page_epochs:
            del self._retained_by_page[page_index]
        keys = self._retained_by_slot[entry.staging_block_id]
        keys.remove(key)
        if not keys:
            del self._retained_by_slot[entry.staging_block_id]
            state = self._state(entry.key.namespace_id)
            transient = state.by_slot.get(entry.staging_block_id)
            if transient is None:
                self._free_slots.append(entry.staging_block_id)
        return True

    def expire_retained(self) -> int:
        """Release retained pages older than the configured event TTL."""
        if self.retained_ttl_events <= 0:
            return 0
        expired = [
            entry.key
            for entry in self._retained.values()
            if (
                self._event_tick - entry.last_access_tick >= self.retained_ttl_events
                and not self._retained_entry_is_active(entry)
            )
        ]
        return sum(self._evict_retained(key) for key in expired)

    def _ensure_retained_capacity(self) -> None:
        self.expire_retained()
        if self.retained_max_pages <= 0:
            return
        while len(self._retained) >= self.retained_max_pages:
            candidates = [
                entry
                for entry in self._retained.values()
                if not self._retained_entry_is_active(entry)
            ]
            if not candidates:
                raise RetainedCapacityError(
                    "Unified KV retained-page budget is full and all retained "
                    "pages are currently active."
                )
            victim = min(
                candidates,
                key=lambda entry: (
                    entry.last_access_tick,
                    entry.key.fetch_epoch,
                    entry.key.namespace_id,
                    entry.key.layer_name,
                    entry.key.request_id,
                    entry.key.logical_page_id,
                ),
            )
            self._evict_retained(victim.key)

    # -- claim / lookup / release -------------------------------------------

    def claim(
        self,
        namespace_id: int,
        pages: Iterable[tuple[str, int]],
    ) -> dict[tuple[str, int], int]:
        """Claim slots for ``(request_id, logical_page_id)`` pages.

        Deduplicates within the call and against pages already claimed in this
        epoch, so the returned mapping has one slot per distinct page.

        Raises:
            StagingOverflowError: If the distinct pages exceed free capacity.
                Nothing is claimed when this is raised.
        """
        state = self._state(namespace_id)
        epoch = state.fetch_epoch

        wanted: list[tuple[str, int]] = []
        seen: set[tuple[str, int]] = set()
        result: dict[tuple[str, int], int] = {}
        for key in pages:
            if key in seen:
                continue
            seen.add(key)
            existing = state.entries.get(key)
            if existing is not None:
                if existing.fetch_epoch == epoch:
                    result[key] = existing.staging_block_id
                    continue
                # Recycle the stale entry's slot rather than overwriting the
                # mapping in place: dropping the reference without freeing the
                # slot would leak it, silently shrinking the arena until an
                # event that used to fit starts failing closed.
                del state.entries[key]
                state.by_slot.pop(existing.staging_block_id, None)
                if not self._slot_is_retained(existing.staging_block_id):
                    self._free_slots.append(existing.staging_block_id)
            wanted.append(key)

        if len(wanted) > len(self._free_slots):
            raise StagingOverflowError(
                required_pages=len(result) + len(wanted),
                capacity_pages=len(result) + len(self._free_slots),
                page_bytes=self.geometry.page_bytes,
            )

        for key in wanted:
            slot = self._free_slots.pop()
            entry = StagingEntry(
                namespace_id=namespace_id,
                request_id=key[0],
                logical_page_id=key[1],
                staging_block_id=slot,
                fetch_epoch=epoch,
            )
            state.entries[key] = entry
            state.by_slot[slot] = entry
            result[key] = slot
        return result

    def retain(
        self,
        namespace_id: int,
        layer_name: str,
        request_id: str,
        logical_page_id: int,
        fetch_epoch: int,
        request_generation: int = 0,
    ) -> int:
        """Retain one current fetch slot beyond transient event cleanup.

        Retention is a second ownership reference to the same arena slot; it
        never allocates a second pool or evicts another page. Repeating the
        call for the same layer-safe key returns the existing slot.
        """
        key = RetainedStagingKey(
            namespace_id=namespace_id,
            layer_name=layer_name,
            request_id=request_id,
            logical_page_id=logical_page_id,
            fetch_epoch=fetch_epoch,
            request_generation=request_generation,
        )
        existing = self._retained.get(key)
        if existing is not None:
            self._retained[key] = replace(existing, last_access_tick=self._event_tick)
            return existing.staging_block_id

        state = self._state(namespace_id)
        entry = state.entries.get((request_id, logical_page_id))
        if entry is None or entry.fetch_epoch != fetch_epoch:
            return NO_STAGING_SLOT
        self._ensure_retained_capacity()
        retained = RetainedStagingEntry(
            key=key,
            staging_block_id=entry.staging_block_id,
            last_access_tick=self._event_tick,
        )
        self._retained[key] = retained
        self._retained_by_slot.setdefault(entry.staging_block_id, set()).add(key)
        namespace_layer = (key.namespace_id, key.layer_name)
        self._retained_keys_by_namespace_layer.setdefault(namespace_layer, set()).add(
            key
        )
        self._retained_count_by_namespace_layer[namespace_layer] = (
            self._retained_count_by_namespace_layer.get(namespace_layer, 0) + 1
        )
        self._retained_keys_by_namespace_layer_epoch.setdefault(
            (key.namespace_id, key.layer_name, key.fetch_epoch), set()
        ).add(key)
        page_index = (
            key.namespace_id,
            key.layer_name,
            key.request_id,
            key.logical_page_id,
            key.request_generation,
        )
        self._retained_by_page.setdefault(page_index, {})[key.fetch_epoch] = key
        return entry.staging_block_id

    retain_page = retain

    def reuse_retained(
        self,
        namespace_id: int,
        layer_name: str,
        request_id: str,
        logical_page_id: int,
        fetch_epoch: int,
        request_generation: int = 0,
    ) -> int:
        """Expose a retained slot to the current transient event."""
        slot = self.lookup_retained(
            namespace_id,
            layer_name,
            request_id,
            logical_page_id,
            fetch_epoch,
            request_generation,
        )
        if slot == NO_STAGING_SLOT:
            return NO_STAGING_SLOT

        state = self._state(namespace_id)
        page_key = (request_id, logical_page_id)
        existing = state.entries.get(page_key)
        if existing is not None and existing.staging_block_id != slot:
            raise RuntimeError(
                f"Retained page {page_key!r} is already mapped to staging "
                f"slot {existing.staging_block_id}, not {slot}."
            )
        slot_owner = state.by_slot.get(slot)
        if (
            slot_owner is not None
            and (
                slot_owner.request_id,
                slot_owner.logical_page_id,
            )
            != page_key
        ):
            raise RuntimeError(
                f"Retained staging slot {slot} is already owned by "
                f"{(slot_owner.request_id, slot_owner.logical_page_id)!r}."
            )

        entry = StagingEntry(
            namespace_id=namespace_id,
            request_id=request_id,
            logical_page_id=logical_page_id,
            staging_block_id=slot,
            fetch_epoch=state.fetch_epoch,
        )
        state.entries[page_key] = entry
        state.by_slot[slot] = entry
        return slot

    def reuse_retained_pages(
        self,
        namespace_id: int,
        layer_name: str,
        pages: Iterable[tuple[str, int, int]],
    ) -> dict[tuple[str, int, int], RetainedStagingEntry]:
        """Expose selected retained pages to the current transient event."""
        result: dict[tuple[str, int, int], RetainedStagingEntry] = {}
        state: _NamespaceState | None = None
        for request_id, logical_page_id, request_generation in pages:
            page_index = (
                namespace_id,
                layer_name,
                request_id,
                logical_page_id,
                request_generation,
            )
            page_epochs = self._retained_by_page.get(page_index)
            if not page_epochs:
                continue

            key = page_epochs[max(page_epochs)]
            entry = self._retained[key]
            entry = replace(entry, last_access_tick=self._event_tick)
            self._retained[key] = entry

            if state is None:
                state = self._state(namespace_id)
            page_key = (request_id, logical_page_id)
            slot = entry.staging_block_id
            existing = state.entries.get(page_key)
            if existing is not None and existing.staging_block_id != slot:
                raise RuntimeError(
                    f"Retained page {page_key!r} is already mapped to staging "
                    f"slot {existing.staging_block_id}, not {slot}."
                )
            slot_owner = state.by_slot.get(slot)
            if (
                slot_owner is not None
                and (
                    slot_owner.request_id,
                    slot_owner.logical_page_id,
                )
                != page_key
            ):
                raise RuntimeError(
                    f"Retained staging slot {slot} is already owned by "
                    f"{(slot_owner.request_id, slot_owner.logical_page_id)!r}."
                )

            transient_entry = StagingEntry(
                namespace_id=namespace_id,
                request_id=request_id,
                logical_page_id=logical_page_id,
                staging_block_id=slot,
                fetch_epoch=state.fetch_epoch,
            )
            state.entries[page_key] = transient_entry
            state.by_slot[slot] = transient_entry
            result[(request_id, logical_page_id, request_generation)] = entry
        return result

    def retain_request(
        self,
        namespace_id: int,
        layer_name: str,
        request_id: str,
        logical_page_ids: Iterable[int],
        fetch_epoch: int,
        request_generation: int = 0,
    ) -> dict[int, int]:
        """Retain a request's pages idempotently and return page slots."""
        result: dict[int, int] = {}
        for logical_page_id in logical_page_ids:
            slot = self.retain(
                namespace_id,
                layer_name,
                request_id,
                logical_page_id,
                fetch_epoch,
                request_generation,
            )
            if slot == NO_STAGING_SLOT:
                raise RuntimeError(
                    f"Page {(request_id, logical_page_id)!r} is no longer "
                    "owned by its fetch event."
                )
            result[logical_page_id] = slot
        return result

    def lookup_retained(
        self,
        namespace_id: int,
        layer_name: str,
        request_id: str,
        logical_page_id: int,
        fetch_epoch: int,
        request_generation: int = 0,
    ) -> int:
        """Return a retained slot, or ``NO_STAGING_SLOT`` if absent."""
        key = RetainedStagingKey(
            namespace_id=namespace_id,
            layer_name=layer_name,
            request_id=request_id,
            logical_page_id=logical_page_id,
            fetch_epoch=fetch_epoch,
            request_generation=request_generation,
        )
        entry = self._retained.get(key)
        if entry is None:
            return NO_STAGING_SLOT
        self._retained[key] = replace(entry, last_access_tick=self._event_tick)
        return entry.staging_block_id

    lookup_retained_page = lookup_retained

    def lookup_retained_request(
        self,
        namespace_id: int,
        layer_name: str,
        request_id: str,
        fetch_epoch: int,
    ) -> dict[int, int]:
        """Return all retained slots for one request and fetch epoch."""
        keys = self._retained_keys_by_namespace_layer_epoch.get(
            (namespace_id, layer_name, fetch_epoch), ()
        )
        return {
            key.logical_page_id: self._retained[key].staging_block_id
            for key in keys
            if key.request_id == request_id
        }

    def lookup_retained_pages(
        self,
        namespace_id: int,
        layer_name: str,
        pages: Iterable[tuple[str, int, int]],
    ) -> dict[tuple[str, int, int], RetainedStagingEntry]:
        """Look up selected retained pages without scanning the retained set."""
        result: dict[tuple[str, int, int], RetainedStagingEntry] = {}
        for request_id, logical_page_id, request_generation in pages:
            page_index = (
                namespace_id,
                layer_name,
                request_id,
                logical_page_id,
                request_generation,
            )
            page_epochs = self._retained_by_page.get(page_index)
            if not page_epochs:
                continue
            # A page can have entries from more than one event.  The newest
            # epoch is the only candidate that can be reused by the next event.
            key = page_epochs[max(page_epochs)]
            result[(request_id, logical_page_id, request_generation)] = self._retained[
                key
            ]
        return result

    def release_retained(
        self,
        namespace_id: int,
        layer_name: str,
        request_id: str,
        logical_page_id: int,
        fetch_epoch: int,
        request_generation: int = 0,
    ) -> bool:
        """Release one retained slot; repeated release is a no-op."""
        key = RetainedStagingKey(
            namespace_id=namespace_id,
            layer_name=layer_name,
            request_id=request_id,
            logical_page_id=logical_page_id,
            fetch_epoch=fetch_epoch,
            request_generation=request_generation,
        )
        return self._remove_retained(key)

    release_retained_page = release_retained

    def release_retained_request(
        self,
        namespace_id: int,
        layer_name: str,
        request_id: str,
        fetch_epoch: int | None = None,
    ) -> int:
        """Release all retained pages for a request idempotently."""
        if fetch_epoch is None:
            candidate_keys = self._retained_keys_by_namespace_layer.get(
                (namespace_id, layer_name), ()
            )
        else:
            candidate_keys = self._retained_keys_by_namespace_layer_epoch.get(
                (namespace_id, layer_name, fetch_epoch), ()
            )
        keys = [key for key in candidate_keys if key.request_id == request_id]
        return sum(
            self.release_retained(
                key.namespace_id,
                key.layer_name,
                key.request_id,
                key.logical_page_id,
                key.fetch_epoch,
            )
            for key in keys
        )

    def retained_entries(
        self, namespace_id: int, layer_name: str | None = None
    ) -> tuple[RetainedStagingEntry, ...]:
        """Return retained entries, optionally restricted to one layer."""
        keys: Iterable[RetainedStagingKey]
        if layer_name is not None:
            keys = self._retained_keys_by_namespace_layer.get(
                (namespace_id, layer_name), ()
            )
        else:
            keys = (
                key
                for (entry_namespace, _), namespace_keys in (
                    self._retained_keys_by_namespace_layer.items()
                )
                if entry_namespace == namespace_id
                for key in namespace_keys
            )
        return tuple(self._retained[key] for key in keys)

    def lookup(
        self,
        namespace_id: int,
        request_id: str,
        logical_page_id: int,
    ) -> int:
        """Return the slot for a page, or ``NO_STAGING_SLOT`` if not resolved.

        A stale-epoch entry reports unresolved rather than returning its slot:
        the bytes there belong to a later event.
        """
        state = self._state(namespace_id)
        entry = state.entries.get((request_id, logical_page_id))
        if entry is None or entry.fetch_epoch != state.fetch_epoch:
            return NO_STAGING_SLOT
        return entry.staging_block_id

    def is_stale(self, namespace_id: int, fetch_epoch: int) -> bool:
        """Whether a reply carrying ``fetch_epoch`` must be discarded."""
        return fetch_epoch != self._state(namespace_id).fetch_epoch

    def release_event(self, namespace_id: int, fetch_epoch: int | None = None) -> int:
        """Release entries owned by an event.

        With no epoch, release every entry in the namespace (the historical
        behavior).  Passing ``fetch_epoch`` targets only that event, which is
        required when a stale completion must be cleaned without releasing a
        newer event's slots.

        Returns the number of slots returned to the free list. Callers must
        have already ensured the consuming kernel finished (see
        ``release_after_event``).
        """
        state = self._state(namespace_id)
        released = 0
        for key, entry in list(state.entries.items()):
            if fetch_epoch is not None and entry.fetch_epoch != fetch_epoch:
                continue
            del state.entries[key]
            state.by_slot.pop(entry.staging_block_id, None)
            if not self._slot_is_retained(entry.staging_block_id):
                self._free_slots.append(entry.staging_block_id)
            released += 1
        return released

    def release_after_event(
        self,
        namespace_id: int,
        event: torch.cuda.Event,
        fetch_epoch: int | None = None,
    ) -> None:
        """Defer release until ``event`` completes.

        The first version synchronizes, which is correct and simple. Deferring
        to a reclaim queue is an allowed optimization only once the exact-output
        gates pass, because a premature release corrupts bytes the kernel is
        still reading and that corruption is silent.  ``fetch_epoch`` targets
        one event when a newer event has already claimed this namespace.
        """
        event.synchronize()
        self.release_event(namespace_id, fetch_epoch)

    def drop_stale(self, namespace_id: int) -> int:
        """Recycle entries whose epoch is no longer current."""
        state = self._state(namespace_id)
        dropped = 0
        for key, entry in list(state.entries.items()):
            if entry.fetch_epoch != state.fetch_epoch:
                del state.entries[key]
                state.by_slot.pop(entry.staging_block_id, None)
                if not self._slot_is_retained(entry.staging_block_id):
                    self._free_slots.append(entry.staging_block_id)
                dropped += 1
        return dropped

    # -- invariants ---------------------------------------------------------

    def assert_invariants(self) -> None:
        """Fail closed on a corrupted slot table.

        Both violations checked here produce plausible-looking attention output
        rather than an error, so they must be asserted rather than assumed.
        """
        seen_slots: dict[int, tuple[int, str, int]] = {}
        for namespace_id, state in self._namespaces.items():
            for key, entry in state.entries.items():
                if (entry.request_id, entry.logical_page_id) != key:
                    raise AssertionError(
                        f"Staging arena: entry key {key} disagrees with entry "
                        f"{entry!r}."
                    )
                slot = entry.staging_block_id
                owner = seen_slots.get(slot)
                if owner is not None:
                    raise AssertionError(
                        f"Staging arena: slot {slot} is claimed twice, by "
                        f"{owner} and by ({namespace_id}, {entry.request_id}, "
                        f"{entry.logical_page_id}); one page's fetch would "
                        "overwrite the other."
                    )
                seen_slots[slot] = (
                    namespace_id,
                    entry.request_id,
                    entry.logical_page_id,
                )

        for retained_key, retained_entry in self._retained.items():
            if retained_entry.key != retained_key:
                raise AssertionError(
                    f"Staging arena: retained key {retained_key} disagrees "
                    f"with entry {retained_entry!r}."
                )
            if retained_key not in self._retained_by_slot.get(
                retained_entry.staging_block_id, set()
            ):
                raise AssertionError(
                    f"Staging arena: retained slot "
                    f"{retained_entry.staging_block_id} is missing its "
                    "reverse mapping."
                )
            seen_slots.setdefault(
                retained_entry.staging_block_id,
                (
                    retained_key.namespace_id,
                    retained_key.request_id,
                    retained_key.logical_page_id,
                ),
            )
        for slot, retained_keys in self._retained_by_slot.items():
            if not retained_keys or any(
                self._retained.get(retained_key) is None
                for retained_key in retained_keys
            ):
                raise AssertionError(
                    f"Staging arena: retained reverse mapping for slot {slot} "
                    "is inconsistent."
                )

        overlap = seen_slots.keys() & set(self._free_slots)
        if overlap:
            raise AssertionError(
                f"Staging arena: slots {sorted(overlap)} are both occupied and "
                "on the free list."
            )
        total = len(seen_slots) + len(self._free_slots)
        if total != self.capacity_pages:
            raise AssertionError(
                f"Staging arena: {len(seen_slots)} occupied + "
                f"{len(self._free_slots)} free != capacity "
                f"{self.capacity_pages}; a slot leaked."
            )


def chunk_requests_to_capacity(
    request_page_counts: Sequence[tuple[str, int]],
    capacity_pages: int,
    *,
    page_bytes: int = 1,
) -> list[list[str]]:
    """Split requests into request-aligned sub-batches that each fit the arena.

    Splitting inside a request is not an option: the layer event needs all of a
    request's selected pages to produce that request's output, so a partially
    served request would silently attend a subset of its selection.

    Args:
        request_page_counts: ``(request_id, distinct_miss_pages)`` in batch
            order.
        capacity_pages: Arena capacity in pages.
        page_bytes: Only used to report required bytes on overflow.

    Raises:
        StagingOverflowError: If one request alone exceeds ``capacity_pages``.
        ValueError: If ``capacity_pages`` is not positive.
    """
    if capacity_pages <= 0:
        raise ValueError(f"capacity_pages must be positive, got {capacity_pages}.")

    chunks: list[list[str]] = []
    current: list[str] = []
    used = 0
    for request_id, pages in request_page_counts:
        if pages < 0:
            raise ValueError(
                f"Page count for request {request_id!r} must be non-negative, "
                f"got {pages}."
            )
        if pages > capacity_pages:
            raise StagingOverflowError(
                required_pages=pages,
                capacity_pages=capacity_pages,
                page_bytes=page_bytes,
            )
        if used + pages > capacity_pages and current:
            chunks.append(current)
            current = []
            used = 0
        current.append(request_id)
        used += pages
    if current:
        chunks.append(current)
    return chunks
