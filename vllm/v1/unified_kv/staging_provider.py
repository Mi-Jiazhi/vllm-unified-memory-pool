# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Arena ownership and connector-neutral fetch wiring for split attention."""

from __future__ import annotations

import functools
import itertools
import json
import os
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.unified_kv.fused_publish import (
    FUSED_PUBLISH_CHECK_EVERY,
    FusedPublishLaunch,
    PublishReservation,
    fused_publish_accumulators,
)
from vllm.v1.unified_kv.peer_fetch import PeerFetchUnavailable, peer_fetch_strict
from vllm.v1.unified_kv.replacement import (
    PendingRemapCoordinator,
    ReplacementTransaction,
    ReplacementTransactionKey,
    ReplacementWorkerExecutor,
)
from vllm.v1.unified_kv.residency import (
    PageResidencyState,
    ResidencyKey,
    ResidencyStateStore,
)
from vllm.v1.unified_kv.split_attention import (
    UNSELECTED_SLOT,
    compact_selected_slots,
)
from vllm.v1.unified_kv.staging import (
    NO_STAGING_SLOT,
    RetainedCapacityError,
    RetainedStagingEntry,
    StagingArena,
    WorkerStagingWorkspace,
    bucketed_rows,
    staging_rows_bound,
)
from vllm.v1.unified_kv.staging_fetch import (
    StagingFetchTicket,
    StagingPageGeometry,
    StagingPageRequest,
    UnifiedKVStagingFetchBackend,
)

logger = init_logger(__name__)
_ARCHIVE_STAGING_PROVIDERS: weakref.WeakSet = weakref.WeakSet()
_stream_memo: dict[int, tuple[int, torch.cuda.Stream]] = {}


def _current_stream(device_index: int) -> torch.cuda.Stream:
    raw = torch._C._cuda_getCurrentRawStream(device_index)
    memo = _stream_memo.get(device_index)
    if memo is None or memo[0] != raw:
        memo = (raw, torch.cuda.current_stream(device_index))
        _stream_memo[device_index] = memo
    return memo[1]


def drain_archive_remaps(*, wait: bool = False) -> None:
    """Retire final writebacks even when no next attention step will run."""
    drainers = {}
    for provider in tuple(_ARCHIVE_STAGING_PROVIDERS):
        coordinator = provider.pending_remap_coordinator()
        if coordinator is None:
            continue
        previous = drainers.get(id(coordinator))
        # The registry shares the coordinator with host-only layers too;
        # only a peer-enabled layer can poll its shared completion stream.
        if previous is None or previous[0].peer_fetch_session is None:
            drainers[id(coordinator)] = (provider, coordinator)
    # Every layer shares one coordinator, and has_pending snapshots the
    # native ledger, so ask once per coordinator.
    for provider, coordinator in drainers.values():
        if coordinator.has_pending:
            provider.drain_pending_remaps(wait=wait)


# Debug-only fetch telemetry: when UNIFIED_KV_FETCH_TRACE names a file, each
# published fetch appends one JSONL record (page counts, layer, timestamp)
# for offline copy-engine latency analysis. The D2H read it requires makes
# this unsuitable for production runs.
_fetch_trace_path = os.environ.get("UNIFIED_KV_FETCH_TRACE") or None

# Terminal-fault observation gate. wait_host's check_fault is the only
# host-blocking step in the split fetch path: the pinned control-snapshot
# event (or the direct control read) completes only after the whole
# peer-fetch lands. Benchmark runs skip it entirely; the device-side
# in-stream completion spin still orders the consuming kernels behind the
# bytes, so what is lost is only fail-fast on producer faults — a faulted
# fetch then reads as garbage staging instead of raising. Set
# UNIFIED_KV_DEBUG_CHECK_FAULT=1 to restore the fail-closed check.
_FAULT_CHECK_DEBUG_ENV = "UNIFIED_KV_DEBUG_CHECK_FAULT"
_fault_check_debug: bool | None = None

# Phase A step batching (UNIFIED_KV_PUBLISH_BATCH_STEP): the peer-fetch
# submit preamble (producer-id resolution, §14 eligibility, negotiated layer
# ordinals) is layer-invariant within a scheduler step, so it is computed
# once per step on a shared memo instead of once per C4A layer. Set to 0 to
# restore the per-layer evaluation.
_PUBLISH_BATCH_STEP_ENV = "UNIFIED_KV_PUBLISH_BATCH_STEP"
_publish_batch_step: bool | None = None


def _publish_batch_step_enabled() -> bool:
    global _publish_batch_step
    if _publish_batch_step is None:
        _publish_batch_step = os.environ.get(_PUBLISH_BATCH_STEP_ENV, "1") == "1"
    return _publish_batch_step


def step_miss_page_bound(
    seq_lens: Sequence[int], rows_per_request: int, topk: int, page_block: int
) -> int:
    """Most distinct pages one layer of a decode step can miss.

    A request's rows select at most ``rows_per_request * topk`` tokens, all
    below its sequence length, so never more pages than the request has.
    """
    per_request = rows_per_request * topk
    return sum(min(per_request, -(-int(n) // page_block)) for n in seq_lens)


def step_staging_rows_bound(
    seq_lens: Sequence[int],
    rows_per_request: int,
    topk: int,
    page_block: int,
    full_pages: int,
) -> int:
    """Most rows one layer of a decode step stages token-addressed.

    Per request :func:`staging_rows_bound` over its own pages (``seq_lens``
    in the paged token unit): the token-addressed counterpart of
    :func:`step_miss_page_bound`.
    """
    return sum(
        staging_rows_bound(
            topk=rows_per_request * topk,
            page_rows=page_block,
            full_pages=full_pages,
            max_pages=-(-int(n) // page_block),
        )
        for n in seq_lens
    )


def _fault_check_debug_enabled() -> bool:
    global _fault_check_debug
    if _fault_check_debug is None:
        _fault_check_debug = os.environ.get(_FAULT_CHECK_DEBUG_ENV, "0") == "1"
        if not _fault_check_debug:
            logger.warning(
                "Unified KV peer-fetch terminal-fault checks are DISABLED; a "
                "producer fault will surface as garbage staging bytes instead "
                "of failing the step. Set %s=1 to enable the check.",
                _FAULT_CHECK_DEBUG_ENV,
            )
    return _fault_check_debug


def _record_fetch_trace(
    *,
    fetch_seq: int,
    layer_name: str,
    layer_index: int,
    num_requests: int,
    request_page_offsets: torch.Tensor,
    logical_page_ids: torch.Tensor | None = None,
    prefill_request_ids: torch.Tensor | None = None,
) -> None:
    offsets = request_page_offsets[: num_requests + 1].cpu().tolist()
    record = {
        "ts": time.time(),
        "pid": os.getpid(),
        "fetch_seq": int(fetch_seq),
        "layer_name": layer_name,
        "layer_index": int(layer_index),
        "num_requests": int(num_requests),
        "request_page_offsets": offsets,
        "total_pages": offsets[-1] if offsets else 0,
    }
    if logical_page_ids is not None:
        record["logical_page_ids"] = (
            logical_page_ids[: offsets[-1]].cpu().tolist() if offsets else []
        )
    if prefill_request_ids is not None:
        record["prefill_request_ids"] = (
            prefill_request_ids[:num_requests].cpu().tolist()
        )
    with open(_fetch_trace_path, "a", encoding="utf-8") as output:
        output.write(json.dumps(record, separators=(",", ":")) + "\n")


def _load_unified_kv_staging_op() -> None:
    if hasattr(torch.ops, "_C") and hasattr(torch.ops._C, "unified_kv_staging_plan"):
        return
    package_dir = Path(__file__).resolve().parents[2]
    for library_path in (
        package_dir / "_unified_kv_staging.abi3.so",
        package_dir / "_unified_kv_staging.so",
    ):
        if library_path.is_file():
            torch.ops.load_library(str(library_path))
            return


_load_unified_kv_staging_op()


class _ConsumedEventRing:
    """Reusable CUDA events for the per-layer "staging consumed" edge.

    Every published fetch needs one event recorded after its
    staging-consuming kernels are queued; creating and destroying a fresh
    event per layer showed up in the hot path. A reused event may only be
    re-recorded after every consumer captured its previous record (a
    cudaStreamWaitEvent binds the record current at call time), which holds
    here: the admission worker waits inline in process() with at most one
    task in flight per arena partition, and the Phase-B publish thread
    captures its wait microseconds after the record. Depth 8 covers several
    steps of that slack.
    """

    _DEPTH = 8

    def __init__(self) -> None:
        self._events: dict[int, list[torch.cuda.Event]] = {}
        self._cursors: dict[int, int] = {}

    def next(self, device: torch.device) -> torch.cuda.Event:
        index = device.index if device.index is not None else -1
        events = self._events.get(index)
        if events is None:
            events = [torch.cuda.Event() for _ in range(self._DEPTH)]
            self._events[index] = events
            self._cursors[index] = 0
        cursor = self._cursors[index]
        self._cursors[index] = (cursor + 1) % self._DEPTH
        return events[cursor]


@dataclass
class PreparedStagingFetch:
    staging_cache: torch.Tensor
    staging_token_indices: torch.Tensor
    staging_token_counts: torch.Tensor
    ticket: StagingFetchTicket
    namespace_id: int
    fetch_epoch: int
    remote_indices_2d: torch.Tensor | None = field(
        default=None, repr=False, compare=False
    )
    page_keys: tuple[ResidencyKey, ...] = ()
    staged: bool = False
    released: bool = False
    # Explicit page-to-arena-slot ownership.  ``staging_token_indices`` is a
    # flattened token-index mapping and must never be used as a copy source.
    page_slots: tuple[tuple[ResidencyKey, int], ...] = ()
    page_fetch_epochs: tuple[tuple[ResidencyKey, int], ...] = ()
    page_fetch_epoch_map: dict[ResidencyKey, int] = field(
        default_factory=dict, repr=False
    )
    fetched_page_keys: tuple[ResidencyKey, ...] = ()
    layer_name: str = ""
    retained_page_keys: tuple[ResidencyKey, ...] = ()
    reused_retained_page_keys: tuple[ResidencyKey, ...] = ()
    # Set when the page list only exists on the device. Resolving it costs a
    # device-to-host read, so it stays deferred until a host consumer actually
    # needs page identities, which is after the consuming kernels are queued.
    page_slot_resolver: Callable[[], tuple[tuple[ResidencyKey, int], ...]] | None = (
        field(default=None, repr=False)
    )
    # Compact-layout marker: staged page i occupies arena slot i and the page
    # list is the CSR-dense concatenation of each request's sorted distinct
    # miss pages, so a host consumer can resolve pages to slots by position
    # arithmetic instead of materializing the page-slot table. Unlike the
    # resolver above, this flag survives table materialization.
    compact_slots: bool = False
    # First arena slot of this event's partition in a double-buffered
    # workspace; zero for a single-partition arena. Compact position i is
    # staged at absolute slot (staging_slot_base + i).
    staging_slot_base: int = 0
    # Physical partition capacity, not the number of pages fetched this event.
    staging_slot_count: int = 0
    # Which workspace partition this event claimed (0 for single-partition
    # arenas); the admission pipeline keys its pending slot on it.
    staging_partition: int = 0
    # Ring-owned event the caller records once this fetch's
    # staging-consuming kernels are queued. Only set on the peer-fetch path:
    # the edge orders the admission worker's copies today and becomes the
    # publish thread's prev-task ordering edge in Phase B.
    consumed_event: torch.cuda.Event | None = field(
        default=None, repr=False, compare=False
    )
    admission_plan_discard: Callable[[], None] | None = field(
        default=None, repr=False, compare=False
    )
    # copy_mode 9: each compact page's staged rows (int64, packed at the start
    # of its slot), and whether any page may be staged only in part. A partly
    # staged page must never be copied or retained as a whole page.
    row_masks: torch.Tensor | None = field(default=None, repr=False, compare=False)
    # uint8, 1 where the page was staged whole (the only pages admission takes).
    whole_pages: torch.Tensor | None = field(default=None, repr=False, compare=False)
    # int32, each page's first token in the event's token stream when the
    # fetch staged token-addressed; then only whole pages own a slot.
    staging_rows: torch.Tensor | None = field(default=None, repr=False, compare=False)
    partial_rows: bool = False
    # UNIFIED_KV_MLA_GRAPH_FRONT: the publish is not launched yet; the
    # consumer launches it from its segment graph.
    fused_launch: FusedPublishLaunch | None = field(
        default=None, repr=False, compare=False
    )
    # UNIFIED_KV_FUSED_GROUPING: (device pointer, pages cap, flag length,
    # token counts) of the admission grouping the fused publish wrote.
    fused_grouping: tuple[int, int, int, bool] | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def fetch_seq(self) -> int | None:
        """Return the peer-fetch sequence when this fetch used the fast path."""
        return getattr(self.ticket, "_fetch_seq", None)

    # Existing call sites pass these straight to FlashMLA. The names differ only
    # in Python; the tensors and the interface are identical.
    @property
    def remote_indices(self) -> torch.Tensor:
        return self.staging_token_indices

    @property
    def remote_lens(self) -> torch.Tensor:
        return self.staging_token_counts

    def resolve_page_slots(self) -> tuple[tuple[ResidencyKey, int], ...]:
        """Page-to-slot table, materialized on first host use."""
        if self.page_slot_resolver is not None:
            resolver = self.page_slot_resolver
            self.page_slot_resolver = None
            self.page_slots = resolver()
            if not self.page_keys:
                self.page_keys = tuple(key for key, _ in self.page_slots)
        return self.page_slots


class _CompletedStagingFetchTicket:
    """No-op ticket for a fetch satisfied entirely by retained pages."""

    def order_stream(self) -> None:
        pass

    def check_fault(self) -> None:
        pass

    def wait(self, timeout_s=None) -> None:
        del timeout_s

    def close(self) -> None:
        pass


class _PeerFetchStagingTicket:
    """Ticket whose completion is a device event, not a host poll (§13).

    ``order_stream`` only orders the main stream behind the copy; the bytes
    are ready to the consuming kernels without the host ever observing
    completion. ``check_fault`` is the host-side observation point for a
    terminal producer fault: it must run before the step's output is
    delivered, but not before the consuming kernels are enqueued — the
    stream ordering alone protects the reader.
    """

    __slots__ = ("_session", "_fetch_seq", "_joined")

    def __init__(self, session, fetch_seq: int) -> None:
        self._session = session
        self._fetch_seq = fetch_seq
        self._joined = False

    def order_stream(self) -> None:
        """Order the current stream behind the copy (host returns at once)."""
        if self._joined:
            return
        self._joined = True
        if getattr(self._session, "supports_in_stream_completion", False):
            # In-stream spin: same ordering as the event join, and the very
            # launch a fused segment graph records as its wait node.
            self._session.wait_completion_in_stream()
        else:
            self._session.wait_fetch_done()

    def check_fault(self) -> None:
        """Observe a terminal fault; blocking read of the control block."""
        self._session.raise_on_fault()

    @property
    def session(self):
        """The peer-fetch session that owns this fetch's protocol blocks."""
        return self._session

    @property
    def supports_in_graph_wait(self) -> bool:
        """This fetch can be waited out inside a captured CUDA graph."""
        return getattr(self._session, "supports_in_stream_completion", False)

    def mark_ordered_in_graph(self) -> None:
        """Record that a captured graph node already ordered the stream."""
        self._joined = True

    def arm_snapshot(self) -> None:
        """Arm the pinned control snapshot after the consuming launch."""
        self._session.arm_snapshot()

    def wait(self, timeout_s=None) -> None:
        del timeout_s
        self.order_stream()
        self.check_fault()

    def close(self) -> None:
        # The producer owns the published request; abandoning the wait would let
        # the next event overwrite staging bytes still being written.
        self.wait()


@dataclass(frozen=True, kw_only=True)
class _PeerFetchPageSlots:
    """Deferred page-to-slot table for a device-resident compact plan (§15).

    ``logical_page_ids[i]`` is staged into slot ``i``, so the table is the
    compact array itself; the CSR offsets are dense over the batch, so expanding
    them recovers each page's owning request without a second map. Resolution
    synchronizes, which is why it happens only on demand.

    With ``whole_pages`` (token-addressed staging) only the whole pages own a
    slot, the j-th whole page of the plan slot j; the table lists those.
    """

    namespace_id: int
    ordinal_to_request: tuple[str | None, ...]
    generation_by_ordinal: tuple[int, ...]
    request_page_offsets: torch.Tensor
    logical_page_ids: torch.Tensor
    total_pages: torch.Tensor
    staging_slot_base: int = 0
    whole_pages: torch.Tensor | None = None

    def __call__(self) -> tuple[tuple[ResidencyKey, int], ...]:
        offsets = self.request_page_offsets.cpu().tolist()
        total = int(self.total_pages.item())
        pages = self.logical_page_ids[:total].cpu().tolist()
        slots = list(range(total))
        if self.whole_pages is not None:
            whole = self.whole_pages[:total].cpu().tolist()
            ordinals = itertools.accumulate(whole, initial=0)
            slots = [
                slot if flag else -1
                for slot, flag in zip(ordinals, whole, strict=False)
            ]
        table: list[tuple[ResidencyKey, int]] = []
        for ordinal, request_id in enumerate(self.ordinal_to_request):
            if request_id is None:
                continue
            generation = self.generation_by_ordinal[ordinal]
            for position in range(offsets[ordinal], offsets[ordinal + 1]):
                if slots[position] < 0:
                    continue
                table.append(
                    (
                        ResidencyKey(
                            namespace_id=self.namespace_id,
                            request_id=request_id,
                            logical_page_id=pages[position],
                            request_generation=generation,
                        ),
                        self.staging_slot_base + slots[position],
                    )
                )
        return tuple(table)


@dataclass(frozen=True, kw_only=True)
class _PeerFetchBackendPageSlots:
    """Page-slot resolver for a backend-published fetch (Phase B-1).

    The publish outputs stay on the publish worker until first use; the
    blocking pull is a correctness net — in practice the resolver runs after
    the layer's admission drain, which the fused replay's flag spin has
    already ordered behind this publish.
    """

    namespace_id: int
    ordinal_to_request: tuple[str | None, ...]
    generation_by_ordinal: tuple[int, ...]
    session: Any
    task_id: int
    staging_slot_base: int = 0
    whole_pages: torch.Tensor | None = None

    def __call__(self) -> tuple[tuple[ResidencyKey, int], ...]:
        offsets, page_ids, total = self.session.publish_outputs(self.task_id)
        return _PeerFetchPageSlots(
            namespace_id=self.namespace_id,
            ordinal_to_request=self.ordinal_to_request,
            generation_by_ordinal=self.generation_by_ordinal,
            request_page_offsets=offsets,
            logical_page_ids=page_ids,
            total_pages=total,
            staging_slot_base=self.staging_slot_base,
            whole_pages=self.whole_pages,
        )()


def _python_unified_kv_staging_plan(
    selected_token_pages: torch.Tensor,
    token_request_ordinals: torch.Tensor,
    num_requests: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Host reference for the compact miss-page layout.

    The compact array position defines the staging block, so the ordering rule
    is the whole contract: requests ascend by batch request ordinal and each
    owns a possibly empty CSR range, while pages inside one request are
    deduplicated and ascend by logical page id.
    """
    selected = selected_token_pages.tolist()
    ordinals = token_request_ordinals.tolist()
    pages_by_request: dict[int, set[int]] = {
        request: set() for request in range(num_requests)
    }
    for token_row, page_id in selected:
        pages_by_request[ordinals[token_row]].add(page_id)
    logical_page_ids: list[int] = []
    request_page_offsets: list[int] = [0]
    output_index: dict[tuple[int, int], int] = {}
    for request in range(num_requests):
        for page_id in sorted(pages_by_request[request]):
            output_index[(request, page_id)] = len(logical_page_ids)
            logical_page_ids.append(page_id)
        request_page_offsets.append(len(logical_page_ids))
    selected_to_compact_page = [
        output_index[(ordinals[token_row], page_id)] for token_row, page_id in selected
    ]
    return (
        torch.tensor(request_page_offsets, dtype=torch.int64),
        torch.tensor(logical_page_ids, dtype=torch.int64),
        torch.tensor(selected_to_compact_page, dtype=torch.int64),
    )


def _unified_kv_staging_plan(
    selected_token_pages: torch.Tensor,
    token_request_ordinals: torch.Tensor,
    num_requests: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if hasattr(torch.ops, "_C") and hasattr(torch.ops._C, "unified_kv_staging_plan"):
        return torch.ops._C.unified_kv_staging_plan(
            selected_token_pages, token_request_ordinals, num_requests
        )
    return _python_unified_kv_staging_plan(
        selected_token_pages, token_request_ordinals, num_requests
    )


@dataclass(frozen=True, slots=True, eq=False)
class _TokenIdentity:
    """Token-to-request mapping in dense ordinal space.

    The staging plan works in ordinals rather than request id strings so that
    page bookkeeping never hashes a string. ``ordinal_to_request`` inverts the
    mapping for the few places that need the string back; indexing it by token
    row instead is wrong as soon as a request owns more than one query row.
    """

    ordinal_to_request: tuple[str | None, ...]
    generation_by_ordinal: tuple[int, ...]
    token_request_ordinals: torch.Tensor


def _build_token_identity(
    token_to_request: Sequence[str | None],
    token_to_generation: Sequence[int] | None,
) -> _TokenIdentity:
    ordinals: dict[str | None, int] = {}
    ordinal_to_request: list[str | None] = []
    generation_by_ordinal: list[int] = []
    token_request_ordinals: list[int] = []
    for token_index, request_id in enumerate(token_to_request):
        ordinal = ordinals.get(request_id)
        if ordinal is None:
            ordinal = len(ordinal_to_request)
            ordinals[request_id] = ordinal
            ordinal_to_request.append(request_id)
            generation_by_ordinal.append(
                0 if token_to_generation is None else token_to_generation[token_index]
            )
        token_request_ordinals.append(ordinal)
    return _TokenIdentity(
        ordinal_to_request=tuple(ordinal_to_request),
        generation_by_ordinal=tuple(generation_by_ordinal),
        token_request_ordinals=torch.tensor(token_request_ordinals, dtype=torch.int64),
    )


class _TokenIdentityCache:
    """One-entry memo for the layer-invariant part of a staging submit.

    Every C4A layer in a step is handed the same per-step metadata tuples, so
    identity comparison hits without hashing them. Holding a reference to the
    keys keeps their identity meaningful for as long as the entry is live.
    ``n_tokens`` is part of the key: the same metadata tuple appears under a
    different padded width when the replayed batch shrinks.
    """

    def __init__(self) -> None:
        self._keys: tuple[object, object, int] | None = None
        self._identity: _TokenIdentity | None = None

    def get(
        self, token_to_request: object, token_to_generation: object, n_tokens: int
    ) -> _TokenIdentity | None:
        keys = self._keys
        if keys is None:
            return None
        if (
            keys[0] is token_to_request
            and keys[1] is token_to_generation
            and keys[2] == n_tokens
        ):
            return self._identity
        return None

    def put(
        self,
        token_to_request: object,
        token_to_generation: object,
        n_tokens: int,
        identity: _TokenIdentity,
    ) -> None:
        self._keys = (token_to_request, token_to_generation, n_tokens)
        self._identity = identity


class _PeerFetchStepMemo:
    """Step-level memo for the layer-invariant peer-fetch submit preamble.

    Every C4A layer of one scheduler step resolves the same _TokenIdentity
    object out of the shared _token_identity_cache, so identity-of-identity
    is the step boundary: the memo hangs its values off that object and
    rebuilds when it (or the session/lookup wiring) changes. Values that are
    per-layer data — the negotiated producer layer ordinal — live in a
    per-layer dict on the memo rather than as a single cached value.
    """

    __slots__ = (
        "identity",
        "session",
        "lookup",
        "prefill_ids",
        "eligibility_key",
        "eligibility_error",
        "layer_indices",
    )

    def __init__(self) -> None:
        self.identity: _TokenIdentity | None = None
        self.session = None
        self.lookup = None
        self.prefill_ids: torch.Tensor | None = None
        # (num_requests, miss_page_bound) the eligibility verdict was
        # computed against; both follow from the identity and the step's
        # topk shape, so an identity match almost always implies a key
        # match — the key is rechecked defensively.
        self.eligibility_key: tuple[int, int] | None = None
        self.eligibility_error: str | None = None
        self.layer_indices: dict[str, int] = {}

    def matches(self, identity: _TokenIdentity, session, lookup) -> bool:
        return (
            self.identity is identity
            and self.session is session
            and self.lookup is lookup
        )

    def reset(self, identity: _TokenIdentity, session, lookup) -> None:
        self.identity = identity
        self.session = session
        self.lookup = lookup
        self.prefill_ids = None
        self.eligibility_key = None
        self.eligibility_error = None
        self.layer_indices.clear()


def copy_staged_page_to_persistent(
    prepared: PreparedStagingFetch,
    target_cache: torch.Tensor,
    target_block_id: int,
    layer_name: str,
    *,
    page_key: ResidencyKey | tuple[str, int] | None = None,
) -> None:
    """Copy one staged page into a persistent cache block.

    The caller must provide a free target block.  Victim replacement is not
    supported because this hook has no scratch buffer.

    ``remote_indices`` contains flattened token ids for attention and is not a
    source-block index.  The explicit ``page_slots`` table is therefore the
    only source of the staging slot used here.  A multi-page fetch must supply
    ``page_key`` so that an admission command cannot copy an unrelated page.

    Args:
        prepared: Worker-local staged fetch and its page/slot ownership table.
        target_cache: Persistent layer cache shaped
            ``[blocks, storage, token_bytes]``.
        target_block_id: Destination persistent physical block id.
        layer_name: Layer targeted by the admission command.
        page_key: Optional ``(request_id, logical_page_id)`` selector.  It is
            required when ``prepared`` contains more than one page.

    Raises:
        ValueError: If the page selection or cache geometry is invalid.
        RuntimeError: If the prepared fetch was released.
    """
    if prepared.released:
        raise RuntimeError("Cannot copy a released Unified KV staging fetch.")
    if prepared.layer_name and prepared.layer_name != layer_name:
        raise ValueError(
            f"Staged fetch belongs to layer {prepared.layer_name!r}, not "
            f"{layer_name!r}."
        )
    if (
        isinstance(target_block_id, bool)
        or not isinstance(target_block_id, int)
        or target_block_id < 0
    ):
        raise ValueError("target_block_id must be a non-negative integer.")
    if target_cache.ndim != 3:
        raise ValueError(
            "Persistent Unified KV cache must have shape "
            "[blocks, storage, token_bytes]."
        )
    if target_block_id >= target_cache.shape[0]:
        raise ValueError(
            f"target_block_id {target_block_id} exceeds cache blocks "
            f"{target_cache.shape[0]}."
        )

    slots = dict(prepared.resolve_page_slots())
    if page_key is None:
        if len(slots) != 1:
            raise ValueError(
                "page_key is required when a staging fetch contains multiple pages."
            )
        source_slot = next(iter(slots.values()))
    else:
        if isinstance(page_key, ResidencyKey):
            lookup_key = page_key
        else:
            lookup_key = ResidencyKey(
                namespace_id=prepared.namespace_id,
                request_id=page_key[0],
                logical_page_id=page_key[1],
            )
        try:
            source_slot = slots[lookup_key]
        except KeyError as exc:
            raise ValueError(
                f"Page {lookup_key!r} is not staged in this fetch."
            ) from exc

    if source_slot < 0 or source_slot >= prepared.staging_cache.shape[0]:
        raise ValueError(f"Invalid staging slot {source_slot}.")
    source_page = prepared.staging_cache[source_slot]
    if source_page.ndim != 2 or source_page.shape != target_cache.shape[1:]:
        raise ValueError(
            f"Staging payload shape {tuple(source_page.shape)} does not match "
            f"persistent page shape {tuple(target_cache.shape[1:])}."
        )

    source = prepared.staging_cache
    source_indices = torch.tensor([source_slot], dtype=torch.long, device=source.device)
    target_indices = torch.tensor(
        [target_block_id], dtype=torch.long, device=target_cache.device
    )
    copy_fn = getattr(current_platform, "insert_blocks_to_device", None)
    if copy_fn is None:
        target_cache[target_indices] = source[source_indices].to(
            device=target_cache.device
        )
    else:
        copy_fn(source, target_cache, source_indices, target_indices)


def _copy_staging_slot_to_persistent(
    staging_cache: torch.Tensor,
    source_slot: int,
    target_cache: torch.Tensor,
    target_block_id: int,
) -> None:
    """Copy one explicit arena slot without consulting token indices."""
    if target_cache.ndim != 3:
        raise ValueError(
            "Persistent Unified KV cache must have shape "
            "[blocks, storage, token_bytes]."
        )
    if (
        isinstance(target_block_id, bool)
        or not isinstance(target_block_id, int)
        or target_block_id < 0
    ):
        raise ValueError("target_block_id must be a non-negative integer.")
    if target_block_id >= target_cache.shape[0]:
        raise ValueError(f"target_block_id {target_block_id} exceeds cache blocks")
    if source_slot < 0 or source_slot >= staging_cache.shape[0]:
        raise ValueError(f"Invalid staging slot {source_slot}.")
    source_page = staging_cache[source_slot]
    if source_page.ndim != 2 or source_page.shape != target_cache.shape[1:]:
        raise ValueError(
            f"Staging payload shape {tuple(source_page.shape)} does not match "
            f"persistent page shape {tuple(target_cache.shape[1:])}."
        )
    source_indices = torch.tensor(
        [source_slot], dtype=torch.long, device=staging_cache.device
    )
    target_indices = torch.tensor(
        [target_block_id], dtype=torch.long, device=target_cache.device
    )
    copy_fn = getattr(current_platform, "insert_blocks_to_device", None)
    if copy_fn is None:
        target_cache[target_indices] = staging_cache[source_indices].to(
            device=target_cache.device
        )
    else:
        copy_fn(staging_cache, target_cache, source_indices, target_indices)


def copy_staging_slots_to_persistent(
    staging_cache: torch.Tensor,
    target_cache: torch.Tensor,
    source_slots: Sequence[int],
    target_block_ids: Sequence[int],
) -> None:
    """Copy explicitly indexed arena slots into persistent blocks, batched.

    The compact peer-fetch layout stages compact position ``i`` into arena
    slot ``i``, so admission resolves pages to slots arithmetically and the
    whole layer's remaps copy in one indexed pass instead of one kernel
    launch per page.
    """
    if len(source_slots) != len(target_block_ids):
        raise ValueError(
            "source_slots and target_block_ids must have equal lengths, got "
            f"{len(source_slots)} and {len(target_block_ids)}."
        )
    if not source_slots:
        return
    if target_cache.ndim != 3:
        raise ValueError(
            "Persistent Unified KV cache must have shape "
            "[blocks, storage, token_bytes]."
        )
    if staging_cache.shape[1:] != target_cache.shape[1:]:
        raise ValueError(
            f"Staging payload shape {tuple(staging_cache.shape[1:])} does not "
            f"match persistent page shape {tuple(target_cache.shape[1:])}."
        )
    if min(source_slots) < 0 or max(source_slots) >= staging_cache.shape[0]:
        raise ValueError("source_slots contain an out-of-range staging slot.")
    if min(target_block_ids) < 0 or max(target_block_ids) >= target_cache.shape[0]:
        raise ValueError("target_block_ids contain an out-of-range cache block.")
    source_indices = torch.tensor(
        list(source_slots), dtype=torch.long, device=staging_cache.device
    )
    target_indices = torch.tensor(
        list(target_block_ids), dtype=torch.long, device=target_cache.device
    )
    copy_fn = getattr(current_platform, "insert_blocks_to_device", None)
    if copy_fn is None:
        target_cache[target_indices] = staging_cache[source_indices].to(
            device=target_cache.device
        )
    else:
        copy_fn(staging_cache, target_cache, source_indices, target_indices)


class UnifiedKVStagingProvider:
    """Resolve one C4A layer's misses into a shared worker staging arena."""

    # Shared by every layer provider: the mapping it memoizes depends only on
    # the scheduler step, and the layers of one step run sequentially.
    _token_identity_cache = _TokenIdentityCache()
    # Same reasoning for the upload buffers: the token->request ordinals are
    # layer-invariant within a step, so one shared device buffer per
    # (device, size) is uploaded once per step and read by every layer's
    # publish kernel (stream-ordered).
    _peer_fetch_token_buffers: dict = {}
    _peer_fetch_token_sources: dict = {}
    # Step-level memo for the layer-invariant peer-fetch submit preamble
    # (UNIFIED_KV_PUBLISH_BATCH_STEP=0 disables): same step-boundary argument
    # as the identity cache above.
    _peer_fetch_step_memo = _PeerFetchStepMemo()
    # Ring of reusable "staging consumed" events, one per published layer.
    _consumed_event_ring = _ConsumedEventRing()
    # Persistent publish-kernel input sets (P0-2), per (device, tokens,
    # topk): the kernels must never read a tensor that the caching
    # allocator can reseat while the Phase-B publish stream still uses it.
    _peer_fetch_input_buffers: dict = {}
    # Source identity of the prefill-id upload, memoized per step.
    _peer_fetch_prefill_id_bufs: dict = {}
    _peer_fetch_prefill_id_src: dict = {}
    # Persistent per-request producer slot buffers (int32) for multi-producer mode.
    _peer_fetch_producer_slot_bufs: dict = {}
    _peer_fetch_producer_slot_src: dict = {}
    # Source identity of the is_valid upload (layer-invariant within a
    # step): (identity, data_ptr) of the tensor last copied in.
    _peer_fetch_valid_src: tuple | None = None
    # UNIFIED_KV_FUSED_PUBLISH_CHECK totals: [checks, mismatched].
    _fused_check_stats = [0, 0]
    # (identity, verdict) of the last _rows_are_ordinals check.
    _rows_are_ordinals_memo: tuple | None = None
    # (identity, rows_per_req, verdict) of the last _rows_are_uniform_ordinals check.
    _rows_are_uniform_ordinals_memo: tuple | None = None
    # copy_mode 9 per-page plan outputs (row masks, whole flags; staging rows
    # when token-addressed), laid out by arena partition and shared by every
    # layer over the arena: a partition is reused only once its admission
    # has retired, and the admission planner reads its fetch's entries.
    _row_mask_buffers: dict = {}
    _staging_rows_buffers: dict = {}

    def __init__(
        self,
        *,
        arena: StagingArena | WorkerStagingWorkspace,
        fetch_backend: UnifiedKVStagingFetchBackend,
        layer_name: str,
        namespace_id: int,
        remote_layer_name: str | None = None,
        geometry: StagingPageGeometry,
        token_to_request=None,
        residency_store: ResidencyStateStore | None = None,
        command_lookup: Callable[[tuple[str, int, str, int, int]], Any | None]
        | None = None,
        command_batch_lookup: Callable[[Sequence[tuple]], Sequence[Any | None]]
        | None = None,
        result_sink: Callable[[Any], None] | None = None,
        candidate_sink: Callable[[Any], None] | None = None,
        candidate_batch_sink: Callable[[Sequence[Any]], None] | None = None,
        copy_sink: Callable[[int], None] | None = None,
        retained_sink: Callable[[int, int], None] | None = None,
        rejected_sink: Callable[[int], None] | None = None,
        duplicate_read_sink: Callable[[int], None] | None = None,
        retained_hit_sink: Callable[[int], None] | None = None,
        retained_release_sink: Callable[[int], None] | None = None,
        backend_duplicate_sink: Callable[[int], None] | None = None,
        replacement_executor: ReplacementWorkerExecutor | None = None,
        pending_remap_coordinator: PendingRemapCoordinator | None = None,
        retention_enabled: bool = True,
    ) -> None:
        self._uses_exclusive_workspace = isinstance(arena, WorkerStagingWorkspace)
        if self._uses_exclusive_workspace:
            if retention_enabled:
                raise ValueError(
                    "Worker staging workspaces require retention_enabled=False."
                )
            if residency_store is not None:
                raise ValueError(
                    "Worker staging workspaces do not support a residency store."
                )
        self._arena = arena
        self._fetch_backend = fetch_backend
        self._layer_name = layer_name
        # Cross-layer KV sharing: this layer reads the producer rows of its
        # anchor layer, which is the only one the producer has a slot for.
        self._remote_layer_name = remote_layer_name or layer_name
        self._namespace_id = namespace_id
        self._geometry = geometry
        self._token_to_request = token_to_request or (lambda idx: str(idx))
        self._residency_store = residency_store
        # Keep connector callbacks, rather than a per-step command snapshot. The
        # worker replaces its command table on every bind, while these callbacks
        # continue to resolve the current table at copy time.
        self._command_lookup = command_lookup
        self._command_batch_lookup = command_batch_lookup
        self._result_sink = result_sink
        self._candidate_sink = candidate_sink
        self._candidate_batch_sink = candidate_batch_sink
        self._copy_sink = copy_sink
        self._retained_sink = retained_sink
        self._rejected_sink = rejected_sink
        self._duplicate_read_sink = duplicate_read_sink
        self._retained_hit_sink = retained_hit_sink
        self._retained_release_sink = retained_release_sink
        self._backend_duplicate_sink = backend_duplicate_sink
        self._retention_enabled = retention_enabled
        self._replacement_executor = replacement_executor
        self._replacement_transactions: dict[tuple, object] = {}
        self._replacement_caches: dict[tuple, torch.Tensor] = {}
        self._pending_remap_coordinator = pending_remap_coordinator
        from vllm.v1.unified_kv.config import get_unified_kv_config

        if get_unified_kv_config().archive_transport_enabled:
            _ARCHIVE_STAGING_PROVIDERS.add(self)
        self._pending_descriptor_keys: dict[tuple[int, int], list[object]] = {}
        self._slot_id_buffers: dict[
            tuple[torch.device, torch.dtype, tuple[int, ...]], torch.Tensor
        ] = {}
        self._remote_index_buffers: dict[
            tuple[torch.device, torch.dtype, tuple[int, ...]], torch.Tensor
        ] = {}
        self._remote_lens_buffers: dict[
            tuple[torch.device, tuple[int, ...]], torch.Tensor
        ] = {}
        # Row views of the two persistent plan buffers, per topk shape.
        self._remote_index_views: dict[tuple, tuple[torch.Tensor, ...]] = {}
        self._staging_cache_view: tuple[torch.Tensor, int, torch.Tensor] | None = None
        # §14: the GPU fast path is opt-in and only ever installed on an
        # exclusive workspace, because the compact array position defines the
        # staging block and a shared arena's slot allocator would contradict it.
        self._peer_fetch: Any | None = None
        self._peer_fetch_request_ids: Callable[[Sequence[str | None]], Any] | None = (
            None
        )
        self._peer_fetch_producer_slots: (
            Callable[[Sequence[str | None]], Any] | None
        ) = None
        # Publish-flag slot assigned at registry insertion (registration
        # order); -1 until registered. Consumer-local and capture-stable.
        self.publish_flag_slot: int = -1
        # Fused publish (UNIFIED_KV_FUSED_PUBLISH): this layer's plan outputs
        # and its check counter.
        self._fused_plan: tuple[torch.Tensor, ...] | None = None
        self._fused_grouping: torch.Tensor | None = None
        self._fused_checks = 0
        self._row_mask_slices: dict[
            tuple[torch.device, int, int, int], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._staging_rows_slices: dict[
            tuple[torch.device, int, int, int], torch.Tensor
        ] = {}

    @property
    def remote_layer_name(self) -> str:
        """Producer-side KV owner layer (anchor layer for cross-layer sharing)."""
        return self._remote_layer_name

    @property
    def is_kv_sharing(self) -> bool:
        """Whether this layer reads another anchor layer's physical KV cache."""
        return self._remote_layer_name != self._layer_name

    def _row_mask_buffer(
        self, device: torch.device, slot_base: int, capacity: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The event's (row masks int64, whole-page flags uint8).

        One pair spans the whole arena, so events in disjoint slot ranges get
        disjoint views and no event size allocates on the fetch path. With
        token-addressed staging an event's pages outnumber its slots, so the
        entries are laid out per partition (``event_page_capacity`` each).
        """
        key = (device, 0)
        buffers = self._row_mask_buffers.get(key)
        begin, end, total = self._event_page_range(slot_base, capacity)
        if buffers is None or buffers[0].numel() < total:
            buffers = (
                torch.zeros(total, dtype=torch.int64, device=device),
                torch.zeros(total, dtype=torch.uint8, device=device),
            )
            self._row_mask_buffers[key] = buffers
            self._row_mask_slices.clear()
        skey = (device, begin, end, total)
        sliced = self._row_mask_slices.get(skey)
        if sliced is None:
            sliced = (buffers[0][begin:end], buffers[1][begin:end])
            self._row_mask_slices[skey] = sliced
        return sliced

    def preallocate_plan_buffers(self, device: torch.device) -> None:
        """Allocate the token-addressed plan buffers ahead of the first
        fetch, which then never allocates on the decode path."""
        self._row_mask_buffer(device, 0, 0)
        self._staging_rows_buffer(device, 0, 0)

    def _staging_rows_buffer(
        self, device: torch.device, slot_base: int, capacity: int
    ) -> torch.Tensor:
        """The event's first staged rows (int32), laid out like its masks."""
        begin, end, total = self._event_page_range(slot_base, capacity)
        buffer = self._staging_rows_buffers.get(device)
        if buffer is None or buffer.numel() < total:
            buffer = torch.zeros(total, dtype=torch.int32, device=device)
            self._staging_rows_buffers[device] = buffer
            self._staging_rows_slices.clear()
        skey = (device, begin, end, total)
        sliced = self._staging_rows_slices.get(skey)
        if sliced is None:
            sliced = buffer[begin:end]
            self._staging_rows_slices[skey] = sliced
        return sliced

    def _event_page_range(self, slot_base: int, capacity: int) -> tuple[int, ...]:
        """(begin, end, arena total) of the event's per-page plan entries."""
        arena = self._arena
        if not getattr(getattr(arena, "geometry", None), "token_rows", False):
            return slot_base, slot_base + capacity, arena.capacity_pages
        per_slot = arena.event_capacity_pages
        begin = arena.partition_page_base(slot_base // per_slot)
        end = begin + (capacity // per_slot) * arena.event_page_capacity
        return begin, end, arena.partitions * arena.event_page_capacity

    @staticmethod
    def _check_whole_pages(prepared: PreparedStagingFetch, operation: str) -> None:
        if getattr(prepared, "partial_rows", False):
            raise RuntimeError(
                f"Cannot {operation}: this fetch staged some pages only in part "
                "(copy_mode 9 row masks)."
            )

    def persistent_remote_index_buffers(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        topk_shape: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The persistent ``(remote_indices, remote_lens)`` buffers the next
        submit with this topk shape fills.

        A captured fused-split segment bakes these addresses so its replay
        can read the live ``prepared.remote_indices`` / ``prepared.remote_lens``
        — these very buffers — without a staging copy.
        """
        key = (device, dtype, topk_shape)
        views = self._remote_index_views.get(key)
        if views is not None:
            return views[0], views[1]
        rows, *tail = topk_shape
        remote_indices = bucketed_rows(
            self._remote_index_buffers,
            (device, dtype, tuple(tail)),
            rows,
            lambda n: torch.empty((n, *tail), dtype=dtype, device=device),
        )
        remote_lens = bucketed_rows(
            self._remote_lens_buffers,
            (device, torch.int32, ()),
            rows,
            lambda n: torch.empty(n, dtype=torch.int32, device=device),
        )
        # The FlashMLA view ``[tokens, 1, width]`` of the indices, built once.
        self._remote_index_views[key] = (
            remote_indices,
            remote_lens,
            remote_indices.unsqueeze(1),
        )
        return remote_indices, remote_lens

    def _peer_fetch_staging_cache(self, storage_block_size: int) -> torch.Tensor:
        """The staging arena as ``[slots, storage_block_size, token_bytes]``."""
        arena_buffer = self._arena.buffer
        assert arena_buffer is not None
        cached = self._staging_cache_view
        if (
            cached is not None
            and cached[0] is arena_buffer
            and cached[1] == storage_block_size
        ):
            return cached[2]
        payload_elements = storage_block_size * self._token_bytes
        if payload_elements != self._geometry.payload_bytes:
            raise RuntimeError(
                f"Unified KV 1 payload {payload_elements} != configured "
                f"{self._geometry.payload_bytes}."
            )
        view = arena_buffer[:, :payload_elements].view(
            arena_buffer.shape[0], storage_block_size, self._token_bytes
        )
        self._staging_cache_view = (arena_buffer, storage_block_size, view)
        return view

    def _unsqueezed(self, plan_indices: torch.Tensor) -> torch.Tensor:
        """``plan_indices.unsqueeze(1)``, reused for persistent plan buffers."""
        for indices, _, unsqueezed in self._remote_index_views.values():
            if indices is plan_indices:
                return unsqueezed
        return plan_indices.unsqueeze(1)

    def set_peer_fetch(
        self,
        session,
        *,
        request_id_lookup: Callable[[Sequence[str | None]], Any],
        host_request_id_lookup: Callable[[str], Any] | None = None,
        producer_slot_lookup: Callable[[Sequence[str | None]], Any] | None = None,
    ) -> None:
        """Install the compact miss-page peer fetch for this layer.

        ``request_id_lookup`` maps this step's request ordinals to producer
        request ids, returning None when any of them is unknown; that is the
        §14 condition the provider cannot evaluate itself.

        The session is installed before the two sides have finished negotiating,
        so nothing here may depend on negotiated values: this layer's producer
        ordinal is resolved per step, and an unnegotiated session simply reports
        itself as not ready.
        """
        if session is not None and not self._uses_exclusive_workspace:
            raise ValueError(
                "Unified KV peer fetch requires a WorkerStagingWorkspace: the "
                "compact page position is the staging block, so a shared arena's "
                "slot allocation would disagree with it."
            )
        self._peer_fetch = session
        self._peer_fetch_request_ids = request_id_lookup
        self._peer_fetch_request_id_host = host_request_id_lookup
        self._peer_fetch_producer_slots = producer_slot_lookup

    def set_pending_remap_coordinator(
        self,
        coordinator: PendingRemapCoordinator | None,
    ) -> None:
        """Attach the shared conservation-mode remap coordinator."""
        self._pending_remap_coordinator = coordinator

    def pending_remap_coordinator(self) -> PendingRemapCoordinator | None:
        """Return the shared coordinator used by the worker placement path."""
        return self._pending_remap_coordinator

    def register_pending_descriptor(
        self,
        descriptor_slot: int,
        writeback_seq: int,
        keys: Sequence[object],
    ) -> None:
        """Associate producer completion with pending remap identities."""
        coordinator = self._pending_remap_coordinator
        if coordinator is not None:
            # Registration lives on the shared coordinator so that any layer's
            # drain can retire any layer's completions; a per-provider map
            # would drop completions a neighbour layer happened to observe.
            coordinator.register_descriptor(descriptor_slot, writeback_seq, keys)
            return
        self._pending_descriptor_keys[(int(descriptor_slot), int(writeback_seq))] = (
            list(keys)
        )

    def peer_fetch_request_id(self, request_id: str) -> int:
        """Resolve one consumer request to its producer request id."""
        host_lookup = getattr(self, "_peer_fetch_request_id_host", None)
        if host_lookup is not None:
            value = host_lookup(request_id)
            if value is None:
                raise RuntimeError(f"request {request_id!r} has no producer id")
            return int(value)
        lookup = self._peer_fetch_request_ids
        if lookup is None:
            raise RuntimeError("peer-fetch request-id lookup is not configured")
        values = lookup((request_id,))
        if values is None:
            raise RuntimeError(f"request {request_id!r} has no producer id")
        return int(values[0].item())

    def drain_pending_remaps(
        self, *, wait: bool = False, layer_name: str | None = None
    ) -> None:
        """Retire completed producer writebacks at a layer reuse boundary.

        ``layer_name`` narrows the bounded wait to that layer's pending
        remaps (the per-layer barrier); completions of other layers are
        still retired opportunistically. The background copy worker is
        joined first so the barrier also covers the deferred backup /
        overwrite / publish thunks.
        """
        coordinator = self._pending_remap_coordinator
        if coordinator is None:
            return
        session = self._peer_fetch
        if session is None:
            # Archive polling also runs before the first peer negotiation.
            if not coordinator.has_pending:
                return
            raise RuntimeError("pending remaps require a peer-fetch session")
        from vllm.v1.unified_kv.writeback_worker import get_bg_copy_worker

        worker = get_bg_copy_worker()
        ledger = getattr(coordinator, "_native_writeback_ledger", None)
        if ledger is not None:
            from vllm.v1.unified_kv.config import get_unified_kv_config
            from vllm.v1.unified_kv.peer_fetch import (
                UKV_FAULT_HOST_WRITEBACK_DRAIN_TIMEOUT,
                PeerFetchFault,
            )

            if worker is None or worker._ledger is not ledger:
                if not coordinator.has_pending:
                    return  # Before the first READY submission binds the executor.
                raise RuntimeError("native writebacks have no matching executor")
            try:
                if wait:
                    # Honour the caller's per-layer scope, matching the
                    # reference coordinator: another layer's pending writeback
                    # is not a dependency of this layer's detect. Without a
                    # layer this stays the global barrier.
                    worker.wait(
                        None
                        if layer_name is None
                        else worker.tasks_for_layer(layer_name),
                        phase="terminal",
                        timeout_s=(
                            get_unified_kv_config().writeback_drain_timeout_ms / 1000.0
                        ),
                    )
                    if layer_name is None:
                        # A drain with no layer is a step boundary, and that is
                        # where records are retired now: the per-layer barriers
                        # deliberately leave them, because nothing between
                        # layers reads what retiring produces.
                        worker.reap()
                else:
                    worker.reap()
            except RuntimeError as error:
                snapshot = ledger.snapshot()
                logger.error("UKV native writeback drain failed: %s", error)
                raise PeerFetchFault(
                    UKV_FAULT_HOST_WRITEBACK_DRAIN_TIMEOUT,
                    snapshot.metrics["pending"],
                ) from error
            return
        if wait and worker is not None:
            worker.drain()

        def poll():
            completed = session.poll_writeback_completions()
            if getattr(worker, "is_native", False):
                # A producer ACK may overtake the host result notification.
                # Replay its local publication before releasing scratch.
                worker.reap_completions(coordinator, completed)
            ready = []
            for slot, completion_seq, fault_code, fault_detail in completed:
                keys = coordinator.take_descriptor_keys(slot, completion_seq)
                if not keys:
                    keys = tuple(
                        self._pending_descriptor_keys.pop((slot, completion_seq), ())
                    )
                if not keys:
                    from vllm.v1.unified_kv.replacement import (
                        invalidate_archive_sources,
                    )

                    invalidate_archive_sources(
                        f"unmatched_writeback_descriptor: slot={slot} "
                        f"seq={completion_seq} coordinator={id(coordinator)}"
                    )
                for key in keys:
                    ready.append((key, fault_code == 0))
                if fault_code:
                    from vllm.v1.unified_kv.peer_fetch import PeerFetchFault

                    raise PeerFetchFault(fault_code, fault_detail)
            return ready

        def bounded_wait():
            # A stream sync here is unsafe: the stream may hold a fetch
            # completion event from a producer that has stalled, and waiting
            # on it would hang the drain past its own deadline. Sleeping and
            # re-polling bounds the wait regardless of producer state.
            time.sleep(0.001)

        from vllm.v1.unified_kv.config import get_unified_kv_config
        from vllm.v1.unified_kv.peer_fetch import (
            UKV_FAULT_HOST_WRITEBACK_DRAIN_TIMEOUT,
            PeerFetchFault,
        )

        try:
            coordinator.drain(
                poll=poll,
                wait=bounded_wait if wait else None,
                timeout_s=get_unified_kv_config().writeback_drain_timeout_ms / 1000.0,
                layer_name=layer_name,
            )
        except PeerFetchFault:
            raise
        except RuntimeError as error:
            # An expired bounded wait leaves overwritten victims uncommitted;
            # continuing with those stale mappings is forbidden, so surface it
            # through the same terminal channel as a device-side fault.
            from vllm.v1.unified_kv.replacement import pending_writeback_metrics

            metrics = pending_writeback_metrics()
            try:
                # Dump the producer ring and the coordinator's registrations:
                # a slot stuck ready=1 means the producer kernel stopped
                # retiring; a registered slot absent from the ring means the
                # publish itself was lost; a retired slot whose seq differs
                # from the registration means the completion was dropped.
                ring = session.read_writeback_descriptors()
                control = session.read_control()
                logger.error(
                    "UKV writeback drain timeout: pending=%d "
                    "registered_descriptors=%s ring=%s control=%s",
                    metrics["pending"],
                    coordinator.descriptor_snapshot(),
                    ring,
                    control,
                )
            except Exception:
                logger.exception("UKV writeback drain dump failed")
            raise PeerFetchFault(
                UKV_FAULT_HOST_WRITEBACK_DRAIN_TIMEOUT, metrics["pending"]
            ) from error

    @property
    def peer_fetch_session(self):
        """The negotiated peer-fetch session, when one is installed."""
        return self._peer_fetch

    def lookup_admission_command(self, identity):
        """Resolve the command currently bound by the connector worker."""
        if self._command_lookup is None:
            return None
        return self._command_lookup(identity)

    def lookup_admission_commands(self, identities: Sequence[tuple]):
        """Resolve several commands without repeated connector dispatch."""
        if self._command_batch_lookup is not None:
            commands = tuple(self._command_batch_lookup(identities))
            if len(commands) != len(identities):
                raise ValueError(
                    "Unified KV admission batch lookup returned the wrong length."
                )
            return commands
        return tuple(self.lookup_admission_command(identity) for identity in identities)

    def record_admission_result(self, result) -> None:
        """Send a completed admission result to the connector worker."""
        if self._result_sink is None:
            raise RuntimeError("Unified KV admission result sink is not configured.")
        self._result_sink(result)

    def record_staged_candidate(self, candidate) -> None:
        """Send one retained page with its worker-local CAS version."""
        if self._candidate_sink is None:
            return
        from vllm.v1.unified_kv.admission import AdmissionResult

        key = getattr(candidate, "key", candidate)
        if not all(
            hasattr(key, name)
            for name in ("namespace_id", "request_id", "logical_page_id", "fetch_epoch")
        ):
            self._candidate_sink(candidate)
            return
        record = None
        if self._residency_store is not None:
            record = self._residency_store.snapshot(
                ResidencyKey(
                    key.namespace_id,
                    key.request_id,
                    key.logical_page_id,
                    key.request_generation,
                )
            )
        if record is None or record.state != PageResidencyState.STAGED:
            raise RuntimeError("Retained page is not in worker-local STAGED state.")
        self._candidate_sink(
            AdmissionResult(
                request_id=key.request_id,
                namespace_id=key.namespace_id,
                layer_name=self._layer_name,
                logical_page_id=key.logical_page_id,
                action="staging_only",
                copy_completed=False,
                target_block_id=None,
                victim_logical_page_id=None,
                fetch_epoch=key.fetch_epoch,
                staged_version=record.version,
                victim_version=None,
                staged_score=None,
                victim_score=None,
                worker_step=0,
                victim_fetch_epoch=None,
                request_generation=key.request_generation,
            )
        )

    emit_staged_candidate = record_staged_candidate

    def record_staged_candidates(
        self,
        prepared: PreparedStagingFetch,
        page_keys: Sequence[ResidencyKey],
    ) -> None:
        """Publish several retained pages after one retained-entry lookup."""
        if (
            self._candidate_sink is None and self._candidate_batch_sink is None
        ) or not page_keys:
            return
        entry_by_key = {
            (
                entry.key.namespace_id,
                entry.key.request_id,
                entry.key.logical_page_id,
                entry.key.fetch_epoch,
                entry.key.request_generation,
            ): entry
            for entry in self.retained_candidates(prepared.fetch_epoch)
        }
        residency_keys = tuple(
            ResidencyKey(
                key.namespace_id,
                key.request_id,
                key.logical_page_id,
                key.request_generation,
            )
            for key in page_keys
        )
        records = (
            self._residency_store.snapshot_many(residency_keys)
            if self._residency_store is not None
            else {}
        )
        candidates = []
        for key, residency_key in zip(page_keys, residency_keys, strict=True):
            fetch_epoch = prepared.page_fetch_epoch_map.get(key, prepared.fetch_epoch)
            entry = entry_by_key.get(
                (
                    residency_key.namespace_id,
                    residency_key.request_id,
                    residency_key.logical_page_id,
                    fetch_epoch,
                    residency_key.request_generation,
                )
            )
            if entry is None:
                raise RuntimeError(f"Retained page {key!r} is missing.")
            candidates.append(
                self._make_staged_candidate(entry, records.get(residency_key))
            )
        if self._candidate_batch_sink is not None:
            self._candidate_batch_sink(candidates)
        else:
            for candidate in candidates:
                self._candidate_sink(candidate)

    def _make_staged_candidate(self, entry, record=None):
        from vllm.v1.unified_kv.admission import AdmissionResult

        key = entry.key
        if self._residency_store is not None and record is None:
            record = self._residency_store.snapshot(
                ResidencyKey(
                    key.namespace_id,
                    key.request_id,
                    key.logical_page_id,
                    key.request_generation,
                )
            )
            if record is None or record.state != PageResidencyState.STAGED:
                raise RuntimeError("Retained page is not in worker-local STAGED state.")
            staged_version = record.version
        else:
            staged_version = 0
        return AdmissionResult(
            request_id=key.request_id,
            namespace_id=key.namespace_id,
            layer_name=self._layer_name,
            logical_page_id=key.logical_page_id,
            action="staging_only",
            copy_completed=False,
            target_block_id=None,
            victim_logical_page_id=None,
            fetch_epoch=key.fetch_epoch,
            staged_version=staged_version,
            victim_version=None,
            staged_score=None,
            victim_score=None,
            worker_step=0,
            victim_fetch_epoch=None,
            request_generation=key.request_generation,
        )

    def _record_staged_candidate_entry(self, entry, record=None) -> None:
        if self._candidate_sink is None:
            return
        self._candidate_sink(self._make_staged_candidate(entry, record))

    def set_admission_callbacks(
        self,
        *,
        command_lookup: Callable[[tuple[str, int, str, int, int]], Any | None]
        | None = None,
        command_batch_lookup: Callable[[Sequence[tuple]], Sequence[Any | None]]
        | None = None,
        result_sink: Callable[[Any], None] | None = None,
        candidate_sink: Callable[[Any], None] | None = None,
        candidate_batch_sink: Callable[[Sequence[Any]], None] | None = None,
        copy_sink: Callable[[int], None] | None = None,
        retained_sink: Callable[[int, int], None] | None = None,
        rejected_sink: Callable[[int], None] | None = None,
        duplicate_read_sink: Callable[[int], None] | None = None,
        retained_hit_sink: Callable[[int], None] | None = None,
        retained_release_sink: Callable[[int], None] | None = None,
        backend_duplicate_sink: Callable[[int], None] | None = None,
    ) -> None:
        """Update callback targets without replacing the registered provider."""
        self._command_lookup = command_lookup
        self._command_batch_lookup = command_batch_lookup
        self._result_sink = result_sink
        self._candidate_sink = candidate_sink
        self._candidate_batch_sink = candidate_batch_sink
        self._copy_sink = copy_sink
        self._retained_sink = retained_sink
        self._rejected_sink = rejected_sink
        self._duplicate_read_sink = duplicate_read_sink
        self._retained_hit_sink = retained_hit_sink
        self._retained_release_sink = retained_release_sink
        self._backend_duplicate_sink = backend_duplicate_sink

    def set_staged_candidate_sink(self, candidate_sink) -> None:
        self._candidate_sink = candidate_sink

    def set_staged_candidate_batch_sink(self, candidate_batch_sink) -> None:
        self._candidate_batch_sink = candidate_batch_sink

    def _record_copy(self, count: int = 1) -> None:
        if self._copy_sink is None:
            return
        try:
            self._copy_sink(count, self._geometry.payload_bytes)
        except TypeError:
            self._copy_sink(count)

    def _record_retained(self, count: int = 1) -> None:
        if self._retained_sink is not None and self._retention_enabled:
            arena = self._arena
            assert isinstance(arena, StagingArena)
            self._retained_sink(
                count,
                arena.retained_pages_for(
                    self._namespace_id,
                    self._layer_name,
                ),
            )

    def _record_rejected(self, count: int = 1) -> None:
        if self._rejected_sink is not None:
            self._rejected_sink(count)

    def _record_duplicate_read(self, count: int) -> None:
        if count and self._duplicate_read_sink is not None:
            self._duplicate_read_sink(count)

    def _record_backend_duplicate_reads(self, count: int) -> None:
        if count and self._backend_duplicate_sink is not None:
            self._backend_duplicate_sink(count)

    def _record_retained_hit(self, count: int = 1) -> None:
        if self._retained_hit_sink is not None:
            self._retained_hit_sink(count)

    def _record_retained_release(self, count: int = 1) -> None:
        if self._retained_release_sink is not None:
            self._retained_release_sink(count)

    @property
    def arena(self) -> StagingArena | WorkerStagingWorkspace:
        return self._arena

    def staging_cache_view(self) -> torch.Tensor | None:
        """The arena's persistent staging tensor in the layout prepared
        fetches carry, available before any fetch has run (used by the
        startup synthetic capture of the remote-attention tail)."""
        arena_buffer = self._arena.buffer
        if arena_buffer is None:
            return None
        payload_elements = self._geometry.payload_bytes
        return arena_buffer[:, :payload_elements].view(
            arena_buffer.shape[0],
            self._geometry.storage_block_size,
            self._token_bytes,
        )

    @property
    def _token_bytes(self) -> int:
        return self._geometry.payload_bytes // self._geometry.storage_block_size

    @property
    def uses_exclusive_workspace(self) -> bool:
        return self._uses_exclusive_workspace

    @property
    def namespace_id(self) -> int:
        return self._namespace_id

    @property
    def residency_store(self) -> ResidencyStateStore | None:
        return self._residency_store

    def retain(
        self,
        prepared: PreparedStagingFetch,
        *,
        page_key: ResidencyKey | tuple[str, int] | None = None,
    ) -> tuple[tuple[ResidencyKey, int], ...]:
        """Retain staged pages for later admission after transient cleanup."""
        page_keys = None if page_key is None else (page_key,)
        return self.retain_pages(prepared, page_keys=page_keys)

    def retain_pages(
        self,
        prepared: PreparedStagingFetch,
        *,
        page_keys: Sequence[ResidencyKey | tuple[str, int]] | None = None,
    ) -> tuple[tuple[ResidencyKey, int], ...]:
        """Retain multiple staged pages with one metadata pass.

        The page-selection and retained-key bookkeeping used to run once per
        page.  Batched admission makes those operations linear in the fetch
        size instead of quadratic when a decode step retains many pages.
        """
        if not self._retention_enabled:
            return ()
        self._check_whole_pages(prepared, "retain staged pages")
        if prepared.released:
            raise RuntimeError("Cannot retain a released Unified KV staging fetch.")
        if not prepared.staged:
            raise RuntimeError("A staging fetch must complete before retention.")
        arena = self._arena
        assert isinstance(arena, StagingArena)

        if page_keys is None:
            selected = prepared.resolve_page_slots()
        else:
            slot_by_key = dict(prepared.resolve_page_slots())
            normalized_keys = tuple(
                self._normalize_page_key(prepared, key) for key in page_keys
            )
            selected_list: list[tuple[ResidencyKey, int]] = []
            for key in normalized_keys:
                slot = slot_by_key.get(key)
                if slot is None:
                    raise ValueError(f"Page {key!r} is not staged in this fetch.")
                selected_list.append((key, slot))
            selected = tuple(selected_list)

        retained: list[tuple[ResidencyKey, int]] = []
        already_retained = set(prepared.retained_page_keys)
        fetch_epochs = prepared.page_fetch_epoch_map
        for key, _ in selected:
            try:
                slot = arena.retain(
                    self._namespace_id,
                    self._layer_name,
                    key.request_id,
                    key.logical_page_id,
                    fetch_epochs.get(key, prepared.fetch_epoch),
                    key.request_generation,
                )
            except RetainedCapacityError:
                continue
            if slot == NO_STAGING_SLOT:
                raise RuntimeError(f"Page {key!r} is no longer retained by its event.")
            retained.append((key, slot))
        retained_keys = set(prepared.retained_page_keys)
        retained_keys.update(key for key, _ in retained)
        prepared.retained_page_keys = tuple(
            key for key, _ in prepared.resolve_page_slots() if key in retained_keys
        )
        newly_retained = sum(key not in already_retained for key, _ in retained)
        if newly_retained:
            self._record_retained(newly_retained)
        return tuple(retained)

    retain_staged_fetch = retain

    def lookup_retained(
        self,
        request_id: str,
        logical_page_id: int,
        fetch_epoch: int,
        request_generation: int = 0,
    ) -> int:
        """Look up a retained slot for this provider's layer."""
        if not self._retention_enabled:
            return NO_STAGING_SLOT
        arena = self._arena
        assert isinstance(arena, StagingArena)
        slot = arena.lookup_retained(
            self._namespace_id,
            self._layer_name,
            request_id,
            logical_page_id,
            fetch_epoch,
            request_generation,
        )
        if slot != NO_STAGING_SLOT:
            self._record_retained_hit()
        return slot

    lookup_retained_page = lookup_retained

    @staticmethod
    def fetch_epoch_for_page(
        prepared: PreparedStagingFetch, page_key: ResidencyKey
    ) -> int:
        """Return the epoch that owns a page in this event."""
        fetch_epoch = prepared.page_fetch_epoch_map.get(page_key)
        if fetch_epoch is not None:
            return fetch_epoch
        for key, fetch_epoch in prepared.page_fetch_epochs:
            if key == page_key:
                return fetch_epoch
        return prepared.fetch_epoch

    def retained_candidates(
        self, fetch_epoch: int | None = None
    ) -> tuple[RetainedStagingEntry, ...]:
        """Return retained page metadata for later command consumption."""
        if not self._retention_enabled:
            return ()
        arena = self._arena
        assert isinstance(arena, StagingArena)
        entries = arena.retained_entries(self._namespace_id, self._layer_name)
        if fetch_epoch is None:
            return entries
        return tuple(entry for entry in entries if entry.key.fetch_epoch == fetch_epoch)

    def evict_retained(self, entry: RetainedStagingEntry) -> None:
        """Finalize metadata for an entry evicted by the shared arena policy."""
        if not self._retention_enabled:
            return
        key = entry.key
        if key.layer_name != self._layer_name:
            raise ValueError(
                f"Retained entry belongs to layer {key.layer_name!r}, not "
                f"{self._layer_name!r}."
            )
        if self._residency_store is not None:
            residency_key = ResidencyKey(
                self._namespace_id,
                key.request_id,
                key.logical_page_id,
                key.request_generation,
            )
            record = self._residency_store.snapshot(residency_key)
            if record is not None and record.state == PageResidencyState.STAGED:
                self._residency_store.transition(
                    residency_key,
                    PageResidencyState.STAGED,
                    PageResidencyState.REMOTE,
                    expected_epoch=key.fetch_epoch,
                    reason="retained_eviction",
                )
        self._record_retained(0)
        self._record_retained_release()

    def release_retained(
        self,
        prepared: PreparedStagingFetch,
        *,
        page_key: ResidencyKey | tuple[str, int] | None = None,
    ) -> int:
        """Release retained pages idempotently and return the count removed."""
        if not self._retention_enabled:
            return 0
        if page_key is None:
            keys = prepared.retained_page_keys
        else:
            keys = (self._normalize_page_key(prepared, page_key),)
        released = 0
        for key in keys:
            if self.release_retained_page(
                key.request_id,
                key.logical_page_id,
                self.fetch_epoch_for_page(prepared, key),
                key.request_generation,
            ):
                released += 1
        prepared.retained_page_keys = tuple(
            key for key in prepared.retained_page_keys if key not in keys
        )
        return released

    def release_retained_page(
        self,
        request_id: str,
        logical_page_id: int,
        fetch_epoch: int,
        request_generation: int = 0,
    ) -> bool:
        """Release one retained page; repeated calls are harmless."""
        if not self._retention_enabled:
            return False
        arena = self._arena
        assert isinstance(arena, StagingArena)
        retained_slot = arena.lookup_retained(
            self._namespace_id,
            self._layer_name,
            request_id,
            logical_page_id,
            fetch_epoch,
            request_generation,
        )
        if retained_slot == NO_STAGING_SLOT:
            return False
        if self._residency_store is not None:
            key = ResidencyKey(
                self._namespace_id,
                request_id,
                logical_page_id,
                request_generation,
            )
            record = self._residency_store.snapshot(key)
            if record is not None and record.state == PageResidencyState.STAGED:
                self._residency_store.transition(
                    key,
                    PageResidencyState.STAGED,
                    PageResidencyState.REMOTE,
                    expected_epoch=fetch_epoch,
                    reason="retained_release",
                )
        released = arena.release_retained(
            self._namespace_id,
            self._layer_name,
            request_id,
            logical_page_id,
            fetch_epoch,
            request_generation,
        )
        if released:
            self._record_retained(0)
            self._record_retained_release()
        return released

    def _normalize_page_key(
        self,
        prepared: PreparedStagingFetch,
        page_key: ResidencyKey | tuple[str, int],
    ) -> ResidencyKey:
        if isinstance(page_key, ResidencyKey):
            key = page_key
        else:
            key = ResidencyKey(
                namespace_id=self._namespace_id,
                request_id=page_key[0],
                logical_page_id=page_key[1],
            )
        if key.namespace_id != self._namespace_id:
            raise ValueError(f"Page {key!r} belongs to another namespace.")
        return key

    def _resolve_token_identity(
        self,
        *,
        req_ids: torch.Tensor,
        n_tokens: int,
        request_ids: tuple[str | None, ...] | None,
        request_generations: tuple[int, ...] | None,
        token_request_ids: tuple[str | None, ...] | None,
        token_request_generations: tuple[int, ...] | None,
    ) -> _TokenIdentity:
        """Map decode tokens to request ordinals, reusing the step's result.

        The mapping depends only on the scheduler step, so the shared memo turns
        it into one pass per step instead of one pass per C4A layer. The
        ``token_request_ids`` path is also the only one that avoids reading
        ``req_ids`` back to the host.
        """
        if token_request_ids is not None:
            if len(token_request_ids) > n_tokens:
                raise ValueError("token_request_ids must align with req_ids.")
            if token_request_generations is not None and len(
                token_request_generations
            ) != len(token_request_ids):
                raise ValueError("token_request_generations must align with req_ids.")
            cached = self._token_identity_cache.get(
                token_request_ids, token_request_generations, n_tokens
            )
            if cached is not None:
                return cached
            identity = _build_token_identity(
                token_request_ids, token_request_generations
            )
            shortfall = n_tokens - len(token_request_ids)
            if shortfall > 0:
                # Padded CUDA-graph replay: the metadata tuple covers actual
                # tokens only. Pad with ordinal 0 — padded rows are
                # is_valid == False and never own remote pages, so the fetch
                # never reads their mapping.
                identity = _TokenIdentity(
                    ordinal_to_request=identity.ordinal_to_request,
                    generation_by_ordinal=identity.generation_by_ordinal,
                    token_request_ordinals=torch.cat(
                        [
                            identity.token_request_ordinals,
                            torch.zeros(shortfall, dtype=torch.int64),
                        ]
                    ),
                )
            self._token_identity_cache.put(
                token_request_ids, token_request_generations, n_tokens, identity
            )
            return identity

        req_ids_cpu = req_ids.detach().cpu().tolist()
        if request_ids is None:
            return _build_token_identity(
                [self._token_to_request(index) for index in req_ids_cpu], None
            )
        if request_generations is None:
            request_generations = (0,) * len(request_ids)
        if len(request_generations) != len(request_ids):
            raise ValueError("request_generations must align with request_ids.")
        return _build_token_identity(
            [self._request_id(request_ids, index) for index in req_ids_cpu],
            [request_generations[index] for index in req_ids_cpu],
        )

    def _peer_fetch_token_to_request(
        self, identity: _TokenIdentity, device: torch.device
    ) -> torch.Tensor:
        """Token-to-request ordinals as an int32 device tensor.

        The mapping is layer-invariant within a step, so the per-shape buffer is
        refilled rather than reallocated; the host tensor already exists.
        """
        ordinals = identity.token_request_ordinals
        key = (device, ordinals.numel())
        buffer = self._peer_fetch_token_buffers.get(key)
        if buffer is None:
            buffer = torch.empty(ordinals.numel(), dtype=torch.int32, device=device)
            self._peer_fetch_token_buffers[key] = buffer
        # The identity object is memoized per scheduler step, so within a
        # step every layer uploads the same content; holding the source
        # reference keeps the identity meaningful and lets later layers
        # skip the H2D copy entirely.
        if self._peer_fetch_token_sources.get(key) is not ordinals:
            # int64 -> int32 conversion happens once per step, on this memo
            # miss; the staging-plan op consumes the int64 original.
            buffer.copy_(ordinals.to(dtype=torch.int32), non_blocking=True)
            self._peer_fetch_token_sources[key] = ordinals
        return buffer

    def _peer_fetch_stage_publish_inputs(
        self,
        *,
        device: torch.device,
        is_valid: torch.Tensor,
        prefill_request_ids: torch.Tensor,
        identity: _TokenIdentity,
        stage_valid: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Step-memoized uploads for the two layer-invariant publish inputs.

        The per-layer inputs (topk_i32, is_remote) are NOT copied: their
        source buffers are persistent (the model's topk_indices_buffer, the
        detect workspace), so there is no allocator lifetime hazard, and the
        next layer's rewrite is ordered behind this layer's publish by the
        flag protocol itself — detect(i+1) on the main stream follows
        graph(i), whose flag spin exits only after the release that follows
        publish(i)'s reads (plan §1). A snapshot copy would buy nothing.

        ``is_valid`` (freshly allocated by the metadata builder each step)
        and the prefill ids (negotiator cache, evicted past 32 entries) DO
        return to the caching allocator; a backend-stream read racing the
        main stream's reuse of the freed block is the use-after-free hazard
        P0-2 covers. Both are step-invariant, so one upload per step into a
        provider-owned buffer removes it at zero per-layer cost.

        ``stage_valid=False`` (publish on the calling stream) passes
        ``is_valid`` through: stream order already keeps the allocator from
        reusing its block under the publish kernels, and with one KV cache
        group per partial layer each layer brings its own mask, so the copy
        would otherwise run on every layer.
        """
        if stage_valid:
            n_tokens = is_valid.numel()
            key = (device, n_tokens)
            valid_buf = self._peer_fetch_input_buffers.get(key)
            if valid_buf is None:
                valid_buf = torch.empty((n_tokens,), dtype=torch.bool, device=device)
                self._peer_fetch_input_buffers[key] = valid_buf
            valid_src = (identity, is_valid.data_ptr())
            if type(self)._peer_fetch_valid_src != valid_src:
                valid_buf.copy_(is_valid, non_blocking=True)
                type(self)._peer_fetch_valid_src = valid_src
        else:
            valid_buf = is_valid
        return valid_buf, self._peer_fetch_stage_prefill_ids(
            device, prefill_request_ids, identity
        )

    def _peer_fetch_stage_prefill_ids(
        self,
        device: torch.device,
        prefill_request_ids: torch.Tensor,
        identity: _TokenIdentity,
    ) -> torch.Tensor:
        num_requests = prefill_request_ids.numel()
        id_key = (device, num_requests)
        id_buf = self._peer_fetch_prefill_id_bufs.get(id_key)
        if id_buf is None:
            id_buf = torch.empty(num_requests, dtype=torch.int64, device=device)
            self._peer_fetch_prefill_id_bufs[id_key] = id_buf
        if self._peer_fetch_prefill_id_src.get(id_key) is not identity:
            id_buf.copy_(prefill_request_ids, non_blocking=True)
            self._peer_fetch_prefill_id_src[id_key] = identity
        return id_buf

    def _peer_fetch_stage_producer_slots(
        self,
        device: torch.device,
        producer_slots: torch.Tensor,
        identity: _TokenIdentity,
    ) -> torch.Tensor:
        num_requests = producer_slots.numel()
        slot_key = (device, num_requests)
        slot_buf = self._peer_fetch_producer_slot_bufs.get(slot_key)
        if slot_buf is None:
            slot_buf = torch.empty(num_requests, dtype=torch.int32, device=device)
            self._peer_fetch_producer_slot_bufs[slot_key] = slot_buf
        if self._peer_fetch_producer_slot_src.get(slot_key) is not identity:
            slot_buf.copy_(producer_slots, non_blocking=True)
            self._peer_fetch_producer_slot_src[slot_key] = identity
        return slot_buf

    def _peer_fetch_eligibility(
        self,
        *,
        session,
        lookup: Callable[[Sequence[str | None]], Any],
        identity: _TokenIdentity,
        num_requests: int,
        miss_page_bound: int,
        staging_units: int = 1,
        row_bound: int | None = None,
    ) -> tuple[torch.Tensor | None, str | None]:
        """One §14 evaluation: (prefill_request_ids, None) or (ids, reason).

        Every input is step-invariant (the batch composition and the topk
        shape do not change between the C4A layers of a step), so the caller
        memoizes the verdict on the step memo and replays it for later
        layers. ``row_bound`` (token-addressed staging) is checked against
        the event's staged rows, ``miss_page_bound`` then against its plan
        entries instead of its slots.
        """
        prefill_request_ids = lookup(identity.ordinal_to_request)
        if prefill_request_ids is None:
            return None, (
                "batch is missing a producer request id or spans several "
                "producer engines"
            )
        try:
            session.check_eligible(
                num_requests=num_requests,
                prefill_request_ids=prefill_request_ids,
                max_miss_pages=miss_page_bound,
                # resolve_request_ids already rejects non-positive producer
                # ids on the host; skip the device readback, whose .item()
                # sync would drain the GPU pipeline on the fetch hot path.
                ids_host_validated=True,
            )
        except PeerFetchUnavailable as reason:
            return prefill_request_ids, str(reason)
        arena = self._arena
        if row_bound is not None:
            slots = arena.event_capacity_pages * staging_units
            row_capacity = slots * arena.geometry.storage_block_size
            page_capacity = arena.event_page_capacity * staging_units
            if row_capacity < row_bound or page_capacity < miss_page_bound:
                return prefill_request_ids, (
                    "token-addressed staging cannot cover this step's upper "
                    f"bounds (capacity={row_capacity} rows / {page_capacity} "
                    f"pages, bound={row_bound} rows / {miss_page_bound} pages)"
                )
            return prefill_request_ids, None
        event_capacity = (
            getattr(arena, "event_capacity_pages", arena.capacity_pages) * staging_units
        )
        if event_capacity < miss_page_bound:
            return prefill_request_ids, (
                "staging workspace cannot cover this step's miss-page upper "
                f"bound (capacity={event_capacity} pages, "
                f"bound={miss_page_bound} pages)"
            )
        return prefill_request_ids, None

    def _submit_peer_fetch(
        self,
        *,
        is_valid: torch.Tensor,
        topk_indices: torch.Tensor,
        is_remote: torch.Tensor,
        storage_block_size: int,
        identity: _TokenIdentity,
        backend_publish: bool = False,
        full_pages_per_request: int = -1,
        step_page_bound: int | None = None,
        staging_units: int = 1,
        reservation: PublishReservation | None = None,
        step_row_bound: int | None = None,
    ) -> PreparedStagingFetch | None:
        """Publish this layer's misses to the peer copy engine (§12.1, §13).

        Returns None when a §14 precondition fails, in which case nothing has
        been published and the caller runs the host-mediated path. Once the
        request is published the fetch is owned by the producer, so every error
        from that point on is terminal rather than a fallback.

        With ``reservation`` (see :meth:`reserve_publish`) the preconditions
        already passed and detect_mark already marked the pages, so the
        publish and the map are the one ``publish_and_map`` launch.

        ``backend_publish`` moves the publish+map launch pair to the backend
        publish thread (plan §6); it may only be set when the caller already
        decided this layer replays the fused split graph — the graph's flag
        spin is the only consumer-side ordering for a backend-published
        fetch (§5.1 hard precondition).

        ``full_pages_per_request`` applies when the session copies row masks
        (copy_mode 9): that many of each request's most-selected pages are
        staged whole, all of them when negative, none when zero.

        ``step_page_bound`` is the caller's tighter miss-page bound for this
        step (see :func:`step_miss_page_bound`) and ``staging_units`` the
        worker-workspace partitions the event claims to cover it;
        ``step_row_bound`` the staged-row bound of token-addressed staging
        (see :func:`step_staging_rows_bound`).
        """
        session = self._peer_fetch
        assert session is not None
        if reservation is not None:
            num_requests = reservation.num_requests
            layer_index = reservation.layer_index
            prefill_request_ids = reservation.prefill_request_ids
            token_to_request = reservation.token_to_request
        else:
            preamble = self._peer_fetch_preamble(
                identity=identity,
                topk_shape=tuple(topk_indices.shape),
                step_page_bound=step_page_bound,
                staging_units=staging_units,
                step_row_bound=step_row_bound,
            )
            if preamble is None:
                return None
            num_requests, layer_index, prefill_request_ids = preamble
            token_to_request = self._peer_fetch_token_to_request(
                identity, topk_indices.device
            )
        return self._publish_peer_fetch(
            session=session,
            is_valid=is_valid,
            topk_indices=topk_indices,
            is_remote=is_remote,
            storage_block_size=storage_block_size,
            identity=identity,
            num_requests=num_requests,
            layer_index=layer_index,
            prefill_request_ids=prefill_request_ids,
            token_to_request=token_to_request,
            backend_publish=backend_publish,
            full_pages_per_request=full_pages_per_request,
            step_page_bound=step_page_bound,
            staging_units=staging_units,
            reservation=reservation,
        )

    def _peer_fetch_preamble(
        self,
        *,
        identity: _TokenIdentity,
        topk_shape: tuple[int, int],
        step_page_bound: int | None,
        staging_units: int,
        step_row_bound: int | None = None,
    ) -> tuple[int, int, torch.Tensor] | None:
        """``(num_requests, layer_index, prefill_request_ids)`` of a fetch
        that passed every §14 precondition, or None for the host path.

        Strict mode raises instead of returning None once the session is
        READY. Nothing is launched.
        """
        session = self._peer_fetch
        assert session is not None
        lookup = self._peer_fetch_request_ids
        if lookup is None:
            if peer_fetch_strict() and session.ready:
                raise PeerFetchUnavailable(
                    "peer-fetch session is READY but has no request-id "
                    "lookup configured"
                )
            return None

        num_requests = len(identity.ordinal_to_request)
        # One query row can select at most ``topk`` distinct pages, and every row
        # of every request in the batch could miss — but never more pages than
        # a request has. The arena was sized with that capped per-request
        # bound, so the check must use it too: the uncapped index_topk bound
        # would reject batches the arena was deliberately built to serve.
        miss_page_bound = topk_shape[0] * topk_shape[1]
        per_request_cap = getattr(
            getattr(self._arena, "geometry", None), "max_pages_per_request", 0
        )
        if per_request_cap:
            miss_page_bound = min(miss_page_bound, topk_shape[0] * per_request_cap)
        if step_page_bound is not None:
            miss_page_bound = min(miss_page_bound, step_page_bound)
        # Token-addressed staging bounds the event's staged rows instead of
        # its slots: per row at most the rows the arena was sized for.
        geometry = getattr(self._arena, "geometry", None)
        row_bound = None
        if getattr(geometry, "token_rows", False):
            row_bound = topk_shape[0] * geometry.max_rows_per_request
            if step_row_bound is not None:
                row_bound = min(row_bound, step_row_bound)
        memo = self._peer_fetch_step_memo
        use_memo = _publish_batch_step_enabled()
        if use_memo and not memo.matches(identity, session, lookup):
            memo.reset(identity, session, lookup)
        try:
            # The producer's layer ordinal is negotiated, so it is resolved
            # per step rather than captured at install time. It is per-layer
            # data living on the step memo: one dict lookup per layer.
            remote_name = self._remote_layer_name
            layer_index = memo.layer_indices.get(remote_name) if use_memo else None
            if layer_index is None:
                layer_index = session.layer_index(remote_name)
                if use_memo:
                    memo.layer_indices[remote_name] = layer_index
            eligibility_key = (num_requests, miss_page_bound, staging_units, row_bound)
            if use_memo and memo.eligibility_key == eligibility_key:
                prefill_request_ids = memo.prefill_ids
                reason = memo.eligibility_error
            else:
                prefill_request_ids, reason = self._peer_fetch_eligibility(
                    session=session,
                    lookup=lookup,
                    identity=identity,
                    num_requests=num_requests,
                    miss_page_bound=miss_page_bound,
                    staging_units=staging_units,
                    row_bound=row_bound,
                )
                if use_memo:
                    memo.prefill_ids = prefill_request_ids
                    memo.eligibility_key = eligibility_key
                    memo.eligibility_error = reason
            if reason is not None:
                raise PeerFetchUnavailable(reason)
        except PeerFetchUnavailable as reason:
            # Strict default: once the session is READY, an eligibility
            # failure is a real fault (capacity, unroutable ids), not a
            # reason to silently degrade ~30x to the host path. Raise into
            # the caller's fault-consensus channel. Before READY (the
            # negotiation window) the fallback stays.
            if peer_fetch_strict() and session.ready:
                raise
            logger.debug(
                "Unified KV layer %s falls back to the host path: %s",
                self._layer_name,
                reason,
            )
            return None
        return num_requests, layer_index, prefill_request_ids

    def reserve_publish(
        self,
        *,
        req_ids: torch.Tensor,
        topk_indices: torch.Tensor,
        page_stride: int | None,
        request_ids: tuple[str | None, ...] | None = None,
        request_generations: tuple[int, ...] | None = None,
        token_request_ids: tuple[str | None, ...] | None = None,
        token_request_generations: tuple[int, ...] | None = None,
        full_pages_per_request: int = -1,
        step_page_bound: int | None = None,
        staging_units: int = 1,
        grouping: tuple[int, int, bool] | None = None,
        step_row_bound: int | None = None,
        active_words: int = 0,
    ) -> PublishReservation | None:
        """Set up this layer's fused publish ahead of its detect.

        ``grouping`` is ``(num_requests, pages_cap, token_counts)`` of the
        admission grouping the fused pair should also produce; it is dropped
        unless the batch's request ordinals are its rows.

        Runs every host-side precondition :meth:`submit` would and allocates
        the fetch sequence, so the detect can mark the fetched pages
        (detect_mark) and :meth:`submit` with the returned reservation
        publishes and maps them in one launch. None leaves the layer on the
        unfused path; strict mode raises like :meth:`submit`.
        """
        session = self._peer_fetch
        if (
            session is None
            or page_stride is None
            or not session.ready
            or not getattr(session, "supports_fused_publish", False)
        ):
            return None
        n_tokens, width = topk_indices.shape
        if n_tokens == 0 or width > 2048 or req_ids.shape != (n_tokens,):
            return None
        identity = self._resolve_token_identity(
            req_ids=req_ids,
            n_tokens=n_tokens,
            request_ids=request_ids,
            request_generations=request_generations,
            token_request_ids=token_request_ids,
            token_request_generations=token_request_generations,
        )
        preamble = self._peer_fetch_preamble(
            identity=identity,
            topk_shape=(n_tokens, width),
            step_page_bound=step_page_bound,
            staging_units=staging_units,
            step_row_bound=step_row_bound,
        )
        if preamble is None:
            return None
        num_requests, layer_index, prefill_request_ids = preamble
        device = topk_indices.device
        token_to_request = self._peer_fetch_token_to_request(identity, device)
        prefill_request_ids = self._peer_fetch_stage_prefill_ids(
            device, prefill_request_ids, identity
        )
        producer_slots = None
        multi_sessions: tuple[Any, ...] = ()
        multi_fetch_seqs: tuple[int, ...] = ()
        if getattr(session, "is_multi_producer", False):
            slot_lookup = self._peer_fetch_producer_slots
            raw_slots = (
                slot_lookup(identity.ordinal_to_request)
                if slot_lookup is not None
                else None
            )
            if raw_slots is not None:
                producer_slots = self._peer_fetch_stage_producer_slots(
                    device, raw_slots, identity
                )
                multi_sessions = session.multi_sessions
                multi_fetch_seqs = tuple(s.reserve_fetch_seq() for s in multi_sessions)
        primary_seq = (
            multi_fetch_seqs[0] if multi_fetch_seqs else session.reserve_fetch_seq()
        )
        # The admission groups by batch row and the publish by request
        # ordinal; they coincide when every request has exactly one row.
        group_rows, group_cap, group_counts = grouping or (0, 0, False)
        if group_cap and not (
            num_requests == group_rows and self._rows_are_ordinals(identity)
        ):
            group_cap = 0
        return PublishReservation(
            grouping_pages_cap=group_cap,
            grouping_counts=bool(group_cap) and group_counts,
            active_words=active_words,
            acc=fused_publish_accumulators(device, page_stride),
            session=session,
            identity=identity,
            fetch_seq=primary_seq,
            layer_index=layer_index,
            num_requests=num_requests,
            token_to_request=token_to_request,
            prefill_request_ids=prefill_request_ids,
            full_pages_per_request=full_pages_per_request,
            row_masks=bool(session.row_masks),
            flush_all=n_tokens != num_requests,
            producer_slots=producer_slots,
            multi_sessions=multi_sessions,
            multi_fetch_seqs=multi_fetch_seqs,
        )

    def _rows_are_ordinals(self, identity: _TokenIdentity) -> bool:
        """Whether batch request row i maps monotonically to request ordinal i.

        Supports both 1-row-per-request decode and contiguous multi-row MTP
        decode (where request r owns a contiguous run of rows with ordinal r),
        since both AdmissionWorker and publish_and_map group by request ordinal.
        Memoized with the step's identity.
        """
        memo = UnifiedKVStagingProvider._rows_are_ordinals_memo
        if memo is None or memo[0] is not identity:
            ordinals = identity.token_request_ordinals
            n = len(identity.ordinal_to_request)
            m = ordinals.numel()
            if m >= n and n > 0:
                if m == n:
                    ok = bool(
                        torch.equal(ordinals, torch.arange(n, dtype=ordinals.dtype))
                    )
                else:
                    # Monotonically non-decreasing starting at 0, stepping by
                    # at most +1, and reaching n - 1: request r is batch row r.
                    diffs = ordinals[1:] - ordinals[:-1]
                    ok = bool(
                        int(ordinals[0].item()) == 0
                        and int(ordinals[-1].item()) == n - 1
                        and bool((diffs >= 0).all().item())
                        and bool((diffs <= 1).all().item())
                    )
            else:
                ok = False
            memo = (identity, ok)
            UnifiedKVStagingProvider._rows_are_ordinals_memo = memo
        return memo[1]

    def _rows_are_uniform_ordinals(
        self, identity: _TokenIdentity, rows_per_req: int
    ) -> bool:
        """Whether request r owns exactly rows [r * k, (r + 1) * k) for k = rows_per_req.

        Memoized with the step's identity so every layer pays O(1).
        """
        if rows_per_req <= 0:
            return False
        if rows_per_req == 1:
            return (
                identity.token_request_ordinals.numel()
                == len(identity.ordinal_to_request)
                and self._rows_are_ordinals(identity)
            )
        memo = UnifiedKVStagingProvider._rows_are_uniform_ordinals_memo
        if memo is None or memo[0] is not identity or memo[1] != rows_per_req:
            ordinals = identity.token_request_ordinals
            n = len(identity.ordinal_to_request)
            m = ordinals.numel()
            if n > 0 and m == n * rows_per_req:
                expected = torch.arange(n, dtype=ordinals.dtype).repeat_interleave(
                    rows_per_req
                )
                ok = bool(torch.equal(ordinals, expected))
            else:
                ok = False
            memo = (identity, rows_per_req, ok)
            UnifiedKVStagingProvider._rows_are_uniform_ordinals_memo = memo
        return memo[2]

    def _fused_grouping_buffer(self, device: torch.device, words: int) -> torch.Tensor:
        """This layer's admission grouping block for the fused publish; the
        worker copies it back a few layers later at most."""
        buffer = self._fused_grouping
        if buffer is None or buffer.device != device or buffer.numel() < words:
            buffer = torch.zeros(words, dtype=torch.int32, device=device)
            self._fused_grouping = buffer
        return buffer

    def _fused_plan_buffers(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """This layer's (offsets, page ids, total) for the fused publish.

        Per layer, so a deferred page-slot resolver still reads its own
        fetch's plan; the page ids cover the whole arena (or per-event page
        bound when token-addressed), the most any event can stage.
        """
        buffers = self._fused_plan
        arena = self._arena
        max_pages = max(
            1,
            arena.capacity_pages,
            int(getattr(arena, "event_page_capacity", 0) or 0)
            * int(getattr(arena, "partitions", 1) or 1),
        )
        if (
            buffers is None
            or buffers[1].device != device
            or buffers[1].numel() < max_pages
        ):
            i32 = dict(dtype=torch.int32, device=device)
            buffers = (
                torch.zeros(self._peer_fetch.max_batch_requests + 1, **i32),
                torch.zeros(max_pages, **i32),
                torch.zeros(1, **i32),
            )
            self._fused_plan = buffers
        return buffers

    def _check_fused_publish(
        self,
        *,
        reservation: PublishReservation,
        topk_indices: torch.Tensor,
        is_remote: torch.Tensor,
        is_valid: torch.Tensor,
        slot_base: int,
        slot_count: int,
        max_miss_pages: int,
        plan: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        row_masks: torch.Tensor | None,
        whole_pages: torch.Tensor | None,
        staging_rows: torch.Tensor | None,
        indices: torch.Tensor,
        counts: torch.Tensor,
    ) -> None:
        """UNIFIED_KV_FUSED_PUBLISH_CHECK: every N-th fused publish, rerun the
        four-kernel chain without the wire and count differing outputs."""
        self._fused_checks += 1
        if self._fused_checks % FUSED_PUBLISH_CHECK_EVERY:
            return
        session = reservation.session
        ext = session._ext
        block = session.geometry.storage_block_size
        masks: dict[str, Any] = {}
        if reservation.row_masks:
            assert row_masks is not None and whole_pages is not None
            masks = dict(
                row_masks_out=torch.zeros_like(row_masks),
                full_pages_per_request=reservation.full_pages_per_request,
                whole_pages_out=torch.zeros_like(whole_pages),
            )
            if staging_rows is not None:
                masks["staging_rows_out"] = torch.zeros_like(staging_rows)
                masks["max_staging_rows"] = slot_count * block
        offsets, page_ids, total = ext.build_and_publish_plan(
            topk_indices,
            is_remote,
            is_valid,
            reservation.token_to_request,
            reservation.prefill_request_ids,
            reservation.num_requests,
            block,
            reservation.fetch_seq,
            reservation.layer_index,
            max_miss_pages=max_miss_pages,
            staging_slot_base=slot_base,
            **masks,
        )
        shadow_indices, shadow_counts = ext.map_staging_token_indices(
            topk_indices,
            is_remote,
            is_valid,
            reservation.token_to_request,
            offsets,
            page_ids,
            block,
            staging_slot_base=slot_base,
            row_masks=masks.get("row_masks_out"),
            **(
                {"staging_rows": masks["staging_rows_out"]}
                if "staging_rows_out" in masks
                else {}
            ),
        )
        fused_offsets, fused_pages, fused_total = plan
        pages = int(total.item())
        differs = []
        if int(fused_total.item()) != pages:
            differs.append("total")
        if not torch.equal(fused_offsets, offsets):
            differs.append("offsets")
        if not torch.equal(fused_pages[:pages], page_ids[:pages]):
            differs.append("page_ids")
        if masks:
            if not torch.equal(row_masks[:pages], masks["row_masks_out"][:pages]):
                differs.append("row_masks")
            if not torch.equal(whole_pages[:pages], masks["whole_pages_out"][:pages]):
                differs.append("whole_pages")
            if staging_rows is not None and not torch.equal(
                staging_rows[:pages], masks["staging_rows_out"][:pages]
            ):
                differs.append("staging_rows")
        if not torch.equal(indices, shadow_indices):
            differs.append("staging_indices")
        if not torch.equal(counts, shadow_counts):
            differs.append("staging_counts")
        stats = UnifiedKVStagingProvider._fused_check_stats
        stats[0] += 1
        stats[1] += bool(differs)
        if differs:
            logger.warning(
                "UKV fused publish check %s fetch_seq=%d differs: %s",
                self._layer_name,
                reservation.fetch_seq,
                ",".join(differs),
            )
        if stats[0] % 200 == 1 or differs:
            logger.info(
                "UKV fused publish check: checks=%d mismatched=%d",
                stats[0],
                stats[1],
            )

    def _publish_peer_fetch(
        self,
        *,
        session,
        is_valid: torch.Tensor,
        topk_indices: torch.Tensor,
        is_remote: torch.Tensor,
        storage_block_size: int,
        identity: _TokenIdentity,
        num_requests: int,
        layer_index: int,
        prefill_request_ids: torch.Tensor,
        token_to_request: torch.Tensor,
        backend_publish: bool,
        full_pages_per_request: int,
        step_page_bound: int | None,
        staging_units: int,
        reservation: PublishReservation | None,
    ) -> PreparedStagingFetch:
        device = topk_indices.device
        topk_i32 = (
            topk_indices
            if topk_indices.dtype == torch.int32
            else topk_indices.to(dtype=torch.int32)
        )
        # topk_i32 and is_remote are read by the publish/map kernels
        # unchanged: their sources are persistent buffers, and the next
        # layer's rewrite is ordered behind this layer's publish by the flag
        # protocol itself (detect(i+1) follows graph(i) whose spin exits only
        # after the release that follows publish(i)'s reads — plan §1).
        # Only the two step-invariant, allocator-owned inputs are staged.
        if reservation is None:
            is_valid, prefill_request_ids = self._peer_fetch_stage_publish_inputs(
                device=device,
                is_valid=is_valid,
                prefill_request_ids=prefill_request_ids,
                identity=identity,
                stage_valid=backend_publish,
            )
        # No is_remote & is_valid precompute: both peer-fetch kernels take
        # the two masks separately and combine them in-kernel.
        fused_launch = None
        fused_grouping = None

        arena = self._arena
        # The producer writes this event's staging only once it observes the
        # request the current stream publishes below.
        worker_workspace = isinstance(arena, WorkerStagingWorkspace)
        fetch_epoch = (
            arena.begin_event(
                self._namespace_id, stream_ordered=True, units=staging_units
            )
            if worker_workspace
            else arena.begin_event(self._namespace_id)
        )
        # Double-buffered workspaces alternate the half an event writes; the
        # producer needs the absolute slot base to address the right half.
        partition = arena.current_partition if worker_workspace else 0
        slot_base = arena.partition_slot_base(partition) if worker_workspace else 0
        slot_count = (
            arena.span_pages(partition) if worker_workspace else arena.capacity_pages
        )
        row_masks, whole_pages = (
            self._row_mask_buffer(device, slot_base, slot_count)
            if session.row_masks
            else (None, None)
        )
        # Token-addressed staging: the event owns its pages' plan entries and
        # slot_count slots of rows, both enforced on the device.
        token_rows = bool(getattr(session, "token_rows", False))
        staging_rows = (
            self._staging_rows_buffer(device, slot_base, slot_count)
            if token_rows
            else None
        )
        row_caps = (
            dict(
                staging_rows_out=staging_rows,
                max_staging_rows=slot_count * storage_block_size,
            )
            if token_rows
            else {}
        )
        try:
            # Step 4's outputs live in persistent per-shape buffers so
            # captured fused segments can read them without a staging copy;
            # select them up front — the backend path fills them off-thread.
            plan_indices, plan_counts = self.persistent_remote_index_buffers(
                device=topk_i32.device,
                dtype=torch.int32,
                topk_shape=tuple(topk_i32.shape),
            )
            if backend_publish:
                # plan §6: publish + map launch on the backend publish
                # thread. The wait event recorded inside backend_publish
                # (current stream, here) follows this layer's detect launch
                # and the previous layer's fused replay + consumed record,
                # covering both ordering edges. The flag release rides the
                # map kernel's completion on the publish stream.
                task_id, fetch_seq = session.backend_publish(
                    topk_i32=topk_i32,
                    is_remote=is_remote,
                    is_valid=is_valid,
                    token_to_request=token_to_request,
                    prefill_request_ids=prefill_request_ids,
                    num_requests=num_requests,
                    layer_index=layer_index,
                    staging_slot_base=slot_base,
                    out_indices=plan_indices,
                    out_counts=plan_counts,
                    flag_slot_ptr=session.publish_flag_slot_ptr(self.publish_flag_slot),
                    row_masks_out=row_masks,
                    full_pages_per_request=full_pages_per_request,
                    whole_pages_out=whole_pages,
                    **row_caps,
                )
                staging_token_indices = plan_indices
                staging_token_counts = plan_counts
                request_page_offsets = None
                logical_page_ids = None
                total_pages = None
                page_slot_resolver: _PeerFetchPageSlots | _PeerFetchBackendPageSlots = (
                    _PeerFetchBackendPageSlots(
                        namespace_id=self._namespace_id,
                        ordinal_to_request=identity.ordinal_to_request,
                        generation_by_ordinal=identity.generation_by_ordinal,
                        session=session,
                        task_id=task_id,
                        staging_slot_base=slot_base,
                        whole_pages=whole_pages if token_rows else None,
                    )
                )
            elif reservation is not None:
                # Steps 3-4 in one launch over detect_mark's marks; it waits
                # for the slot itself, as the unfused publish does.
                request_page_offsets, logical_page_ids, total_pages = (
                    self._fused_plan_buffers(device)
                )
                offsets_buffer = request_page_offsets
                request_page_offsets = request_page_offsets[: num_requests + 1]
                fetch_seq = reservation.fetch_seq
                max_miss_pages = (
                    row_masks.numel()
                    if token_rows
                    else (slot_count if step_page_bound is not None else 0)
                )
                grouping = None
                if reservation.grouping_pages_cap:
                    cap = reservation.grouping_pages_cap
                    flag_len = (
                        0 if whole_pages is None else min(whole_pages.numel(), cap)
                    )
                    words = (
                        2
                        + 2 * (num_requests + 1)
                        + (3 if reservation.grouping_counts else 2) * cap
                        + (flag_len + 3) // 4
                    )
                    grouping = (self._fused_grouping_buffer(device, words), flag_len)
                    fused_grouping = (
                        grouping[0].data_ptr(),
                        cap,
                        flag_len,
                        reservation.grouping_counts,
                    )
                publish_args = dict(
                    reservation=reservation,
                    topk_indices=topk_i32,
                    is_remote=is_remote,
                    is_valid=is_valid,
                    staging_slot_base=slot_base,
                    offsets_out=request_page_offsets,
                    page_ids_out=logical_page_ids,
                    total_out=total_pages,
                    out_indices=plan_indices,
                    out_counts=plan_counts,
                    row_masks_out=row_masks,
                    whole_pages_out=whole_pages,
                    max_miss_pages=max_miss_pages,
                    grouping=grouping,
                    **row_caps,
                )
                if reservation.deferred:
                    mask_buffers = (
                        self._row_mask_buffers[(device, 0)]
                        if row_masks is not None
                        else ()
                    )
                    rows_buffers = (
                        (self._staging_rows_buffers[device],) if token_rows else ()
                    )
                    acc = reservation.acc
                    dpm = getattr(reservation, "detect_publish_map_args", None)
                    dpm_active_pages = (
                        int(dpm["active_pages"]) if dpm is not None else 0
                    )
                    fused_launch = FusedPublishLaunch(
                        launch=lambda: session.publish_and_map(**publish_args),
                        tensors=(
                            acc.bitmap,
                            acc.row_mask_acc,
                            acc.selected_counts,
                            acc.sync,
                            offsets_buffer,
                            logical_page_ids,
                            total_pages,
                            reservation.prefill_request_ids,
                            reservation.token_to_request,
                            plan_indices,
                            plan_counts,
                            *mask_buffers,
                            *rows_buffers,
                            *(() if grouping is None else (acc.selected, grouping[0])),
                            *(
                                ()
                                if reservation.producer_slots is None
                                else (reservation.producer_slots,)
                            ),
                        ),
                        scalars=(
                            "publish",
                            num_requests,
                            layer_index,
                            reservation.full_pages_per_request,
                            reservation.row_masks,
                            token_rows,
                            reservation.counts,
                            reservation.grouping_pages_cap,
                            reservation.grouping_counts,
                            session.control_ptr,
                            tuple(
                                int(s.control_ptr) for s in reservation.multi_sessions
                            ),
                            dpm_active_pages,
                        ),
                        update=(
                            fetch_seq,
                            slot_base,
                            max_miss_pages,
                            logical_page_ids.numel(),
                            0 if row_masks is None else row_masks.data_ptr(),
                            0 if whole_pages is None else whole_pages.data_ptr(),
                            0 if row_masks is None else row_masks.numel(),
                            0 if grouping is None else grouping[1],
                        ),
                        ext=session._ext,
                        reservation=reservation,
                        token_rows_update=(
                            (
                                staging_rows.data_ptr(),
                                slot_count * storage_block_size,
                            )
                            if token_rows
                            else None
                        ),
                        multi_fetch_seqs=reservation.multi_fetch_seqs,
                        active_words=reservation.active_words,
                        single_node_dpm=(dpm is not None),
                        check=(
                            functools.partial(
                                self._check_fused_publish,
                                reservation=reservation,
                                topk_indices=topk_i32,
                                is_remote=is_remote,
                                is_valid=is_valid,
                                slot_base=slot_base,
                                slot_count=slot_count,
                                max_miss_pages=max_miss_pages,
                                plan=(
                                    request_page_offsets,
                                    logical_page_ids,
                                    total_pages,
                                ),
                                row_masks=row_masks,
                                whole_pages=whole_pages,
                                staging_rows=staging_rows,
                                indices=plan_indices,
                                counts=plan_counts,
                            )
                            if FUSED_PUBLISH_CHECK_EVERY > 0
                            else None
                        ),
                    )
                else:
                    session.publish_and_map(**publish_args)
                staging_token_indices = plan_indices
                staging_token_counts = plan_counts
                if FUSED_PUBLISH_CHECK_EVERY > 0 and not reservation.deferred:
                    self._check_fused_publish(
                        reservation=reservation,
                        topk_indices=topk_i32,
                        is_remote=is_remote,
                        is_valid=is_valid,
                        slot_base=slot_base,
                        slot_count=slot_count,
                        max_miss_pages=max_miss_pages,
                        plan=(request_page_offsets, logical_page_ids, total_pages),
                        row_masks=row_masks,
                        whole_pages=whole_pages,
                        staging_rows=staging_rows,
                        indices=plan_indices,
                        counts=plan_counts,
                    )
                if not getattr(session, "supports_in_stream_completion", False):
                    session.enqueue_completion_wait(fetch_seq)
                page_slot_resolver = _PeerFetchPageSlots(
                    namespace_id=self._namespace_id,
                    ordinal_to_request=identity.ordinal_to_request,
                    generation_by_ordinal=identity.generation_by_ordinal,
                    request_page_offsets=request_page_offsets,
                    logical_page_ids=logical_page_ids,
                    total_pages=total_pages,
                    staging_slot_base=slot_base,
                    whole_pages=whole_pages if token_rows else None,
                )
            else:
                # The slot-wait runs inside ukv_publish_miss_pages_kernel: its
                # thread-0 spin is what actually gates the payload write (it is
                # also the only wait that can skip the write on timeout), so no
                # side-stream pre-wait is issued here.
                # Step 3: writes the whole FetchRequest, then release-stores
                # request_ready=1. Past this line there is no fallback.
                (
                    request_page_offsets,
                    logical_page_ids,
                    total_pages,
                    fetch_seq,
                ) = session.publish(
                    topk_indices=topk_i32,
                    is_remote=is_remote,
                    is_valid=is_valid,
                    token_to_request=token_to_request,
                    prefill_request_ids=prefill_request_ids,
                    num_requests=num_requests,
                    layer_index=layer_index,
                    staging_slot_base=slot_base,
                    row_masks_out=row_masks,
                    full_pages_per_request=full_pages_per_request,
                    whole_pages_out=whole_pages,
                    # A step bound is tighter than the arena's sizing bound,
                    # so the device enforces the event's slots as well; a
                    # token-addressed event its pages' plan entries.
                    **(
                        {"max_miss_pages": row_masks.numel()}
                        if token_rows
                        else {"max_miss_pages": slot_count}
                        if step_page_bound is not None
                        else {}
                    ),
                    **row_caps,
                )
                # Step 4: the same compact positions become staging token
                # indices.
                staging_token_indices, staging_token_counts = (
                    session.map_staging_token_indices(
                        topk_indices=topk_i32,
                        is_remote=is_remote,
                        is_valid=is_valid,
                        token_to_request=token_to_request,
                        request_page_offsets=request_page_offsets,
                        logical_page_ids=logical_page_ids,
                        staging_slot_base=slot_base,
                        out_indices=plan_indices,
                        out_counts=plan_counts,
                        row_masks=row_masks,
                        staging_rows=staging_rows,
                    )
                )
                # Steps 5-8, legacy path: the side-stream completion spin is
                # queued now and joined by ``wait()`` after local attention.
                # The in-stream path skips it — the spin runs on the calling
                # stream (or inside the fused segment graph) instead.
                if not getattr(session, "supports_in_stream_completion", False):
                    session.enqueue_completion_wait(fetch_seq)
                page_slot_resolver = _PeerFetchPageSlots(
                    namespace_id=self._namespace_id,
                    ordinal_to_request=identity.ordinal_to_request,
                    generation_by_ordinal=identity.generation_by_ordinal,
                    request_page_offsets=request_page_offsets,
                    logical_page_ids=logical_page_ids,
                    total_pages=total_pages,
                    staging_slot_base=slot_base,
                    whole_pages=whole_pages if token_rows else None,
                )

            if _fetch_trace_path is not None:
                # Debug-only fetch telemetry (UNIFIED_KV_FETCH_TRACE): one
                # JSONL record per published fetch, for offline copy-engine
                # latency analysis. The D2H read makes this unsuitable for
                # production runs.
                try:
                    if request_page_offsets is None:
                        # Backend publish: pull the outputs off the worker
                        # (synchronizes with the publish thread; debug only).
                        request_page_offsets, logical_page_ids, total_pages = (
                            session.publish_outputs(task_id)
                        )
                    _record_fetch_trace(
                        fetch_seq=fetch_seq,
                        layer_name=self._layer_name,
                        layer_index=layer_index,
                        num_requests=num_requests,
                        request_page_offsets=request_page_offsets,
                        logical_page_ids=logical_page_ids,
                        prefill_request_ids=prefill_request_ids,
                    )
                except Exception:
                    logger.debug("fetch trace write failed", exc_info=True)

            return PreparedStagingFetch(
                fused_launch=fused_launch,
                fused_grouping=fused_grouping,
                staging_cache=self._peer_fetch_staging_cache(storage_block_size),
                staging_token_indices=self._unsqueezed(staging_token_indices),
                staging_token_counts=staging_token_counts,
                remote_indices_2d=staging_token_indices,
                ticket=_PeerFetchStagingTicket(session, fetch_seq),
                namespace_id=self._namespace_id,
                fetch_epoch=fetch_epoch,
                layer_name=self._layer_name,
                # §15: the page identities only exist on the device. Reading
                # them back costs a synchronization, so it is deferred until a
                # host consumer such as the worker LRU actually asks.
                page_slot_resolver=page_slot_resolver,
                compact_slots=True,
                staging_slot_base=slot_base,
                staging_slot_count=slot_count,
                staging_partition=partition,
                consumed_event=(
                    None if worker_workspace else self._consumed_event_ring.next(device)
                ),
                row_masks=row_masks,
                whole_pages=whole_pages,
                staging_rows=staging_rows,
                partial_rows=row_masks is not None and full_pages_per_request >= 0,
            )
        except Exception:
            # A failure after publication cannot be unwound, but the arena event
            # still has to be closed so the terminal error is the visible one.
            arena.release_event(self._namespace_id, fetch_epoch)
            raise

    def submit(
        self,
        *,
        req_ids: torch.Tensor,
        is_valid: torch.Tensor,
        topk_indices: torch.Tensor,
        is_remote: torch.Tensor,
        storage_block_size: int,
        request_ids: tuple[str | None, ...] | None = None,
        request_generations: tuple[int, ...] | None = None,
        token_request_ids: tuple[str | None, ...] | None = None,
        token_request_generations: tuple[int, ...] | None = None,
        backend_publish: bool = False,
        full_pages_per_request: int = -1,
        step_page_bound: int | None = None,
        staging_units: int = 1,
        reservation: PublishReservation | None = None,
        step_row_bound: int | None = None,
    ) -> PreparedStagingFetch:
        if storage_block_size != self._geometry.storage_block_size:
            raise ValueError(
                f"storage_block_size {storage_block_size} != configured "
                f"{self._geometry.storage_block_size}."
            )
        n_tokens, topk = topk_indices.shape
        if is_remote.shape != (n_tokens, topk):
            raise ValueError(
                f"is_remote shape {tuple(is_remote.shape)} != {(n_tokens, topk)}"
            )
        if is_valid.shape != (n_tokens,):
            raise ValueError(f"is_valid shape {tuple(is_valid.shape)} != {(n_tokens,)}")
        if req_ids.shape != (n_tokens,):
            raise ValueError(f"req_ids shape {tuple(req_ids.shape)} != {(n_tokens,)}")

        identity = (
            reservation.identity
            if reservation is not None
            else self._resolve_token_identity(
                req_ids=req_ids,
                n_tokens=n_tokens,
                request_ids=request_ids,
                request_generations=request_generations,
                token_request_ids=token_request_ids,
                token_request_generations=token_request_generations,
            )
        )
        ordinal_to_request = identity.ordinal_to_request
        generation_by_ordinal = identity.generation_by_ordinal

        if self._peer_fetch is not None:
            prepared = self._submit_peer_fetch(
                is_valid=is_valid,
                topk_indices=topk_indices,
                is_remote=is_remote,
                storage_block_size=storage_block_size,
                identity=identity,
                backend_publish=backend_publish,
                full_pages_per_request=full_pages_per_request,
                step_page_bound=step_page_bound,
                staging_units=staging_units,
                reservation=reservation,
                step_row_bound=step_row_bound,
            )
            if prepared is not None:
                return prepared
        if reservation is not None:
            raise RuntimeError("a reserved fused publish fell back to the host path")
        if getattr(getattr(self._arena, "geometry", None), "token_rows", False):
            # The arena holds the rows of a token-addressed fetch, not the
            # whole pages the host path would stage.
            raise PeerFetchUnavailable(
                "token-addressed staging has no host fetch path; the peer-fetch "
                "session is not READY"
            )

        remote_valid = is_remote & is_valid.unsqueeze(1) & (topk_indices >= 0)
        remote_rows, remote_cols = torch.where(remote_valid)
        selected_indices = topk_indices[remote_rows, remote_cols]
        if remote_rows.numel():
            # Pack both metadata columns before the single D2H synchronization.
            selected_token_pages = torch.stack(
                (
                    remote_rows.to(dtype=torch.int64),
                    torch.div(
                        selected_indices,
                        storage_block_size,
                        rounding_mode="floor",
                    ).to(dtype=torch.int64),
                ),
                dim=1,
            ).cpu()
            (
                request_page_offsets,
                logical_page_ids,
                selected_to_compact_page,
            ) = _unified_kv_staging_plan(
                selected_token_pages,
                identity.token_request_ordinals,
                len(ordinal_to_request),
            )
            # The plan works in ordinal space, so the request id and generation
            # come from the ordinal tables rather than from the token rows. The
            # CSR offsets are dense over the batch, so expanding them recovers
            # the owning request of each compact page without a lookup table.
            offsets = request_page_offsets.tolist()
            page_triples = []
            for request_ordinal in range(len(ordinal_to_request)):
                request_id = ordinal_to_request[request_ordinal]
                request_generation = generation_by_ordinal[request_ordinal]
                for page_id in logical_page_ids[
                    offsets[request_ordinal] : offsets[request_ordinal + 1]
                ].tolist():
                    page_triples.append((request_id, page_id, request_generation))
            duplicate_count = selected_token_pages.shape[0] - len(page_triples)
        else:
            selected_token_pages = torch.empty((0, 2), dtype=torch.int64, device="cpu")
            selected_to_compact_page = torch.empty((0,), dtype=torch.int64)
            page_triples = []
            duplicate_count = 0
        self._record_duplicate_read(duplicate_count)

        arena = self._arena
        if isinstance(arena, WorkerStagingWorkspace):
            fetch_epoch = arena.begin_event(self._namespace_id, units=staging_units)
            partition = arena.current_partition
            slot_base = arena.partition_slot_base(partition)
            slot_count = arena.span_pages(partition)
        else:
            fetch_epoch = arena.begin_event(self._namespace_id)
            partition = 0
            slot_base = 0
            slot_count = arena.capacity_pages
        ticket: StagingFetchTicket | None = None
        transitioned = False
        page_keys: tuple[ResidencyKey, ...] = ()
        fetched_page_keys: tuple[ResidencyKey, ...] = ()
        page_fetch_epochs: dict[ResidencyKey, int] = {}
        reused_retained_page_keys: list[ResidencyKey] = []
        try:
            page_key_list = [
                ResidencyKey(
                    namespace_id=self._namespace_id,
                    request_id=request_id,
                    logical_page_id=logical_page_id,
                    request_generation=request_generation,
                )
                for request_id, logical_page_id, request_generation in page_triples
            ]
            if isinstance(arena, WorkerStagingWorkspace):
                page_slot_ids = arena.reserve(
                    self._namespace_id, fetch_epoch, len(page_triples)
                )
                requests = [
                    StagingPageRequest(
                        request_id=request_id,
                        layer_name=self._layer_name,
                        namespace_id=self._namespace_id,
                        logical_page_id=logical_page_id,
                        staging_slot=staging_slot,
                        fetch_epoch=fetch_epoch,
                        request_generation=request_generation,
                    )
                    for (
                        request_id,
                        logical_page_id,
                        request_generation,
                    ), staging_slot in zip(page_triples, page_slot_ids, strict=True)
                ]
            else:
                reused_by_page = arena.reuse_retained_pages(
                    self._namespace_id,
                    self._layer_name,
                    page_triples,
                )
                slot_map: dict[tuple[str, int], int] = {}
                fetched_page_key_list: list[ResidencyKey] = []
                fetch_pages: list[tuple[str, int]] = []
                fetch_generations: list[int] = []
                for triple, key in zip(page_triples, page_key_list, strict=True):
                    request_id, logical_page_id, request_generation = triple
                    retained = reused_by_page.get(triple)
                    if retained is None:
                        fetch_pages.append((request_id, logical_page_id))
                        fetch_generations.append(request_generation)
                        fetched_page_key_list.append(key)
                        continue

                    slot_map[(request_id, logical_page_id)] = retained.staging_block_id
                    page_fetch_epochs[key] = retained.key.fetch_epoch
                    reused_retained_page_keys.append(key)

                claimed = arena.claim(self._namespace_id, fetch_pages)
                slot_map.update(claimed)
                # ``claim`` returns one slot per distinct page, so the shortfall is
                # exactly the number of pages the backend would have read twice.
                self._record_backend_duplicate_reads(len(fetch_pages) - len(claimed))
                page_keys = tuple(page_key_list)
                fetched_page_keys = tuple(fetched_page_key_list)
                page_fetch_epochs.update(
                    (key, fetch_epoch) for key in fetched_page_keys
                )
                fetch_slots = [slot_map[page] for page in fetch_pages]
                if self._residency_store is not None and fetched_page_keys:
                    self._residency_store.ensure_remote_many(fetched_page_keys)
                    self._residency_store.transition_many(
                        [
                            {
                                "key": key,
                                "expected_state": PageResidencyState.REMOTE,
                                "target_state": PageResidencyState.FETCHING,
                                "staging_slot": staging_slot,
                                "fetch_epoch": fetch_epoch,
                                "reason": "staging_submit",
                            }
                            for key, staging_slot in zip(
                                fetched_page_keys, fetch_slots, strict=True
                            )
                        ]
                    )
                    transitioned = True
                requests = [
                    StagingPageRequest(
                        request_id=request_id,
                        layer_name=self._layer_name,
                        namespace_id=self._namespace_id,
                        logical_page_id=page_id,
                        staging_slot=staging_slot,
                        fetch_epoch=fetch_epoch,
                        request_generation=request_generation,
                    )
                    for (request_id, page_id), staging_slot, request_generation in zip(
                        fetch_pages, fetch_slots, fetch_generations, strict=True
                    )
                ]
                try:
                    page_slot_ids = [
                        slot_map[(request_id, logical_page_id)]
                        for request_id, logical_page_id, _ in page_triples
                    ]
                except KeyError as exc:
                    raise RuntimeError(
                        f"Unified KV page {exc.args[0]!r} was selected but not claimed."
                    ) from exc

            ticket = (
                self._fetch_backend.submit_batch(requests)
                if requests
                else _CompletedStagingFetchTicket()
            )

            rows, *tail = topk_indices.shape
            buffer_key = (topk_indices.device, topk_indices.dtype, tuple(tail))

            def alloc_rows(n: int) -> torch.Tensor:
                return topk_indices.new_empty((n, *tail))

            slot_ids = bucketed_rows(
                self._slot_id_buffers, buffer_key, rows, alloc_rows
            )
            slot_ids.fill_(UNSELECTED_SLOT)
            page_slots = tuple(zip(page_key_list, page_slot_ids, strict=True))
            if selected_token_pages.shape[0]:
                # One tensor build instead of a scalar assignment per page: an
                # element-wise ``__setitem__`` costs microseconds and this loop
                # runs for every page of every layer of every decode step.
                unique_slot_bases_cpu = torch.tensor(
                    [slot * storage_block_size for slot in page_slot_ids],
                    dtype=topk_indices.dtype,
                )
                slot_bases = unique_slot_bases_cpu.index_select(
                    0, selected_to_compact_page
                ).to(device=topk_indices.device)
                offsets = selected_indices.remainder(storage_block_size).to(
                    dtype=topk_indices.dtype
                )
                slot_ids[remote_rows, remote_cols] = slot_bases + offsets
            compacted_slot_ids, compacted_remote_lens = compact_selected_slots(slot_ids)
            remote_indices = bucketed_rows(
                self._remote_index_buffers, buffer_key, rows, alloc_rows
            )
            remote_indices.copy_(compacted_slot_ids)
            lens_tail = tuple(compacted_remote_lens.shape[1:])
            remote_lens = bucketed_rows(
                self._remote_lens_buffers,
                (topk_indices.device, compacted_remote_lens.dtype, lens_tail),
                rows,
                lambda n: compacted_remote_lens.new_empty((n, *lens_tail)),
            )
            remote_lens.copy_(compacted_remote_lens)
            arena_buffer = self._arena.buffer
            assert arena_buffer is not None
            payload_elements = storage_block_size * self._token_bytes
            if payload_elements != self._geometry.payload_bytes:
                raise RuntimeError(
                    f"Unified KV FlashMLA payload {payload_elements} != configured "
                    f"{self._geometry.payload_bytes}."
                )
            staging_cache = arena_buffer[:, :payload_elements].view(
                arena_buffer.shape[0], storage_block_size, self._token_bytes
            )
            assert ticket is not None
            retained_keys = tuple(reused_retained_page_keys)
            return PreparedStagingFetch(
                staging_cache=staging_cache,
                staging_token_indices=remote_indices.unsqueeze(1),
                staging_token_counts=remote_lens,
                ticket=ticket,
                namespace_id=self._namespace_id,
                fetch_epoch=fetch_epoch,
                page_keys=page_keys,
                page_slots=page_slots,
                page_fetch_epochs=tuple(page_fetch_epochs.items()),
                page_fetch_epoch_map=page_fetch_epochs,
                fetched_page_keys=fetched_page_keys,
                layer_name=self._layer_name,
                retained_page_keys=retained_keys,
                reused_retained_page_keys=retained_keys,
                staging_slot_base=slot_base,
                staging_slot_count=slot_count,
                staging_partition=partition,
            )
        except Exception:
            try:
                if transitioned and self._residency_store is not None:
                    self._transition_to_remote(
                        fetched_page_keys,
                        fetch_epoch,
                        expected=PageResidencyState.FETCHING,
                    )
            finally:
                try:
                    if ticket is not None:
                        ticket.close()
                finally:
                    self._arena.release_event(self._namespace_id, fetch_epoch)
            raise

    def copy_staged_page_to_persistent(
        self,
        prepared: PreparedStagingFetch,
        target_cache: torch.Tensor,
        target_block_id: int,
        *,
        page_key: ResidencyKey | tuple[str, int] | None = None,
    ) -> None:
        """Copy a selected staged page into this provider's layer cache."""
        self._check_whole_pages(prepared, "copy a staged page")
        try:
            copy_staged_page_to_persistent(
                prepared,
                target_cache,
                target_block_id,
                self._layer_name,
                page_key=page_key,
            )
            self._record_copy()
        except Exception:
            self._record_rejected()
            try:
                self.abort(prepared)
            finally:
                raise

    def copy_staging_slots_to_persistent(
        self,
        prepared: PreparedStagingFetch,
        target_cache: torch.Tensor,
        source_slots: Sequence[int],
        target_block_ids: Sequence[int],
    ) -> None:
        """Batched slot copy for a compact-layout fetch (position == slot).

        The caller resolves pages to arena slots by position arithmetic, so
        no page-slot table is materialized; all of one layer's remaps copy in
        a single indexed pass.
        """
        if not prepared.compact_slots:
            raise ValueError(
                "Slot-indexed copy requires a compact-layout staging fetch."
            )
        self._check_whole_pages(prepared, "copy staging slots")
        if prepared.released:
            raise RuntimeError("Cannot copy a released Unified KV staging fetch.")
        if prepared.layer_name and prepared.layer_name != self._layer_name:
            raise ValueError(
                f"Staged fetch belongs to layer {prepared.layer_name!r}, not "
                f"{self._layer_name!r}."
            )
        try:
            copy_staging_slots_to_persistent(
                prepared.staging_cache,
                target_cache,
                [slot + prepared.staging_slot_base for slot in source_slots],
                target_block_ids,
            )
            self._record_copy()
        except Exception:
            self._record_rejected()
            try:
                self.abort(prepared)
            finally:
                raise

    def copy_retained_page_to_persistent(
        self,
        target_cache: torch.Tensor,
        target_block_id: int,
        *,
        request_id: str,
        logical_page_id: int,
        fetch_epoch: int,
        request_generation: int = 0,
    ) -> None:
        """Copy a retained page selected by a later admission command."""
        source_slot = self.lookup_retained(
            request_id, logical_page_id, fetch_epoch, request_generation
        )
        if source_slot == NO_STAGING_SLOT:
            self._record_rejected()
            raise RuntimeError("Retained Unified KV staging page is unavailable.")
        arena_buffer = self._arena.buffer
        if arena_buffer is None:
            self._record_rejected()
            raise RuntimeError("Unified KV staging arena has no backing buffer.")
        payload_elements = self._geometry.payload_bytes
        staging_cache = arena_buffer[:, :payload_elements].view(
            arena_buffer.shape[0],
            self._geometry.storage_block_size,
            self._token_bytes,
        )
        try:
            _copy_staging_slot_to_persistent(
                staging_cache, source_slot, target_cache, target_block_id
            )
        except Exception:
            self._record_rejected()
            raise
        self._record_copy()

    def copy_replacement_page_to_persistent(
        self,
        prepared: PreparedStagingFetch,
        target_cache: torch.Tensor,
        target_block_id: int,
        *,
        page_key: ResidencyKey,
        command,
    ) -> None:
        """Backup a victim and copy a staged page into its block."""
        if self._replacement_executor is None:
            raise RuntimeError("Unified KV victim replacement is not enabled.")
        if command.victim_logical_page_id is None:
            raise ValueError("replacement command has no victim page")
        transaction = ReplacementTransaction(
            ReplacementTransactionKey.from_command(command)
        )
        source_slot = dict(prepared.resolve_page_slots()).get(page_key)
        if source_slot is None:
            raise ValueError(f"Page {page_key!r} is not staged in this fetch.")
        self._replacement_executor.prepare(transaction, target_cache)
        try:
            self._replacement_executor.copy_staged_page(
                transaction,
                prepared.staging_cache,
                source_slot,
                target_cache,
            )
        except Exception:
            self._replacement_executor.abort(transaction, target_cache)
            self._record_rejected()
            raise
        self._replacement_transactions[transaction.key] = transaction
        self._replacement_caches[transaction.key] = target_cache
        self._record_copy()
        return transaction

    def finalize_replacement_command(self, command) -> None:
        """Finalize or roll back a worker-side replacement transaction."""
        if self._replacement_executor is None:
            raise RuntimeError("Unified KV victim replacement is not enabled.")
        key = ReplacementTransactionKey.from_command(command)
        transaction = self._replacement_transactions.get(key)
        if transaction is None:
            raise RuntimeError("replacement transaction is not resident on worker")
        if command.replacement_phase == "commit":
            self._replacement_executor.commit(transaction)
        elif command.replacement_phase == "rollback":
            cache = self._replacement_caches.get(key)
            if cache is None:
                raise RuntimeError("replacement transaction has no persistent cache")
            self._replacement_executor.abort(transaction, cache)
        else:
            return
        self._replacement_transactions.pop(key, None)
        self._replacement_caches.pop(key, None)

    def finalize_replacement_transactions(self, persistent_cache: torch.Tensor) -> None:
        """Apply bound commit/rollback commands to resident worker transactions."""
        if self._replacement_executor is None:
            return
        for key, transaction in tuple(self._replacement_transactions.items()):
            identity = (
                key.staged_key.request_id,
                key.staged_key.namespace_id,
                key.staged_key.request_generation,
                self._layer_name,
                key.staged_key.logical_page_id,
                key.staged_fetch_epoch,
            )
            command = self.lookup_admission_command(identity)
            if command is None or command.replacement_phase == "prepare":
                continue
            if command.replacement_phase == "commit":
                self._replacement_executor.commit(transaction)
            elif command.replacement_phase == "rollback":
                self._replacement_executor.abort(transaction, persistent_cache)
            self._replacement_transactions.pop(key, None)
            self._replacement_caches.pop(key, None)

    def wait_stream(self, prepared: PreparedStagingFetch) -> None:
        """Order the current stream behind the fetch; the host returns at once.

        Split from :meth:`wait` so consuming kernels can be enqueued without
        the host first observing fetch completion: the device-side event
        ordering alone protects the reader. Tickets without the split
        interface (test doubles) fall back to a full wait.

        ``released`` does not skip the wait: the admission worker releases the
        arena from its own thread, without waiting for the fetch when it has
        nothing to copy, so a release may precede this call while the bytes
        are still in flight.
        """
        if prepared.staged:
            return
        order_stream = getattr(prepared.ticket, "order_stream", None)
        try:
            if order_stream is None:
                prepared.ticket.wait()
            else:
                order_stream()
        except Exception:
            self.abort(prepared)
            raise

    def wait_host(self, prepared: PreparedStagingFetch) -> None:
        """Finish staging bookkeeping; blocking only under the debug gate.

        The terminal-fault D2H read completes only after the fetch, so callers
        enqueue their consuming kernels first (:meth:`wait_stream`) and defer
        this half past the launch. Unless ``UNIFIED_KV_DEBUG_CHECK_FAULT=1``
        is set, the fault read is skipped and this method never waits on the
        device: the epoch check and residency transitions below are host-only
        state updates, and the in-stream completion spin already orders the
        consuming kernels behind the bytes. Must run before the arena is
        released: the residency transitions expect the STAGED state it
        installs.
        """
        if prepared.released or prepared.staged:
            return
        import os as _os

        try:
            check_fault = getattr(prepared.ticket, "check_fault", None)
            if check_fault is None:
                prepared.ticket.wait()
            else:
                prepared.ticket.order_stream()
                if _fault_check_debug_enabled():
                    check_fault()
            if self._arena.is_stale(prepared.namespace_id, prepared.fetch_epoch):
                if _os.environ.get("UNIFIED_KV_DRAIN_DEBUG") == "1":
                    print(
                        f"ukv-drain {self._layer_name}: STALE-ABORT "
                        f"ns={prepared.namespace_id} epoch={prepared.fetch_epoch}",
                        flush=True,
                    )
                self.abort(prepared)
                raise RuntimeError(
                    f"Unified KV staging completion for layer {self._layer_name!r} "
                    f"has stale epoch {prepared.fetch_epoch}."
                )
            if self._residency_store is not None and prepared.fetched_page_keys:
                self._residency_store.transition_many(
                    [
                        {
                            "key": key,
                            "expected_state": PageResidencyState.FETCHING,
                            "target_state": PageResidencyState.STAGED,
                            "expected_epoch": prepared.fetch_epoch,
                            "reason": "staging_complete",
                        }
                        for key in prepared.fetched_page_keys
                    ]
                )
        except Exception:
            self.abort(prepared)
            raise
        prepared.staged = True

    def wait(self, prepared: PreparedStagingFetch) -> None:
        self.wait_stream(prepared)
        self.wait_host(prepared)

    def release_after_host_sync(self, prepared: PreparedStagingFetch) -> None:
        """Release a fetch whose consumers are already known complete.

        The async admission pipeline host-synchronizes the admission copies
        before the next fetch claims the arena, so recording and syncing a
        stream event here would only re-wait for work that is already done.
        Non-workspace arenas keep the evented path.

        Called from both the main thread (drain) and the admission worker
        (completion callback): the prepared.released check plus the arena
        release must be atomic against that race, so the workspace path
        double-checks under the arena lock.

        The workspace release is pure host bookkeeping (a cursor reset), so it
        is safe from either thread: reuse of the partition is ordered on the
        device by the main thread's wait on the per-partition copies-done
        event. The evented fallback below is not — it records on the *calling*
        thread's current stream, which off the main thread is the worker's own
        stream and would not cover the consuming attention. That path is
        therefore refused from the worker thread rather than silently
        under-ordering the release.
        """
        if prepared.admission_plan_discard is not None:
            raise RuntimeError(
                "Unified KV: cannot release staging with a pending admission plan."
            )
        if prepared.released:
            return
        arena = self._arena
        if not isinstance(arena, WorkerStagingWorkspace):
            if threading.current_thread() is not threading.main_thread():
                raise RuntimeError(
                    "Unified KV: release_after_host_sync on a non-workspace "
                    "arena must run on the main thread; its event would "
                    "otherwise record on the admission worker's stream and "
                    "miss the consuming attention."
                )
            self.release_after_current_stream(prepared)
            return
        with arena._lock:
            if prepared.released:
                return
            arena._release_event_locked(prepared.namespace_id, prepared.fetch_epoch)
            prepared.released = True

    def release_after_current_stream(
        self, prepared: PreparedStagingFetch, *, stream_ordered_reuse: bool = False
    ) -> None:
        """Release the fetch's staging once the current stream consumed it.

        ``stream_ordered_reuse``: the caller guarantees every reader of the
        staging bytes is queued on, or joined into, the current stream before
        the next fetch is published from it. A peer fetch then releases
        without a host wait; its partition's next claim orders on the device.
        """
        if prepared.admission_plan_discard is not None:
            raise RuntimeError(
                "Unified KV: cannot release staging with a pending admission plan."
            )
        if prepared.released:
            return
        arena = self._arena
        if (
            stream_ordered_reuse
            and prepared.fetch_seq is not None
            and isinstance(arena, WorkerStagingWorkspace)
        ):
            dev_idx = prepared.staging_cache.device.index or 0
            arena.release_after_stream(
                prepared.namespace_id,
                prepared.fetch_epoch,
                _current_stream(dev_idx),
            )
            prepared.released = True
            return
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream())
        arena.release_after_event(prepared.namespace_id, event, prepared.fetch_epoch)
        if isinstance(arena, WorkerStagingWorkspace):
            prepared.released = True
            return
        try:
            if self._residency_store is not None and prepared.fetched_page_keys:
                retained = set(prepared.retained_page_keys)
                transient = tuple(
                    key for key in prepared.fetched_page_keys if key not in retained
                )
                self._transition_to_remote(
                    transient,
                    prepared.fetch_epoch,
                    expected=PageResidencyState.STAGED,
                )
        finally:
            prepared.released = True

    def abort(self, prepared: PreparedStagingFetch) -> None:
        if prepared.admission_plan_discard is not None:
            prepared.admission_plan_discard()
            prepared.admission_plan_discard = None
        if prepared.released:
            return
        arena = self._arena
        if isinstance(arena, WorkerStagingWorkspace):
            try:
                prepared.ticket.close()
            finally:
                # Same double-check protocol as release_after_host_sync:
                # the admission worker's completion callback may have
                # released concurrently.
                with arena._lock:
                    if not prepared.released:
                        arena._release_event_locked(
                            prepared.namespace_id, prepared.fetch_epoch
                        )
                        prepared.released = True
            return
        try:
            prepared.ticket.close()
        finally:
            try:
                reused = set(prepared.reused_retained_page_keys)
                for key in prepared.retained_page_keys:
                    if key in reused:
                        continue
                    arena.release_retained(
                        self._namespace_id,
                        self._layer_name,
                        key.request_id,
                        key.logical_page_id,
                        self.fetch_epoch_for_page(prepared, key),
                        key.request_generation,
                    )
                prepared.retained_page_keys = ()
                if self._residency_store is not None and prepared.fetched_page_keys:
                    self._transition_to_remote(
                        prepared.fetched_page_keys,
                        prepared.fetch_epoch,
                        expected=(
                            PageResidencyState.STAGED
                            if prepared.staged
                            else PageResidencyState.FETCHING
                        ),
                    )
            finally:
                arena.release_event(prepared.namespace_id, prepared.fetch_epoch)
                prepared.released = True

    def _transition_to_remote(
        self,
        page_keys: tuple[ResidencyKey, ...],
        fetch_epoch: int,
        *,
        expected: PageResidencyState,
    ) -> None:
        if self._residency_store is None or not page_keys:
            return
        self._residency_store.transition_many(
            [
                {
                    "key": key,
                    "expected_state": expected,
                    "target_state": PageResidencyState.REMOTE,
                    "expected_epoch": fetch_epoch,
                    "reason": "staging_release",
                }
                for key in page_keys
            ]
        )

    def __call__(self, **kwargs):
        """Synchronous compatibility wrapper used by focused provider tests."""
        prepared = self.submit(**kwargs)
        self.wait(prepared)
        return (
            prepared.staging_cache,
            prepared.remote_indices,
            prepared.remote_lens,
        )

    @staticmethod
    def _request_id(request_ids: tuple[str | None, ...], req_idx: int) -> str:
        if req_idx < 0 or req_idx >= len(request_ids):
            raise IndexError(
                f"request index {req_idx} out of range for "
                f"{len(request_ids)} request ids"
            )
        request_id = request_ids[req_idx]
        if request_id is None:
            raise RuntimeError(f"Request index {req_idx} has no Unified KV request id.")
        return request_id
