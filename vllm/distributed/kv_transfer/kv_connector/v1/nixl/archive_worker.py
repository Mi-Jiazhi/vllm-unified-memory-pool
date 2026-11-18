# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-local archive copies and their cancellation/retirement handshake."""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import msgspec
import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    pipeline_stage,
    unified_kv_worker_rank,
)
from vllm.v1.unified_kv.archive import (
    UKV_ARCHIVE_ACCEPT,
    UKV_ARCHIVE_ACK,
    UKV_ARCHIVE_CANCEL,
    UKV_ARCHIVE_DONE,
    UKV_ARCHIVE_DRAINED,
    UKV_ARCHIVE_OFFER,
    UKV_ARCHIVE_REJECT,
    ArchivePlan,
)
from vllm.v1.unified_kv.c4a_permutation import move_packed_slots, packed_storage_bytes

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
        NixlPullConnectorWorker,
    )

_PREFIXES = (
    UKV_ARCHIVE_OFFER,
    UKV_ARCHIVE_ACCEPT,
    UKV_ARCHIVE_REJECT,
    UKV_ARCHIVE_DONE,
    UKV_ARCHIVE_ACK,
    UKV_ARCHIVE_CANCEL,
    UKV_ARCHIVE_DRAINED,
)
_IDENTITY_FIELDS = (
    "archive_id",
    "producer_request_id",
    "consumer_request_id",
    "prefill_request_id",
    "request_generation",
    "consumer_generation",
    "handoff_epoch",
    "producer_engine_id",
    "consumer_engine_id",
    "tp_size",
    "tp_rank",
    "pp_rank",
)
_TARGET_FIELDS = frozenset(("layer_name", "logical_page", "block_id"))
_RETRY_INTERVAL_S = 0.1
_MAX_SEND_ATTEMPTS = 64
_MAX_TOMBSTONES = 64
# Offers already taken, by digest: the consumer resends an offer every
# _RETRY_INTERVAL_S until the producer answers, and the producer only reads
# its notifications once a step, so a slow step queues many copies.
_MAX_SEEN_OFFERS = 1024


def _identity(plan: ArchivePlan) -> dict[str, Any]:
    return {name: getattr(plan, name) for name in _IDENTITY_FIELDS}


def _stage_layers(worker: Any) -> frozenset[str] | None:
    """The layers this pipeline stage holds; None without pipeline parallelism.

    A transaction's homes, targets and sources name every layer of the model;
    each stage's worker pair moves only its own.
    """
    if pipeline_stage(worker)[1] == 1:
        return None
    # The consumer derives its offer from the same KV cache groups, so both
    # sides pick the same representative for a layer group.
    config = getattr(worker, "kv_cache_config", None)
    if config is None:
        return frozenset(worker.local_packed_layer_regions)
    return frozenset(
        name for group in config.kv_cache_groups for name in group.layer_names
    )


def _homes_key(homes: dict[str, Any]) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """Restore targets derive from the homes alone; compare repeats by them."""
    return tuple(sorted((layer, tuple(row)) for layer, row in homes.items()))


def _writes_key(
    writes: Any,
) -> tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]:
    return tuple(
        sorted(
            (layer, tuple(pages), tuple(homes))
            for layer, (pages, homes) in writes.items()
        )
    )


def _scheduler_plan(plan: ArchivePlan) -> ArchivePlan:
    """The plan as reported to, and expected back from, the scheduler.

    Restore pages stay between the workers (the producer plans from its own
    rows), so the scheduler needs only the identity, not thousands of pages
    per rank.
    """
    return replace(plan, pages=()) if plan.kind == "restore" else plan


def _matches(actual: Any, expected: dict[str, Any]) -> bool:
    return (
        type(actual) is dict
        and actual.keys() == expected.keys()
        and all(
            type(actual[key]) is type(value) and actual[key] == value
            for key, value in expected.items()
        )
    )


@dataclass
class _Notification:
    data: bytes
    attempts: int = 0
    retry_at: float = 0.0


@dataclass
class _Transfer:
    plan: ArchivePlan
    role: str
    wire: dict[str, Any] = field(init=False)
    started: float = field(default_factory=lambda: time.monotonic())
    # Milliseconds from ``started`` to each first-reached stage, for logs.
    stages: dict[str, float] = field(default_factory=dict)
    # Archive: per-page targets. Restore: the homes they derive from.
    targets: tuple[Any, ...] | None = None
    # Restore only: per layer, the consumer-owned pages and their homes.
    writes: dict[str, tuple[list[int], list[int]]] | None = None
    # Restore only: payload bytes copied locally and written by the consumer.
    restore_bytes: tuple[int, int] = (0, 0)
    # Restore with a store export: whether this rank fills every page of the
    # export's synthetic request (None: no export), and if not, the first
    # page it has no source for.
    export_ok: bool | None = None
    export_missing: str | None = None
    local_event: Any = None
    local_stream: Any = None
    local_done: bool = True
    handle: Any = None
    accepted: bool = False
    sender_done: bool = False
    write_done: bool = False
    cancelled: bool = False
    remote_drained: bool = False
    ack: bool | None = None
    emitted: set[str] = field(default_factory=set)
    outbox: dict[bytes, _Notification] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # What events report and commands must echo back unchanged.
        self.wire = _scheduler_plan(self.plan).to_wire()

    @property
    def has_decode_pages(self) -> bool:
        if self.plan.kind == "restore":
            return bool(self.writes)
        return any(page.source == "decode" for page in self.plan.pages)

    def mark(self, stage: str) -> None:
        self.stages.setdefault(stage, round(1e3 * (time.monotonic() - self.started), 3))

    @property
    def remote_engine(self) -> str:
        if self.role == "decode":
            return self.plan.producer_engine_id
        return self.plan.consumer_engine_id


@dataclass
class _Tombstone:
    identity: dict[str, Any]
    role: str
    remote_engine: str
    outbox: dict[bytes, _Notification] = field(default_factory=dict)
    rejected: bool = False


class NixlArchiveWorker:
    """Never release request storage merely because a transfer timed out.

    The scheduler owns allocation, deadlines and cross-rank publication. This
    worker reports only local evidence, retaining uncertain DMA handles until
    NIXL positively reports DONE. Scheduler release is separate from peer ACK.
    """

    def __init__(self, worker: NixlPullConnectorWorker) -> None:
        from vllm.v1.unified_kv.config import get_unified_kv_config

        self.worker = worker
        config = get_unified_kv_config()
        self._max_inflight = {
            "archive": config.archive_max_inflight,
            "restore": config.apc_restore_max_inflight,
        }
        self.events: list[dict[str, Any]] = []
        self._transfers: dict[str, _Transfer] = {}
        self._tombstones: OrderedDict[str, _Tombstone] = OrderedDict()
        self._finished: set[str] = set()
        self._seen_offers: OrderedDict[bytes, str] = OrderedDict()

    def take_events(self) -> tuple[dict[str, Any], ...]:
        events = tuple(self.events)
        self.events.clear()
        return events

    def take_finished(self) -> set[str]:
        finished = self._finished
        self._finished = set()
        return finished

    def holds_request(self, request_id: str) -> bool:
        return any(
            request_id
            == (
                txn.plan.consumer_request_id
                if txn.role == "decode"
                else txn.plan.producer_request_id
            )
            for txn in self._transfers.values()
        )

    def holds_engine(self, engine_id: str) -> bool:
        return any(txn.remote_engine == engine_id for txn in self._transfers.values())

    def _slots_full(self, role: str, kind: str) -> bool:
        used = sum(
            t.role == role and t.plan.kind == kind for t in self._transfers.values()
        )
        return used >= self._max_inflight[kind]

    def _emit(self, txn: _Transfer, kind: str, payload: dict[str, Any]) -> None:
        if kind in txn.emitted:
            return
        txn.emitted.add(kind)
        self.events.append(
            {
                "kind": kind,
                "archive_id": txn.plan.archive_id,
                "rank": unified_kv_worker_rank(self.worker),
                "payload": payload,
            }
        )

    def _validate_endpoint(self, plan: ArchivePlan, role: str) -> None:
        engine = (
            plan.consumer_engine_id if role == "decode" else plan.producer_engine_id
        )
        remote = (
            plan.producer_engine_id if role == "decode" else plan.consumer_engine_id
        )
        if (
            engine != self.worker.engine_id
            or engine == remote
            or plan.tp_rank != self.worker.tp_rank
            or plan.tp_size != self.worker.world_size
            or plan.pp_rank != pipeline_stage(self.worker)[0]
        ):
            raise ValueError("archive endpoint or TP identity mismatch")
        if self.worker._remote_agents.get(remote, {}).get(plan.tp_rank) is None:
            raise ValueError("archive peer is not registered")

    def _queue(self, txn: _Transfer, prefix: bytes, **payload: Any) -> None:
        data = prefix + msgspec.msgpack.encode(
            {"identity": _identity(txn.plan), **payload}
        )
        pending = txn.outbox.get(prefix)
        if pending is None:
            txn.outbox[prefix] = _Notification(data)
        elif pending.data != data:
            raise ValueError("conflicting archive notification")

    def _send_pending(self, txn: _Transfer | _Tombstone, now: float) -> None:
        agent = self.worker._remote_agents.get(txn.remote_engine, {}).get(
            self.worker.tp_rank
        )
        if agent is None:
            return
        for pending in txn.outbox.values():
            if pending.attempts >= _MAX_SEND_ATTEMPTS or now < pending.retry_at:
                continue
            pending.attempts += 1
            pending.retry_at = now + _RETRY_INTERVAL_S
            try:
                lock = getattr(self.worker, "_nixl_lock", None) or nullcontext()
                with lock:
                    self.worker.nixl_wrapper.send_notif(agent, notif_msg=pending.data)
            except Exception:
                # Sending can fail after delivery. Retry the identical message;
                # neither an exception nor a retry proves transfer retirement.
                continue

    def _remember(self, txn: _Transfer, *, rejected: bool = False) -> _Tombstone:
        tombstone = _Tombstone(
            _identity(txn.plan), txn.role, txn.remote_engine, rejected=rejected
        )
        self._tombstones[txn.plan.archive_id] = tombstone
        while len(self._tombstones) > _MAX_TOMBSTONES:
            self._tombstones.popitem(last=False)
        return tombstone

    def offer(self, plan: ArchivePlan) -> None:
        """Offer an already frozen and pinned decode-side snapshot."""
        plan.validate()
        self._validate_endpoint(plan, "decode")
        if plan.archive_id in self._tombstones:
            return
        previous = self._transfers.get(plan.archive_id)
        if previous is not None:
            if previous.role != "decode" or previous.plan != plan:
                raise ValueError("archive id was reused")
            return
        txn = _Transfer(plan, "decode")
        # The scheduler has the allocation budget; this is a second bound for
        # pending offers and uncertain transfers, not a replacement allocator.
        if self._slots_full("decode", plan.kind):
            raise ValueError("decode archive slots are occupied")
        self._transfers[plan.archive_id] = txn
        self._emit(txn, "offered", txn.wire)
        self._queue(
            txn,
            UKV_ARCHIVE_OFFER,
            plan=txn.wire if plan.kind == "archive" else plan.to_wire(),
        )
        self._send_pending(txn, time.monotonic())

    def start(self, commands: tuple[dict[str, Any], ...]) -> None:
        for command in commands:
            archive_id = command.get("archive_id")
            txn = self._transfers.get(archive_id)
            try:
                kind = command["kind"]
                if kind == "release":
                    if (
                        txn is not None
                        and txn.role == "decode"
                        and "retired" in txn.emitted
                        and command.get("request_id") == txn.plan.consumer_request_id
                    ):
                        self._finished.add(txn.plan.consumer_request_id)
                        self._remember(txn)
                        del self._transfers[archive_id]
                    continue
                plans = command.get("plans")
                if plans is not None and kind != "cancel":
                    rank = unified_kv_worker_rank(self.worker)
                    if rank not in plans:
                        continue
                    wire = plans[rank]
                    # An unchanged wire plan is the validated frozen offer.
                    if txn is None or wire != txn.wire:
                        plan = ArchivePlan.from_wire(wire)
                        if plan.archive_id != archive_id:
                            raise ValueError("command archive id mismatch")
                        if txn is not None and plan != _scheduler_plan(txn.plan):
                            raise ValueError("command plan differs from frozen offer")
                if txn is None:
                    tombstone = self._tombstones.get(archive_id)
                    if tombstone is not None and kind == "ack":
                        self._send_pending(tombstone, time.monotonic())
                    continue
                if kind == "prepare":
                    if plans is None or txn.role != "producer":
                        raise ValueError("prepare requires the producer rank plan")
                    if command.get("request_id") != txn.plan.producer_request_id:
                        raise ValueError("prepare request identity mismatch")
                    self._prepare(
                        txn,
                        command.get("targets"),
                        command.get("homes"),
                        command.get("held"),
                        command.get("sources"),
                    )
                elif kind == "cancel":
                    self._cancel(txn)
                elif kind == "ack":
                    if plans is None:
                        raise ValueError("ack requires rank plans")
                    self._ack(txn, command["committed"])
                else:
                    raise ValueError("unknown archive command")
            except Exception as exc:
                if txn is not None:
                    self._fail(txn, str(exc))
        self.poll()

    @staticmethod
    def _validate_region(region: Any, layer: str, block_id: int) -> None:
        if (
            region is None
            or region.layer_name != layer
            or type(block_id) is not int
            or not 0 < block_id < region.num_blocks
            or region.region_ordinal < 0
            or not 0 < region.payload_bytes <= region.slot_bytes
            or region.layer_offset_bytes < 0
            or region.layer_offset_bytes + region.slot_bytes > region.frame_stride_bytes
        ):
            raise ValueError(f"invalid archive packed region/block for {layer!r}")

    def _page_bytes(self, layer: str, block_id: int) -> torch.Tensor:
        region = self.worker.local_packed_layer_regions.get(layer)
        self._validate_region(region, layer, block_id)
        cache = self.worker.device_kv_caches.get(layer)
        if (
            not isinstance(cache, torch.Tensor)
            or cache.layout != torch.strided
            or cache.ndim < 2
            or cache.shape[0] != region.num_blocks
            or cache.stride(0) * cache.element_size() != region.frame_stride_bytes
            or cache.storage_offset() * cache.element_size()
            != region.layer_offset_bytes
        ):
            raise ValueError(f"archive tensor does not match packed region {layer!r}")
        page = cache[block_id]
        if (
            not page.is_contiguous()
            or not region.payload_bytes
            <= page.numel() * page.element_size()
            <= region.slot_bytes
        ):
            raise ValueError(f"archive page is not a contiguous payload: {layer!r}")
        # A whole cache can be noncontiguous: its outer stride is a packed
        # frame, but each row must describe the registered contiguous payload.
        return page.view(torch.uint8).view(-1)[: region.payload_bytes]

    @staticmethod
    def _targets(plan: ArchivePlan, targets: Any) -> tuple[dict[str, Any], ...]:
        if type(targets) not in (list, tuple):
            raise ValueError("archive targets must be an array")
        result = []
        seen = set()
        for target in targets:
            if type(target) is not dict or target.keys() != _TARGET_FIELDS:
                raise ValueError("invalid archive target fields")
            layer, page, block = (
                target["layer_name"],
                target["logical_page"],
                target["block_id"],
            )
            if (
                type(layer) is not str
                or type(page) is not int
                or page < 0
                or type(block) is not int
                or block <= 0
                or (layer, page) in seen
            ):
                raise ValueError("invalid or duplicate archive target")
            seen.add((layer, page))
            result.append(dict(target))
        if seen != {(p.layer_name, p.logical_page) for p in plan.pages}:
            raise ValueError("archive targets do not exactly cover the plan")
        return tuple(sorted(result, key=lambda t: (t["layer_name"], t["logical_page"])))

    def _restore_plan(
        self, plan: ArchivePlan, homes: Any, held: Any
    ) -> tuple[
        list[tuple[str, np.ndarray, np.ndarray]], dict[str, Any], dict[str, Any]
    ]:
        """Plan a restore from this rank's engine rows.

        The engine rows are the truth of where each prompt page is now. A
        held home whose row names another held block is moved locally; one
        whose row is consumer-owned is written by the consumer from the block
        it offered for that page. Every other home keeps its page.

        Args:
            plan: The consumer's offer: every prompt page it holds locally.
            homes: Per restore layer, the home row (0 where none is held).
            held: Per restore layer, every block the request holds.

        Returns:
            ``(moves, writes, rows)``: ``(layer, sources, homes)`` block arrays
            to copy locally, per layer the ``(pages, homes)`` the consumer
            writes, and the engine rows they derive from.

        Raises:
            ValueError: If a displaced page has no source, a source is not
                held, rows or homes alias, or the offer misses a page.
        """
        from vllm.v1.unified_kv.pool_accounting import UKV_ROW_OWNED_BY_DECODE

        if type(homes) is not dict or type(held) is not dict:
            raise ValueError("restore needs the producer's home rows")
        negotiator = getattr(self.worker, "_peer_fetch_negotiator", None)
        if negotiator is None:
            raise ValueError("restore needs the producer's engine rows")
        offered: dict[str, dict[int, int]] = {}
        for page in plan.pages:
            if page.source != "decode":
                raise ValueError("restore offers only consumer-held pages")
            offered.setdefault(page.layer_name, {})[page.logical_page] = page.block_id
        rows = negotiator.request_rows(plan.prefill_request_id)
        moves, writes = [], {}
        stage_layers = _stage_layers(self.worker)
        for layer, home_row in homes.items():
            if stage_layers is not None and layer not in stage_layers:
                continue
            row = rows.get(layer)
            if row is None:
                raise ValueError(f"restore layer {layer!r} has no producer rows")
            home = np.asarray(home_row, dtype=np.int64)
            current = np.full(len(home), np.iinfo(np.int64).min, dtype=np.int64)
            known = np.asarray(row, dtype=np.int64)[: len(home)]
            current[: len(known)] = known
            located = current[current > 0]
            if np.unique(located).size != located.size or np.unique(
                home[home > 0]
            ).size != np.count_nonzero(home > 0):
                raise ValueError(f"restore rows or homes alias in {layer!r}")
            displaced = (home > 0) & (current != home)
            producer = displaced & (current > 0)
            decode = displaced & (current == UKV_ROW_OWNED_BY_DECODE)
            stray = np.flatnonzero(displaced & ~producer & ~decode)
            if stray.size:
                page = int(stray[0])
                raise ValueError(
                    f"displaced page has no source: layer={layer} page={page} "
                    f"row={current[page]} home={home[page]}"
                )
            if producer.any():
                sources = current[producer]
                if not np.isin(
                    sources, np.asarray(held.get(layer, ()), dtype=np.int64)
                ).all():
                    raise ValueError("restore_source_not_held")
                moves.append((layer, sources, home[producer]))
            pages = np.flatnonzero(decode).tolist()
            if pages:
                blocks = offered.get(layer, {})
                missing = [page for page in pages if page not in blocks]
                if missing:
                    raise ValueError(
                        f"restore offer misses consumer-owned pages: layer={layer} "
                        f"pages={missing[:4]}"
                    )
                writes[layer] = (pages, home[pages].tolist())
        return moves, writes, rows

    @staticmethod
    def _export_plan(
        plan: ArchivePlan,
        raw_targets: Any,
        sources: Any,
        homes: Any,
        rows: Any,
        stage_layers: frozenset[str] | None = None,
    ) -> tuple[
        list[tuple[str, np.ndarray, np.ndarray]],
        dict[str, tuple[list[int], list[int]]],
        str | None,
    ]:
        """Where each page of an export's synthetic request comes from.

        A restore layer's prompt page is wherever its engine row says: copied
        from a producer block, or written by the consumer that owns it. Any
        other page is copied from the producer block the scheduler named, or
        written by the consumer, which offered it.

        Returns:
            ``(copies, writes, missing)``: ``(layer, sources, targets)``
            block arrays to copy locally and per layer the ``(pages,
            targets)`` the consumer writes; nothing but the first page
            without a source (``"layer:page:row"`` or ``"layer:page:source"``)
            unless every page has one. With ``stage_layers``, only those
            layers' targets are this worker's to fill.
        """
        from vllm.v1.unified_kv.pool_accounting import UKV_ROW_OWNED_BY_DECODE

        if type(raw_targets) not in (list, tuple) or type(sources) is not dict:
            raise ValueError("invalid export targets")
        offered = {(page.layer_name, page.logical_page) for page in plan.pages}
        listed_under = plan.representatives(stage_layers)
        copies: dict[str, tuple[list[int], list[int]]] = {}
        writes: dict[str, tuple[list[int], list[int]]] = {}
        seen = set()
        for target in raw_targets:
            if type(target) is not dict or target.keys() != _TARGET_FIELDS:
                raise ValueError("invalid archive target fields")
            layer = target["layer_name"]
            if stage_layers is not None and layer not in stage_layers:
                continue
            page, block = target["logical_page"], target["block_id"]
            if (
                type(layer) is not str
                or type(page) is not int
                or type(block) is not int
                or page < 0
                or block <= 0
                or (layer, page) in seen
            ):
                raise ValueError("invalid or duplicate archive target")
            seen.add((layer, page))
            source = 0
            if layer in homes and page < len(homes[layer]):
                row = rows.get(layer, ())
                current = int(row[page]) if page < len(row) else 0
                if current > 0:
                    source = current
                elif current != UKV_ROW_OWNED_BY_DECODE:
                    return [], {}, f"{layer}:{page}:row"
            elif page < len(sources.get(layer, ())):
                source = sources[layer][page]
            if source > 0:
                entry = copies.setdefault(layer, ([], []))
            elif (listed_under.get(layer, layer), page) in offered:
                entry = writes.setdefault(layer, ([], []))
            else:
                return [], {}, f"{layer}:{page}:source"
            entry[0].append(source if source > 0 else page)
            entry[1].append(block)
        return (
            [
                (layer, np.asarray(src, np.int64), np.asarray(dst, np.int64))
                for layer, (src, dst) in copies.items()
            ],
            writes,
            None,
        )

    @staticmethod
    def _check_disjoint(intervals: list[tuple[int, int]]) -> None:
        ordered = sorted(intervals)
        if any(
            right > next_left
            for (_, right), (next_left, _) in zip(ordered, ordered[1:])
        ):
            raise ValueError("archive payloads overlap")

    def _prepare(
        self,
        txn: _Transfer,
        raw_targets: Any,
        homes: Any = None,
        held: Any = None,
        sources: Any = None,
    ) -> None:
        if txn.cancelled:
            return
        txn.mark("prepare")
        restore = txn.plan.kind == "restore"
        if restore:
            moves, writes, rows = self._restore_plan(txn.plan, homes, held)
            targets = _homes_key(homes)
            if raw_targets is not None:
                copies_, export_writes, txn.export_missing = self._export_plan(
                    txn.plan,
                    raw_targets,
                    sources,
                    homes,
                    rows,
                    _stage_layers(self.worker),
                )
                txn.export_ok = txn.export_missing is None
                # Copies join the restore's gather: a copy may read a page
                # whose home the restore is about to overwrite.
                moves = moves + copies_
                for layer, (pages, blocks) in export_writes.items():
                    known = writes.get(layer, ([], []))
                    writes[layer] = (list(known[0]) + pages, list(known[1]) + blocks)
                targets = (
                    targets,
                    tuple(
                        sorted(
                            (t["layer_name"], t["logical_page"], t["block_id"])
                            for t in raw_targets
                        )
                    ),
                )
        else:
            targets = self._targets(txn.plan, raw_targets)
        if txn.targets is not None:
            if txn.targets != targets:
                raise ValueError("archive prepare changed targets")
            return
        copies = []
        if restore:
            move_groups = self._slot_moves(moves)
            # A rank with nothing displaced has no targets; any local cache
            # names the device whose stream orders this (empty) copy.
            device = (
                move_groups[0][0].device
                if move_groups
                else next(iter(self.worker.device_kv_caches.values())).device
            )
        else:
            destinations = {}
            intervals = []
            devices = set()
            for target in targets:
                view = self._page_bytes(target["layer_name"], target["block_id"])
                destinations[target["layer_name"], target["logical_page"]] = view
                intervals.append((view.data_ptr(), view.data_ptr() + view.numel()))
                devices.add(view.device)
            self._check_disjoint(intervals)
            if len(devices) != 1:
                raise ValueError("archive targets span multiple devices")
            for page in txn.plan.pages:
                if page.source != "producer":
                    continue
                source = self._page_bytes(page.layer_name, page.block_id)
                left, right = source.data_ptr(), source.data_ptr() + source.numel()
                # Fresh targets must not destroy a page that is still a source.
                if any(left < end and start < right for start, end in intervals):
                    raise ValueError("archive targets alias producer source pages")
                copies.append(
                    (destinations[page.layer_name, page.logical_page], source)
                )
            device = next(iter(devices))
        stream = torch.cuda.Stream(device=device)
        zeroed = torch.cuda.Event()
        completed = torch.cuda.Event()
        zeroed.record(torch.cuda.current_stream(device=device))
        stream.wait_event(zeroed)
        txn.targets = targets
        if restore:
            regions = self.worker.local_packed_layer_regions
            txn.writes = writes
            txn.restore_bytes = (
                sum(regions[layer].payload_bytes * len(src) for layer, src, _ in moves),
                sum(
                    regions[layer].payload_bytes * len(pages)
                    for layer, (pages, _) in writes.items()
                ),
            )
        txn.local_stream = stream
        txn.local_done = False
        txn.local_event = completed
        try:
            with torch.cuda.stream(stream):
                if restore:
                    for move in move_groups:
                        move_packed_slots(*move)
                else:
                    for target, source in copies:
                        target.copy_(source, non_blocking=True)
        finally:
            try:
                completed.record(stream)
            except Exception:
                # Some copies may already be enqueued. No event means that
                # even an eventual CANCEL cannot prove these buffers reusable.
                txn.local_event = None
                raise
        txn.mark("enqueued")

    def _layer_offsets(
        self, layer: str, blocks: np.ndarray
    ) -> tuple[torch.UntypedStorage, np.ndarray, int]:
        """Byte offsets of one layer's payloads in ``blocks``.

        Checks the layer's tensor geometry once and every block id.

        Returns:
            ``(storage, offsets, payload_bytes)`` of the packed allocation.
        """
        self._page_bytes(layer, int(blocks[0]))
        region = self.worker.local_packed_layer_regions[layer]
        if ((blocks <= 0) | (blocks >= region.num_blocks)).any():
            raise ValueError(f"invalid archive packed region/block for {layer!r}")
        return (
            self.worker.device_kv_caches[layer].untyped_storage(),
            region.layer_offset_bytes + blocks * region.frame_stride_bytes,
            region.payload_bytes,
        )

    def _slot_moves(
        self, moves: list[tuple[str, np.ndarray, np.ndarray]]
    ) -> list[tuple[torch.Tensor, np.ndarray, np.ndarray, int]]:
        """``move_packed_slots`` arguments for local moves, one per payload size.

        Homes may themselves be sources (swap cycles); a move stages every
        source before writing any destination, and ACCEPT waits for it, so
        consumer writes cannot land on a home before it has been read either.
        Different payload sizes belong to different layers, whose slots never
        overlap.

        Raises:
            ValueError: If the layers do not share one packed allocation.
        """
        storage = None
        grouped: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
        for layer, source_blocks, destination_blocks in moves:
            base, offsets, size = self._layer_offsets(layer, source_blocks)
            if storage is None:
                storage = base
            elif base.data_ptr() != storage.data_ptr():
                raise ValueError("restore layers must share one packed allocation")
            entry = grouped.setdefault(size, ([], []))
            entry[0].append(offsets)
            entry[1].append(self._layer_offsets(layer, destination_blocks)[1])
        if storage is None:
            return []
        storage_bytes = packed_storage_bytes(storage)
        return [
            (storage_bytes, np.concatenate(sources), np.concatenate(destinations), size)
            for size, (sources, destinations) in grouped.items()
        ]

    def _write(self, txn: _Transfer, raw_targets: Any, writes: Any = None) -> None:
        if txn.cancelled or txn.ack is not None:
            txn.outbox.pop(UKV_ARCHIVE_OFFER, None)
            return
        restore = txn.plan.kind == "restore"
        if restore:
            writes = self._restore_writes(txn.plan, writes, _stage_layers(self.worker))
            targets = _writes_key(writes)
        else:
            targets = self._targets(txn.plan, raw_targets)
        if txn.accepted:
            if txn.targets != targets:
                raise ValueError("archive ACCEPT changed targets")
            return
        remote_regions = self.worker.remote_packed_layer_regions.get(
            txn.remote_engine, {}
        ).get(self.worker.tp_rank)
        local_handle = self.worker.local_packed_layer_xfer_handle
        remote_handle = self.worker.remote_packed_layer_xfer_handles.get(
            txn.remote_engine, {}
        ).get(self.worker.tp_rank)
        if remote_regions is None or local_handle is None or remote_handle is None:
            raise ValueError("archive packed descriptors are unavailable")
        if restore:
            local_ids, remote_ids = self._restore_descriptors(writes, remote_regions)
        else:
            by_page = {
                (t["layer_name"], t["logical_page"]): t["block_id"] for t in targets
            }
            local_ids, remote_ids, intervals = [], [], []
            for page in txn.plan.pages:
                layer = page.layer_name
                remote = remote_regions.get(layer)
                target = by_page[layer, page.logical_page]
                self._validate_region(remote, layer, target)
                start = remote.layer_offset_bytes + target * remote.frame_stride_bytes
                intervals.append((start, start + remote.payload_bytes))
                if page.source != "decode":
                    continue
                local = self.worker.local_packed_layer_regions.get(layer)
                self._page_bytes(layer, page.block_id)
                if local.payload_bytes != remote.payload_bytes:
                    raise ValueError("archive source and target payload sizes differ")
                local_ids.append(
                    local.region_ordinal * local.num_blocks + page.block_id
                )
                remote_ids.append(remote.region_ordinal * remote.num_blocks + target)
            self._check_disjoint(intervals)
        txn.targets = targets
        txn.accepted = True
        txn.outbox.pop(UKV_ARCHIVE_OFFER, None)
        if not local_ids:
            txn.sender_done = True
            self._queue(
                txn,
                UKV_ARCHIVE_DONE,
                evidence="sender_done",
                success=True,
                no_write=True,
            )
            return
        notification = UKV_ARCHIVE_DONE + msgspec.msgpack.encode(
            {"identity": _identity(txn.plan), "evidence": "write_done", "success": True}
        )
        lock = getattr(self.worker, "_nixl_lock", None) or nullcontext()
        with lock:
            txn.handle = self.worker.nixl_wrapper.make_prepped_xfer(
                "WRITE",
                local_handle,
                local_ids,
                remote_handle,
                remote_ids,
                notif_msg=notification,
            )
            # transfer() may raise after submitting DMA. Retain this handle even on
            # exceptions and never put it in the READ failure/free queues.
            self.worker.nixl_wrapper.transfer(txn.handle)

    @staticmethod
    def _restore_writes(
        plan: ArchivePlan,
        writes: Any,
        stage_layers: frozenset[str] | None = None,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Resolve the producer's requested writes to offered local blocks.

        Returns:
            Per layer, ``(local blocks, home blocks)`` arrays.

        Raises:
            ValueError: If the request is malformed or names a page this
                consumer did not offer.
        """
        if type(writes) is not dict:
            raise ValueError("restore ACCEPT must carry the requested writes")
        offered: dict[str, dict[int, int]] = {}
        for page in plan.pages:
            offered.setdefault(page.layer_name, {})[page.logical_page] = page.block_id
        listed_under = plan.representatives(stage_layers)
        resolved = {}
        for layer, entry in writes.items():
            if type(entry) not in (list, tuple) or len(entry) != 2:
                raise ValueError("invalid restore write entry")
            pages, homes = entry
            if (
                type(pages) not in (list, tuple)
                or type(homes) not in (list, tuple)
                or len(pages) != len(homes)
                or not pages
            ):
                raise ValueError("invalid restore write entry")
            blocks = offered.get(listed_under.get(layer, layer), {})
            if any(type(page) is not int or page not in blocks for page in pages):
                raise ValueError(
                    "restore write names a page this consumer did not offer"
                )
            resolved[layer] = (
                np.asarray([blocks[page] for page in pages], dtype=np.int64),
                np.asarray(homes, dtype=np.int64),
            )
        return resolved

    def _restore_descriptors(
        self,
        writes: dict[str, tuple[np.ndarray, np.ndarray]],
        remote_regions: dict[str, Any],
    ) -> tuple[list[int], list[int]]:
        """NIXL descriptor ids writing each requested page to its home.

        Raises:
            ValueError: If a region, block id or payload size does not match,
                or two homes overlap.
        """
        local_ids: list[int] = []
        remote_ids: list[int] = []
        starts, ends = [], []
        for layer, (blocks, homes) in writes.items():
            remote = remote_regions.get(layer)
            self._validate_region(remote, layer, int(homes[0]))
            if ((homes <= 0) | (homes >= remote.num_blocks)).any():
                raise ValueError(f"invalid archive packed region/block for {layer!r}")
            local = self.worker.local_packed_layer_regions.get(layer)
            self._page_bytes(layer, int(blocks[0]))
            if local.payload_bytes != remote.payload_bytes:
                raise ValueError("archive source and target payload sizes differ")
            if ((blocks <= 0) | (blocks >= local.num_blocks)).any():
                raise ValueError(f"invalid archive packed region/block for {layer!r}")
            start = remote.layer_offset_bytes + homes * remote.frame_stride_bytes
            starts.append(start)
            ends.append(start + remote.payload_bytes)
            local_ids.extend(
                (local.region_ordinal * local.num_blocks + blocks).tolist()
            )
            remote_ids.extend(
                (remote.region_ordinal * remote.num_blocks + homes).tolist()
            )
        if starts:
            start, end = np.concatenate(starts), np.concatenate(ends)
            order = np.argsort(start)
            if (start[order][1:] < end[order][:-1]).any():
                raise ValueError("archive payloads overlap")
        return local_ids, remote_ids

    def _cancel(self, txn: _Transfer) -> None:
        if txn.ack is not None:
            return
        txn.cancelled = True
        for prefix in (UKV_ARCHIVE_ACCEPT, UKV_ARCHIVE_DONE):
            txn.outbox.pop(prefix, None)
        # If the first OFFER was lost, the peer cannot recognize CANCEL or
        # DRAINED. Keep retrying the frozen identity until it can acknowledge
        # the cancellation; a cancelled decode transaction never starts WRITE.
        if txn.accepted:
            txn.outbox.pop(UKV_ARCHIVE_OFFER, None)
        self._queue(txn, UKV_ARCHIVE_CANCEL)

    def _fail(self, txn: _Transfer, reason: str) -> None:
        self._emit(
            txn,
            "failed",
            {
                "request_id": (
                    txn.plan.consumer_request_id
                    if txn.role == "decode"
                    else txn.plan.producer_request_id
                ),
                "reason": reason,
                "quarantined": txn.handle is not None or not txn.local_done,
            },
        )
        self._cancel(txn)

    def _ack(self, txn: _Transfer, committed: Any) -> None:
        if type(committed) is not bool or txn.role != "producer":
            raise ValueError("invalid archive ACK command")
        no_transfer = (
            txn.targets is None
            and txn.local_event is None
            and txn.local_done
            and txn.handle is None
            and not txn.accepted
        )
        required = "done" if committed else "drained"
        if not no_transfer and required not in txn.emitted:
            raise ValueError("archive ACK precedes local completion/drain")
        tombstone = self._remember(txn)
        tombstone.outbox[UKV_ARCHIVE_ACK] = _Notification(
            UKV_ARCHIVE_ACK
            + msgspec.msgpack.encode(
                {
                    "identity": _identity(txn.plan),
                    "committed": committed,
                    "no_transfer": no_transfer,
                }
            )
        )
        del self._transfers[txn.plan.archive_id]
        self._send_pending(tombstone, time.monotonic())

    def _resend_seen_offer(self, digest: bytes) -> bool:
        """Answer a byte-identical copy of an offer already taken, as
        :meth:`_receive_offer` would, without decoding its plan again."""
        archive_id = self._seen_offers.get(digest)
        if archive_id is None:
            return False
        txn = self._transfers.get(archive_id) or self._tombstones.get(archive_id)
        if txn is None:
            del self._seen_offers[digest]
            return False
        self._send_pending(txn, time.monotonic())
        return True

    def _remember_offer(self, digest: bytes, archive_id: str) -> None:
        self._seen_offers[digest] = archive_id
        while len(self._seen_offers) > _MAX_SEEN_OFFERS:
            self._seen_offers.popitem(last=False)

    def _receive_offer(self, payload: dict[str, Any], digest: bytes) -> None:
        plan = ArchivePlan.from_wire(payload["plan"])
        self._validate_endpoint(plan, "producer")
        if not _matches(payload.get("identity"), _identity(plan)):
            return
        previous = self._transfers.get(plan.archive_id)
        if previous is not None:
            if previous.role == "producer" and previous.plan == plan:
                self._send_pending(previous, time.monotonic())
            return
        txn = _Transfer(plan, "producer")
        self._remember_offer(digest, plan.archive_id)
        if self._slots_full("producer", plan.kind):
            tombstone = self._remember(txn, rejected=True)
            tombstone.outbox[UKV_ARCHIVE_REJECT] = _Notification(
                UKV_ARCHIVE_REJECT
                + msgspec.msgpack.encode(
                    {
                        "identity": _identity(plan),
                        "reason": "producer archive slot is occupied",
                    }
                )
            )
            self._send_pending(tombstone, time.monotonic())
            return
        self._transfers[plan.archive_id] = txn
        self._emit(txn, "offer", txn.wire)

    def handle_notification(self, notification: bytes) -> bool:
        prefix = next((p for p in _PREFIXES if notification.startswith(p)), None)
        if prefix is None:
            return False
        digest = b""
        if prefix == UKV_ARCHIVE_OFFER:
            digest = hashlib.blake2b(notification, digest_size=16).digest()
            if self._resend_seen_offer(digest):
                return True
        txn = None
        try:
            payload = msgspec.msgpack.decode(notification[len(prefix) :])
            if type(payload) is not dict or type(payload.get("identity")) is not dict:
                return True
            archive_id = payload["identity"].get("archive_id")
            if type(archive_id) is not str:
                return True
            tombstone = self._tombstones.get(archive_id)
            if tombstone is not None:
                if not _matches(payload["identity"], tombstone.identity):
                    return True
                if tombstone.rejected and prefix == UKV_ARCHIVE_DRAINED:
                    tombstone.outbox.pop(UKV_ARCHIVE_REJECT, None)
                    tombstone.outbox.setdefault(
                        UKV_ARCHIVE_ACK,
                        _Notification(
                            UKV_ARCHIVE_ACK
                            + msgspec.msgpack.encode(
                                {"identity": tombstone.identity, "committed": False}
                            )
                        ),
                    )
                self._send_pending(tombstone, time.monotonic())
                return True
            if prefix == UKV_ARCHIVE_OFFER:
                self._receive_offer(payload, digest)
                return True
            txn = self._transfers.get(archive_id)
            if txn is None or not _matches(payload["identity"], _identity(txn.plan)):
                return True
            if prefix == UKV_ARCHIVE_CANCEL:
                self._cancel(txn)
            elif prefix == UKV_ARCHIVE_REJECT and txn.role == "decode":
                self._fail(txn, str(payload.get("reason", "archive rejected")))
            elif prefix == UKV_ARCHIVE_ACCEPT and txn.role == "decode":
                self._write(txn, payload.get("targets"), payload.get("writes"))
            elif prefix == UKV_ARCHIVE_DONE and txn.role == "producer":
                evidence = payload.get("evidence")
                if payload.get("success") is not True:
                    self._fail(txn, "archive sender reported failure")
                elif txn.targets is not None and not txn.cancelled:
                    if evidence == "write_done" and txn.has_decode_pages:
                        txn.write_done = True
                        txn.mark("write")
                    elif evidence == "sender_done":
                        txn.mark("sender")
                        no_write = payload.get("no_write", False)
                        if (
                            type(no_write) is not bool
                            or no_write == txn.has_decode_pages
                        ):
                            raise ValueError(
                                "archive no-write evidence disagrees with plan"
                            )
                        txn.sender_done = True
            elif prefix == UKV_ARCHIVE_DRAINED and txn.role == "producer":
                self._cancel(txn)
                txn.remote_drained = True
                txn.outbox.pop(UKV_ARCHIVE_CANCEL, None)
            elif prefix == UKV_ARCHIVE_ACK and txn.role == "decode":
                committed = payload.get("committed")
                no_transfer = payload.get("no_transfer", False)
                if type(no_transfer) is not bool:
                    raise ValueError("invalid no-transfer ACK evidence")
                safe_without_transfer = (
                    no_transfer
                    and not txn.accepted
                    and txn.targets is None
                    and txn.handle is None
                )
                if (
                    (txn.ack is None or txn.ack == committed)
                    and type(committed) is bool
                    and (
                        safe_without_transfer
                        or (
                            not no_transfer
                            and (
                                (committed and txn.accepted)
                                or (not committed and txn.cancelled)
                            )
                        )
                    )
                ):
                    txn.ack = committed
            self.poll()
        except Exception as exc:
            # Invalid wire data must not reach the legacy request-id parser.
            if txn is not None:
                self._fail(txn, str(exc))
                self.poll()
        return True

    def poll(self) -> None:
        now = time.monotonic()
        for txn in tuple(self._transfers.values()):
            if txn.local_event is not None and not txn.local_done:
                try:
                    if txn.local_event.query():
                        txn.local_done = True
                        txn.mark("local")
                        txn.local_event = None
                except Exception as exc:
                    self._fail(txn, f"archive local copy completion: {exc}")
            if txn.handle is not None:
                try:
                    lock = getattr(self.worker, "_nixl_lock", None) or nullcontext()
                    with lock:
                        state = self.worker.nixl_wrapper.check_xfer_state(txn.handle)
                        if state == "DONE":
                            self.worker.nixl_wrapper.release_xfer_handle(txn.handle)
                            txn.handle = None
                            txn.sender_done = True
                            if not txn.cancelled:
                                self._queue(
                                    txn,
                                    UKV_ARCHIVE_DONE,
                                    evidence="sender_done",
                                    success=True,
                                    no_write=False,
                                )
                        elif state != "PROC":
                            self._fail(
                                txn,
                                f"archive WRITE state {state}; DMA retirement unknown",
                            )
                except Exception as exc:
                    self._fail(txn, f"archive WRITE completion: {exc}")
            if txn.role == "decode":
                if txn.cancelled and txn.handle is None:
                    self._queue(txn, UKV_ARCHIVE_DRAINED)
                if txn.ack is not None and txn.handle is None:
                    txn.outbox.clear()
                    self._emit(
                        txn,
                        "retired",
                        {
                            "request_id": txn.plan.consumer_request_id,
                            "committed": txn.ack,
                        },
                    )
            elif txn.cancelled:
                if txn.remote_drained and txn.local_done:
                    self._emit(
                        txn,
                        "drained",
                        {
                            "request_id": txn.plan.producer_request_id,
                            "success": False,
                        },
                    )
            elif txn.targets is not None and txn.local_done:
                if txn.sender_done and (txn.write_done or not txn.has_decode_pages):
                    txn.outbox.pop(UKV_ARCHIVE_ACCEPT, None)
                    if "done" in txn.emitted:
                        continue
                    if txn.plan.kind == "restore":
                        local_copy_bytes, write_bytes = txn.restore_bytes
                    else:
                        regions = self.worker.local_packed_layer_regions
                        write_bytes = sum(
                            regions[page.layer_name].payload_bytes
                            for page in txn.plan.pages
                            if page.source == "decode"
                        )
                        local_copy_bytes = sum(
                            regions[page.layer_name].payload_bytes
                            for page in txn.plan.pages
                            if page.source == "producer"
                        )
                    done = {
                        "request_id": txn.plan.producer_request_id,
                        "success": True,
                        "write_bytes": write_bytes,
                        "local_copy_bytes": local_copy_bytes,
                        "duration_s": now - txn.started,
                        "stages": dict(txn.stages),
                    }
                    if txn.export_ok is not None:
                        done["export_ok"] = txn.export_ok
                    if txn.export_missing is not None:
                        done["export_missing"] = txn.export_missing
                    self._emit(txn, "done", done)
                else:
                    if txn.plan.kind == "restore":
                        self._queue(txn, UKV_ARCHIVE_ACCEPT, writes=txn.writes)
                    else:
                        self._queue(txn, UKV_ARCHIVE_ACCEPT, targets=txn.targets)
                    txn.mark("accept")
            self._send_pending(txn, now)
        for tombstone in self._tombstones.values():
            self._send_pending(tombstone, now)
