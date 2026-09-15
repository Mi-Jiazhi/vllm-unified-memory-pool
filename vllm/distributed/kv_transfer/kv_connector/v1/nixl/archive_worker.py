# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-local archive copies and their cancellation/retirement handshake."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import msgspec
import torch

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
)
_RETRY_INTERVAL_S = 0.1
_MAX_SEND_ATTEMPTS = 64
_MAX_TOMBSTONES = 64


def _identity(plan: ArchivePlan) -> dict[str, Any]:
    return {name: getattr(plan, name) for name in _IDENTITY_FIELDS}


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
    started: float = field(default_factory=lambda: time.monotonic())
    targets: tuple[dict[str, Any], ...] | None = None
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

    @property
    def has_decode_pages(self) -> bool:
        return any(page.source == "decode" for page in self.plan.pages)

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
        self._max_inflight = get_unified_kv_config().archive_max_inflight
        self.events: list[dict[str, Any]] = []
        self._transfers: dict[str, _Transfer] = {}
        self._tombstones: OrderedDict[str, _Tombstone] = OrderedDict()
        self._finished: set[str] = set()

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

    def _emit(self, txn: _Transfer, kind: str, payload: dict[str, Any]) -> None:
        if kind in txn.emitted:
            return
        txn.emitted.add(kind)
        self.events.append(
            {
                "kind": kind,
                "archive_id": txn.plan.archive_id,
                "rank": self.worker.tp_rank,
                "payload": payload,
            }
        )

    def _validate_endpoint(self, plan: ArchivePlan, role: str) -> None:
        plan.validate()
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
        if (
            sum(t.role == "decode" for t in self._transfers.values())
            >= self._max_inflight
        ):
            raise ValueError("decode archive slots are occupied")
        self._transfers[plan.archive_id] = txn
        self._emit(txn, "offered", plan.to_wire())
        self._queue(txn, UKV_ARCHIVE_OFFER, plan=plan.to_wire())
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
                    if self.worker.tp_rank not in plans:
                        continue
                    plan = ArchivePlan.from_wire(plans[self.worker.tp_rank])
                    if plan.archive_id != archive_id:
                        raise ValueError("command archive id mismatch")
                    if txn is not None and plan != txn.plan:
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
                    self._prepare(txn, command["targets"])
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
            if type(target) is not dict or set(target) != {
                "layer_name",
                "logical_page",
                "block_id",
            }:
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

    @staticmethod
    def _check_disjoint(intervals: list[tuple[int, int]]) -> None:
        ordered = sorted(intervals)
        if any(
            right > next_left
            for (_, right), (next_left, _) in zip(ordered, ordered[1:])
        ):
            raise ValueError("archive payloads overlap")

    def _prepare(self, txn: _Transfer, raw_targets: Any) -> None:
        if txn.cancelled:
            return
        targets = self._targets(txn.plan, raw_targets)
        if txn.targets is not None:
            if txn.targets != targets:
                raise ValueError("archive prepare changed targets")
            return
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
        copies = []
        source_intervals = []
        for page in txn.plan.pages:
            if page.source == "producer":
                source = self._page_bytes(page.layer_name, page.block_id)
                source_intervals.append(
                    (source.data_ptr(), source.data_ptr() + source.numel())
                )
                copies.append(
                    (destinations[page.layer_name, page.logical_page], source)
                )
        # Fresh targets must not destroy another page that is still a source.
        for left, right in source_intervals:
            if any(left < end and start < right for start, end in intervals):
                raise ValueError("archive targets alias producer source pages")
        device = next(iter(devices))
        stream = torch.cuda.Stream(device=device)
        zeroed = torch.cuda.Event()
        completed = torch.cuda.Event()
        zeroed.record(torch.cuda.current_stream(device=device))
        stream.wait_event(zeroed)
        txn.targets = targets
        txn.local_stream = stream
        txn.local_done = False
        txn.local_event = completed
        try:
            with torch.cuda.stream(stream):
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

    def _write(self, txn: _Transfer, raw_targets: Any) -> None:
        if txn.cancelled or txn.ack is not None:
            txn.outbox.pop(UKV_ARCHIVE_OFFER, None)
            return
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
        by_page = {(t["layer_name"], t["logical_page"]): t["block_id"] for t in targets}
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
            local_ids.append(local.region_ordinal * local.num_blocks + page.block_id)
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

    def _receive_offer(self, payload: dict[str, Any]) -> None:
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
        if (
            sum(t.role == "producer" for t in self._transfers.values())
            >= self._max_inflight
        ):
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
        self._emit(txn, "offer", plan.to_wire())

    def handle_notification(self, notification: bytes) -> bool:
        prefix = next((p for p in _PREFIXES if notification.startswith(p)), None)
        if prefix is None:
            return False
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
                self._receive_offer(payload)
                return True
            txn = self._transfers.get(archive_id)
            if txn is None or not _matches(payload["identity"], _identity(txn.plan)):
                return True
            if prefix == UKV_ARCHIVE_CANCEL:
                self._cancel(txn)
            elif prefix == UKV_ARCHIVE_REJECT and txn.role == "decode":
                self._fail(txn, str(payload.get("reason", "archive rejected")))
            elif prefix == UKV_ARCHIVE_ACCEPT and txn.role == "decode":
                self._write(txn, payload["targets"])
            elif prefix == UKV_ARCHIVE_DONE and txn.role == "producer":
                evidence = payload.get("evidence")
                if payload.get("success") is not True:
                    self._fail(txn, "archive sender reported failure")
                elif txn.targets is not None and not txn.cancelled:
                    if evidence == "write_done" and txn.has_decode_pages:
                        txn.write_done = True
                    elif evidence == "sender_done":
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
                        txn.local_event = None
                except Exception as exc:
                    self._fail(txn, f"archive local copy completion: {exc}")
            if txn.handle is not None:
                try:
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
                            txn, f"archive WRITE state {state}; DMA retirement unknown"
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
                    self._emit(
                        txn,
                        "done",
                        {
                            "request_id": txn.plan.producer_request_id,
                            "success": True,
                            "write_bytes": sum(
                                self.worker.local_packed_layer_regions[
                                    page.layer_name
                                ].payload_bytes
                                for page in txn.plan.pages
                                if page.source == "decode"
                            ),
                            "local_copy_bytes": sum(
                                self.worker.local_packed_layer_regions[
                                    page.layer_name
                                ].payload_bytes
                                for page in txn.plan.pages
                                if page.source == "producer"
                            ),
                            "duration_s": now - txn.started,
                        },
                    )
                else:
                    self._queue(txn, UKV_ARCHIVE_ACCEPT, targets=txn.targets)
            self._send_pending(txn, now)
        for tombstone in self._tombstones.values():
            self._send_pending(tombstone, now)
