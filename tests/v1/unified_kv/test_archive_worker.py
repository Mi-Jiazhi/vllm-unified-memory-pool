# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tensors and explicit transport/event completion; no CUDA initialization."""

from collections import deque
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import msgspec
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import archive_worker as aw
from vllm.v1.unified_kv.archive import ArchivePage, ArchivePlan


class Event:
    def __init__(self):
        self.ready = False
        self.recorded_on = None
        self.error = None

    def record(self, stream):
        self.recorded_on = stream

    def query(self):
        if self.error is not None:
            raise self.error
        return self.ready


class Stream:
    def __init__(self, device):
        self.device = device
        self.waits = []

    def wait_event(self, event):
        self.waits.append(event)


class Network:
    def __init__(self):
        self.workers = {}
        self.queue = deque()
        self.sent = []
        self.drops = {}

    def send(self, agent, notification):
        self.sent.append((agent, notification))
        for prefix, count in self.drops.items():
            if count and notification.startswith(prefix):
                self.drops[prefix] -= 1
                return
        self.queue.append((agent, notification))

    def pump(self):
        while self.queue:
            agent, notification = self.queue.popleft()
            assert self.workers[agent].handle_notification(notification)


class Transport:
    def __init__(self, network):
        self.network = network
        self.worker = None
        self.transfers = {}
        self.released = []
        self.states = {}
        self.transfer_error = None
        self.make_error = None

    def send_notif(self, agent, *, notif_msg):
        self.network.send(agent, notif_msg)

    def make_prepped_xfer(
        self, operation, local, local_ids, remote, remote_ids, *, notif_msg
    ):
        if self.make_error is not None:
            raise self.make_error
        handle = len(self.transfers) + 1
        self.transfers[handle] = (
            operation,
            local,
            local_ids,
            remote,
            remote_ids,
            notif_msg,
        )
        return handle

    def transfer(self, handle):
        self.states[handle] = "PROC"
        if self.transfer_error is not None:
            raise self.transfer_error

    def check_xfer_state(self, handle):
        return self.states[handle]

    def release_xfer_handle(self, handle):
        assert self.states[handle] == "DONE"
        assert handle not in self.released
        self.released.append(handle)

    @staticmethod
    def descriptor(worker, desc_id):
        for region in worker.local_packed_layer_regions.values():
            ordinal, block = divmod(desc_id, region.num_blocks)
            if ordinal == region.region_ordinal:
                return worker.device_kv_caches[region.layer_name][block][
                    : region.payload_bytes
                ]
        raise AssertionError("unknown descriptor")

    def complete(self, handle=1, *, notify=True):
        operation, _, source_ids, remote, target_ids, notification = self.transfers[
            handle
        ]
        assert operation == "WRITE"
        target_worker = self.network.workers[remote].worker
        for source_id, target_id in zip(source_ids, target_ids, strict=True):
            self.descriptor(target_worker, target_id).copy_(
                self.descriptor(self.worker, source_id)
            )
        self.states[handle] = "DONE"
        if notify:
            self.network.send(remote, notification)


def make_worker(engine, network, *, blocks, stride, offsets, ordinals):
    storage = torch.full((blocks * stride,), 101, dtype=torch.uint8)
    regions = {}
    caches = {}
    for layer, offset, ordinal in zip(("a", "b"), offsets, ordinals, strict=True):
        caches[layer] = storage.as_strided((blocks, 8), (stride, 1), offset)
        regions[layer] = SimpleNamespace(
            layer_name=layer,
            namespace_id=0,
            region_ordinal=ordinal,
            payload_bytes=4,
            slot_bytes=8,
            frame_stride_bytes=stride,
            layer_offset_bytes=offset,
            num_blocks=blocks,
        )
    transport = Transport(network)
    worker = SimpleNamespace(
        engine_id=engine,
        tp_rank=0,
        world_size=1,
        device_kv_caches=caches,
        local_packed_layer_regions=regions,
        local_packed_layer_xfer_handle=engine,
        remote_packed_layer_regions={},
        remote_packed_layer_xfer_handles={},
        _remote_agents={},
        nixl_wrapper=transport,
    )
    transport.worker = worker
    return worker


@pytest.fixture
def pair(monkeypatch):
    events = []
    streams = []
    current = object()
    clock = [0.0]

    def new_event():
        event = Event()
        events.append(event)
        return event

    def new_stream(*, device):
        stream = Stream(device)
        streams.append(stream)
        return stream

    monkeypatch.setattr(torch.cuda, "Event", new_event)
    monkeypatch.setattr(torch.cuda, "Stream", new_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda **kw: current)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(aw.time, "monotonic", lambda: clock[0])
    network = Network()
    p = make_worker(
        "p", network, blocks=16, stride=24, offsets=(4, 16), ordinals=(1, 0)
    )
    d = make_worker(
        "d", network, blocks=12, stride=20, offsets=(0, 12), ordinals=(0, 1)
    )
    for local, remote in ((p, d), (d, p)):
        local._remote_agents[remote.engine_id] = {0: remote.engine_id}
        local.remote_packed_layer_regions[remote.engine_id] = {
            0: remote.local_packed_layer_regions
        }
        local.remote_packed_layer_xfer_handles[remote.engine_id] = {0: remote.engine_id}
    producer, decode = aw.NixlArchiveWorker(p), aw.NixlArchiveWorker(d)
    producer._max_inflight = {"archive": 1, "restore": 1}
    decode._max_inflight = {"archive": 1, "restore": 1}
    network.workers.update(p=producer, d=decode)
    plan = ArchivePlan(
        archive_id="archive",
        producer_request_id="prefill",
        consumer_request_id="decode",
        prefill_request_id=7,
        request_generation=2,
        consumer_generation=9,
        handoff_epoch=3,
        producer_engine_id="p",
        consumer_engine_id="d",
        tp_size=1,
        tp_rank=0,
        num_tokens=4,
        num_prompt_tokens=2,
        token_ids=(1, 2, 3, 4),
        block_hashes=(b"hash1", b"hash2"),
        hash_block_size=2,
        hash_fingerprint="sha256:test",
        pages=(
            ArchivePage("a", 0, "producer", 2),
            ArchivePage("a", 1, "decode", 3),
            ArchivePage("b", 0, "producer", 4),
            ArchivePage("b", 1, "decode", 5),
        ),
    )
    targets = tuple(
        {"layer_name": layer, "logical_page": logical, "block_id": block}
        for layer in ("a", "b")
        for logical, block in ((0, 7), (1, 8))
    )
    p.device_kv_caches["a"][2, :4] = 71
    p.device_kv_caches["b"][4, :4] = 72
    d.device_kv_caches["a"][3, :4] = 81
    d.device_kv_caches["b"][5, :4] = 82
    return SimpleNamespace(
        p=producer,
        d=decode,
        net=network,
        plan=plan,
        targets=targets,
        events=events,
        streams=streams,
        current=current,
        clock=clock,
    )


def command(pair, kind, **kwargs):
    return {
        "kind": kind,
        "archive_id": pair.plan.archive_id,
        "plans": {pair.plan.tp_rank: aw._scheduler_plan(pair.plan).to_wire()},
        **kwargs,
    }


def message(prefix, plan, /, **payload):
    return prefix + msgspec.msgpack.encode({"identity": aw._identity(plan), **payload})


def offered(pair):
    pair.d.offer(pair.plan)
    pair.net.pump()
    assert [e["kind"] for e in pair.d.take_events()] == ["offered"]
    assert [e["kind"] for e in pair.p.take_events()] == ["offer"]


def prepare(pair):
    pair.p.start(
        (
            command(
                pair,
                "prepare",
                targets=pair.targets,
                request_id=pair.plan.producer_request_id,
            ),
        )
    )


def accept(pair):
    prepare(pair)
    pair.events[-1].ready = True
    pair.p.poll()
    pair.net.pump()


def acknowledge(pair, committed):
    pair.p.start((command(pair, "ack", committed=committed),))
    pair.net.pump()


def release(pair):
    pair.d.start(
        (
            {
                "kind": "release",
                "archive_id": pair.plan.archive_id,
                "request_id": pair.plan.consumer_request_id,
            },
        )
    )


def test_payload_only_write_d2d_and_explicit_scheduler_release(pair):
    assert not pair.p.holds_engine("d")
    offered(pair)
    assert pair.p.holds_engine("d")
    assert pair.d.holds_engine("p")
    prepare(pair)
    assert pair.streams[0].waits == [pair.events[0]]
    assert pair.events[0].recorded_on is pair.current
    assert pair.events[1].recorded_on is pair.streams[0]
    assert not pair.d.worker.nixl_wrapper.transfers
    assert not any(n.startswith(aw.UKV_ARCHIVE_ACCEPT) for _, n in pair.net.sent)
    pair.events[-1].ready = True
    pair.p.poll()
    pair.net.pump()
    transport = pair.d.worker.nixl_wrapper
    operation, local, source_ids, remote, target_ids, _ = transport.transfers[1]
    assert (operation, local, remote) == ("WRITE", "d", "p")
    assert source_ids == [3, 12 + 5]
    assert target_ids == [16 + 8, 8]
    transport.complete()
    pair.net.pump()
    assert not pair.p.take_events()  # Remote evidence alone cannot commit.
    assert not transport.released
    pair.d.poll()
    pair.net.pump()
    assert transport.released == [1]
    events = pair.p.take_events()
    assert [e["kind"] for e in events] == ["done"]
    assert events[0]["payload"]["write_bytes"] == 8
    assert events[0]["payload"]["local_copy_bytes"] == 8
    assert events[0]["payload"]["duration_s"] >= 0
    for layer, values in (("a", (71, 81)), ("b", (72, 82))):
        for block, value in zip((7, 8), values, strict=True):
            page = pair.p.worker.device_kv_caches[layer][block]
            assert page[:4].tolist() == [value] * 4
            assert page[4:].tolist() == [101] * 4
    acknowledge(pair, True)
    assert not pair.p.holds_request("prefill")
    assert not pair.p.holds_engine("d")
    assert pair.d.take_events() == (
        {
            "kind": "retired",
            "archive_id": "archive",
            "rank": 0,
            "payload": {"request_id": "decode", "committed": True},
        },
    )
    assert pair.d.holds_request("decode")
    assert pair.d.take_finished() == set()
    release(pair)
    assert pair.d.take_finished() == {"decode"}
    assert pair.d.take_finished() == set()
    assert not pair.d.holds_request("decode")
    assert not pair.d.holds_engine("p")
    release(pair)
    pair.d.handle_notification(
        message(aw.UKV_ARCHIVE_ACCEPT, pair.plan, targets=pair.targets)
    )
    assert len(transport.transfers) == 1


def test_rank_one_uses_rank_one_handles_and_reports_only_local_evidence(pair):
    pair.plan = replace(pair.plan, tp_rank=1, tp_size=2)
    for endpoint in (pair.p, pair.d):
        worker = endpoint.worker
        worker.tp_rank = 1
        worker.world_size = 2
        remote = "p" if endpoint is pair.d else "d"
        worker._remote_agents[remote] = {0: "wrong-agent", 1: remote}
        regions = worker.remote_packed_layer_regions[remote][0]
        worker.remote_packed_layer_regions[remote] = {1: regions}
        worker.remote_packed_layer_xfer_handles[remote] = {0: "wrong-handle", 1: remote}
    offered(pair)
    accept(pair)
    pair.d.worker.nixl_wrapper.complete()
    pair.d.poll()
    pair.net.pump()
    event = pair.p.take_events()[0]
    assert event["rank"] == 1
    assert event["kind"] == "done"
    assert all(agent != "wrong-agent" for agent, _ in pair.net.sent)
    assert pair.d.take_finished() == set()


def test_sender_done_before_remote_evidence_is_not_success(pair):
    offered(pair)
    accept(pair)
    transport = pair.d.worker.nixl_wrapper
    transport.complete(notify=False)
    pair.d.poll()
    pair.net.pump()
    assert not pair.p.take_events()
    pair.p.handle_notification(transport.transfers[1][-1])
    assert [e["kind"] for e in pair.p.take_events()] == ["done"]
    pair.p.handle_notification(transport.transfers[1][-1])
    assert not pair.p.take_events()


def test_duplicate_offer_accept_done_ack_are_idempotent(pair):
    offered(pair)
    pair.d.offer(pair.plan)
    pair.p.handle_notification(
        message(aw.UKV_ARCHIVE_OFFER, pair.plan, plan=pair.plan.to_wire())
    )
    assert not pair.p.take_events()
    accept(pair)
    pair.d.handle_notification(
        message(aw.UKV_ARCHIVE_ACCEPT, pair.plan, targets=pair.targets)
    )
    assert len(pair.d.worker.nixl_wrapper.transfers) == 1
    pair.d.worker.nixl_wrapper.complete()
    pair.d.poll()
    pair.net.pump()
    assert len(pair.p.take_events()) == 1
    acknowledge(pair, True)
    assert len(pair.d.take_events()) == 1
    pair.d.handle_notification(message(aw.UKV_ARCHIVE_ACK, pair.plan, committed=True))
    assert not pair.d.take_events()
    assert pair.d.take_finished() == set()


def test_no_decode_pages_still_wait_for_zeroing_event(pair):
    pair.plan = replace(
        pair.plan,
        pages=tuple(replace(page, source="producer") for page in pair.plan.pages),
    )
    offered(pair)
    prepare(pair)
    pair.net.pump()
    assert not pair.p.take_events()
    assert not pair.d.worker.nixl_wrapper.transfers
    pair.events[-1].ready = True
    pair.p.poll()
    pair.net.pump()
    assert not pair.d.worker.nixl_wrapper.transfers
    assert [e["kind"] for e in pair.p.take_events()] == ["done"]
    acknowledge(pair, True)
    assert pair.d.take_events()[0]["payload"]["committed"] is True


def test_no_producer_pages_still_wait_for_zeroing_event(pair):
    pair.plan = replace(
        pair.plan,
        pages=tuple(replace(page, source="decode") for page in pair.plan.pages),
    )
    offered(pair)
    prepare(pair)
    pair.net.pump()
    assert not pair.d.worker.nixl_wrapper.transfers
    pair.events[-1].ready = True
    pair.p.poll()
    pair.net.pump()
    assert len(pair.d.worker.nixl_wrapper.transfers) == 1


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "extra",
        "duplicate",
        "null",
        "out_of_range",
        "target_alias",
        "source_alias",
    ],
)
def test_bad_targets_fail_before_any_copy(pair, mutation):
    offered(pair)
    targets = [dict(t) for t in pair.targets]
    if mutation == "missing":
        targets.pop()
    elif mutation == "extra":
        targets.append({"layer_name": "a", "logical_page": 4, "block_id": 9})
    elif mutation == "duplicate":
        targets.append(dict(targets[0]))
    elif mutation == "null":
        targets[0]["block_id"] = 0
    elif mutation == "out_of_range":
        targets[0]["block_id"] = 16
    elif mutation == "target_alias":
        targets[1]["block_id"] = targets[0]["block_id"]
    elif mutation == "source_alias":
        targets[0]["block_id"] = 2
    pair.targets = tuple(targets)
    prepare(pair)
    events = pair.p.take_events()
    assert events[0]["kind"] == "failed"
    assert events[0]["payload"]["quarantined"] is False
    assert not pair.events
    assert not pair.d.worker.nixl_wrapper.transfers


@pytest.mark.parametrize(
    "mutation", ["row_stride", "frame_stride", "offset", "payload"]
)
def test_unsafe_tensor_geometry_is_rejected(pair, mutation):
    offered(pair)
    cache = pair.p.worker.device_kv_caches["a"]
    region = pair.p.worker.local_packed_layer_regions["a"]
    if mutation == "row_stride":
        pair.p.worker.device_kv_caches["a"] = cache.as_strided(cache.shape, (24, 2))
    elif mutation == "frame_stride":
        region.frame_stride_bytes = 25
    elif mutation == "offset":
        region.layer_offset_bytes = 5
    else:
        region.payload_bytes = 9
    prepare(pair)
    assert pair.p.take_events()[0]["kind"] == "failed"
    assert not pair.events


def test_payload_size_mismatch_never_starts_write(pair):
    offered(pair)
    pair.p.worker.local_packed_layer_regions["a"].payload_bytes = 5
    accept(pair)
    assert not pair.d.worker.nixl_wrapper.transfers
    assert pair.d.take_events()[0]["kind"] == "failed"


def test_cancel_before_accept_waits_for_local_copy_and_rejects_late_accept(pair):
    offered(pair)
    prepare(pair)
    pair.d.start((command(pair, "cancel"),))
    pair.net.pump()
    assert not pair.p.take_events()
    pair.d.handle_notification(
        message(aw.UKV_ARCHIVE_ACCEPT, pair.plan, targets=pair.targets)
    )
    assert not pair.d.worker.nixl_wrapper.transfers
    pair.events[-1].ready = True
    pair.p.poll()
    assert [e["kind"] for e in pair.p.take_events()] == ["drained"]
    acknowledge(pair, False)
    assert pair.d.take_events()[0]["payload"]["committed"] is False
    release(pair)
    assert pair.d.take_finished() == {"decode"}


def test_cancel_before_prepare_has_no_copy_to_wait_for(pair):
    offered(pair)
    pair.p.start((command(pair, "cancel"),))
    pair.net.pump()
    assert [e["kind"] for e in pair.p.take_events()] == ["drained"]
    assert not pair.events
    acknowledge(pair, False)
    assert pair.d.take_events()[0]["kind"] == "retired"


def test_cancel_inflight_and_error_cannot_release_dma(pair):
    offered(pair)
    accept(pair)
    transport = pair.d.worker.nixl_wrapper
    pair.d.start((command(pair, "cancel"),))
    pair.net.pump()
    pair.clock[0] += 10_000
    pair.d.poll()
    assert not transport.released
    assert not any(n.startswith(aw.UKV_ARCHIVE_DRAINED) for _, n in pair.net.sent)
    transport.states[1] = "ERROR"
    pair.d.poll()
    pair.net.pump()
    assert pair.d.take_events()[0]["payload"]["quarantined"] is True
    assert not pair.p.take_events()
    assert pair.d.holds_request("decode")
    assert pair.d.take_finished() == set()
    assert not transport.released
    transport.complete()
    pair.d.poll()
    pair.net.pump()
    assert transport.released == [1]
    assert [e["kind"] for e in pair.p.take_events()] == ["drained"]
    acknowledge(pair, False)
    assert pair.d.take_events()[0]["payload"]["committed"] is False


def test_transfer_submission_exception_retains_handle(pair):
    offered(pair)
    pair.d.worker.nixl_wrapper.transfer_error = RuntimeError("submitted then failed")
    accept(pair)
    transport = pair.d.worker.nixl_wrapper
    assert pair.d.take_events()[0]["payload"]["quarantined"] is True
    assert not transport.released
    assert not pair.p.take_events()
    transport.complete()
    pair.d.poll()
    pair.net.pump()
    assert [e["kind"] for e in pair.p.take_events()] == ["drained"]


def test_setup_failure_without_handle_drains_safely(pair):
    offered(pair)
    pair.d.worker.nixl_wrapper.make_error = RuntimeError("cannot prepare")
    accept(pair)
    assert pair.d.take_events()[0]["payload"]["quarantined"] is False
    assert [e["kind"] for e in pair.p.take_events()] == ["drained"]
    assert not pair.d.worker.nixl_wrapper.released


def test_local_event_error_cannot_drain_until_positive_completion(pair):
    offered(pair)
    prepare(pair)
    pair.events[-1].error = RuntimeError("event query failed")
    pair.p.poll()
    pair.net.pump()
    assert [e["kind"] for e in pair.p.take_events()] == ["failed"]
    assert pair.p.holds_request("prefill")
    pair.events[-1].error = None
    pair.events[-1].ready = True
    pair.p.poll()
    assert [e["kind"] for e in pair.p.take_events()] == ["drained"]


def test_partial_copy_exception_still_waits_for_recorded_event(pair, monkeypatch):
    offered(pair)
    original = torch.Tensor.copy_
    copied = []

    def failing_copy(target, source, **kwargs):
        copied.append(target)
        if len(copied) == 2:
            raise RuntimeError("second copy failed after first was enqueued")
        return original(target, source, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", failing_copy)
    prepare(pair)
    pair.net.pump()
    assert pair.p.take_events()[0]["payload"]["quarantined"] is True
    assert pair.events[-1].recorded_on is pair.streams[0]
    assert not pair.d.worker.nixl_wrapper.transfers
    pair.events[-1].ready = True
    pair.p.poll()
    assert pair.p.take_events()[0]["kind"] == "drained"


def test_missing_local_completion_event_stays_quarantined(pair, monkeypatch):
    offered(pair)
    original = Event.record

    def failed_record(event, stream):
        if stream is not pair.current:
            raise RuntimeError("cannot record copy completion")
        original(event, stream)

    monkeypatch.setattr(Event, "record", failed_record)
    prepare(pair)
    pair.net.pump()
    assert pair.p.take_events()[0]["payload"]["quarantined"] is True
    pair.clock[0] += 10_000
    pair.p.poll()
    assert not pair.p.take_events()
    assert pair.p.holds_request("prefill")


def test_handle_release_failure_does_not_report_sender_success(pair, monkeypatch):
    offered(pair)
    accept(pair)
    transport = pair.d.worker.nixl_wrapper
    original = transport.release_xfer_handle

    def failed_release(handle):
        raise RuntimeError("cannot release completed handle")

    monkeypatch.setattr(transport, "release_xfer_handle", failed_release)
    transport.complete()
    pair.d.poll()
    pair.net.pump()
    assert pair.d.take_events()[0]["payload"]["quarantined"] is True
    assert not pair.p.take_events()
    assert not transport.released
    monkeypatch.setattr(transport, "release_xfer_handle", original)
    pair.d.poll()
    pair.net.pump()
    assert transport.released == [1]
    assert pair.p.take_events()[0]["kind"] == "drained"


@pytest.mark.parametrize("field", aw._IDENTITY_FIELDS)
def test_stale_or_wrong_identity_does_not_cancel_live_transaction(pair, field):
    offered(pair)
    identity = aw._identity(pair.plan)
    identity[field] = (
        identity[field] + 1 if type(identity[field]) is int else identity[field] + "old"
    )
    pair.d.handle_notification(
        aw.UKV_ARCHIVE_CANCEL + msgspec.msgpack.encode({"identity": identity})
    )
    assert not pair.d._transfers["archive"].cancelled
    assert not pair.d.take_events()


def test_wrong_identity_types_and_unknown_transactions_are_consumed(pair):
    offered(pair)
    identity = aw._identity(pair.plan)
    identity["tp_rank"] = False
    pair.d.handle_notification(
        aw.UKV_ARCHIVE_CANCEL + msgspec.msgpack.encode({"identity": identity})
    )
    assert not pair.d._transfers["archive"].cancelled
    other = replace(pair.plan, archive_id="unknown")
    for prefix in aw._PREFIXES:
        if prefix == aw.UKV_ARCHIVE_OFFER:
            continue
        assert pair.d.handle_notification(message(prefix, other))
    assert set(pair.d._transfers) == {"archive"}
    assert pair.d.handle_notification(aw.UKV_ARCHIVE_DONE + b"\xc1")
    assert not pair.d.handle_notification(b"ordinary-request:1")


def test_early_ack_and_release_do_not_unpin(pair):
    offered(pair)
    pair.d.handle_notification(message(aw.UKV_ARCHIVE_ACK, pair.plan, committed=True))
    release(pair)
    assert pair.d.take_finished() == set()
    assert pair.d.holds_request("decode")
    assert not pair.d.take_events()


def test_ack_while_local_handle_exists_waits_for_retirement(pair):
    offered(pair)
    accept(pair)
    pair.d.handle_notification(message(aw.UKV_ARCHIVE_ACK, pair.plan, committed=True))
    assert not pair.d.take_events()
    assert not pair.d.worker.nixl_wrapper.released
    pair.d.worker.nixl_wrapper.complete()
    pair.d.poll()
    assert pair.d.take_events()[0]["kind"] == "retired"
    assert pair.d.worker.nixl_wrapper.released == [1]


def test_notification_loss_retries_offer_and_tombstone_ack(pair):
    pair.net.drops[aw.UKV_ARCHIVE_OFFER] = 1
    pair.d.offer(pair.plan)
    pair.net.pump()
    assert not pair.p.take_events()
    pair.clock[0] += 0.2
    pair.d.poll()
    pair.net.pump()
    assert pair.p.take_events()[0]["kind"] == "offer"
    pair.d.take_events()
    accept(pair)
    pair.d.worker.nixl_wrapper.complete()
    pair.d.poll()
    pair.net.pump()
    pair.p.take_events()
    pair.net.drops[aw.UKV_ARCHIVE_ACK] = 1
    acknowledge(pair, True)
    assert not pair.d.take_events()
    assert not pair.p.holds_request("prefill")
    pair.clock[0] += 0.2
    pair.p.poll()
    pair.net.pump()
    assert pair.d.take_events()[0]["kind"] == "retired"


def test_lost_offer_then_cancel_reestablishes_identity_without_write(pair):
    pair.net.drops[aw.UKV_ARCHIVE_OFFER] = 1
    pair.d.offer(pair.plan)
    pair.net.pump()
    assert not pair.p.take_events()
    pair.d.start((command(pair, "cancel"),))
    pair.net.pump()
    assert not pair.p.take_events()
    pair.clock[0] += 0.2
    pair.d.poll()
    pair.net.pump()
    assert [e["kind"] for e in pair.p.take_events()] == ["offer", "drained"]
    assert not pair.d.worker.nixl_wrapper.transfers
    acknowledge(pair, False)
    assert pair.d.take_events()[-1]["kind"] == "retired"


def test_committed_ack_wins_race_with_later_decode_timeout(pair):
    offered(pair)
    accept(pair)
    pair.d.worker.nixl_wrapper.complete()
    pair.d.poll()
    pair.net.pump()
    assert pair.p.take_events()[0]["kind"] == "done"
    pair.net.drops[aw.UKV_ARCHIVE_ACK] = 1
    acknowledge(pair, True)
    assert not pair.d.take_events()
    pair.d.start((command(pair, "cancel"),))
    pair.net.pump()
    pair.clock[0] += 0.2
    pair.p.poll()
    pair.net.pump()
    assert pair.d.take_events()[0]["payload"]["committed"] is True
    release(pair)
    assert pair.d.take_finished() == {"decode"}


def test_scheduler_commit_ack_can_follow_later_worker_cancellation(pair):
    offered(pair)
    accept(pair)
    pair.d.worker.nixl_wrapper.complete()
    pair.d.poll()
    pair.net.pump()
    assert pair.p.take_events()[0]["kind"] == "done"
    pair.d.start((command(pair, "cancel"),))
    pair.net.pump()
    assert pair.p.take_events()[0]["kind"] == "drained"
    acknowledge(pair, True)
    assert pair.d.take_events()[0]["payload"]["committed"] is True
    assert not pair.p.holds_request("prefill")


def test_resent_offer_copies_are_answered_without_decoding(pair, monkeypatch):
    offered(pair)
    copy = next(n for _, n in pair.net.sent if n.startswith(aw.UKV_ARCHIVE_OFFER))
    decoded, answered = [], []
    from_wire = aw.ArchivePlan.from_wire.__func__
    monkeypatch.setattr(
        aw.ArchivePlan,
        "from_wire",
        classmethod(lambda cls, wire: decoded.append(1) or from_wire(cls, wire)),
    )
    send_pending = pair.p._send_pending
    monkeypatch.setattr(
        pair.p,
        "_send_pending",
        lambda txn, now: answered.append(txn) or send_pending(txn, now),
    )
    # The consumer resends until the producer answers; a slow producer step
    # finds a backlog of identical copies.
    for _ in range(20):
        assert pair.p.handle_notification(copy)
    assert not decoded
    assert len(answered) == 20
    assert answered[0] is pair.p._transfers[pair.plan.archive_id]
    assert not pair.p.take_events()
    # A different plan under the same id still takes the checked path.
    other = replace(pair.plan, consumer_request_id="other")
    pair.p.handle_notification(
        message(aw.UKV_ARCHIVE_OFFER, other, plan=other.to_wire())
    )
    assert decoded
    # The rest of the protocol is unaffected.
    accept(pair)
    pair.d.worker.nixl_wrapper.complete()
    pair.d.poll()
    pair.net.pump()
    assert len(pair.p.take_events()) == 1


def test_rejected_offer_uses_bounded_tombstone_and_can_retire(pair):
    occupied = replace(pair.plan, archive_id="occupied", consumer_request_id="other")
    pair.p.handle_notification(
        message(aw.UKV_ARCHIVE_OFFER, occupied, plan=occupied.to_wire())
    )
    pair.p.take_events()
    pair.d.offer(pair.plan)
    pair.d.take_events()
    pair.net.pump()
    assert [e["kind"] for e in pair.d.take_events()] == ["failed", "retired"]
    assert set(pair.p._transfers) == {"occupied"}
    assert pair.plan.archive_id in pair.p._tombstones
    assert not pair.d.worker.nixl_wrapper.transfers
    release(pair)
    assert pair.d.take_finished() == {"decode"}


def test_retries_and_tombstones_are_bounded(pair):
    offered(pair)
    for _ in range(aw._MAX_SEND_ATTEMPTS + 5):
        pair.clock[0] += 0.2
        pair.d.poll()
        pair.net.pump()
    offers = [n for _, n in pair.net.sent if n.startswith(aw.UKV_ARCHIVE_OFFER)]
    assert len(offers) == aw._MAX_SEND_ATTEMPTS
    for index in range(aw._MAX_TOMBSTONES + 5):
        plan = replace(pair.plan, archive_id=f"rejected-{index}")
        pair.p.handle_notification(
            message(aw.UKV_ARCHIVE_OFFER, plan, plan=plan.to_wire())
        )
    assert len(pair.p._tombstones) == aw._MAX_TOMBSTONES
    assert set(pair.p._transfers) == {"archive"}


def test_configured_inflight_limit_counts_pending_and_cancelled_transactions(pair):
    pair.p._max_inflight = {"archive": 2, "restore": 1}
    pair.d._max_inflight = {"archive": 2, "restore": 1}
    offered(pair)
    second = replace(pair.plan, archive_id="second", consumer_request_id="second")
    pair.d.offer(second)
    pair.net.pump()
    assert set(pair.d._transfers) == set(pair.p._transfers) == {"archive", "second"}
    third = replace(pair.plan, archive_id="third", consumer_request_id="third")
    with pytest.raises(ValueError, match="slots are occupied"):
        pair.d.offer(third)
    pair.d.start((command(pair, "cancel"),))
    pair.net.pump()
    with pytest.raises(ValueError, match="slots are occupied"):
        pair.d.offer(third)


def _restore_pair(pair, rows):
    """Turn the fixture into a restore of homes a=(2, 3) and b=(4, 6).

    The producer rows say layer a's two pages swapped homes and layer b's
    page 0 is owned by the consumer. The consumer offers every page it holds:
    b0 in block 5 and b1 in block 7, which the producer, whose row puts b1
    at home, does not need.
    """
    pair.plan = replace(
        pair.plan,
        kind="restore",
        num_tokens=2,
        token_ids=(),
        block_hashes=(),
        hash_block_size=1,
        pages=(ArchivePage("b", 0, "decode", 5), ArchivePage("b", 1, "decode", 7)),
    )
    pair.homes = {"a": (2, 3), "b": (4, 6)}
    pair.held = {"a": (2, 3), "b": (4, 6)}
    caches = pair.p.worker.device_kv_caches
    caches["a"][2, :4] = 61  # page 1's bytes in page 0's home
    caches["a"][3, :4] = 60  # page 0's bytes in page 1's home
    caches["b"][4, :4] = 59  # a victim the consumer wrote over page 0's home
    pair.p.worker._peer_fetch_negotiator = SimpleNamespace(
        request_rows=lambda prefill_request_id: rows
    )


def restore_prepare(pair):
    pair.p.start(
        (
            command(
                pair,
                "prepare",
                homes=pair.homes,
                held=pair.held,
                request_id=pair.plan.producer_request_id,
            ),
        )
    )


def test_restore_events_carry_no_pages_but_the_offer_does(pair):
    _restore_pair(pair, {"a": [3, 2], "b": [-2, 6]})
    pair.d.offer(pair.plan)
    [offered_event] = pair.d.take_events()
    assert offered_event["payload"]["pages"] == []
    pair.net.pump()
    [offer_event] = pair.p.take_events()
    assert offer_event["payload"] == offered_event["payload"]
    assert pair.p._transfers[pair.plan.archive_id].plan == pair.plan


def test_restore_rehomes_a_swap_cycle_and_consumer_pages(pair):
    _restore_pair(pair, {"a": [3, 2], "b": [-2, 6]})
    offered(pair)
    restore_prepare(pair)
    pair.events[-1].ready = True
    pair.p.poll()
    pair.net.pump()
    transport = pair.d.worker.nixl_wrapper
    _, _, source_ids, _, target_ids, _ = transport.transfers[1]
    # Only b0 is written: b1's row is its home, so its offer goes unused.
    assert (source_ids, target_ids) == ([12 + 5], [4])
    transport.complete()
    pair.net.pump()
    pair.d.poll()
    pair.net.pump()
    [done] = pair.p.take_events()
    assert done["kind"] == "done"
    assert (done["payload"]["local_copy_bytes"], done["payload"]["write_bytes"]) == (
        8,
        4,
    )
    caches = pair.p.worker.device_kv_caches
    assert caches["a"][2, :4].tolist() == [60] * 4
    assert caches["a"][3, :4].tolist() == [61] * 4
    assert caches["b"][4, :4].tolist() == [82] * 4


@pytest.mark.parametrize(
    "rows,offer,reason",
    [
        ({"a": [3, 2], "b": [5, 6]}, None, "restore_source_not_held"),
        ({"a": [3, 2], "b": [-2, 9]}, None, "restore_source_not_held"),
        ({"a": [3, 3], "b": [-2, 6]}, None, "alias"),
        ({"a": [3, 2], "b": [-1, 6]}, None, "has no source"),
        ({"a": [3, 2], "b": [-2, 6]}, (), "misses consumer-owned pages"),
    ],
)
def test_restore_refuses_rows_it_cannot_rehome(pair, rows, offer, reason):
    _restore_pair(pair, rows)
    if offer is not None:
        pair.plan = replace(pair.plan, pages=offer)
    offered(pair)
    before = pair.p.worker.device_kv_caches["a"].clone()
    restore_prepare(pair)
    [event] = pair.p.take_events()
    assert event["kind"] == "failed"
    assert reason in event["payload"]["reason"]
    assert torch.equal(pair.p.worker.device_kv_caches["a"], before)
    assert not any(n.startswith(aw.UKV_ARCHIVE_ACCEPT) for _, n in pair.net.sent)


@pytest.mark.parametrize(
    "mutation,reason",
    [("unheld_source", "restore_source_not_held"), ("shared_home", "alias")],
)
def test_restore_rejects_unsafe_homes_before_any_copy(pair, mutation, reason):
    _restore_pair(pair, {"a": [3, 2], "b": [-2, 6]})
    if mutation == "unheld_source":
        pair.held["a"] = (2,)
    else:
        pair.homes["a"] = (5, 5)
        pair.held["a"] = (2, 3, 5)
    offered(pair)
    before = pair.p.worker.device_kv_caches["a"].clone()
    restore_prepare(pair)
    [event] = pair.p.take_events()
    assert event["kind"] == "failed"
    assert reason in event["payload"]["reason"]
    assert torch.equal(pair.p.worker.device_kv_caches["a"], before)
    assert not pair.events


def test_restore_consumer_refuses_a_payload_size_mismatch(pair):
    _restore_pair(pair, {"a": [3, 2], "b": [-2, 6]})
    pair.d.worker.local_packed_layer_regions["b"].payload_bytes = 3
    offered(pair)
    restore_prepare(pair)
    pair.events[-1].ready = True
    pair.p.poll()
    pair.net.pump()
    assert not pair.d.worker.nixl_wrapper.transfers
    [event] = pair.d.take_events()
    assert event["kind"] == "failed"
    assert "payload sizes differ" in event["payload"]["reason"]


def _export_pair(pair, offer):
    """A restore of layer a (a swap cycle on the producer) that also fills a
    synthetic request: a's pages and generated page a2, and pages of layer b,
    which the restore does not cover, from producer block 4 or the consumer.
    """
    pair.plan = replace(
        pair.plan,
        kind="restore",
        num_prompt_tokens=4,
        num_tokens=6,
        token_ids=(5, 6),
        block_hashes=(),
        pages=offer,
    )
    caches = pair.p.worker.device_kv_caches
    caches["a"][2, :4] = 61
    caches["a"][3, :4] = 60
    caches["b"][4, :4] = 59
    pair.d.worker.device_kv_caches["a"][9, :4] = 91
    pair.d.worker.device_kv_caches["b"][7, :4] = 92
    pair.p.worker._peer_fetch_negotiator = SimpleNamespace(
        request_rows=lambda prefill_request_id: {"a": [3, 2]}
    )
    offered(pair)
    pair.p.start(
        (
            command(
                pair,
                "prepare",
                homes={"a": (2, 3)},
                held={"a": (2, 3)},
                targets=tuple(
                    dict(layer_name=layer, logical_page=page, block_id=block)
                    for layer, page, block in (
                        ("a", 0, 10),
                        ("a", 1, 11),
                        ("a", 2, 12),
                        ("b", 0, 13),
                        ("b", 1, 14),
                    )
                ),
                sources={"b": (4, 0)},
                request_id=pair.plan.producer_request_id,
            ),
        )
    )
    pair.events[-1].ready = True
    pair.p.poll()
    pair.net.pump()
    for handle in pair.d.worker.nixl_wrapper.transfers:
        pair.d.worker.nixl_wrapper.complete(handle)
    pair.net.pump()
    pair.d.poll()
    pair.net.pump()
    [done] = pair.p.take_events()
    assert done["kind"] == "done"
    return done["payload"], caches


def test_restore_fills_an_export_from_producer_rows_sources_and_consumer(pair):
    payload, caches = _export_pair(
        pair, (ArchivePage("a", 2, "decode", 9), ArchivePage("b", 1, "decode", 7))
    )
    assert payload["export_ok"] is True
    # The restore still re-homes the swap cycle ...
    assert caches["a"][2, :4].tolist() == [60] * 4
    assert caches["a"][3, :4].tolist() == [61] * 4
    # ... and every export page got its own bytes, read before the re-homing.
    for layer, block, value in (
        ("a", 10, 60),
        ("a", 11, 61),
        ("a", 12, 91),
        ("b", 13, 59),
        ("b", 14, 92),
    ):
        assert caches[layer][block, :4].tolist() == [value] * 4
    assert (payload["local_copy_bytes"], payload["write_bytes"]) == (20, 8)


def test_restore_skips_an_export_page_without_a_source(pair):
    caches = pair.p.worker.device_kv_caches
    before = caches["b"][14].clone()
    payload, caches = _export_pair(pair, (ArchivePage("a", 2, "decode", 9),))
    assert payload["export_ok"] is False
    assert payload["export_missing"] == "b:1:source"
    assert caches["a"][2, :4].tolist() == [60] * 4
    assert torch.equal(caches["b"][14], before)
    assert not pair.d.worker.nixl_wrapper.transfers


def test_a_layer_group_offered_once_covers_all_its_layers(pair):
    plan = replace(
        pair.plan,
        kind="restore",
        num_prompt_tokens=4,
        num_tokens=4,
        token_ids=(),
        block_hashes=(),
        group_layers=(("g.0", "g.1"),),
        pages=(ArchivePage("g.0", 0, "decode", 7),),
    )
    targets = [
        dict(layer_name=layer, logical_page=0, block_id=block)
        for layer, block in (("g.0", 13), ("g.1", 14))
    ]
    copies, writes, missing = aw.NixlArchiveWorker._export_plan(
        plan, targets, {}, {}, {}
    )
    assert (copies, missing) == ([], None)
    assert writes == {"g.0": ([0], [13]), "g.1": ([0], [14])}
    resolved = aw.NixlArchiveWorker._restore_writes(plan, writes)
    assert {layer: blocks.tolist() for layer, (blocks, _) in resolved.items()} == {
        "g.0": [7],
        "g.1": [7],
    }


def test_restore_with_nothing_displaced_completes_without_copies(pair):
    _restore_pair(pair, {"a": [2, 3], "b": [4, 6]})
    pair.plan = replace(pair.plan, pages=())
    offered(pair)
    restore_prepare(pair)
    pair.events[-1].ready = True
    pair.p.poll()
    pair.net.pump()
    pair.d.poll()
    pair.net.pump()
    assert [e["kind"] for e in pair.p.take_events()] == ["done"]
    assert not pair.d.worker.nixl_wrapper.transfers


def test_unregistered_or_wrong_rank_offer_never_creates_transaction(pair):
    plan = replace(pair.plan, tp_rank=1, tp_size=2)
    pair.p.handle_notification(message(aw.UKV_ARCHIVE_OFFER, plan, plan=plan.to_wire()))
    assert not pair.p._transfers
    pair.p.worker._remote_agents.clear()
    pair.p.handle_notification(
        message(aw.UKV_ARCHIVE_OFFER, pair.plan, plan=pair.plan.to_wire())
    )
    assert not pair.p._transfers
