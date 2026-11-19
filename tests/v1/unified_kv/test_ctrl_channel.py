# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Out-of-band producer reports, worker -> engine core (UNIFIED_KV_CTRL_CHANNEL)."""

import socket
import threading
import time
from collections import defaultdict
from types import SimpleNamespace
from typing import Any

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (
    MooncakeStoreWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker import (
    KVCacheStoreSendingThread,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
    NixlBaseConnectorScheduler,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.unified_kv import ctrl_channel
from vllm.v1.unified_kv.warm_metadata import UnifiedKVWarmRelease


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def channel(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("UNIFIED_KV_CTRL_PORT", str(_free_port()))
    monkeypatch.setattr(ctrl_channel, "ENABLED", True)
    monkeypatch.setattr(ctrl_channel, "_sender", None)
    config = SimpleNamespace(parallel_config=SimpleNamespace(master_addr="127.0.0.1"))
    receiver = ctrl_channel.ControlReceiver(ctrl_channel.channel_address(config))
    ctrl_channel.init_sender(config)
    yield receiver
    receiver.close()


def _drain(receiver: ctrl_channel.ControlReceiver, count: int) -> list[dict]:
    messages: list[dict] = []
    deadline = time.monotonic() + 5.0
    while len(messages) < count and time.monotonic() < deadline:
        messages.extend(receiver.drain())
        time.sleep(0.005)
    time.sleep(0.05)
    messages.extend(receiver.drain())
    assert len(messages) == count, messages
    return messages


def _release(**overrides: Any) -> UnifiedKVWarmRelease:
    values: dict[str, Any] = dict(
        request_id="req",
        prefill_request_id=7,
        request_generation=1,
        handoff_epoch=1,
        consumer_engine_id="consumer-engine",
        consumer_tp_rank=0,
        expected_tp_size=4,
        pages_by_group={0: (0, 1)},
        expected_world_size=8,
    )
    values.update(overrides)
    return UnifiedKVWarmRelease(**values)


def _release_scheduler() -> NixlBaseConnectorScheduler:
    scheduler = object.__new__(NixlBaseConnectorScheduler)
    scheduler._last_worker_meta = None
    scheduler._pending_unified_kv_warm_releases = {}
    scheduler._unified_kv_warm_release_ranks = {}
    scheduler._pending_unified_kv_swapped_blocks = set()
    scheduler._unified_kv_swapped_ring_overflowed = False
    scheduler._unified_kv_warm_candidates = {}
    scheduler._c4a_permute_specs = {}
    scheduler._c4a_permute_digests = {}
    scheduler._c4a_permute_conflicts = set()
    return scheduler


def _feed(scheduler, messages: list[dict]) -> None:
    for message in messages:
        scheduler.update_connector_worker_meta(ctrl_channel.to_worker_metadata(message))


def test_warm_release_round_trips(channel):
    release = _release(
        pages_by_group={0: (0, 1), 17: (3,)},
        decode_owned_pages_by_group={0: (1,), 17: (3,)},
    )
    ctrl_channel.send_warm_release(release, rank=5, world=8)

    [message] = _drain(channel, 1)
    meta = ctrl_channel.to_worker_metadata(message)
    assert meta.releases == (release,)
    assert meta.release_rank_sets() == {release.identity: frozenset({5})}
    assert meta.expected_workers == 8


def test_channel_reports_reach_the_same_quorum(channel):
    scheduler = _release_scheduler()
    release = _release()
    for rank in (0, 1, 2, 3, 4, 5, 6, 3):
        ctrl_channel.send_warm_release(release, rank=rank, world=8)
    _feed(scheduler, _drain(channel, 8))
    assert scheduler.take_unified_kv_warm_releases() == ()

    ctrl_channel.send_warm_release(release, rank=7, world=8)
    _feed(scheduler, _drain(channel, 1))
    assert scheduler.take_unified_kv_warm_releases() == (release,)


def test_conflicting_release_fails_closed(channel):
    scheduler = _release_scheduler()
    ctrl_channel.send_warm_release(_release(), rank=0, world=8)
    ctrl_channel.send_warm_release(
        _release(pages_by_group={0: (0, 2)}), rank=1, world=8
    )
    first, second = _drain(channel, 2)
    _feed(scheduler, [first])
    for rank in range(1, 8):
        ctrl_channel.send_warm_release(_release(), rank=rank, world=8)
    _feed(scheduler, _drain(channel, 7))
    with pytest.raises(ValueError, match="Conflicting"):
        _feed(scheduler, [second])


def _send_thread() -> KVCacheStoreSendingThread:
    thread = object.__new__(KVCacheStoreSendingThread)
    thread.done_task_lock = threading.Lock()
    thread.stored_requests = defaultdict(int)
    thread._failed_exports = set()
    thread._skip_store_requests = set()
    thread._saved_offset = {}
    return thread


def test_export_done_is_reported_once_by_the_send_thread(channel):
    thread = _send_thread()
    thread.add_stored_request("export")
    thread.add_stored_request("export")
    thread.add_stored_request("store")

    thread.dec_stored_request("export", export=True)
    thread._mark_export_failed("export")
    thread.dec_stored_request("export", export=True)
    thread.dec_stored_request("store")
    # The model thread dropping the finished entry reports nothing more.
    thread.delete_finished_stored_request("export")
    thread.dec_stored_request("export", export=True)

    [message] = _drain(channel, 1)
    assert ctrl_channel.to_worker_metadata(message) == MooncakeStoreWorkerMetadata(
        {"export": 1}, ("export",)
    )
    assert thread._failed_exports == set()


def test_scheduler_drains_the_channel_into_the_connector(channel):
    class _Connector:
        def __init__(self) -> None:
            self.metas: list[object] = []

        def update_connector_worker_meta(self, meta: object) -> None:
            self.metas.append(meta)

    scheduler = object.__new__(Scheduler)
    scheduler._ukv_ctrl = channel
    scheduler.connector = _Connector()
    assert not scheduler._drain_unified_kv_ctrl()

    ctrl_channel.send_warm_release(_release(), rank=2, world=8)
    ctrl_channel.send_export_done("export", failed=False)
    deadline = time.monotonic() + 5.0
    while len(scheduler.connector.metas) < 2 and time.monotonic() < deadline:
        scheduler._drain_unified_kv_ctrl()
        time.sleep(0.005)

    release_meta, export_meta = scheduler.connector.metas
    assert release_meta.releases == (_release(),)
    assert export_meta == MooncakeStoreWorkerMetadata({"export": 1}, ())


def test_send_fails_loud_once_nobody_drains(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("UNIFIED_KV_CTRL_PORT", str(_free_port()))
    monkeypatch.setattr(ctrl_channel, "_sender", None)
    ctrl_channel.init_sender(
        SimpleNamespace(parallel_config=SimpleNamespace(master_addr="127.0.0.1"))
    )
    with pytest.raises(RuntimeError, match="stopped draining"):
        for _ in range(100_000):
            ctrl_channel.send_export_done("export", failed=False)


def test_command_channel_pub_sub_and_load_done_quorum(
    channel, monkeypatch: pytest.MonkeyPatch
):
    from vllm.v1.request import RequestStatus

    cmd_port = _free_port()
    monkeypatch.setenv("UNIFIED_KV_CMD_PORT", str(cmd_port))
    assert ctrl_channel.cmd_channel_enabled()
    config = SimpleNamespace(parallel_config=SimpleNamespace(master_addr="127.0.0.1"))
    received_w0: list[tuple[str, Any]] = []
    received_w1: list[tuple[str, Any]] = []
    pub = ctrl_channel.CommandPublisher(ctrl_channel.cmd_channel_address(config))
    sub0 = ctrl_channel.CommandSubscriber(
        ctrl_channel.cmd_channel_address(config),
        lambda k, p: received_w0.append((k, p)),
    )
    sub1 = ctrl_channel.CommandSubscriber(
        ctrl_channel.cmd_channel_address(config),
        lambda k, p: received_w1.append((k, p)),
    )
    try:
        # Wait briefly for ZMQ PUB/SUB slow-joiner subscription handshake
        time.sleep(0.1)
        pub.publish(ctrl_channel.CMD_HANDOFF_EXPORTS, ["exp1", "exp2"])
        pub.publish(ctrl_channel.CMD_STORE_LOADS, ["load1"])
        deadline = time.monotonic() + 5.0
        while (len(received_w0) < 2 or len(received_w1) < 2) and (
            time.monotonic() < deadline
        ):
            time.sleep(0.01)
        assert received_w0 == [
            (ctrl_channel.CMD_HANDOFF_EXPORTS, ["exp1", "exp2"]),
            (ctrl_channel.CMD_STORE_LOADS, ["load1"]),
        ]
        assert received_w1 == received_w0
    finally:
        sub0.close()
        sub1.close()
        pub.close()

    # Verify LOAD_DONE quorum aggregation in Scheduler._drain_unified_kv_ctrl
    scheduler = object.__new__(Scheduler)
    scheduler._ukv_ctrl = channel
    scheduler._ukv_load_ranks = {}
    scheduler._ukv_load_invalid_blocks = {}
    scheduler._ukv_trace = None
    scheduler.connector = SimpleNamespace(update_connector_worker_meta=lambda m: None)
    scheduler.finished_recving_kv_req_ids = set()
    req = SimpleNamespace(status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    scheduler.requests = {"req-load-1": req}

    ctrl_channel.send_load_done("req-load-1", rank=0, world=2)
    time.sleep(0.02)
    scheduler._drain_unified_kv_ctrl()
    assert "req-load-1" not in scheduler.finished_recving_kv_req_ids

    ctrl_channel.send_load_done("req-load-1", rank=1, world=2)
    time.sleep(0.02)
    scheduler._drain_unified_kv_ctrl()
    assert "req-load-1" in scheduler.finished_recving_kv_req_ids


def test_chat_completion_request_accepts_prompt_token_ids_with_empty_messages():
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    req = ChatCompletionRequest(
        model="dsv4-flash",
        messages=[],
        prompt_token_ids=[101, 102, 103],
        stream=True,
    )
    assert req.messages == []
    assert req.prompt_token_ids == [101, 102, 103]


def test_command_subscriber_topic_filtering_isolates_nixl_from_mooncake(monkeypatch):
    """Verify WP-P4: ZMQ topic filtering ensures NixlConnector's OOB subscriber
    receives only NIXL commands without unpickling large Mooncake payloads."""
    cmd_port = _free_port()
    monkeypatch.setenv("UNIFIED_KV_CTRL_CHANNEL", "1")
    monkeypatch.setenv("UNIFIED_KV_CMD_PORT", str(cmd_port))
    config = SimpleNamespace(parallel_config=SimpleNamespace(master_addr="127.0.0.1"))

    class _PoisonPayload:
        def __reduce__(self):
            return (_raise_on_unpickle, ())

    nixl_received: list[tuple[str, object]] = []
    mc_received: list[tuple[str, object]] = []
    pub = ctrl_channel.CommandPublisher(ctrl_channel.cmd_channel_address(config))
    sub_nixl = ctrl_channel.CommandSubscriber(
        ctrl_channel.cmd_channel_address(config),
        lambda k, p: nixl_received.append((k, p)),
        topics=(
            ctrl_channel.CMD_NIXL_IMPORT_READS,
            ctrl_channel.CMD_PEER_FETCH_INSTALLS,
        ),
    )
    sub_mc = ctrl_channel.CommandSubscriber(
        ctrl_channel.cmd_channel_address(config),
        lambda k, p: mc_received.append((k, p)),
        topics=(
            ctrl_channel.CMD_HANDOFF_EXPORTS,
            ctrl_channel.CMD_HANDOFF_AND_C4A_SWAPS,
            ctrl_channel.CMD_STORE_LOADS,
        ),
    )
    try:
        time.sleep(0.1)
        pub.publish(ctrl_channel.CMD_STORE_LOADS, ["big_store_load"])
        pub.publish(ctrl_channel.CMD_HANDOFF_EXPORTS, _PoisonPayload())
        pub.publish(ctrl_channel.CMD_PEER_FETCH_INSTALLS, (7, {1: [[10]]}, {}, {}, ()))
        deadline = time.monotonic() + 3.0
        while len(nixl_received) < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert nixl_received == [
            (ctrl_channel.CMD_PEER_FETCH_INSTALLS, (7, {1: [[10]]}, {}, {}, ()))
        ]
        assert len(mc_received) == 1
        assert mc_received[0] == (ctrl_channel.CMD_STORE_LOADS, ["big_store_load"])
    finally:
        sub_nixl.close()
        sub_mc.close()
        pub.close()


def _raise_on_unpickle():
    raise RuntimeError("Should not have been unpickled by NIXL subscriber!")
