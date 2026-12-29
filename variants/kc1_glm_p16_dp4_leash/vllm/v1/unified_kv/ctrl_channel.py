# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Out-of-band producer channels: worker -> engine core, and engine core -> worker.

A worker's warm releases, store-export completions, and store-load completions
otherwise leave with its next step output, and the engine reads a step only
once every pipeline stage returned it, so each report waits one to three steps.
Likewise, handoff store exports and async store loads dispatched via step
metadata or queued ``collective_rpc`` wait behind in-flight ``execute_model``
calls in the worker's FIFO command queue.

With ``UNIFIED_KV_CTRL_CHANNEL=1`` (worker -> engine core, ZMQ PUSH/PULL on
``UNIFIED_KV_CTRL_PORT``) and ``UNIFIED_KV_CMD_PORT`` (engine core -> worker,
ZMQ PUB/SUB on ``UNIFIED_KV_CMD_PORT``):
- Producer workers push warm releases, export completions, and store-load
  completions to the engine core immediately; the scheduler drains the socket
  at the top of every ``schedule()`` and ``update_from_output()``.
- The engine core broadcasts handoff store exports and async store loads out of
  band to a lightweight subscriber thread in every producer worker, which feeds
  the worker's existing ``KVCacheStoreSendingThread`` / ``KVCacheStoreRecvingThread``
  without waiting for in-flight GPU steps.
"""

import dataclasses
import os
import pickle
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import msgspec
import zmq

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.unified_kv.warm_metadata import UnifiedKVWarmRelease

logger = init_logger(__name__)

ENABLED = os.environ.get("UNIFIED_KV_CTRL_CHANNEL", "0") == "1"

WARM_RELEASE = "warm_release"
EXPORT_DONE = "export_done"
LOAD_DONE = "load_done"
C4A_SWAP_DONE = "c4a_swap_done"
PEER_FETCH_INSTALL_ACK = "peer_fetch_install_ack"

CMD_HANDOFF_EXPORTS = "handoff_exports"
CMD_STORE_LOADS = "store_loads"
CMD_HANDOFF_AND_C4A_SWAPS = "handoff_and_c4a_swaps"
CMD_NIXL_IMPORT_READS = "nixl_import_reads"
CMD_PEER_FETCH_INSTALLS = "peer_fetch_installs"


def channel_address(vllm_config: Any) -> str:
    port = int(os.environ.get("UNIFIED_KV_CTRL_PORT", "0"))
    if port <= 0:
        raise ValueError("UNIFIED_KV_CTRL_CHANNEL=1 requires UNIFIED_KV_CTRL_PORT.")
    return f"tcp://{vllm_config.parallel_config.master_addr}:{port}"


def cmd_channel_enabled() -> bool:
    return ENABLED and int(os.environ.get("UNIFIED_KV_CMD_PORT", "0") or 0) > 0


def cmd_channel_address(vllm_config: Any) -> str:
    port = int(os.environ.get("UNIFIED_KV_CMD_PORT", "0"))
    if port <= 0:
        raise ValueError("Out-of-band command channel requires UNIFIED_KV_CMD_PORT.")
    return f"tcp://{vllm_config.parallel_config.master_addr}:{port}"


class _Sender:
    def __init__(self, address: str) -> None:
        self._socket = zmq.Context.instance().socket(zmq.PUSH)
        self._socket.setsockopt(zmq.LINGER, 5000)
        self._socket.setsockopt(zmq.SNDHWM, 65536)
        self._socket.connect(address)
        self._encoder = msgspec.msgpack.Encoder()
        # The model thread, store send thread, and store recv threads report.
        self._lock = threading.Lock()
        self._address = address

    def send(self, message: dict[str, Any]) -> None:
        data = self._encoder.encode(message)
        with self._lock:
            try:
                self._socket.send(data, zmq.NOBLOCK)
            except zmq.Again as exc:
                # A dropped release would leave its blocks out of the pool.
                raise RuntimeError(
                    f"Unified KV control channel to {self._address} is full or "
                    "gone; the engine core stopped draining it."
                ) from exc


_sender: _Sender | None = None
_sender_lock = threading.Lock()


def init_sender(vllm_config: Any) -> None:
    """Connect this worker process to the engine core (idempotent)."""
    global _sender
    with _sender_lock:
        if _sender is None:
            _sender = _Sender(channel_address(vllm_config))
            logger.info("Unified KV control channel: worker -> %s", _sender._address)


def _send(message: dict[str, Any]) -> None:
    if _sender is None:
        raise RuntimeError("Unified KV control channel used before init_sender().")
    _sender.send(message)


def send_warm_release(
    release: "UnifiedKVWarmRelease", *, rank: int, world: int
) -> None:
    _send(
        {
            "kind": WARM_RELEASE,
            "rank": rank,
            "world": world,
            "release": {
                "request_id": release.request_id,
                "prefill_request_id": release.prefill_request_id,
                "request_generation": release.request_generation,
                "handoff_epoch": release.handoff_epoch,
                "consumer_engine_id": release.consumer_engine_id,
                "consumer_tp_rank": release.consumer_tp_rank,
                "expected_tp_size": release.expected_tp_size,
                "pages_by_group": release.pages_by_group,
                "decode_owned_pages_by_group": release.decode_owned_pages_by_group,
                "expected_world_size": release.expected_world_size,
            },
        }
    )


def decode_warm_release(fields: dict[str, Any]) -> "UnifiedKVWarmRelease":
    from vllm.v1.unified_kv.warm_metadata import UnifiedKVWarmRelease

    def pages(by_group: dict[Any, Any] | None) -> dict[int, tuple[int, ...]] | None:
        if by_group is None:
            return None
        return {
            int(group): page_ids if isinstance(page_ids, tuple) else tuple(page_ids)
            for group, page_ids in by_group.items()
        }

    p_by_g = pages(fields["pages_by_group"])
    d_by_g = pages(fields.get("decode_owned_pages_by_group"))
    return UnifiedKVWarmRelease.from_validated(
        request_id=fields["request_id"],
        prefill_request_id=fields["prefill_request_id"],
        request_generation=fields["request_generation"],
        handoff_epoch=fields["handoff_epoch"],
        consumer_engine_id=fields["consumer_engine_id"],
        consumer_tp_rank=fields["consumer_tp_rank"],
        expected_tp_size=fields["expected_tp_size"],
        pages_by_group=p_by_g or {},
        decode_owned_pages_by_group=d_by_g,
        expected_world_size=fields.get("expected_world_size", 0),
    )


def send_export_done(export_id: str, *, failed: bool) -> None:
    _send({"kind": EXPORT_DONE, "export_id": export_id, "failed": failed})


def send_load_done(
    req_id: str,
    *,
    rank: int,
    world: int,
    invalid_block_ids: tuple[int, ...] = (),
) -> None:
    _send(
        {
            "kind": LOAD_DONE,
            "req_id": req_id,
            "rank": rank,
            "world": world,
            "invalid_block_ids": list(invalid_block_ids),
        }
    )


def send_c4a_swap_done(
    batch_id: int,
    *,
    rank: int,
    world: int,
) -> None:
    _send(
        {
            "kind": C4A_SWAP_DONE,
            "batch_id": int(batch_id),
            "rank": int(rank),
            "world": int(world),
        }
    )


def send_peer_fetch_install_ack(
    batch_id: int,
    *,
    rank: int,
    world: int,
) -> None:
    _send(
        {
            "kind": PEER_FETCH_INSTALL_ACK,
            "batch_id": int(batch_id),
            "rank": int(rank),
            "world": int(world),
        }
    )


def to_worker_metadata(message: dict[str, Any]) -> Any:
    """The connector worker metadata one worker's report stands for."""
    if message["kind"] == WARM_RELEASE:
        from vllm.v1.unified_kv.warm_metadata import UnifiedKVWarmPageWorkerMetadata

        rank = int(message["rank"])
        return UnifiedKVWarmPageWorkerMetadata(
            candidates={},
            releases=(decode_warm_release(message["release"]),),
            worker_ranks=(rank,),
            expected_workers=int(message["world"]),
            release_ranks=((rank,),),
        )
    if message["kind"] == EXPORT_DONE:
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (
            MooncakeStoreWorkerMetadata,
        )

        export_id = message["export_id"]
        return MooncakeStoreWorkerMetadata(
            {export_id: 1}, (export_id,) if message["failed"] else ()
        )
    raise ValueError(f"Unknown Unified KV control message {message['kind']!r}.")


class ControlReceiver:
    """Engine-core end: bound once, drained by the scheduler."""

    def __init__(self, address: str) -> None:
        self._socket = zmq.Context.instance().socket(zmq.PULL)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.RCVHWM, 65536)
        self._socket.bind(address)
        self._decoder = msgspec.msgpack.Decoder()
        logger.info("Unified KV control channel: engine core <- %s", address)

    def drain(self) -> list[dict[str, Any]]:
        messages = []
        while True:
            try:
                data = self._socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                return messages
            messages.append(self._decoder.decode(data))

    def close(self) -> None:
        self._socket.close()


class CommandPublisher:
    """Engine-core end: broadcasts out-of-band store commands to all workers."""

    def __init__(self, address: str) -> None:
        self._socket = zmq.Context.instance().socket(zmq.PUB)
        self._socket.setsockopt(zmq.LINGER, 1000)
        self._socket.setsockopt(zmq.SNDHWM, 65536)
        self._socket.bind(address)
        self._lock = threading.Lock()
        self._address = address
        logger.info("Unified KV command channel: engine core -> %s", address)

    def publish(self, kind: str, payload: Any) -> None:
        topic = kind.encode("utf-8")
        data = pickle.dumps((kind, payload), protocol=pickle.HIGHEST_PROTOCOL)
        with self._lock:
            self._socket.send_multipart((topic, data))

    def close(self) -> None:
        self._socket.close()


class CommandSubscriber:
    """Worker end: receives out-of-band store commands on a daemon thread."""

    def __init__(
        self,
        address: str,
        handler: Callable[[str, Any], None],
        topics: tuple[str, ...] = (),
    ) -> None:
        self._socket = zmq.Context.instance().socket(zmq.SUB)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.RCVHWM, 65536)
        if topics:
            for t in topics:
                self._socket.setsockopt(zmq.SUBSCRIBE, t.encode("utf-8"))
        else:
            self._socket.setsockopt(zmq.SUBSCRIBE, b"")
        self._socket.connect(address)
        self._handler = handler
        self._closed = False
        self._address = address
        self._poller = zmq.Poller()
        self._poller.register(self._socket, zmq.POLLIN)
        self._thread = threading.Thread(
            target=self._loop,
            name="UKVCommandSubscriber",
            daemon=True,
        )
        self._thread.start()
        logger.info("Unified KV command channel: worker <- %s", address)

    def _loop(self) -> None:
        while not self._closed:
            try:
                events = dict(self._poller.poll(200))
            except zmq.ZMQError:
                if self._closed:
                    break
                continue
            if self._socket not in events:
                continue
            while not self._closed:
                try:
                    frames = self._socket.recv_multipart(zmq.NOBLOCK)
                except zmq.Again:
                    break
                except zmq.ZMQError:
                    return
                if not frames:
                    continue
                data = frames[-1]
                try:
                    kind, payload = pickle.loads(data)
                    self._handler(kind, payload)
                except Exception:
                    logger.exception(
                        "Failed handling out-of-band command from %s",
                        self._address,
                    )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._thread.join(timeout=2.0)
        self._socket.close()
