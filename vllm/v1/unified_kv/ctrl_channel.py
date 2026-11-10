# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Out-of-band producer reports, worker -> engine core.

A worker's warm releases and store-export completions otherwise leave with
its next step output, and the engine reads a step only once every pipeline
stage returned it, so each report waits one to two steps. With
``UNIFIED_KV_CTRL_CHANNEL=1`` a producer worker pushes a report the moment it
has it, over one ZMQ socket to the engine core
(``tcp://<master_addr>:<UNIFIED_KV_CTRL_PORT>``), and the scheduler drains the
socket at the top of every ``schedule()`` and ``update_from_output()``. A
report goes over exactly one of the two paths.
"""

import dataclasses
import os
import threading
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


def channel_address(vllm_config: Any) -> str:
    port = int(os.environ.get("UNIFIED_KV_CTRL_PORT", "0"))
    if port <= 0:
        raise ValueError("UNIFIED_KV_CTRL_CHANNEL=1 requires UNIFIED_KV_CTRL_PORT.")
    return f"tcp://{vllm_config.parallel_config.master_addr}:{port}"


class _Sender:
    def __init__(self, address: str) -> None:
        self._socket = zmq.Context.instance().socket(zmq.PUSH)
        self._socket.setsockopt(zmq.LINGER, 5000)
        self._socket.connect(address)
        self._encoder = msgspec.msgpack.Encoder()
        # The model thread and the store send thread both report.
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
            "release": dataclasses.asdict(release),
        }
    )


def decode_warm_release(fields: dict[str, Any]) -> "UnifiedKVWarmRelease":
    from vllm.v1.unified_kv.warm_metadata import UnifiedKVWarmRelease

    def pages(by_group: dict[Any, Any] | None) -> dict[int, tuple[int, ...]] | None:
        if by_group is None:
            return None
        return {int(group): tuple(page_ids) for group, page_ids in by_group.items()}

    return UnifiedKVWarmRelease(
        **{
            **fields,
            "pages_by_group": pages(fields["pages_by_group"]),
            "decode_owned_pages_by_group": pages(
                fields.get("decode_owned_pages_by_group")
            ),
        }
    )


def send_export_done(export_id: str, *, failed: bool) -> None:
    _send({"kind": EXPORT_DONE, "export_id": export_id, "failed": failed})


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
