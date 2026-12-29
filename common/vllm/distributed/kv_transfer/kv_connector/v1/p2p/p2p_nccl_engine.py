# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import logging
import os
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import msgpack
import torch
import zmq

from vllm.config.kv_transfer import KVTransferConfig
from vllm.distributed.device_communicators.pynccl_wrapper import (
    NCCLLibrary,
    buffer_type,
    cudaStream_t,
    ncclComm_t,
    ncclDataTypeEnum,
)
from vllm.distributed.kv_transfer.kv_connector.v1.p2p.tensor_memory_pool import (  # noqa: E501
    TensorMemoryPool,
)
from vllm.utils.network_utils import get_ip
from vllm.utils.torch_utils import current_stream

logger = logging.getLogger(__name__)

DEFAULT_MEM_POOL_SIZE_GB = 32
LSERVE_UNIFIED_KV_DECODE_DONE_KEY = "__lserve_unified_kv_decode_done__"


def _lserve_unified_kv_debug_enabled() -> bool:
    """Return whether Unified KV control-plane debug logging is enabled."""
    value = os.environ.get("LSERVE_UNIFIED_KV_DEBUG", "")
    return value.lower() in {"1", "true", "yes", "on"}


def _lserve_hang_diag_enabled() -> bool:
    """Return whether to emit blocking-point diagnostics."""
    value = os.environ.get("LSERVE_HANG_DIAG", "")
    return value.lower() in {"1", "true", "yes", "on"}


def _is_lserve_decode_done_tensor_id(tensor_id: str) -> bool:
    """Return whether this host tensor is a Unified-KV decode-done signal."""
    return LSERVE_UNIFIED_KV_DECODE_DONE_KEY in tensor_id


@contextmanager
def set_p2p_nccl_context(num_channels: str):
    original_values: dict[str, Any] = {}
    env_vars = [
        "NCCL_MAX_NCHANNELS",
        "NCCL_MIN_NCHANNELS",
        "NCCL_CUMEM_ENABLE",
        "NCCL_BUFFSIZE",
        "NCCL_PROTO",  # LL,LL128,SIMPLE
        "NCCL_ALGO",  # RING,TREE
    ]

    for var in env_vars:
        original_values[var] = os.environ.get(var)

    logger.info("set_p2p_nccl_context, original_values: %s", original_values)

    try:
        os.environ["NCCL_MAX_NCHANNELS"] = num_channels
        os.environ["NCCL_MIN_NCHANNELS"] = num_channels
        os.environ["NCCL_CUMEM_ENABLE"] = "1"
        yield
    finally:
        for var in env_vars:
            if original_values[var] is not None:
                os.environ[var] = original_values[var]
            else:
                os.environ.pop(var, None)


@dataclass
class SendQueueItem:
    tensor_id: str
    remote_address: str
    tensor: torch.Tensor
    ready_event: torch.cuda.Event | None = None
    sequence_id: int = 0


class P2pNcclEngine:
    def __init__(
        self,
        local_rank: int,
        config: KVTransferConfig,
        hostname: str = "",
        port_offset: int = 0,
        library_path: str | None = None,
    ) -> None:
        self.config = config
        self.rank = port_offset
        self.local_rank = local_rank
        self.device = torch.device(f"cuda:{self.local_rank}")
        self.nccl = NCCLLibrary(library_path)

        if not hostname:
            hostname = get_ip()
        port = int(self.config.kv_port) + port_offset
        if port == 0:
            raise ValueError("Port cannot be 0")
        self._hostname = hostname
        self._port = port

        # Each card corresponds to a ZMQ address.
        self.zmq_address = f"{self._hostname}:{self._port}"

        # If `proxy_ip` or `proxy_port` is `""`,
        # then the ping thread will not be enabled.
        proxy_ip = self.config.get_from_extra_config("proxy_ip", "")
        proxy_port = self.config.get_from_extra_config("proxy_port", "")
        if proxy_ip == "" or proxy_port == "":
            self.proxy_address = ""
            self.http_address = ""
        else:
            self.proxy_address = proxy_ip + ":" + proxy_port
            # the `http_port` must be consistent with the port of OpenAI.
            http_port = self.config.get_from_extra_config("http_port", None)
            if http_port is None:
                example_cfg = {
                    "kv_connector": "P2pNcclConnector",
                    "kv_connector_extra_config": {"http_port": 8000},
                }
                example = (
                    f"--port=8000 --kv-transfer-config='{json.dumps(example_cfg)}'"
                )
                raise ValueError(
                    "kv_connector_extra_config.http_port is required. "
                    f"Example: {example}"
                )
            self.http_address = f"{self._hostname}:{http_port}"

        self.context = zmq.Context()
        self.router_socket = self.context.socket(zmq.ROUTER)
        self.router_socket.bind(f"tcp://{self.zmq_address}")

        self.poller = zmq.Poller()
        self.poller.register(self.router_socket, zmq.POLLIN)

        self.send_store_cv = threading.Condition()
        self.send_queue_cv = threading.Condition()
        self.recv_store_cv = threading.Condition()
        # ZMQ DEALER sockets are not thread-safe. Each remote address owns one
        # socket and one NCCL communicator, so serialize outgoing PUTs per peer
        # while still allowing independent peers to make progress in parallel.
        self._outgoing_put_locks_guard = threading.Lock()
        self._outgoing_put_locks: dict[str, threading.RLock] = {}

        self.send_stream = torch.cuda.Stream()
        self.recv_stream = torch.cuda.Stream()

        mem_pool_size_gb = float(
            self.config.get_from_extra_config(
                "mem_pool_size_gb", DEFAULT_MEM_POOL_SIZE_GB
            )
        )
        self.pool = TensorMemoryPool(
            max_block_size=int(mem_pool_size_gb * 1024**3)
        )  # GB

        # The sending type includes tree mutually exclusive options:
        # PUT, GET, PUT_ASYNC.
        self.send_type = self.config.get_from_extra_config("send_type", "PUT_ASYNC")
        if self.send_type == "GET":
            # tensor_id: torch.Tensor
            self.send_store: dict[str, torch.Tensor] = {}
        else:
            # PUT or PUT_ASYNC
            # tensor_id: torch.Tensor
            self.send_queue: deque[SendQueueItem] = deque()
            self.inflight_sends = 0
            self.current_send_tensor_id: str | None = None
            self.current_send_stage: str | None = None
            self._send_queue_next_seq = 0
            if self.send_type == "PUT_ASYNC":
                self._send_thread = threading.Thread(
                    target=self.send_async, daemon=True
                )
                self._send_thread.start()

        # tensor_id: torch.Tensor/(addr, dtype, shape)
        self.recv_store: dict[str, Any] = {}
        self.recv_request_id_to_tensor_ids: dict[str, set[str]] = {}
        self.send_request_id_to_tensor_ids: dict[str, set[str]] = {}
        self.socks: dict[str, Any] = {}  # remote_address: client socket
        self.comms: dict[str, Any] = {}  # remote_address: (ncclComm_t, rank)

        self.buffer_size = 0
        self.buffer_size_threshold = float(self.config.kv_buffer_size)

        self.nccl_num_channels = self.config.get_from_extra_config(
            "nccl_num_channels", "8"
        )

        self._listener_thread = threading.Thread(
            target=self.listen_for_requests, daemon=True
        )
        self._listener_thread.start()

        self._ping_thread = None
        if port_offset == 0 and self.proxy_address != "":
            self._ping_thread = threading.Thread(target=self.ping, daemon=True)
            self._ping_thread.start()

        logger.info(
            "💯P2pNcclEngine init, rank:%d, local_rank:%d, http_address:%s, "
            "zmq_address:%s, proxy_address:%s, send_type:%s, buffer_size_"
            "threshold:%.2f, nccl_num_channels:%s",
            self.rank,
            self.local_rank,
            self.http_address,
            self.zmq_address,
            self.proxy_address,
            self.send_type,
            self.buffer_size_threshold,
            self.nccl_num_channels,
        )

    def create_connect(self, remote_address: str | None = None):
        """Create or return the ZMQ/NCCL connection for one remote peer."""
        assert remote_address is not None
        with self._get_outgoing_put_lock(remote_address):
            return self._create_connect_locked(remote_address)

    def _get_outgoing_put_lock(self, remote_address: str) -> threading.RLock:
        """Return the per-peer lock that protects a PUT socket/communicator."""
        with self._outgoing_put_locks_guard:
            lock = self._outgoing_put_locks.get(remote_address)
            if lock is None:
                lock = threading.RLock()
                self._outgoing_put_locks[remote_address] = lock
            return lock

    def _create_connect_locked(self, remote_address: str):
        """Create or return a peer connection while the PUT lock is held."""
        if remote_address not in self.socks:
            sock = self.context.socket(zmq.DEALER)
            sock.setsockopt_string(zmq.IDENTITY, self.zmq_address)
            sock.connect(f"tcp://{remote_address}")
            self.socks[remote_address] = sock
            if remote_address in self.comms:
                logger.info(
                    "👋comm exists, remote_address:%s, comms:%s",
                    remote_address,
                    self.comms,
                )
                return sock, self.comms[remote_address]

            unique_id = self.nccl.ncclGetUniqueId()
            data = {"cmd": "NEW", "unique_id": bytes(unique_id.internal)}
            sock.send(msgpack.dumps(data))

            with torch.accelerator.device_index(self.device.index):
                rank = 0
                with set_p2p_nccl_context(self.nccl_num_channels):
                    comm: ncclComm_t = self.nccl.ncclCommInitRank(2, unique_id, rank)
                self.comms[remote_address] = (comm, rank)
                logger.info(
                    "🤝ncclCommInitRank Success, %s👉%s, MyRank:%s",
                    self.zmq_address,
                    remote_address,
                    rank,
                )

        return self.socks[remote_address], self.comms[remote_address]

    def send_tensor(
        self,
        tensor_id: str,
        tensor: torch.Tensor,
        remote_address: str | None = None,
        ready_event: torch.cuda.Event | None = None,
    ) -> bool:
        if remote_address is None:
            with self.recv_store_cv:
                self.recv_store[tensor_id] = tensor
                self.recv_store_cv.notify()
            return True

        if ready_event is None and tensor.is_cuda:
            ready_event = torch.cuda.Event()
            ready_event.record(torch.cuda.current_stream(tensor.device))

        item = SendQueueItem(
            tensor_id=tensor_id,
            remote_address=remote_address,
            tensor=tensor,
            ready_event=ready_event,
        )

        if self.send_type == "PUT":
            return self.send_sync(item)

        if self.send_type == "PUT_ASYNC":
            with self.send_queue_cv:
                self._send_queue_next_seq += 1
                item.sequence_id = self._send_queue_next_seq
                self.send_queue.append(item)
                if _lserve_hang_diag_enabled():
                    logger.warning(
                        "[LSERVE_HANG_DIAG] P2P enqueue seq=%d tensor_id=%s "
                        "remote=%s queue_len=%d inflight=%d shape=%s "
                        "dtype=%s ready_event=%s",
                        item.sequence_id,
                        tensor_id,
                        remote_address,
                        len(self.send_queue),
                        self.inflight_sends,
                        tuple(tensor.shape),
                        tensor.dtype,
                        ready_event is not None,
                    )
                self.send_queue_cv.notify()
            return True

        # GET
        with self.send_store_cv:
            tensor_size = tensor.element_size() * tensor.numel()
            if tensor_size > self.buffer_size_threshold:
                logger.warning(
                    "❗[GET]tensor_id:%s, tensor_size:%d, is greater than"
                    "buffer size threshold :%d, skip send to %s, rank:%d",
                    tensor_id,
                    tensor_size,
                    self.buffer_size_threshold,
                    remote_address,
                    self.rank,
                )
                return False
            while self.buffer_size + tensor_size > self.buffer_size_threshold:
                assert len(self.send_store) > 0
                oldest_tensor_id = next(iter(self.send_store))
                oldest_tensor = self.send_store.pop(oldest_tensor_id)
                oldest_tensor_size = (
                    oldest_tensor.element_size() * oldest_tensor.numel()
                )
                self.buffer_size -= oldest_tensor_size
                logger.debug(
                    "⛔[GET]Send to %s, tensor_id:%s, tensor_size:%d,"
                    " buffer_size:%d, oldest_tensor_size:%d, rank:%d",
                    remote_address,
                    tensor_id,
                    tensor_size,
                    self.buffer_size,
                    oldest_tensor_size,
                    self.rank,
                )

            self.send_store[tensor_id] = tensor
            self.buffer_size += tensor_size
            logger.debug(
                "🔵[GET]Send to %s, tensor_id:%s, tensor_size:%d, "
                "shape:%s, rank:%d, buffer_size:%d(%.2f%%)",
                remote_address,
                tensor_id,
                tensor_size,
                tensor.shape,
                self.rank,
                self.buffer_size,
                self.buffer_size / self.buffer_size_threshold * 100,
            )
        return True

    def send_host_tensor(
        self,
        tensor_id: str,
        tensor: torch.Tensor,
        remote_address: str,
    ) -> bool:
        """Send a small tensor through the ZMQ control plane only.

        This is intended for tiny request/control tensors. It avoids launching
        a NCCL send/recv pair for metadata messages that would otherwise block
        the caller while the remote service is waiting for the same metadata.
        """
        host_tensor = tensor.detach().to(device="cpu").contiguous()
        data = {
            "cmd": "PUT_HOST",
            "tensor_id": tensor_id,
            "shape": tuple(host_tensor.shape),
            "dtype": str(host_tensor.dtype).replace("torch.", ""),
            "values": host_tensor.reshape(-1).tolist(),
        }
        sock = self.context.socket(zmq.DEALER)
        host_identity = f"{self.zmq_address}#host#{threading.get_ident()}"
        sock.setsockopt_string(zmq.IDENTITY, host_identity)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 10_000)
        try:
            sock.connect(f"tcp://{remote_address}")
            if (
                _lserve_unified_kv_debug_enabled()
                and _is_lserve_decode_done_tensor_id(tensor_id)
            ):
                logger.warning(
                    "[LSERVE_UNIFIED_KV_DEBUG] P2P PUT_HOST send "
                    "decode_done tensor_id=%s local=%s remote=%s shape=%s dtype=%s",
                    tensor_id,
                    self.zmq_address,
                    remote_address,
                    tuple(host_tensor.shape),
                    host_tensor.dtype,
                )
            sock.send(msgpack.dumps(data))
            response = sock.recv()
            if response != b"0":
                logger.error(
                    "🔴Send Host Tensor failed, %s 👉 %s, data:%s, response:%s",
                    host_identity,
                    remote_address,
                    {k: v for k, v in data.items() if k != "values"},
                    response.decode(),
                )
                return False
            if (
                _lserve_unified_kv_debug_enabled()
                and _is_lserve_decode_done_tensor_id(tensor_id)
            ):
                logger.warning(
                    "[LSERVE_UNIFIED_KV_DEBUG] P2P PUT_HOST ack "
                    "decode_done tensor_id=%s local=%s remote=%s",
                    tensor_id,
                    self.zmq_address,
                    remote_address,
                )
            return True
        except zmq.Again:
            logger.error(
                "🔴Send Host Tensor timeout, %s 👉 %s, data:%s",
                host_identity,
                remote_address,
                {k: v for k, v in data.items() if k != "values"},
            )
            return False
        finally:
            sock.close()

    def send_tensor_sync_now(
        self,
        tensor_id: str,
        tensor: torch.Tensor,
        remote_address: str,
        ready_event: torch.cuda.Event | None = None,
    ) -> bool:
        """Send one tensor synchronously after existing async sends complete."""
        if self.send_type == "PUT_ASYNC":
            self.wait_for_sent()
        if ready_event is None and tensor.is_cuda:
            ready_event = torch.cuda.Event()
            ready_event.record(torch.cuda.current_stream(tensor.device))
        item = SendQueueItem(
            tensor_id=tensor_id,
            remote_address=remote_address,
            tensor=tensor,
            ready_event=ready_event,
        )
        return self.send_sync(item)

    def recv_tensor(
        self,
        tensor_id: str,
        remote_address: str | None = None,
        timeout_s: float | None = None,
    ) -> torch.Tensor | None:
        """Receive one tensor, optionally timing out local PUT waits."""
        if self.send_type == "PUT" or self.send_type == "PUT_ASYNC":
            start_time = time.time()
            logger.debug(
                "P2P recv wait start tensor_id=%s remote_address=%s rank=%d",
                tensor_id,
                remote_address,
                self.rank,
            )
            with self.recv_store_cv:
                while tensor_id not in self.recv_store:
                    if timeout_s is None:
                        self.recv_store_cv.wait()
                        continue
                    remaining = timeout_s - (time.time() - start_time)
                    if remaining <= 0:
                        logger.error(
                            "P2P recv wait timeout tensor_id=%s "
                            "remote_address=%s rank=%d elapsed=%.3fs",
                            tensor_id,
                            remote_address,
                            self.rank,
                            time.time() - start_time,
                        )
                        return None
                    self.recv_store_cv.wait(timeout=remaining)
                tensor = self.recv_store.pop(tensor_id)

            if tensor is not None:
                if isinstance(tensor, tuple):
                    addr, dtype, shape = tensor
                    try:
                        tensor = self.pool.load_tensor(addr, dtype, shape, self.device)
                    finally:
                        self.pool.free(addr)
                else:
                    self.buffer_size -= tensor.element_size() * tensor.numel()
                logger.debug(
                    "P2P recv wait done tensor_id=%s remote_address=%s rank=%d "
                    "elapsed=%.3fs shape=%s",
                    tensor_id,
                    remote_address,
                    self.rank,
                    time.time() - start_time,
                    tuple(tensor.shape),
                )
            else:
                duration = time.time() - start_time
                logger.warning(
                    "🔴[PUT]Recv From %s, tensor_id:%s, duration:%.3fms, rank:%d",
                    remote_address,
                    tensor_id,
                    duration * 1000,
                    self.rank,
                )
            return tensor

        # GET
        if remote_address is None:
            return None

        if remote_address not in self.socks:
            self.create_connect(remote_address)

        sock = self.socks[remote_address]
        comm, rank = self.comms[remote_address]

        data = {"cmd": "GET", "tensor_id": tensor_id}
        sock.send(msgpack.dumps(data))

        message = sock.recv()
        data = msgpack.loads(message)
        if data["ret"] != 0:
            logger.warning(
                "🔴[GET]Recv From %s, tensor_id: %s, ret: %d",
                remote_address,
                tensor_id,
                data["ret"],
            )
            return None

        with torch.cuda.stream(self.recv_stream):
            tensor = torch.empty(
                data["shape"], dtype=getattr(torch, data["dtype"]), device=self.device
            )

        self.recv(comm, tensor, rank ^ 1, self.recv_stream)

        return tensor

    def pop_recv_tensor(self, tensor_id: str) -> torch.Tensor | None:
        """Pop one locally received PUT tensor without blocking.

        This is used by request-service loops that do not know whether a
        tensor has arrived yet and therefore should not call the blocking
        ``recv_tensor`` path with a short timeout.
        """
        with self.recv_store_cv:
            tensor = self.recv_store.pop(tensor_id, None)
            store_size = len(self.recv_store)
        if tensor is None:
            return None
        if (
            _lserve_unified_kv_debug_enabled()
            and _is_lserve_decode_done_tensor_id(tensor_id)
        ):
            logger.warning(
                "[LSERVE_UNIFIED_KV_DEBUG] P2P pop_recv_tensor hit "
                "decode_done tensor_id=%s local=%s store_size_after=%d",
                tensor_id,
                self.zmq_address,
                store_size,
            )

        if isinstance(tensor, tuple):
            addr, dtype, shape = tensor
            loaded = self.pool.load_tensor(addr, dtype, shape, self.device)
            self.pool.free(addr)
            return loaded

        self.buffer_size -= tensor.element_size() * tensor.numel()
        return tensor

    def listen_for_requests(self):
        while True:
            socks = dict(self.poller.poll())
            if self.router_socket not in socks:
                continue

            remote_address, message = self.router_socket.recv_multipart()
            data = msgpack.loads(message)
            if data["cmd"] == "NEW":
                unique_id = self.nccl.unique_id_from_bytes(bytes(data["unique_id"]))
                with torch.accelerator.device_index(self.device.index):
                    rank = 1
                    with set_p2p_nccl_context(self.nccl_num_channels):
                        comm: ncclComm_t = self.nccl.ncclCommInitRank(
                            2, unique_id, rank
                        )
                    self.comms[remote_address.decode()] = (comm, rank)
                    logger.info(
                        "🤝ncclCommInitRank Success, %s👈%s, MyRank:%s",
                        self.zmq_address,
                        remote_address.decode(),
                        rank,
                    )
            elif data["cmd"] == "PUT":
                tensor_id = data["tensor_id"]
                try:
                    if _lserve_hang_diag_enabled():
                        logger.warning(
                            "[LSERVE_HANG_DIAG] P2P listener PUT recv "
                            "tensor_id=%s remote=%s shape=%s dtype=%s",
                            tensor_id,
                            remote_address.decode(),
                            data["shape"],
                            data["dtype"],
                        )
                    with torch.cuda.stream(self.recv_stream):
                        tensor = torch.empty(
                            data["shape"],
                            dtype=getattr(torch, data["dtype"]),
                            device=self.device,
                        )
                    self.router_socket.send_multipart([remote_address, b"0"])
                    if _lserve_hang_diag_enabled():
                        logger.warning(
                            "[LSERVE_HANG_DIAG] P2P listener PUT ack sent "
                            "tensor_id=%s remote=%s",
                            tensor_id,
                            remote_address.decode(),
                        )
                    comm, rank = self.comms[remote_address.decode()]
                    self.recv(comm, tensor, rank ^ 1, self.recv_stream)
                    if _lserve_hang_diag_enabled():
                        logger.warning(
                            "[LSERVE_HANG_DIAG] P2P listener PUT recv done "
                            "tensor_id=%s remote=%s",
                            tensor_id,
                            remote_address.decode(),
                        )
                    tensor_size = tensor.element_size() * tensor.numel()
                    if self.buffer_size + tensor_size > self.buffer_size_threshold:
                        # Store Tensor in memory pool
                        addr = self.pool.store_tensor(tensor)
                        tensor = (addr, tensor.dtype, tensor.shape)
                        logger.warning(
                            "🔴[PUT]Recv Tensor, Out Of Threshold, "
                            "%s👈%s, data:%s, addr:%d",
                            self.zmq_address,
                            remote_address.decode(),
                            data,
                            addr,
                        )
                    else:
                        self.buffer_size += tensor_size

                except torch.cuda.OutOfMemoryError:
                    self.router_socket.send_multipart([remote_address, b"1"])
                    tensor = None
                    logger.warning(
                        "🔴[PUT]Recv Tensor, Out Of Memory, %s👈%s, data:%s",
                        self.zmq_address,
                        remote_address.decode(),
                        data,
                    )

                with self.recv_store_cv:
                    self.recv_store[tensor_id] = tensor
                    self.have_received_tensor_id(tensor_id)
                    self.recv_store_cv.notify()

            elif data["cmd"] == "PUT_HOST":
                tensor_id = data["tensor_id"]
                try:
                    dtype = getattr(torch, data["dtype"])
                    tensor = torch.tensor(data["values"], dtype=dtype).reshape(
                        data["shape"]
                    )
                    with self.recv_store_cv:
                        existed = tensor_id in self.recv_store
                        self.buffer_size += tensor.element_size() * tensor.numel()
                        self.recv_store[tensor_id] = tensor
                        self.have_received_tensor_id(tensor_id)
                        request_id = tensor_id.split("#")[0]
                        tracked_count = len(
                            self.recv_request_id_to_tensor_ids.get(request_id, ())
                        )
                        store_size = len(self.recv_store)
                        self.recv_store_cv.notify()
                    if (
                        _lserve_unified_kv_debug_enabled()
                        and _is_lserve_decode_done_tensor_id(tensor_id)
                    ):
                        logger.warning(
                            "[LSERVE_UNIFIED_KV_DEBUG] P2P PUT_HOST recv_store "
                            "decode_done tensor_id=%s local=%s remote=%s "
                            "existed=%s store_size=%d tracked_for_request=%d",
                            tensor_id,
                            self.zmq_address,
                            remote_address.decode(),
                            existed,
                            store_size,
                            tracked_count,
                        )
                    self.router_socket.send_multipart([remote_address, b"0"])
                except Exception:
                    logger.exception(
                        "🔴[PUT_HOST]Recv Host Tensor failed, %s👈%s, data:%s",
                        self.zmq_address,
                        remote_address.decode(),
                        {k: v for k, v in data.items() if k != "values"},
                    )
                    self.router_socket.send_multipart([remote_address, b"1"])

            elif data["cmd"] == "GET":
                tensor_id = data["tensor_id"]
                with self.send_store_cv:
                    tensor = self.send_store.pop(tensor_id, None)
                    if tensor is not None:
                        data = {
                            "ret": 0,
                            "shape": tensor.shape,
                            "dtype": str(tensor.dtype).replace("torch.", ""),
                        }
                        # LRU
                        self.send_store[tensor_id] = tensor
                        self.have_sent_tensor_id(tensor_id)
                    else:
                        data = {"ret": 1}

                self.router_socket.send_multipart([remote_address, msgpack.dumps(data)])

                if data["ret"] == 0:
                    comm, rank = self.comms[remote_address.decode()]
                    self.send(comm, tensor.to(self.device), rank ^ 1, self.send_stream)
            else:
                logger.warning(
                    "🚧Unexpected, Received message from %s, data:%s",
                    remote_address,
                    data,
                )

    def have_sent_tensor_id(self, tensor_id: str):
        request_id = tensor_id.split("#")[0]
        if request_id not in self.send_request_id_to_tensor_ids:
            self.send_request_id_to_tensor_ids[request_id] = set()
        self.send_request_id_to_tensor_ids[request_id].add(tensor_id)

    def have_received_tensor_id(self, tensor_id: str):
        request_id = tensor_id.split("#")[0]
        if request_id not in self.recv_request_id_to_tensor_ids:
            self.recv_request_id_to_tensor_ids[request_id] = set()
        self.recv_request_id_to_tensor_ids[request_id].add(tensor_id)

    def send_async(self):
        """Drain the async send queue and track sends currently in progress."""
        while True:
            with self.send_queue_cv:
                while not self.send_queue:
                    if _lserve_hang_diag_enabled():
                        logger.warning(
                            "[LSERVE_HANG_DIAG] P2P send_async worker wait "
                            "queue_len=0 inflight=%d",
                            self.inflight_sends,
                        )
                    self.send_queue_cv.wait()
                    if _lserve_hang_diag_enabled():
                        logger.warning(
                            "[LSERVE_HANG_DIAG] P2P send_async worker wake "
                            "queue_len=%d inflight=%d",
                            len(self.send_queue),
                            self.inflight_sends,
                        )
                item = self.send_queue.popleft()
                self.inflight_sends += 1
                self.current_send_tensor_id = item.tensor_id
                self.current_send_stage = "dequeued"
                if _lserve_hang_diag_enabled():
                    logger.warning(
                        "[LSERVE_HANG_DIAG] P2P send_async begin seq=%d "
                        "tensor_id=%s remote=%s queue_len=%d inflight=%d",
                        item.sequence_id,
                        item.tensor_id,
                        item.remote_address,
                        len(self.send_queue),
                        self.inflight_sends,
                    )
            try:
                self.send_sync(item)
            except Exception:
                logger.exception(
                    "[LSERVE_HANG_DIAG] P2P send_async exception seq=%d "
                    "tensor_id=%s stage=%s queue_len=%d inflight=%d",
                    item.sequence_id,
                    item.tensor_id,
                    self.current_send_stage,
                    len(self.send_queue),
                    self.inflight_sends,
                )
                raise
            finally:
                with self.send_queue_cv:
                    if _lserve_hang_diag_enabled():
                        logger.warning(
                            "[LSERVE_HANG_DIAG] P2P send_async end seq=%d "
                            "tensor_id=%s stage=%s queue_len=%d inflight=%d",
                            item.sequence_id,
                            item.tensor_id,
                            self.current_send_stage,
                            len(self.send_queue),
                            self.inflight_sends,
                        )
                    self.current_send_tensor_id = None
                    self.current_send_stage = None
                    self.inflight_sends -= 1
                    if not self.send_queue and self.inflight_sends == 0:
                        self.send_queue_cv.notify_all()

    def wait_for_sent(self):
        """Wait until all queued and in-flight async PUT sends are complete."""
        if self.send_type == "PUT_ASYNC":
            start_time = time.time()
            with self.send_queue_cv:
                while self.send_queue or self.inflight_sends > 0:
                    if not _lserve_hang_diag_enabled():
                        self.send_queue_cv.wait()
                        continue
                    self.send_queue_cv.wait(timeout=5.0)
                    if self.send_queue or self.inflight_sends > 0:
                        logger.warning(
                            "[LSERVE_HANG_DIAG] P2P wait_for_sent pending "
                            "elapsed=%.3fs queue_len=%d inflight=%d "
                            "current_tensor=%s stage=%s",
                            time.time() - start_time,
                            len(self.send_queue),
                            self.inflight_sends,
                            self.current_send_tensor_id,
                            self.current_send_stage,
                        )
            duration = time.time() - start_time
            logger.debug(
                "🚧[PUT_ASYNC]It took %.3fms to wait for the send_queue"
                " to be empty, rank:%d",
                duration * 1000,
                self.rank,
            )

    def send_sync(self, item: SendQueueItem) -> bool:
        """Synchronously send one tensor over the PUT data plane."""
        if item.remote_address is None:
            return False
        with self._get_outgoing_put_lock(item.remote_address):
            if item.remote_address not in self.socks:
                self._create_connect_locked(item.remote_address)

            tensor = item.tensor
            if item.ready_event is not None:
                self.current_send_stage = "wait_ready_event"
                if _lserve_hang_diag_enabled():
                    logger.warning(
                        "[LSERVE_HANG_DIAG] P2P send_sync ready_event wait "
                        "seq=%d tensor_id=%s",
                        item.sequence_id,
                        item.tensor_id,
                    )
                self.send_stream.wait_event(item.ready_event)
                if _lserve_hang_diag_enabled():
                    logger.warning(
                        "[LSERVE_HANG_DIAG] P2P send_sync ready_event queued "
                        "seq=%d tensor_id=%s",
                        item.sequence_id,
                        item.tensor_id,
                    )

            sock = self.socks[item.remote_address]
            comm, rank = self.comms[item.remote_address]
            data = {
                "cmd": "PUT",
                "tensor_id": item.tensor_id,
                "shape": tensor.shape,
                "dtype": str(tensor.dtype).replace("torch.", ""),
            }
            logger.debug(
                "P2P send start tensor_id=%s remote_address=%s rank=%d shape=%s",
                item.tensor_id,
                item.remote_address,
                rank,
                tuple(tensor.shape),
            )
            self.current_send_stage = "zmq_put_send"
            if _lserve_hang_diag_enabled():
                logger.warning(
                    "[LSERVE_HANG_DIAG] P2P send_sync zmq PUT "
                    "seq=%d tensor_id=%s remote=%s rank=%d shape=%s dtype=%s",
                    item.sequence_id,
                    item.tensor_id,
                    item.remote_address,
                    rank,
                    tuple(tensor.shape),
                    tensor.dtype,
                )
            sock.send(msgpack.dumps(data))
            if _lserve_hang_diag_enabled():
                logger.warning(
                    "[LSERVE_HANG_DIAG] P2P send_sync zmq PUT sent "
                    "seq=%d tensor_id=%s remote=%s",
                    item.sequence_id,
                    item.tensor_id,
                    item.remote_address,
                )

            self.current_send_stage = "wait_peer_ack"
            if _lserve_hang_diag_enabled():
                logger.warning(
                    "[LSERVE_HANG_DIAG] P2P send_sync wait ACK "
                    "seq=%d tensor_id=%s remote=%s",
                    item.sequence_id,
                    item.tensor_id,
                    item.remote_address,
                )
            response = sock.recv()
            if _lserve_hang_diag_enabled():
                logger.warning(
                    "[LSERVE_HANG_DIAG] P2P send_sync ACK received "
                    "seq=%d tensor_id=%s remote=%s response=%s",
                    item.sequence_id,
                    item.tensor_id,
                    item.remote_address,
                    response,
                )
            if response != b"0":
                logger.error(
                    "🔴Send Tensor, Peer Out Of Memory/Threshold, %s 👉 %s, "
                    "MyRank:%s, data:%s, tensor:%s, size:%fGB, response:%s",
                    self.zmq_address,
                    item.remote_address,
                    rank,
                    data,
                    tensor.shape,
                    tensor.element_size() * tensor.numel() / 1024**3,
                    response.decode(),
                )
                return False

            self.current_send_stage = "nccl_send"
            if _lserve_hang_diag_enabled():
                logger.warning(
                    "[LSERVE_HANG_DIAG] P2P send_sync NCCL send begin "
                    "seq=%d tensor_id=%s remote=%s shape=%s dtype=%s",
                    item.sequence_id,
                    item.tensor_id,
                    item.remote_address,
                    tuple(tensor.shape),
                    tensor.dtype,
                )
            self.send(comm, tensor.to(self.device), rank ^ 1, self.send_stream)
            self.current_send_stage = "done"
            if _lserve_hang_diag_enabled():
                logger.warning(
                    "[LSERVE_HANG_DIAG] P2P send_sync NCCL send done "
                    "seq=%d tensor_id=%s remote=%s",
                    item.sequence_id,
                    item.tensor_id,
                    item.remote_address,
                )
            logger.debug(
                "P2P send done tensor_id=%s remote_address=%s rank=%d shape=%s",
                item.tensor_id,
                item.remote_address,
                rank,
                tuple(tensor.shape),
            )

        if self.send_type == "PUT_ASYNC":
            self.have_sent_tensor_id(item.tensor_id)

        return True

    def get_finished(
        self, finished_req_ids: set[str], no_compile_layers
    ) -> tuple[set[str] | None, set[str] | None]:
        """
        Notifies worker-side connector ids of requests that have
        finished generating tokens.

        Returns:
            ids of requests that have finished asynchronous transfer,
            tuple of (sending/saving ids, recving/loading ids).
            The finished saves/sends req ids must belong to a set provided in a
            call to this method (this call or a prior one).
        """

        # Clear the buffer upon request completion.
        for request_id in finished_req_ids:
            tensor_ids = set(self.recv_request_id_to_tensor_ids.get(request_id, ()))
            tensor_ids.update(
                request_id + "#" + layer_name for layer_name in no_compile_layers
            )
            for tensor_id in tensor_ids:
                if tensor_id in self.recv_store:
                    if (
                        _lserve_unified_kv_debug_enabled()
                        and _is_lserve_decode_done_tensor_id(tensor_id)
                    ):
                        logger.warning(
                            "[LSERVE_UNIFIED_KV_DEBUG] P2P get_finished cleanup "
                            "skipping decode_done tensor_id=%s request_id=%s "
                            "local=%s",
                            tensor_id,
                            request_id,
                            self.zmq_address,
                        )
                        continue
                    with self.recv_store_cv:
                        tensor = self.recv_store.pop(tensor_id, None)
                    if isinstance(tensor, tuple):
                        addr, _, _ = tensor
                        self.pool.free(addr)
                if hasattr(self, "send_store") and tensor_id in self.send_store:
                    with self.send_store_cv:
                        tensor = self.send_store.pop(tensor_id, None)
                        if tensor is not None:
                            self.buffer_size -= tensor.element_size() * tensor.numel()
            self.send_request_id_to_tensor_ids.pop(request_id, None)
            self.recv_request_id_to_tensor_ids.pop(request_id, None)

        # TODO:Retrieve requests that have already sent the KV cache.
        finished_sending: set[str] = set()

        # TODO:Retrieve requests that have already received the KV cache.
        finished_recving: set[str] = set()

        return finished_sending or None, finished_recving or None

    def ping(self):
        sock = self.context.socket(zmq.DEALER)
        sock.setsockopt_string(zmq.IDENTITY, self.zmq_address)
        logger.debug("ping start, zmq_address:%s", self.zmq_address)
        sock.connect(f"tcp://{self.proxy_address}")
        data = {
            "type": "P" if self.config.is_kv_producer else "D",
            "http_address": self.http_address,
            "zmq_address": self.zmq_address,
        }
        while True:
            sock.send(msgpack.dumps(data))
            time.sleep(3)

    def send(self, comm, tensor: torch.Tensor, dst: int, stream=None):
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        if stream is None:
            stream = current_stream()

        with torch.cuda.stream(stream):
            self.nccl.ncclSend(
                buffer_type(tensor.data_ptr()),
                tensor.numel(),
                ncclDataTypeEnum.from_torch(tensor.dtype),
                dst,
                comm,
                cudaStream_t(stream.cuda_stream),
            )
        if _lserve_hang_diag_enabled():
            logger.warning(
                "[LSERVE_HANG_DIAG] P2P ncclSend stream synchronize begin "
                "dst=%d shape=%s dtype=%s",
                dst,
                tuple(tensor.shape),
                tensor.dtype,
            )
        stream.synchronize()
        if _lserve_hang_diag_enabled():
            logger.warning(
                "[LSERVE_HANG_DIAG] P2P ncclSend stream synchronize done "
                "dst=%d",
                dst,
            )

    def recv(self, comm, tensor: torch.Tensor, src: int, stream=None):
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        if stream is None:
            stream = current_stream()

        with torch.cuda.stream(stream):
            self.nccl.ncclRecv(
                buffer_type(tensor.data_ptr()),
                tensor.numel(),
                ncclDataTypeEnum.from_torch(tensor.dtype),
                src,
                comm,
                cudaStream_t(stream.cuda_stream),
            )
        if _lserve_hang_diag_enabled():
            logger.warning(
                "[LSERVE_HANG_DIAG] P2P ncclRecv stream synchronize begin "
                "src=%d shape=%s dtype=%s",
                src,
                tuple(tensor.shape),
                tensor.dtype,
            )
        stream.synchronize()
        if _lserve_hang_diag_enabled():
            logger.warning(
                "[LSERVE_HANG_DIAG] P2P ncclRecv stream synchronize done "
                "src=%d",
                src,
            )

    def close(self) -> None:
        self._listener_thread.join()
        if self.send_type == "PUT_ASYNC":
            self._send_thread.join()
        if self._ping_thread is not None:
            self._ping_thread.join()
