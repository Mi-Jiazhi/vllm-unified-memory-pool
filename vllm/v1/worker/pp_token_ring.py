# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sampled-token ring for the V1 model runner's PP decode cadence.

With ``VLLM_V1_PP_DECODE_CADENCE`` the scheduler decodes a request at most
every ``pp_size`` steps, so the token sampled at step T is first read at step
T + pp_size. Each stage records step T's tokens here and consumes them
``pp_size`` steps later. Non-last stages receive them on a side stream over a
dedicated communicator, and the compute stream only waits for that receive
right before the consuming step, so no stage stalls on another's sampling.

With EAGLE-style speculative decoding a step leaves more than one token per
request: the last accepted token, how many tokens were accepted, and the next
drafts. The last stage packs them into one ``[num_reqs, 2 + k]`` int32 tensor
(see ``SPEC_*`` columns) and every stage keeps, per entry, what the async
spec-decode correction of step T + pp_size reads back from step T.

``VLLM_PP_TOKEN_RING_MODE`` selects how sampled tokens travel from the last
PP stage to earlier stages:
- ``nccl`` (default): eager side-stream NCCL broadcast posted at step T.
- ``deferred`` (Option A): defer non-last-stage NCCL broadcast until step
  T + pp_size ``advance()`` (or explicit ``flush_all()``), eliminating the
  1-SM busy-spin NCCL kernel during step T + 1.
- ``cpu_gloo`` (Option B, sync wait): transfer the tiny int32 payload on a
  dedicated CPU gloo thread using pinned buffers + async H2D DMA; main thread
  waits on ``threading.Event`` in ``wait_ready()``.
- ``cpu_gloo_async`` (Option B+, GIL-free native TCP + GPU command-processor
  wait): native C++ TCP_NODELAY thread receives into pinned memory and issues
  an atomic release store to a mapped pinned flag with ZERO Python GIL;
  ``wait_ready()`` enqueues ``cuStreamWaitValue32_v2`` + async H2D DMA directly
  on the compute stream — 0 GPU SMs AND 0 CPU main-thread blocking.
"""

from collections import deque
from collections.abc import Container, Mapping
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import queue
import socket
import threading
from typing import Any

import torch

from vllm import envs
from vllm.distributed.parallel_state import get_pp_group
from vllm.logger import init_logger
from vllm.utils.torch_utils import PIN_MEMORY

logger = init_logger(__name__)

# Columns of the packed speculative-decoding ring payload.
SPEC_NEXT_TOKEN_COL = 0
SPEC_VALID_COUNT_COL = 1
SPEC_DRAFTS_COL = 2

_CU_MEMHOSTALLOC_PORTABLE = 0x01
_CU_MEMHOSTALLOC_DEVICEMAP = 0x02
_CU_STREAM_WAIT_VALUE_GEQ = 0x0
_LIBCUDA = None
_LIBNATIVE = None


def _get_libcuda():
    global _LIBCUDA
    if _LIBCUDA is None:
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuMemHostAlloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint,
        ]
        lib.cuMemHostAlloc.restype = ctypes.c_int
        lib.cuMemHostGetDevicePointer_v2.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        lib.cuMemHostGetDevicePointer_v2.restype = ctypes.c_int
        lib.cuStreamWaitValue32_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint,
        ]
        lib.cuStreamWaitValue32_v2.restype = ctypes.c_int
        lib.cuMemFreeHost.argtypes = [ctypes.c_void_p]
        lib.cuMemFreeHost.restype = ctypes.c_int
        _LIBCUDA = lib
    return _LIBCUDA


def _get_libnative():
    global _LIBNATIVE
    if _LIBNATIVE is None:
        so_path = Path(__file__).with_name("libpp_token_ring_native.so")
        lib = ctypes.CDLL(str(so_path))
        lib.pp_ring_sender_create.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
        ]
        lib.pp_ring_sender_create.restype = ctypes.c_void_p
        lib.pp_ring_sender_push.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        lib.pp_ring_sender_push.restype = None
        lib.pp_ring_sender_completed_seq.argtypes = [ctypes.c_void_p]
        lib.pp_ring_sender_completed_seq.restype = ctypes.c_uint64
        lib.pp_ring_sender_err.argtypes = [ctypes.c_void_p]
        lib.pp_ring_sender_err.restype = ctypes.c_int

        lib.pp_ring_receiver_create.argtypes = [ctypes.c_int, ctypes.c_void_p]
        lib.pp_ring_receiver_create.restype = ctypes.c_void_p
        lib.pp_ring_receiver_push.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint64,
        ]
        lib.pp_ring_receiver_push.restype = None
        lib.pp_ring_receiver_wait_cpu.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.pp_ring_receiver_wait_cpu.restype = None
        lib.pp_ring_receiver_done_seq.argtypes = [ctypes.c_void_p]
        lib.pp_ring_receiver_done_seq.restype = ctypes.c_uint64
        lib.pp_ring_receiver_err.argtypes = [ctypes.c_void_p]
        lib.pp_ring_receiver_err.restype = ctypes.c_int
        _LIBNATIVE = lib
    return _LIBNATIVE


class _ThreadEventSync:
    """Adapter exposing ``.synchronize()`` over a ``threading.Event``."""

    __slots__ = ("_event",)

    def __init__(self, event: threading.Event):
        self._event = event

    def synchronize(self) -> None:
        self._event.wait()


class _NativeSeqSync:
    """Adapter exposing ``.synchronize()`` over native receiver ``done_seq``."""

    __slots__ = ("_lib", "_handle", "_seq")

    def __init__(self, lib: Any, handle: int, seq: int):
        self._lib = lib
        self._handle = handle
        self._seq = seq

    def synchronize(self) -> None:
        self._lib.pp_ring_receiver_wait_cpu(self._handle, self._seq)


class _CpuGlooReady:
    """Ready token for ``cpu_gloo`` mode: wait CPU recv, then GPU H2D event."""

    __slots__ = ("done_ev", "gpu_ready")

    def __init__(self, done_ev: threading.Event, gpu_ready: torch.cuda.Event):
        self.done_ev = done_ev
        self.gpu_ready = gpu_ready


class _CpuGlooAsyncReady:
    """Ready token for ``cpu_gloo_async`` mode: GPU command-processor wait."""

    __slots__ = ("seq", "recv_cpu", "raw", "token_ids")

    def __init__(
        self,
        seq: int,
        recv_cpu: torch.Tensor,
        raw: torch.Tensor | None,
        token_ids: torch.Tensor,
    ):
        self.seq = seq
        self.recv_cpu = recv_cpu
        self.raw = raw
        self.token_ids = token_ids


class _DeferredReceive:
    """Pending non-last-stage NCCL broadcast for ``deferred`` mode."""

    __slots__ = (
        "token_ids",
        "gpu_ready",
        "counts_cpu",
        "counts_ready",
        "valid_counts",
        "flushed",
    )

    def __init__(self, token_ids: torch.Tensor, gpu_ready: torch.cuda.Event):
        self.token_ids = token_ids
        self.gpu_ready = gpu_ready
        self.counts_cpu: torch.Tensor | None = None
        self.counts_ready: torch.cuda.Event | None = None
        self.valid_counts: torch.Tensor | None = None
        self.flushed = False


@dataclass
class PPSpecState:
    """Step T's async spec-decode state, consumed at step T + pp_size."""

    valid_counts: torch.Tensor  # [num_reqs] int32, accepted tokens + 1
    draft_token_ids: torch.Tensor  # [num_reqs, k] int32
    # This stage's num_computed_tokens of step T, the base the counts add to.
    num_computed_tokens: torch.Tensor  # [num_reqs] int32
    valid_counts_cpu: torch.Tensor  # pinned [>= num_reqs] int32
    valid_counts_cpu_ready: Any  # torch.Event, _ThreadEventSync, or _NativeSeqSync
    # Last stage only: draft probabilities for probabilistic rejection.
    draft_probs: torch.Tensor | None = None
    draft_prob_req_ids: list[str] | None = None
    # Last stage only, when step T needed the drafts on the host (output token
    # ids or structured output): their copy and step T's request order.
    draft_token_ids_cpu: torch.Tensor | None = None
    draft_token_ids_cpu_ready: torch.Event | None = None
    draft_token_req_ids: list[str] | None = None


@dataclass
class PPSampledTokens:
    """Tokens sampled by one step, keyed by that step's batch rows."""

    token_ids: torch.Tensor  # [num_reqs, 1] int32
    # Requests whose sample is real (not a discarded prefill chunk).
    req_id_to_index: dict[str, int]
    # Recorded on the broadcast stream once ``token_ids`` arrived.
    ready: Any = None
    # Last stage only: host copy for logits processors needing output ids.
    token_ids_cpu: torch.Tensor | None = None
    token_ids_cpu_ready: torch.Event | None = None
    spec: PPSpecState | None = None


def live_ring_rows(
    entry: PPSampledTokens,
    last_scheduled_step: Mapping[str, int],
    entry_step: int,
    exclude: Container[str],
) -> dict[str, int]:
    """Rows of ``entry`` still valid for their request.

    A row is valid only if its request was last scheduled at ``entry_step``:
    any later schedule (a resumed or re-prefilled request) supersedes it, and
    a finished request has no entry in ``last_scheduled_step``.
    """
    return {
        req_id: row
        for req_id, row in entry.req_id_to_index.items()
        if last_scheduled_step.get(req_id) == entry_step and req_id not in exclude
    }


class PPTokenRing:
    def __init__(
        self, device: torch.device, max_num_reqs: int = 0, num_spec_tokens: int = 0
    ):
        pp = get_pp_group()
        self.pp_size = pp.world_size
        self.is_last_rank = pp.is_last_rank
        self.last_rank = pp.last_rank
        self.device = device
        self.step = 0
        self.mode = (
            os.environ.get("VLLM_PP_TOKEN_RING_MODE", "deferred").strip().lower()
        )
        if self.mode not in ("nccl", "deferred", "cpu_gloo", "cpu_gloo_async"):
            raise ValueError(
                f"Invalid VLLM_PP_TOKEN_RING_MODE={self.mode!r}; "
                "expected 'nccl', 'deferred', 'cpu_gloo', or 'cpu_gloo_async'."
            )
        # Entry pushed at step T is popped at step T + pp_size. None means the
        # step sampled nothing a later step reads.
        self._entries: deque[PPSampledTokens | None] = deque([None] * self.pp_size)
        self.stream = torch.cuda.Stream(device)
        self.group = None
        self.cpu_group = None
        self._pending_deferred: deque[_DeferredReceive] = deque()
        self._last_deferred: _DeferredReceive | None = None
        self._last_cpu_recv: tuple[torch.Tensor, Any] | None = None
        self._comm_queue: queue.Queue | None = None
        self._comm_thread: threading.Thread | None = None
        self._comm_err: BaseException | None = None
        self._pinned_cap_elems = max(max_num_reqs, 256) * max(
            SPEC_DRAFTS_COL + num_spec_tokens, 4
        )
        self._free_pinned: queue.SimpleQueue[torch.Tensor] = queue.SimpleQueue()
        self._inflight_recv_pinned: deque[tuple[torch.cuda.Event, torch.Tensor]] = (
            deque()
        )
        self._inflight_discard_seq: deque[tuple[int, torch.Tensor]] = deque()
        self._inflight_send_native: deque[
            tuple[int, torch.cuda.Event, torch.Tensor | None]
        ] = deque()
        self._flag_host_ptr: ctypes.c_void_p | None = None
        self._flag_dev_ptr: ctypes.c_uint64 | None = None
        self._native_sockets: list[socket.socket] = []
        self._native_handle: int | None = None
        self._native_lib: Any = None
        self._next_seq = 0

        if self.mode in ("nccl", "deferred"):
            # Its own communicator, so the broadcast never queues behind the
            # stage-to-stage activation transfers on the PP device group.
            self.group = pp.make_sibling_device_group(group_desc="pp_sampled_tokens")
        elif self.mode == "cpu_gloo":
            self.cpu_group = pp.make_sibling_cpu_group(
                group_desc="pp_sampled_tokens_cpu"
            )
            num_slots = max(self.pp_size + 6, 8)
            for _ in range(num_slots):
                self._free_pinned.put(
                    torch.empty(
                        self._pinned_cap_elems,
                        dtype=torch.int32,
                        pin_memory=PIN_MEMORY,
                    )
                )
            self._comm_queue = queue.Queue()
            self._comm_thread = threading.Thread(
                target=self._cpu_gloo_worker,
                name=f"pp-token-ring-gloo-r{pp.rank}",
                daemon=True,
            )
            self._comm_thread.start()
        else:
            # cpu_gloo_async: GIL-free native TCP_NODELAY thread + GPU
            # cuStreamWaitValue32_v2 command-processor wait.
            self.cpu_group = pp.make_sibling_cpu_group(
                group_desc="pp_sampled_tokens_cpu"
            )
            self._native_lib = _get_libnative()
            num_slots = max(self.pp_size + 6, 8)
            for _ in range(num_slots):
                self._free_pinned.put(
                    torch.empty(
                        self._pinned_cap_elems,
                        dtype=torch.int32,
                        pin_memory=PIN_MEMORY,
                    )
                )
            self._init_native_tcp_ring()

        logger.info_once(
            "PPTokenRing initialized: mode=%s, pp_size=%d, is_last_rank=%s",
            self.mode,
            self.pp_size,
            self.is_last_rank,
        )

        self._free_events: list[torch.Event] | None = (
            [] if envs.VLLM_STEP_EVENT_POOL else None
        )
        # Host copies of the accepted counts: an entry's buffer is read at the
        # end of the consuming step's forward, pp_size steps after the put.
        self._counts_cpu = [
            torch.empty(max_num_reqs, dtype=torch.int32, pin_memory=PIN_MEMORY)
            for _ in range(self.pp_size + 1 if max_num_reqs else 0)
        ]
        self._counts_slot = 0
        num_draft_slots = self.pp_size + 1 if max_num_reqs and num_spec_tokens else 0
        self._drafts_cpu = [
            torch.empty(
                (max_num_reqs, num_spec_tokens),
                dtype=torch.int32,
                pin_memory=PIN_MEMORY,
            )
            for _ in range(num_draft_slots)
        ]
        self._drafts_slot = 0

    def _init_native_tcp_ring(self) -> None:
        assert self.cpu_group is not None
        assert self._native_lib is not None
        if self.is_last_rank:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("0.0.0.0", 0))
            srv.listen(max(self.pp_size, 4))
            port = srv.getsockname()[1]
            host = os.environ.get("VLLM_HOST_IP") or socket.gethostbyname(
                socket.gethostname()
            )
            addr_obj: list[Any] = [(host, port)]
            torch.distributed.broadcast_object_list(
                addr_obj, src=self.last_rank, group=self.cpu_group
            )
            fds = []
            for _ in range(self.pp_size - 1):
                conn, _ = srv.accept()
                conn.setblocking(True)
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._native_sockets.append(conn)
                fds.append(conn.fileno())
            srv.close()
            fd_arr = (ctypes.c_int * len(fds))(*fds)
            self._native_handle = self._native_lib.pp_ring_sender_create(
                fd_arr, len(fds)
            )
        else:
            with torch.cuda.device(self.device):
                _ = torch.empty(1, device=self.device)
                lib = _get_libcuda()
                hptr = ctypes.c_void_p()
                dptr = ctypes.c_uint64()
                rc = lib.cuMemHostAlloc(
                    ctypes.byref(hptr),
                    64,
                    _CU_MEMHOSTALLOC_PORTABLE | _CU_MEMHOSTALLOC_DEVICEMAP,
                )
                if rc != 0:
                    raise RuntimeError(f"cuMemHostAlloc failed with rc={rc}")
                rc = lib.cuMemHostGetDevicePointer_v2(ctypes.byref(dptr), hptr, 0)
                if rc != 0:
                    lib.cuMemFreeHost(hptr)
                    raise RuntimeError(
                        f"cuMemHostGetDevicePointer_v2 failed with rc={rc}"
                    )
                ctypes.c_uint32.from_address(hptr.value).value = 0
                self._flag_host_ptr = hptr
                self._flag_dev_ptr = dptr

            addr_obj = [None]
            torch.distributed.broadcast_object_list(
                addr_obj, src=self.last_rank, group=self.cpu_group
            )
            host, port = addr_obj[0]
            conn = socket.create_connection((host, port), timeout=30.0)
            conn.setblocking(True)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._native_sockets.append(conn)
            self._native_handle = self._native_lib.pp_ring_receiver_create(
                conn.fileno(), self._flag_host_ptr
            )

    def _acquire_pinned(
        self, num_reqs: int, width: int
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Acquire a contiguous pinned view ``(num_reqs, width)`` and its backing buffer."""
        need = num_reqs * width
        if need <= self._pinned_cap_elems:
            try:
                raw = self._free_pinned.get_nowait()
                return raw[:need].view(num_reqs, width), raw
            except queue.Empty:
                raw = torch.empty(
                    self._pinned_cap_elems, dtype=torch.int32, pin_memory=PIN_MEMORY
                )
                return raw[:need].view(num_reqs, width), raw
        return (
            torch.empty((num_reqs, width), dtype=torch.int32, pin_memory=PIN_MEMORY),
            None,
        )

    def _reclaim_recv_pinned(self) -> None:
        while self._inflight_recv_pinned and self._inflight_recv_pinned[0][0].query():
            _, raw = self._inflight_recv_pinned.popleft()
            self._free_pinned.put(raw)
        if self._inflight_discard_seq and self._native_handle is not None:
            done = self._native_lib.pp_ring_receiver_done_seq(self._native_handle)
            while self._inflight_discard_seq and self._inflight_discard_seq[0][0] <= done:
                _, raw = self._inflight_discard_seq.popleft()
                self._free_pinned.put(raw)

    def _reclaim_send_native(self) -> None:
        if not self._inflight_send_native or self._native_handle is None:
            return
        done = self._native_lib.pp_ring_sender_completed_seq(self._native_handle)
        while self._inflight_send_native and self._inflight_send_native[0][0] <= done:
            _, _, raw = self._inflight_send_native.popleft()
            if raw is not None:
                self._free_pinned.put(raw)

    def _alloc_event(self) -> torch.cuda.Event:
        free = self._free_events
        if free:
            return free.pop()
        return torch.cuda.Event()

    @torch.inference_mode()
    def _cpu_gloo_worker(self) -> None:
        torch.cuda.set_device(self.device)
        assert self._comm_queue is not None
        assert self.cpu_group is not None
        try:
            while True:
                item = self._comm_queue.get()
                if item is None:
                    break
                if self.is_last_rank:
                    send_cpu, raw, d2h_ev = item
                    d2h_ev.synchronize()
                    torch.distributed.broadcast(
                        send_cpu, src=self.last_rank, group=self.cpu_group
                    )
                    if raw is not None:
                        self._free_pinned.put(raw)
                else:
                    recv_cpu, raw, token_ids, gpu_ready, done_ev, counts_holder = item
                    try:
                        torch.distributed.broadcast(
                            recv_cpu, src=self.last_rank, group=self.cpu_group
                        )
                        with torch.cuda.stream(self.stream):
                            token_ids.copy_(recv_cpu, non_blocking=True)
                            gpu_ready.record(self.stream)
                        token_ids.record_stream(self.stream)
                        if counts_holder is not None:
                            counts_cpu, num_reqs = counts_holder
                            counts_cpu[:num_reqs].copy_(
                                recv_cpu[:, SPEC_VALID_COUNT_COL]
                            )
                        if raw is not None:
                            reclaim_ev = torch.cuda.Event()
                            reclaim_ev.record(self.stream)
                            self._inflight_recv_pinned.append((reclaim_ev, raw))
                            self._reclaim_recv_pinned()
                    finally:
                        done_ev.set()
        except BaseException as exc:
            self._comm_err = exc
            logger.exception("PPTokenRing cpu_gloo worker failed")
            raise

    def _check_comm_err(self) -> None:
        if self._comm_err is not None:
            raise RuntimeError("PPTokenRing cpu_gloo worker failed") from self._comm_err
        if self._native_handle is not None:
            if self.is_last_rank:
                err = self._native_lib.pp_ring_sender_err(self._native_handle)
            else:
                err = self._native_lib.pp_ring_receiver_err(self._native_handle)
            if err != 0:
                raise RuntimeError(
                    f"PPTokenRing native worker error: err={err} "
                    f"(is_last_rank={self.is_last_rank})"
                )

    def _flush_one_deferred(self, item: _DeferredReceive) -> None:
        if item.flushed:
            return
        assert self.group is not None
        main_stream = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(main_stream)
            torch.distributed.broadcast(
                item.token_ids, src=self.last_rank, group=self.group
            )
            item.gpu_ready.record(self.stream)
            if (
                item.counts_cpu is not None
                and item.counts_ready is not None
                and item.valid_counts is not None
            ):
                num_reqs = item.valid_counts.shape[0]
                item.counts_cpu[:num_reqs].copy_(item.valid_counts, non_blocking=True)
                item.counts_ready.record(self.stream)
                item.valid_counts.record_stream(self.stream)
        item.flushed = True

    def flush_all(self) -> None:
        """Issue any deferred non-last-stage broadcasts (e.g. before sync/profile stop)."""
        if self.mode != "deferred" or self.is_last_rank:
            return
        while self._pending_deferred:
            item = self._pending_deferred.popleft()
            self._flush_one_deferred(item)

    def advance(self) -> PPSampledTokens | None:
        """Start a scheduler step; return the entry of step ``step - pp_size``.

        Must run once per ``execute_model`` call, empty steps included, to stay
        aligned with the scheduler's step counter.
        """
        self._check_comm_err()
        self.step += 1
        entry = self._entries.popleft()
        self._entries.append(None)
        if (
            self.mode == "deferred"
            and not self.is_last_rank
            and entry is not None
            and isinstance(entry.ready, _DeferredReceive)
            and not entry.ready.flushed
        ):
            while self._pending_deferred:
                item = self._pending_deferred.popleft()
                self._flush_one_deferred(item)
                if item is entry.ready:
                    break
        return entry

    def put(self, entry: PPSampledTokens) -> None:
        self._entries[-1] = entry
        self._last_deferred = None
        self._last_cpu_recv = None

    def broadcast(self, token_ids: torch.Tensor) -> None:
        """Last stage: send this step's tokens without blocking compute."""
        assert self.is_last_rank
        self._check_comm_err()
        main_stream = torch.cuda.current_stream(self.device)
        if self.mode == "cpu_gloo_async":
            self._reclaim_send_native()
            num_reqs, width = int(token_ids.shape[0]), int(token_ids.shape[1])
            send_cpu, raw = self._acquire_pinned(num_reqs, width)
            d2h_ev = torch.cuda.Event()
            with torch.cuda.stream(self.stream):
                self.stream.wait_stream(main_stream)
                send_cpu.copy_(token_ids, non_blocking=True)
                d2h_ev.record(self.stream)
                token_ids.record_stream(self.stream)
            self._next_seq += 1
            seq = self._next_seq
            self._inflight_send_native.append((seq, d2h_ev, raw))
            assert self._native_handle is not None
            self._native_lib.pp_ring_sender_push(
                self._native_handle,
                ctypes.c_void_p(send_cpu.data_ptr()),
                send_cpu.numel() * send_cpu.element_size(),
                ctypes.c_void_p(d2h_ev.cuda_event),
                seq,
            )
            return

        if self.mode == "cpu_gloo":
            num_reqs, width = int(token_ids.shape[0]), int(token_ids.shape[1])
            send_cpu, raw = self._acquire_pinned(num_reqs, width)
            d2h_ev = torch.cuda.Event()
            with torch.cuda.stream(self.stream):
                self.stream.wait_stream(main_stream)
                send_cpu.copy_(token_ids, non_blocking=True)
                d2h_ev.record(self.stream)
                token_ids.record_stream(self.stream)
            assert self._comm_queue is not None
            self._comm_queue.put((send_cpu, raw, d2h_ev))
            return

        assert self.group is not None
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(main_stream)
            torch.distributed.broadcast(token_ids, src=self.last_rank, group=self.group)
            token_ids.record_stream(self.stream)

    def receive(self, num_reqs: int, width: int = 1) -> tuple[torch.Tensor, Any]:
        """Non-last stage: start receiving this step's tokens."""
        assert not self.is_last_rank
        self._check_comm_err()
        main_stream = torch.cuda.current_stream(self.device)
        if self.mode == "cpu_gloo_async":
            self._reclaim_recv_pinned()
            token_ids = torch.empty(
                (num_reqs, width), dtype=torch.int32, device=self.device
            )
            recv_cpu, raw = self._acquire_pinned(num_reqs, width)
            self._next_seq += 1
            seq = self._next_seq
            counts_cpu = None
            counts_ptr = 0
            if width > SPEC_VALID_COUNT_COL and self._counts_cpu:
                counts_cpu = self._counts_cpu[self._counts_slot]
                self._counts_slot = (self._counts_slot + 1) % len(self._counts_cpu)
                counts_ptr = counts_cpu.data_ptr()
            assert self._native_handle is not None
            self._native_lib.pp_ring_receiver_push(
                self._native_handle,
                ctypes.c_void_p(recv_cpu.data_ptr()),
                recv_cpu.numel() * recv_cpu.element_size(),
                ctypes.c_void_p(counts_ptr),
                num_reqs,
                width,
                seq,
            )
            sync_obj = _NativeSeqSync(self._native_lib, self._native_handle, seq)
            self._last_cpu_recv = (
                counts_cpu if counts_cpu is not None else recv_cpu[:, 0],
                sync_obj,
            )
            return token_ids, _CpuGlooAsyncReady(seq, recv_cpu, raw, token_ids)

        if self.mode == "cpu_gloo":
            token_ids = torch.empty(
                (num_reqs, width), dtype=torch.int32, device=self.device
            )
            token_ids.record_stream(main_stream)
            self.stream.wait_stream(main_stream)
            recv_cpu, raw = self._acquire_pinned(num_reqs, width)
            gpu_ready = self._alloc_event()
            done_ev = threading.Event()
            counts_holder = None
            counts_cpu = None
            if width > SPEC_VALID_COUNT_COL and self._counts_cpu:
                counts_cpu = self._counts_cpu[self._counts_slot]
                self._counts_slot = (self._counts_slot + 1) % len(self._counts_cpu)
                counts_holder = (counts_cpu, num_reqs)
            assert self._comm_queue is not None
            self._comm_queue.put(
                (recv_cpu, raw, token_ids, gpu_ready, done_ev, counts_holder)
            )
            self._last_cpu_recv = (
                counts_cpu if counts_cpu is not None else recv_cpu[:, 0],
                _ThreadEventSync(done_ev),
            )
            return token_ids, _CpuGlooReady(done_ev, gpu_ready)

        if self.mode == "deferred":
            token_ids = torch.empty(
                (num_reqs, width), dtype=torch.int32, device=self.device
            )
            token_ids.record_stream(main_stream)
            gpu_ready = self._alloc_event()
            deferred = _DeferredReceive(token_ids, gpu_ready)
            self._pending_deferred.append(deferred)
            self._last_deferred = deferred
            return token_ids, deferred

        assert self.group is not None
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(main_stream)
            token_ids = torch.empty(
                (num_reqs, width), dtype=torch.int32, device=self.device
            )
            torch.distributed.broadcast(token_ids, src=self.last_rank, group=self.group)
            ready = self._alloc_event()
            ready.record(self.stream)
            token_ids.record_stream(main_stream)
        return token_ids, ready

    def wait_ready(self, ready: Any) -> None:
        """Order current compute stream after ``ready`` and recycle its event."""
        if ready is None:
            return
        self._check_comm_err()
        if isinstance(ready, _CpuGlooAsyncReady):
            assert self._flag_dev_ptr is not None
            main_stream = torch.cuda.current_stream(self.device)
            lib = _get_libcuda()
            rc = lib.cuStreamWaitValue32_v2(
                ctypes.c_void_p(main_stream.cuda_stream),
                self._flag_dev_ptr,
                ctypes.c_uint32(ready.seq & 0xFFFFFFFF),
                _CU_STREAM_WAIT_VALUE_GEQ,
            )
            if rc != 0:
                raise RuntimeError(f"cuStreamWaitValue32_v2 failed with rc={rc}")
            ready.token_ids.copy_(ready.recv_cpu, non_blocking=True)
            if ready.raw is not None:
                reclaim_ev = torch.cuda.Event()
                reclaim_ev.record(main_stream)
                self._inflight_recv_pinned.append((reclaim_ev, ready.raw))
                self._reclaim_recv_pinned()
        elif isinstance(ready, _CpuGlooReady):
            ready.done_ev.wait()
            self._check_comm_err()
            torch.cuda.current_stream(self.device).wait_event(ready.gpu_ready)
            self.recycle(ready.gpu_ready)
        elif isinstance(ready, _DeferredReceive):
            if not ready.flushed:
                self._flush_one_deferred(ready)
            torch.cuda.current_stream(self.device).wait_event(ready.gpu_ready)
            self.recycle(ready.gpu_ready)
        else:
            torch.cuda.current_stream(self.device).wait_event(ready)
            self.recycle(ready)

    def discard_ready(self, ready: Any) -> None:
        """Release ``ready`` when an entry has no live rows to consume."""
        if ready is None:
            return
        if isinstance(ready, _CpuGlooAsyncReady):
            if ready.raw is not None:
                self._inflight_discard_seq.append((ready.seq, ready.raw))
                self._reclaim_recv_pinned()
        elif isinstance(ready, _CpuGlooReady):
            if ready.done_ev.is_set():
                self.recycle(ready.gpu_ready)
        elif isinstance(ready, _DeferredReceive):
            if not ready.flushed:
                self._flush_one_deferred(ready)
            self.recycle(ready.gpu_ready)
        else:
            self.recycle(ready)

    def counts_to_cpu(self, valid_counts: torch.Tensor) -> tuple[torch.Tensor, Any]:
        """Copy accepted counts to a host buffer, ordered after the broadcast.

        The last stage computes the counts on the compute stream; the others
        receive them on the ring stream, which already orders the copy.
        """
        if self.mode in ("cpu_gloo", "cpu_gloo_async") and not self.is_last_rank:
            assert self._last_cpu_recv is not None
            counts_cpu, sync_obj = self._last_cpu_recv
            return counts_cpu, sync_obj

        cpu = self._counts_cpu[self._counts_slot]
        self._counts_slot = (self._counts_slot + 1) % len(self._counts_cpu)

        if self.mode == "deferred" and not self.is_last_rank:
            assert self._last_deferred is not None
            ready = torch.cuda.Event()
            self._last_deferred.counts_cpu = cpu
            self._last_deferred.counts_ready = ready
            self._last_deferred.valid_counts = valid_counts
            return cpu, ready

        num_reqs = valid_counts.shape[0]
        main_stream = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self.stream):
            if self.is_last_rank:
                self.stream.wait_stream(main_stream)
            cpu[:num_reqs].copy_(valid_counts, non_blocking=True)
            ready = self.stream.record_event()
            valid_counts.record_stream(self.stream)
        return cpu, ready

    def drafts_to_cpu(
        self, draft_token_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Event]:
        """Last stage: copy drafts to a host buffer kept until the entry is read."""
        assert self.is_last_rank
        cpu = self._drafts_cpu[self._drafts_slot]
        self._drafts_slot = (self._drafts_slot + 1) % len(self._drafts_cpu)
        num_reqs = draft_token_ids.shape[0]
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            cpu[:num_reqs].copy_(draft_token_ids, non_blocking=True)
            ready = self.stream.record_event()
            draft_token_ids.record_stream(self.stream)
        return cpu[:num_reqs], ready

    def recycle(self, event: torch.Event) -> None:
        """Return a ``receive`` event once a stream wait on it is enqueued."""
        if self._free_events is not None:
            self._free_events.append(event)
