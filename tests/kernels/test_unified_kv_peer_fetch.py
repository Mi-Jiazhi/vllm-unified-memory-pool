# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Prefill-side compact miss-page copy engine (§5, §8-§11, §16).

The engine is a persistent kernel, so it cannot be co-resident with the code
that allocates or device-synchronizes: CUDA blocks both against resident
kernels, which would deadlock the *allocator* rather than the protocol. Every
test here therefore splits the two roles across processes exactly as §9 does —
the parent owns control/request/staging and exports them over CUDA IPC, the
child opens them, owns the packed KV pool and the private
``prefill_request_id -> logical page -> physical block`` table, and runs the
four persistent CTAs.

The wire under test carries only ``request_page_offsets`` plus
``logical_page_ids``; the compact position *is* the destination staging block.
So the assertions are addressed at that contract: every staging slot is
compared byte-for-byte against the frame that its own request's page directory
resolves, the padding past the payload is a canary, and the request table is
probed by prefill request id rather than by position.

The parent publishes the shared ``FetchRequest`` by hand instead of running the
decode planner, because the producer must be pinned down for offsets and page
lists that a planner would never emit (``[0, 5, 11, 18]``, pages repeated
across requests, retired request ids, out-of-range layers). The planner side is
covered by ``tests/v1/unified_kv/test_compact_miss_pages.py``.
"""

from __future__ import annotations

import contextlib
import math
import multiprocessing as mp
import os
import time
import traceback

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

# DSV4 page16 geometry: the payload is 9344B inside a 9792B frame, so 448B of
# every frame and every staging slot must never be written.
PAYLOAD_BYTES = 9344
FRAME_STRIDE_BYTES = 9792
DESTINATION_SLOT_BYTES = 9792
LAYER_OFFSETS = (0, 64, 128, 192, 448)

CANARY = 0xA5
POOL_SEED = 20240517
WAIT_TIMEOUT_S = 60.0

# Physical rows behind each request's logical pages. Deliberately neither
# contiguous nor monotonic, and requests 9001/9003 both own a logical page 0
# that lands on a different frame, so a lookup that ignored the request id
# would resolve the wrong block.
REQUEST_IDS = (9001, 9002, 9003)
# fmt: off
BLOCK_ROWS: dict[int, list[int]] = {
    9001: [37, 4, 118, 12, 91, 3, 64, 155, 22, 7, 88, 101],
    9002: [70, 13, 2, 149, 55, 31, 9, 120, 44, 17, 6, 133, 82, 25, 111, 1, 96,
           60, 38, 143, 27],
    9003: [5, 128, 19, 72, 40, 11, 96, 63, 150, 8, 34, 117, 2, 85, 141, 26, 58,
           103, 15, 92, 47, 130, 71, 20],
}
NUM_BLOCKS = 160
PLAN_OFFSETS = (0, 5, 11, 18)
PLAN_PAGES = (
    0, 2, 3, 7, 11,          # request 9001
    1, 4, 5, 9, 13, 20,      # request 9002
    0, 6, 8, 12, 15, 19, 23,  # request 9003
)
# fmt: on
CAPACITY_PAGES = 24

UKV_FAULT_UNKNOWN_REQUEST_ID = 4
UKV_FAULT_BAD_LOGICAL_PAGE = 5
UKV_FAULT_BAD_LAYER = 7
UKV_FAULT_ROW_OWNED_BY_DECODE = 13
UKV_FAULT_WRITEBACK_VALIDATION = 15

# Conservation writeback geometry: two layer namespaces per request, a 2KB
# payload inside an 8KB frame and a 4KB staging/scratch slot, so both the
# packed frame and the scratch slot carry padding the copy must never write.
WB_REQUEST_ID = 8101
WB_NUM_PAGES = 8
WB_NUM_BLOCKS = 32
WB_PAYLOAD_BYTES = 2048
WB_FRAME_STRIDE_BYTES = 8192
WB_SLOT_BYTES = 4096
WB_LAYER_OFFSETS = (0, 4096)
WB_POOL_BYTES = WB_NUM_BLOCKS * WB_FRAME_STRIDE_BYTES
# fmt: off
WB_BLOCK_ROWS = (
    (5, 12, 7, 20, 3, 25, 9, 17),   # layer 0
    (6, 14, 22, 1, 28, 11, 19, 30),  # layer 1
)
# fmt: on


def _import_extension():
    """Import the peer-fetch extension without pulling in all of vLLM.

    The child pays this import once per spawn, and it runs before any CUDA
    context exists, so keeping it narrow matters. The parent goes through the
    production loader instead.
    """
    for name in ("vllm._unified_kv_peer_fetch_C", "unified_kv_peer_fetch"):
        try:
            module = __import__(name, fromlist=["*"])
        except ImportError:
            continue
        return getattr(module, "unified_kv_peer_fetch", module)
    raise RuntimeError("unified_kv_peer_fetch extension is not importable")


def pool_pattern(num_bytes: int) -> torch.Tensor:
    """Packed-pool contents both processes derive independently."""
    generator = torch.Generator().manual_seed(POOL_SEED)
    return torch.randint(0, 256, (num_bytes,), dtype=torch.uint8, generator=generator)


def _mps_is_active() -> bool:
    """Whether this process would attach to an MPS server."""
    pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
    default = "/tmp/nvidia-mps"
    return os.path.exists(os.path.join(pipe or default, "control"))


# ---------------------------------------------------------------------------
# Prefill child
# ---------------------------------------------------------------------------


def _child_main(conn) -> None:
    opened: list[int] = []
    pool_ptr = 0
    ext = None
    try:
        setup = conn.recv()
        device = int(setup["device"])
        torch.accelerator.set_device_index(device)
        ext = _import_extension()

        pool_bytes = int(setup["pool_bytes"])
        pool_ptr = ext.alloc_device(pool_bytes, device)
        pattern = pool_pattern(pool_bytes)
        ext.view_bytes(pool_ptr, pool_bytes, device).copy_(pattern)
        torch.accelerator.synchronize()

        pointers = {}
        for name in (
            "control", "request", "staging", "descriptor", "scratch", "swapped_ring"
        ):
            if name not in setup:
                continue
            handle, offset = setup[name]
            base = ext.open_region(handle, 0, device)
            opened.append(base)
            pointers[name] = base + offset

        conn.send(("ready", int(pattern.to(torch.int64).sum())))

        running = False
        while True:
            command, payload = conn.recv()
            try:
                if command == "start":
                    ext.prefill_start_worker(
                        prefill_device=device,
                        decode_device=device,
                        control_ptr=pointers["control"],
                        request_ptr=pointers["request"],
                        staging_ptr=pointers["staging"],
                        staging_bytes=payload["staging_bytes"],
                        packed_ptr=pool_ptr,
                        packed_bytes=payload["packed_bytes"],
                        layer_offsets=payload["layer_offsets"],
                        frame_stride_bytes=payload["frame_stride_bytes"],
                        payload_bytes=payload["payload_bytes"],
                        destination_slot_bytes=payload["destination_slot_bytes"],
                        max_requests=payload["max_requests"],
                        max_pages_per_request=payload["max_pages_per_request"],
                        use_tma=payload["use_tma"],
                        copy_mode=payload["copy_mode"],
                        conserve_pool=payload.get("conserve_pool", False),
                        writeback_descriptor_ptr=pointers.get("descriptor", 0),
                        writeback_descriptor_bytes=payload.get(
                            "writeback_descriptor_bytes", 0),
                        writeback_descriptor_slots=payload.get(
                            "writeback_descriptor_slots", 0),
                        writeback_entries_per_descriptor=payload.get(
                            "writeback_entries_per_descriptor", 0),
                        writeback_scratch_ptr=pointers.get("scratch", 0),
                        writeback_scratch_bytes=payload.get(
                            "writeback_scratch_bytes", 0),
                        row_metadata_max_bytes=payload.get(
                            "row_metadata_max_bytes", 0),
                        swapped_block_ring_ptr=pointers.get("swapped_ring", 0),
                        swapped_block_ring_capacity=payload.get(
                            "swapped_ring_capacity", 0),
                    )
                    running = True
                    conn.send(("started", ext.prefill_worker_running()))
                elif command == "stop":
                    ext.prefill_stop_worker()
                    running = False
                    conn.send(("stopped", ext.prefill_worker_running()))
                elif command == "install":
                    rows = torch.tensor(payload["rows"], dtype=torch.int32)
                    evicted = ext.prefill_install_request(
                        payload["request_id"],
                        rows,
                        payload.get("generation", 0),
                    )
                    conn.send(("installed", (ext.prefill_installed_count(),
                                             evicted)))
                elif command == "remove":
                    removed = ext.prefill_remove_request(payload)
                    conn.send(("removed", (removed,
                                           ext.prefill_installed_count())))
                elif command == "mark_decode":
                    pages = torch.tensor(payload["pages"], dtype=torch.int32)
                    count = ext.prefill_mark_pages_decode(
                        payload["request_id"], pages, payload["layer_index"])
                    conn.send(("marked", count))
                elif command == "row_stats":
                    stats = [int(value) for value in ext.row_metadata_stats()]
                    conn.send(("row_stats", stats))
                elif command == "pool_fill":
                    # No kernel may be launched in this process once the
                    # persistent engine is resident: a new grid never
                    # schedules alongside its CTAs on this platform. A host
                    # fill plus an H2D copy stays on the DMA path, and the
                    # stream sync below waits only for that copy.
                    ext.view_bytes(pool_ptr, pool_bytes, device).copy_(
                        torch.full(
                            (pool_bytes,), int(payload), dtype=torch.uint8
                        )
                    )
                    torch.cuda.current_stream(device).synchronize()
                    conn.send(("pool_filled", None))
                elif command == "pool_read":
                    offset, nbytes = payload
                    view = ext.view_bytes(pool_ptr, pool_bytes, device)
                    conn.send(("pool_bytes",
                               view[offset:offset + nbytes].cpu()))
                elif command == "shutdown":
                    if running:
                        ext.prefill_stop_worker()
                    ext.free_device(pool_ptr)
                    pool_ptr = 0
                    for base in opened:
                        ext.close_region(base)
                    opened.clear()
                    conn.send(("shutdown", None))
                    return
                else:
                    raise AssertionError(f"unknown command {command!r}")
            except BaseException as error:
                # A rejected command (e.g. a fail-closed install) is host-side
                # and must not kill the worker: report it and keep serving.
                with contextlib.suppress(BaseException):
                    conn.send((
                        "command_error",
                        f"{type(error).__name__}: {error}",
                    ))
    except BaseException as error:
        # A device-side trap poisons this context, so the parent has to learn
        # about it from the control block rather than from an exception here.
        with contextlib.suppress(BaseException):
            conn.send(
                (
                    "error",
                    f"{type(error).__name__}: {error}\n{traceback.format_exc()}",
                )
            )
        raise


# ---------------------------------------------------------------------------
# Decode parent
# ---------------------------------------------------------------------------


class PeerFetchEngine:
    """Decode-side handle over one child-hosted copy engine."""

    def __init__(
        self,
        ext,
        device: int,
        *,
        pool_bytes: int,
        capacity_pages: int,
        payload_bytes: int = PAYLOAD_BYTES,
        frame_stride_bytes: int = FRAME_STRIDE_BYTES,
        destination_slot_bytes: int = DESTINATION_SLOT_BYTES,
        layer_offsets: tuple[int, ...] = LAYER_OFFSETS,
        use_tma: bool = False,
        copy_mode: int = 0,
        max_requests: int = 8,
        max_pages_per_request: int = 64,
        conserve_pool: bool = False,
        writeback_slots: int = 0,
        writeback_entries_per_descriptor: int = 0,
        scratch_pages: int = 0,
        row_metadata_max_bytes: int = 0,
        swapped_ring_capacity: int = 0,
        swapped_ring_initial_cursor: int = 0,
    ) -> None:
        self.ext = ext
        self.device = device
        self.pool_bytes = pool_bytes
        self.payload_bytes = payload_bytes
        self.frame_stride_bytes = frame_stride_bytes
        self.destination_slot_bytes = destination_slot_bytes
        self.layer_offsets = tuple(layer_offsets)
        self.staging_bytes = capacity_pages * destination_slot_bytes
        self.conserve_pool = conserve_pool
        self.writeback_slots = writeback_slots
        self.writeback_entries_per_descriptor = (
            writeback_entries_per_descriptor
        )
        self.scratch_pages = scratch_pages
        self.row_metadata_max_bytes = row_metadata_max_bytes
        self.swapped_ring_capacity = swapped_ring_capacity

        max_batch = ext.max_batch_requests()
        self.ids_offset = 16
        self.offsets_offset = self.ids_offset + 8 * max_batch
        self.pages_offset = self.offsets_offset + 4 * (max_batch + 1)

        self.control_ptr = ext.alloc_device(ext.control_bytes(), device)
        self.request_ptr = ext.alloc_device(ext.request_bytes(), device)
        self.staging_ptr = ext.alloc_device(self.staging_bytes, device)
        self.control = ext.view_bytes(self.control_ptr, ext.control_bytes(), device)
        self.request = ext.view_bytes(self.request_ptr, ext.request_bytes(), device)
        self.staging = ext.view_bytes(self.staging_ptr, self.staging_bytes, device)

        # The decode side owns the writeback descriptor ring and the scratch
        # pool the incoming pages are staged in; the child's writeback CTA
        # reaches both through IPC mappings of these regions.
        self.descriptor_ptr = 0
        self.scratch_ptr = 0
        self.descriptor_bytes = 0
        self.scratch_bytes = 0
        self.scratch = None
        regions = {}
        if writeback_slots > 0:
            self.descriptor_bytes = (
                ext.writeback_descriptor_bytes() * writeback_slots
            )
            self.scratch_bytes = scratch_pages * destination_slot_bytes
            self.descriptor_ptr = ext.alloc_device(self.descriptor_bytes, device)
            self.scratch_ptr = ext.alloc_device(self.scratch_bytes, device)
            self.scratch = ext.view_bytes(
                self.scratch_ptr, self.scratch_bytes, device
            )
            regions["descriptor"] = ext.export_region(self.descriptor_ptr)[:2]
            regions["scratch"] = ext.export_region(self.scratch_ptr)[:2]

        self.swapped_ring_ptr = 0
        self.swapped_ring = None
        if swapped_ring_capacity > 0:
            ring_bytes = (3 + swapped_ring_capacity) * 4
            self.swapped_ring_ptr = ext.alloc_device(ring_bytes, device)
            self.swapped_ring = ext.view_bytes(
                self.swapped_ring_ptr, ring_bytes, device
            ).view(torch.int32)
            initial_cursor = swapped_ring_initial_cursor & 0xFFFFFFFF
            if initial_cursor >= 0x80000000:
                initial_cursor -= 0x100000000
            initial_ring = torch.full(
                (3 + swapped_ring_capacity,), -1, dtype=torch.int32
            )
            initial_ring[:3] = torch.tensor(
                [initial_cursor, 0, initial_cursor], dtype=torch.int32
            )
            self.swapped_ring.copy_(initial_ring)
            torch.accelerator.synchronize()
            regions["swapped_ring"] = ext.export_region(self.swapped_ring_ptr)[:2]

        context = mp.get_context("spawn")
        self._conn, child_conn = context.Pipe()
        self._child = context.Process(
            target=_child_main, args=(child_conn,), daemon=True
        )
        self._child.start()
        setup = {
            "device": device,
            "pool_bytes": pool_bytes,
            "control": ext.export_region(self.control_ptr)[:2],
            "request": ext.export_region(self.request_ptr)[:2],
            "staging": ext.export_region(self.staging_ptr)[:2],
        }
        setup.update(regions)
        self._conn.send(setup)
        _, checksum = self._expect("ready")
        expected = int(pool_pattern(pool_bytes).to(torch.int64).sum())
        assert checksum == expected, "packed pool differs between processes"
        try:
            self.start(
                use_tma=use_tma,
                copy_mode=copy_mode,
                max_requests=max_requests,
                max_pages_per_request=max_pages_per_request,
            )
        except BaseException:
            self.close()
            raise

    # -- child commands ----------------------------------------------------

    def _expect(self, tag: str):
        if not self._conn.poll(180):
            raise TimeoutError(f"prefill child did not answer {tag!r}")
        reply = self._conn.recv()
        if reply[0] == "command_error":
            raise RuntimeError(f"prefill child rejected {tag!r}: {reply[1]}")
        assert reply[0] == tag, f"prefill child failed during {tag!r}: {reply[1]}"
        return reply

    def start(
        self,
        *,
        use_tma: bool,
        copy_mode: int = 0,
        max_requests: int = 8,
        max_pages_per_request: int = 64,
        payload_bytes: int | None = None,
        frame_stride_bytes: int | None = None,
        destination_slot_bytes: int | None = None,
        layer_offsets: tuple[int, ...] | None = None,
    ) -> None:
        if payload_bytes is not None:
            self.payload_bytes = payload_bytes
        if frame_stride_bytes is not None:
            self.frame_stride_bytes = frame_stride_bytes
        if destination_slot_bytes is not None:
            self.destination_slot_bytes = destination_slot_bytes
        if layer_offsets is not None:
            self.layer_offsets = tuple(layer_offsets)
        packed_bytes = (self.pool_bytes // self.frame_stride_bytes) * (
            self.frame_stride_bytes
        )
        self._conn.send(
            (
                "start",
                {
                    "staging_bytes": self.staging_bytes,
                    "packed_bytes": packed_bytes,
                    "layer_offsets": list(self.layer_offsets),
                    "frame_stride_bytes": self.frame_stride_bytes,
                    "payload_bytes": self.payload_bytes,
                    "destination_slot_bytes": self.destination_slot_bytes,
                    "max_requests": max_requests,
                    "max_pages_per_request": max_pages_per_request,
                    "use_tma": use_tma,
                    "copy_mode": copy_mode,
                    "conserve_pool": self.conserve_pool,
                    "writeback_descriptor_bytes": self.descriptor_bytes,
                    "writeback_descriptor_slots": self.writeback_slots,
                    "writeback_entries_per_descriptor": (
                        self.writeback_entries_per_descriptor
                    ),
                    "writeback_scratch_bytes": (
                        self.scratch_pages * self.destination_slot_bytes
                    ),
                    "row_metadata_max_bytes": self.row_metadata_max_bytes,
                    "swapped_ring_capacity": self.swapped_ring_capacity,
                },
            )
        )
        assert self._expect("started")[1] is True

    def stop(self) -> None:
        self._conn.send(("stop", None))
        assert self._expect("stopped")[1] is False

    def install(self, request_id: int, rows, generation: int = 0) -> int:
        self._conn.send(
            (
                "install",
                {
                    "request_id": request_id,
                    "rows": rows,
                    "generation": generation,
                },
            )
        )
        _, (count, evicted) = self._expect("installed")
        assert count > 0
        return evicted

    def remove(self, request_id: int) -> bool:
        self._conn.send(("remove", request_id))
        return self._expect("removed")[1][0]

    def mark_decode(
        self, request_id: int, pages: list[int], layer_index: int
    ) -> int:
        """Release warm pages one layer at a time (conservation rows)."""
        self._conn.send(
            (
                "mark_decode",
                {
                    "request_id": request_id,
                    "pages": list(pages),
                    "layer_index": layer_index,
                },
            )
        )
        return self._expect("marked")[1]

    def row_stats(self) -> tuple[int, int, int, int]:
        """(chunk_bytes, chunks_total, chunks_in_use, high_water)."""
        self._conn.send(("row_stats", None))
        return tuple(self._expect("row_stats")[1])

    def pool_fill(self, value: int) -> None:
        """Overwrite the whole packed pool with one byte value."""
        self._conn.send(("pool_fill", int(value)))
        self._expect("pool_filled")

    def pool_read(self, offset: int, num_bytes: int) -> torch.Tensor:
        """Read back a slice of the child's packed pool."""
        self._conn.send(("pool_read", (int(offset), int(num_bytes))))
        return self._expect("pool_bytes")[1]

    def close(self) -> None:
        """Retire the engine before reclaiming the memory it can still write.

        Killing the child while its CTAs are resident is not an option: the
        kernel keeps writing the parent's staging through the IPC mapping the
        kill has just torn down, which faults the device rather than the
        process, and the parent's next free reports it. So the child is always
        asked to stop first. A child whose kernel already trapped answers with
        its own failure instead, which is equally fine — that kernel is gone.
        """
        try:
            if self._child.is_alive():
                self._conn.send(("shutdown", None))
                if self._conn.poll(120):
                    self._conn.recv()
                self._child.join(60)
        finally:
            if self._child.is_alive():
                self._child.terminate()
                self._child.join(30)
            for pointer in (
                self.control_ptr,
                self.request_ptr,
                self.staging_ptr,
                self.descriptor_ptr,
                self.scratch_ptr,
                self.swapped_ring_ptr,
            ):
                if pointer:
                    self.ext.free_device(pointer)

    def kill(self) -> None:
        """Terminate a child that can no longer answer the command pipe.

        A child wedged inside a CUDA call holds the GIL and never reads the
        shutdown command, so the graceful path in close() cannot run. The
        child's context — and with it the resident kernels — dies with the
        process, which is exactly what a platform-probe wants.
        """
        try:
            if self._child.is_alive():
                self._child.terminate()
                self._child.join(30)
        finally:
            for pointer in (
                self.control_ptr,
                self.request_ptr,
                self.staging_ptr,
                self.descriptor_ptr,
                self.scratch_ptr,
                self.swapped_ring_ptr,
            ):
                if pointer:
                    self.ext.free_device(pointer)

    # -- wire ---------------------------------------------------------------

    def arm_staging(self) -> None:
        """Poison staging so any byte the engine fails to write is visible."""
        self.staging.fill_(CANARY)
        torch.accelerator.synchronize()

    def publish(
        self,
        *,
        fetch_seq: int,
        layer_index: int,
        request_ids: tuple[int, ...],
        offsets: tuple[int, ...],
        pages: tuple[int, ...],
    ) -> None:
        assert len(offsets) == len(request_ids) + 1
        self.write_payload(
            fetch_seq=fetch_seq,
            layer_index=layer_index,
            request_ids=request_ids,
            offsets=offsets,
            pages=pages,
        )
        # The payload must be visible before the slot is armed, which the
        # release store in the real decode kernel guarantees and a completed
        # host copy plus stream sync guarantees here.
        self.control[0:4].copy_(torch.tensor([1], dtype=torch.int32).view(torch.uint8))
        torch.accelerator.synchronize()

    def write_payload(
        self,
        *,
        fetch_seq: int,
        layer_index: int,
        request_ids: tuple[int, ...],
        offsets: tuple[int, ...],
        pages: tuple[int, ...],
    ) -> None:
        header = torch.tensor(
            [fetch_seq, layer_index, len(request_ids), 0], dtype=torch.int32
        )
        self.request[0:16].copy_(header.view(torch.uint8))
        ids = torch.tensor(request_ids, dtype=torch.int64)
        begin = self.ids_offset
        self.request[begin : begin + ids.numel() * 8].copy_(ids.view(torch.uint8))
        packed_offsets = torch.tensor(offsets, dtype=torch.int32)
        begin = self.offsets_offset
        self.request[begin : begin + packed_offsets.numel() * 4].copy_(
            packed_offsets.view(torch.uint8)
        )
        packed_pages = torch.tensor(pages, dtype=torch.int32)
        begin = self.pages_offset
        self.request[begin : begin + packed_pages.numel() * 4].copy_(
            packed_pages.view(torch.uint8)
        )
        torch.accelerator.synchronize()

    def state(self) -> list[int]:
        return self.ext.read_control(self.control_ptr)

    def wait_completion(self, fetch_seq: int, timeout_s: float = WAIT_TIMEOUT_S):
        """Poll the control block from Python.

        The GPU-side wait kernel traps on fault, which would take this process's
        context down with it; the fault tests need the parent to survive and
        report the code, so the wait is a host poll here.
        """
        deadline = time.monotonic() + timeout_s
        while True:
            ready, completion_seq, fault_code, fault_detail = self.state()
            if fault_code != 0:
                return [ready, completion_seq, fault_code, fault_detail]
            if completion_seq == fetch_seq:
                return [ready, completion_seq, fault_code, fault_detail]
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"peer fetch {fetch_seq} did not complete: ready={ready} "
                    f"completion_seq={completion_seq}"
                )

    def wait_fault(self, timeout_s: float = WAIT_TIMEOUT_S) -> list[int]:
        deadline = time.monotonic() + timeout_s
        while True:
            state = self.state()
            if state[2] != 0:
                return state
            if time.monotonic() > deadline:
                raise TimeoutError(f"no fault was raised: {state}")

    def staging_host(self) -> torch.Tensor:
        return self.staging.cpu()

    # -- writeback wire ------------------------------------------------------

    def publish_writeback(
        self,
        *,
        descriptor_slot: int,
        layer_index: int,
        required_fetch_seq: int,
        writeback_seq: int,
        entries: list[tuple[int, int, int, int, int]],
    ) -> None:
        """Publish one descriptor: (request id, generation, victim page,
        incoming page, scratch page) per entry."""
        assert self.descriptor_ptr, "engine was built without writeback"
        entry_tensor = torch.tensor(entries, dtype=torch.int64).reshape(-1, 5)
        self.ext.publish_writeback_descriptor(
            self.descriptor_ptr,
            self.writeback_slots,
            descriptor_slot,
            layer_index,
            required_fetch_seq,
            writeback_seq,
            entry_tensor,
            torch.cuda.current_stream(self.device).cuda_stream,
        )

    def read_writeback(self) -> list[list[int]]:
        """Per slot: [ready, writeback_seq, completion_seq, fault, detail]."""
        assert self.descriptor_ptr, "engine was built without writeback"
        return [
            [int(value) for value in row]
            for row in self.ext.read_writeback_descriptors(
                self.descriptor_ptr, self.writeback_slots
            )
        ]

    def wait_writeback(
        self,
        descriptor_slot: int,
        writeback_seq: int,
        timeout_s: float = WAIT_TIMEOUT_S,
    ) -> list[int]:
        """Host poll: the wait kernel would trap this process on a fault."""
        deadline = time.monotonic() + timeout_s
        while True:
            row = self.read_writeback()[descriptor_slot]
            if row[0] == 0 and row[2] == writeback_seq:
                return row
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"writeback {writeback_seq} on slot {descriptor_slot} "
                    f"did not complete: {row}"
                )
            time.sleep(0.005)

    def clear_fault(self) -> None:
        """Reset the sticky control fault words between sub-cases.

        A raised fault is diagnostic and terminal in production. The tests
        clear it only after the faulting descriptor or round has fully
        retired — every raise is a CAS from NONE, so clearing a quiescent
        word races with nothing — which is the same starting state a fresh
        control region would have.
        """
        self.control[8:16].zero_()
        torch.accelerator.synchronize()


@pytest.fixture(scope="module")
def ext():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
        unified_kv_mps_worker,
    )

    try:
        extension = unified_kv_mps_worker.load_extension()
    except RuntimeError as error:
        pytest.skip(str(error))
    torch.accelerator.set_device_index(0)
    return extension


def _check_pages(
    engine: PeerFetchEngine,
    staging_host: torch.Tensor,
    pool: torch.Tensor,
    *,
    layer_index: int,
    request_ids: tuple[int, ...],
    offsets: tuple[int, ...],
    pages: tuple[int, ...],
    block_rows: dict[int, list[int]],
) -> None:
    """Every staging slot equals the frame its own request resolves."""
    layer_offset = engine.layer_offsets[layer_index]
    payload = engine.payload_bytes
    slot = engine.destination_slot_bytes
    for request, request_id in enumerate(request_ids):
        for compact in range(offsets[request], offsets[request + 1]):
            page = pages[compact]
            block = block_rows[request_id][page]
            source = block * engine.frame_stride_bytes + layer_offset
            expect = pool[source : source + payload]
            actual = staging_host[compact * slot : compact * slot + payload]
            assert torch.equal(expect, actual), (
                f"slot {compact} (request {request_id}, page {page}, block "
                f"{block}, layer {layer_index}) differs first at byte "
                f"{int((expect != actual).nonzero()[0])}"
            )
            padding = staging_host[compact * slot + payload : (compact + 1) * slot]
            assert torch.all(padding == CANARY), (
                f"slot {compact} padding was written ({padding.numel()} bytes)"
            )
    tail = staging_host[offsets[-1] * slot :]
    assert torch.all(tail == CANARY), "pages past the plan were written"


def _install_plan(engine: PeerFetchEngine) -> None:
    for request_id in REQUEST_IDS:
        engine.install(request_id, BLOCK_ROWS[request_id])


def _run_plan(engine: PeerFetchEngine, *, fetch_seq: int, layer_index: int):
    engine.arm_staging()
    engine.publish(
        fetch_seq=fetch_seq,
        layer_index=layer_index,
        request_ids=REQUEST_IDS,
        offsets=PLAN_OFFSETS,
        pages=PLAN_PAGES,
    )
    state = engine.wait_completion(fetch_seq)
    assert state[2] == 0, f"fault {state[2]}/{state[3]}"
    assert state[1] == fetch_seq
    # The slot is handed back for the next step, not held until completion.
    assert state[0] == 0
    return engine.staging_host()


def test_tma_tile_geometry_for_page16(ext):
    """The 2D box must tile payload, frame stride and staging slot exactly."""
    offset_gcd = 0
    for offset in LAYER_OFFSETS:
        offset_gcd = math.gcd(offset_gcd, offset)
    columns = ext.tma_tile_columns_for(
        PAYLOAD_BYTES, FRAME_STRIDE_BYTES, DESTINATION_SLOT_BYTES, offset_gcd
    )
    assert columns == 64
    for value in (
        PAYLOAD_BYTES,
        FRAME_STRIDE_BYTES,
        DESTINATION_SLOT_BYTES,
        offset_gcd,
    ):
        assert value % columns == 0
    assert PAYLOAD_BYTES // columns <= 256
    # A payload that shares no 16B-aligned divisor has no legal box, and the
    # engine must say so rather than emit a partial tile.
    assert ext.tma_tile_columns_for(9345, FRAME_STRIDE_BYTES, 9345, 0) == 0
    assert ext.persistent_ctas() == 4


def test_compact_plan_copies_every_page_and_modes_agree(ext):
    """§10/§11: page16 transfer, per-request lookup, layer offset, TMA parity.

    On a device without TMA (e.g. SM100 in this build) only the vector path
    exists, and the byte-exact source comparison is the whole test.
    """
    pool = pool_pattern(NUM_BLOCKS * FRAME_STRIDE_BYTES)
    results = {}
    modes = ["vector"] + (["tma"] if ext.has_tma() else [])
    for mode in modes:
        engine = PeerFetchEngine(
            ext,
            0,
            pool_bytes=NUM_BLOCKS * FRAME_STRIDE_BYTES,
            capacity_pages=CAPACITY_PAGES,
            use_tma=(mode == "tma"),
        )
        try:
            _install_plan(engine)
            # Two layers: the same plan must land on different source frames,
            # which is the only thing that pins the layer offset down.
            first = _run_plan(engine, fetch_seq=1, layer_index=0)
            last = _run_plan(engine, fetch_seq=2, layer_index=len(LAYER_OFFSETS) - 1)
        finally:
            engine.close()
        _check_pages(
            engine,
            first,
            pool,
            layer_index=0,
            request_ids=REQUEST_IDS,
            offsets=PLAN_OFFSETS,
            pages=PLAN_PAGES,
            block_rows=BLOCK_ROWS,
        )
        _check_pages(
            engine,
            last,
            pool,
            layer_index=len(LAYER_OFFSETS) - 1,
            request_ids=REQUEST_IDS,
            offsets=PLAN_OFFSETS,
            pages=PLAN_PAGES,
            block_rows=BLOCK_ROWS,
        )
        assert not torch.equal(first, last)
        results[mode] = (first, last)

    if "tma" in results:
        for layer in (0, 1):
            assert torch.equal(results["vector"][layer], results["tma"][layer]), (
                "TMA and vector paths produced different staging bytes"
            )
    else:
        pytest.skip("device has no TMA path; only the vector path was checked")


def test_vector_tail_bytes(ext):
    """A payload that is not a multiple of 16B must copy exactly, and no more."""
    stride = 512
    slot = 256
    offsets = (0, 256)
    rows = [3, 17, 9, 28]
    pool_bytes = 32 * stride
    pool = pool_pattern(pool_bytes)
    engine = PeerFetchEngine(
        ext,
        0,
        pool_bytes=pool_bytes,
        capacity_pages=8,
        payload_bytes=200 + 1,
        frame_stride_bytes=stride,
        destination_slot_bytes=slot,
        layer_offsets=offsets,
        use_tma=False,
        max_pages_per_request=8,
    )
    try:
        for tail in range(1, 16):
            if tail > 1:
                engine.stop()
                engine.start(
                    use_tma=False, max_pages_per_request=8, payload_bytes=200 + tail
                )
            engine.install(5001, rows)
            engine.arm_staging()
            engine.publish(
                fetch_seq=tail,
                layer_index=1,
                request_ids=(5001,),
                offsets=(0, len(rows)),
                pages=tuple(range(len(rows))),
            )
            state = engine.wait_completion(tail)
            assert state[2] == 0, f"fault {state[2]}/{state[3]} at tail {tail}"
            _check_pages(
                engine,
                engine.staging_host(),
                pool,
                layer_index=1,
                request_ids=(5001,),
                offsets=(0, len(rows)),
                pages=tuple(range(len(rows))),
                block_rows={5001: rows},
            )
    finally:
        engine.close()


def test_slot_is_released_after_snapshot_and_copy_uses_the_snapshot(ext):
    """§5: the slot returns to decode mid-copy, and the copy reads a snapshot.

    The plan is sized so the copy takes hundreds of microseconds while a host
    poll costs tens, which makes the window between "slot released" and
    "completion published" observable. Inside that window the shared request is
    overwritten with a plan that resolves different frames; if the engine were
    still reading the shared slot instead of its private snapshot, the staging
    bytes would follow the overwrite.
    """
    pages_per_request = 1024
    request_ids = (6001, 6002, 6003, 6004)
    generator = torch.Generator().manual_seed(99)
    rows = {
        request_id: torch.randperm(pages_per_request, generator=generator).tolist()
        for request_id in request_ids
    }
    total = pages_per_request * len(request_ids)
    offsets = tuple(i * pages_per_request for i in range(len(request_ids) + 1))
    pages = tuple(range(pages_per_request)) * len(request_ids)
    pool_bytes = pages_per_request * FRAME_STRIDE_BYTES
    pool = pool_pattern(pool_bytes)

    engine = PeerFetchEngine(
        ext,
        0,
        pool_bytes=pool_bytes,
        capacity_pages=total,
        use_tma=False,
        max_pages_per_request=pages_per_request,
    )
    try:
        for request_id in request_ids:
            engine.install(request_id, rows[request_id])
        engine.arm_staging()
        fetch_seq = 11
        engine.publish(
            fetch_seq=fetch_seq,
            layer_index=2,
            request_ids=request_ids,
            offsets=offsets,
            pages=pages,
        )

        released_mid_copy = False
        deadline = time.monotonic() + WAIT_TIMEOUT_S
        while time.monotonic() < deadline:
            ready, completion_seq, fault_code, fault_detail = engine.state()
            assert fault_code == 0, f"fault {fault_code}/{fault_detail}"
            if completion_seq == fetch_seq:
                break
            if ready == 0:
                released_mid_copy = True
                break
        assert released_mid_copy, (
            "the slot was never observed free before completion; the copy is "
            "supposed to outlive the release by hundreds of microseconds"
        )

        # Same requests, shifted pages: every frame differs from the published
        # plan, and no page is out of range, so a leak shows up as wrong bytes
        # rather than as a fault.
        engine.write_payload(
            fetch_seq=fetch_seq + 100,
            layer_index=2,
            request_ids=request_ids,
            offsets=offsets,
            pages=tuple((page + 1) % pages_per_request for page in pages),
        )
        state = engine.wait_completion(fetch_seq)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        # Completion carries the snapshotted sequence, not the overwritten one.
        assert state[1] == fetch_seq
        _check_pages(
            engine,
            engine.staging_host(),
            pool,
            layer_index=2,
            request_ids=request_ids,
            offsets=offsets,
            pages=pages,
            block_rows=rows,
        )
    finally:
        engine.close()


def test_decode_polls_an_occupied_slot_instead_of_asserting(ext):
    """§5: ``request_ready`` is back-pressure, not an error.

    A single-slot SPSC channel with no queue has exactly one way to express "the
    consumer is not finished with the previous message": the full flag stays set.
    Treating that as an illegal state would turn ordinary contention into a
    crash, so the producer side of the slot must block until it clears, and a
    cleared flag must not be read as a completion signal — it says only that the
    slot is reusable, which happens as soon as the engine has snapshotted and
    therefore long before the copy has finished.
    """
    engine = PeerFetchEngine(
        ext,
        0,
        pool_bytes=NUM_BLOCKS * FRAME_STRIDE_BYTES,
        capacity_pages=CAPACITY_PAGES,
        use_tma=False,
    )
    try:
        # No engine yet, so nothing will ever drain the slot: a wait must remain
        # pending rather than fault or complete.
        engine.stop()
        engine.control[0:4].copy_(
            torch.tensor([1], dtype=torch.int32).view(torch.uint8)
        )
        torch.accelerator.synchronize()

        side_stream = torch.cuda.Stream()
        done = torch.cuda.Event()
        with torch.cuda.stream(side_stream):
            # No bound: an unbounded wait is what makes contention legal. The
            # bounded form exists only to convert a lost producer into a fault.
            ext.wait_request_slot(engine.control_ptr, 0)
            done.record(side_stream)
        time.sleep(0.5)
        assert not done.query(), "the wait returned while the slot was occupied"
        assert engine.state() == [1, 0, 0, 0], "waiting must not raise a fault"

        # Releasing the slot the way the engine does — a plain store — is enough
        # to retire the wait, so the spin really is on this word. The store must
        # travel over DMA rather than a fill kernel: a resident kernel starves
        # its own client of launch slots, which is why §8 hosts the copy engine
        # in a separate process to begin with.
        engine.control[0:4].copy_(
            torch.tensor([0], dtype=torch.int32).view(torch.uint8)
        )
        torch.accelerator.synchronize()
        side_stream.synchronize()
        assert done.query()
        assert engine.state() == [0, 0, 0, 0]

        # And with the engine running, a fresh publish after that release is
        # served normally: the slot was reusable, not broken. The page directory
        # lives in the worker generation's own device table, so a restart starts
        # empty and the plan has to be installed again.
        engine.start(use_tma=False)
        _install_plan(engine)
        staging = _run_plan(engine, fetch_seq=1, layer_index=0)
        _check_pages(
            engine,
            staging,
            pool_pattern(NUM_BLOCKS * FRAME_STRIDE_BYTES),
            layer_index=0,
            request_ids=REQUEST_IDS,
            offsets=PLAN_OFFSETS,
            pages=PLAN_PAGES,
            block_rows=BLOCK_ROWS,
        )
    finally:
        engine.close()


def test_a_free_slot_does_not_mean_staging_is_ready(ext):
    """§5: ``request_ready == 0`` is not a completion signal.

    The two events are deliberately carried by different words because they
    happen at different times: the slot is handed back once the request has been
    copied into private memory, while the payload is only readable once the copy
    has drained. A reader that keyed on the slot flag would observe the
    destination mid-write, so the gap between the two must be observable and the
    payload must still differ from its source inside it.
    """
    pages_per_request = 1024
    request_ids = (7001, 7002, 7003, 7004)
    generator = torch.Generator().manual_seed(4321)
    rows = {
        request_id: torch.randperm(pages_per_request, generator=generator).tolist()
        for request_id in request_ids
    }
    total = pages_per_request * len(request_ids)
    offsets = tuple(i * pages_per_request for i in range(len(request_ids) + 1))
    pages = tuple(range(pages_per_request)) * len(request_ids)
    pool_bytes = pages_per_request * FRAME_STRIDE_BYTES
    pool = pool_pattern(pool_bytes)
    layer_index = 1

    engine = PeerFetchEngine(
        ext,
        0,
        pool_bytes=pool_bytes,
        capacity_pages=total,
        use_tma=False,
        max_pages_per_request=pages_per_request,
    )
    try:
        for request_id in request_ids:
            engine.install(request_id, rows[request_id])
        engine.arm_staging()
        fetch_seq = 21
        engine.publish(
            fetch_seq=fetch_seq,
            layer_index=layer_index,
            request_ids=request_ids,
            offsets=offsets,
            pages=pages,
        )

        # The last slot the engine will write, and the frame it must end up
        # holding. Comparing against that frame rather than against the poison
        # avoids reading a pool byte that happens to equal the canary.
        last_slot = total - 1
        last_block = rows[request_ids[-1]][pages[last_slot]]
        source = last_block * FRAME_STRIDE_BYTES + engine.layer_offsets[layer_index]
        expected_last = pool[source : source + PAYLOAD_BYTES]
        begin = last_slot * DESTINATION_SLOT_BYTES

        observed_gap = False
        deadline = time.monotonic() + WAIT_TIMEOUT_S
        while time.monotonic() < deadline:
            ready, completion_seq, fault_code, fault_detail = engine.state()
            assert fault_code == 0, f"fault {fault_code}/{fault_detail}"
            if completion_seq == fetch_seq:
                break
            if ready == 0:
                # Freed slot, no completion yet: the payload cannot be finished.
                observed_gap = not torch.equal(
                    engine.staging[begin : begin + PAYLOAD_BYTES].cpu(), expected_last
                )
                break
        assert observed_gap, (
            "no window was observed in which the slot was free while staging "
            "was still being written; completion_seq is the only ready signal"
        )

        state = engine.wait_completion(fetch_seq)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert state[1] == fetch_seq
        _check_pages(
            engine,
            engine.staging_host(),
            pool,
            layer_index=layer_index,
            request_ids=request_ids,
            offsets=offsets,
            pages=pages,
            block_rows=rows,
        )
    finally:
        engine.close()


@pytest.mark.skipif(
    _mps_is_active(), reason="a device-side trap resets the shared MPS server"
)
@pytest.mark.parametrize(
    "scenario,expected_fault",
    [
        ("removed_request", UKV_FAULT_UNKNOWN_REQUEST_ID),
        ("unknown_request", UKV_FAULT_UNKNOWN_REQUEST_ID),
        ("illegal_page", UKV_FAULT_BAD_LOGICAL_PAGE),
        ("illegal_layer", UKV_FAULT_BAD_LAYER),
    ],
)
def test_illegal_request_faults(ext, scenario, expected_fault):
    """§15: after publication there is no fallback, so the engine must fault.

    Each case gets its own child because the device-side trap destroys that
    process's context. That containment is what the skip above gives up: under a
    shared server the trap is an uncontained fault, the server resets the device
    and marks a sticky error on every client attached to it, so this process
    dies with the child and later tests inherit a dead context. The fault codes
    themselves are device-side and identical either way, so they are asserted
    without a server; §16's MPS-child-failure case covers what a shared server
    does with a trapping child.
    """
    engine = PeerFetchEngine(
        ext,
        0,
        pool_bytes=NUM_BLOCKS * FRAME_STRIDE_BYTES,
        capacity_pages=CAPACITY_PAGES,
        use_tma=False,
    )
    try:
        request_ids = REQUEST_IDS
        pages = PLAN_PAGES
        layer_index = 0
        _install_plan(engine)
        if scenario == "removed_request":
            assert engine.remove(REQUEST_IDS[1]) is True
        elif scenario == "unknown_request":
            request_ids = (REQUEST_IDS[0], 424242, REQUEST_IDS[2])
        elif scenario == "illegal_page":
            # Request 9001 owns 12 pages; page 12 is one past the directory.
            pages = (len(BLOCK_ROWS[REQUEST_IDS[0]]),) + PLAN_PAGES[1:]
        else:
            layer_index = len(LAYER_OFFSETS)

        engine.arm_staging()
        engine.publish(
            fetch_seq=1,
            layer_index=layer_index,
            request_ids=request_ids,
            offsets=PLAN_OFFSETS,
            pages=pages,
        )
        state = engine.wait_fault()
        assert state[2] == expected_fault, f"unexpected fault {state}"
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# Conservation writeback / row-swap protocol
# ---------------------------------------------------------------------------
#
# Under conservation every (request, layer) pair has its own logical->physical
# row namespace: a row >= 0 names a producer-owned packed block, -2 marks a
# decode-owned page. The writeback CTA retires descriptors that move one
# incoming page into the block a victim page named and then swap the two rows
# under per-row seqlocks, so a fetch of the victim must observe the new bytes
# and a fetch of the incoming page must fault ROW_OWNED_BY_DECODE — never a
# half-swapped state. The tests below pin down that ordering, the validation
# that rejects stale or foreign descriptors, the per-layer isolation of the
# swap, and the fail-closed bound of the row-metadata arena.


def _conserve_engine(
    ext,
    *,
    writeback: bool = True,
    row_metadata_max_bytes: int = 0,
    copy_mode: int = 0,
    use_tma: bool = False,
    swapped_ring_capacity: int = 0,
    swapped_ring_initial_cursor: int = 0,
) -> PeerFetchEngine:
    return PeerFetchEngine(
        ext,
        0,
        pool_bytes=WB_POOL_BYTES,
        capacity_pages=WB_NUM_PAGES,
        payload_bytes=WB_PAYLOAD_BYTES,
        frame_stride_bytes=WB_FRAME_STRIDE_BYTES,
        destination_slot_bytes=WB_SLOT_BYTES,
        layer_offsets=WB_LAYER_OFFSETS,
        use_tma=use_tma,
        copy_mode=copy_mode,
        max_requests=8,
        max_pages_per_request=WB_NUM_PAGES,
        conserve_pool=True,
        writeback_slots=4 if writeback else 0,
        writeback_entries_per_descriptor=4 if writeback else 0,
        scratch_pages=4 if writeback else 0,
        row_metadata_max_bytes=row_metadata_max_bytes,
        swapped_ring_capacity=swapped_ring_capacity,
        swapped_ring_initial_cursor=swapped_ring_initial_cursor,
    )


def _writeback_kernel_coexists(ext) -> bool:
    """Probe whether the writeback CTA can live beside the fetch kernel.

    The writeback protocol needs host-side CUDA calls (install, mark,
    publish, descriptor reads) while both persistent kernels are resident.
    On this platform (H20, driver 535.161.08, CUDA 12.3) two concurrently
    resident persistent kernels with *different* entry functions wedge the
    device: after a few host calls every later submission — sync or async
    copies on any stream, kernel launches, memsets — never completes. Two
    grids of the *same* function coexist fine, as does one grid with the
    roles split by blockIdx, so the extension's separate
    ``ukv_writeback_persistent_kernel`` launch is what trips it. Until the
    writeback role is folded into the fetch kernel's grid, the writeback
    tests cannot run; probe once and let the fixture skip them.
    """
    engine = _conserve_engine(ext)
    healthy = False
    try:
        # A single read can slip through before the wedge sets in, so the
        # probe asks for several; a healthy child answers all of them in
        # milliseconds, a wedged one stops answering inside one CUDA call.
        for _ in range(20):
            engine._conn.send(("pool_read", (0, 8)))
        for _ in range(20):
            if not engine._conn.poll(30):
                return False
            if engine._conn.recv()[0] != "pool_bytes":
                return False
        healthy = True
        return True
    finally:
        if healthy:
            engine.close()
        else:
            engine.kill()


@pytest.fixture(scope="module")
def writeback_capable(ext):
    """Gate the writeback tests on the two-kernel co-residency probe."""
    if not _writeback_kernel_coexists(ext):
        pytest.skip(
            "fetch + writeback persistent kernels wedge this device for all "
            "later host CUDA calls (H20, driver 535.161.08); the writeback "
            "role must run inside the fetch kernel's grid, not as a second "
            "persistent kernel"
        )


def _install_conserve(engine: PeerFetchEngine, generation: int = 0) -> None:
    engine.install(WB_REQUEST_ID, WB_BLOCK_ROWS, generation=generation)


def _scratch_payload(seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(
        0, 256, (WB_PAYLOAD_BYTES,), dtype=torch.uint8, generator=generator
    )


def _write_scratch(
    engine: PeerFetchEngine, scratch_page: int, payload: torch.Tensor
) -> None:
    """Stage one incoming page: payload bytes plus a canary padding."""
    slot = engine.destination_slot_bytes
    begin = scratch_page * slot
    engine.scratch[begin : begin + slot].fill_(CANARY)
    engine.scratch[begin : begin + payload.numel()].copy_(payload)
    torch.accelerator.synchronize()


def _fetch_one(
    engine: PeerFetchEngine,
    *,
    fetch_seq: int,
    layer_index: int,
    page: int,
    request_id: int = WB_REQUEST_ID,
):
    """Fetch one page and return (control state, its staging slot)."""
    engine.arm_staging()
    engine.publish(
        fetch_seq=fetch_seq,
        layer_index=layer_index,
        request_ids=(request_id,),
        offsets=(0, 1),
        pages=(page,),
    )
    state = engine.wait_completion(fetch_seq)
    return state, engine.staging_host()[: engine.destination_slot_bytes]


def _pool_frame(layer_index: int, block: int) -> torch.Tensor:
    """Expected payload bytes of one packed frame at one layer offset."""
    pool = pool_pattern(WB_POOL_BYTES)
    begin = block * WB_FRAME_STRIDE_BYTES + WB_LAYER_OFFSETS[layer_index]
    return pool[begin : begin + WB_PAYLOAD_BYTES]


@pytest.mark.parametrize("copy_mode", [0, 1, 2, 3, 4, 5, 6])
def test_conserve_copy_modes_resolve_layer_rows(ext, copy_mode):
    """All copy paths resolve ownership and physical blocks per layer."""
    use_tma = ext.has_tma()
    if copy_mode != 0 and not use_tma:
        pytest.skip("copy modes 1-6 require TMA support")
    # Keep all pipeline buffers below the default 48 KiB shared-memory limit.
    payload_bytes = 1024
    engine = PeerFetchEngine(
        ext,
        0,
        pool_bytes=WB_POOL_BYTES,
        capacity_pages=WB_NUM_PAGES,
        payload_bytes=payload_bytes,
        frame_stride_bytes=WB_FRAME_STRIDE_BYTES,
        destination_slot_bytes=WB_SLOT_BYTES,
        layer_offsets=WB_LAYER_OFFSETS,
        use_tma=use_tma,
        copy_mode=copy_mode,
        max_requests=8,
        max_pages_per_request=WB_NUM_PAGES,
        conserve_pool=True,
    )
    try:
        _install_conserve(engine)
        expected = _pool_frame(1, WB_BLOCK_ROWS[1][2])[:payload_bytes]
        state, slot = _fetch_one(engine, fetch_seq=1, layer_index=1, page=2)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(slot[:payload_bytes], expected)
        assert torch.all(slot[payload_bytes:] == CANARY)

        assert engine.mark_decode(WB_REQUEST_ID, [2], layer_index=0) == 1
        state, slot = _fetch_one(engine, fetch_seq=2, layer_index=1, page=2)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(slot[:payload_bytes], expected)
        assert torch.all(slot[payload_bytes:] == CANARY)

        state, _ = _fetch_one(engine, fetch_seq=3, layer_index=0, page=2)
        assert state[2] == UKV_FAULT_ROW_OWNED_BY_DECODE, f"state {state}"
    finally:
        engine.close()


@pytest.mark.parametrize("copy_mode", [0, 6])
@pytest.mark.parametrize("layer_index", [0, 1])
def test_writeback_completes_and_swaps_rows(
    ext, writeback_capable, copy_mode, layer_index
):
    """Payload lands before the swap is published; ownership flips with it.

    After a successful descriptor, a fetch of the victim page must return the
    scratch bytes (the copy into the victim's new block completed before the
    row swap), and a fetch of the incoming page must fault
    ROW_OWNED_BY_DECODE because its row was released. The faulting fetch is
    asserted last: the fault word is sticky for the worker's lifetime.
    """
    if copy_mode != 0 and not ext.has_tma():
        pytest.skip("copy mode 6 requires TMA support")
    engine = _conserve_engine(ext, copy_mode=copy_mode, use_tma=(copy_mode != 0))
    try:
        _install_conserve(engine)
        engine.mark_decode(WB_REQUEST_ID, [2], layer_index=layer_index)
        payload = _scratch_payload(1)
        _write_scratch(engine, 3, payload)
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=layer_index,
            required_fetch_seq=0,
            writeback_seq=1,
            entries=[(WB_REQUEST_ID, 0, 2, 5, 3)],
        )
        row = engine.wait_writeback(0, 1)
        assert row[3] == 0, f"writeback fault {row[3]}/{row[4]}"
        assert engine.state()[2] == 0, "a clean writeback must not fault"

        state, slot = _fetch_one(engine, fetch_seq=1, layer_index=layer_index, page=2)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(slot[:WB_PAYLOAD_BYTES], payload)
        assert torch.all(slot[WB_PAYLOAD_BYTES:] == CANARY)

        state, _ = _fetch_one(engine, fetch_seq=2, layer_index=layer_index, page=5)
        assert state[2] == UKV_FAULT_ROW_OWNED_BY_DECODE, f"state {state}"
    finally:
        engine.close()


@pytest.mark.parametrize("initial_cursor", [0, 0x7FFFFFFE, 0xFFFFFFFE])
def test_writeback_swapped_ring_full_drop_and_reuse(
    ext, writeback_capable, initial_cursor
):
    """A full eviction ring drops only the notification, not the row swap."""
    from vllm.v1.unified_kv.peer_fetch import PeerFetchProducerHost

    engine = _conserve_engine(
        ext, swapped_ring_capacity=2, swapped_ring_initial_cursor=initial_cursor
    )
    try:
        _install_conserve(engine)
        assert engine.mark_decode(WB_REQUEST_ID, [0, 2], layer_index=0) == 2
        ring = engine.swapped_ring
        host = PeerFetchProducerHost.__new__(PeerFetchProducerHost)
        host._swapped_block_ring = ring
        host._swapped_ring_read = initial_cursor
        host._swapped_ring_dropped_seen = 0

        # The first two swaps notify blocks 25 and 12. Reversing the first
        # swap while full still replaces block 25, but cannot overwrite its ID.
        for seq, (victim, incoming) in enumerate(((2, 5), (0, 1), (5, 2)), 1):
            payload = _scratch_payload(100 + seq)
            _write_scratch(engine, 0, payload)
            engine.publish_writeback(
                descriptor_slot=0,
                layer_index=0,
                required_fetch_seq=seq - 1,
                writeback_seq=seq,
                entries=[(WB_REQUEST_ID, 0, victim, incoming, 0)],
            )
            row = engine.wait_writeback(0, seq)
            assert row[3] == 0, f"writeback fault {row[3]}/{row[4]}"
            assert engine.state()[2] == 0

            words = ring.cpu().tolist()
            assert words[0] & 0xFFFFFFFF == (initial_cursor + min(seq, 2)) & 0xFFFFFFFF
            assert words[1] == int(seq == 3)
            assert words[2] & 0xFFFFFFFF == initial_cursor
            assert words[3:] == ([25, -1] if seq == 1 else [25, 12])

            state, slot = _fetch_one(
                engine, fetch_seq=seq, layer_index=0, page=victim
            )
            assert state[2] == 0, f"fault {state[2]}/{state[3]}"
            assert torch.equal(slot[:WB_PAYLOAD_BYTES], payload)
            assert torch.all(slot[WB_PAYLOAD_BYTES:] == CANARY)

        assert host.drain_swapped_block_ring() == ((25, 12), True)
        after_drain = (initial_cursor + 2) & 0xFFFFFFFF
        assert host._swapped_ring_read == after_drain
        words = ring.cpu().tolist()
        assert words[0] & 0xFFFFFFFF == after_drain
        assert words[1] == 1
        assert words[2] & 0xFFFFFFFF == after_drain
        assert words[3:] == [-1, -1]
        assert host.drain_swapped_block_ring() == ((), False)

        payload = _scratch_payload(104)
        _write_scratch(engine, 0, payload)
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=0,
            required_fetch_seq=3,
            writeback_seq=4,
            entries=[(WB_REQUEST_ID, 0, 2, 5, 0)],
        )
        row = engine.wait_writeback(0, 4)
        assert row[3] == 0, f"writeback fault {row[3]}/{row[4]}"
        state, slot = _fetch_one(engine, fetch_seq=4, layer_index=0, page=2)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(slot[:WB_PAYLOAD_BYTES], payload)
        assert torch.all(slot[WB_PAYLOAD_BYTES:] == CANARY)

        after_reuse = (initial_cursor + 3) & 0xFFFFFFFF
        words = ring.cpu().tolist()
        assert words[0] & 0xFFFFFFFF == after_reuse
        assert words[1] == 1
        assert words[2] & 0xFFFFFFFF == after_drain
        assert words[3:] == [25, -1]
        assert host.drain_swapped_block_ring() == ((25,), False)
        assert host._swapped_ring_read == after_reuse
        words = ring.cpu().tolist()
        assert words[0] & 0xFFFFFFFF == after_reuse
        assert words[1] == 1
        assert words[2] & 0xFFFFFFFF == after_reuse
        assert words[3:] == [-1, -1]
        assert host.drain_swapped_block_ring() == ((), False)
    finally:
        engine.close()


def test_swapped_ring_rejects_non_power_of_two_capacity(ext):
    with pytest.raises(RuntimeError, match="swapped-block ring capacity.*power of two"):
        _conserve_engine(ext, swapped_ring_capacity=3)


def test_writeback_requires_fetch_seq(ext, writeback_capable):
    """The descriptor retires only after the fetch round it is gated on.

    A descriptor whose ``required_fetch_seq`` is ahead of the shared
    ``completion_seq`` must stay pending — ready set, no completion, no
    fault — and must complete once a real fetch round retires that sequence.
    """
    engine = _conserve_engine(ext)
    try:
        _install_conserve(engine)
        engine.mark_decode(WB_REQUEST_ID, [2], layer_index=0)
        payload = _scratch_payload(2)
        _write_scratch(engine, 1, payload)
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=0,
            required_fetch_seq=1,
            writeback_seq=5,
            entries=[(WB_REQUEST_ID, 0, 2, 5, 1)],
        )
        # The publish and these reads are stream-ordered on the same device,
        # so the first read already observes the armed descriptor.
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            row = engine.read_writeback()[0]
            assert row[0] == 1, f"descriptor retired early: {row}"
            assert row[3] == 0, f"writeback fault {row[3]}/{row[4]}"
            _, completion_seq, fault_code, _ = engine.state()
            assert completion_seq == 0 and fault_code == 0
            time.sleep(0.01)

        state, _ = _fetch_one(engine, fetch_seq=1, layer_index=0, page=0)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        row = engine.wait_writeback(0, 5)
        assert row[3] == 0, f"writeback fault {row[3]}/{row[4]}"

        state, slot = _fetch_one(engine, fetch_seq=2, layer_index=0, page=2)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(slot[:WB_PAYLOAD_BYTES], payload)
    finally:
        engine.close()


def test_writeback_stale_descriptor_fails_validation(ext, writeback_capable):
    """A replayed descriptor must not mutate rows it no longer owns.

    After the swap for an incoming page, both directions of a replay are
    stale: the incoming row is decode-owned (expected-old ``>= 0`` fails)
    and the victim row is producer-owned again (expected-old ``-2`` fails).
    Both must complete the descriptor with WRITEBACK_VALIDATION.
    """
    engine = _conserve_engine(ext)
    try:
        _install_conserve(engine)
        engine.mark_decode(WB_REQUEST_ID, [2, 3], layer_index=0)
        _write_scratch(engine, 0, _scratch_payload(3))
        _write_scratch(engine, 1, _scratch_payload(4))
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=0,
            required_fetch_seq=0,
            writeback_seq=1,
            entries=[(WB_REQUEST_ID, 0, 2, 5, 0)],
        )
        row = engine.wait_writeback(0, 1)
        assert row[3] == 0, f"writeback fault {row[3]}/{row[4]}"

        engine.publish_writeback(
            descriptor_slot=1,
            layer_index=0,
            required_fetch_seq=0,
            writeback_seq=2,
            entries=[(WB_REQUEST_ID, 0, 3, 5, 1)],
        )
        row = engine.wait_writeback(1, 2)
        assert row[3] == UKV_FAULT_WRITEBACK_VALIDATION, f"row {row}"

        engine.publish_writeback(
            descriptor_slot=2,
            layer_index=0,
            required_fetch_seq=0,
            writeback_seq=3,
            entries=[(WB_REQUEST_ID, 0, 2, 6, 1)],
        )
        row = engine.wait_writeback(2, 3)
        assert row[3] == UKV_FAULT_WRITEBACK_VALIDATION, f"row {row}"
    finally:
        engine.close()


def test_writeback_wrong_generation_fails(ext, writeback_capable):
    """The generation is the descriptor's corroborating identity check.

    A descriptor published against a reinstalled request's older generation
    must fail validation and leave both rows untouched: the victim stays
    decode-owned and the incoming page keeps naming its original block.
    """
    engine = _conserve_engine(ext)
    try:
        engine.install(WB_REQUEST_ID, WB_BLOCK_ROWS, generation=7)
        engine.mark_decode(WB_REQUEST_ID, [2], layer_index=0)
        _write_scratch(engine, 0, _scratch_payload(5))
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=0,
            required_fetch_seq=0,
            writeback_seq=1,
            entries=[(WB_REQUEST_ID, 8, 2, 5, 0)],
        )
        row = engine.wait_writeback(0, 1)
        assert row[3] == UKV_FAULT_WRITEBACK_VALIDATION, f"row {row}"

        # The failed descriptor raised the sticky control fault; reset it so
        # the row state can be probed with ordinary fetches.
        engine.clear_fault()
        state, slot = _fetch_one(engine, fetch_seq=1, layer_index=0, page=5)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(
            slot[:WB_PAYLOAD_BYTES], _pool_frame(0, WB_BLOCK_ROWS[0][5])
        )

        state, _ = _fetch_one(engine, fetch_seq=2, layer_index=0, page=2)
        assert state[2] == UKV_FAULT_ROW_OWNED_BY_DECODE, f"state {state}"
    finally:
        engine.close()


def test_writeback_layer_isolation(ext, writeback_capable):
    """The swap touches one layer's row namespace and no other.

    The same logical pages in layer 1 must still resolve the blocks install
    gave them — including the page whose layer-0 row was swapped out — and
    the layer-1 incoming page must remain producer-owned rather than
    inheriting the layer-0 release.
    """
    engine = _conserve_engine(ext)
    try:
        _install_conserve(engine)
        engine.mark_decode(WB_REQUEST_ID, [2], layer_index=0)
        payload = _scratch_payload(6)
        _write_scratch(engine, 2, payload)
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=0,
            required_fetch_seq=0,
            writeback_seq=1,
            entries=[(WB_REQUEST_ID, 0, 2, 5, 2)],
        )
        row = engine.wait_writeback(0, 1)
        assert row[3] == 0, f"writeback fault {row[3]}/{row[4]}"

        # Sanity: the layer-0 swap really happened.
        state, slot = _fetch_one(engine, fetch_seq=1, layer_index=0, page=2)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(slot[:WB_PAYLOAD_BYTES], payload)

        state, slot = _fetch_one(engine, fetch_seq=2, layer_index=1, page=2)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(
            slot[:WB_PAYLOAD_BYTES], _pool_frame(1, WB_BLOCK_ROWS[1][2])
        )

        state, slot = _fetch_one(engine, fetch_seq=3, layer_index=1, page=5)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(
            slot[:WB_PAYLOAD_BYTES], _pool_frame(1, WB_BLOCK_ROWS[1][5])
        )
        assert engine.state()[2] == 0, "layer-1 fetches must not fault"
    finally:
        engine.close()


def test_writeback_never_writes_padding(ext, writeback_capable):
    """Exactly ``payload_bytes`` cross the wire, in both directions.

    The packed frame and the scratch slot both carry padding past the
    payload. A canary pool makes any out-of-payload write visible in the
    destination frame, and the fetch of the swapped page re-checks the
    contract from the staging side.
    """
    engine = _conserve_engine(ext)
    try:
        engine.pool_fill(CANARY)
        _install_conserve(engine)
        engine.mark_decode(WB_REQUEST_ID, [2], layer_index=0)
        payload = _scratch_payload(7)
        _write_scratch(engine, 2, payload)
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=0,
            required_fetch_seq=0,
            writeback_seq=1,
            entries=[(WB_REQUEST_ID, 0, 2, 5, 2)],
        )
        row = engine.wait_writeback(0, 1)
        assert row[3] == 0, f"writeback fault {row[3]}/{row[4]}"

        destination_block = WB_BLOCK_ROWS[0][5]
        frame = engine.pool_read(
            destination_block * WB_FRAME_STRIDE_BYTES, WB_FRAME_STRIDE_BYTES
        )
        assert torch.equal(frame[:WB_PAYLOAD_BYTES], payload)
        assert torch.all(frame[WB_PAYLOAD_BYTES:] == CANARY), (
            "packed frame padding past the payload was written"
        )

        state, slot = _fetch_one(engine, fetch_seq=1, layer_index=0, page=2)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(slot[:WB_PAYLOAD_BYTES], payload)
        assert torch.all(slot[WB_PAYLOAD_BYTES:] == CANARY)
    finally:
        engine.close()


def test_row_arena_capacity_fails_closed(ext):
    """The row arena is bounded; a full arena rejects the install.

    Row metadata is proportional to live requests, not to table capacity, so
    a full arena must fail the install instead of evicting an active
    request, and removal must make the chunk reusable. The stats counters
    track the arena through every transition.
    """
    # 2 layers x 8 pages x 8B per row = 128B per chunk; cap the arena at
    # exactly two chunks.
    engine = _conserve_engine(ext, writeback=False, row_metadata_max_bytes=256)
    try:
        assert engine.row_stats() == (128, 2, 0, 0)
        engine.install(8201, WB_BLOCK_ROWS)
        assert engine.row_stats() == (128, 2, 1, 1)
        engine.install(8202, WB_BLOCK_ROWS)
        assert engine.row_stats() == (128, 2, 2, 2)
        with pytest.raises(RuntimeError, match="arena is full"):
            engine.install(8203, WB_BLOCK_ROWS)
        assert engine.row_stats() == (128, 2, 2, 2)
        assert engine.remove(8202) is True
        assert engine.row_stats() == (128, 2, 1, 2)
        engine.install(8203, WB_BLOCK_ROWS)
        assert engine.row_stats() == (128, 2, 2, 2)
    finally:
        engine.close()


def test_mark_pages_decode_per_layer(ext):
    """Warm release is per layer: marking one layer must not alias the other.

    A page released in layer 0 faults ROW_OWNED_BY_DECODE there while the
    same logical page in layer 1 still resolves its installed block.
    """
    engine = _conserve_engine(ext, writeback=False)
    try:
        _install_conserve(engine)
        engine.mark_decode(WB_REQUEST_ID, [3], layer_index=0)

        state, slot = _fetch_one(engine, fetch_seq=1, layer_index=1, page=3)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(
            slot[:WB_PAYLOAD_BYTES], _pool_frame(1, WB_BLOCK_ROWS[1][3])
        )

        state, _ = _fetch_one(engine, fetch_seq=2, layer_index=0, page=3)
        assert state[2] == UKV_FAULT_ROW_OWNED_BY_DECODE, f"state {state}"
    finally:
        engine.close()


@pytest.mark.parametrize("layer_index", [0, 1])
@pytest.mark.parametrize("generation", [0, 7])
def test_native_plan_exchange_waits_for_producer_completion(
    ext, writeback_capable, monkeypatch, layer_index, generation
):
    """A native plan exchanges real IPC payloads before publishing D ownership."""
    from types import SimpleNamespace

    from vllm.models.deepseek_v4.nvidia import flashmla
    from vllm.v1.unified_kv import worker_placement, writeback_worker
    from vllm.v1.unified_kv.peer_fetch import PeerFetchSession
    from vllm.v1.unified_kv.replacement import (
        PendingRemapCoordinator,
        ReplacementScratchArena,
    )
    from vllm.v1.worker.block_table import BlockTable
    from vllm.v1.worker.gpu_input_batch import InputBatch

    cpp = worker_placement.cpp_worker_lru_module()
    if cpp is None:
        pytest.skip("unified_kv_lru extension not built")
    monkeypatch.setattr(
        worker_placement,
        "_group_pages_launcher_address",
        ext.group_pages_waiter_address,
    )
    monkeypatch.setattr(writeback_worker, "get_bg_copy_worker", lambda: None)
    monkeypatch.delenv("UNIFIED_KV_WB_TRACE", raising=False)
    engine = _conserve_engine(ext)
    pipeline = None
    try:
        request_id, layer = "native-exchange", f"model.layers.{layer_index}.attn"
        victim, incoming, base, fetch_seq = 2, 5, 4, 1
        row = [-1, -1, 0, -1, -1, -1, -1, 1]
        request = SimpleNamespace(
            req_id=request_id, request_generation=generation, block_ids=[row.copy()]
        )
        table = BlockTable(
            block_size=16,
            max_num_reqs=1,
            max_num_blocks_per_req=WB_NUM_PAGES,
            max_num_batched_tokens=1,
            pin_memory=True,
            device=torch.device("cuda", 0),
            kernel_block_size=16,
            cp_kv_cache_interleave_size=1,
        )
        table.add_row(row, 0)
        table.commit_block_table(1)
        cpu_table, gpu_table = table.block_table.cpu, table.block_table.gpu
        row_lens = torch.from_numpy(table.num_blocks_per_row)
        batch = SimpleNamespace(req_id_to_index={request_id: 0}, block_table=[table])
        expected_pool = pool_pattern(WB_POOL_BYTES)
        source = (
            WB_BLOCK_ROWS[layer_index][incoming] * WB_FRAME_STRIDE_BYTES
            + WB_LAYER_OFFSETS[layer_index]
        )
        incoming_bytes = expected_pool[source : source + WB_PAYLOAD_BYTES].clone()
        victim_bytes = _pool_frame(layer_index, WB_BLOCK_ROWS[layer_index][victim])
        persistent_bytes = torch.full(
            (2, WB_SLOT_BYTES), CANARY, dtype=torch.uint8, device="cuda"
        )
        persistent = persistent_bytes[:, None, :WB_PAYLOAD_BYTES]
        persistent[0, 0].copy_(victim_bytes)
        persistent_before = persistent_bytes.cpu()
        engine.staging.fill_(CANARY)
        staging_bytes = engine.staging.view(WB_NUM_PAGES, WB_SLOT_BYTES)
        staging_bytes[:base, :WB_PAYLOAD_BYTES].fill_(0x6D)
        expected_staging = staging_bytes.cpu()
        engine.scratch.fill_(CANARY)
        scratch = ReplacementScratchArena(
            num_slots=4,
            storage_block_size=1,
            payload_width=WB_PAYLOAD_BYTES,
            buffer=engine.scratch.view(4, WB_SLOT_BYTES)[:, None, :WB_PAYLOAD_BYTES],
        )
        pending = PendingRemapCoordinator(scratch)
        _install_conserve(engine, generation=generation)
        assert engine.mark_decode(WB_REQUEST_ID, [victim], layer_index) == 1

        def fetch(page, seq, slot, layer_id=layer_index):
            engine.write_payload(
                fetch_seq=seq,
                layer_index=layer_id,
                request_ids=(WB_REQUEST_ID,),
                offsets=(0, 1),
                pages=(page,),
            )
            # FetchRequest's fourth int32 is the absolute staging partition base.
            engine.request[12:16].copy_(
                torch.tensor([slot], dtype=torch.int32).view(torch.uint8)
            )
            engine.control[:4].copy_(
                torch.tensor([1], dtype=torch.int32).view(torch.uint8)
            )
            torch.cuda.current_stream().synchronize()
            assert engine.wait_completion(seq) == [0, seq, 0, 0]

        class Session(PeerFetchSession):
            def __init__(self):
                self._writeback_enabled = True
                self._writeback_descriptor_slots = engine.writeback_slots
                self._writeback_entries_per_desc = (
                    engine.writeback_entries_per_descriptor
                )
                self._writeback_inflight = {}
                self._writeback_next_seq = 0

            def layer_index(self, name):
                assert name == layer
                return layer_index

            def publish_writeback(self, **descriptor):
                assert descriptor["required_fetch_seq"] == fetch_seq
                # The real producer must wait for a second real fetch, not a mock ACK.
                descriptor["required_fetch_seq"] += 1
                engine.publish_writeback(**descriptor)

            def read_writeback_descriptors(self):
                return engine.read_writeback()

        session = Session()
        provider = SimpleNamespace(
            _peer_fetch=session,
            pending_remap_coordinator=lambda: pending,
            peer_fetch_request_id={request_id: WB_REQUEST_ID}.__getitem__,
            register_pending_descriptor=pending.register_descriptor,
        )
        prepared = SimpleNamespace(
            compact_slots=True,
            staging_partition=1,
            staging_slot_base=base,
            staging_cache=staging_bytes[:, None, :WB_PAYLOAD_BYTES],
            fetch_seq=fetch_seq,
        )
        pages = torch.tensor(
            [[incoming, WB_NUM_PAGES - 1]], dtype=torch.int32, device="cuda"
        )
        remote = torch.tensor([[incoming, -1]], dtype=torch.int32, device="cuda")
        token_to_req = torch.tensor([0], dtype=torch.int32, device="cuda")
        valid = torch.tensor([True], device="cuda")
        lru = cpp.WorkerLru(protected_sink_pages=0)
        pipeline = worker_placement.AdmissionPipeline(lru)
        ticket = pipeline.submit_plan(
            prepared=prepared,
            page_ids=pages,
            remote_pages=remote,
            token_to_req=token_to_req,
            is_valid=valid,
            layer_name=layer,
            group_idx=0,
            request_ids=(request_id,),
            request_generations=(generation,),
            prompt_lens=(WB_NUM_PAGES * 16,),
            access_steps=(129,),
            tokens_per_page=16,
            num_requests=1,
            block_table_cpu=cpu_table,
            block_table_row_lens=row_lens,
            row_index_map=batch.req_id_to_index,
            pending_remap_keys=set(),
        )
        fetch(incoming, fetch_seq, base)
        expected_staging[base, :WB_PAYLOAD_BYTES] = incoming_bytes
        assert torch.equal(staging_bytes.cpu(), expected_staging)

        def assert_uncommitted():
            assert request.block_ids == [row]
            assert cpu_table.tolist() == [row] and gpu_table.cpu().tolist() == [row]
            state = lru.debug_state(request_id, generation, layer, 0)
            assert state["version"] == 0 and state["row_snapshot"] == row
            assert state["logical_to_block"] == {victim: 0, WB_NUM_PAGES - 1: 1}
            assert state["protected_pages"] == {WB_NUM_PAGES - 1}

        native_wait = ticket.wait

        def wait_and_check():
            results = native_wait()
            assert len(results) == 1 and isinstance(results[0], cpp.AdmitPlanResult)
            assert len(results[0].remaps) == 1 and not results[0].fallback
            assert results[0].remaps[0].compact_slot == 0
            assert pipeline._worker.plan_completed_count == 1
            assert torch.equal(persistent_bytes.cpu(), persistent_before)
            assert_uncommitted()
            return results

        monkeypatch.setattr(ticket, "wait", wait_and_check)

        def worker_patch(remap):
            InputBatch.patch_block_table_entries(
                batch,
                request,
                remap.group_idx,
                [remap.victim_logical_page_id, remap.logical_page_id],
                [-1, remap.target_block_id],
            )

        flashmla.DeepseekV4FlashMLAAttention._admit_worker_pages_fast(
            SimpleNamespace(prefix=layer, _remote_staging_provider=provider),
            prepared=prepared,
            persistent_kv_cache=persistent,
            swa_metadata=None,
            attn_metadata=SimpleNamespace(
                unified_kv_mirror_requests={request_id: request},
                unified_kv_row_index_map=batch.req_id_to_index,
                unified_kv_block_table_row_lens=row_lens,
            ),
            split_miss=SimpleNamespace(page_ids=pages, remote_pages=remote),
            num_decodes=1,
            block_size=16,
            token_to_req=token_to_req,
            is_valid=valid,
            worker_lru=lru,
            worker_row=None,
            worker_patch=worker_patch,
            worker_group_idx=0,
            admission_plan=ticket,
        )
        torch.cuda.current_stream().synchronize()
        assert ticket.received and not pipeline.has_pending
        assert prepared.admission_plan_discard is None
        (item,) = pending.pending
        key = item.key
        assert (
            key.request_generation,
            key.victim_page_id,
            key.incoming_page_id,
            key.target_block_id,
        ) == (generation, victim, incoming, 0)
        assert pending.descriptor_snapshot() == {(layer_index, 1): 1}
        assert scratch.free_slots == 3 and len(pending.pinned_page_keys) == 2
        expected_persistent = persistent_before.clone()
        expected_persistent[0, :WB_PAYLOAD_BYTES] = incoming_bytes
        expected_scratch = torch.full((4, WB_SLOT_BYTES), CANARY, dtype=torch.uint8)
        expected_scratch[item.scratch_slot, :WB_PAYLOAD_BYTES] = victim_bytes
        assert torch.equal(persistent_bytes.cpu(), expected_persistent)
        assert torch.equal(
            engine.scratch.cpu().view(4, WB_SLOT_BYTES), expected_scratch
        )
        assert torch.equal(staging_bytes.cpu(), expected_staging)
        assert_uncommitted()
        assert engine.read_writeback()[layer_index][2] < item.writeback_seq
        assert session.poll_writeback_completions() == ()
        assert torch.equal(engine.pool_read(0, WB_POOL_BYTES), expected_pool)

        fetch(WB_NUM_PAGES - 1, fetch_seq + 1, base + 1)
        expected_staging[base + 1, :WB_PAYLOAD_BYTES] = _pool_frame(
            layer_index, WB_BLOCK_ROWS[layer_index][-1]
        )
        status = engine.wait_writeback(layer_index, item.writeback_seq)
        assert status == [
            0,
            item.writeback_seq,
            item.writeback_seq,
            0,
            0,
            fetch_seq + 1,
            layer_index,
        ]
        assert_uncommitted()
        assert session.poll_writeback_completions() == ((layer_index, 1, 0, 0),)
        assert pending.take_descriptor_keys(layer_index, item.writeback_seq) == (key,)
        pending.complete(key, success=status[3] == 0)
        committed = row.copy()
        committed[victim], committed[incoming] = -1, 0
        assert request.block_ids == [committed]
        assert cpu_table.tolist() == [committed] and gpu_table.cpu().tolist() == [
            committed
        ]
        state = lru.debug_state(request_id, generation, layer, 0)
        assert state["version"] == 1 and state["row_snapshot"] == committed
        assert state["logical_to_block"] == {incoming: 0, WB_NUM_PAGES - 1: 1}
        assert not pending.has_pending and not pending.pinned_page_keys
        assert pending.committed_writebacks == 1 and scratch.free_slots == 4
        assert pending.descriptor_snapshot() == {} and session._writeback_inflight == {}
        expected_pool[source : source + WB_PAYLOAD_BYTES] = victim_bytes
        # The whole-pool snapshot also guards frame padding and all other layers.
        assert torch.equal(engine.pool_read(0, WB_POOL_BYTES), expected_pool)
        fetch(victim, fetch_seq + 2, base + 2)
        expected_staging[base + 2, :WB_PAYLOAD_BYTES] = victim_bytes
        fetch(incoming, fetch_seq + 3, base + 3, 1 - layer_index)
        expected_staging[base + 3, :WB_PAYLOAD_BYTES] = _pool_frame(
            1 - layer_index, WB_BLOCK_ROWS[1 - layer_index][incoming]
        )
        assert torch.equal(staging_bytes.cpu(), expected_staging)
        assert torch.equal(persistent_bytes.cpu(), expected_persistent)
        assert torch.equal(
            engine.scratch.cpu().view(4, WB_SLOT_BYTES), expected_scratch
        )
    finally:
        try:
            if pipeline is not None:
                try:
                    if pipeline._plan_ticket is not None:
                        pipeline._plan_ticket.discard()
                finally:
                    pipeline._worker.shutdown()
        finally:
            engine.close()
