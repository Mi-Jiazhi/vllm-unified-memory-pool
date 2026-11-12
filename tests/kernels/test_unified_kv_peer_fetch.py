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
import json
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
            "control",
            "request",
            "staging",
            "descriptor",
            "scratch",
            "swapped_ring",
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
                            "writeback_descriptor_bytes", 0
                        ),
                        writeback_descriptor_slots=payload.get(
                            "writeback_descriptor_slots", 0
                        ),
                        writeback_entries_per_descriptor=payload.get(
                            "writeback_entries_per_descriptor", 0
                        ),
                        writeback_scratch_ptr=pointers.get("scratch", 0),
                        writeback_scratch_bytes=payload.get(
                            "writeback_scratch_bytes", 0
                        ),
                        row_metadata_max_bytes=payload.get("row_metadata_max_bytes", 0),
                        swapped_block_ring_ptr=pointers.get("swapped_ring", 0),
                        swapped_block_ring_capacity=payload.get(
                            "swapped_ring_capacity", 0
                        ),
                        **(
                            {
                                "writeback_timing_capacity": payload[
                                    "writeback_timing_capacity"
                                ]
                            }
                            if payload.get("writeback_timing_capacity")
                            else {}
                        ),
                        **payload.get("row_engine", {}),
                    )
                    running = True
                    conn.send(("started", ext.prefill_worker_running()))
                elif command == "stop":
                    ext.prefill_stop_worker()
                    running = False
                    conn.send(("stopped", ext.prefill_worker_running()))
                elif command == "writeback_timing":
                    conn.send(("writeback_timing", ext.prefill_writeback_timing()))
                elif command == "install":
                    rows = torch.tensor(payload["rows"], dtype=torch.int32)
                    evicted = ext.prefill_install_request(
                        payload["request_id"],
                        rows,
                        payload.get("generation", 0),
                    )
                    conn.send(("installed", (ext.prefill_installed_count(), evicted)))
                elif command == "remove":
                    removed = ext.prefill_remove_request(payload)
                    conn.send(("removed", (removed, ext.prefill_installed_count())))
                elif command == "mark_decode":
                    pages = torch.tensor(payload["pages"], dtype=torch.int32)
                    count = ext.prefill_mark_pages_decode(
                        payload["request_id"], pages, payload["layer_index"]
                    )
                    conn.send(("marked", count))
                elif command == "mark_layers":
                    count = ext.prefill_mark_pages_decode_layers(
                        payload["request_id"],
                        torch.tensor(payload["layers"], dtype=torch.int32),
                        torch.tensor(payload["offsets"], dtype=torch.int32),
                        torch.tensor(payload["pages"], dtype=torch.int32),
                    )
                    conn.send(("marked", count))
                elif command == "request_rows":
                    rows = ext.prefill_request_rows(payload)
                    conn.send(("rows", rows.tolist()))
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
                        torch.full((pool_bytes,), int(payload), dtype=torch.uint8)
                    )
                    torch.cuda.current_stream(device).synchronize()
                    conn.send(("pool_filled", None))
                elif command == "pool_read":
                    offset, nbytes = payload
                    view = ext.view_bytes(pool_ptr, pool_bytes, device)
                    conn.send(("pool_bytes", view[offset : offset + nbytes].cpu()))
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
                    conn.send(
                        (
                            "command_error",
                            f"{type(error).__name__}: {error}",
                        )
                    )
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
        writeback_timing_capacity: int = 0,
        row_engine: dict | None = None,
    ) -> None:
        self.ext = ext
        self.device = device
        # copy_mode 9 page geometry and staging addressing (prefill_start_worker
        # row_* / staging_token_rows); empty is the legacy V3.2 geometry.
        self.row_engine = dict(row_engine or {})
        self.pool_bytes = pool_bytes
        self.payload_bytes = payload_bytes
        self.frame_stride_bytes = frame_stride_bytes
        self.destination_slot_bytes = destination_slot_bytes
        self.layer_offsets = tuple(layer_offsets)
        self.staging_bytes = capacity_pages * destination_slot_bytes
        self.conserve_pool = conserve_pool
        self.writeback_slots = writeback_slots
        self.writeback_entries_per_descriptor = writeback_entries_per_descriptor
        self.scratch_pages = scratch_pages
        self.row_metadata_max_bytes = row_metadata_max_bytes
        self.swapped_ring_capacity = swapped_ring_capacity
        self.writeback_timing_capacity = writeback_timing_capacity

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
            self.descriptor_bytes = ext.writeback_descriptor_bytes() * writeback_slots
            self.scratch_bytes = scratch_pages * destination_slot_bytes
            self.descriptor_ptr = ext.alloc_device(self.descriptor_bytes, device)
            self.scratch_ptr = ext.alloc_device(self.scratch_bytes, device)
            self.scratch = ext.view_bytes(self.scratch_ptr, self.scratch_bytes, device)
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
                    "writeback_timing_capacity": self.writeback_timing_capacity,
                    "row_engine": self.row_engine,
                },
            )
        )
        assert self._expect("started")[1] is True

    def stop(self) -> None:
        self._conn.send(("stop", None))
        assert self._expect("stopped")[1] is False

    def writeback_timing(self) -> dict:
        self._conn.send(("writeback_timing", None))
        return self._expect("writeback_timing")[1]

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

    def mark_decode(self, request_id: int, pages: list[int], layer_index: int) -> int:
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

    def mark_layers(self, request_id: int, marks: list[tuple[int, list[int]]]) -> int:
        """Release warm pages of several layers in one engine call."""
        layers: list[int] = []
        offsets = [0]
        pages: list[int] = []
        for layer_index, layer_pages in marks:
            layers.append(layer_index)
            pages.extend(layer_pages)
            offsets.append(len(pages))
        self._conn.send(
            (
                "mark_layers",
                {
                    "request_id": request_id,
                    "layers": layers,
                    "offsets": offsets,
                    "pages": pages,
                },
            )
        )
        return self._expect("marked")[1]

    def request_rows(self, request_id: int) -> list[list[int]]:
        """The engine's current per-layer rows for one installed request."""
        self._conn.send(("request_rows", request_id))
        return self._expect("rows")[1]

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
    assert ext.persistent_ctas() == 3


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


# Three ids sharing one home slot of the 2048-slot request table, so linear
# probing places the second and third one and two slots past it.
COLLIDING_IDS = (9110, 9167, 9300)


def _request_table_home(request_id: int) -> int:
    """Host mirror of ``ukv_hash_request_id`` (splitmix64) mod the table size."""
    mask = (1 << 64) - 1
    x = request_id
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & mask
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & mask
    x ^= x >> 31
    return x % 2048


def test_removed_ids_do_not_cut_off_their_probe_run(ext):
    """Removing an id must keep the ids probed past it reachable.

    Emptying the removed slot used to end the probe run, so a fetch for a
    later id spun until UKV_FAULT_UNKNOWN_REQUEST_ID although it was still
    installed: 128 concurrent decode requests hit it as soon as the earliest
    ones finished. Removal now leaves a tombstone inside a run and reclaims
    tombstones only where the run ends.
    """
    assert len({_request_table_home(i) for i in COLLIDING_IDS}) == 1
    rows = dict(zip(COLLIDING_IDS, (BLOCK_ROWS[i] for i in REQUEST_IDS)))
    plan_pages = {
        request_id: PLAN_PAGES[PLAN_OFFSETS[i] : PLAN_OFFSETS[i + 1]]
        for i, request_id in enumerate(COLLIDING_IDS)
    }
    pool = pool_pattern(NUM_BLOCKS * FRAME_STRIDE_BYTES)
    head, middle, tail = COLLIDING_IDS
    engine = PeerFetchEngine(
        ext,
        0,
        pool_bytes=NUM_BLOCKS * FRAME_STRIDE_BYTES,
        capacity_pages=CAPACITY_PAGES,
        use_tma=False,
    )
    fetch_seq = 0

    def fetch(request_ids: tuple[int, ...]) -> None:
        nonlocal fetch_seq
        fetch_seq += 1
        offsets = [0]
        pages: list[int] = []
        for request_id in request_ids:
            pages.extend(plan_pages[request_id])
            offsets.append(len(pages))
        engine.arm_staging()
        engine.publish(
            fetch_seq=fetch_seq,
            layer_index=0,
            request_ids=request_ids,
            offsets=tuple(offsets),
            pages=tuple(pages),
        )
        state = engine.wait_completion(fetch_seq)
        assert state[2] == 0, f"fetch of {request_ids} faulted: {state}"
        _check_pages(
            engine,
            engine.staging_host(),
            pool,
            layer_index=0,
            request_ids=request_ids,
            offsets=tuple(offsets),
            pages=tuple(pages),
            block_rows=rows,
        )

    try:
        for request_id in COLLIDING_IDS:
            engine.install(request_id, rows[request_id])
        assert engine.remove(head) is True
        fetch((middle, tail))
        # The head's tombstone is reused, and the whole run is reachable again.
        engine.install(head, rows[head])
        fetch(COLLIDING_IDS)
        # A mid-run removal, then the run end: reclaiming the end walks back
        # over the middle tombstone without disturbing the head.
        assert engine.remove(middle) is True
        fetch((head, tail))
        assert engine.remove(tail) is True
        fetch((head,))
        engine.install(tail, rows[tail])
        fetch((head, tail))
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
    writeback_timing_capacity: int = 0,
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
        writeback_timing_capacity=writeback_timing_capacity,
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


@pytest.mark.parametrize("copy_mode", [0, 1, 2, 3, 4, 5, 6, 8])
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


@pytest.mark.parametrize("copy_mode", [0, 6, 8])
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


@pytest.mark.parametrize("entries", [300, None])
def test_writeback_one_descriptor_carries_hundreds_of_entries(
    ext, writeback_capable, entries
):
    """Every entry of a full descriptor commits its payload and row swap."""
    n = ext.writeback_max_entries() if entries is None else entries
    pages, layer = 2 * n, 1
    generator = torch.Generator().manual_seed(n)
    rows = tuple(
        tuple(torch.randperm(pages, generator=generator).tolist())
        for _ in WB_LAYER_OFFSETS
    )
    pool_bytes = pages * WB_FRAME_STRIDE_BYTES
    engine = PeerFetchEngine(
        ext,
        0,
        pool_bytes=pool_bytes,
        capacity_pages=2,
        payload_bytes=WB_PAYLOAD_BYTES,
        frame_stride_bytes=WB_FRAME_STRIDE_BYTES,
        destination_slot_bytes=WB_SLOT_BYTES,
        layer_offsets=WB_LAYER_OFFSETS,
        max_pages_per_request=pages,
        conserve_pool=True,
        writeback_slots=2,
        writeback_entries_per_descriptor=n,
        scratch_pages=n,
    )
    try:
        engine.install(WB_REQUEST_ID, rows, generation=7)
        assert engine.mark_decode(WB_REQUEST_ID, list(range(n)), layer) == n
        payloads = torch.randint(
            0, 256, (n, WB_PAYLOAD_BYTES), dtype=torch.uint8, generator=generator
        )
        scratch = engine.scratch.view(n, WB_SLOT_BYTES)
        scratch.fill_(CANARY)
        scratch[:, :WB_PAYLOAD_BYTES].copy_(payloads)
        torch.accelerator.synchronize()
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=layer,
            required_fetch_seq=0,
            writeback_seq=1,
            entries=[(WB_REQUEST_ID, 7, i, n + i, i) for i in range(n)],
        )
        row = engine.wait_writeback(0, 1)
        assert row[3] == 0, f"writeback fault {row[3]}/{row[4]}"
        assert engine.state()[2] == 0, "a clean writeback must not fault"

        expected = pool_pattern(pool_bytes).view(pages, WB_FRAME_STRIDE_BYTES)
        begin = WB_LAYER_OFFSETS[layer]
        for index in range(n):
            frame = expected[rows[layer][n + index]]
            frame[begin : begin + WB_PAYLOAD_BYTES] = payloads[index]
        assert torch.equal(engine.pool_read(0, pool_bytes), expected.view(-1))

        state, slot = _fetch_one(engine, fetch_seq=1, layer_index=layer, page=n - 1)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(slot[:WB_PAYLOAD_BYTES], payloads[n - 1])
        assert torch.all(slot[WB_PAYLOAD_BYTES:] == CANARY)
        state, _ = _fetch_one(engine, fetch_seq=2, layer_index=layer, page=pages - 1)
        assert state[2] == UKV_FAULT_ROW_OWNED_BY_DECODE, f"state {state}"
    finally:
        engine.close()


def _wide_writeback_engine(
    ext, pool_pages: int, entries: int, pages_per_request: int, timing: int = 0
) -> PeerFetchEngine:
    return PeerFetchEngine(
        ext,
        0,
        pool_bytes=pool_pages * WB_FRAME_STRIDE_BYTES,
        capacity_pages=2,
        payload_bytes=WB_PAYLOAD_BYTES,
        frame_stride_bytes=WB_FRAME_STRIDE_BYTES,
        destination_slot_bytes=WB_SLOT_BYTES,
        layer_offsets=WB_LAYER_OFFSETS,
        max_pages_per_request=pages_per_request,
        conserve_pool=True,
        writeback_slots=2,
        writeback_entries_per_descriptor=entries,
        scratch_pages=entries,
        writeback_timing_capacity=timing,
    )


def test_writeback_swap_back_within_one_descriptor(ext, writeback_capable):
    """A later entry validates against the rows an earlier entry swapped.

    The second entry evicts the page the first one admitted and re-admits the
    first one's victim, which only holds after the first swap: against the
    installed rows its victim is producer-owned.
    """
    engine = _conserve_engine(ext)
    try:
        _install_conserve(engine)
        engine.mark_decode(WB_REQUEST_ID, [2], layer_index=0)
        first, second = _scratch_payload(11), _scratch_payload(12)
        _write_scratch(engine, 0, first)
        _write_scratch(engine, 1, second)
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=0,
            required_fetch_seq=0,
            writeback_seq=1,
            entries=[(WB_REQUEST_ID, 0, 2, 5, 0), (WB_REQUEST_ID, 0, 5, 2, 1)],
        )
        row = engine.wait_writeback(0, 1)
        assert row[3] == 0, f"writeback fault {row[3]}/{row[4]}"
        block = WB_BLOCK_ROWS[0][5]
        frame = engine.pool_read(block * WB_FRAME_STRIDE_BYTES, WB_PAYLOAD_BYTES)
        assert torch.equal(frame, second)

        state, slot = _fetch_one(engine, fetch_seq=1, layer_index=0, page=5)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(slot[:WB_PAYLOAD_BYTES], second)
        state, _ = _fetch_one(engine, fetch_seq=2, layer_index=0, page=2)
        assert state[2] == UKV_FAULT_ROW_OWNED_BY_DECODE, f"state {state}"
    finally:
        engine.close()


def test_writeback_fault_commits_only_the_prefix(ext, writeback_capable):
    """Entries before a failing one commit; it and every later one do not.

    The failing entry sits past the first warp of entries and fails the
    ownership check: its victim was never released to decode.
    """
    n, bad, layer = 48, 37, 1
    pages = 2 * n
    generator = torch.Generator().manual_seed(n)
    rows = tuple(
        tuple(torch.randperm(pages, generator=generator).tolist())
        for _ in WB_LAYER_OFFSETS
    )
    engine = _wide_writeback_engine(ext, pages, n, pages, timing=4)
    try:
        engine.install(WB_REQUEST_ID, rows, generation=7)
        victims = [i for i in range(n) if i != bad]
        assert engine.mark_decode(WB_REQUEST_ID, victims, layer) == n - 1
        payloads = torch.randint(
            0, 256, (n, WB_PAYLOAD_BYTES), dtype=torch.uint8, generator=generator
        )
        scratch = engine.scratch.view(n, WB_SLOT_BYTES)
        scratch.fill_(CANARY)
        scratch[:, :WB_PAYLOAD_BYTES].copy_(payloads)
        torch.accelerator.synchronize()
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=layer,
            required_fetch_seq=0,
            writeback_seq=1,
            entries=[(WB_REQUEST_ID, 7, i, n + i, i) for i in range(n)],
        )
        row = engine.wait_writeback(0, 1)
        assert row[3] == UKV_FAULT_WRITEBACK_VALIDATION, f"row {row}"
        assert row[4] == (4 << 28) | rows[layer][bad], f"row {row}"

        pool_bytes = pages * WB_FRAME_STRIDE_BYTES
        expected = pool_pattern(pool_bytes).view(pages, WB_FRAME_STRIDE_BYTES)
        begin = WB_LAYER_OFFSETS[layer]
        for index in range(bad):
            frame = expected[rows[layer][n + index]]
            frame[begin : begin + WB_PAYLOAD_BYTES] = payloads[index]
        assert torch.equal(engine.pool_read(0, pool_bytes), expected.view(-1))

        engine.clear_fault()
        state, slot = _fetch_one(engine, fetch_seq=1, layer_index=layer, page=0)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(slot[:WB_PAYLOAD_BYTES], payloads[0])
        untouched = n + bad + 1
        state, slot = _fetch_one(engine, fetch_seq=2, layer_index=layer, page=untouched)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(
            slot[:WB_PAYLOAD_BYTES],
            expected[rows[layer][untouched], begin : begin + WB_PAYLOAD_BYTES],
        )

        engine.stop()
        timing = engine.writeback_timing()
        record = dict(zip(timing["columns"], timing["records"][0], strict=True))
        assert record["copied_entries"] == record["committed_entries"] == bad
        assert (record["fault_code"], record["fault_detail"]) == (row[3], row[4])
    finally:
        engine.close()


def test_writeback_interleaved_requests_commit_together(ext, writeback_capable):
    """Entries of two requests interleave in one descriptor and all commit."""
    n, layer = 12, 0
    pages = 2 * n
    generator = torch.Generator().manual_seed(n)
    request_ids = (WB_REQUEST_ID, WB_REQUEST_ID + 1)
    blocks = torch.randperm(2 * pages, generator=generator).tolist()
    rows = {
        request_id: (tuple(blocks[k * pages : (k + 1) * pages]),) * 2
        for k, request_id in enumerate(request_ids)
    }
    engine = _wide_writeback_engine(ext, 2 * pages, 2 * n, pages)
    try:
        for generation, request_id in enumerate(request_ids, 1):
            engine.install(request_id, rows[request_id], generation=generation)
            assert engine.mark_decode(request_id, list(range(n)), layer) == n
        payloads = torch.randint(
            0, 256, (2 * n, WB_PAYLOAD_BYTES), dtype=torch.uint8, generator=generator
        )
        scratch = engine.scratch.view(2 * n, WB_SLOT_BYTES)
        scratch[:, :WB_PAYLOAD_BYTES].copy_(payloads)
        torch.accelerator.synchronize()
        entries = [
            (request_id, generation, i, n + i, 2 * i + k)
            for i in range(n)
            for k, (generation, request_id) in enumerate(enumerate(request_ids, 1))
        ]
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=layer,
            required_fetch_seq=0,
            writeback_seq=1,
            entries=entries,
        )
        row = engine.wait_writeback(0, 1)
        assert row[3] == 0, f"writeback fault {row[3]}/{row[4]}"

        pool_bytes = 2 * pages * WB_FRAME_STRIDE_BYTES
        expected = pool_pattern(pool_bytes).view(2 * pages, WB_FRAME_STRIDE_BYTES)
        begin = WB_LAYER_OFFSETS[layer]
        for request_id, generation, _, incoming, scratch_page in entries:
            frame = expected[rows[request_id][layer][incoming]]
            frame[begin : begin + WB_PAYLOAD_BYTES] = payloads[scratch_page]
        assert torch.equal(engine.pool_read(0, pool_bytes), expected.view(-1))
        state, slot = _fetch_one(
            engine,
            fetch_seq=1,
            layer_index=layer,
            page=n - 1,
            request_id=request_ids[1],
        )
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(slot[:WB_PAYLOAD_BYTES], payloads[2 * n - 1])
    finally:
        engine.close()


def test_writeback_payloads_for_one_block_land_in_order(ext, writeback_capable):
    """Two entries whose incoming pages share a block leave the later payload."""
    rows = tuple(list(layer_rows) for layer_rows in WB_BLOCK_ROWS)
    rows[0][5] = rows[0][4]
    engine = _conserve_engine(ext)
    try:
        engine.install(WB_REQUEST_ID, tuple(map(tuple, rows)))
        engine.mark_decode(WB_REQUEST_ID, [2, 3], layer_index=0)
        first, second = _scratch_payload(13), _scratch_payload(14)
        _write_scratch(engine, 0, first)
        _write_scratch(engine, 1, second)
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=0,
            required_fetch_seq=0,
            writeback_seq=1,
            entries=[(WB_REQUEST_ID, 0, 2, 4, 0), (WB_REQUEST_ID, 0, 3, 5, 1)],
        )
        row = engine.wait_writeback(0, 1)
        assert row[3] == 0, f"writeback fault {row[3]}/{row[4]}"
        frame = engine.pool_read(rows[0][4] * WB_FRAME_STRIDE_BYTES, WB_PAYLOAD_BYTES)
        assert torch.equal(frame, second)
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

            state, slot = _fetch_one(engine, fetch_seq=seq, layer_index=0, page=victim)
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
        assert torch.equal(slot[:WB_PAYLOAD_BYTES], _pool_frame(0, WB_BLOCK_ROWS[0][5]))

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
        assert torch.equal(slot[:WB_PAYLOAD_BYTES], _pool_frame(1, WB_BLOCK_ROWS[1][2]))

        state, slot = _fetch_one(engine, fetch_seq=3, layer_index=1, page=5)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(slot[:WB_PAYLOAD_BYTES], _pool_frame(1, WB_BLOCK_ROWS[1][5]))
        assert engine.state()[2] == 0, "layer-1 fetches must not fault"
    finally:
        engine.close()


def test_writeback_ring_entry_names_the_overwritten_layer(ext, writeback_capable):
    """The ring reports which layer's slot was overwritten, not just the block."""
    from vllm.v1.unified_kv.peer_fetch import decode_swapped_ring_entry

    engine = _conserve_engine(ext, swapped_ring_capacity=4)
    try:
        _install_conserve(engine)
        engine.mark_decode(WB_REQUEST_ID, [2], layer_index=1)
        _write_scratch(engine, 0, _scratch_payload(7))
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=1,
            required_fetch_seq=0,
            writeback_seq=1,
            entries=[(WB_REQUEST_ID, 0, 2, 5, 0)],
        )
        row = engine.wait_writeback(0, 1)
        assert row[3] == 0, f"writeback fault {row[3]}/{row[4]}"

        entry = engine.swapped_ring.cpu().tolist()[3]
        assert decode_swapped_ring_entry(entry) == (1, WB_BLOCK_ROWS[1][5])
    finally:
        engine.close()


def test_request_rows_follow_warm_marks_and_writeback_swaps(ext, writeback_capable):
    """The row read-back reports exactly what the fetch side would resolve."""
    engine = _conserve_engine(ext)
    try:
        _install_conserve(engine)
        assert engine.request_rows(WB_REQUEST_ID) == [list(r) for r in WB_BLOCK_ROWS]

        engine.mark_decode(WB_REQUEST_ID, [2], layer_index=1)
        _write_scratch(engine, 0, _scratch_payload(8))
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=1,
            required_fetch_seq=0,
            writeback_seq=1,
            entries=[(WB_REQUEST_ID, 0, 2, 5, 0)],
        )
        row = engine.wait_writeback(0, 1)
        assert row[3] == 0, f"writeback fault {row[3]}/{row[4]}"

        expected = [list(r) for r in WB_BLOCK_ROWS]
        expected[1][2] = WB_BLOCK_ROWS[1][5]
        expected[1][5] = -2
        assert engine.request_rows(WB_REQUEST_ID) == expected
    finally:
        engine.close()


@pytest.mark.parametrize(
    "payload_bytes,slot_bytes,layer_offset",
    [
        pytest.param(2048 + tail, 4096, 32, id=f"aligned-tail-{tail}")
        for tail in range(16)
    ]
    + [
        pytest.param(2051, 4097, 32, id="source-unaligned"),
        pytest.param(2051, 4096, 33, id="destination-unaligned"),
        pytest.param(2051, 4097, 33, id="both-unaligned"),
        pytest.param(15, 4096, 32, id="tail-only"),
    ],
)
def test_writeback_payload_alignment_and_tail(
    ext, writeback_capable, payload_bytes, slot_bytes, layer_offset
):
    """Write only the payload, including unaligned addresses and vector tails."""
    engine = PeerFetchEngine(
        ext,
        0,
        pool_bytes=WB_POOL_BYTES,
        capacity_pages=WB_NUM_PAGES,
        payload_bytes=payload_bytes,
        frame_stride_bytes=WB_FRAME_STRIDE_BYTES,
        destination_slot_bytes=slot_bytes,
        layer_offsets=(layer_offset, WB_LAYER_OFFSETS[1]),
        use_tma=False,
        max_requests=8,
        max_pages_per_request=WB_NUM_PAGES,
        conserve_pool=True,
        writeback_slots=4,
        writeback_entries_per_descriptor=4,
        scratch_pages=4,
    )
    try:
        engine.pool_fill(CANARY)
        _install_conserve(engine)
        engine.mark_decode(WB_REQUEST_ID, [2], layer_index=0)
        generator = torch.Generator().manual_seed(7)
        payload = torch.randint(
            0, 256, (payload_bytes,), dtype=torch.uint8, generator=generator
        )
        payload.masked_fill_(payload == CANARY, CANARY ^ 0xFF)
        scratch_before = torch.full_like(engine.scratch, CANARY ^ 0xFF, device="cpu")
        scratch_before[slot_bytes : slot_bytes + payload_bytes] = payload
        engine.scratch.copy_(scratch_before)
        torch.cuda.current_stream(engine.device).synchronize()
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=0,
            required_fetch_seq=0,
            writeback_seq=1,
            entries=[(WB_REQUEST_ID, 0, 2, 5, 1)],
        )
        row = engine.wait_writeback(0, 1)
        assert row == [0, 1, 1, 0, 0, 0, 0]
        assert engine.state()[2] == 0
        begin = WB_BLOCK_ROWS[0][5] * WB_FRAME_STRIDE_BYTES + layer_offset
        expected = torch.full((WB_POOL_BYTES,), CANARY, dtype=torch.uint8)
        expected[begin : begin + payload_bytes] = payload
        assert torch.equal(engine.pool_read(0, WB_POOL_BYTES), expected)
        assert torch.equal(engine.scratch.cpu(), scratch_before)
    finally:
        engine.close()


@pytest.mark.parametrize("capacity", [0, 1, 8])
def test_writeback_timing_records_phases(ext, writeback_capable, capacity):
    engine = _conserve_engine(ext, writeback_timing_capacity=capacity)
    try:
        _install_conserve(engine)
        engine.mark_decode(WB_REQUEST_ID, [2, 3, 4], layer_index=0)
        initial = engine.writeback_timing()
        assert initial["records"] == [] and initial["final"] is False
        payload = _scratch_payload(7)
        for sequence, (victim, incoming) in enumerate(zip((2, 3, 4), (5, 6, 7)), 1):
            _write_scratch(engine, 0, payload)
            engine.publish_writeback(
                descriptor_slot=0,
                layer_index=0,
                required_fetch_seq=0,
                writeback_seq=sequence,
                entries=[(WB_REQUEST_ID, 0, victim, incoming, 0)],
            )
            assert engine.wait_writeback(0, sequence)[3:5] == [0, 0]
            offset = WB_BLOCK_ROWS[0][incoming] * WB_FRAME_STRIDE_BYTES
            assert torch.equal(engine.pool_read(offset, WB_PAYLOAD_BYTES), payload)
        deadline = time.monotonic() + 1.0
        while True:
            live = engine.writeback_timing()
            if len(live["records"]) == min(3, capacity):
                break
            assert time.monotonic() < deadline
            time.sleep(0.001)
        assert live["final"] is False
        engine.stop()
        result = engine.writeback_timing()
        assert result["records"] == live["records"]
        assert result["enabled"] is bool(capacity)
        assert result["final"] is True
        assert result["capacity"] == capacity
        assert result["payload_bytes"] == WB_PAYLOAD_BYTES
        assert result["observed"] == (3 if capacity else 0)
        assert result["dropped"] == (max(0, 3 - capacity) if capacity else 0)
        rows = [
            dict(zip(result["columns"], row, strict=True)) for row in result["records"]
        ]
        assert len(rows) == min(3, capacity)
        for sequence, row in enumerate(rows, 1):
            assert row["descriptor_slot"] == 0 and row["writeback_seq"] == sequence
            assert row["entry_count"] == row["copied_entries"] == 1
            assert row["committed_entries"] == 1
            assert row["fault_code"] == row["fault_detail"] == 0
            assert row["fetch_wait_checks"] == row["fetch_wait_begin_ns"] == 0
            assert 0 < row["first_seen_ns"] <= row["work_begin_ns"] < row["done_ns"]
            phases = [
                row[name]
                for name in ("validation_ns", "copy_ns", "metadata_ns", "ack_ns")
            ]
            assert all(value > 0 for value in phases)
            assert sum(phases) <= row["done_ns"] - row["work_begin_ns"]
        engine.stop()
        assert engine.writeback_timing() == result
    finally:
        engine.close()


def test_writeback_timing_wait_and_incomplete(ext, writeback_capable):
    engine = _conserve_engine(ext, writeback_timing_capacity=8)
    try:
        _install_conserve(engine)
        engine.mark_decode(WB_REQUEST_ID, [2, 3], layer_index=0)
        _write_scratch(engine, 0, _scratch_payload(4))
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=0,
            required_fetch_seq=1,
            writeback_seq=1,
            entries=[(WB_REQUEST_ID, 0, 2, 5, 0)],
        )
        time.sleep(0.05)
        assert engine.read_writeback()[0][0] == 1
        assert _fetch_one(engine, fetch_seq=1, layer_index=0, page=0)[0][2] == 0
        assert engine.wait_writeback(0, 1)[3] == 0
        engine.publish_writeback(
            descriptor_slot=1,
            layer_index=0,
            required_fetch_seq=2,
            writeback_seq=2,
            entries=[(WB_REQUEST_ID, 0, 3, 6, 0)],
        )
        time.sleep(0.05)
        assert engine.read_writeback()[1][0] == 1
        live = engine.writeback_timing()
        assert live["final"] is False and len(live["records"]) == 1
        engine.stop()
        result = engine.writeback_timing()
        rows = [
            dict(zip(result["columns"], row, strict=True)) for row in result["records"]
        ]
        assert result["observed"] == 2 and result["dropped"] == 0
        complete, pending = rows
        assert complete["fetch_wait_checks"] > 0
        assert complete["first_pending_fetch_seq"] == 0
        assert (
            complete["first_seen_ns"]
            <= complete["fetch_wait_begin_ns"]
            < complete["work_begin_ns"]
            < complete["done_ns"]
        )
        assert pending["writeback_seq"] == 2 and pending["descriptor_slot"] == 1
        assert pending["first_pending_fetch_seq"] == 1
        assert pending["fetch_wait_checks"] > 0 and pending["fetch_wait_begin_ns"] > 0
        assert pending["work_begin_ns"] == pending["done_ns"] == 0
        assert pending["copied_entries"] == pending["committed_entries"] == 0
    finally:
        engine.close()


def test_writeback_timing_records_fault(ext, writeback_capable):
    engine = _conserve_engine(ext, writeback_timing_capacity=8)
    try:
        _install_conserve(engine, generation=1)
        engine.mark_decode(WB_REQUEST_ID, [2], layer_index=0)
        _write_scratch(engine, 0, _scratch_payload(3))
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=0,
            required_fetch_seq=0,
            writeback_seq=1,
            entries=[(WB_REQUEST_ID, 0, 2, 5, 0)],
        )
        ack = engine.wait_writeback(0, 1)
        assert ack[3] != 0
        engine.stop()
        result = engine.writeback_timing()
        row = dict(zip(result["columns"], result["records"][0], strict=True))
        assert row["fault_code"] == ack[3] and row["fault_detail"] == ack[4]
        assert row["validation_ns"] > 0 and row["ack_ns"] > 0
        assert row["copy_ns"] == row["metadata_ns"] == 0
        assert row["copied_entries"] == row["committed_entries"] == 0
    finally:
        engine.close()


@pytest.mark.parametrize("capacity", [-1, 65537])
def test_writeback_timing_rejects_capacity(ext, writeback_capable, capacity):
    with pytest.raises(RuntimeError, match="timing capacity must be"):
        _conserve_engine(ext, writeback_timing_capacity=capacity)


def test_writeback_timing_export(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import unified_kv_mps_worker

    monkeypatch.delenv("UNIFIED_KV_WRITEBACK_TIMING_DIR", raising=False)
    assert unified_kv_mps_worker._writeback_timing_options() == {}
    unified_kv_mps_worker._dump_writeback_timing(SimpleNamespace())
    monkeypatch.setenv("UNIFIED_KV_WRITEBACK_TIMING_DIR", str(tmp_path))
    monkeypatch.delenv("UNIFIED_KV_WRITEBACK_TIMING_CAPACITY", raising=False)
    assert unified_kv_mps_worker._writeback_timing_options() == {
        "writeback_timing_capacity": 65536
    }
    ext = SimpleNamespace(
        prefill_writeback_timing=lambda: {
            "prefill_device": 0,
            "decode_device": 4,
            "enabled": True,
            "records": [],
        }
    )
    unified_kv_mps_worker._dump_writeback_timing(ext)
    unified_kv_mps_worker._dump_writeback_timing(ext)
    paths = list(tmp_path.glob("prefill-0-decode-4-*.json"))
    assert len(paths) == 1
    assert not list(tmp_path.glob("*.tmp"))
    assert json.loads(paths[0].read_text())["enabled"] is True


@pytest.mark.parametrize("capacity", ["0", "-1", "65537", "invalid"])
def test_writeback_timing_rejects_environment(monkeypatch, tmp_path, capacity):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import unified_kv_mps_worker

    monkeypatch.setenv("UNIFIED_KV_WRITEBACK_TIMING_DIR", str(tmp_path))
    monkeypatch.setenv("UNIFIED_KV_WRITEBACK_TIMING_CAPACITY", capacity)
    with pytest.raises(ValueError):
        unified_kv_mps_worker._writeback_timing_options()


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
        assert torch.equal(slot[:WB_PAYLOAD_BYTES], _pool_frame(1, WB_BLOCK_ROWS[1][3]))

        state, _ = _fetch_one(engine, fetch_seq=2, layer_index=0, page=3)
        assert state[2] == UKV_FAULT_ROW_OWNED_BY_DECODE, f"state {state}"
    finally:
        engine.close()


def test_mark_pages_decode_layers_matches_per_layer_marks(ext, writeback_capable):
    """One multi-layer mark publishes what the per-layer marks would.

    The published rows keep even epochs, so a writeback can still use a
    marked row as its victim.
    """
    engine = _conserve_engine(ext)
    try:
        _install_conserve(engine)
        assert engine.mark_layers(WB_REQUEST_ID, [(0, [1, 3]), (1, [2, 3, 6])]) == 5
        expected = [list(r) for r in WB_BLOCK_ROWS]
        for layer_index, page in ((0, 1), (0, 3), (1, 2), (1, 3), (1, 6)):
            expected[layer_index][page] = -2
        assert engine.request_rows(WB_REQUEST_ID) == expected

        _write_scratch(engine, 0, _scratch_payload(8))
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=1,
            required_fetch_seq=0,
            writeback_seq=1,
            entries=[(WB_REQUEST_ID, 0, 2, 5, 0)],
        )
        row = engine.wait_writeback(0, 1)
        assert row[3] == 0, f"writeback fault {row[3]}/{row[4]}"
        expected[1][2] = WB_BLOCK_ROWS[1][5]
        expected[1][5] = -2
        assert engine.request_rows(WB_REQUEST_ID) == expected

        state, slot = _fetch_one(engine, fetch_seq=1, layer_index=1, page=1)
        assert state[2] == 0, f"fault {state[2]}/{state[3]}"
        assert torch.equal(slot[:WB_PAYLOAD_BYTES], _pool_frame(1, WB_BLOCK_ROWS[1][1]))
        state, _ = _fetch_one(engine, fetch_seq=2, layer_index=0, page=3)
        assert state[2] == UKV_FAULT_ROW_OWNED_BY_DECODE, f"state {state}"
    finally:
        engine.close()


@pytest.mark.parametrize(
    "marks,error",
    [
        ([(0, [4, 2]), (1, [5])], "not producer-owned"),
        ([(0, [4]), (1, [5, 5])], "marked twice"),
        ([(0, [4]), (1, [WB_NUM_PAGES])], "outside the request"),
        ([(0, [4]), (2, [5])], "valid layer_index"),
    ],
)
def test_mark_pages_decode_layers_rejects_without_publishing(ext, marks, error):
    """A rejected multi-layer mark leaves every row with the producer."""
    engine = _conserve_engine(ext, writeback=False)
    try:
        _install_conserve(engine)
        engine.mark_decode(WB_REQUEST_ID, [2], layer_index=0)
        before = engine.request_rows(WB_REQUEST_ID)
        with pytest.raises(RuntimeError, match=error):
            engine.mark_layers(WB_REQUEST_ID, marks)
        assert engine.request_rows(WB_REQUEST_ID) == before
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
        lambda name="group_pages_waiter_address": getattr(ext, name)(),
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
        batch = SimpleNamespace(
            req_id_to_index={request_id: 0},
            block_table=[table],
            sync_parked_block_ids=lambda request: None,
        )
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
                # Just enough state for the real selected-descriptor read.
                self._ext = ext
                self._device = 0
                self._writeback_enabled = True
                self._writeback_descriptor_slots = engine.writeback_slots
                self._writeback_descriptor_ptr = engine.descriptor_ptr
                self._writeback_status_pinned = None
                self._writeback_status_stream = None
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

        def assert_published():
            # The D-side flip is applied at descriptor-publish time; the
            # producer completion only confirms and releases the scratch.
            committed = row.copy()
            committed[victim], committed[incoming] = -1, 0
            assert request.block_ids == [committed]
            assert cpu_table.tolist() == [committed] and gpu_table.cpu().tolist() == [
                committed
            ]
            state = lru.debug_state(request_id, generation, layer, 0)
            assert state["version"] == 1 and state["row_snapshot"] == committed
            assert state["logical_to_block"] == {incoming: 0, WB_NUM_PAGES - 1: 1}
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
        assert_published()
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
        assert_published()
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


@contextlib.contextmanager
def _s2_native_writeback_engine(ext, *, capacity=2, completions=4):
    from types import SimpleNamespace

    from vllm.v1.unified_kv.worker_lru import cpp_worker_lru_module

    cpp = cpp_worker_lru_module()
    if cpp is None or not hasattr(cpp.WritebackWorker, "bind_ledger"):
        pytest.skip("private S2 writeback extension not built")
    engine = _conserve_engine(ext)
    worker = None
    state = SimpleNamespace(expected_error=None)
    try:
        _install_conserve(engine, generation=7)
        engine.staging.fill_(CANARY)
        engine.scratch.fill_(CANARY)
        torch.cuda.current_stream().synchronize()
        lru = cpp.WorkerLru(protected_sink_pages=0)
        worker = cpp.WritebackWorker(lru, 0, capacity=capacity)
        descriptor = ext.view_bytes(engine.descriptor_ptr, engine.descriptor_bytes, 0)
        scratch = engine.scratch.view(4, WB_SLOT_BYTES)[:, None, :WB_PAYLOAD_BYTES]
        ledger = cpp.WritebackLedger(
            scratch,
            engine.descriptor_ptr,
            engine.writeback_slots,
            engine.writeback_entries_per_descriptor,
            task_capacity=capacity,
            completion_capacity=completions,
        )
        ledger.activate({f"s2-layer-{index}": index for index in (0, 1)})
        worker.bind_ledger(ledger, descriptor)
        state.cpp, state.engine, state.worker = cpp, engine, worker
        state.ledger, state.lru = ledger, lru
        # The raw IPC allocations belong to engine, not its from_blob views.
        yield state
    finally:
        engine.stop()
        if worker is not None:
            if state.expected_error is None:
                worker.close(timeout_s=5, remote_stopped=True)
            else:
                with pytest.raises(RuntimeError, match=state.expected_error):
                    worker.close(timeout_s=5, remote_stopped=True)
            assert worker.local_quiescent
        engine.close()


def _s2_fetch_into(engine, *, page, seq, slot, layer):
    engine.write_payload(
        fetch_seq=seq,
        layer_index=layer,
        request_ids=(WB_REQUEST_ID,),
        offsets=(0, 1),
        pages=(page,),
    )
    engine.request[12:16].copy_(
        torch.tensor([slot], dtype=torch.int32).view(torch.uint8)
    )
    engine.control[:4].copy_(torch.tensor([1], dtype=torch.int32).view(torch.uint8))
    torch.cuda.current_stream().synchronize()
    assert engine.wait_completion(seq) == [0, seq, 0, 0]


def _s2_exchange_case(state, layer, *, generation=7, compact=True):
    from types import SimpleNamespace

    cpp, engine = state.cpp, state.engine
    spec = cpp.WritebackTaskSpec()
    spec.layer_name = f"s2-layer-{layer}"
    spec.request_ids = ["s2-exchange"]
    spec.request_generations = [generation]
    spec.producer_ids = [WB_REQUEST_ID]
    spec.row_indices = [0]
    spec.row_lens = [WB_NUM_PAGES]
    spec.table_cpu = torch.tensor(
        [[-1, -1, 0, -1, -1, -1, -1, 1]], dtype=torch.int32, pin_memory=True
    )
    storage = torch.full((2, WB_SLOT_BYTES), CANARY, dtype=torch.uint8, device="cuda")
    spec.persistent_cache = storage[:, None, :WB_PAYLOAD_BYTES]
    spec.persistent_cache[0, 0].copy_(_pool_frame(layer, WB_BLOCK_ROWS[layer][2]))
    spec.source_cache = engine.staging.view(WB_NUM_PAGES, WB_SLOT_BYTES)[
        :, None, :WB_PAYLOAD_BYTES
    ]
    spec.staging_slot_base = 4 + layer * 2
    spec.staging_slot_count = 1
    spec.compact_slots = compact
    return SimpleNamespace(
        spec=spec, table_gpu=spec.table_cpu.cuda(), storage=storage, layer=layer
    )


def _s2_exchange_plan(state, case, incoming, step):
    spec, cpp = case.spec, state.cpp
    plans = state.lru.admit_plan(
        spec.layer_name,
        0,
        spec.request_ids,
        spec.request_generations,
        [WB_NUM_PAGES * 16],
        [step],
        spec.table_cpu.tolist(),
        [[WB_NUM_PAGES - 1]],
        [[incoming]],
        16,
        True,
    )
    (plan,) = plans
    assert len(plan.remaps) == 1 and not plan.fallback
    return [
        cpp.AdmitPlanResult(
            plan.request_id,
            plan.request_generation,
            plan.access_step,
            plan.remaps,
            plan.fallback,
            0,
            WB_NUM_PAGES,
        )
    ]


def _s2_submit_exchange(state, case, plans):
    slots = [] if case.spec.compact_slots else [case.spec.staging_slot_base]
    return state.worker.submit_native(
        case.spec,
        plans,
        case.table_gpu,
        torch.cuda.current_stream().cuda_stream,
        absolute_source_slots=slots,
    )


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("compact", [False, True])
def test_s2_native_tail_ack_recycles_without_python_reap(
    ext, writeback_capable, layer, compact
):
    """A real producer retires repeated capacity-one jobs while Python holds GIL."""
    with _s2_native_writeback_engine(ext, capacity=1, completions=1) as state:
        case = _s2_exchange_case(state, layer, compact=compact)
        engine, worker, ledger = state.engine, state.worker, state.ledger
        assert engine.mark_decode(WB_REQUEST_ID, [2], layer) == 1
        expected_pool = pool_pattern(WB_POOL_BYTES)
        exchanged_frame = (
            WB_BLOCK_ROWS[layer][5] * WB_FRAME_STRIDE_BYTES + WB_LAYER_OFFSETS[layer]
        )
        victim, incoming = 2, 5
        for seq in range(1, 7):
            _s2_fetch_into(
                engine,
                page=incoming,
                seq=seq,
                slot=case.spec.staging_slot_base,
                layer=layer,
            )
            incoming_bytes = case.spec.source_cache[case.spec.staging_slot_base].cpu()
            victim_bytes = case.spec.persistent_cache[0].cpu()
            case.spec.required_fetch_seq = seq
            plans = _s2_exchange_plan(state, case, incoming, seq)
            worker.pause_for_test(True)
            submission = _s2_submit_exchange(state, case, plans)
            assert submission.status == "accepted"
            assert ledger.snapshot().queued_jobs == 1
            # This native wait neither queries CUDA nor calls Python reap/poll.
            worker.wait_native_holding_gil_for_test(submission.ticket, timeout_s=5)
            snapshot = ledger.snapshot()
            assert snapshot.metrics["pending"] == 0
            assert snapshot.metrics["committed"] == seq
            assert snapshot.free_scratch_slots == 4 and not snapshot.descriptors
            assert snapshot.execution_slots == 0 and snapshot.unreplayed_records == 1
            assert snapshot.has_inflight and snapshot.pending_request_ids == {
                "s2-exchange"
            }
            (result,) = ledger.results()
            assert result.terminal and result.writeback_seq == seq
            assert result.scratch_slots == [0]
            assert torch.equal(case.spec.persistent_cache[0].cpu(), incoming_bytes)
            assert torch.equal(engine.scratch[:WB_PAYLOAD_BYTES].cpu(), victim_bytes[0])
            assert torch.all(case.storage[:, WB_PAYLOAD_BYTES:].cpu() == CANARY)
            scratch_host = engine.scratch.cpu().view(4, WB_SLOT_BYTES)
            assert torch.all(scratch_host[:, WB_PAYLOAD_BYTES:] == CANARY)
            assert torch.equal(case.table_gpu.cpu(), case.spec.table_cpu)
            assert case.spec.table_cpu[0, victim] == -1
            assert case.spec.table_cpu[0, incoming] == 0
            expected_pool[exchanged_frame : exchanged_frame + WB_PAYLOAD_BYTES] = (
                victim_bytes[0]
            )
            assert torch.equal(engine.pool_read(0, WB_POOL_BYTES), expected_pool)
            # Result capacity is independent from the returned execution/scratch slots.
            next_plans = _s2_exchange_plan(state, case, victim, seq + 1)
            rejected = _s2_submit_exchange(state, case, next_plans)
            assert rejected.status == "replay_required"
            ledger.confirm_result(result.order, 1, 1, terminal_consumed=True)
            assert not ledger.snapshot().has_inflight
            victim, incoming = incoming, victim


def test_s2_native_delayed_ack_does_not_block_other_publication(ext, writeback_capable):
    """A fetch-sequence gate delays one real ACK, not the execution thread."""
    with _s2_native_writeback_engine(ext) as state:
        engine, worker, ledger = state.engine, state.worker, state.ledger
        first, second = [_s2_exchange_case(state, layer) for layer in (0, 1)]
        for case in (first, second):
            assert engine.mark_decode(WB_REQUEST_ID, [2], case.layer) == 1
            _s2_fetch_into(
                engine,
                page=5,
                seq=case.layer + 1,
                slot=case.spec.staging_slot_base,
                layer=case.layer,
            )
        first.spec.required_fetch_seq = 3
        second.spec.required_fetch_seq = 2
        a = _s2_submit_exchange(state, first, _s2_exchange_plan(state, first, 5, 1))
        assert a.status == "accepted"
        worker.wait_native(a.ticket, phase="gpu_retired", timeout_s=5)
        assert not ledger.task_state(a.ticket)["ack"]
        worker.pause_for_test(True)
        b = _s2_submit_exchange(state, second, _s2_exchange_plan(state, second, 5, 1))
        assert b.status == "accepted"
        worker.wait_native_holding_gil_for_test(b.ticket, timeout_s=5)
        assert not ledger.task_state(a.ticket)["ack"]
        assert ledger.task_state(b.ticket)["terminal"]
        assert ledger.snapshot().metrics["pending"] == 1
        assert len(ledger.results()) == 2
        _s2_fetch_into(engine, page=7, seq=3, slot=7, layer=0)
        worker.wait_native_holding_gil_for_test(a.ticket, timeout_s=5)
        assert ledger.snapshot().free_scratch_slots == 4
        for result in ledger.results():
            ledger.confirm_result(result.order, 1, 1, terminal_consumed=True)
        assert not ledger.snapshot().has_inflight


def test_s2_native_real_ack_can_precede_host_completion(ext, writeback_capable):
    with _s2_native_writeback_engine(ext) as state:
        case = _s2_exchange_case(state, 0)
        engine, worker, ledger = state.engine, state.worker, state.ledger
        assert engine.mark_decode(WB_REQUEST_ID, [2], 0) == 1
        _s2_fetch_into(engine, page=5, seq=1, slot=4, layer=0)
        case.spec.required_fetch_seq = 1
        worker.pause_host_completion_for_test(True)
        plans = _s2_exchange_plan(state, case, 5, 1)
        submission = _s2_submit_exchange(state, case, plans)
        assert submission.status == "accepted"
        try:
            worker.wait_native_holding_gil_for_test(
                submission.ticket, phase="ack", timeout_s=5
            )
            progress = ledger.task_state(submission.ticket)
            assert progress["ack"] and not progress["host_enqueued"]
            assert not progress["resources_released"]
            assert ledger.snapshot().metrics["pending"] == 1
        finally:
            worker.pause_host_completion_for_test(False)
        worker.wait_native_holding_gil_for_test(submission.ticket, timeout_s=5)
        (result,) = ledger.results()
        assert result.terminal and ledger.snapshot().free_scratch_slots == 4
        ledger.confirm_result(result.order, 1, 1, terminal_consumed=True)


def test_s2_native_real_producer_fault_preserves_resources(ext, writeback_capable):
    with _s2_native_writeback_engine(ext) as state:
        case = _s2_exchange_case(state, 0, generation=8)
        engine, worker, ledger = state.engine, state.worker, state.ledger
        assert engine.mark_decode(WB_REQUEST_ID, [2], 0) == 1
        _s2_fetch_into(engine, page=5, seq=1, slot=4, layer=0)
        case.spec.required_fetch_seq = 1
        plans = _s2_exchange_plan(state, case, 5, 1)
        worker.pause_for_test(True)
        submission = _s2_submit_exchange(state, case, plans)
        assert submission.status == "accepted"
        state.expected_error = "ACK mismatch or fault"
        with pytest.raises(RuntimeError, match=state.expected_error):
            worker.wait_native_holding_gil_for_test(submission.ticket, timeout_s=5)
        snapshot = ledger.snapshot()
        assert snapshot.failure and snapshot.metrics["pending"] == 1
        assert snapshot.free_scratch_slots == 3 and snapshot.descriptors == {(0, 1): 1}
        assert snapshot.has_inflight and len(snapshot.pins) == 2
        assert ledger.results() and not ledger.results()[0].terminal
        with pytest.raises(RuntimeError, match=state.expected_error):
            _s2_submit_exchange(state, case, plans)


def test_writeback_selected_read_matches_full_table(ext, writeback_capable):
    """The pinned selected-slot header read must equal the full table read.

    read_writeback_descriptors_selected parses the 48-byte descriptor header
    at fixed offsets; this pins that layout against the extension's own
    field-by-field emission for completed, pending, and empty slots.
    """
    from vllm.v1.unified_kv.peer_fetch import PeerFetchSession

    class SelectedReadSession(PeerFetchSession):
        """Just enough state to run the real selected-descriptor read."""

        def __init__(self):
            self._ext = ext
            self._device = 0
            self._writeback_enabled = True
            self._writeback_descriptor_slots = engine.writeback_slots
            self._writeback_descriptor_ptr = engine.descriptor_ptr
            self._writeback_status_pinned = None
            self._writeback_status_stream = None

    engine = _conserve_engine(ext)
    try:
        _install_conserve(engine)
        engine.mark_decode(WB_REQUEST_ID, [2], layer_index=0)
        _write_scratch(engine, 0, _scratch_payload(5))
        engine.publish_writeback(
            descriptor_slot=0,
            layer_index=0,
            required_fetch_seq=0,
            writeback_seq=1,
            entries=[(WB_REQUEST_ID, 0, 2, 5, 0)],
        )
        completed = engine.wait_writeback(0, 1)
        assert completed[3] == 0, f"writeback fault {completed}"
        # Slot 1 stays pending: its gate waits for a fetch that never runs.
        engine.publish_writeback(
            descriptor_slot=1,
            layer_index=1,
            required_fetch_seq=5,
            writeback_seq=2,
            entries=[(WB_REQUEST_ID, 0, 3, 6, 1)],
        )
        session = SelectedReadSession()
        full = engine.read_writeback()
        selected = session.read_writeback_descriptors_selected(
            (0, 1, engine.writeback_slots - 1)
        )
        for slot in (0, 1, engine.writeback_slots - 1):
            assert selected[slot] == tuple(full[slot]), f"slot {slot} mismatch"
        assert selected[0][0] == 0 and selected[0][2] == 1
        assert selected[1][0] != 0 or selected[1][2] < 2
        assert session.read_writeback_descriptors_selected(()) == {}
        with pytest.raises(IndexError, match="slot out of range"):
            session.read_writeback_descriptors_selected((engine.writeback_slots,))
    finally:
        engine.close()


@contextlib.contextmanager
def _s3_native_writeback_planner(ext, state):
    if not hasattr(state.cpp.AdmissionWorker, "submit_writeback"):
        pytest.skip("private S3 writeback extension not built")
    planner = state.cpp.AdmissionWorker(state.lru, 0, ext.group_pages_waiter_address())
    unarmed = {}
    try:
        yield planner, unarmed
    finally:
        try:
            for ticket in unarmed.values():
                state.worker.cancel_native(
                    ticket, torch.cuda.current_stream().cuda_stream
                )
        finally:
            try:
                planner.pause_plans_for_test(False)
                state.worker.pause_for_test(False)
                state.worker.pause_host_completion_for_test(False)
            finally:
                # The enclosing S2 context still owns all IPC allocations.
                planner.shutdown()


def _s3_exchange_inputs(state, case, incoming, step):
    plan = state.cpp.WritebackPlanSpec()
    plan.page_ids = torch.tensor([[WB_NUM_PAGES - 1]], dtype=torch.int32, device="cuda")
    plan.remote_pages = torch.tensor([[incoming]], dtype=torch.int32, device="cuda")
    plan.token_to_req = torch.tensor([0], dtype=torch.int32, device="cuda")
    plan.is_valid = torch.tensor([True], dtype=torch.bool, device="cuda")
    plan.num_requests = 1
    plan.request_ordinals = [0]
    plan.prompt_lens = [WB_NUM_PAGES * 16]
    plan.access_steps = [step]
    plan.tokens_per_page = 16
    plan.staging_partition = case.layer
    return plan


@pytest.mark.parametrize("layer", [0, 1])
def test_s3_native_tail_ack_recycles_without_python_reap(ext, writeback_capable, layer):
    """Native planning and real ACK retirement recycle both capacity-one rings."""
    with _s2_native_writeback_engine(ext, capacity=1, completions=1) as state:
        case = _s2_exchange_case(state, layer)
        engine, worker, ledger = state.engine, state.worker, state.ledger
        stream = torch.cuda.current_stream()
        assert engine.mark_decode(WB_REQUEST_ID, [2], layer) == 1
        expected_pool = pool_pattern(WB_POOL_BYTES)
        expected_staging = torch.full(
            (WB_NUM_PAGES, WB_SLOT_BYTES), CANARY, dtype=torch.uint8
        )
        expected_storage = case.storage.cpu()
        expected_scratch = torch.full((4, WB_SLOT_BYTES), CANARY, dtype=torch.uint8)
        expected_table = case.spec.table_cpu.clone()
        exchanged_frame = (
            WB_BLOCK_ROWS[layer][5] * WB_FRAME_STRIDE_BYTES + WB_LAYER_OFFSETS[layer]
        )
        victim, incoming = 2, 5
        with _s3_native_writeback_planner(ext, state) as (planner, unarmed):
            for seq in range(1, 7):
                _s2_fetch_into(
                    engine,
                    page=incoming,
                    seq=seq,
                    slot=case.spec.staging_slot_base,
                    layer=layer,
                )
                incoming_bytes = expected_pool[
                    exchanged_frame : exchanged_frame + WB_PAYLOAD_BYTES
                ].clone()
                victim_bytes = expected_storage[0, :WB_PAYLOAD_BYTES].clone()
                expected_staging[case.spec.staging_slot_base, :WB_PAYLOAD_BYTES] = (
                    incoming_bytes
                )
                case.spec.required_fetch_seq = seq
                inputs = _s3_exchange_inputs(state, case, incoming, seq)
                planner.pause_plans_for_test(True)
                worker.pause_for_test(True)
                submission = planner.submit_writeback(
                    worker, case.spec, case.table_gpu, inputs, stream.cuda_stream
                )
                assert submission.status == "accepted"
                unarmed[submission.ticket.sequence] = submission.ticket
                progress = ledger.task_state(submission.ticket)
                assert not progress["plan_ready"] and not progress["armed"]
                assert ledger.snapshot().queued_jobs == 1
                if seq % 2:
                    planner.pause_plans_for_test(False)
                    worker.wait_native(
                        submission.ticket, phase="plan_ready", timeout_s=5
                    )
                    progress = ledger.task_state(submission.ticket)
                    assert progress["plan_delivered"] and progress["grouping_retired"]
                    assert not progress["armed"] and not progress["started"]
                # Model the attention read before arming its retirement event.
                attention_read = case.spec.source_cache[
                    case.spec.staging_slot_base
                ].clone()
                attention_victim = case.spec.persistent_cache[0].clone()
                worker.arm_native(submission.ticket, stream.cuda_stream)
                unarmed.pop(submission.ticket.sequence)
                if seq % 2 == 0:
                    assert not ledger.task_state(submission.ticket)["plan_ready"]
                    planner.pause_plans_for_test(False)
                worker.wait_native_holding_gil_for_test(submission.ticket, timeout_s=5)
                progress = ledger.task_state(submission.ticket)
                assert all(
                    progress[phase]
                    for phase in (
                        "plan_ready",
                        "plan_delivered",
                        "grouping_retired",
                        "armed",
                        "inputs_retired",
                        "host_enqueued",
                        "gpu_retired",
                        "ack",
                        "resources_released",
                        "terminal",
                    )
                )
                snapshot = ledger.snapshot()
                assert snapshot.metrics["pending"] == 0
                assert snapshot.metrics["committed"] == seq
                assert snapshot.free_scratch_slots == 4 and not snapshot.descriptors
                assert snapshot.execution_slots == 0
                assert snapshot.unreplayed_records == 1
                assert snapshot.has_inflight and snapshot.pending_request_ids == {
                    "s2-exchange"
                }
                assert planner.plan_completed_count == seq
                (result,) = ledger.results()
                assert result.terminal and result.writeback_seq == seq
                assert result.scratch_slots == [0]
                expected_storage[0, :WB_PAYLOAD_BYTES] = incoming_bytes
                expected_scratch[0, :WB_PAYLOAD_BYTES] = victim_bytes
                expected_table[0, victim], expected_table[0, incoming] = -1, 0
                expected_pool[exchanged_frame : exchanged_frame + WB_PAYLOAD_BYTES] = (
                    victim_bytes
                )
                assert torch.equal(attention_read.cpu()[0], incoming_bytes)
                assert torch.equal(attention_victim.cpu()[0], victim_bytes)
                assert torch.equal(case.storage.cpu(), expected_storage)
                assert torch.equal(case.spec.table_cpu, expected_table)
                assert torch.equal(case.table_gpu.cpu(), expected_table)
                assert torch.equal(
                    engine.staging.cpu().view(WB_NUM_PAGES, WB_SLOT_BYTES),
                    expected_staging,
                )
                assert torch.equal(
                    engine.scratch.cpu().view(4, WB_SLOT_BYTES), expected_scratch
                )
                assert torch.equal(engine.pool_read(0, WB_POOL_BYTES), expected_pool)
                # Backpressure must reject before another real LRU plan is run.
                next_inputs = _s3_exchange_inputs(state, case, victim, seq + 1)
                rejected = planner.submit_writeback(
                    worker, case.spec, case.table_gpu, next_inputs, stream.cuda_stream
                )
                if rejected.status == "accepted":
                    unarmed[rejected.ticket.sequence] = rejected.ticket
                assert rejected.status == "replay_required"
                assert planner.plan_completed_count == seq
                ledger.confirm_result(result.order, 1, 1, terminal_consumed=True)
                assert not ledger.snapshot().has_inflight
                victim, incoming = incoming, victim


def test_s3_native_unarmed_plan_does_not_block_other_ack(ext, writeback_capable):
    """One layer's unarmed plan cannot block another layer's real publication."""
    with _s2_native_writeback_engine(ext, capacity=2) as state:
        engine, worker, ledger = state.engine, state.worker, state.ledger
        stream = torch.cuda.current_stream()
        first, second = [_s2_exchange_case(state, layer) for layer in (0, 1)]
        expected_pool = pool_pattern(WB_POOL_BYTES)
        expected_staging = torch.full(
            (WB_NUM_PAGES, WB_SLOT_BYTES), CANARY, dtype=torch.uint8
        )
        original_storage = [case.storage.cpu() for case in (first, second)]
        original_tables = [case.spec.table_cpu.clone() for case in (first, second)]
        for case in (first, second):
            assert engine.mark_decode(WB_REQUEST_ID, [2], case.layer) == 1
            _s2_fetch_into(
                engine,
                page=5,
                seq=case.layer + 1,
                slot=case.spec.staging_slot_base,
                layer=case.layer,
            )
            expected_staging[case.spec.staging_slot_base, :WB_PAYLOAD_BYTES] = (
                _pool_frame(case.layer, WB_BLOCK_ROWS[case.layer][5])
            )
            case.spec.required_fetch_seq = case.layer + 1
        with _s3_native_writeback_planner(ext, state) as (planner, unarmed):
            first_inputs = _s3_exchange_inputs(state, first, 5, 1)
            second_inputs = _s3_exchange_inputs(state, second, 5, 1)
            a = planner.submit_writeback(
                worker, first.spec, first.table_gpu, first_inputs, stream.cuda_stream
            )
            assert a.status == "accepted"
            unarmed[a.ticket.sequence] = a.ticket
            worker.wait_native(a.ticket, phase="plan_ready", timeout_s=5)
            assert not ledger.task_state(a.ticket)["armed"]
            worker.pause_for_test(True)
            b = planner.submit_writeback(
                worker, second.spec, second.table_gpu, second_inputs, stream.cuda_stream
            )
            assert b.status == "accepted"
            unarmed[b.ticket.sequence] = b.ticket
            second_read = second.spec.source_cache[
                second.spec.staging_slot_base
            ].clone()
            worker.arm_native(b.ticket, stream.cuda_stream)
            unarmed.pop(b.ticket.sequence)
            worker.wait_native_holding_gil_for_test(b.ticket, timeout_s=5)
            first_progress = ledger.task_state(a.ticket)
            assert first_progress["plan_ready"] and not first_progress["armed"]
            assert not first_progress["started"] and not first_progress["ack"]
            assert not first_progress["resources_released"]
            assert ledger.task_state(b.ticket)["ack"]
            assert ledger.task_state(b.ticket)["terminal"]
            snapshot = ledger.snapshot()
            assert snapshot.metrics["committed"] == 1 and snapshot.queued_jobs == 1
            assert snapshot.free_scratch_slots == 4 and not snapshot.descriptors
            assert snapshot.execution_slots == 1
            assert torch.equal(first.storage.cpu(), original_storage[0])
            assert torch.equal(first.spec.table_cpu, original_tables[0])
            assert torch.equal(first.table_gpu.cpu(), original_tables[0])
            second_frame = (
                WB_BLOCK_ROWS[1][5] * WB_FRAME_STRIDE_BYTES + WB_LAYER_OFFSETS[1]
            )
            expected_pool[second_frame : second_frame + WB_PAYLOAD_BYTES] = (
                original_storage[1][0, :WB_PAYLOAD_BYTES]
            )
            assert torch.equal(engine.pool_read(0, WB_POOL_BYTES), expected_pool)
            (second_result,) = ledger.results()
            assert second_result.terminal
            worker.pause_for_test(True)
            first_read = first.spec.source_cache[first.spec.staging_slot_base].clone()
            worker.arm_native(a.ticket, stream.cuda_stream)
            unarmed.pop(a.ticket.sequence)
            worker.wait_native_holding_gil_for_test(a.ticket, timeout_s=5)
            first_frame = WB_BLOCK_ROWS[0][5] * WB_FRAME_STRIDE_BYTES
            expected_pool[first_frame : first_frame + WB_PAYLOAD_BYTES] = (
                original_storage[0][0, :WB_PAYLOAD_BYTES]
            )
            assert torch.equal(engine.pool_read(0, WB_POOL_BYTES), expected_pool)
            assert torch.equal(
                engine.staging.cpu().view(WB_NUM_PAGES, WB_SLOT_BYTES), expected_staging
            )
            for case, storage, table, attention_read in zip(
                (first, second),
                original_storage,
                original_tables,
                (first_read, second_read),
            ):
                storage[0, :WB_PAYLOAD_BYTES] = expected_staging[
                    case.spec.staging_slot_base, :WB_PAYLOAD_BYTES
                ]
                table[0, 2], table[0, 5] = -1, 0
                assert torch.equal(
                    attention_read.cpu()[0], storage[0, :WB_PAYLOAD_BYTES]
                )
                assert torch.equal(case.storage.cpu(), storage)
                assert torch.equal(case.spec.table_cpu, table)
                assert torch.equal(case.table_gpu.cpu(), table)
            expected_scratch = torch.full((4, WB_SLOT_BYTES), CANARY, dtype=torch.uint8)
            expected_scratch[0, :WB_PAYLOAD_BYTES] = _pool_frame(0, WB_BLOCK_ROWS[0][2])
            assert torch.equal(
                engine.scratch.cpu().view(4, WB_SLOT_BYTES), expected_scratch
            )
            results = ledger.results()
            assert len(results) == 2 and results[0].order == second_result.order
            assert ledger.snapshot().metrics["committed"] == 2
            assert ledger.snapshot().free_scratch_slots == 4
            for result in results:
                assert result.terminal
                ledger.confirm_result(result.order, 1, 1, terminal_consumed=True)
            assert not ledger.snapshot().has_inflight


def test_s3_native_real_ack_can_precede_host_completion(ext, writeback_capable):
    with _s2_native_writeback_engine(ext) as state:
        case = _s2_exchange_case(state, 0)
        engine, worker, ledger = state.engine, state.worker, state.ledger
        stream = torch.cuda.current_stream()
        assert engine.mark_decode(WB_REQUEST_ID, [2], 0) == 1
        _s2_fetch_into(engine, page=5, seq=1, slot=4, layer=0)
        case.spec.required_fetch_seq = 1
        with _s3_native_writeback_planner(ext, state) as (planner, unarmed):
            inputs = _s3_exchange_inputs(state, case, 5, 1)
            worker.pause_host_completion_for_test(True)
            worker.pause_for_test(True)
            submission = planner.submit_writeback(
                worker, case.spec, case.table_gpu, inputs, stream.cuda_stream
            )
            assert submission.status == "accepted"
            unarmed[submission.ticket.sequence] = submission.ticket
            attention_read = case.spec.source_cache[4].clone()
            worker.arm_native(submission.ticket, stream.cuda_stream)
            unarmed.pop(submission.ticket.sequence)
            worker.wait_native_holding_gil_for_test(
                submission.ticket, phase="ack", timeout_s=5
            )
            progress = ledger.task_state(submission.ticket)
            assert progress["ack"] and not progress["host_enqueued"]
            assert progress["plan_ready"] and progress["armed"]
            assert not progress["resources_released"] and not progress["terminal"]
            assert ledger.snapshot().metrics["pending"] == 1
            expected_pool = pool_pattern(WB_POOL_BYTES)
            frame = WB_BLOCK_ROWS[0][5] * WB_FRAME_STRIDE_BYTES
            expected_pool[frame : frame + WB_PAYLOAD_BYTES] = _pool_frame(
                0, WB_BLOCK_ROWS[0][2]
            )
            assert torch.equal(engine.pool_read(0, WB_POOL_BYTES), expected_pool)
            worker.pause_host_completion_for_test(False)
            worker.wait_native_holding_gil_for_test(submission.ticket, timeout_s=5)
            (result,) = ledger.results()
            assert result.terminal and ledger.snapshot().free_scratch_slots == 4
            assert torch.equal(
                attention_read.cpu(), case.spec.persistent_cache[0].cpu()
            )
            ledger.confirm_result(result.order, 1, 1, terminal_consumed=True)
            assert not ledger.snapshot().has_inflight


def test_s3_native_real_producer_fault_preserves_resources(ext, writeback_capable):
    with _s2_native_writeback_engine(ext) as state:
        case = _s2_exchange_case(state, 0, generation=8)
        engine, worker, ledger = state.engine, state.worker, state.ledger
        stream = torch.cuda.current_stream()
        assert engine.mark_decode(WB_REQUEST_ID, [2], 0) == 1
        _s2_fetch_into(engine, page=5, seq=1, slot=4, layer=0)
        case.spec.required_fetch_seq = 1
        with _s3_native_writeback_planner(ext, state) as (planner, unarmed):
            inputs = _s3_exchange_inputs(state, case, 5, 1)
            worker.pause_for_test(True)
            submission = planner.submit_writeback(
                worker, case.spec, case.table_gpu, inputs, stream.cuda_stream
            )
            assert submission.status == "accepted"
            unarmed[submission.ticket.sequence] = submission.ticket
            attention_read = case.spec.source_cache[4].clone()
            worker.arm_native(submission.ticket, stream.cuda_stream)
            unarmed.pop(submission.ticket.sequence)
            state.expected_error = "ACK mismatch or fault"
            with pytest.raises(RuntimeError, match=state.expected_error):
                worker.wait_native_holding_gil_for_test(submission.ticket, timeout_s=5)
            snapshot = ledger.snapshot()
            assert snapshot.failure and snapshot.metrics["pending"] == 1
            assert snapshot.free_scratch_slots == 3
            assert snapshot.descriptors == {(0, 1): 1}
            assert snapshot.has_inflight and len(snapshot.pins) == 2
            assert ledger.results() and not ledger.results()[0].terminal
            progress = ledger.task_state(submission.ticket)
            assert progress["plan_delivered"] and progress["grouping_retired"]
            assert progress["armed"] and progress["failed"]
            assert not progress["resources_released"] and not progress["terminal"]
            assert torch.equal(
                engine.pool_read(0, WB_POOL_BYTES), pool_pattern(WB_POOL_BYTES)
            )
            assert torch.equal(
                attention_read.cpu(), case.spec.persistent_cache[0].cpu()
            )
            assert torch.all(case.storage[:, WB_PAYLOAD_BYTES:].cpu() == CANARY)
            assert torch.all(
                engine.scratch.cpu().view(4, WB_SLOT_BYTES)[:, WB_PAYLOAD_BYTES:]
                == CANARY
            )
            with pytest.raises(RuntimeError, match=state.expected_error):
                planner.submit_writeback(
                    worker, case.spec, case.table_gpu, inputs, stream.cuda_stream
                )


# ---------------------------------------------------------------------------
# copy_mode 9: row-masked pages (DeepSeek V3.2 geometry)
# ---------------------------------------------------------------------------

RM_ROW_BYTES = 656
RM_PAGE_ROWS = 64
RM_PAYLOAD_BYTES = RM_ROW_BYTES * RM_PAGE_ROWS
RM_LAYER_OFFSETS = (0, RM_PAYLOAD_BYTES)
RM_FRAME_STRIDE_BYTES = 2 * RM_PAYLOAD_BYTES
RM_NUM_BLOCKS = 24
RM_POOL_BYTES = RM_NUM_BLOCKS * RM_FRAME_STRIDE_BYTES
RM_CAPACITY_PAGES = 16
RM_LAYER = 1
RM_WHOLE = -1  # int64 view of an all-ones mask
RM_BLOCK_ROWS = {
    9201: [17, 3, 22, 8, 11, 0, 19, 5, 14, 2],
    9202: [6, 21, 1, 13, 9, 23, 4, 16],
}
# Per request: logical page -> (remote rows, rows selected but already local).
# Page 4 of 9201 and page 7 of 9202 carry the most selected tokens of their
# request, page 6 of 9201 is remote in full.
RM_SELECTION = {
    9201: {
        1: ([3, 5, 63], []),
        2: ([], [0, 1, 2, 3, 4, 5]),
        4: ([0], list(range(10, 30))),
        6: (list(range(64)), []),
        9: (list(range(10, 18)), []),
    },
    9202: {
        0: ([1, 2], []),
        3: ([5], []),
        7: (list(range(40, 48)), list(range(48, 61))),
    },
}


def _mask(rows) -> int:
    mask = 0
    for row in rows:
        mask |= 1 << row
    return mask - (1 << 64) if mask >= 1 << 63 else mask


def _row_mask_selection(device: int):
    """One query row per request: remote tokens first, then local ones."""
    rows, flags = [], []
    for selection in RM_SELECTION.values():
        tokens, remote = [], []
        for page, (remote_rows, local_rows) in selection.items():
            for row in remote_rows:
                tokens.append(page * RM_PAGE_ROWS + row)
                remote.append(True)
            for row in local_rows:
                tokens.append(page * RM_PAGE_ROWS + row)
                remote.append(False)
        rows.append(tokens)
        flags.append(remote)
    width = max(len(row) for row in rows)
    topk = torch.full((len(rows), width), -1, dtype=torch.int32)
    is_remote = torch.zeros((len(rows), width), dtype=torch.bool)
    for index, (tokens, remote) in enumerate(zip(rows, flags)):
        topk[index, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
        is_remote[index, : len(remote)] = torch.tensor(remote)
    return topk.cuda(device), is_remote.cuda(device)


def _expected_row_masks(full_pages: int) -> list[int]:
    masks = []
    for selection in RM_SELECTION.values():
        fetched = sorted(
            page for page, (remote_rows, _) in selection.items() if remote_rows
        )
        page_masks = {page: _mask(selection[page][0]) for page in fetched}
        if full_pages < 0:
            page_masks = dict.fromkeys(fetched, RM_WHOLE)
        else:
            counts = {page: sum(map(len, selection[page])) for page in fetched}
            ranked = sorted(
                (page for page in fetched if page_masks[page] != RM_WHOLE),
                key=lambda page: (-counts[page], page),
            )
            for page in ranked[:full_pages]:
                page_masks[page] = RM_WHOLE
        masks.extend(page_masks[page] for page in fetched)
    return masks


def _staged_rows(mask: int) -> list[int]:
    return [row for row in range(RM_PAGE_ROWS) if (mask >> row) & 1]


@pytest.fixture(scope="module")
def row_mask_engine(ext):
    if not ext.has_tma():
        pytest.skip("copy_mode 9 requires TMA support")
    engine = PeerFetchEngine(
        ext,
        0,
        pool_bytes=RM_POOL_BYTES,
        capacity_pages=RM_CAPACITY_PAGES,
        payload_bytes=RM_PAYLOAD_BYTES,
        frame_stride_bytes=RM_FRAME_STRIDE_BYTES,
        destination_slot_bytes=RM_PAYLOAD_BYTES,
        layer_offsets=RM_LAYER_OFFSETS,
        use_tma=True,
        copy_mode=9,
        max_requests=8,
        max_pages_per_request=32,
    )
    try:
        for request_id, rows in RM_BLOCK_ROWS.items():
            engine.install(request_id, rows)
        yield engine
    finally:
        engine.close()


@pytest.mark.parametrize("full_pages", [0, 1, -1])
def test_row_mask_copy_stages_rows_packed(ext, row_mask_engine, full_pages):
    """copy_mode 9 stages each page's masked rows packed and maps tokens to them.

    The decode kernels widen the most-selected partial pages to whole pages;
    the producer copies exactly the masked rows to the start of each slot and
    leaves the rest of the slot untouched; the map addresses a token by its
    row's rank in the mask.
    """
    engine = row_mask_engine
    device = engine.device
    fetch_seq = {0: 11, 1: 12, -1: 13}[full_pages]
    topk, is_remote = _row_mask_selection(device)
    token_to_request = torch.arange(len(RM_BLOCK_ROWS), dtype=torch.int32).cuda(device)
    prefill_ids = torch.tensor(list(RM_BLOCK_ROWS), dtype=torch.int64).cuda(device)
    masks = torch.zeros(RM_CAPACITY_PAGES, dtype=torch.int64, device=f"cuda:{device}")
    whole = torch.full(
        (RM_CAPACITY_PAGES,), 7, dtype=torch.uint8, device=f"cuda:{device}"
    )
    engine.arm_staging()
    offsets, page_ids, total = ext.build_and_publish_plan(
        topk,
        is_remote,
        None,
        token_to_request,
        prefill_ids,
        len(RM_BLOCK_ROWS),
        RM_PAGE_ROWS,
        fetch_seq,
        RM_LAYER,
        engine.control_ptr,
        engine.request_ptr,
        20_000_000,
        0,
        0,
        row_masks_out=masks,
        full_pages_per_request=full_pages,
        whole_pages_out=whole,
    )
    state = engine.wait_completion(fetch_seq)
    assert state[2] == 0, f"fault {state[2]}/{state[3]}"

    staging = _check_row_mask_staging(
        engine, offsets, page_ids, total, masks, whole, full_pages
    )
    indices, counts = ext.map_staging_token_indices(
        topk,
        is_remote,
        None,
        token_to_request,
        offsets,
        page_ids,
        RM_PAGE_ROWS,
        engine.control_ptr,
        0,
        row_masks=masks,
    )
    assert engine.state()[2] == 0
    _check_row_mask_map(staging, indices, counts)


def _check_row_mask_staging(engine, offsets, page_ids, total, masks, whole, full_pages):
    """The plan's masks are the expected ones and staging holds their rows
    packed; returns the staging contents."""
    total = int(total.item())
    expected = _expected_row_masks(full_pages)
    assert masks[:total].cpu().tolist() == expected
    assert whole[:total].cpu().tolist() == [int(m == RM_WHOLE) for m in expected]

    pool = pool_pattern(RM_POOL_BYTES)
    staging = engine.staging_host()
    offsets_host = offsets.cpu().tolist()
    pages_host = page_ids[:total].cpu().tolist()
    for request, request_id in enumerate(RM_BLOCK_ROWS):
        for compact in range(offsets_host[request], offsets_host[request + 1]):
            block = RM_BLOCK_ROWS[request_id][pages_host[compact]]
            frame = block * RM_FRAME_STRIDE_BYTES + RM_LAYER_OFFSETS[RM_LAYER]
            slot = compact * RM_PAYLOAD_BYTES
            rows = _staged_rows(expected[compact])
            for rank, row in enumerate(rows):
                begin = frame + row * RM_ROW_BYTES
                assert torch.equal(
                    staging[
                        slot + rank * RM_ROW_BYTES : slot + (rank + 1) * RM_ROW_BYTES
                    ],
                    pool[begin : begin + RM_ROW_BYTES],
                ), f"page {compact} row {row} (rank {rank})"
            tail = staging[slot + len(rows) * RM_ROW_BYTES : slot + RM_PAYLOAD_BYTES]
            assert torch.all(tail == CANARY), f"page {compact} wrote past its rows"
    return staging


def _check_row_mask_map(staging, indices, counts):
    """Every remote token maps to the staged copy of its own row."""
    pool = pool_pattern(RM_POOL_BYTES)
    for request, (request_id, selection) in enumerate(RM_SELECTION.items()):
        remote_tokens = [
            page * RM_PAGE_ROWS + row
            for page, (remote_rows, _) in selection.items()
            for row in remote_rows
        ]
        assert int(counts[request]) == len(remote_tokens)
        for column, token in enumerate(remote_tokens):
            staged = int(indices[request, column])
            block = RM_BLOCK_ROWS[request_id][token // RM_PAGE_ROWS]
            begin = (
                block * RM_FRAME_STRIDE_BYTES
                + RM_LAYER_OFFSETS[RM_LAYER]
                + (token % RM_PAGE_ROWS) * RM_ROW_BYTES
            )
            assert torch.equal(
                staging[staged * RM_ROW_BYTES : (staged + 1) * RM_ROW_BYTES],
                pool[begin : begin + RM_ROW_BYTES],
            ), f"request {request_id} token {token}"


def test_row_mask_widening_counts_every_row_of_a_request(ext):
    """Pages rank by all of a request's rows, not only the row that fetches.

    Each request's remote tokens go to one row and its local ones to another,
    so a fetched page's local selections sit in a row that fetches nothing.
    """
    device = torch.cuda.current_device()
    topk, is_remote = _row_mask_selection(device)
    rows, flags = [], []
    for row in range(topk.shape[0]):
        remote = is_remote[row]
        rows += [torch.where(remote, topk[row], -1), torch.where(remote, -1, topk[row])]
        flags += [remote, torch.zeros_like(remote)]
    num_requests = topk.shape[0]
    token_to_request = torch.arange(
        num_requests, dtype=torch.int32, device=topk.device
    ).repeat_interleave(2)
    prefill_ids = torch.tensor(list(RM_BLOCK_ROWS), dtype=torch.int64).cuda(device)
    masks = torch.zeros(RM_CAPACITY_PAGES, dtype=torch.int64, device=topk.device)
    whole = torch.zeros(RM_CAPACITY_PAGES, dtype=torch.uint8, device=topk.device)
    _, _, total = ext.build_and_publish_plan(
        torch.stack(rows).contiguous(),
        torch.stack(flags).contiguous(),
        None,
        token_to_request,
        prefill_ids,
        num_requests,
        RM_PAGE_ROWS,
        4242,
        RM_LAYER,
        row_masks_out=masks,
        full_pages_per_request=1,
        whole_pages_out=whole,
    )
    total = int(total.item())
    assert masks[:total].cpu().tolist() == _expected_row_masks(1)


def test_publish_faults_past_the_event_slots(ext, row_mask_engine):
    """``max_miss_pages`` turns a round past the event's slots into a fault."""
    engine = row_mask_engine
    device = engine.device
    topk, is_remote = _row_mask_selection(device)
    token_to_request = torch.arange(len(RM_BLOCK_ROWS), dtype=torch.int32).cuda(device)
    prefill_ids = torch.tensor(list(RM_BLOCK_ROWS), dtype=torch.int64).cuda(device)
    masks = torch.zeros(RM_CAPACITY_PAGES, dtype=torch.int64, device=f"cuda:{device}")
    whole = torch.zeros(RM_CAPACITY_PAGES, dtype=torch.uint8, device=f"cuda:{device}")
    pages = len(_expected_row_masks(0))
    engine.clear_fault()
    _, _, total = ext.build_and_publish_plan(
        topk,
        is_remote,
        None,
        token_to_request,
        prefill_ids,
        len(RM_BLOCK_ROWS),
        RM_PAGE_ROWS,
        14,
        RM_LAYER,
        engine.control_ptr,
        0,
        row_masks_out=masks,
        full_pages_per_request=0,
        whole_pages_out=whole,
        max_miss_pages=pages - 1,
    )
    assert int(total.item()) == 0
    assert engine.state()[2] != 0
    engine.clear_fault()


def test_row_mask_map_rejects_unstaged_rows(ext, row_mask_engine):
    """A token whose row the mask lacks faults instead of reading garbage."""
    engine = row_mask_engine
    device = engine.device
    topk = torch.tensor([[1 * RM_PAGE_ROWS + 3]], dtype=torch.int32).cuda(device)
    is_remote = torch.ones_like(topk, dtype=torch.bool)
    offsets = torch.tensor([0, 1], dtype=torch.int32).cuda(device)
    page_ids = torch.tensor([1], dtype=torch.int32).cuda(device)
    masks = torch.tensor([_mask([4])], dtype=torch.int64).cuda(device)
    engine.clear_fault()
    ext.map_staging_token_indices(
        topk,
        is_remote,
        None,
        torch.zeros(1, dtype=torch.int32).cuda(device),
        offsets,
        page_ids,
        RM_PAGE_ROWS,
        engine.control_ptr,
        0,
        row_masks=masks,
    )
    torch.accelerator.synchronize()
    state = engine.state()
    engine.clear_fault()
    assert state[2] == 12, f"expected UKV_FAULT_PAGE_NOT_IN_PLAN, got {state}"


@pytest.mark.parametrize("full_pages", [0, 1, -1])
def test_fused_publish_stages_rows_packed(ext, row_mask_engine, full_pages):
    """detect_mark + publish_and_map drive the copy_mode 9 engine as the chain.

    A mixed page's local rows sit in the token buffer, so the fused detect
    counts them toward widening exactly as the counted mark does.
    """
    from vllm.v1.unified_kv.detect_kernel import detect_kernel_module

    det = detect_kernel_module()
    if det is None or not hasattr(det, "detect_mark_tokbuf"):
        pytest.skip("detect extension predates detect_mark")
    if not hasattr(ext, "publish_and_map"):
        pytest.skip("peer-fetch extension predates publish_and_map")
    engine = row_mask_engine
    dev = f"cuda:{engine.device}"
    i32 = dict(dtype=torch.int32, device=dev)
    topk, _ = _row_mask_selection(engine.device)
    rows, width = topk.shape
    num_requests = len(RM_BLOCK_ROWS)
    block_table = torch.full((num_requests, 32), -1, dtype=torch.int32)
    tags = torch.full((num_requests, 1, RM_PAGE_ROWS), -1, dtype=torch.int32)
    held = 0
    for request, selection in enumerate(RM_SELECTION.values()):
        buffered = []
        for page, (remote_rows, local_rows) in selection.items():
            if remote_rows:
                buffered += [page * RM_PAGE_ROWS + row for row in local_rows]
            else:
                block_table[request, page] = 100 + page
        tags[request, 0, : len(buffered)] = torch.tensor(buffered, dtype=torch.int32)
        held += len(buffered)
    workspace = (
        *(torch.empty((rows, width), **i32) for _ in range(3)),
        torch.empty((rows, width), dtype=torch.uint8, device=dev),
        torch.empty((rows, width), **i32),
        torch.empty(rows, **i32),
    )
    stride = 32
    bitmap = torch.zeros((num_requests, stride // 32), **i32)
    acc = torch.zeros((num_requests, stride), dtype=torch.int64, device=dev)
    counts_acc = torch.zeros((num_requests, stride), **i32) if full_pages > 0 else None
    token_to_request = torch.arange(num_requests, **i32)
    is_valid = torch.ones(rows, dtype=torch.bool, device=dev)
    stats = torch.zeros((1, 8), dtype=torch.int64, device=dev)
    engine.arm_staging()
    det.detect_mark_tokbuf(
        topk,
        block_table.to(dev),
        token_to_request,
        is_valid,
        *workspace,
        RM_PAGE_ROWS,
        tags.to(dev),
        torch.zeros(tags.shape, **i32),
        torch.ones(tags.shape, dtype=torch.float32, device=dev),
        torch.arange(num_requests, **i32).view(-1, 1) + 50,
        torch.arange(num_requests, **i32),
        torch.full((num_requests,), 1000, **i32),
        stats,
        0,
        0,
        0.0,
        token_to_request,
        num_requests,
        stride,
        bitmap,
        acc,
        counts_acc,
        engine.control_ptr,
        False,
    )
    assert int(stats[0, 1]) == held, "the mixed pages' local rows must hit"
    fetch_seq = {0: 31, 1: 32, -1: 33}[full_pages]
    masks = torch.zeros(RM_CAPACITY_PAGES, dtype=torch.int64, device=dev)
    whole = torch.full((RM_CAPACITY_PAGES,), 7, dtype=torch.uint8, device=dev)
    offsets = torch.zeros(num_requests + 1, **i32)
    page_ids = torch.zeros(RM_CAPACITY_PAGES, **i32)
    total = torch.zeros(1, **i32)
    indices = torch.empty_like(topk)
    counts = torch.empty(rows, **i32)
    ext.publish_and_map(
        bitmap,
        acc,
        counts_acc,
        torch.zeros(1, **i32),
        stride,
        offsets,
        page_ids,
        total,
        masks,
        full_pages,
        whole,
        torch.tensor(list(RM_BLOCK_ROWS), dtype=torch.int64, device=dev),
        num_requests,
        fetch_seq,
        RM_LAYER,
        0,
        engine.control_ptr,
        engine.request_ptr,
        20_000_000,
        0,
        0,
        topk,
        workspace[3].view(torch.bool),
        is_valid,
        token_to_request,
        RM_PAGE_ROWS,
        indices,
        counts,
    )
    state = engine.wait_completion(fetch_seq)
    assert state[2] == 0, f"fault {state[2]}/{state[3]}"
    staging = _check_row_mask_staging(
        engine, offsets, page_ids, total, masks, whole, full_pages
    )
    _check_row_mask_map(staging, indices, counts)
    assert not bitmap.any() and not acc.any()


# ---------------------------------------------------------------------------
# copy_mode 9: two-segment pages (DeepSeek V4 geometry)
# ---------------------------------------------------------------------------

V4_PAGE_ROWS = 16
V4_VALUE_BYTES = 576
V4_SCALE_BYTES = 8
V4_SCALE_OFFSET = V4_PAGE_ROWS * V4_VALUE_BYTES
V4_PAYLOAD_BYTES = V4_PAGE_ROWS * (V4_VALUE_BYTES + V4_SCALE_BYTES)
V4_SLOT_BYTES = 9792
V4_LAYER_OFFSETS = (0, V4_SLOT_BYTES)
V4_FRAME_STRIDE_BYTES = 2 * V4_SLOT_BYTES
V4_LAYER = 1
V4_NUM_BLOCKS = 64
V4_POOL_BYTES = V4_NUM_BLOCKS * V4_FRAME_STRIDE_BYTES
V4_CAPACITY_PAGES = 48
V4_FULL = (1 << V4_PAGE_ROWS) - 1
V4_ROW_ENGINE = {"row_page_rows": 16, "row_value_bytes": 576, "row_scale_bytes": 8}
UKV_FAULT_CAPACITY_OVERFLOW = 11
UKV_FAULT_ADDRESS_RANGE = 8


def _v4_layout():
    """Per request: block rows and logical page -> (remote rows, local rows).

    Densities run from one row to the whole page, with a page remote in full,
    pages whose local selections outrank their remote ones, and enough
    single-row pages that the token-addressed row area spans several slots.
    """
    import random

    generator = random.Random(7)
    blocks = list(range(V4_NUM_BLOCKS))
    generator.shuffle(blocks)
    layout = {}
    for request_id, num_pages in ((9301, 20), (9302, 12), (9303, 24)):
        rows = [blocks.pop() for _ in range(num_pages)]
        selection = {}
        for page in sorted(generator.sample(range(num_pages), num_pages // 2)):
            remote = generator.choice((1, 1, 1, 2, 3, 5, 9, 15, 16))
            local = generator.randint(0, V4_PAGE_ROWS - remote)
            picked = generator.sample(range(V4_PAGE_ROWS), remote + local)
            selection[page] = (sorted(picked[:remote]), sorted(picked[remote:]))
        layout[request_id] = (rows, selection)
    return layout


V4_LAYOUT = _v4_layout()


def _v4_selection(device: int):
    """One query row per request: remote tokens first, then local ones."""
    rows, flags = [], []
    for _, selection in V4_LAYOUT.values():
        tokens, remote = [], []
        for page, (remote_rows, local_rows) in selection.items():
            tokens += [page * V4_PAGE_ROWS + row for row in remote_rows]
            remote += [True] * len(remote_rows)
            tokens += [page * V4_PAGE_ROWS + row for row in local_rows]
            remote += [False] * len(local_rows)
        rows.append(tokens)
        flags.append(remote)
    width = max(len(row) for row in rows)
    topk = torch.full((len(rows), width), -1, dtype=torch.int32)
    is_remote = torch.zeros((len(rows), width), dtype=torch.bool)
    for index, (tokens, remote) in enumerate(zip(rows, flags)):
        topk[index, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
        is_remote[index, : len(remote)] = torch.tensor(remote)
    return topk.cuda(device), is_remote.cuda(device)


def _v4_expected_masks(full_pages: int) -> list[int]:
    """Each fetched page's staged rows, widened like ukv_emit_row_masks."""
    masks = []
    for _, selection in V4_LAYOUT.values():
        fetched = sorted(page for page, (remote, _) in selection.items() if remote)
        page_masks = {
            page: sum(1 << row for row in selection[page][0]) for page in fetched
        }
        if full_pages < 0:
            page_masks = dict.fromkeys(fetched, V4_FULL)
        else:
            counts = {page: sum(map(len, selection[page])) for page in fetched}
            ranked = sorted(
                (page for page in fetched if page_masks[page] != V4_FULL),
                key=lambda page: (-counts[page], page),
            )
            for page in ranked[:full_pages]:
                page_masks[page] = V4_FULL
        masks.extend(page_masks[page] for page in fetched)
    return masks


def _v4_expected_staging_rows(masks: list[int]) -> tuple[list[int], int]:
    """Token-addressed placement: the whole pages first, one slot each in plan
    order, then every partial page's rows packed; and the stream length."""
    whole = sum(mask == V4_FULL for mask in masks)
    first, whole_seen, rows_seen = [], 0, 0
    for mask in masks:
        if mask == V4_FULL:
            first.append(whole_seen * V4_PAGE_ROWS)
            whole_seen += 1
        else:
            first.append(whole * V4_PAGE_ROWS + rows_seen)
            rows_seen += mask.bit_count()
    return first, whole * V4_PAGE_ROWS + rows_seen


def _v4_token_bytes(token: int) -> tuple[int, int]:
    """Byte offsets of a staged token's value and scale rows."""
    slot = (token // V4_PAGE_ROWS) * V4_SLOT_BYTES
    row = token % V4_PAGE_ROWS
    return slot + row * V4_VALUE_BYTES, slot + V4_SCALE_OFFSET + row * V4_SCALE_BYTES


def _v4_source_bytes(request_id: int, page: int, row: int) -> tuple[int, int]:
    block = V4_LAYOUT[request_id][0][page]
    frame = block * V4_FRAME_STRIDE_BYTES + V4_LAYER_OFFSETS[V4_LAYER]
    return (
        frame + row * V4_VALUE_BYTES,
        frame + V4_SCALE_OFFSET + row * V4_SCALE_BYTES,
    )


def _v4_reference_staging(
    staging_bytes: int, masks: list[int], first_rows: list[int]
) -> torch.Tensor:
    """The staging bytes the engine must produce from a canary-armed arena:
    every staged row's value and scale at its token's place, nothing else."""
    pool = pool_pattern(V4_POOL_BYTES)
    staging = torch.full((staging_bytes,), CANARY, dtype=torch.uint8)
    position = 0
    for request_id, (_, selection) in V4_LAYOUT.items():
        for page in sorted(p for p, (remote, _) in selection.items() if remote):
            rows = [r for r in range(V4_PAGE_ROWS) if (masks[position] >> r) & 1]
            for rank, row in enumerate(rows):
                value, scale = _v4_token_bytes(first_rows[position] + rank)
                src_value, src_scale = _v4_source_bytes(request_id, page, row)
                staging[value : value + V4_VALUE_BYTES] = pool[
                    src_value : src_value + V4_VALUE_BYTES
                ]
                staging[scale : scale + V4_SCALE_BYTES] = pool[
                    src_scale : src_scale + V4_SCALE_BYTES
                ]
            position += 1
    return staging


def _v4_assert_staging(actual: torch.Tensor, expected: torch.Tensor) -> None:
    differs = (actual != expected).nonzero()
    if differs.numel():
        byte = int(differs[0])
        slot, offset = divmod(byte, V4_SLOT_BYTES)
        segment = (
            f"value row {offset // V4_VALUE_BYTES}"
            if offset < V4_SCALE_OFFSET
            else f"scale row {(offset - V4_SCALE_OFFSET) // V4_SCALE_BYTES}"
            if offset < V4_PAYLOAD_BYTES
            else "padding"
        )
        raise AssertionError(
            f"{differs.numel()} staging bytes differ; first at slot {slot} "
            f"({segment}, byte {offset})"
        )


def _v4_assert_map(staging: torch.Tensor, indices, counts) -> None:
    """Every remote token maps to the staged copy of its own row."""
    pool = pool_pattern(V4_POOL_BYTES)
    for request, (request_id, (_, selection)) in enumerate(V4_LAYOUT.items()):
        remote_tokens = [
            (page, row)
            for page, (remote_rows, _) in selection.items()
            for row in remote_rows
        ]
        assert int(counts[request]) == len(remote_tokens)
        for column, (page, row) in enumerate(remote_tokens):
            value, scale = _v4_token_bytes(int(indices[request, column]))
            src_value, src_scale = _v4_source_bytes(request_id, page, row)
            assert torch.equal(
                staging[value : value + V4_VALUE_BYTES],
                pool[src_value : src_value + V4_VALUE_BYTES],
            ), f"request {request_id} page {page} row {row}: value"
            assert torch.equal(
                staging[scale : scale + V4_SCALE_BYTES],
                pool[src_scale : src_scale + V4_SCALE_BYTES],
            ), f"request {request_id} page {page} row {row}: scale"


@pytest.fixture(scope="module", params=["page", "token"])
def v4_row_engine(ext, request):
    if not ext.has_tma():
        pytest.skip("copy_mode 9 requires TMA support")
    engine = PeerFetchEngine(
        ext,
        0,
        pool_bytes=V4_POOL_BYTES,
        capacity_pages=V4_CAPACITY_PAGES,
        payload_bytes=V4_PAYLOAD_BYTES,
        frame_stride_bytes=V4_FRAME_STRIDE_BYTES,
        destination_slot_bytes=V4_SLOT_BYTES,
        layer_offsets=V4_LAYER_OFFSETS,
        use_tma=True,
        copy_mode=9,
        max_requests=8,
        max_pages_per_request=32,
        row_engine={**V4_ROW_ENGINE, "staging_token_rows": request.param == "token"},
    )
    engine.addressing = request.param
    try:
        for request_id, (rows, _) in V4_LAYOUT.items():
            engine.install(request_id, rows)
        yield engine
    finally:
        engine.close()


def _v4_publish(ext, engine, *, fetch_seq, full_pages, slot_base=0, max_rows=None):
    """build_and_publish_plan for V4_LAYOUT on ``engine``'s wire; returns the
    plan, its decode-local masks, whole flags and (token addressing) rows."""
    device = engine.device
    dev = f"cuda:{device}"
    topk, is_remote = _v4_selection(device)
    num_requests = len(V4_LAYOUT)
    masks = torch.zeros(V4_CAPACITY_PAGES, dtype=torch.int64, device=dev)
    whole = torch.full((V4_CAPACITY_PAGES,), 7, dtype=torch.uint8, device=dev)
    rows = None
    extra = {}
    if engine.addressing == "token":
        rows = torch.full((V4_CAPACITY_PAGES,), -1, dtype=torch.int32, device=dev)
        extra = dict(
            staging_rows_out=rows,
            max_staging_rows=(
                max_rows
                if max_rows is not None
                else (V4_CAPACITY_PAGES - slot_base) * V4_PAGE_ROWS
            ),
        )
    engine.arm_staging()
    offsets, page_ids, total = ext.build_and_publish_plan(
        topk,
        is_remote,
        None,
        torch.arange(num_requests, dtype=torch.int32, device=dev),
        torch.tensor(list(V4_LAYOUT), dtype=torch.int64, device=dev),
        num_requests,
        V4_PAGE_ROWS,
        fetch_seq,
        V4_LAYER,
        engine.control_ptr,
        engine.request_ptr,
        20_000_000,
        0,
        slot_base,
        row_masks_out=masks,
        full_pages_per_request=full_pages,
        whole_pages_out=whole,
        **extra,
    )
    return topk, is_remote, offsets, page_ids, total, masks, whole, rows


@pytest.mark.parametrize(("full_pages", "slot_base"), [(0, 0), (2, 0), (-1, 0), (4, 3)])
def test_v4_row_engine_stages_rows(ext, v4_row_engine, full_pages, slot_base):
    """copy_mode 9 on DeepSeek V4 pages, byte for byte against the reference.

    Each staged row moves its 576-byte value row and its 8-byte scale row to
    its token's place in both segments of the slot, nothing else is written
    (the 448-byte slot padding included), and the map points every remote
    token at its own row. Page-addressed staging packs a page's rows at the
    start of its own slot; token-addressed staging puts the whole pages first
    and packs the partial pages' rows after them, across slot boundaries.
    """
    engine = v4_row_engine
    token_rows = engine.addressing == "token"
    if token_rows and full_pages < 0:
        pytest.skip("token addressing stages partial pages only")
    fetch_seq = 100 + 10 * (full_pages + 1) + slot_base + (5 if token_rows else 0)
    topk, is_remote, offsets, page_ids, total, masks, whole, rows = _v4_publish(
        ext, engine, fetch_seq=fetch_seq, full_pages=full_pages, slot_base=slot_base
    )
    state = engine.wait_completion(fetch_seq)
    assert state[2] == 0, f"fault {state[2]}/{state[3]}"

    total = int(total.item())
    expected = _v4_expected_masks(full_pages)
    assert total == len(expected)
    masks_host = [m & 0xFFFFFFFFFFFFFFFF for m in masks[:total].cpu().tolist()]
    assert masks_host == expected
    assert whole[:total].cpu().tolist() == [int(m == V4_FULL) for m in expected]
    if token_rows:
        first_rows, stream = _v4_expected_staging_rows(expected)
        assert rows[:total].cpu().tolist() == first_rows
        # The partial rows must actually cross slot boundaries here.
        assert any(
            (f % V4_PAGE_ROWS) + m.bit_count() > V4_PAGE_ROWS
            for f, m in zip(first_rows, expected)
            if m != V4_FULL
        )
        assert stream < total * V4_PAGE_ROWS
        first_rows = [slot_base * V4_PAGE_ROWS + f for f in first_rows]
    else:
        first_rows = [(slot_base + p) * V4_PAGE_ROWS for p in range(total)]
    staging = engine.staging_host()
    _v4_assert_staging(
        staging, _v4_reference_staging(engine.staging_bytes, expected, first_rows)
    )

    indices, counts = ext.map_staging_token_indices(
        topk,
        is_remote,
        None,
        torch.arange(len(V4_LAYOUT), dtype=torch.int32, device=topk.device),
        offsets,
        page_ids,
        V4_PAGE_ROWS,
        engine.control_ptr,
        slot_base,
        row_masks=masks,
        staging_rows=rows,
    )
    assert engine.state()[2] == 0
    _v4_assert_map(staging, indices.cpu(), counts.cpu())


def test_v4_token_rows_past_the_event_fault(ext, v4_row_engine):
    """A token stream longer than the event's rows faults and publishes
    nothing: the producer would otherwise write another event's slots."""
    engine = v4_row_engine
    if engine.addressing != "token":
        pytest.skip("only token-addressed staging bounds the event by rows")
    _, stream = _v4_expected_staging_rows(_v4_expected_masks(1))
    engine.clear_fault()
    before = engine.state()
    _, _, _, _, total, _, _, _ = _v4_publish(
        ext, engine, fetch_seq=190, full_pages=1, max_rows=stream - 1
    )
    torch.accelerator.synchronize()
    state = engine.state()
    engine.clear_fault()
    assert state[2] == UKV_FAULT_CAPACITY_OVERFLOW, state
    assert state[0] == 0 and state[1] == before[1], "the round was published"
    assert int(total.item()) > 0


def test_v4_engine_faults_past_the_staging(ext, v4_row_engine):
    """Rows the wire places past the staging arena fault on the producer."""
    engine = v4_row_engine
    request_id = next(iter(V4_LAYOUT))
    page = next(iter(V4_LAYOUT[request_id][1]))
    engine.clear_fault()
    engine.arm_staging()
    engine.write_payload(
        fetch_seq=191,
        layer_index=V4_LAYER,
        request_ids=(request_id,),
        offsets=(0, 1),
        pages=(page,),
    )
    max_pages = int(ext.max_miss_pages())
    masks_offset = -(-(engine.pages_offset + 4 * max_pages) // 8) * 8
    rows_offset = masks_offset + 8 * max_pages
    engine.request[masks_offset : masks_offset + 8].copy_(
        torch.tensor([0b11], dtype=torch.int64).view(torch.uint8)
    )
    if engine.addressing == "token":
        # The page's two rows start at the last token of the arena.
        last_token = V4_CAPACITY_PAGES * V4_PAGE_ROWS - 1
        engine.request[rows_offset : rows_offset + 4].copy_(
            torch.tensor([last_token], dtype=torch.int32).view(torch.uint8)
        )
    else:
        # staging_slot_base: the page's own slot is one past the arena.
        engine.request[12:16].copy_(
            torch.tensor([V4_CAPACITY_PAGES], dtype=torch.int32).view(torch.uint8)
        )
    torch.accelerator.synchronize()
    engine.control[0:4].copy_(torch.tensor([1], dtype=torch.int32).view(torch.uint8))
    torch.accelerator.synchronize()
    state = engine.wait_fault()
    deadline = time.monotonic() + WAIT_TIMEOUT_S
    while engine.state()[1] != 191 and time.monotonic() < deadline:
        time.sleep(0.001)
    engine.clear_fault()
    assert state[2] == UKV_FAULT_ADDRESS_RANGE, state
    assert torch.all(engine.staging_host() == CANARY), "a faulted page was copied"


def test_v4_row_engine_rejects_mismatched_geometry(ext, v4_row_engine):
    """The engine starts only for a page geometry it was compiled for."""
    engine = v4_row_engine
    good = dict(engine.row_engine)
    engine.stop()
    try:
        for bad in (
            {**V4_ROW_ENGINE, "row_value_bytes": 584, "row_scale_bytes": 0},
            {**V4_ROW_ENGINE, "row_page_rows": 32},
            {"staging_token_rows": True},
        ):
            engine.row_engine = bad
            with pytest.raises(RuntimeError, match="copy_mode 9|token-addressed"):
                engine.start(use_tma=True, copy_mode=9, max_pages_per_request=32)
    finally:
        engine.row_engine = good
        engine.start(use_tma=True, copy_mode=9, max_pages_per_request=32)
        for request_id, (rows, _) in V4_LAYOUT.items():
            engine.install(request_id, rows)


@pytest.mark.parametrize("addressing", ["page", "token"])
def test_mla_page16_token_rows_and_wide_page_table_round_trip(ext, addressing):
    """GLM-5.1 / V3.2 16-token 656B single-segment pages round-trip under
    copy_mode 9 (both page- and token-addressed) across >8192 logical pages."""
    if not ext.has_tma():
        pytest.skip("copy_mode 9 requires TMA support")
    page_rows = 16
    row_bytes = 656
    payload_bytes = page_rows * row_bytes
    frame_stride = 4 * payload_bytes
    layer_offsets = (0, payload_bytes, 2 * payload_bytes, 3 * payload_bytes)
    num_phys_blocks = 16
    max_pages = 12672  # 202,752 / 16 (> 8192!)
    capacity_pages = 32
    token_mode = addressing == "token"

    engine = PeerFetchEngine(
        ext,
        0,
        pool_bytes=num_phys_blocks * frame_stride,
        capacity_pages=capacity_pages,
        payload_bytes=payload_bytes,
        frame_stride_bytes=frame_stride,
        destination_slot_bytes=payload_bytes,
        layer_offsets=layer_offsets,
        use_tma=True,
        copy_mode=9,
        max_requests=4,
        max_pages_per_request=max_pages,
        row_engine={
            "row_page_rows": page_rows,
            "row_value_bytes": row_bytes,
            "row_scale_bytes": 0,
            "staging_token_rows": token_mode,
        },
    )
    try:
        req_id = 0x5151_0001
        table = [0] * max_pages
        # Map sparse logical pages (including pages > 8192!) to distinct blocks.
        chosen_pages = [3, 511, 8191, 8192, 10500, 12671]
        for idx, lp in enumerate(chosen_pages):
            table[lp] = idx + 2
        engine.install(req_id, table)
        engine.arm_staging()

        dev = f"cuda:{engine.device}"
        # Select varying numbers of rows per page so widening picks top-2 pages.
        selections = [
            (3, [1, 7, 15]),
            (511, [0]),
            (8191, [2, 3, 4, 5, 14]),
            (8192, [0, 15]),
            (10500, [1, 2, 3, 4, 5, 6]),
            (12671, [9]),
        ]
        selected_tokens = [lp * page_rows + r for lp, rows in selections for r in rows]
        topk = torch.full((2, 64), -1, dtype=torch.int32, device=dev)
        is_remote = torch.zeros((2, 64), dtype=torch.bool, device=dev)
        half = len(selected_tokens) // 2
        topk[0, :half] = torch.tensor(selected_tokens[:half], dtype=torch.int32, device=dev)
        topk[1, : len(selected_tokens) - half] = torch.tensor(
            selected_tokens[half:], dtype=torch.int32, device=dev
        )
        is_remote[0, :half] = True
        is_remote[1, : len(selected_tokens) - half] = True
        is_valid = torch.ones((2,), dtype=torch.bool, device=dev)
        tok_to_req = torch.zeros((2,), dtype=torch.int32, device=dev)
        prefill_ids = torch.tensor([req_id], dtype=torch.int64, device=dev)

        masks = torch.zeros(capacity_pages, dtype=torch.int64, device=dev)
        whole = torch.zeros(capacity_pages, dtype=torch.uint8, device=dev)
        staging_rows = (
            torch.zeros(capacity_pages, dtype=torch.int32, device=dev)
            if token_mode
            else None
        )
        slot_base = 2
        layer_idx = 2
        offsets, page_ids, _ = ext.build_and_publish_plan(
            topk_indices=topk,
            is_remote=is_remote,
            is_valid=is_valid,
            token_to_request=tok_to_req,
            prefill_request_ids=prefill_ids,
            num_requests=1,
            storage_block_size=page_rows,
            fetch_seq=77,
            layer_index=layer_idx,
            staging_slot_base=slot_base,
            control_ptr=engine.control_ptr,
            request_ptr=engine.request_ptr,
            slot_wait_iters=100_000_000,
            max_miss_pages=capacity_pages,
            row_masks_out=masks,
            full_pages_per_request=2,
            whole_pages_out=whole,
            staging_rows_out=staging_rows,
            max_staging_rows=16 * page_rows if token_mode else 0,
        )
        out_idx = torch.empty_like(topk)
        out_cnt = torch.empty((2,), dtype=torch.int32, device=dev)
        ext.map_staging_token_indices_out(
            topk_indices=topk,
            is_remote=is_remote,
            is_valid=is_valid,
            token_to_request=tok_to_req,
            request_page_offsets=offsets,
            logical_page_ids=page_ids,
            storage_block_size=page_rows,
            staging_slot_base=slot_base,
            control_ptr=engine.control_ptr,
            staging_token_indices=out_idx,
            staging_token_counts=out_cnt,
            row_masks=masks,
            staging_rows=staging_rows,
        )
        ext.wait_completion_on_stream(
            engine.control_ptr,
            77,
            100_000_000,
            torch.cuda.current_stream(dev).cuda_stream,
        )
        torch.accelerator.synchronize()
        assert engine.state()[2] == 0
        assert int(whole[: len(chosen_pages)].sum().item()) == 2

        pool = pool_pattern(num_phys_blocks * frame_stride)
        staging = engine.staging_host()
        out_idx_cpu = out_idx.cpu()
        out_cnt_cpu = out_cnt.cpu()
        assert int(out_cnt_cpu[0]) == half
        assert int(out_cnt_cpu[1]) == len(selected_tokens) - half
        for r, row_toks in enumerate((selected_tokens[:half], selected_tokens[half:])):
            for c, tok in enumerate(row_toks):
                lp, lo = divmod(tok, page_rows)
                pb = table[lp]
                src_off = pb * frame_stride + layer_offsets[layer_idx] + lo * row_bytes
                dst_tok = int(out_idx_cpu[r, c])
                dst_off = dst_tok * row_bytes
                assert torch.equal(
                    staging[dst_off : dst_off + row_bytes],
                    pool[src_off : src_off + row_bytes],
                ), f"mismatch at tok={tok} (lp={lp}, lo={lo}) -> dst_tok={dst_tok}"
    finally:
        engine.close()
