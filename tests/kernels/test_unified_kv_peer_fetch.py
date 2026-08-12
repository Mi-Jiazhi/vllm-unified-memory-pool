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
        for name in ("control", "request", "staging"):
            handle, offset = setup[name]
            base = ext.open_region(handle, 0, device)
            opened.append(base)
            pointers[name] = base + offset

        conn.send(("ready", int(pattern.to(torch.int64).sum())))

        running = False
        while True:
            command, payload = conn.recv()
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
                )
                running = True
                conn.send(("started", ext.prefill_worker_running()))
            elif command == "stop":
                ext.prefill_stop_worker()
                running = False
                conn.send(("stopped", ext.prefill_worker_running()))
            elif command == "install":
                rows = torch.tensor(payload["rows"], dtype=torch.int32)
                evicted = ext.prefill_install_request(payload["request_id"], rows)
                conn.send(("installed", (ext.prefill_installed_count(), evicted)))
            elif command == "remove":
                removed = ext.prefill_remove_request(payload)
                conn.send(("removed", (removed, ext.prefill_installed_count())))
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
        max_requests: int = 8,
        max_pages_per_request: int = 64,
    ) -> None:
        self.ext = ext
        self.device = device
        self.pool_bytes = pool_bytes
        self.payload_bytes = payload_bytes
        self.frame_stride_bytes = frame_stride_bytes
        self.destination_slot_bytes = destination_slot_bytes
        self.layer_offsets = tuple(layer_offsets)
        self.staging_bytes = capacity_pages * destination_slot_bytes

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

        context = mp.get_context("spawn")
        self._conn, child_conn = context.Pipe()
        self._child = context.Process(
            target=_child_main, args=(child_conn,), daemon=True
        )
        self._child.start()
        self._conn.send(
            {
                "device": device,
                "pool_bytes": pool_bytes,
                "control": ext.export_region(self.control_ptr)[:2],
                "request": ext.export_region(self.request_ptr)[:2],
                "staging": ext.export_region(self.staging_ptr)[:2],
            }
        )
        _, checksum = self._expect("ready")
        expected = int(pool_pattern(pool_bytes).to(torch.int64).sum())
        assert checksum == expected, "packed pool differs between processes"
        self.start(
            use_tma=use_tma,
            max_requests=max_requests,
            max_pages_per_request=max_pages_per_request,
        )

    # -- child commands ----------------------------------------------------

    def _expect(self, tag: str):
        if not self._conn.poll(180):
            raise TimeoutError(f"prefill child did not answer {tag!r}")
        reply = self._conn.recv()
        assert reply[0] == tag, f"prefill child failed during {tag!r}: {reply[1]}"
        return reply

    def start(
        self,
        *,
        use_tma: bool,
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
                },
            )
        )
        assert self._expect("started")[1] is True

    def stop(self) -> None:
        self._conn.send(("stop", None))
        assert self._expect("stopped")[1] is False

    def install(self, request_id: int, rows: list[int]) -> int:
        self._conn.send(("install", {"request_id": request_id, "rows": rows}))
        _, (count, evicted) = self._expect("installed")
        assert count > 0
        return evicted

    def remove(self, request_id: int) -> bool:
        self._conn.send(("remove", request_id))
        return self._expect("removed")[1][0]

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
            for pointer in (self.control_ptr, self.request_ptr, self.staging_ptr):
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
