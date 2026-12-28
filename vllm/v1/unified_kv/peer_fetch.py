# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Both halves of the compact miss-page peer fetch driver (§9, §12–§15).

Two GPUs sharing one address space can move pages without ever routing a
descriptor list through the host: the consumer publishes a compact request into
memory the producer maps, the producer's resident copy engine drains it, and both
sides synchronize through release/acquire stores on shared words. The cost model
that makes this worthwhile is the absence of host round-trips, so the consumer's
whole job is to keep every step on the device — the completion wait is a tiny
spinning kernel on a side stream, not a Python poll.

The split between the two classes here mirrors the ownership rule the design
rests on. The consumer knows which logical pages it is missing and where they
must land; it never learns a producer physical block id. The producer alone
resolves logical pages against its own page table and knows its frame layout, so
every byte-geometry decision that depends on that layout lives on its side. What
crosses between them is a compact list of logical pages and a handful of shared
words.

Eligibility is decided entirely before anything is published, because once the
producer owns the request there is no way back to the host-mediated path.
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import socket
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from threading import Lock, RLock
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Serialize ownership selection, READY and IPC teardown, never reference hot paths.
_WRITEBACK_BINDING_LOCK = RLock()

# ForwardContext.additional_kwargs key used to defer a fault raised mid-forward
# until every TP rank can reach consensus and raise together (see
# gpu_model_runner.py's post-forward check and flashmla.py's decode-split path).
UKV_PEER_FETCH_FAULT_CTX_KEY = "ukv_peer_fetch_fault"

# Host-side synthetic fault code for a writeback that never completed within
# the bounded drain wait. Synthetic host codes start at 1000 so they can never
# collide with the device-side UkvFault enum, which is append-only.
UKV_FAULT_HOST_WRITEBACK_DRAIN_TIMEOUT = 1001
# A §14 eligibility failure after the session is READY. Before the strict
# default this silently fell back to the host-mediated path (up to 30x slower
# per affected layer); now it aborts the step through the TP consensus.
UKV_FAULT_HOST_INELIGIBLE = 1002

# Fail-closed by default: with a READY session, a fetch that cannot publish
# raises through the fault consensus instead of silently degrading to the
# host-mediated path. The pre-READY negotiation window still falls back (no
# producer has attached yet). UNIFIED_KV_PEER_FETCH_STRICT=0 restores the
# legacy silent fallback.
_PEER_FETCH_STRICT = os.environ.get("UNIFIED_KV_PEER_FETCH_STRICT", "1") == "1"


def peer_fetch_strict() -> bool:
    return _PEER_FETCH_STRICT


# Faults detected outside the forward pass -- connector notification handling
# runs in get_finished, after this step's fault check already consumed its
# input -- are latched here instead of raised on the spot. Raising there would
# unwind one rank while its siblings proceed into the next collective and hang.
# The model runner drains this latch on the next step: under the debug fault
# consensus every rank then aborts together, and by default (consensus off) the
# faulting rank aborts alone -- the same accepted trade the fetch path already
# makes, but now at a point that at least reports. First fault wins: with the
# engine already aborting, later ones are symptoms.
_DEFERRED_CONNECTOR_FAULT: tuple[str, str] | None = None
_DEFERRED_FAULT_LOCK = Lock()


def latch_connector_fault(source: str, detail: str) -> None:
    """Record a connector-side fault for the next TP consensus point."""
    global _DEFERRED_CONNECTOR_FAULT
    # Logged on the spot: the drain below only runs from the model runner, so a
    # fault latched while no further step is executed would leave no trace.
    logger.error("Unified KV connector fault (%s): %s", source, detail)
    with _DEFERRED_FAULT_LOCK:
        if _DEFERRED_CONNECTOR_FAULT is None:
            _DEFERRED_CONNECTOR_FAULT = (source, detail)


def take_connector_fault() -> tuple[str, str] | None:
    """Consume the latched connector fault, if any."""
    global _DEFERRED_CONNECTOR_FAULT
    with _DEFERRED_FAULT_LOCK:
        fault = _DEFERRED_CONNECTOR_FAULT
        _DEFERRED_CONNECTOR_FAULT = None
        return fault


class PeerFetchFault(RuntimeError):
    """A terminal fault reported by the device-side peer-fetch protocol.

    Distinct from ``RuntimeError`` so callers on the decode-split attention
    path can catch it specifically and defer the abort until every TP rank
    can raise together, instead of unwinding immediately and stranding
    siblings in a collective.
    """

    def __init__(self, fault_code: int, fault_detail: int) -> None:
        self.fault_code = fault_code
        self.fault_detail = fault_detail
        super().__init__(
            "Unified KV peer fetch faulted with code "
            f"{fault_code} (detail {fault_detail}); the fetch was already "
            "published, so there is no fallback."
        )


def _worker_module():
    """Import the MPS worker lazily.

    The worker lives under the connector package, whose ``__init__`` pulls in the
    whole NIXL stack; importing it at module scope would make this module part of
    that import cycle for no benefit.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
        unified_kv_mps_worker,
    )

    return unified_kv_mps_worker


# Env override for the GPU spin bounds. These are iteration counts inside a
# device-side spin loop with a 64ns nanosleep, not seconds: a bound exists so a
# lost producer surfaces as a fault instead of a hung decode step.
_SLOT_WAIT_ITERS = int(
    os.environ.get("VLLM_UKV_PEER_FETCH_SLOT_WAIT_ITERS", 20_000_000)
)
_COMPLETION_WAIT_ITERS = int(
    os.environ.get("VLLM_UKV_PEER_FETCH_COMPLETION_WAIT_ITERS", 200_000_000)
)
# UkvFault in csrc/unified_kv_mark.cuh.
_UKV_FAULT_DECODE_COMPLETION_TIMEOUT = 10
# plan.md §4 hard constraint: the flag spin waits on a local host thread, so
# its bound must exceed the publish kernel's in-kernel slot wait — otherwise a
# legitimately slow producer trips the flag timeout (misread as a local
# failure) before the slot timeout it should have surfaced as.
_FLAG_SPIN_ITERS = int(
    os.environ.get("VLLM_UKV_PEER_FETCH_FLAG_SPIN_ITERS", max(2 * _SLOT_WAIT_ITERS, 1))
)
# Phase B-1 kill switch (plan §8): publish+map on the backend publish thread.
_BACKEND_PUBLISH = os.environ.get("UNIFIED_KV_BACKEND_PUBLISH", "0") == "1"


def backend_publish_enabled() -> bool:
    return _BACKEND_PUBLISH


# Mirrors UKV_PIPELINE_SLOTS in csrc/unified_kv_peer_fetch: the pipelined copy
# modes keep one 128-byte-pitched page buffer plus an mbarrier per slot in
# shared memory.
_COPY_PIPELINE_SLOTS = 24
# Mode 6 fits its ring to the page size at launch and needs one slot per
# consumer warp of the default 128-thread CTA; the reserve covers the
# persistent kernel's static shared memory.
_COPY_MODE6_MIN_SLOTS = 3
_PERSISTENT_STATIC_SMEM_RESERVE = 16 * 1024
# copy_mode 9 copies only the selected token rows of each page.
COPY_MODE_ROW_MASKS = 9
# The page geometries copy_mode 9 has a row engine for, as (page rows, value
# bytes, scale bytes) per token: one contiguous 656-byte row per token (the
# DeepSeek V3.2 / GLM-5 fp8_ds_mla main cache), or the value rows of a page's
# tokens followed by their scale rows (DeepSeek V4).
ROW_LAYOUT_MLA = (64, 656, 0)
ROW_LAYOUT_MLA_32 = (32, 656, 0)
ROW_LAYOUT_MLA_16 = (16, 656, 0)
ROW_LAYOUT_DSV4 = (16, 576, 8)
_ROW_ENGINE_LAYOUTS = (
    ROW_LAYOUT_MLA,
    ROW_LAYOUT_MLA_32,
    ROW_LAYOUT_MLA_16,
    ROW_LAYOUT_DSV4,
)


def row_layout_payload_bytes(row_layout: tuple[int, int, int]) -> int:
    page_rows, value_bytes, scale_bytes = row_layout
    return page_rows * (value_bytes + scale_bytes)


def _resolve_copy_mode(
    copy_mode: int,
    *,
    payload_bytes: int,
    device: int,
    row_layout: tuple[int, int, int] | None = None,
) -> int:
    """Fit the requested copy mode to the page geometry.

    copy_mode 9 applies to the pages of a row engine's layout (``row_layout``
    of the producer's pages; None reads a 64 x 656 B payload as the V3.2
    layout); any other geometry falls back to mode 6. Pipelined modes whose
    slots overflow shared memory fall back to the legacy per-page copy:
    DeepSeek V4 page16 (9344 B) fits 24 slots in every pipelined mode,
    DeepSeek V3.2 64-token pages (41984 B) fit only mode 6, which shrinks its
    ring to the five slots that fit.
    """
    if copy_mode == COPY_MODE_ROW_MASKS:
        layout = row_layout
        if layout is None and payload_bytes == row_layout_payload_bytes(ROW_LAYOUT_MLA):
            layout = ROW_LAYOUT_MLA
        if (
            layout is not None
            and tuple(layout) in _ROW_ENGINE_LAYOUTS
            and payload_bytes == row_layout_payload_bytes(tuple(layout))
        ):
            return copy_mode
        logger.info(
            "Unified KV peer fetch copy_mode 9 has no row engine for %s pages "
            "of %d bytes; using copy_mode 6.",
            layout,
            payload_bytes,
        )
        copy_mode = 6
    if not 1 <= copy_mode <= 7:
        return copy_mode
    pitch = (payload_bytes + 127) & ~127
    limit = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    if copy_mode == 6:
        needed = _COPY_MODE6_MIN_SLOTS * (pitch + 8) + _PERSISTENT_STATIC_SMEM_RESERVE
    else:
        needed = _COPY_PIPELINE_SLOTS * (pitch + 8)
    if needed <= limit:
        return copy_mode
    logger.warning(
        "Unified KV peer fetch copy_mode %d needs %d B shared memory for "
        "%d-byte pages (limit %d); using copy_mode 0.",
        copy_mode,
        needed,
        payload_bytes,
        limit,
    )
    return 0


class _PublishWaitEventRing:
    """Reusable events for the main-thread record that gates each task.

    One event per task is recorded at submit time; the publish thread binds
    its cudaStreamWaitEvent within microseconds, far before the slot comes
    around again (depth 8 ≈ 8 layers of slack), so a re-record never rebinds
    an unconsumed wait.
    """

    _DEPTH = 8

    def __init__(self) -> None:
        self._events: list[torch.cuda.Event] = []
        self._cursor = 0

    def next(self) -> torch.cuda.Event:
        if not self._events:
            self._events = [torch.cuda.Event() for _ in range(self._DEPTH)]
        event = self._events[self._cursor]
        self._cursor = (self._cursor + 1) % self._DEPTH
        return event


class PeerFetchUnavailable(RuntimeError):
    """The fast path cannot be used for this batch; the caller falls back.

    Only ever raised before a request is published. Once ``request_ready`` goes
    to 1 the fetch is owned by the producer and any error is terminal.
    """


class PeerFetchRejected(RuntimeError):
    """This pairing can never use the fast path; it stays on the NIXL path."""


def _resolve_row_engine(
    requested: str, copy_mode: int, row_layout: tuple[int, int, int] | None
) -> str:
    """The copy_mode 9 row engine to ask the copy engine for.

    The candidate (A2 v42, compiled from ukv_copy_candidate_rows.cuh) exists
    for DeepSeek V4 pages only. ``auto`` stays a request for it there and is
    ``production`` elsewhere; the copy engine settles it against its
    extension.
    """
    if requested not in ("auto", "production", "candidate"):
        raise PeerFetchRejected(
            "UNIFIED_KV_PEER_FETCH_ROW_ENGINE must be auto, production or "
            f"candidate, got {requested!r}"
        )
    if requested == "auto" and (
        copy_mode != COPY_MODE_ROW_MASKS or tuple(row_layout or ()) != ROW_LAYOUT_DSV4
    ):
        return "production"
    return requested


def producer_row_engine(layout: PeerFetchPackedLayout, device: int) -> tuple[int, str]:
    """``(copy_mode, row_engine)`` a producer's copy engine runs its pages with.

    Copy-engine variant for the persistent kernel's page loop:
    9 = row masks (default): only the token rows each page's mask selects,
    for the row engines' page geometries; others fall back to 6.
    6 = producer/consumer warp specialization (one warp produces resolve
    metadata double-buffered while the other warps run independent copy
    pipelines). 5 = the warp-specialized variant, 0 = legacy synchronous
    per-page copy.
    """
    copy_mode = _resolve_copy_mode(
        int(
            os.environ.get("UNIFIED_KV_PEER_FETCH_COPY_MODE", str(COPY_MODE_ROW_MASKS))
        ),
        payload_bytes=int(layout.payload_bytes),
        device=device,
        row_layout=layout.row_layout,
    )
    row_engine = _resolve_row_engine(
        os.environ.get("UNIFIED_KV_PEER_FETCH_ROW_ENGINE", "auto"),
        copy_mode,
        layout.row_layout,
    )
    return copy_mode, row_engine


def require_row_engine(ext: Any, row_engine: str) -> None:
    """Refuse a peer-fetch extension built without the row engine asked for.

    Raises:
        RuntimeError: If ``row_engine`` asks for the candidate (A2 v42) and
            ``ext`` lacks it.
    """
    if row_engine in ("auto", "candidate") and not hasattr(ext, "candidate_rows_ctas"):
        raise RuntimeError(
            "Unified KV peer fetch runs DeepSeek V4 copy_mode 9 pages with the "
            f"A2 v42 row engine (UNIFIED_KV_PEER_FETCH_ROW_ENGINE={row_engine}), "
            "but the unified_kv_peer_fetch extension at "
            f"{getattr(ext, '__file__', '?')} was built without it. Rebuild "
            "and install it from this tree (cd csrc/unified_kv_peer_fetch && "
            "python setup.py install), or set "
            "UNIFIED_KV_PEER_FETCH_ROW_ENGINE=production."
        )


def local_host_identity() -> str:
    """Identify this kernel boot, not just this hostname.

    Memory handles are only meaningful within one kernel instance. Two
    containers on one machine share the boot id and can exchange handles;
    identical hostnames across machines cannot, so the boot id is the part that
    actually decides.
    """
    try:
        with open("/proc/sys/kernel/random/boot_id") as handle:
            boot_id = handle.read().strip()
    except OSError:
        boot_id = ""
    identity = f"{socket.gethostname()}:{boot_id}"
    if os.environ.get("UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP") == "1":
        # Test only: one host stands in for one host per pipeline stage, so a
        # pairing across stages is refused like a pairing across hosts.
        from vllm.distributed.parallel_state import get_pp_group

        identity += f"#pp{get_pp_group().rank_in_group}"
    return identity


def device_uuid(device: int) -> str:
    """Stable identity for one physical GPU, independent of enumeration order.

    Device ordinals are per-process (``CUDA_VISIBLE_DEVICES`` renumbers them), so
    the two sides cannot compare ordinals to decide whether they are talking
    about the same GPU.
    """
    properties = torch.cuda.get_device_properties(device)
    uuid = getattr(properties, "uuid", None)
    return str(uuid) if uuid is not None else ""


def find_device_by_uuid(uuid: str) -> int | None:
    """Translate a peer's GPU identity into a local ordinal.

    The peer names its GPU by UUID precisely because ordinals do not carry
    across processes; this is the inverse lookup that turns that name back into
    something the local driver accepts.
    """
    if not uuid:
        return None
    for device in range(torch.accelerator.device_count()):
        if device_uuid(device) == uuid:
            return device
    return None


@dataclass(frozen=True, kw_only=True)
class PeerFetchGeometry:
    """The consumer's half of the page geometry.

    Frame stride and per-layer offsets are deliberately absent: those describe
    the producer's allocation, and the consumer must not depend on them.
    """

    storage_block_size: int
    payload_bytes: int
    destination_slot_bytes: int

    def __post_init__(self) -> None:
        for name in (
            "storage_block_size",
            "payload_bytes",
            "destination_slot_bytes",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.destination_slot_bytes < self.payload_bytes:
            raise ValueError(
                f"destination slot {self.destination_slot_bytes} cannot hold "
                f"payload {self.payload_bytes}."
            )


def _fit_writeback_capacity(
    entries_per_desc: int,
    scratch_pages: int,
    descriptor_slots: int,
    max_entries: int,
    env: Mapping[str, str],
) -> tuple[int, int]:
    """Fit the writeback capacity to the extension's descriptor ABI.

    An explicit entry count above the ABI is an error. The default instead
    follows a smaller ABI, and so does the default scratch, so an older build
    runs exactly as it did before the default was raised.

    Returns:
        The (entries per descriptor, scratch pages) the session uses.
    """
    if entries_per_desc <= max_entries:
        return entries_per_desc, scratch_pages
    if "UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC" in env:
        raise ValueError(
            f"UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC={entries_per_desc} exceeds "
            f"this peer-fetch build's descriptor capacity {max_entries}; rebuild "
            "unified_kv_peer_fetch and unified_kv_lru together or lower it"
        )
    logger.warning(
        "Unified KV writeback default of %d entries per descriptor exceeds this "
        "peer-fetch build's capacity %d; using %d. Rebuild unified_kv_peer_fetch "
        "and unified_kv_lru for the larger default.",
        entries_per_desc,
        max_entries,
        max_entries,
    )
    if "UNIFIED_KV_WRITEBACK_SCRATCH_PAGES" not in env:
        scratch_pages = descriptor_slots * max_entries
    return max_entries, scratch_pages


# Producer-APC ring entry (csrc/unified_kv_peer_fetch): the overwritten slot's
# conserved layer ordinal above a 23-bit block id (up to 256 layers).
SWAPPED_RING_BLOCK_BITS = 23


def row_metadata_arena_bytes(
    configured: int | None,
    *,
    max_requests: int,
    max_pages_per_request: int,
    num_layers: int,
) -> int:
    """Byte cap of the producer's row-metadata arena.

    The engine cuts it into one chunk per installed request, each an int32 row
    and a uint32 epoch for every page of every layer. ``None`` gives every
    request-table slot a chunk.
    """
    if configured is not None:
        return configured
    return max_requests * max_pages_per_request * num_layers * 8


def decode_swapped_ring_entry(entry: int) -> tuple[int, int]:
    """Split a raw ring entry into ``(layer_ordinal, block_id)``."""
    return entry >> SWAPPED_RING_BLOCK_BITS, entry & (
        (1 << SWAPPED_RING_BLOCK_BITS) - 1
    )


# WritebackDescriptor header layout (csrc/unified_kv_peer_fetch): four uint32
# (ready, entry_count, layer_index, reserved), three uint64 (writeback_seq,
# required_fetch_seq, completion_seq), then two int32 (fault_code,
# fault_detail). The entries array follows; poll only ever needs the header.
_WRITEBACK_HEADER_BYTES = 48


class NvlsHotWbWorkspace:
    """Graph-static GPU workspace for zero-wave-quantization NVLS hot-page WB.

    Holds per-layer/per-request lazy-decay heat tables, double-buffered swap
    record rings, per-step metadata staging buffers, and the dedicated side
    stream + CUDA events anchored inside ``[wait_completion_L]``.
    """

    def __init__(
        self,
        *,
        ext: Any,
        device: torch.device,
        num_layers: int,
        max_req_slots: int,
        max_pages: int,
        max_batch_reqs: int = 256,
        max_swaps_per_req: int = 8,
    ) -> None:
        self._ext = ext
        self.device = device
        self.num_layers = int(num_layers)
        self.max_req_slots = int(max_req_slots)
        self.max_pages = int(max_pages)
        self.max_batch_reqs = int(max_batch_reqs)
        self.max_swaps_per_req = int(max_swaps_per_req)
        rec_bytes = int(ext.hot_swap_record_bytes())

        self.page_heat_fp16 = torch.zeros(
            (self.num_layers, self.max_req_slots, self.max_pages),
            dtype=torch.uint16,
            device=device,
        )
        self.page_last_step = torch.zeros(
            (self.num_layers, self.max_req_slots, self.max_pages),
            dtype=torch.int32,
            device=device,
        )
        cap_swaps = self.max_batch_reqs * self.max_swaps_per_req
        self.swap_buf = (
            torch.zeros((cap_swaps * rec_bytes,), dtype=torch.uint8, device=device),
            torch.zeros((cap_swaps * rec_bytes,), dtype=torch.uint8, device=device),
        )
        self.swap_count = (
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
        )
        self.layer_fetch_seqs = (
            torch.zeros((4,), dtype=torch.int32, device=device),
            torch.zeros((4,), dtype=torch.int32, device=device),
        )
        self.wb_scratch = torch.zeros((4,), dtype=torch.int32, device=device)
        self.step_dev = torch.zeros((1,), dtype=torch.int32, device=device)
        self.req_slot_ids_dev = torch.zeros(
            (self.max_batch_reqs,), dtype=torch.int32, device=device
        )
        self.req_gens_dev = torch.zeros(
            (self.max_batch_reqs,), dtype=torch.int32, device=device
        )
        self.req_num_pages_dev = torch.zeros(
            (self.max_batch_reqs,), dtype=torch.int32, device=device
        )
        self.wb_stream = torch.cuda.Stream(device=device)
        self._ev_dpm: dict[int, torch.cuda.Event] = {}
        self._ev_wb: dict[int, torch.cuda.Event] = {}

        self._id_to_slot: dict[int, int] = {}
        self._slot_order: list[int] = []
        self._free_slots: list[int] = list(range(self.max_req_slots - 1, -1, -1))
        self._host_step: int = 0
        self._last_prepared_key: tuple | None = None

    def events_for_layer(
        self, layer_index: int
    ) -> tuple[torch.cuda.Event, torch.cuda.Event]:
        ev_dpm = self._ev_dpm.get(layer_index)
        if ev_dpm is None:
            ev_dpm = torch.cuda.Event()
            ev_wb = torch.cuda.Event()
            self._ev_dpm[layer_index] = ev_dpm
            self._ev_wb[layer_index] = ev_wb
        else:
            ev_wb = self._ev_wb[layer_index]
        return ev_dpm, ev_wb

    def _assign_slot(self, prefill_request_id: int) -> int:
        slot = self._id_to_slot.get(prefill_request_id)
        if slot is not None:
            return slot
        if self._free_slots:
            slot = self._free_slots.pop()
        else:
            evicted_id = self._slot_order.pop(0)
            slot = self._id_to_slot.pop(evicted_id)
        self._id_to_slot[prefill_request_id] = slot
        self._slot_order.append(prefill_request_id)
        self.page_heat_fp16[:, slot, :].zero_()
        self.page_last_step[:, slot, :].zero_()
        return slot

    def release_request(self, prefill_request_id: int) -> None:
        slot = self._id_to_slot.pop(prefill_request_id, None)
        if slot is not None:
            if prefill_request_id in self._slot_order:
                self._slot_order.remove(prefill_request_id)
            self._free_slots.append(slot)

    def prepare_step(
        self,
        *,
        prefill_request_ids: Sequence[int],
        request_generations: Sequence[int] | None = None,
        prompt_logical_pages: Sequence[int] | None = None,
        fallback_pages: int | None = None,
        advance_step: bool = True,
    ) -> int:
        """Stage step-invariant request heat slots/gens/page caps before graph replay."""
        n = len(prefill_request_ids)
        if n > self.max_batch_reqs:
            raise ValueError(
                f"batch requests {n} exceeds hot-WB capacity {self.max_batch_reqs}"
            )
        slots = [self._assign_slot(int(rid)) for rid in prefill_request_ids]
        gens = (
            [int(g) for g in request_generations[:n]]
            if request_generations is not None and len(request_generations) >= n
            else [0] * n
        )
        default_pages = int(fallback_pages or self.max_pages)
        num_pages = (
            [min(int(p), self.max_pages) for p in prompt_logical_pages[:n]]
            if prompt_logical_pages is not None and len(prompt_logical_pages) >= n
            else [min(default_pages, self.max_pages)] * n
        )
        key = (tuple(slots), tuple(gens), tuple(num_pages))
        if key != self._last_prepared_key:
            self.req_slot_ids_dev[:n].copy_(
                torch.tensor(slots, dtype=torch.int32), non_blocking=True
            )
            self.req_gens_dev[:n].copy_(
                torch.tensor(gens, dtype=torch.int32), non_blocking=True
            )
            self.req_num_pages_dev[:n].copy_(
                torch.tensor(num_pages, dtype=torch.int32), non_blocking=True
            )
            self._last_prepared_key = key
        if advance_step:
            self._host_step += 1
            self.step_dev.fill_(self._host_step)
        return self._host_step

    def dpm_hot_wb_kwargs(
        self,
        *,
        layer_index: int,
        num_requests: int,
        hot_max_swaps: int,
        hot_threshold: float,
        hot_decay: float,
        protected_sink_pages: int = 2,
    ) -> dict[str, Any]:
        parity = int(layer_index) & 1
        return {
            "hot_max_swaps": int(hot_max_swaps),
            "hot_protected_sink_pages": int(protected_sink_pages),
            "hot_rel_threshold": float(hot_threshold),
            "hot_decay": float(hot_decay),
            "hot_step": 0,
            "hot_step_ptr": int(self.step_dev.data_ptr()),
            "hot_page_heat_fp16": self.page_heat_fp16,
            "hot_page_last_step": self.page_last_step,
            "hot_req_slot_ids": self.req_slot_ids_dev[:num_requests],
            "hot_req_gens": self.req_gens_dev[:num_requests],
            "hot_req_num_pages": self.req_num_pages_dev[:num_requests],
            "hot_swap_buf": self.swap_buf[parity],
            "hot_swap_count": self.swap_count[parity],
            "hot_layer_fetch_seqs": self.layer_fetch_seqs[parity],
        }

    def launch_swap_and_push(
        self,
        *,
        layer_index: int,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        session: PeerFetchSession,
        num_requests: int,
        hot_max_swaps: int,
        wb_ctas_override: int = 0,
    ) -> None:
        parity = int(layer_index) & 1
        sessions = (
            session.multi_sessions if session.is_multi_producer else (session,)
        )
        staging_ptrs = [int(s._staging.data_ptr()) for s in sessions]
        wb_ring_ptrs = [int(s.wb_push_ring_ptr) for s in sessions]
        control_ptrs = [int(s.control_ptr) for s in sessions]
        n_prod = max(1, len(sessions))
        if wb_ctas_override > 0:
            wb_ctas = min(16, max(1, int(wb_ctas_override)))
        else:
            wb_ctas = min(
                16, max(4, (int(num_requests) * max(1, int(hot_max_swaps))) // n_prod)
            )
        page_bytes = int(session.geometry.payload_bytes)
        row_bytes = int(page_bytes // max(1, int(session.geometry.storage_block_size)))
        self._ext.hot_swap_and_push_wb(
            self.swap_buf[parity],
            self.swap_count[parity],
            kv_cache,
            block_table,
            int(layer_index),
            staging_ptrs,
            wb_ring_ptrs,
            control_ptrs,
            self.wb_scratch,
            prev_layer_fetch_seqs=self.layer_fetch_seqs[parity],
            page_bytes=page_bytes,
            row_bytes=row_bytes,
            wb_ctas=wb_ctas,
            slot_wait_iters=_SLOT_WAIT_ITERS,
        )


class PeerFetchSession:
    """One consumer worker's peer-fetch session against one producer rank.

    A session holds a single in-flight fetch, so the shared request slot needs no
    queue: back-pressure is the slot's own ``request_ready`` word. The session
    exists before the producer has accepted anything and only reports ``ready``
    once the producer's copy engine is resident, so the provider's fallback
    decision never depends on a pending negotiation.
    """

    def __init__(
        self,
        *,
        device: int,
        staging_buffer: torch.Tensor,
        geometry: PeerFetchGeometry,
        namespace_id: int,
        use_tma: bool | None = None,
        max_pages_per_request: int | None = None,
    ) -> None:
        worker = _worker_module()
        self._worker = worker
        self._ext = worker.load_extension()
        self._device = int(device)
        self._geometry = geometry
        self._max_pages_per_request = (
            int(max_pages_per_request) if max_pages_per_request is not None else None
        )
        # The engine keeps one row slab per request, so it must be told which KV
        # group the consumer's logical page ids index into; the consumer's own
        # group numbering is the only place that is known.
        self._namespace_id = int(namespace_id)
        self._closed = False
        self._fetch_seq = 0
        self._ready = False
        self._rejected: str | None = None
        self._capabilities: dict[str, Any] = {}
        self._layer_index_by_name: dict[str, int] = {}
        # Phase B-1 backend publish state (UNIFIED_KV_BACKEND_PUBLISH): the
        # worker thread and its gating-event ring are created lazily on the
        # first backend publish; the flag buffer is allocated by the first
        # fused capture, which also fixes its address for the baked graphs.
        self._publish_worker = None
        self._publish_wait_ring: _PublishWaitEventRing | None = None
        self._publish_flags_ptr = 0
        self._publish_flags_num = 0
        self._multi_sessions: tuple[PeerFetchSession, ...] = ()
        self._multi_wait_table: torch.Tensor | None = None
        self._multi_wait_key: tuple[tuple[int, int], ...] | None = None

        if not staging_buffer.is_cuda or not staging_buffer.is_contiguous():
            raise ValueError("staging buffer must be contiguous CUDA memory.")
        if staging_buffer.device.index != self._device:
            raise ValueError(
                f"staging buffer is on device {staging_buffer.device.index}, "
                f"session is on {self._device}."
            )
        self._staging = staging_buffer
        self._staging_bytes = staging_buffer.numel() * staging_buffer.element_size()
        if self._staging_bytes < geometry.destination_slot_bytes:
            raise ValueError("staging buffer cannot hold a single page.")

        major, minor = torch.cuda.get_device_capability(self._device)
        if (major, minor) < (9, 0):
            raise ValueError(
                "Unified KV peer fetch requires SM90 or newer on the decode GPU, "
                f"found {major}.{minor}."
            )

        # §8.2: explicit cudaMalloc regions, exported as allocation base plus
        # offset. A caching-allocator sub-allocation cannot be exported, because
        # its handle would cover unrelated tensors in the same block.
        self._control_ptr = int(
            self._ext.alloc_device(self._ext.control_bytes(), self._device)
        )
        self._request_ptr = int(
            self._ext.alloc_device(self._ext.request_bytes(), self._device)
        )
        from vllm.v1.unified_kv.config import get_unified_kv_config

        config = get_unified_kv_config()
        # The arena is sized for token-addressed rows, so only an engine that
        # stages that way may serve this session (see mark_ready).
        self._token_staging = bool(getattr(config, "token_staging", False))
        self._writeback_enabled = bool(config.conserve_pool)
        self._writeback_descriptor_slots = (
            int(config.writeback_descriptor_slots) if self._writeback_enabled else 0
        )
        self._writeback_scratch_pages = (
            int(config.writeback_scratch_pages) if self._writeback_enabled else 0
        )
        self._writeback_entries_per_desc = (
            int(config.writeback_entries_per_desc) if self._writeback_enabled else 0
        )
        try:
            self._writeback_entries_per_desc, self._writeback_scratch_pages = (
                _fit_writeback_capacity(
                    self._writeback_entries_per_desc,
                    self._writeback_scratch_pages,
                    self._writeback_descriptor_slots,
                    int(self._ext.writeback_max_entries()),
                    os.environ,
                )
            )
        except ValueError:
            self._ext.free_device(self._request_ptr)
            self._ext.free_device(self._control_ptr)
            raise
        self._writeback_descriptor_ptr = 0
        self._writeback_scratch_ptr = 0
        self._conserve_pool = bool(config.conserve_pool)
        self._writeback_next_seq = 0
        self._writeback_inflight: dict[int, int] = {}
        self._native_writeback_ledger = None
        self._native_writeback_binding = False
        self._reference_writeback_bound = False
        # Lazily allocated pinned staging for read_writeback_descriptors_selected.
        self._writeback_status_pinned: torch.Tensor | None = None
        self._writeback_status_stream: torch.cuda.Stream | None = None
        # Route 2 NVLS: Decode listens for the Prefill-exported MC POSIX FD.
        self._nvls_enabled = bool(config.nvls_multicast)
        self._nvls_leader_only = bool(config.nvls_multicast and config.nvls_leader_only)
        self._nvls_tp_rank = 0
        self._nvls_alloc_bytes = 0
        self._nvls_listener = None
        self._nvls_socket_path: str | None = None
        self._nvls_mc_obj_id: int | None = None
        self._push_ring_ptr: int = 0
        self._push_ring_base: int = 0
        self._wb_push_ring_ptr: int = 0
        self._wb_push_ring_base: int = 0
        self._wb_owner_tp: int = -1
        self._wb_push_ring_advertised: bool = False
        self._hot_wb_ws: NvlsHotWbWorkspace | None = None
        if self._nvls_enabled:
            vmm_bytes = int(
                getattr(staging_buffer, "ukv_vmm_alloc_bytes", 0)
                or getattr(staging_buffer, "vmm_alloc_bytes", 0)
                or 0
            )
            # WorkerStagingWorkspace stashes the rounded size on the tensor;
            # fall back to numel only as a last resort (may fail MC bind).
            if vmm_bytes <= 0:
                vmm_bytes = int(self._staging_bytes)
            self._nvls_alloc_bytes = vmm_bytes
            if not hasattr(self._ext, "nvls_import_multicast") or not bool(
                self._ext.nvls_supported(self._device)
            ):
                raise RuntimeError(
                    "UNIFIED_KV_NVLS_MULTICAST=1 but this GPU/extension cannot "
                    "import Hopper multicast objects."
                )
        try:
            if self._writeback_enabled:
                descriptor_bytes = self._writeback_descriptor_slots * int(
                    self._ext.writeback_descriptor_bytes()
                )
                scratch_bytes = self._writeback_scratch_pages * int(
                    self._geometry.destination_slot_bytes
                )
                self._writeback_descriptor_ptr = int(
                    self._ext.alloc_device(descriptor_bytes, self._device)
                )
                self._writeback_scratch_ptr = int(
                    self._ext.alloc_device(scratch_bytes, self._device)
                )
        except Exception:
            if self._writeback_descriptor_ptr:
                self._ext.free_device(self._writeback_descriptor_ptr)
            if self._writeback_scratch_ptr:
                self._ext.free_device(self._writeback_scratch_ptr)
            self._ext.free_device(self._request_ptr)
            self._ext.free_device(self._control_ptr)
            raise
        # TMA is the default copy path: requested unless explicitly disabled
        # (use_tma=False), and only when the extension was built with TMA
        # support (sm_90+). A non-TMA build degrades to the scalar in-kernel
        # copy path rather than failing the negotiation.
        requested_tma = True if use_tma is None else bool(use_tma)
        self._use_tma = requested_tma and bool(self._ext.has_tma())

        # §13: the completion wait runs on a side stream so the main stream can
        # keep issuing local attention while the producer copies.
        self._side_stream = torch.cuda.Stream(device=self._device)
        self._published = torch.cuda.Event()
        self._fetch_done = torch.cuda.Event()
        # When the extension owns the publish/completion events, all three
        # call sites below must use it — mixing C++-owned and torch-owned
        # events across the chain would wait on events nobody records.
        self._ordered_events = all(
            hasattr(self._ext, name)
            for name in (
                "record_published",
                "wait_completion_ordered",
                "wait_fetch_done",
            )
        )
        # In-stream completion wait (CUDA-graph capturable): the spin kernel
        # reads this fetch's sequence from the request block, so one launch
        # serves both the eager path and a captured graph node. The pinned
        # snapshot buffer receives the control block through an async D2H
        # copy ordered behind the spin, so the host observes terminal faults
        # from pinned memory rather than a blocking null-stream memcpy.
        self._in_stream_completion = all(
            hasattr(self._ext, name)
            for name in ("wait_completion_stream", "snapshot_control")
        )
        self._control_snapshot: torch.Tensor | None = None
        self._snapshot_event: torch.cuda.Event | None = None
        self._snapshot_armed = False
        if self._in_stream_completion:
            # FetchControl is alignas(128), so the snapshot copy moves the
            # whole control_bytes() block; the four protocol words live in
            # the leading 16 bytes.
            self._control_snapshot = torch.empty(
                int(self._ext.control_bytes()) // 4,
                dtype=torch.int32,
                pin_memory=True,
            )
            self._snapshot_event = torch.cuda.Event()

    # --- capacity and eligibility ------------------------------------- #

    @property
    def max_batch_requests(self) -> int:
        return int(self._ext.max_batch_requests())

    @property
    def max_miss_pages(self) -> int:
        return int(self._ext.max_miss_pages())

    @property
    def max_pages_per_request(self) -> int:
        # An explicit model-derived value wins: the kernel default
        # (UKV_MAX_PAGES_PER_REQUEST=8192) sizes the producer's per-request row
        # chunk for 32x more pages than this model can ever have, and the row
        # arena's live-chunk count is the conservation concurrency ceiling.
        if self._max_pages_per_request is not None:
            return self._max_pages_per_request
        return int(self._ext.max_pages_per_request())

    @property
    def ready(self) -> bool:
        return self._ready and not self._closed

    @property
    def supports_in_stream_completion(self) -> bool:
        """The extension can spin and snapshot on the calling stream."""
        return self._in_stream_completion

    @property
    def control_ptr(self) -> int:
        """Device address of the shared FetchControl block, 0 once closed.

        Exposed for consumers that need the fetch-landed edge on a stream of
        their own (the admission worker's staging->persistent copies): the
        producer signals completion by storing into this block, so ordering
        against it is a spin on ``completion_seq``, not a CUDA event.
        """
        return 0 if self._closed else self._control_ptr

    @property
    def rejected(self) -> str | None:
        return self._rejected

    @property
    def capabilities(self) -> dict[str, Any]:
        return dict(self._capabilities)

    @property
    def row_masks(self) -> bool:
        """The producer copies only the rows each page's mask selects.

        True once a copy_mode 9 engine reported READY: every publish then
        carries row masks, and staged rows sit packed at the start of their
        slot, which every map has to address.
        """
        return int(self._capabilities.get("copy_mode", 0)) == COPY_MODE_ROW_MASKS

    @property
    def token_rows(self) -> bool:
        """The engine stages token-addressed: each publish carries every
        page's first staged row (FetchRequest::staging_rows), and the map
        addresses rows there instead of at the start of a page's slot."""
        return self._capabilities.get("staging_addressing") == "token"

    @property
    def geometry(self) -> PeerFetchGeometry:
        return self._geometry

    @property
    def request_ptr(self) -> int:
        return self._request_ptr

    @property
    def push_ring_ptr(self) -> int:
        return self._push_ring_ptr

    @property
    def wb_push_ring_ptr(self) -> int:
        return self._wb_push_ring_ptr

    @property
    def wb_owner_tp(self) -> int:
        return self._wb_owner_tp

    @property
    def nvls_hot_wb_ready(self) -> bool:
        if not (self._ready and self._conserve_pool and self._wb_push_ring_advertised):
            return False
        if not hasattr(self._ext, "hot_swap_and_push_wb"):
            return False
        if self._multi_sessions:
            return all(
                bool(getattr(s, "_wb_push_ring_advertised", False))
                for s in self._multi_sessions
            )
        return True

    def get_hot_wb_workspace(
        self,
        *,
        max_pages: int,
        max_req_slots: int = 64,
        max_batch_reqs: int = 256,
        max_swaps_per_req: int = 8,
    ) -> NvlsHotWbWorkspace:
        ws = self._hot_wb_ws
        num_layers = max(1, len(self._layer_index_by_name))
        if (
            ws is None
            or ws.max_pages < max_pages
            or ws.num_layers < num_layers
        ):
            ws = NvlsHotWbWorkspace(
                ext=self._ext,
                device=self._staging.device,
                num_layers=num_layers,
                max_req_slots=max_req_slots,
                max_pages=max(max_pages, 4096),
                max_batch_reqs=max_batch_reqs,
                max_swaps_per_req=max_swaps_per_req,
            )
            self._hot_wb_ws = ws
        return ws

    def drain_writebacks(self, timeout_iters: int = _SLOT_WAIT_ITERS) -> None:
        """Wait until all in-flight NVLS push writebacks owned by this TP rank drain."""
        if not hasattr(self._ext, "wait_wb_drained"):
            return
        sessions = self._multi_sessions if self._multi_sessions else (self,)
        for s in sessions:
            if s._wb_push_ring_ptr != 0 and s._control_ptr != 0 and not s._closed:
                self._ext.wait_wb_drained(s._control_ptr, int(timeout_iters))
        if any(s._wb_push_ring_ptr != 0 for s in sessions):
            torch.cuda.current_stream(self._device).synchronize()

    @property
    def staging_device(self) -> torch.device:
        return self._staging.device

    def set_peer_sessions(self, sessions: Sequence[PeerFetchSession]) -> None:
        """Bind the active multi-producer session list (slots 0..N-1).

        Slot 0 is always ``self``; additional slots are sibling sessions
        sharing the same staging buffer for other co-located DP producers.
        """
        self._multi_sessions = tuple(sessions) if len(sessions) > 1 else ()

    @property
    def multi_sessions(self) -> tuple[PeerFetchSession, ...]:
        return self._multi_sessions

    @property
    def is_multi_producer(self) -> bool:
        return len(self._multi_sessions) > 1

    def layer_index(self, layer_name: str) -> int:
        """Producer-side layer ordinal for this layer.

        The engine indexes its layer-offset array by this ordinal, and the array
        was derived from the producer's own packed regions, so the mapping has to
        come from the negotiated table rather than from local enumeration.
        """
        try:
            return self._layer_index_by_name[layer_name]
        except KeyError:
            raise PeerFetchUnavailable(
                f"layer {layer_name!r} has no negotiated producer layer index"
            ) from None

    def check_eligible(
        self,
        *,
        num_requests: int,
        prefill_request_ids: torch.Tensor,
        max_miss_pages: int,
        ids_host_validated: bool = False,
    ) -> None:
        """Apply every §14 precondition. Raises before anything is published.

        ``ids_host_validated`` skips the device-side positivity readback: the
        ``.item()`` sync drains the whole GPU pipeline, which cost 1.34s on
        the first fetch after CUDA-graph capture. Only pass it when the ids
        were already validated on the host (``resolve_request_ids`` rejects
        non-positive ids before staging them).
        """
        if not self.ready:
            raise PeerFetchUnavailable("peer fetch session is not READY")
        if num_requests <= 0:
            raise PeerFetchUnavailable("batch has no requests")
        if num_requests > self.max_batch_requests:
            raise PeerFetchUnavailable(
                f"batch has {num_requests} requests, capacity is "
                f"{self.max_batch_requests}"
            )
        if max_miss_pages > self.max_miss_pages:
            raise PeerFetchUnavailable(
                f"static miss-page bound {max_miss_pages} exceeds request "
                f"buffer capacity {self.max_miss_pages}"
            )
        if prefill_request_ids.numel() != num_requests:
            raise PeerFetchUnavailable(
                f"got {prefill_request_ids.numel()} producer ids for "
                f"{num_requests} requests"
            )
        # A zero id means the handoff never carried one, so this batch has a
        # request the producer's page table cannot resolve.
        if not ids_host_validated and not bool(
            torch.all(prefill_request_ids > 0).item()
        ):
            raise PeerFetchUnavailable("batch contains a missing prefill_request_id")

    # --- negotiation (§9 steps 2, 7, 8) -------------------------------- #

    def registration_payload(self) -> dict[str, Any]:
        """Everything the producer needs to accept or reject this session.

        The consumer describes itself and its buffers and asserts nothing about
        the producer's machine: same-host, peer-access, NVLink, MPS and SM checks
        are only answerable where the copy engine will actually run.
        """

        def region(pointer: int) -> dict[str, Any]:
            handle, offset, _ = self._ext.export_region(int(pointer))
            return {"handle": handle, "offset": int(offset)}

        payload = {
            "abi_version": int(self._worker.UKV_PEER_FETCH_ABI_VERSION),
            "host_identity": local_host_identity(),
            "decode_gpu_uuid": device_uuid(self._device),
            "use_tma": self._use_tma,
            "control_bytes": int(self._ext.control_bytes()),
            "request_bytes": int(self._ext.request_bytes()),
            "writeback_descriptor_bytes": int(self._ext.writeback_descriptor_bytes()),
            "writeback_entry_bytes": int(self._ext.writeback_entry_bytes()),
            "writeback_max_entries": int(self._ext.writeback_max_entries()),
            "writeback_enabled": self._writeback_enabled,
            "writeback_descriptor_slots": self._writeback_descriptor_slots,
            "writeback_scratch_pages": self._writeback_scratch_pages,
            "writeback_entries_per_desc": self._writeback_entries_per_desc,
            "conserve_pool": self._conserve_pool,
            "control": region(self._control_ptr),
            "request": region(self._request_ptr),
            # Route 2 NVLS allocates staging via CUDA VMM (cuMemCreate), which
            # cudaIpcGetMemHandle rejects; its POSIX phys FD moves via UDS.
            "staging": (
                None if self._nvls_enabled else region(self._staging.data_ptr())
            ),
            "staging_bytes": int(self._staging_bytes),
            "payload_bytes": int(self._geometry.payload_bytes),
            "destination_slot_bytes": int(self._geometry.destination_slot_bytes),
            "storage_block_size": int(self._geometry.storage_block_size),
            "namespace_id": self._namespace_id,
            "max_requests": self.max_batch_requests,
            "max_pages_per_request": self.max_pages_per_request,
            "staging_addressing": (
                "token" if getattr(self, "_token_staging", False) else "page"
            ),
        }
        if self._writeback_enabled:
            payload["writeback_descriptor"] = region(self._writeback_descriptor_ptr)
            payload["writeback_scratch"] = region(self._writeback_scratch_ptr)
            payload["writeback_descriptor_bytes_total"] = (
                self._writeback_descriptor_slots
                * int(self._ext.writeback_descriptor_bytes())
            )
            payload["writeback_scratch_bytes_total"] = (
                self._writeback_scratch_pages
                * int(self._geometry.destination_slot_bytes)
            )
        if self._nvls_enabled:
            payload["nvls"] = {
                "enabled": True,
                "alloc_bytes": int(self._nvls_alloc_bytes),
                "fd_socket": self._nvls_socket_path,
                "staging_bytes": int(self._staging_bytes),
            }
        return payload

    @property
    def nvls_follower_only(self) -> bool:
        """True on Decode TP1..K-1 when NVLS leader-only publish is active."""
        return bool(self._nvls_leader_only and self._nvls_tp_rank > 0)

    def ensure_nvls_listener(
        self,
        *,
        host_identity: str,
        consumer_engine_id: str,
        tp_rank: int,
        producer_engine_id: str = "",
    ) -> str:
        """Start the Decode-side UDS acceptor that receives the Prefill MC FD."""
        if not self._nvls_enabled:
            raise RuntimeError("NVLS listener requested but nvls_multicast is off")
        self._nvls_tp_rank = int(tp_rank)
        if self._nvls_listener is not None and self._nvls_socket_path is not None:
            return self._nvls_socket_path
        from vllm.v1.unified_kv.nvls_fd_broker import (
            NvlsDecodeListener,
            decode_nvls_socket_path,
        )

        path = decode_nvls_socket_path(
            host_identity,
            consumer_engine_id,
            tp_rank,
            producer_engine_id=producer_engine_id,
        )
        listener = NvlsDecodeListener(
            path=path,
            tp_rank=int(tp_rank),
            alloc_bytes=int(self._nvls_alloc_bytes),
            device=self._device,
            staging_ptr=int(self._staging.data_ptr()),
            ext=self._ext,
        )
        listener.start_background()
        self._nvls_listener = listener
        self._nvls_socket_path = str(path)
        return self._nvls_socket_path

    def finish_nvls_bind(self, timeout: float | None = None) -> int:
        """Block until Prefill's FD handshake has bound this staging into the MC."""
        if self._nvls_listener is None:
            raise RuntimeError("NVLS listener was never started")
        self._nvls_mc_obj_id = int(self._nvls_listener.wait(timeout=timeout))
        return self._nvls_mc_obj_id

    def mark_ready(
        self,
        *,
        capabilities: Mapping[str, Any],
        layer_index_by_name: Mapping[str, int],
    ) -> None:
        """Record ``UKV_GPU_READY``: the producer's engine is resident.

        A token-staging session refuses an engine that does not stage
        token-addressed rows of DeepSeek V4 pages: its arena cannot hold the
        pages any other engine would copy, and the host path cannot either,
        so the pairing fails closed instead of falling back.
        """
        if getattr(self, "_token_staging", False):
            raw_layout = tuple(capabilities.get("row_layout") or ())
            if (
                int(capabilities.get("copy_mode", 0)) != COPY_MODE_ROW_MASKS
                or capabilities.get("staging_addressing") != "token"
                or raw_layout not in _ROW_ENGINE_LAYOUTS
                or raw_layout[0] != int(self._geometry.storage_block_size)
                or row_layout_payload_bytes(raw_layout)
                != int(self._geometry.payload_bytes)
            ):
                reason = (
                    "token-addressed staging needs the producer's copy_mode 9 "
                    f"matching row engine, got capabilities {dict(capabilities)}"
                )
                self.mark_rejected(reason)
                latch_connector_fault("staging_addressing", reason)
                return
        with _WRITEBACK_BINDING_LOCK:
            if self._closed:
                raise RuntimeError("peer fetch session is closed")
            if getattr(self, "_native_writeback_binding", False):
                raise RuntimeError("native writeback ledger binding is in progress")
            native_ledger = getattr(self, "_native_writeback_ledger", None)
            if native_ledger is not None:
                # Validate against the native mapping before changing session state.
                native_ledger.activate(
                    {
                        str(name): int(index)
                        for name, index in layer_index_by_name.items()
                    }
                )
            self._capabilities = dict(capabilities)
            push_ring_info = capabilities.get("push_ring")
            if (
                push_ring_info
                and not self.nvls_follower_only
                and self._push_ring_ptr == 0
                and isinstance(push_ring_info, Mapping)
                and "handle_b64" in push_ring_info
            ):
                import base64

                pr_handle = base64.b64decode(str(push_ring_info["handle_b64"]))
                pr_offset = int(push_ring_info.get("offset", 0))
                pr_base = int(self._ext.open_region(pr_handle, 0, self._device))
                self._push_ring_base = pr_base
                self._push_ring_ptr = pr_base + pr_offset
            wb_ring_info = capabilities.get("wb_push_ring")
            if (
                wb_ring_info
                and isinstance(wb_ring_info, Mapping)
                and "handle_b64" in wb_ring_info
            ):
                owner_tp = int(wb_ring_info.get("owner_tp", 0))
                self._wb_owner_tp = owner_tp
                self._wb_push_ring_advertised = True
                if self._nvls_tp_rank == owner_tp and self._wb_push_ring_ptr == 0:
                    import base64

                    wb_handle = base64.b64decode(str(wb_ring_info["handle_b64"]))
                    wb_offset = int(wb_ring_info.get("offset", 0))
                    wb_base = int(self._ext.open_region(wb_handle, 0, self._device))
                    self._wb_push_ring_base = wb_base
                    self._wb_push_ring_ptr = wb_base + wb_offset
            self._layer_index_by_name = {
                str(name): int(index) for name, index in layer_index_by_name.items()
            }
            if self._writeback_enabled and (
                len(self._layer_index_by_name) > self._writeback_descriptor_slots
            ):
                logger.warning(
                    "Unified KV writeback has %d descriptor slots for %d layers; "
                    "layers sharing a slot lose admissions while it is in flight. "
                    "Set UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS >= %d.",
                    self._writeback_descriptor_slots,
                    len(self._layer_index_by_name),
                    len(self._layer_index_by_name),
                )
            self._rejected = None
            self._ready = True
            logger.info(
                "Unified KV peer fetch READY (tma=%s, layers=%d, caps=%s)",
                self._use_tma,
                len(self._layer_index_by_name),
                self._capabilities,
            )
            if native_ledger is None:
                self._maybe_start_writeback_watchdog()
                self._maybe_start_pf_watchdog()

    def _maybe_start_pf_watchdog(self) -> None:
        """Debug watchdog (UNIFIED_KV_PF_WATCHDOG=1): record control state.

        Appends JSON lines (state changes plus a 5s heartbeat) to
        ``/tmp/ukv_pf_watchdog_decode_<pid>.jsonl``. The timeline of
        ``request_ready`` / ``completion_seq`` / ``fault_code`` versus the
        consumer's ``fetch_seq`` is what distinguishes a wedged producer
        engine (slot stuck at 1, completion frozen) from a healthy one, and
        shows which fault code appeared first.
        """
        if os.environ.get("UNIFIED_KV_PF_WATCHDOG", "0") != "1":
            return
        import json
        import threading

        path = f"/tmp/ukv_pf_watchdog_decode_{os.getpid()}.jsonl"
        out = open(path, "a", buffering=1)  # noqa: SIM115

        def _poll() -> None:
            last: tuple | None = None
            heartbeat = 0.0
            while self._ready and not self._closed:
                try:
                    state = self._ext.read_control(self._control_ptr)
                    record = (
                        int(state[0]),
                        int(state[1]),
                        int(state[2]),
                        int(state[3]),
                        self._fetch_seq,
                    )
                    now = time.time()
                    if record != last or now - heartbeat >= 5.0:
                        heartbeat = now
                        out.write(
                            json.dumps(
                                {
                                    "t": round(now, 3),
                                    "request_ready": record[0],
                                    "completion_seq": record[1],
                                    "fault_code": record[2],
                                    "fault_detail": record[3],
                                    "fetch_seq": record[4],
                                }
                            )
                            + "\n"
                        )
                        last = record
                except Exception as exc:
                    out.write(
                        json.dumps({"t": round(time.time(), 3), "error": repr(exc)})
                        + "\n"
                    )
                time.sleep(0.25)

        threading.Thread(target=_poll, name="ukv-pf-watchdog", daemon=True).start()

    def _maybe_start_writeback_watchdog(self) -> None:
        """Debug watchdog (UNIFIED_KV_WB_WATCHDOG=1): log stalled descriptors.

        A descriptor that stays ready=1 without completing means the
        producer's writeback worker stopped retiring work without faulting.
        Logging its required_fetch_seq against the control block's
        completion_seq distinguishes "gate never satisfied" from "kernel
        wedged with the gate satisfied".
        """
        if os.environ.get("UNIFIED_KV_WB_WATCHDOG") != "1":
            return
        if not self._writeback_enabled:
            return
        import threading

        def _watch() -> None:
            first_seen: dict[int, float] = {}
            while self._ready and not self._closed:
                try:
                    states = self.read_writeback_descriptors()
                    _, completion_seq, fault_code, _ = self.read_control()
                    now = time.monotonic()
                    live = set()
                    for slot, state in enumerate(states):
                        ready, wb_seq = state[0], state[1]
                        if ready == 0:
                            continue
                        live.add(slot)
                        first_seen.setdefault(slot, now)
                        age = now - first_seen[slot]
                        if age > 10.0:
                            logger.warning(
                                "UKV wb watchdog: descriptor slot=%d ready "
                                "for %.1fs (writeback_seq=%d, "
                                "required_fetch_seq=%d, layer_index=%d); "
                                "control completion_seq=%d fault=%d",
                                slot,
                                age,
                                wb_seq,
                                state[5],
                                state[6],
                                completion_seq,
                                fault_code,
                            )
                    for slot in list(first_seen):
                        if slot not in live:
                            del first_seen[slot]
                except Exception:
                    logger.exception("UKV wb watchdog poll failed")
                time.sleep(5.0)

        threading.Thread(target=_watch, name="ukv-wb-watchdog", daemon=True).start()

    def mark_rejected(self, reason: str) -> None:
        """Record ``UKV_GPU_REJECT``: this pairing stays on the NIXL path."""
        self._ready = False
        self._rejected = reason
        logger.info("Unified KV peer fetch rejected by the producer: %s", reason)

    # --- the fetch itself (§13 ordering) ------------------------------- #
    # No host-issued slot wait: ukv_publish_miss_pages_kernel spins on
    # ``request_ready`` immediately before writing the request payload, and
    # that in-kernel spin is the only wait that can skip the write on
    # timeout, so it alone carries the ordering. A former side-stream
    # pre-wait existed to overlap the spin with host enqueue time but cost
    # ~22us of host choreography per layer on the common no-wait path.

    def publish(
        self,
        *,
        topk_indices: torch.Tensor,
        is_remote: torch.Tensor,
        is_valid: torch.Tensor,
        token_to_request: torch.Tensor,
        prefill_request_ids: torch.Tensor,
        num_requests: int,
        layer_index: int,
        staging_slot_base: int = 0,
        row_masks_out: torch.Tensor | None = None,
        full_pages_per_request: int = -1,
        whole_pages_out: torch.Tensor | None = None,
        max_miss_pages: int = 0,
        staging_rows_out: torch.Tensor | None = None,
        max_staging_rows: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Step 3: build the compact plan and release-store ``request_ready=1``.

        Returns ``(request_page_offsets, logical_page_ids, total_pages,
        fetch_seq)``. Everything after this point is terminal on error: the
        producer already owns the slot.

        With :attr:`row_masks`, ``row_masks_out`` (int64, one entry per
        compact page) receives each page's staged rows, ``whole_pages_out``
        (uint8, same length) flags the pages staged whole, and
        ``full_pages_per_request`` of each request's most-selected pages are
        staged whole (all of them when negative, none when zero).
        ``max_miss_pages`` (0: no cap below the wire maximum) is the number of
        pages the event owns; a round past it faults. With :attr:`token_rows`,
        ``staging_rows_out`` (int32, like ``row_masks_out``) receives each
        page's first token in the event's token stream, which must stay
        within the event's ``max_staging_rows``.
        """
        masks = self._row_mask_args(
            row_masks_out,
            full_pages_per_request,
            whole_pages_out,
            staging_rows_out,
            max_staging_rows,
        )
        if max_miss_pages:
            masks["max_miss_pages"] = int(max_miss_pages)
        self._fetch_seq += 1
        fetch_seq = self._fetch_seq
        offsets, page_ids, total = self._ext.build_and_publish_plan(
            topk_indices,
            is_remote,
            is_valid,
            token_to_request,
            prefill_request_ids,
            int(num_requests),
            self._geometry.storage_block_size,
            fetch_seq,
            int(layer_index),
            self._control_ptr,
            self._request_ptr,
            _SLOT_WAIT_ITERS,
            0,
            int(staging_slot_base),
            **masks,
            **({"follower_only": True} if self.nvls_follower_only else {}),
        )
        # Step 5: the side stream may only start waiting for completion after
        # the request is visible, so it waits on an event recorded here. The
        # native recorder takes the raw handle, which skips building a Stream
        # wrapper (~9us per layer under stack profiling).
        if self._ordered_events:
            self._ext.record_published(torch._C._cuda_getCurrentRawStream(self._device))
        else:
            self._published.record(torch.cuda.current_stream(self._device))
        return offsets, page_ids, total, fetch_seq

    def _row_mask_args(
        self,
        row_masks_out: torch.Tensor | None,
        full_pages_per_request: int,
        whole_pages_out: torch.Tensor | None,
        staging_rows_out: torch.Tensor | None,
        max_staging_rows: int,
    ) -> dict[str, Any]:
        """build_and_publish_plan's copy_mode 9 arguments for this engine."""
        if not self.row_masks:
            return {}
        if row_masks_out is None or whole_pages_out is None:
            raise ValueError(
                "a copy_mode 9 publish needs row_masks_out and whole_pages_out"
            )
        args: dict[str, Any] = {
            "row_masks_out": row_masks_out,
            "full_pages_per_request": int(full_pages_per_request),
            "whole_pages_out": whole_pages_out,
        }
        if self.token_rows:
            if staging_rows_out is None or max_staging_rows <= 0:
                raise ValueError(
                    "a token-addressed publish needs staging_rows_out and "
                    "max_staging_rows"
                )
            args["staging_rows_out"] = staging_rows_out
            args["max_staging_rows"] = int(max_staging_rows)
        return args

    # --- fused publish (UNIFIED_KV_FUSED_PUBLISH) -------------------------- #

    @property
    def supports_fused_publish(self) -> bool:
        if not hasattr(self._ext, "publish_and_map"):
            return False
        if self.token_rows:
            from vllm.v1.unified_kv.fused_publish import TOKEN_FUSED_PUBLISH

            return TOKEN_FUSED_PUBLISH and hasattr(self._ext, "fused_map_node")
        return True

    def reserve_fetch_seq(self) -> int:
        """Allocate the next fetch sequence ahead of its publish."""
        self._fetch_seq += 1
        return self._fetch_seq

    def publish_and_map(
        self,
        *,
        reservation,
        topk_indices: torch.Tensor,
        is_remote: torch.Tensor,
        is_valid: torch.Tensor,
        staging_slot_base: int,
        offsets_out: torch.Tensor,
        page_ids_out: torch.Tensor,
        total_out: torch.Tensor,
        out_indices: torch.Tensor,
        out_counts: torch.Tensor,
        row_masks_out: torch.Tensor | None = None,
        whole_pages_out: torch.Tensor | None = None,
        max_miss_pages: int = 0,
        grouping: tuple[torch.Tensor, int] | None = None,
        staging_rows_out: torch.Tensor | None = None,
        max_staging_rows: int = 0,
    ) -> None:
        """Steps 3-4 of a :class:`PublishReservation` marked by detect_mark.

        With ``grouping`` (packed buffer, flag length) it also writes the
        admission worker's page grouping for the reservation's pages cap.

        Fills the plan buffers and the staging token indices exactly as
        :meth:`publish` followed by :meth:`map_staging_token_indices`, and
        release-stores ``request_ready=1``. Terminal on error from here on.
        """
        if self.row_masks != reservation.row_masks:
            raise RuntimeError("the reservation's row-mask mode is stale")
        if self.row_masks and (row_masks_out is None or whole_pages_out is None):
            raise ValueError(
                "a copy_mode 9 publish needs row_masks_out and whole_pages_out"
            )
        if self.token_rows and (staging_rows_out is None or max_staging_rows <= 0):
            raise ValueError(
                "a token-addressed publish_and_map needs staging_rows_out and "
                "max_staging_rows"
            )
        dpm = getattr(reservation, "detect_publish_map_args", None)
        if dpm is not None:
            dpm_multi_kwargs: dict[str, Any] = {}
            if reservation.multi_sessions and reservation.producer_slots is not None:
                dpm_multi_kwargs = dict(
                    req_producer_slots=reservation.producer_slots,
                    multi_control_ptrs=[
                        int(s.control_ptr) for s in reservation.multi_sessions
                    ],
                    multi_request_ptrs=[
                        int(s.request_ptr) for s in reservation.multi_sessions
                    ],
                    multi_fetch_seqs=[int(seq) for seq in reservation.multi_fetch_seqs],
                    multi_push_ring_ptrs=[
                        int(s.push_ring_ptr) for s in reservation.multi_sessions
                    ],
                )
            tb_kwargs: dict[str, Any] = {}
            tb_args = dpm["token_buffer_args"]
            if tb_args is not None:
                tb_kwargs = dict(
                    tb_tags=tb_args[0],
                    tb_last=tb_args[1],
                    tb_score=tb_args[2],
                    tb_blocks=tb_args[3],
                    tb_row_ids=tb_args[4],
                    tb_seq_lens=tb_args[5],
                    tb_stats=tb_args[6],
                    tb_layer=int(tb_args[7]),
                    tb_policy=int(tb_args[8]),
                    tb_log2_decay=float(tb_args[9]),
                )
            dpm_flags = int(dpm.get("flags", 0))
            if self.nvls_follower_only:
                dpm_flags |= 1 << 3  # kDpmFlagFollowerOnly
            hot_wb_kwargs: dict[str, Any] = dict(dpm.get("hot_wb_kwargs") or {})
            self._ext.detect_publish_map(
                topk_indices,
                dpm["block_table"],
                dpm["token_to_req"],
                is_valid,
                dpm["mask_out"],
                dpm["global_out"],
                dpm["len_out"],
                self._geometry.storage_block_size,
                reservation.acc.page_stride,
                int(dpm["active_pages"]),
                offsets_out,
                page_ids_out,
                total_out,
                row_masks_out,
                reservation.full_pages_per_request,
                whole_pages_out,
                staging_rows_out,
                int(max_staging_rows),
                reservation.prefill_request_ids,
                reservation.num_requests,
                reservation.fetch_seq,
                reservation.layer_index,
                int(staging_slot_base),
                self._control_ptr,
                self._request_ptr,
                _SLOT_WAIT_ITERS,
                0,
                int(max_miss_pages),
                out_indices,
                out_counts,
                cand_out=dpm["candidates"],
                flags=dpm_flags,
                push_ring_ptr=int(self._push_ring_ptr),
                **tb_kwargs,
                **dpm_multi_kwargs,
                **hot_wb_kwargs,
            )
            reservation.published = True
            if not self._in_stream_completion:
                if self._ordered_events:
                    self._ext.record_published(
                        torch._C._cuda_getCurrentRawStream(self._device)
                    )
                else:
                    self._published.record(torch.cuda.current_stream(self._device))
            return
        acc = reservation.acc
        multi_kwargs: dict[str, Any] = {}
        if reservation.multi_sessions and reservation.producer_slots is not None:
            multi_kwargs = dict(
                req_producer_slots=reservation.producer_slots,
                multi_control_ptrs=[
                    int(s.control_ptr) for s in reservation.multi_sessions
                ],
                multi_request_ptrs=[
                    int(s.request_ptr) for s in reservation.multi_sessions
                ],
                multi_fetch_seqs=[int(seq) for seq in reservation.multi_fetch_seqs],
            )
        self._ext.publish_and_map(
            acc.bitmap,
            acc.row_mask_acc if reservation.row_masks else None,
            acc.selected_counts if reservation.counts else None,
            acc.sync,
            acc.page_stride,
            offsets_out,
            page_ids_out,
            total_out,
            row_masks_out if reservation.row_masks else None,
            reservation.full_pages_per_request,
            whole_pages_out if reservation.row_masks else None,
            reservation.prefill_request_ids,
            reservation.num_requests,
            reservation.fetch_seq,
            reservation.layer_index,
            int(staging_slot_base),
            self._control_ptr,
            self._request_ptr,
            _SLOT_WAIT_ITERS,
            0,
            int(max_miss_pages),
            topk_indices,
            is_remote,
            is_valid,
            reservation.token_to_request,
            self._geometry.storage_block_size,
            out_indices,
            out_counts,
            **(
                {}
                if grouping is None
                else dict(
                    selected=acc.selected,
                    packed=grouping[0],
                    packed_pages_cap=reservation.grouping_pages_cap,
                    packed_flag_len=grouping[1],
                    packed_counts=reservation.grouping_counts,
                )
            ),
            **(
                dict(
                    staging_rows_out=staging_rows_out,
                    max_staging_rows=int(max_staging_rows),
                )
                if self.token_rows
                else {}
            ),
            **multi_kwargs,
            **(
                {"active_words": int(reservation.active_words)}
                if reservation.active_words > 0
                else {}
            ),
            **({"follower_only": True} if self.nvls_follower_only else {}),
        )
        reservation.published = True
        # Only the side-stream completion wait consumes the published event.
        if not self._in_stream_completion:
            if self._ordered_events:
                self._ext.record_published(
                    torch._C._cuda_getCurrentRawStream(self._device)
                )
            else:
                self._published.record(torch.cuda.current_stream(self._device))

    # --- Phase B-1: backend publish (plan §6) ------------------------------ #

    def ensure_publish_flags(self, num_slots: int) -> int:
        """Allocate (once) the publish-flag buffer; return its base pointer.

        The address is baked into captured fused graphs, so the buffer is
        allocated on first use and never resized; ``num_slots`` must already
        cover every publishing layer.
        """
        if self._publish_flags_ptr == 0:
            self._publish_flags_ptr = int(self._ext.alloc_publish_flags(int(num_slots)))
            self._publish_flags_num = int(num_slots)
            self._warm_publish_flag_scheduling()
            if backend_publish_enabled():
                # Create the worker in this startup/capture window so its
                # warm-up (kernel module loads + ring allocation) never lands
                # on the live path.
                self._ensure_publish_worker()
        elif num_slots > self._publish_flags_num:
            raise RuntimeError(
                f"publish flags sized for {self._publish_flags_num} slots, "
                f"need {num_slots}: the buffer address is baked into captured "
                "graphs and cannot be reallocated"
            )
        return self._publish_flags_ptr

    def _warm_publish_flag_scheduling(self) -> None:
        """Absorb the one-shot cross-stream scheduling cold start.

        Measured on this platform (H20, GSP): the first time a long-running
        spin kernel is in flight while another stream launches a kernel, the
        second launch is held until the spin exits; every later pair
        overlaps normally. Left to chance, the victim would be the first
        live step's flag spin vs. the publish thread's release — a spurious
        local-publish timeout. Run one bounded spin + side-stream release
        pair here, at capture time before any traffic, so the cold start is
        paid where its ~0.5s cost is invisible. The spin's bound is small so
        a cold start self-terminates; the flag and fault word are cleared
        afterwards.
        """
        slot_ptr = self.publish_flag_slot_ptr(0)
        side = torch.cuda.Stream(device=self._device)
        self._ext.spin_publish_flag(slot_ptr, 2_000_000, self.publish_fault_word_ptr())
        with torch.cuda.stream(side):
            self._ext.set_publish_flag(slot_ptr)
        torch.accelerator.synchronize(self._device)
        self.clear_publish_flags()
        torch.accelerator.synchronize(self._device)

    def publish_flag_slot_ptr(self, slot: int) -> int:
        """Device address of one layer's publish flag."""
        if self._publish_flags_ptr == 0:
            raise RuntimeError("publish flags not allocated")
        if not 0 <= slot < self._publish_flags_num:
            raise ValueError(f"publish flag slot {slot} out of range")
        return self._publish_flags_ptr + 4 * slot

    def publish_fault_word_ptr(self) -> int:
        """Device address of the local publish-timeout fault word."""
        if self._publish_flags_ptr == 0:
            raise RuntimeError("publish flags not allocated")
        return self._publish_flags_ptr + 4 * self._publish_flags_num

    def read_publish_fault(self) -> int:
        """Host readback of the local publish fault word (0 = no fault)."""
        if self._publish_flags_ptr == 0:
            return 0
        return int(
            self._ext.read_publish_fault(
                self._publish_flags_ptr, self._publish_flags_num
            )
        )

    def clear_publish_flags(self) -> None:
        """P0-4: reset all flags after a fault or a fallback.

        Async on the current (main) stream, which program-orders the memset
        before the next step's first publish enqueue.
        """
        if self._publish_flags_ptr != 0:
            self._ext.clear_publish_flags(
                self._publish_flags_ptr, self._publish_flags_num
            )

    def _ensure_publish_worker(self) -> None:
        """Create the backend publish worker and block on its warm-up."""
        if self._publish_worker is None:
            self._publish_worker = self._ext.PublishWorker(self._device)
            self._publish_wait_ring = _PublishWaitEventRing()
            self._publish_worker.wait_ready()
            logger.info(
                "Unified KV backend publish worker ready (device=%d, flag_slots=%d)",
                self._device,
                self._publish_flags_num,
            )
            return
        self._publish_worker.wait_ready()

    def backend_publish(
        self,
        *,
        topk_i32: torch.Tensor,
        is_remote: torch.Tensor,
        is_valid: torch.Tensor,
        token_to_request: torch.Tensor,
        prefill_request_ids: torch.Tensor,
        num_requests: int,
        layer_index: int,
        staging_slot_base: int,
        out_indices: torch.Tensor,
        out_counts: torch.Tensor,
        flag_slot_ptr: int,
        row_masks_out: torch.Tensor | None = None,
        full_pages_per_request: int = -1,
        whole_pages_out: torch.Tensor | None = None,
        staging_rows_out: torch.Tensor | None = None,
        max_staging_rows: int = 0,
    ) -> tuple[int, int]:
        """Enqueue the publish+map pair on the backend publish thread.

        The main thread allocates the fetch sequence (allocation order ==
        publish order, since this is the only allocator and the queue is
        FIFO) and records the gating event on the current stream; that
        record point follows this layer's detect launch and the previous
        layer's fused replay + consumed record, covering both ordering
        edges the publish thread needs. Returns (task_id, fetch_seq).
        """
        if self._publish_worker is None:
            # Normally created at flag allocation (startup); this is the
            # defensive path for a session that never captured fused graphs.
            self._ensure_publish_worker()
        assert self._publish_wait_ring is not None
        wait_event = self._publish_wait_ring.next()
        wait_event.record(torch.cuda.current_stream(self._device))
        self._fetch_seq += 1
        fetch_seq = self._fetch_seq
        task = self._ext.PublishTask()
        task.topk_i32 = topk_i32
        task.is_remote = is_remote
        task.is_valid = is_valid
        task.token_to_request = token_to_request
        task.prefill_request_ids = prefill_request_ids
        task.out_indices = out_indices
        task.out_counts = out_counts
        masks = self._row_mask_args(
            row_masks_out,
            full_pages_per_request,
            whole_pages_out,
            staging_rows_out,
            max_staging_rows,
        )
        if masks:
            task.row_masks_out = masks["row_masks_out"]
            task.whole_pages_out = masks["whole_pages_out"]
            task.full_pages_per_request = masks["full_pages_per_request"]
        if "staging_rows_out" in masks:
            task.staging_rows_out = masks["staging_rows_out"]
            task.max_staging_rows = masks["max_staging_rows"]
        task.num_requests = int(num_requests)
        task.storage_block_size = int(self._geometry.storage_block_size)
        task.fetch_seq = int(fetch_seq)
        task.layer_index = int(layer_index)
        task.staging_slot_base = int(staging_slot_base)
        task.slot_wait_iters = _SLOT_WAIT_ITERS
        task.control_ptr = self._control_ptr
        task.request_ptr = self._request_ptr
        task.flag_slot_ptr = int(flag_slot_ptr)
        task.wait_event = int(wait_event.cuda_event)
        task_id = int(self._publish_worker.submit(task))
        return task_id, fetch_seq

    def publish_outputs(
        self, task_id: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(request_page_offsets, logical_page_ids, total_pages) of a task.

        Blocks until the publish thread filled them — in practice never, the
        resolver runs after the layer's admission drain, which is ordered
        behind the fused replay whose flag spin gated on this very publish.
        """
        worker = self._publish_worker
        if worker is None:
            raise RuntimeError("no backend publish worker")
        return worker.outputs(task_id)

    def spin_publish_flag_in_stream(self, slot: int) -> None:
        """Launch the publish-flag spin on the current stream.

        Capture-stable graph node: at every replay it waits for the backend
        publish thread's release of this layer's publish+map outputs.
        """
        self._ext.spin_publish_flag(
            self.publish_flag_slot_ptr(slot),
            _FLAG_SPIN_ITERS,
            self.publish_fault_word_ptr(),
        )

    def reset_publish_flag_in_stream(self, slot: int) -> None:
        """Graph node clearing the flag, ordered after the remote tail."""
        self._ext.reset_publish_flag(self.publish_flag_slot_ptr(slot))

    def prime_publish_flag(self, slot: int) -> None:
        """Set the flag for the capture warm-up run.

        The eager warm run executes the spin node for real and must pass;
        that same run's reset node then returns the flag to 0, so live
        replays start clean.
        """
        self._ext.set_publish_flag(self.publish_flag_slot_ptr(slot))

    def map_staging_token_indices(
        self,
        *,
        topk_indices: torch.Tensor,
        is_remote: torch.Tensor,
        is_valid: torch.Tensor,
        token_to_request: torch.Tensor,
        request_page_offsets: torch.Tensor,
        logical_page_ids: torch.Tensor,
        staging_slot_base: int = 0,
        out_indices: torch.Tensor | None = None,
        out_counts: torch.Tensor | None = None,
        row_masks: torch.Tensor | None = None,
        staging_rows: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Step 4: translate token positions into staging token positions.

        ``out_indices``/``out_counts`` name persistent buffers to fill (shape
        [tokens, topk] / [tokens], int32); the kernel overwrites every entry,
        so their contents need no reset and their addresses stay stable for
        captured segments. ``row_masks`` is the publish's ``row_masks_out``
        when the plan staged rows packed (copy_mode 9), ``staging_rows`` its
        ``staging_rows_out`` when it staged them token-addressed.
        """
        masks = {} if row_masks is None else {"row_masks": row_masks}
        if staging_rows is not None:
            masks["staging_rows"] = staging_rows
        if out_indices is not None and out_counts is not None:
            self._ext.map_staging_token_indices_out(
                topk_indices,
                is_remote,
                is_valid,
                token_to_request,
                request_page_offsets,
                logical_page_ids,
                self._geometry.storage_block_size,
                self._control_ptr,
                int(staging_slot_base),
                out_indices,
                out_counts,
                **masks,
            )
            return out_indices, out_counts
        return self._ext.map_staging_token_indices(
            topk_indices,
            is_remote,
            is_valid,
            token_to_request,
            request_page_offsets,
            logical_page_ids,
            self._geometry.storage_block_size,
            self._control_ptr,
            int(staging_slot_base),
            **masks,
        )

    def enqueue_completion_wait(self, fetch_seq: int) -> None:
        """Steps 5-8: park the completion spin on the side stream.

        No host synchronization: the side stream waits for the publish event,
        spins on ``completion_seq`` in a one-thread kernel, and records a done
        event the main stream can order remote attention behind.
        """
        if self._ordered_events:
            self._ext.wait_completion_ordered(
                self._control_ptr,
                self._side_stream.cuda_stream,
                int(fetch_seq),
                _COMPLETION_WAIT_ITERS,
            )
            return
        with torch.cuda.stream(self._side_stream):
            self._side_stream.wait_event(self._published)
            self._ext.wait_completion(
                self._control_ptr, int(fetch_seq), _COMPLETION_WAIT_ITERS
            )
            self._fetch_done.record(self._side_stream)

    def wait_fetch_done(self) -> None:
        """Step 9: order the main stream behind the copy, after local attention."""
        if self._ordered_events:
            self._ext.wait_fetch_done(
                torch.cuda.current_stream(self._device).cuda_stream
            )
            return
        torch.cuda.current_stream(self._device).wait_event(self._fetch_done)

    def wait_completion_in_stream(self) -> None:
        """Order the current stream behind the fetch with an in-stream spin.

        Capture-stable: the kernel reads the fetch sequence from the request
        block (rewritten by each layer's publish, stream-ordered before this
        node and rewritten again only after it), so a CUDA-graph replay waits
        on whichever fetch is current. Also the launch a fused segment graph
        records as its wait node.
        """
        if self._multi_sessions:
            self._ext.wait_completion_multi_stream(
                [int(s.control_ptr) for s in self._multi_sessions],
                [int(s.request_ptr) for s in self._multi_sessions],
                _COMPLETION_WAIT_ITERS,
            )
            return
        self._ext.wait_completion_stream(
            self._control_ptr, self._request_ptr, _COMPLETION_WAIT_ITERS
        )

    def completion_wait_words(self) -> tuple[int, int, int, int, int] | None:
        """FlashMLA's ``extra_kv_wait`` for the in-kernel form of
        :meth:`wait_completion_in_stream`: FetchControl's completion_seq
        (+4) and fault_code (+8), FetchRequest's fetch_seq (+0), its spin
        bound and UKV_FAULT_DECODE_COMPLETION_TIMEOUT. Capture-stable for the
        same reason.

        In multi-producer mode, builds a persistent device-side
        ``MultiExtraKVWaitTable`` (signaled to FlashMLA via target=0, fault=0)
        covering up to 4 producers so single-pass FlashMLA works seamlessly
        under DP>1 multi-producer peer fetch."""
        if self._multi_sessions:
            sessions = self._multi_sessions
            if len(sessions) > 4:
                return None
            key = tuple((int(s.control_ptr), int(s.request_ptr)) for s in sessions)
            if self._multi_wait_table is None or self._multi_wait_key != key:
                import struct

                ctrs = [c + 4 for c, _ in key] + [0] * (4 - len(key))
                tgts = [r for _, r in key] + [0] * (4 - len(key))
                flts = [c + 8 for c, _ in key] + [0] * (4 - len(key))
                raw = struct.pack("<ii4Q4Q4Q", len(key), 0, *ctrs, *tgts, *flts)
                # Allocate outside any active stream capture so the address is
                # persistent and safe to bake into CUDA graphs.
                self._multi_wait_table = torch.tensor(
                    list(raw),
                    dtype=torch.uint8,
                    device=torch.device(f"cuda:{self._device}"),
                )
                self._multi_wait_key = key
            return (
                int(self._multi_wait_table.data_ptr()),
                0,
                0,
                _COMPLETION_WAIT_ITERS,
                _UKV_FAULT_DECODE_COMPLETION_TIMEOUT,
            )
        return (
            self._control_ptr + 4,
            self._request_ptr,
            self._control_ptr + 8,
            _COMPLETION_WAIT_ITERS,
            _UKV_FAULT_DECODE_COMPLETION_TIMEOUT,
        )

    def snapshot_control_in_stream(self) -> None:
        """Async D2H copy of the control block into the pinned snapshot."""
        if self._multi_sessions:
            for s in self._multi_sessions:
                s._ext.snapshot_control(
                    s._control_ptr, int(s._control_snapshot.data_ptr())
                )
            return
        self._ext.snapshot_control(
            self._control_ptr, int(self._control_snapshot.data_ptr())
        )

    def arm_snapshot(self) -> None:
        """Record the snapshot-ready event on the current stream.

        Call right after the work that queues the copy (a fused graph replay
        containing the memcpy node, or an eager segment run).
        """
        if self._multi_sessions:
            stream = torch.cuda.current_stream(self._device)
            for s in self._multi_sessions:
                s._snapshot_event.record(stream)
                s._snapshot_armed = True
            return
        self._snapshot_event.record(torch.cuda.current_stream(self._device))
        self._snapshot_armed = True

    def read_control(self) -> tuple[int, int, int, int]:
        """(request_ready, completion_seq, fault_code, fault_detail)."""
        state = self._ext.read_control(self._control_ptr)
        return (int(state[0]), int(state[1]), int(state[2]), int(state[3]))

    def raise_on_fault(self) -> None:
        """Observe terminal faults from the pinned snapshot (or a blocking
        read on extension builds without it)."""
        if self._multi_sessions:
            for s in self._multi_sessions:
                if s is self:
                    continue
                s.raise_on_fault()
        if self._in_stream_completion:
            if not self._snapshot_armed:
                # Eager path: nothing queued the copy yet; issue it now so
                # the event below orders behind a fresh snapshot.
                self.snapshot_control_in_stream()
                self.arm_snapshot()
            self._snapshot_event.synchronize()
            self._snapshot_armed = False
            fault_code = int(self._control_snapshot[2])
            fault_detail = int(self._control_snapshot[3])
        else:
            _, _, fault_code, fault_detail = self.read_control()
        if fault_code:
            # P0-4: this step aborts mid-flight — a backend-published flag
            # whose graph never replayed would stay set and let the next
            # step's spin pass on stale outputs. The async clear runs on the
            # main stream, program-ordered before any next-step publish.
            self.clear_publish_flags()
            raise PeerFetchFault(fault_code, fault_detail)
        # plan §4: the publish-flag spin's local fault word lives outside the
        # IPC control block by design — a backend-publish timeout must abort
        # this step without poisoning the producer session. Only read it when
        # the flag buffer exists (backend publish in use); the 4-byte D2H is a
        # couple of microseconds on this already-synchronizing path.
        if self._publish_flags_ptr:
            publish_fault = self.read_publish_fault()
            if publish_fault:
                self.clear_publish_flags()
                raise PeerFetchFault(publish_fault, 0)

    def publish_writeback(
        self,
        *,
        descriptor_slot: int,
        layer_index: int,
        required_fetch_seq: int,
        writeback_seq: int,
        entries: Sequence[Sequence[int]],
    ) -> None:
        """Publish one writeback descriptor into the mapped consumer region."""
        self._require_reference_writeback("publish_writeback")
        if not self._writeback_enabled:
            raise RuntimeError("Unified KV writeback is not enabled")
        if not entries:
            raise ValueError("writeback descriptor must contain entries")
        entry_tensor = torch.tensor(entries, dtype=torch.int64, device="cpu")
        self._ext.publish_writeback_descriptor(
            self._writeback_descriptor_ptr,
            self._writeback_descriptor_slots,
            int(descriptor_slot),
            int(layer_index),
            int(required_fetch_seq),
            int(writeback_seq),
            entry_tensor,
            int(torch.cuda.current_stream(self._device).cuda_stream),
        )

    def read_writeback_descriptors(self) -> tuple[tuple[int, ...], ...]:
        """Read writeback completion state for diagnostics and retirement."""
        if not self._writeback_enabled:
            return ()
        values = self._ext.read_writeback_descriptors(
            self._writeback_descriptor_ptr,
            self._writeback_descriptor_slots,
        )
        return tuple(tuple(int(value) for value in row) for row in values)

    def read_writeback_descriptors_selected(
        self, slots: Sequence[int]
    ) -> dict[int, tuple[int, ...]]:
        """Read only the requested descriptors' completion headers.

        Each ``_WRITEBACK_HEADER_BYTES`` header is DMA'd straight into pinned
        host memory, so a per-layer drain pays one short device-to-host copy
        per in-flight slot instead of the full table's synchronous pageable
        reads in ``read_writeback_descriptors``. Row order matches the
        extension's ``read_writeback_descriptors`` rows.
        """
        if not self._writeback_enabled or not slots:
            return {}
        slot_bytes = int(self._ext.writeback_descriptor_bytes())
        raw = self._ext.view_bytes(
            self._writeback_descriptor_ptr,
            self._writeback_descriptor_slots * slot_bytes,
            self._device,
        )
        headers = torch.as_strided(
            raw,
            (self._writeback_descriptor_slots, _WRITEBACK_HEADER_BYTES),
            (slot_bytes, 1),
        )
        pinned = self._writeback_status_pinned
        if pinned is None:
            with torch.inference_mode(False):
                pinned = torch.zeros(
                    (self._writeback_descriptor_slots, _WRITEBACK_HEADER_BYTES),
                    dtype=torch.uint8,
                    pin_memory=True,
                )
            self._writeback_status_pinned = pinned
        # The descriptor state is written by the producer's kernel, never by
        # ops on this process's compute stream, so the reads must not order
        # behind (and wait on) queued attention work. A dedicated side stream
        # reproduces the legacy blocking-memcpy semantics the full-table read
        # had: wait only for the copy itself, not for the model stream.
        stream = self._writeback_status_stream
        if stream is None:
            stream = torch.cuda.Stream(device=self._device)
            self._writeback_status_stream = stream
        selected_slots = dict.fromkeys(slots)
        with torch.cuda.stream(stream):
            for row, slot in enumerate(selected_slots):
                if not 0 <= slot < self._writeback_descriptor_slots:
                    raise IndexError(f"writeback descriptor slot out of range: {slot}")
                pinned[row].copy_(headers[slot], non_blocking=True)
        stream.synchronize()
        states: dict[int, tuple[int, ...]] = {}
        for row, slot in enumerate(selected_slots):
            pinned_row = pinned[row]
            row32 = pinned_row.view(torch.int32)
            row64 = pinned_row.view(torch.int64)
            states[slot] = (
                int(row32[0]),  # ready
                int(row64[2]),  # writeback_seq
                int(row64[4]),  # completion_seq
                int(row32[10]),  # fault_code
                int(row32[11]),  # fault_detail
                int(row64[3]),  # required_fetch_seq
                int(row32[2]),  # layer_index
            )
        return states

    @property
    def writeback_enabled(self) -> bool:
        return self._writeback_enabled

    @property
    def writeback_descriptor_slots(self) -> int:
        return self._writeback_descriptor_slots

    @property
    def writeback_scratch_pages(self) -> int:
        return self._writeback_scratch_pages

    @property
    def writeback_entries_per_desc(self) -> int:
        return self._writeback_entries_per_desc

    def writeback_scratch_cache(self) -> torch.Tensor:
        """Return the D-owned scratch region in page-cache shape."""
        if not self._writeback_enabled:
            raise RuntimeError("Unified KV writeback is not enabled")
        raw = self._ext.view_bytes(
            self._writeback_scratch_ptr,
            self._writeback_scratch_pages * self._geometry.destination_slot_bytes,
            self._device,
        )
        token_bytes = self.writeback_token_bytes
        return torch.as_strided(
            raw,
            (
                self._writeback_scratch_pages,
                self._geometry.destination_slot_bytes,
            ),
            (self._geometry.destination_slot_bytes, 1),
            storage_offset=0,
        ).as_strided(
            (
                self._writeback_scratch_pages,
                self._geometry.storage_block_size,
                token_bytes,
            ),
            (
                self._geometry.destination_slot_bytes,
                token_bytes,
                1,
            ),
        )

    @property
    def writeback_token_bytes(self) -> int:
        """Bytes of one token row in a scratch page."""
        storage_block_size = self._geometry.storage_block_size
        payload_bytes = self._geometry.payload_bytes
        if payload_bytes % storage_block_size:
            raise RuntimeError(
                f"page payload {payload_bytes} B is not a whole number of "
                f"{storage_block_size}-token rows"
            )
        return payload_bytes // storage_block_size

    def _bind_native_writeback_ledger(
        self, coordinator, *, task_capacity, completion_capacity
    ) -> None:
        """Transfer an unused session's writeback resources to one native owner."""
        with _WRITEBACK_BINDING_LOCK:
            if getattr(self, "_native_writeback_ledger", None) is not None:
                raise RuntimeError("session already has a native writeback ledger")
            if getattr(self, "_native_writeback_binding", False):
                raise RuntimeError("native writeback ledger binding is in progress")
            if getattr(self, "_reference_writeback_bound", False):
                raise RuntimeError(
                    "session already has a reference writeback coordinator"
                )
            if self._closed or not self._writeback_enabled:
                raise RuntimeError("writeback session is not open")
            scratch = coordinator.scratch
            with coordinator._lock, scratch._lock:
                if (
                    coordinator._native_writeback_ledger is not None
                    or scratch._native_writeback_ledger is not None
                ):
                    raise RuntimeError(
                        "coordinator or scratch already has a native owner"
                    )
                if (
                    coordinator._native_writeback_binding
                    or scratch._native_writeback_binding
                ):
                    raise RuntimeError("native writeback ledger binding is in progress")
                # Native construction/activation may release the GIL. Reject legacy
                # writers before inspecting or transferring either Python allocator.
                self._native_writeback_binding = True
                coordinator._native_writeback_binding = True
                scratch._native_writeback_binding = True
                try:
                    if self._writeback_inflight or self._writeback_next_seq:
                        raise RuntimeError(
                            "native writeback binding requires unused descriptors"
                        )
                    if (
                        coordinator._pending
                        or coordinator._backups
                        or coordinator._transactions
                        or coordinator._descriptor_keys
                        or scratch._backups
                        or any(backup is not None for backup in scratch._slot_backups)
                        or sorted(scratch._free_slots) != list(range(scratch.num_slots))
                    ):
                        raise RuntimeError(
                            "native writeback binding requires inactive scratch"
                        )
                    if (
                        scratch.buffer is None
                        or scratch.buffer.data_ptr() != self._writeback_scratch_ptr
                        or scratch.num_slots != self._writeback_scratch_pages
                    ):
                        raise RuntimeError(
                            "scratch does not belong to this writeback session"
                        )
                    from vllm.v1.unified_kv.worker_lru import cpp_worker_lru_module

                    cpp = cpp_worker_lru_module()
                    if cpp is None or not hasattr(cpp, "WritebackLedger"):
                        raise RuntimeError(
                            "native WritebackLedger extension is unavailable"
                        )
                    ledger = cpp.WritebackLedger(
                        scratch.buffer,
                        self._writeback_descriptor_ptr,
                        self._writeback_descriptor_slots,
                        self._writeback_entries_per_desc,
                        task_capacity=task_capacity,
                        completion_capacity=completion_capacity,
                        max_pending=coordinator.max_pending,
                    )
                    if self.ready:
                        ledger.activate(dict(self._layer_index_by_name))
                    # Transfer only after construction/activation succeeds.
                    scratch._free_slots.clear()
                    self._native_writeback_ledger = ledger
                    coordinator._native_writeback_ledger = ledger
                    scratch._native_writeback_ledger = ledger
                    # Tensor views do not own the cudaMalloc IPC regions.
                    coordinator._native_writeback_session = self
                finally:
                    self._native_writeback_binding = False
                    coordinator._native_writeback_binding = False
                    scratch._native_writeback_binding = False

    def _require_reference_writeback(self, operation: str) -> None:
        if (
            getattr(self, "_native_writeback_binding", False)
            or getattr(self, "_native_writeback_ledger", None) is not None
        ):
            raise RuntimeError(
                f"{operation} is unavailable with a native writeback ledger"
            )
        if not getattr(self, "_reference_writeback_bound", False):
            # First use fixes the mode before a legacy operation can release the GIL.
            with _WRITEBACK_BINDING_LOCK:
                if (
                    getattr(self, "_native_writeback_binding", False)
                    or getattr(self, "_native_writeback_ledger", None) is not None
                ):
                    raise RuntimeError(
                        f"{operation} is unavailable with a native writeback ledger"
                    )
                self._reference_writeback_bound = True

    def publish_writeback_entries(
        self,
        *,
        layer_index: int,
        required_fetch_seq: int,
        entries: Sequence[Sequence[int]],
    ) -> tuple[int, int] | None:
        """Reserve a descriptor slot and publish one writeback batch.

        Returns None when the ring is saturated; the caller must convert the
        remap to a transient fallback rather than overwrite the victim.
        """
        self._require_reference_writeback("publish_writeback_entries")
        if not self._writeback_enabled:
            raise RuntimeError("Unified KV writeback is not enabled")
        if not entries:
            raise ValueError("writeback descriptor must contain entries")
        if len(entries) > self._writeback_entries_per_desc:
            raise ValueError("writeback descriptor has too many entries")
        reserved = self.reserve_writeback_descriptor(layer_index)
        if reserved is None:
            return None
        slot, writeback_seq = reserved
        self.publish_writeback(
            descriptor_slot=slot,
            layer_index=layer_index,
            required_fetch_seq=required_fetch_seq,
            writeback_seq=writeback_seq,
            entries=entries,
        )
        self._writeback_inflight[slot] = writeback_seq
        return slot, writeback_seq

    def reserve_writeback_descriptor(
        self, layer_index: int | None = None
    ) -> tuple[int, int] | None:
        """Reserve one descriptor slot without publishing it.

        With ``layer_index`` (the negotiated producer layer ordinal) the
        slot is that layer's own: one slot per layer plus the per-layer
        drain barrier means at most one descriptor per layer is in flight,
        so a layer's reservation never contends with another layer's. The
        per-layer barrier runs before each layer's admission, so an
        occupied own slot is unexpected — it maps to the designed transient
        fallback rather than an error. Without ``layer_index`` any free slot
        is taken (the historical shared-ring behaviour, used by tests).

        Slot liveness is tracked host-side: this session is the ring's only
        publisher, and a slot leaves ``_writeback_inflight`` only after its
        completion has been observed, so an untracked slot is known-free
        without a device readback. Returns None on saturation — losing an
        admission opportunity is the designed fallback, not an error.
        """
        self._require_reference_writeback("reserve_writeback_descriptor")
        if not self._writeback_enabled:
            raise RuntimeError("Unified KV writeback is not enabled")
        if layer_index is not None:
            slot = layer_index % self._writeback_descriptor_slots
            if slot in self._writeback_inflight:
                return None
        else:
            slot = next(
                (
                    index
                    for index in range(self._writeback_descriptor_slots)
                    if index not in self._writeback_inflight
                ),
                None,
            )
            if slot is None:
                return None
        self._writeback_next_seq += 1
        writeback_seq = self._writeback_next_seq
        self._writeback_inflight[slot] = writeback_seq
        return slot, writeback_seq

    def cancel_writeback_descriptor(
        self, descriptor_slot: int, writeback_seq: int
    ) -> None:
        """Cancel a reserved-but-not-published descriptor slot."""
        self._require_reference_writeback("cancel_writeback_descriptor")
        if self._writeback_inflight.get(descriptor_slot) != writeback_seq:
            return
        self._writeback_inflight.pop(descriptor_slot, None)

    def native_writeback_parameters(
        self, descriptor_slot: int, writeback_seq: int
    ) -> dict[str, int]:
        """Validate a reservation before transferring publication to C++."""
        self._require_reference_writeback("native_writeback_parameters")
        if self._closed or not self._writeback_enabled:
            raise RuntimeError("writeback session is not open")
        if self._writeback_inflight.get(descriptor_slot) != writeback_seq:
            raise RuntimeError("writeback descriptor reservation is not active")
        return {
            "descriptor_ptr": self._writeback_descriptor_ptr,
            "descriptor_slots": self._writeback_descriptor_slots,
            "descriptor_slot": descriptor_slot,
            "writeback_seq": writeback_seq,
        }

    def publish_reserved_writeback(
        self,
        *,
        descriptor_slot: int,
        layer_index: int,
        required_fetch_seq: int,
        writeback_seq: int,
        entries: Sequence[Sequence[int]],
    ) -> None:
        """Publish a descriptor previously reserved by the admission worker."""
        self._require_reference_writeback("publish_reserved_writeback")
        if self._writeback_inflight.get(descriptor_slot) != writeback_seq:
            raise RuntimeError("writeback descriptor reservation is not active")
        self.publish_writeback(
            descriptor_slot=descriptor_slot,
            layer_index=layer_index,
            required_fetch_seq=required_fetch_seq,
            writeback_seq=writeback_seq,
            entries=entries,
        )

    def poll_writeback_completions(
        self,
    ) -> tuple[tuple[int, int, int, int], ...]:
        """Return and retire completed descriptor statuses."""
        self._require_reference_writeback("poll_writeback_completions")
        if not self._writeback_enabled:
            return ()
        if not self._writeback_inflight:
            return ()
        states = self.read_writeback_descriptors_selected(
            tuple(self._writeback_inflight)
        )
        completed: list[tuple[int, int, int, int]] = []
        for slot, writeback_seq in tuple(self._writeback_inflight.items()):
            state = states[slot]
            ready, completion_seq, fault_code, fault_detail = (
                state[0],
                state[2],
                state[3],
                state[4],
            )
            if ready != 0 or completion_seq < writeback_seq:
                continue
            completed.append((slot, completion_seq, fault_code, fault_detail))
            self._writeback_inflight.pop(slot, None)
        return tuple(completed)

    # --- teardown ------------------------------------------------------ #

    def close(self, *, remote_stopped: bool = False) -> None:
        """Release this session's IPC regions, but only with proof of stop.

        ``remote_stopped`` must mean the producer's copy engine has exited,
        not that a transfer was acknowledged. The engine is a persistent
        kernel: it rescans every descriptor slot each pass and only leaves
        that loop when its stop flag is set, so it keeps reading the control,
        request, descriptor and scratch regions long after the last ACK.
        Freeing them under a running engine is a use-after-free; without the
        proof this call retains the whole owner group and fails, leaving
        reclamation to process teardown.
        """
        with _WRITEBACK_BINDING_LOCK:
            if self._closed:
                return
            if getattr(self, "_native_writeback_binding", False):
                raise RuntimeError("native writeback ledger binding is in progress")
            native_ledger = getattr(self, "_native_writeback_ledger", None)
            # The proof is checked by the owner of each invariant, not duplicated
            # here: a bound ledger closes through its worker, and the native
            # close reports the specific reason it refused (in-flight work,
            # unretired inputs, missing stop proof). Any refusal leaves every
            # region allocated and this session unclosed, so a later call with
            # proof can still finish the teardown.
            try:
                if native_ledger is not None:
                    from vllm.v1.unified_kv.writeback_worker import (
                        native_ledger_is_bound,
                    )

                    # Refuse before touching anything: an unbound ledger checks
                    # its own invariants, a bound one is closed by its worker
                    # below. Either refusal leaves every region allocated.
                    if not native_ledger_is_bound(native_ledger) and (
                        not native_ledger.snapshot().closed
                    ):
                        native_ledger.close(remote_stopped=remote_stopped)
                if self._writeback_enabled:
                    from vllm.v1.unified_kv.writeback_worker import (
                        close_bg_copy_worker,
                    )

                    close_bg_copy_worker(remote_stopped=remote_stopped)
            except BaseException:
                logger.exception(
                    "Unified KV peer fetch session retained its control, "
                    "request, writeback descriptor and scratch allocations, "
                    "its native ledger and itself: teardown did not establish "
                    "that the producer's copy engine stopped reading them. "
                    "Reclamation is left to process teardown."
                )
                raise
            self._ready = False
            # Stop the publish thread before freeing the protocol memory its
            # queued kernels might still reference.
            if self._publish_worker is not None:
                self._publish_worker.stop()
                self._publish_worker = None
            if self._nvls_listener is not None:
                try:
                    self._nvls_listener.close()
                except Exception:
                    logger.exception("Unified KV NVLS Decode listener close failed")
                self._nvls_listener = None
            if self._nvls_mc_obj_id is not None and hasattr(
                self._ext, "nvls_release_multicast"
            ):
                try:
                    self._ext.nvls_release_multicast(int(self._nvls_mc_obj_id))
                except Exception:
                    logger.exception("Unified KV NVLS multicast release failed")
                self._nvls_mc_obj_id = None
            if self._push_ring_base:
                try:
                    self._ext.close_region(self._push_ring_base)
                except Exception:
                    logger.exception("Unified KV push_ring IPC close failed")
                self._push_ring_base = 0
                self._push_ring_ptr = 0
            if self._wb_push_ring_base:
                try:
                    self._ext.close_region(self._wb_push_ring_base)
                except Exception:
                    logger.exception("Unified KV wb_push_ring IPC close failed")
                self._wb_push_ring_base = 0
                self._wb_push_ring_ptr = 0
                self._wb_push_ring_advertised = False
            for pointer in (self._control_ptr, self._request_ptr):
                if pointer:
                    self._ext.free_device(pointer)
            for pointer in (
                self._writeback_descriptor_ptr,
                self._writeback_scratch_ptr,
            ):
                if pointer:
                    self._ext.free_device(pointer)
            if self._publish_flags_ptr:
                self._ext.free_publish_flags(self._publish_flags_ptr)
            self._publish_flags_ptr = 0
            self._control_ptr = 0
            self._request_ptr = 0
            self._writeback_descriptor_ptr = 0
            self._writeback_scratch_ptr = 0
            # Set last: a throw above must leave the remaining pointers
            # reachable for a retry rather than stranding them.
            self._closed = True


@dataclass(frozen=True, kw_only=True)
class PeerFetchPackedLayout:
    """The producer's packed KV allocation, as the copy engine addresses it.

    The engine runs in a separate process, so even the producer's own pool must
    be described by an exportable pointer rather than a local address: the child
    reopens it in its own address space alongside the consumer's regions.
    """

    pointer: int
    total_bytes: int
    frame_stride_bytes: int
    payload_bytes: int
    storage_block_size: int
    # Ordered by the ordinal the engine will index with; the name-to-ordinal
    # mapping is what the consumer is told, so the two sides agree on ordinals
    # without the consumer knowing any byte offset.
    layer_offsets: tuple[int, ...]
    layer_index_by_name: Mapping[str, int]
    # (page rows, value bytes, scale bytes) of a token in these pages, or None
    # when the row engines cannot copy them (see _resolve_copy_mode).
    row_layout: tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        if self.pointer == 0 or self.total_bytes <= 0:
            raise ValueError("packed allocation must be non-empty.")
        if self.storage_block_size <= 0:
            raise ValueError("storage_block_size must be positive.")
        if not self.layer_offsets:
            raise ValueError("packed allocation exposes no layers.")
        for offset in self.layer_offsets:
            if offset < 0 or offset + self.payload_bytes > self.frame_stride_bytes:
                raise ValueError(
                    f"layer offset {offset} plus payload {self.payload_bytes} "
                    f"exceeds frame stride {self.frame_stride_bytes}."
                )
        if sorted(self.layer_index_by_name.values()) != list(
            range(len(self.layer_offsets))
        ):
            raise ValueError("layer ordinals must be a dense range.")


@contextlib.contextmanager
def _allow_daemonic_children() -> Iterator[None]:
    """Let a daemonic vLLM worker process spawn the copy-engine child.

    ``multiprocessing.Process.start()`` refuses whenever the calling process is
    itself daemonic, on the assumption that a daemon exits quickly and any
    child it leaves behind would be orphaned. vLLM's TP worker processes are
    daemonic, but the copy-engine child is a long-lived resource this class
    already joins or terminates explicitly in ``close()``, so that assumption
    does not hold here; only the one-shot assertion needs to be defeated.
    """
    current = mp.process.current_process()
    was_daemon = bool(current._config.get("daemon", False))
    if was_daemon:
        current._config["daemon"] = False
    try:
        yield
    finally:
        if was_daemon:
            current._config["daemon"] = True


class PeerFetchProducerHost:
    """The producer's side: one MPS client hosting the resident copy engine.

    A persistent kernel never retires, and CUDA serializes allocation and
    device-wide synchronization against resident kernels, so hosting the engine
    in this process would block this process's own allocator rather than merely
    its streams. The engine therefore runs in a separate MPS client, and this
    class is only its supervisor: it validates the pairing, starts the child, and
    applies low-frequency request-table updates. Per-layer fetches never traverse
    the pipe.
    """

    # Shared multiplexed MPS child process per producer GPU, so all consumer TP
    # ranks hosted on one GPU share 1 MPS CUDA context (never hitting the
    # 3-context-per-GPU MPS limit).
    _shared_mps_lock = Lock()
    _shared_mps_proc: dict[int, tuple[Any, Any, Lock, int]] = {}

    def __init__(self, *, prefill_device: int, consumer_engine_id: str) -> None:
        worker = _worker_module()
        self._worker = worker
        self._ext = worker.load_extension()
        self._prefill_device = int(prefill_device)
        self._consumer_engine_id = consumer_engine_id
        self._process: mp.process.BaseProcess | None = None
        self._conn: Any = None
        self._conn_lock: Lock | None = None
        self._slot: int = 0
        self._shared_child: bool = False
        self._ready = False
        self._closed = False
        self._installed: dict[int, int] = {}
        # Set at pairing time: the consumer's KV group whose rows the engine
        # resolves. It is not known before the registration arrives.
        self._namespace_id: int | None = None
        # Producer APC eviction ring: the engine appends the block id whose
        # bytes each completed writeback replaced; the scheduler evicts the
        # stale prefix-cache entries. Layout (int32): [0]=append cursor,
        # [1]=dropped count, [2]=host read cursor, [3:]=entries (-1 = hole).
        self._swapped_block_ring: torch.Tensor | None = None
        self._swapped_ring_read = 0

    @property
    def ready(self) -> bool:
        return self._ready and not self._closed

    @property
    def consumer_engine_id(self) -> str:
        return self._consumer_engine_id

    def check_pairing(
        self,
        registration: Mapping[str, Any],
        *,
        layout: PeerFetchPackedLayout,
    ) -> tuple[int, dict[str, Any]]:
        """Run every §9 step-3 gate; return the local decode ordinal and caps.

        Rejection here is not a failure: it is the negotiated answer that this
        pairing keeps using the host-mediated path, so it must be reported rather
        than crash the producer.
        """
        worker = self._worker
        abi = int(registration.get("abi_version", -1))
        if abi != worker.UKV_PEER_FETCH_ABI_VERSION:
            raise PeerFetchRejected(
                f"ABI mismatch: consumer {abi}, producer "
                f"{worker.UKV_PEER_FETCH_ABI_VERSION}"
            )
        if registration.get("host_identity") != local_host_identity():
            raise PeerFetchRejected(
                "consumer runs on a different host or kernel instance, so its "
                "memory handles cannot be opened here"
            )
        # The consumer's ordinal is meaningless here, so the GPU is located by
        # UUID in this process's own enumeration.
        decode_uuid = str(registration.get("decode_gpu_uuid", ""))
        decode_device = find_device_by_uuid(decode_uuid)
        if decode_device is None:
            raise PeerFetchRejected(
                f"consumer GPU {decode_uuid!r} is not visible to this process"
            )
        if int(registration.get("payload_bytes", 0)) != layout.payload_bytes:
            raise PeerFetchRejected(
                f"payload {registration.get('payload_bytes')} != producer page "
                f"payload {layout.payload_bytes}"
            )
        if int(registration.get("storage_block_size", 0)) != int(
            layout.storage_block_size
        ):
            raise PeerFetchRejected(
                f"storage page {registration.get('storage_block_size')} != "
                f"producer storage page {layout.storage_block_size}"
            )
        namespace_id = registration.get("namespace_id")
        if namespace_id is None or int(namespace_id) < 0:
            raise PeerFetchRejected(
                "consumer did not name the KV group its logical page ids index"
            )
        try:
            capabilities = worker.check_prefill_capabilities(
                self._prefill_device,
                decode_device,
                require_tma=bool(registration.get("use_tma")),
            )
        except RuntimeError as error:
            raise PeerFetchRejected(str(error)) from error
        self._namespace_id = int(namespace_id)
        return decode_device, capabilities

    def start(
        self,
        registration: Mapping[str, Any],
        *,
        decode_device: int,
        layout: PeerFetchPackedLayout,
        capabilities: Mapping[str, Any],
        worker_name: str = "unified-kv-peer-fetch",
    ) -> dict[str, Any]:
        """Launch the MPS client and wait for its READY report (§9 steps 4-7)."""
        if self._ready:
            raise RuntimeError("peer fetch producer host is already started")
        # The child is a separate process, so the producer's own pool has to be
        # exported like any other region; the pointer only means something here.
        packed_handle, packed_offset, _ = self._ext.export_region(int(layout.pointer))
        from vllm.v1.unified_kv.config import get_unified_kv_config

        copy_mode, row_engine = producer_row_engine(layout, self._prefill_device)
        require_row_engine(self._ext, row_engine)
        # The consumer sized its arena for token-addressed rows, so a
        # page-copying engine would overrun it: refuse instead.
        token_rows = registration.get("staging_addressing") == "token"
        if token_rows and (
            copy_mode != COPY_MODE_ROW_MASKS
            or tuple(layout.row_layout or ()) not in _ROW_ENGINE_LAYOUTS
            or not bool(registration.get("use_tma"))
        ):
            raise PeerFetchRejected(
                "token-addressed staging needs copy_mode 9 on a supported "
                "row-engine layout with TMA; the producer resolved copy_mode "
                f"{copy_mode} for {layout.row_layout} pages"
            )
        conserve_pool = bool(registration.get("conserve_pool", False))
        row_metadata_max_bytes = (
            row_metadata_arena_bytes(
                get_unified_kv_config().row_metadata_max_bytes,
                max_requests=int(registration["max_requests"]),
                max_pages_per_request=int(registration["max_pages_per_request"]),
                num_layers=len(layout.layer_offsets),
            )
            if conserve_pool
            else 0
        )
        payload = {
            "abi_version": int(self._worker.UKV_PEER_FETCH_ABI_VERSION),
            "prefill_device": self._prefill_device,
            "decode_device": int(decode_device),
            "use_tma": bool(registration.get("use_tma")),
            "copy_mode": copy_mode,
            "row_engine": row_engine,
            "row_layout": (
                list(layout.row_layout) if layout.row_layout is not None else None
            ),
            "staging_token_rows": token_rows,
            "control_bytes": int(registration["control_bytes"]),
            "request_bytes": int(registration["request_bytes"]),
            "writeback_descriptor_bytes": int(
                registration["writeback_descriptor_bytes"]
            ),
            "writeback_entry_bytes": int(registration["writeback_entry_bytes"]),
            "writeback_max_entries": int(registration["writeback_max_entries"]),
            "writeback_enabled": bool(registration.get("writeback_enabled", False)),
            "writeback_descriptor_slots": int(
                registration.get("writeback_descriptor_slots", 0)
            ),
            "writeback_scratch_pages": int(
                registration.get("writeback_scratch_pages", 0)
            ),
            "writeback_entries_per_desc": int(
                registration.get("writeback_entries_per_desc", 0)
            ),
            "conserve_pool": conserve_pool,
            "control": registration["control"],
            "request": registration["request"],
            "staging": registration["staging"],
            "packed": {"handle": packed_handle, "offset": int(packed_offset)},
            "staging_bytes": int(registration["staging_bytes"]),
            "packed_bytes": int(layout.total_bytes),
            "layer_offsets": list(layout.layer_offsets),
            "frame_stride_bytes": int(layout.frame_stride_bytes),
            "payload_bytes": int(layout.payload_bytes),
            "destination_slot_bytes": int(registration["destination_slot_bytes"]),
            "max_requests": int(registration["max_requests"]),
            "max_pages_per_request": int(registration["max_pages_per_request"]),
            # The row arena is producer-side state, so its cap comes from this
            # process's own configuration rather than the consumer's payload.
            "row_metadata_max_bytes": int(row_metadata_max_bytes),
        }
        if registration.get("writeback_enabled", False):
            payload["writeback_descriptor"] = registration["writeback_descriptor"]
            payload["writeback_scratch"] = registration["writeback_scratch"]
            payload["writeback_descriptor_bytes_total"] = int(
                registration["writeback_descriptor_bytes_total"]
            )
            payload["writeback_scratch_bytes_total"] = int(
                registration["writeback_scratch_bytes_total"]
            )
        if (
            registration.get("writeback_enabled", False)
            and get_unified_kv_config().producer_apc
        ):
            # Producer APC: export the eviction ring the engine appends
            # swapped block ids to. With APC off the pointer stays zero and
            # the kernel skips the publish path entirely.
            capacity = get_unified_kv_config().swapped_ring_capacity
            ring = torch.full(
                (3 + capacity,),
                -1,
                dtype=torch.int32,
                device=torch.device("cuda", self._prefill_device),
            )
            ring[0:3] = 0
            torch.cuda.current_stream(ring.device).synchronize()
            self._swapped_block_ring = ring
            self._swapped_ring_read = 0
            ring_handle, ring_offset, _ = self._ext.export_region(int(ring.data_ptr()))
            payload["swapped_block_ring"] = {
                "handle": ring_handle,
                "offset": int(ring_offset),
            }
            payload["swapped_block_ring_capacity"] = int(capacity)
        use_shared_mux = hasattr(self._ext, "prefill_set_worker_slot")
        if use_shared_mux:
            with PeerFetchProducerHost._shared_mps_lock:
                entry = PeerFetchProducerHost._shared_mps_proc.get(self._prefill_device)
                if entry is None or not entry[0].is_alive():
                    context = mp.get_context("spawn")
                    parent_conn, child_conn = context.Pipe()
                    process = context.Process(
                        target=self._worker.run_mps_worker_main,
                        args=(child_conn,),
                        name=f"ukv-peer-fetch-mux-gpu{self._prefill_device}",
                    )
                    process.daemon = True
                    with _allow_daemonic_children():
                        process.start()
                    child_conn.close()
                    conn_lock = Lock()
                    slot = 0
                    PeerFetchProducerHost._shared_mps_proc[self._prefill_device] = (
                        process,
                        parent_conn,
                        conn_lock,
                        1,
                    )
                else:
                    process, parent_conn, conn_lock, next_slot = entry
                    slot = next_slot
                    PeerFetchProducerHost._shared_mps_proc[self._prefill_device] = (
                        process,
                        parent_conn,
                        conn_lock,
                        next_slot + 1,
                    )
            self._process = process
            self._conn = parent_conn
            self._conn_lock = conn_lock
            self._slot = slot
            self._shared_child = True
            with conn_lock:
                parent_conn.send({"cmd": "init", "slot": slot, "payload": payload})
                try:
                    ready = self._recv("ready")
                except Exception:
                    self._ready = False
                    raise
        else:
            context = mp.get_context("spawn")
            parent_conn, child_conn = context.Pipe()
            process = context.Process(
                target=self._worker.run_mps_worker_main,
                args=(child_conn,),
                name=worker_name,
            )
            process.daemon = True
            with _allow_daemonic_children():
                process.start()
            child_conn.close()
            self._process = process
            self._conn = parent_conn
            parent_conn.send({"cmd": "init", "payload": payload})
            try:
                ready = self._recv("ready")
            except Exception:
                self.close()
                raise
        self._ready = True
        logger.info(
            "Unified KV peer fetch engine resident for consumer %s "
            "(pid=%s, ctas=%s, tma=%s, caps=%s)",
            self._consumer_engine_id,
            ready.get("pid"),
            ready.get("persistent_ctas"),
            ready.get("use_tma"),
            dict(capabilities),
        )
        if ready.get("launch"):
            logger.info(
                "Unified KV peer fetch engine launch config: %s",
                ready.get("launch"),
            )
        return ready

    def start_nvls(
        self,
        registrations: Mapping[int, Mapping[str, Any]],
        *,
        decode_devices: Sequence[int],
        layout: PeerFetchPackedLayout,
        capabilities: Mapping[str, Any],
        mc_fd: int,
        staging_phys_fds: Sequence[int],
        mc_alloc_bytes: int,
        persistent_ctas: int,
        gather_grace_us: int,
        worker_name: str = "unified-kv-peer-fetch-nvls",
    ) -> dict[str, Any]:
        """Launch one NVLS multicast MPS worker for K Decode TP registrations."""
        if self._ready:
            raise RuntimeError("peer fetch producer host is already started")
        from multiprocessing.reduction import send_handle

        from vllm.v1.unified_kv.config import get_unified_kv_config

        tp_size = len(registrations)
        if (
            tp_size < 1
            or tp_size != len(decode_devices)
            or tp_size != len(staging_phys_fds)
        ):
            raise PeerFetchRejected(
                f"NVLS start needs matching registrations/devices/phys_fds, got "
                f"{tp_size} vs {len(decode_devices)} vs {len(staging_phys_fds)}"
            )
        packed_handle, packed_offset, _ = self._ext.export_region(int(layout.pointer))
        copy_mode, row_engine = producer_row_engine(layout, self._prefill_device)
        require_row_engine(self._ext, row_engine)
        reg0 = registrations[0]
        token_rows = reg0.get("staging_addressing") == "token"
        if token_rows and (
            copy_mode != COPY_MODE_ROW_MASKS
            or tuple(layout.row_layout or ()) not in _ROW_ENGINE_LAYOUTS
            or not bool(reg0.get("use_tma"))
        ):
            raise PeerFetchRejected(
                "NVLS token-addressed staging needs copy_mode 9 + TMA row engine"
            )
        conserve_pool = bool(reg0.get("conserve_pool", False))
        row_metadata_max_bytes = (
            row_metadata_arena_bytes(
                get_unified_kv_config().row_metadata_max_bytes,
                max_requests=int(reg0["max_requests"]),
                max_pages_per_request=int(reg0["max_pages_per_request"]),
                num_layers=len(layout.layer_offsets),
            )
            if conserve_pool
            else 0
        )
        consumers: list[dict[str, Any]] = []
        for rank in range(tp_size):
            reg = registrations[rank]
            consumers.append(
                {
                    "decode_device": int(decode_devices[rank]),
                    "control": reg["control"],
                    "request": reg["request"],
                    "staging": reg["staging"],
                    "staging_bytes": int(reg["staging_bytes"]),
                }
            )
            self._namespace_id = int(reg["namespace_id"])
        payload = {
            "abi_version": int(self._worker.UKV_PEER_FETCH_ABI_VERSION),
            "nvls": True,
            "prefill_device": self._prefill_device,
            "use_tma": bool(reg0.get("use_tma")),
            "copy_mode": copy_mode,
            "row_engine": row_engine,
            "row_layout": (
                list(layout.row_layout) if layout.row_layout is not None else None
            ),
            "staging_token_rows": token_rows,
            "control_bytes": int(reg0["control_bytes"]),
            "request_bytes": int(reg0["request_bytes"]),
            "writeback_descriptor_bytes": int(reg0["writeback_descriptor_bytes"]),
            "writeback_entry_bytes": int(reg0["writeback_entry_bytes"]),
            "writeback_max_entries": int(reg0["writeback_max_entries"]),
            # NVLS v1: no writeback CTA in the aggregated grid.
            "writeback_enabled": False,
            "conserve_pool": conserve_pool,
            "consumers": consumers,
            "mc_alloc_bytes": int(mc_alloc_bytes),
            "packed": {"handle": packed_handle, "offset": int(packed_offset)},
            "packed_bytes": int(layout.total_bytes),
            "layer_offsets": list(layout.layer_offsets),
            "frame_stride_bytes": int(layout.frame_stride_bytes),
            "payload_bytes": int(layout.payload_bytes),
            "destination_slot_bytes": int(reg0["destination_slot_bytes"]),
            "max_requests": int(reg0["max_requests"]),
            "max_pages_per_request": int(reg0["max_pages_per_request"]),
            "row_metadata_max_bytes": int(row_metadata_max_bytes),
            "persistent_ctas": int(persistent_ctas),
            "gather_grace_us": int(gather_grace_us),
            "enable_wb_push_ring": bool(get_unified_kv_config().nvls_hot_wb),
            "wb_owner_consumer": int(self._prefill_device % max(1, tp_size)),
        }
        use_shared_mux = hasattr(self._ext, "prefill_set_worker_slot")
        if use_shared_mux:
            with PeerFetchProducerHost._shared_mps_lock:
                entry = PeerFetchProducerHost._shared_mps_proc.get(self._prefill_device)
                if entry is None or not entry[0].is_alive():
                    context = mp.get_context("spawn")
                    parent_conn, child_conn = context.Pipe()
                    process = context.Process(
                        target=self._worker.run_mps_worker_main,
                        args=(child_conn,),
                        name=f"ukv-peer-fetch-mux-gpu{self._prefill_device}",
                    )
                    process.daemon = True
                    with _allow_daemonic_children():
                        process.start()
                    child_conn.close()
                    conn_lock = Lock()
                    slot = 0
                    PeerFetchProducerHost._shared_mps_proc[self._prefill_device] = (
                        process,
                        parent_conn,
                        conn_lock,
                        1,
                    )
                else:
                    process, parent_conn, conn_lock, next_slot = entry
                    slot = next_slot
                    PeerFetchProducerHost._shared_mps_proc[self._prefill_device] = (
                        process,
                        parent_conn,
                        conn_lock,
                        next_slot + 1,
                    )
            self._process = process
            self._conn = parent_conn
            self._conn_lock = conn_lock
            self._slot = slot
            self._shared_child = True
            with conn_lock:
                parent_conn.send({"cmd": "init_nvls", "slot": slot, "payload": payload})
                send_handle(parent_conn, int(mc_fd), process.pid)
                for pfd in staging_phys_fds:
                    send_handle(parent_conn, int(pfd), process.pid)
                try:
                    ready = self._recv("ready")
                except Exception:
                    self._ready = False
                    raise
        else:
            context = mp.get_context("spawn")
            parent_conn, child_conn = context.Pipe()
            process = context.Process(
                target=self._worker.run_mps_worker_main,
                args=(child_conn,),
                name=worker_name,
            )
            process.daemon = True
            with _allow_daemonic_children():
                process.start()
            child_conn.close()
            self._process = process
            self._conn = parent_conn
            parent_conn.send({"cmd": "init_nvls", "payload": payload})
            send_handle(parent_conn, int(mc_fd), process.pid)
            for pfd in staging_phys_fds:
                send_handle(parent_conn, int(pfd), process.pid)
            try:
                ready = self._recv("ready")
            except Exception:
                self.close()
                raise
        self._ready = True
        logger.info(
            "Unified KV NVLS peer fetch engine resident for %s "
            "(pid=%s, ctas=%s, consumers=%d, caps=%s)",
            self._consumer_engine_id,
            ready.get("pid"),
            ready.get("persistent_ctas"),
            tp_size,
            dict(capabilities),
        )
        return ready

    def install_request(
        self,
        prefill_request_id: int,
        block_ids: Sequence[Sequence[int]],
        request_generation: int = 0,
        layer_block_ids: Sequence[Sequence[int]] | None = None,
    ) -> int:
        """Publish one producer request's logical-to-physical page rows.

        The table is the producer's private state; the consumer only ever names
        the request and a logical page, so retiring an id is enough to make a
        stale consumer request fault instead of reading recycled blocks. Only the
        negotiated KV group's rows are installed, because that is the group the
        consumer's logical page ids index into. The generation corroborates the
        request's identity: the engine rejects writeback descriptors whose
        generation does not match the installed one.

        Conservation passes ``layer_block_ids`` with one row per peer-fetch
        layer: per-layer warm releases make the layer namespaces diverge, so
        replicating one representative row would alias distinct blocks.
        """
        namespace_id = self._namespace_id
        if namespace_id is None:
            raise RuntimeError("peer fetch producer host has not negotiated a group")
        if namespace_id >= len(block_ids):
            raise RuntimeError(
                f"producer request {prefill_request_id} has no KV group "
                f"{namespace_id}; it has {len(block_ids)}"
            )
        rows = [int(row) for row in block_ids[namespace_id]]
        if not rows:
            return 0
        message: dict[str, Any] = {
            "cmd": "install_request",
            "prefill_request_id": int(prefill_request_id),
            "block_rows": rows,
            "request_generation": int(request_generation),
        }
        if layer_block_ids is not None:
            message["block_rows_by_layer"] = [
                [int(row) for row in layer_rows] for layer_rows in layer_block_ids
            ]
        message = self._send_and_wait(message)
        evicted = int(message.get("evicted", 0))
        self._installed[int(prefill_request_id)] = len(rows)
        if evicted:
            self._installed.pop(evicted, None)
        return evicted

    def remove_request(self, prefill_request_id: int) -> bool:
        if not self.ready:
            return False
        message = self._send_and_wait(
            {
                "cmd": "remove_request",
                "prefill_request_id": int(prefill_request_id),
            }
        )
        self._installed.pop(int(prefill_request_id), None)
        return bool(message.get("removed", False))

    def installs(self, prefill_request_id: int) -> bool:
        return int(prefill_request_id) in self._installed

    def request_rows(self, prefill_request_id: int) -> Any:
        """The engine's current rows for one request, one row per layer.

        Writebacks mutate rows, so callers read only after the consumer has
        retired every writeback of the request.

        Returns:
            An int32 numpy array of shape ``(layers, pages)``.
        """
        message = self._send_and_wait(
            {"cmd": "request_rows", "prefill_request_id": int(prefill_request_id)},
            timeout=10.0,
        )
        return message["rows"]

    def mark_pages_decode(
        self,
        prefill_request_id: int,
        logical_page_ids: Sequence[int],
        layer_index: int = -1,
        timeout: float | None = None,
    ) -> int:
        """Publish decode ownership before producer blocks are released.

        Conservation marks one layer row at a time because warm sets may
        differ per layer; the legacy whole-request mark keeps layer_index=-1.
        The command ACKs synchronously, so the timeout must stay short: the
        child can serialize this behind an in-progress engine build, and a
        warm release may not park the notification path for minutes. Expiry
        raises before any release is recorded, leaving ownership with the
        producer.
        """
        if not self.ready:
            raise RuntimeError("peer fetch producer host is not READY")
        pages = tuple(int(page_id) for page_id in logical_page_ids)
        if not pages:
            return 0
        message = self._send_and_wait(
            {
                "cmd": "mark_pages_decode",
                "prefill_request_id": int(prefill_request_id),
                "logical_page_ids": list(pages),
                "layer_index": int(layer_index),
            },
            timeout=timeout,
        )
        marked = int(message.get("marked", 0))
        if marked != len(pages):
            raise RuntimeError(
                "peer fetch host marked an unexpected number of decode-owned pages"
            )
        return marked

    def mark_layers_decode(
        self,
        prefill_request_id: int,
        marks: Sequence[tuple[int, Sequence[int]]],
        timeout: float | None = None,
    ) -> int:
        """Conservation's per-layer ``mark_pages_decode`` in one command.

        The engine validates every ``(layer_index, pages)`` row before it
        publishes any, with the same timeout and failure semantics.
        """
        if not self.ready:
            raise RuntimeError("peer fetch producer host is not READY")
        layer_indices: list[int] = []
        page_offsets = [0]
        pages: list[int] = []
        for layer_index, layer_pages in marks:
            if not layer_pages:
                continue
            layer_indices.append(int(layer_index))
            pages.extend(layer_pages)
            page_offsets.append(len(pages))
        if not pages:
            return 0
        message = self._send_and_wait(
            {
                "cmd": "mark_layers_decode",
                "prefill_request_id": int(prefill_request_id),
                "layer_indices": layer_indices,
                "page_offsets": page_offsets,
                "logical_page_ids": pages,
            },
            timeout=timeout,
        )
        marked = int(message.get("marked", 0))
        if marked != len(pages):
            raise RuntimeError(
                "peer fetch host marked an unexpected number of decode-owned pages"
            )
        return marked

    def drain_swapped_block_ring(self) -> tuple[tuple[int, ...], bool]:
        """Read newly published raw entries from the APC eviction ring.

        Returns ``(entries, overflowed)``; ``decode_swapped_ring_entry`` splits
        an entry into the overwritten slot. ``overflowed`` means the engine
        reported drops (the host fell a full ring lap behind), so some
        swapped blocks never reached the ring: the caller must conservatively
        clear every prefix-cache entry that could name a producer block,
        because the missing ids cannot be recovered.

        Writers reserve with a bounded CAS, then publish a block id. A full
        queue increments the dropped count without reserving or overwriting
        any slot. A -1 entry is an unpublished reservation: stop and retry it
        next step, including after wraparound. Clear consumed slots to -1
        before publishing the read cursor, on the same CUDA stream. Power-of-two
        capacity keeps slot indexing consistent across uint32 cursor wrap.
        """
        ring = self._swapped_block_ring
        if ring is None:
            return (), False
        # Derive capacity from the buffer, not the class constant, so the
        # modulo arithmetic stays correct for any ring this host was given.
        capacity = ring.numel() - 3
        if capacity <= 0 or capacity > 1 << 31 or capacity & (capacity - 1):
            raise RuntimeError("Producer APC eviction ring capacity is invalid")
        counters = ring[0:2].cpu()
        append_cursor = int(counters[0].item()) & 0xFFFFFFFF
        dropped = int(counters[1].item()) & 0xFFFFFFFF
        overflowed = dropped != getattr(self, "_swapped_ring_dropped_seen", 0)
        if overflowed:
            self._swapped_ring_dropped_seen = dropped
        read = self._swapped_ring_read
        n = (append_cursor - read) & 0xFFFFFFFF
        if n > capacity:
            raise RuntimeError("Producer APC eviction ring reserved beyond capacity")
        if n == 0:
            return (), overflowed
        logged = getattr(self, "_swapped_ring_logged_backlog", 0)
        if n >= max(2 * logged, 1 << 16):
            self._swapped_ring_logged_backlog = n
            (logger.warning if 2 * n > capacity else logger.info)(
                "Producer APC eviction ring backlog reached %d of %d entries "
                "(UNIFIED_KV_SWAPPED_RING_CAPACITY)",
                n,
                capacity,
            )
        ids: list[int] = []
        scanned = 0
        while scanned < n:
            chunk = min(n - scanned, capacity - ((read + scanned) % capacity))
            start = 3 + ((read + scanned) % capacity)
            values = ring[start : start + chunk].cpu()
            holes = (values == -1).nonzero()
            taken_here = int(holes[0]) if holes.numel() else chunk
            taken = values[:taken_here]
            if taken_here and bool((taken < -1).any()):
                raise RuntimeError("Producer APC eviction ring entry is invalid")
            ids.extend(taken.tolist())
            if taken_here:
                ring[start : start + taken_here] = -1
            scanned += taken_here
            if taken_here < chunk:
                break
        if scanned:
            new_read = (read + scanned) & 0xFFFFFFFF
            self._swapped_ring_read = new_read
            # Ordered after the slot clears on the same stream; publish the
            # uint32 cursor through signed int32 tensor storage.
            ring[2] = new_read if new_read < 0x80000000 else new_read - 0x100000000
        return tuple(ids), overflowed

    def installed_request_ids(self) -> frozenset[int]:
        return frozenset(self._installed)

    def check_alive(self) -> None:
        """A dead engine after READY is terminal: §9 step 9 has no fallback."""
        if not self._ready:
            return
        process = self._process
        if process is not None and not process.is_alive():
            raise RuntimeError(
                "Unified KV peer fetch engine for consumer "
                f"{self._consumer_engine_id} died (exitcode="
                f"{process.exitcode}); published fetches cannot fall back."
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._ready = False
        if self._shared_child:
            if self._conn is not None and self._conn_lock is not None:
                try:
                    with self._conn_lock:
                        self._conn.send({"cmd": "shutdown_slot", "slot": self._slot})
                        if self._conn.poll(30):
                            self._conn.recv()
                except Exception:
                    logger.debug(
                        "Unified KV peer fetch slot shutdown failed", exc_info=True
                    )
            self._conn = None
            self._process = None
            self._installed.clear()
            self._swapped_block_ring = None
            return
        if self._conn is not None:
            try:
                self._conn.send({"cmd": "shutdown"})
                if self._conn.poll(30):
                    self._conn.recv()
            except Exception:
                logger.debug(
                    "Unified KV peer fetch shutdown handshake failed", exc_info=True
                )
            finally:
                try:
                    self._conn.close()
                finally:
                    self._conn = None
        if self._process is not None:
            self._process.join(30)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(10)
            self._process = None
        self._installed.clear()
        # The engine child maps this buffer; it is dead by this point.
        self._swapped_block_ring = None

    # --- pipe plumbing -------------------------------------------------- #

    def _recv(self, expected: str, timeout: float = 300.0) -> dict[str, Any]:
        conn = self._conn
        if conn is None:
            raise RuntimeError("peer fetch producer host has no worker connection")
        if not conn.poll(timeout):
            raise RuntimeError(
                f"peer fetch worker did not reply with {expected!r} within {timeout}s"
            )
        message = conn.recv()
        kind = message.get("type")
        if kind == "error":
            raise RuntimeError(
                "Unified KV peer fetch worker failed: "
                f"{message.get('error')}\n{message.get('traceback')}"
            )
        if kind != expected:
            raise RuntimeError(f"expected {expected!r} from worker, got {message!r}")
        return message

    def _send_and_wait(
        self, message: dict[str, Any], timeout: float | None = None
    ) -> dict[str, Any]:
        if not self.ready:
            raise RuntimeError("peer fetch producer host is not ready")
        conn = self._conn
        if conn is None:
            raise RuntimeError("peer fetch producer host has no worker connection")
        self.check_alive()
        msg = dict(message, slot=self._slot) if self._shared_child else message
        if self._conn_lock is not None:
            with self._conn_lock:
                conn.send(msg)
                return self._recv("ack", timeout if timeout is not None else 300.0)
        conn.send(msg)
        return self._recv("ack", timeout if timeout is not None else 300.0)
