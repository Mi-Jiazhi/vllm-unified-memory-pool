# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Consumer-side pinned-DRAM swap pool and zero-host-stall async DMA engine."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Maximum coalesced segments before switching from per-segment DMA batching to
# the contiguous HBM staging fast path (avoids >32 cudaMemcpyAsync driver lock
# acquisitions on CUDA < 12.8 drivers lacking cuMemcpyBatchAsync).
_MAX_DIRECT_RUNS = 32
# Default HBM staging bounce buffer capacity in blocks (~256 MiB at 157 KB/blk).
_DEFAULT_STAGING_BLOCKS = 1664
_NUM_PINNED_IDX_SLOTS = 16


def estimate_d_host_swap_reserved_bytes(
    *,
    enabled: bool,
    num_swap_blocks: int,
    staging_blocks: int = _DEFAULT_STAGING_BLOCKS,
    bytes_per_block: int = 163840,
) -> int:
    """Return HBM bytes reserved on a consumer GPU for the swap staging buffer."""
    if not enabled or num_swap_blocks <= 0:
        return 0
    cap = min(max(1, int(staging_blocks)), int(num_swap_blocks))
    raw = cap * bytes_per_block + cap * 8
    # Round up to 64 MiB to cover PyTorch CUDA caching allocator segment slack.
    align = 64 * 1024 * 1024
    return ((raw + align - 1) // align) * align


def coalesce_block_runs(
    gpu_block_ids: Sequence[int],
    host_slot_ids: Sequence[int],
) -> list[tuple[int, int, int]]:
    """Coalesce contiguous ``(gpu_block, host_slot)`` pairs into runs.

    Returns:
        List of ``(gpu_start, host_start, count)`` runs.
    """
    n = len(gpu_block_ids)
    if n != len(host_slot_ids):
        raise ValueError(
            f"gpu_block_ids ({n}) and host_slot_ids ({len(host_slot_ids)}) "
            "must have identical length."
        )
    if n == 0:
        return []
    g_arr = np.asarray(gpu_block_ids, dtype=np.int64)
    h_arr = np.asarray(host_slot_ids, dtype=np.int64)
    if n == 1:
        return [(int(g_arr[0]), int(h_arr[0]), 1)]
    breaks = np.flatnonzero((np.diff(g_arr) != 1) | (np.diff(h_arr) != 1)) + 1
    starts = np.empty(len(breaks) + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = breaks
    ends = np.empty_like(starts)
    ends[:-1] = breaks
    ends[-1] = n
    counts = ends - starts
    return [
        (int(g_arr[s]), int(h_arr[s]), int(c))
        for s, c in zip(starts.tolist(), counts.tolist(), strict=True)
    ]


def coalesce_1d_runs(slot_ids: Sequence[int]) -> list[tuple[int, int, int]]:
    """Coalesce contiguous 1D ``slot_ids`` into ``(offset, slot_start, count)``."""
    n = len(slot_ids)
    if n == 0:
        return []
    arr = np.asarray(slot_ids, dtype=np.int64)
    if n == 1:
        return [(0, int(arr[0]), 1)]
    breaks = np.flatnonzero(np.diff(arr) != 1) + 1
    starts = np.empty(len(breaks) + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = breaks
    ends = np.empty_like(starts)
    ends[:-1] = breaks
    ends[-1] = n
    counts = ends - starts
    return [
        (int(s), int(arr[s]), int(c))
        for s, c in zip(starts.tolist(), counts.tolist(), strict=True)
    ]


class HostSwapExtentAllocator:
    """Scheduler-side free-extent allocator for host swap slots.

    Preferentially hands out contiguous ``host_slot_ids`` runs so every
    ``D2H`` / ``H2D`` transfer requires only a single contiguous PCIe DMA
    burst between HBM staging and pinned host memory.
    """

    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError(f"capacity must be non-negative, got {capacity}")
        self.capacity = capacity
        # Sorted list of [start, length] free extents.
        self._extents: list[list[int]] = [[0, capacity]] if capacity > 0 else []
        self._num_free = capacity

    @property
    def num_free(self) -> int:
        return self._num_free

    def allocate(self, count: int) -> tuple[int, ...] | None:
        """Allocate ``count`` unique host slots, preferring a single extent."""
        if count <= 0:
            return ()
        if count > self._num_free:
            return None
        # First-fit single contiguous extent if available.
        for idx, (start, length) in enumerate(self._extents):
            if length >= count:
                out = tuple(range(start, start + count))
                if length == count:
                    self._extents.pop(idx)
                else:
                    self._extents[idx][0] = start + count
                    self._extents[idx][1] = length - count
                self._num_free -= count
                return out
        # Fallback: stitch multiple extents.
        slots: list[int] = []
        need = count
        while need > 0:
            start, length = self._extents[0]
            take = min(need, length)
            slots.extend(range(start, start + take))
            if take == length:
                self._extents.pop(0)
            else:
                self._extents[0][0] = start + take
                self._extents[0][1] = length - take
            need -= take
        self._num_free -= count
        return tuple(slots)

    def free(self, slots: Sequence[int]) -> None:
        """Return ``slots`` to the free extent map and coalesce neighbors."""
        if not slots:
            return
        runs = coalesce_1d_runs(sorted(int(s) for s in slots))
        for _, start, count in runs:
            if start < 0 or start + count > self.capacity:
                raise ValueError(
                    f"Slot range [{start}, {start + count}) out of bounds "
                    f"for capacity {self.capacity}"
                )
            self._insert_and_merge(start, count)
            self._num_free += count
        if self._num_free > self.capacity:
            raise RuntimeError(
                f"HostSwapExtentAllocator double-free: free={self._num_free} > "
                f"capacity={self.capacity}"
            )

    def _insert_and_merge(self, start: int, count: int) -> None:
        lo, hi = 0, len(self._extents)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._extents[mid][0] < start:
                lo = mid + 1
            else:
                hi = mid
        if lo > 0 and self._extents[lo - 1][0] + self._extents[lo - 1][1] > start:
            raise RuntimeError(f"Overlapping free at slot {start}")
        if lo < len(self._extents) and start + count > self._extents[lo][0]:
            raise RuntimeError(f"Overlapping free at slot {start + count}")
        self._extents.insert(lo, [start, count])
        # Merge right.
        if (
            lo + 1 < len(self._extents)
            and self._extents[lo][0] + self._extents[lo][1] == self._extents[lo + 1][0]
        ):
            self._extents[lo][1] += self._extents[lo + 1][1]
            self._extents.pop(lo + 1)
        # Merge left.
        if (
            lo > 0
            and self._extents[lo - 1][0] + self._extents[lo - 1][1]
            == self._extents[lo][0]
        ):
            self._extents[lo - 1][1] += self._extents[lo][1]
            self._extents.pop(lo)


@dataclass
class SwapStats:
    swap_out_reqs: int = 0
    swap_in_reqs: int = 0
    swap_out_blocks: int = 0
    swap_in_blocks: int = 0
    staged_d2h_calls: int = 0
    direct_d2h_calls: int = 0
    staged_h2d_calls: int = 0
    direct_h2d_calls: int = 0
    total_cpu_submit_us: float = 0.0


class ConsumerHostSwapPool:
    """Per-GPU pinned-DRAM swap slab and zero-host-stall async DMA engine."""

    def __init__(
        self,
        gpu_blocks_2d: torch.Tensor,
        num_swap_blocks: int,
        *,
        staging_blocks: int = _DEFAULT_STAGING_BLOCKS,
        max_direct_runs: int = _MAX_DIRECT_RUNS,
    ) -> None:
        if gpu_blocks_2d.ndim != 2 or gpu_blocks_2d.dtype != torch.uint8:
            raise ValueError(
                "gpu_blocks_2d must be a 2D uint8 tensor (num_gpu_blocks, "
                f"bytes_per_block), got shape={tuple(gpu_blocks_2d.shape)} "
                f"dtype={gpu_blocks_2d.dtype}."
            )
        if not gpu_blocks_2d.is_contiguous():
            raise ValueError("gpu_blocks_2d must be contiguous.")
        if num_swap_blocks <= 0:
            raise ValueError(f"num_swap_blocks must be positive, got {num_swap_blocks}")

        self.gpu_blocks_2d = gpu_blocks_2d
        self.num_gpu_blocks = int(gpu_blocks_2d.shape[0])
        self.bytes_per_block = int(gpu_blocks_2d.shape[1])
        self.num_swap_blocks = int(num_swap_blocks)
        self.is_cuda = gpu_blocks_2d.is_cuda
        self.device = gpu_blocks_2d.device
        self.max_direct_runs = max(1, int(max_direct_runs))
        self.stats = SwapStats()

        t0 = time.perf_counter()
        # Eagerly zero-initialize & pin so OS page tables are pre-faulted at
        # startup and runtime D2H never triggers kernel minor page faults.
        self.host_slab = torch.zeros(
            (self.num_swap_blocks, self.bytes_per_block),
            dtype=torch.uint8,
            pin_memory=self.is_cuda,
        )
        self._gpu_base_ptr = int(self.gpu_blocks_2d.data_ptr())
        self._host_base_ptr = int(self.host_slab.data_ptr())
        self._remap_lut: dict[int, int] = {
            -1: -1,
            **{i: i for i in range(self.num_gpu_blocks + 16)},
        }

        self._src_ptrs = torch.empty(self.max_direct_runs, dtype=torch.int64)
        self._dst_ptrs = torch.empty(self.max_direct_runs, dtype=torch.int64)
        self._sizes = torch.empty(self.max_direct_runs, dtype=torch.int64)

        self._pending_swap_out_events: list[tuple[str, torch.cuda.Event]] = []
        if self.is_cuda:
            self._swap_stream: torch.cuda.Stream | None = torch.cuda.Stream(
                device=self.device
            )
            cap = min(max(1, int(staging_blocks)), self.num_swap_blocks)
            self._staging_hbm: torch.Tensor | None = torch.empty(
                (cap, self.bytes_per_block),
                dtype=torch.uint8,
                device=self.device,
            )
            self._idx_pinned: torch.Tensor | None = torch.empty(
                (_NUM_PINNED_IDX_SLOTS, cap), dtype=torch.int64, pin_memory=True
            )
            self._idx_slot_events: list[torch.cuda.Event] = [
                torch.cuda.Event() for _ in range(_NUM_PINNED_IDX_SLOTS)
            ]
            self._idx_slot_cursor = 0
            self._idx_gpu: torch.Tensor | None = torch.empty(
                cap, dtype=torch.int64, device=self.device
            )
            # Eagerly warm index_select + index_copy_ + pinned H2D/D2H on 1 block
            # so the first live Swap-Out / Swap-In never pays lazy ATen init.
            with torch.cuda.device(self.device), torch.cuda.stream(self._swap_stream):
                self._idx_gpu[:1].zero_()
                torch.index_select(
                    self.gpu_blocks_2d, 0, self._idx_gpu[:1], out=self._staging_hbm[:1]
                )
                self.host_slab[:1].copy_(self._staging_hbm[:1], non_blocking=True)
                self._staging_hbm[:1].copy_(self.host_slab[:1], non_blocking=True)
                self.gpu_blocks_2d.index_copy_(
                    0, self._idx_gpu[:1], self._staging_hbm[:1]
                )
            self._swap_stream.synchronize()
            torch.cuda.empty_cache()
        else:
            self._swap_stream = None
            self._staging_hbm = None
            self._idx_pinned = None
            self._idx_slot_events = []
            self._idx_slot_cursor = 0
            self._idx_gpu = None

        elapsed_s = time.perf_counter() - t0
        slab_gib = (self.num_swap_blocks * self.bytes_per_block) / (1024**3)
        logger.info(
            "Initialized ConsumerHostSwapPool on %s: %d blocks x %d B "
            "(%.2f GiB pinned DRAM) in %.2f s.",
            self.device,
            self.num_swap_blocks,
            self.bytes_per_block,
            slab_gib,
            elapsed_s,
        )

    @classmethod
    def from_packed_storage(
        cls,
        storage: torch.UntypedStorage,
        bytes_per_block: int,
        num_swap_blocks: int,
    ) -> ConsumerHostSwapPool:
        """Build a swap pool over a packed KV ``UntypedStorage``."""
        total_bytes = storage.nbytes()
        if bytes_per_block <= 0 or total_bytes < bytes_per_block:
            raise ValueError(
                f"Invalid packed KV geometry: total_bytes={total_bytes}, "
                f"bytes_per_block={bytes_per_block}"
            )
        num_gpu_blocks = total_bytes // bytes_per_block
        gpu_blocks_2d = torch.empty(0, dtype=torch.uint8, device=storage.device).set_(
            storage,
            0,
            (num_gpu_blocks, bytes_per_block),
            (bytes_per_block, 1),
        )
        return cls(gpu_blocks_2d, num_swap_blocks)

    def _run_direct_batch(
        self,
        runs: list[tuple[int, int, int]],
        *,
        direction: str,
    ) -> None:
        bpb = self.bytes_per_block
        if not self.is_cuda:
            for g_start, h_start, count in runs:
                if direction == "d2h":
                    self.host_slab[h_start : h_start + count].copy_(
                        self.gpu_blocks_2d[g_start : g_start + count]
                    )
                else:
                    self.gpu_blocks_2d[g_start : g_start + count].copy_(
                        self.host_slab[h_start : h_start + count]
                    )
            return

        from vllm import _custom_ops as ops

        r = len(runs)
        src_np = self._src_ptrs.numpy()
        dst_np = self._dst_ptrs.numpy()
        sz_np = self._sizes.numpy()
        for i, (g_start, h_start, count) in enumerate(runs):
            g_ptr = self._gpu_base_ptr + g_start * bpb
            h_ptr = self._host_base_ptr + h_start * bpb
            if direction == "d2h":
                src_np[i] = g_ptr
                dst_np[i] = h_ptr
            else:
                src_np[i] = h_ptr
                dst_np[i] = g_ptr
            sz_np[i] = count * bpb
        ops.swap_blocks_batch(
            self._src_ptrs[:r],
            self._dst_ptrs[:r],
            self._sizes[:r],
            is_src_access_order_any=False,
        )

    def _run_staged_cuda(
        self,
        g_arr: np.ndarray,
        h_arr: np.ndarray,
        *,
        direction: str,
    ) -> None:
        assert self._staging_hbm is not None
        assert self._idx_pinned is not None
        assert self._idx_gpu is not None
        assert self._swap_stream is not None
        cap = int(self._staging_hbm.shape[0])
        total = int(g_arr.shape[0])
        if total > 0 and (
            int(g_arr.min()) < 0 or int(g_arr.max()) >= self.num_gpu_blocks
        ):
            raise ValueError(
                f"Swap GPU block ID out of bounds [0, {self.num_gpu_blocks}): "
                f"min={int(g_arr.min())}, max={int(g_arr.max())}"
            )

        for chunk_start in range(0, total, cap):
            chunk_end = min(chunk_start + cap, total)
            chunk_len = chunk_end - chunk_start
            slot = self._idx_slot_cursor
            self._idx_slot_cursor = (slot + 1) % _NUM_PINNED_IDX_SLOTS
            self._idx_slot_events[slot].synchronize()
            pinned_row = self._idx_pinned[slot]
            pinned_row.numpy()[:chunk_len] = g_arr[chunk_start:chunk_end]
            idx_gpu = self._idx_gpu[:chunk_len]
            idx_gpu.copy_(pinned_row[:chunk_len], non_blocking=True)
            self._idx_slot_events[slot].record(self._swap_stream)
            staging_slice = self._staging_hbm[:chunk_len]
            host_runs = coalesce_1d_runs(h_arr[chunk_start:chunk_end])

            if direction == "d2h":
                torch.index_select(
                    self.gpu_blocks_2d, 0, idx_gpu, out=staging_slice
                )
                for rel_off, h_start, count in host_runs:
                    self.host_slab[h_start : h_start + count].copy_(
                        staging_slice[rel_off : rel_off + count],
                        non_blocking=True,
                    )
            else:
                for rel_off, h_start, count in host_runs:
                    staging_slice[rel_off : rel_off + count].copy_(
                        self.host_slab[h_start : h_start + count],
                        non_blocking=True,
                    )
                self.gpu_blocks_2d.index_copy_(0, idx_gpu, staging_slice)

    def submit_swap_out(
        self,
        req_id: str,
        gpu_block_ids: Sequence[int],
        host_slot_ids: Sequence[int],
        compute_stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Asynchronously copy ``gpu_block_ids`` to ``host_slot_ids`` (D2H)."""
        if not gpu_block_ids:
            return
        t0 = time.perf_counter()
        g_arr = np.asarray(gpu_block_ids, dtype=np.int64)
        h_arr = np.asarray(host_slot_ids, dtype=np.int64)
        runs = coalesce_block_runs(g_arr, h_arr)
        if not self.is_cuda:
            self._run_direct_batch(runs, direction="d2h")
            self.stats.direct_d2h_calls += 1
        else:
            assert self._swap_stream is not None
            cur_stream = compute_stream or torch.cuda.current_stream(self.device)
            with torch.cuda.device(self.device), torch.cuda.stream(self._swap_stream):
                self._swap_stream.wait_stream(cur_stream)
                if len(runs) <= self.max_direct_runs:
                    self._run_direct_batch(runs, direction="d2h")
                    self.stats.direct_d2h_calls += 1
                else:
                    self._run_staged_cuda(g_arr, h_arr, direction="d2h")
                    self.stats.staged_d2h_calls += 1
                done_ev = torch.cuda.Event()
                done_ev.record(self._swap_stream)
                self._pending_swap_out_events.append((req_id, done_ev))

        self.stats.swap_out_reqs += 1
        self.stats.swap_out_blocks += len(gpu_block_ids)
        self.stats.total_cpu_submit_us += (time.perf_counter() - t0) * 1e6

    def submit_swap_in(
        self,
        req_id: str,
        new_gpu_block_ids: Sequence[int],
        host_slot_ids: Sequence[int],
        compute_stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Asynchronously restore ``host_slot_ids`` into ``new_gpu_block_ids`` (H2D)."""
        del req_id
        if not new_gpu_block_ids:
            return
        t0 = time.perf_counter()
        g_arr = np.asarray(new_gpu_block_ids, dtype=np.int64)
        h_arr = np.asarray(host_slot_ids, dtype=np.int64)
        runs = coalesce_block_runs(g_arr, h_arr)
        if not self.is_cuda:
            self._run_direct_batch(runs, direction="h2d")
            self.stats.direct_h2d_calls += 1
        else:
            assert self._swap_stream is not None
            cur_stream = compute_stream or torch.cuda.current_stream(self.device)
            with torch.cuda.device(self.device), torch.cuda.stream(self._swap_stream):
                # Wait for any prior block zeroing on cur_stream before writing.
                self._swap_stream.wait_stream(cur_stream)
                if len(runs) <= self.max_direct_runs:
                    self._run_direct_batch(runs, direction="h2d")
                    self.stats.direct_h2d_calls += 1
                else:
                    self._run_staged_cuda(g_arr, h_arr, direction="h2d")
                    self.stats.staged_h2d_calls += 1
            cur_stream.wait_stream(self._swap_stream)

        self.stats.swap_in_reqs += 1
        self.stats.swap_in_blocks += len(new_gpu_block_ids)
        self.stats.total_cpu_submit_us += (time.perf_counter() - t0) * 1e6

    def retire_completed_swap_outs(self) -> None:
        """Ensure any prior step's async D2H events have completed."""
        if not self._pending_swap_out_events:
            return
        for _, ev in self._pending_swap_out_events:
            ev.synchronize()
        self._pending_swap_out_events.clear()

    def remap_block_id_rows(
        self,
        block_ids: tuple[list[int], ...],
        old_to_new: dict[int, int],
    ) -> tuple[list[int], ...]:
        """Fast C-level bijective remap of a request's multi-group block rows."""
        if not old_to_new:
            return block_ids
        lut = self._remap_lut
        lut.update(old_to_new)
        try:
            return tuple(list(map(lut.__getitem__, row)) for row in block_ids)
        finally:
            for k in old_to_new:
                lut[k] = k
