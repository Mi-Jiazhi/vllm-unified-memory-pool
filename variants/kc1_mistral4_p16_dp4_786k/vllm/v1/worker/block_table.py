# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from collections.abc import Collection, Sequence

import numpy as np
import torch

from vllm.distributed import get_dcp_group, get_pcp_group
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.cp_utils import get_total_cp_world_size

logger = init_logger(__name__)


def _lserve_hang_diag_enabled() -> bool:
    value = os.environ.get("LSERVE_HANG_DIAG", "")
    return value.lower() in {"1", "true", "yes", "on"}


class _StackedFamily:
    """Shared storage for a run of same-geometry per-layer block tables.

    Unified KV splits the C4A layers into one KV cache group per layer, each
    owning an independent ``BlockTable``. Backing those tables with one
    contiguous ``[num_groups, ...]`` buffer lets the slot-mapping kernel and
    the CPU→GPU commit run once per family instead of once per layer, while
    every per-layer ``BlockTable`` keeps its own scheduler-visible state.
    """

    def __init__(self, group_indices: list[int]) -> None:
        self.group_indices = group_indices
        # [num_groups, max_num_reqs, max_num_blocks_per_req], int32
        self.block_buffer: CpuGpuBuffer | None = None
        # [num_groups, max_num_batched_tokens], int64 (GPU side only)
        self.slot_buffer: torch.Tensor | None = None
        # Double-buffered pinned staging ring for strided row commits, avoiding
        # synchronous host waits on the previous step's H2D DMA.
        self._commit_staging_ring: list[
            tuple[torch.Tensor, torch.cuda.Event] | None
        ] = [
            None,
            None,
        ]
        self._commit_ring_idx: int = 0
        # Shared across phase batches via share_device_buffers: tracks the
        # column high-water mark currently populated on the GPU buffer so
        # commits only transfer active columns while still zeroing shrunk tails.
        self._gpu_clean_cols_state: list[int] = [0]
        # Optional per-phase HBM shadow for PP decode cadence (when async
        # writeback does not mutate device block tables): keeps incremental
        # host updates on GPU so phase switches copy via HBM D2D (~4 us)
        # instead of re-uploading multi-MB stacked tables over PCIe every step.
        self._shadow_gpu: torch.Tensor | None = None
        self._shadow_clean_cols: int = 0

    def enable_shadow_gpu(
        self, shadow_rows: int, tables: tuple["BlockTable", ...]
    ) -> None:
        """Allocate a per-phase HBM shadow for this stacked family."""
        assert self.block_buffer is not None
        num_groups, max_reqs, max_cols = self.block_buffer.gpu.shape
        rows = min(max_reqs, max(1, int(shadow_rows)))
        self._shadow_gpu = torch.zeros(
            (num_groups, rows, max_cols),
            dtype=torch.int32,
            device=self.block_buffer.gpu.device,
        )
        self._shadow_clean_cols = 0
        for t in tables:
            t._shadow_cap = rows
            t._shadow_dirty_start = 0
            t._shadow_dirty_end = rows
            t._shadow_appended.clear()

    def _copy_rows_to_target(
        self,
        dst_buf: torch.Tensor,
        start: int,
        end: int,
        cols: int,
    ) -> None:
        assert self.block_buffer is not None
        max_cols = self.block_buffer.cpu.shape[2]
        src = (
            self.block_buffer.cpu[:, start:end]
            if cols == max_cols
            else self.block_buffer.cpu[:, start:end, :cols]
        )
        dst = (
            dst_buf[:, start:end] if cols == max_cols else dst_buf[:, start:end, :cols]
        )
        if src.is_contiguous() or not src.is_pinned():
            dst.copy_(src, non_blocking=True)
            return
        # A strided pinned source would be staged through a pageable buffer,
        # which blocks the host until the stream drains: gather it into a
        # double-buffered contiguous pinned ring using NumPy C memcpy.
        numel = src.numel()
        slot = self._commit_ring_idx
        self._commit_ring_idx = slot ^ 1
        entry = self._commit_staging_ring[slot]
        if entry is None or entry[0].numel() < numel:
            staging = torch.empty(
                1 << max(numel - 1, 0).bit_length(), dtype=src.dtype, pin_memory=True
            )
            fence = torch.cuda.Event()
            self._commit_staging_ring[slot] = (staging, fence)
        else:
            staging, fence = entry
            if not fence.query():
                fence.synchronize()
        staged = staging[:numel].view(src.shape)
        src_np = (
            self.block_buffer.np[:, start:end]
            if cols == max_cols
            else self.block_buffer.np[:, start:end, :cols]
        )
        staged.numpy()[:] = src_np
        dst.copy_(staged, non_blocking=True)
        cur_stream = torch.cuda.current_stream(dst.device)
        if isinstance(cur_stream, torch.cuda.Stream):
            fence.record(cur_stream)
        else:
            fence.record(
                torch.cuda.ExternalStream(
                    torch._C._cuda_getCurrentRawStream(dst.device.index),
                    dst.device,
                )
            )

    def commit_rows(self, start: int, end: int, active_cols: int | None = None) -> None:
        """Upload rows ``[start, end)`` of every member in one H2D copy."""
        assert self.block_buffer is not None
        if start >= end:
            return
        max_cols = self.block_buffer.cpu.shape[2]
        if active_cols is None or max_cols <= 64:
            cols = max_cols
            self._gpu_clean_cols_state[0] = max_cols
        else:
            clamped = min(max_cols, max(64, cdiv(max(1, int(active_cols)), 64) * 64))
            cols = max(clamped, self._gpu_clean_cols_state[0])
            if start == 0:
                self._gpu_clean_cols_state[0] = clamped
            else:
                self._gpu_clean_cols_state[0] = max(
                    self._gpu_clean_cols_state[0], clamped
                )
        self._copy_rows_to_target(self.block_buffer.gpu, start, end, cols)

    def commit_rows_to_shadow(
        self, start: int, end: int, active_cols: int | None = None
    ) -> None:
        """Upload dirty rows ``[start, end)`` into this phase's HBM shadow."""
        assert self.block_buffer is not None and self._shadow_gpu is not None
        if start >= end:
            return
        max_cols = self.block_buffer.cpu.shape[2]
        if active_cols is None or max_cols <= 64:
            cols = max_cols
            self._shadow_clean_cols = max_cols
        else:
            clamped = min(max_cols, max(64, cdiv(max(1, int(active_cols)), 64) * 64))
            cols = max(clamped, self._shadow_clean_cols)
            if start == 0:
                self._shadow_clean_cols = clamped
            else:
                self._shadow_clean_cols = max(self._shadow_clean_cols, clamped)
        self._copy_rows_to_target(self._shadow_gpu, start, end, cols)

    def add_stacked_row(
        self,
        tables: tuple["BlockTable", ...],
        block_ids: tuple[list[int], ...],
        row_idx: int,
        block_ids_np: tuple[np.ndarray, ...] | None = None,
    ) -> None:
        assert self.block_buffer is not None
        g_indices = self.group_indices
        first_len = len(block_ids[g_indices[0]])
        if not tables[0].use_hybrid_blocks and all(
            len(block_ids[g]) == first_len for g in g_indices[1:]
        ):
            if first_len > 0:
                if block_ids_np is not None:
                    buf = self.block_buffer.np
                    for idx, g in enumerate(g_indices):
                        buf[idx, row_idx, :first_len] = block_ids_np[g]
                else:
                    rows_2d = np.asarray(
                        [block_ids[g] for g in g_indices], dtype=np.int32
                    )
                    self.block_buffer.np[:, row_idx, :first_len] = rows_2d
                for t in tables:
                    t.num_blocks_per_row[row_idx] = first_len
                    t.mark_dirty(row_idx, row_idx + 1)
            else:
                for t in tables:
                    prev_len = int(t.num_blocks_per_row[row_idx])
                    t.num_blocks_per_row[row_idx] = 0
                    t._appended.pop(row_idx, None)
                    t._shadow_appended.pop(row_idx, None)
                    if prev_len > 0:
                        t._mark_shadow_dirty(row_idx, row_idx + 1)
            return
        for g, t in zip(g_indices, tables, strict=True):
            t.add_row(block_ids[g], row_idx)

    def append_stacked_row(
        self,
        tables: tuple["BlockTable", ...],
        block_ids: tuple[list[int], ...],
        row_idx: int,
    ) -> None:
        assert self.block_buffer is not None
        g_indices = self.group_indices
        first_len = len(block_ids[g_indices[0]])
        if not tables[0].use_hybrid_blocks and all(
            len(block_ids[g]) == first_len for g in g_indices[1:]
        ):
            if first_len == 0:
                return
            start = int(tables[0].num_blocks_per_row[row_idx])
            if all(int(t.num_blocks_per_row[row_idx]) == start for t in tables[1:]):
                rows_2d = np.asarray([block_ids[g] for g in g_indices], dtype=np.int32)
                self.block_buffer.np[:, row_idx, start : start + first_len] = rows_2d
                end_col = start + first_len
                for t in tables:
                    t.num_blocks_per_row[row_idx] = end_col
                    if t._shadow_cap > 0 and row_idx < t._shadow_cap:
                        t._shadow_appended.setdefault(row_idx, start)
                    if t.incremental_commit:
                        t._appended.setdefault(row_idx, start)
                    else:
                        t.mark_dirty(row_idx, row_idx + 1, shadow=False)
                return
        for g, t in zip(g_indices, tables, strict=True):
            t.append_row(block_ids[g], row_idx)

    def clear_stacked_row(self, tables: tuple["BlockTable", ...], row_idx: int) -> None:
        assert self.block_buffer is not None
        max_b = max(int(t.num_blocks_per_row[row_idx]) for t in tables)
        if max_b > 0:
            self.block_buffer.np[:, row_idx, :max_b] = 0
            for t in tables:
                if t.num_blocks_per_row[row_idx] > 0:
                    t.mark_dirty(row_idx, row_idx + 1)
                t.num_blocks_per_row[row_idx] = 0

    def move_stacked_row(
        self, tables: tuple["BlockTable", ...], src: int, tgt: int
    ) -> None:
        assert self.block_buffer is not None
        nb0 = int(tables[0].num_blocks_per_row[src])
        if all(int(t.num_blocks_per_row[src]) == nb0 for t in tables[1:]):
            if nb0 > 0:
                self.block_buffer.np[:, tgt, :nb0] = self.block_buffer.np[:, src, :nb0]
            for t in tables:
                prev_tgt = int(t.num_blocks_per_row[tgt])
                t.num_blocks_per_row[tgt] = nb0
                t._appended.pop(tgt, None)
                t._shadow_appended.pop(tgt, None)
                if nb0 > 0:
                    t.mark_dirty(tgt, tgt + 1)
                elif prev_tgt > 0:
                    t._mark_shadow_dirty(tgt, tgt + 1)
            return
        for t in tables:
            t.move_row(src, tgt)

    def swap_stacked_row(
        self, tables: tuple["BlockTable", ...], src: int, tgt: int
    ) -> None:
        assert self.block_buffer is not None
        max_b = max(
            max(int(t.num_blocks_per_row[src]), int(t.num_blocks_per_row[tgt]))
            for t in tables
        )
        src_tgt, tgt_src = [src, tgt], [tgt, src]
        if max_b > 0:
            self.block_buffer.np[:, src_tgt, :max_b] = self.block_buffer.np[
                :, tgt_src, :max_b
            ]
        low, high = min(src, tgt), max(src, tgt) + 1
        for t in tables:
            t.num_blocks_per_row[src_tgt] = t.num_blocks_per_row[tgt_src]
            t.mark_dirty(low, high)


class _StackedBufferView:
    """One group's slice of a buffer shared across a stacked family.

    Mirrors the ``CpuGpuBuffer`` surface ``BlockTable`` relies on
    (``.cpu``/``.gpu``/``.np``, ``copy_to_gpu``/``copy_to_cpu``). For slot
    mappings the backing tensor is GPU-only, so the CPU accessors are absent.
    """

    def __init__(self, buffer: CpuGpuBuffer | torch.Tensor, group_idx: int) -> None:
        self._buffer = buffer
        self._group_idx = group_idx
        if isinstance(buffer, CpuGpuBuffer):
            self.gpu = buffer.gpu[group_idx]
            self.cpu = buffer.cpu[group_idx]
            self.np = buffer.np[group_idx]
        else:
            # Plain GPU tensor (slot mappings never touch the CPU side).
            self.gpu = buffer[group_idx]

    def copy_to_gpu(self, n: int | None = None) -> torch.Tensor:
        if n is None:
            return self.gpu.copy_(self.cpu, non_blocking=True)
        return self.gpu[:n].copy_(self.cpu[:n], non_blocking=True)

    def copy_to_cpu(self, n: int | None = None) -> torch.Tensor:
        if n is None:
            return self.cpu.copy_(self.gpu, non_blocking=True)
        return self.cpu[:n].copy_(self.gpu[:n], non_blocking=True)


_NO_CELLS = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))


def _upload_cells(
    gpu: torch.Tensor, offsets: np.ndarray, values: np.ndarray, pin_memory: bool
) -> None:
    """Write int32 ``values`` at flat element ``offsets`` of ``gpu``.

    One H2D and one launch, however many rows the cells span.
    """
    num_cells = len(offsets)
    cells = torch.empty((2, num_cells), dtype=torch.int64, pin_memory=pin_memory)
    cells_np = cells.numpy()
    cells_np[0] = offsets
    cells_np[1] = values
    device_cells = torch.empty((2, num_cells), dtype=torch.int64, device=gpu.device)
    device_cells.copy_(cells, non_blocking=True)
    _scatter_cells_kernel[(triton.cdiv(num_cells, 1024),)](
        gpu, device_cells, num_cells, BLOCK_SIZE=1024
    )


class BlockTable:
    def __init__(
        self,
        block_size: int,
        max_num_reqs: int,
        max_num_blocks_per_req: int,
        max_num_batched_tokens: int,
        pin_memory: bool,
        device: torch.device,
        kernel_block_size: int,
        cp_kv_cache_interleave_size: int,
        stack_family: _StackedFamily | None = None,
        stack_group_idx: int | None = None,
        is_inactive: bool = False,
    ):
        """
        Args:
            block_size: Block size used for KV cache memory allocation
            max_num_reqs: Maximum number of concurrent requests supported.
            max_num_blocks_per_req: Maximum number of blocks per request.
            max_num_batched_tokens: Maximum number of tokens in a batch.
            pin_memory: Whether to pin memory for faster GPU transfers.
            device: Target device for the block table.
            kernel_block_size: The block_size of underlying attention kernel.
                Will be the same as `block_size` if `block_size` is supported
                by the attention kernel.
        """
        self.max_num_reqs = max_num_reqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.pin_memory = pin_memory
        self.device = device
        self.is_inactive = is_inactive

        if kernel_block_size == block_size:
            # Standard case: allocation and computation use same block size
            # No block splitting needed, direct mapping
            self.block_size = block_size
            self.blocks_per_kv_block = 1
            self.use_hybrid_blocks = False
        else:
            # Hybrid case: allocation block size differs from kernel block size
            # Memory blocks are subdivided to match kernel requirements
            # Example: 32-token memory blocks with 16-token kernel blocks
            # → Each memory block corresponds to 2 kernel blocks
            if block_size % kernel_block_size != 0:
                raise ValueError(
                    f"kernel_block_size {kernel_block_size} must divide "
                    f"kv_manager_block_size size {block_size} evenly"
                )

            self.block_size = kernel_block_size
            self.blocks_per_kv_block = block_size // kernel_block_size
            self.use_hybrid_blocks = True

        self.max_num_blocks_per_req = max_num_blocks_per_req * self.blocks_per_kv_block

        self.stack_family = stack_family
        self.stack_group_idx = stack_group_idx
        if is_inactive:
            self.block_table = self._make_buffer(1, 1, dtype=torch.int32)
            self.slot_mapping = self._make_buffer(1, dtype=torch.int64)
        elif stack_family is not None and stack_group_idx is not None:
            # First member of the family allocates the shared buffers sized
            # from its (identical) geometry; later members reuse them.
            if stack_family.block_buffer is None:
                stack_family.block_buffer = self._make_buffer(
                    len(stack_family.group_indices),
                    self.max_num_reqs,
                    self.max_num_blocks_per_req,
                    dtype=torch.int32,
                )
                stack_family.slot_buffer = torch.zeros(
                    (len(stack_family.group_indices), self.max_num_batched_tokens),
                    dtype=torch.int64,
                    device=device,
                )
            self.block_table = _StackedBufferView(
                stack_family.block_buffer, stack_group_idx
            )
            self.slot_mapping = _StackedBufferView(
                stack_family.slot_buffer, stack_group_idx
            )
        else:
            self.block_table = self._make_buffer(
                self.max_num_reqs, self.max_num_blocks_per_req, dtype=torch.int32
            )
            self.slot_mapping = self._make_buffer(
                self.max_num_batched_tokens, dtype=torch.int64
            )
        self.num_blocks_per_row = np.zeros(max_num_reqs, dtype=np.int32)
        # A conservative half-open row interval, not an exact sparse diff.
        # Only audited consumers may skip copies; all other paths stay full-copy.
        self.incremental_commit = False
        self._dirty_start = max_num_reqs
        self._dirty_end = 0
        # Appended columns awaiting upload, row -> first such column. They lie
        # past the row length every in-flight native writeback planned with,
        # which bounds the cells it patches, so they upload cell-wise without
        # retiring it (MultiGroupBlockTable.commit_copies_rows ignores them).
        self._appended: dict[int, int] = {}
        # Optional per-phase HBM shadow tracking (PP decode cadence).
        # Standalone tables own `_shadow_gpu`; stacked tables share their
        # `_StackedFamily._shadow_gpu` and track row/cell diffs via `_shadow_cap`.
        self._shadow_gpu: torch.Tensor | None = None
        self._shadow_cap: int = 0
        self._shadow_dirty_start = max_num_reqs
        self._shadow_dirty_end = 0
        self._shadow_appended: dict[int, int] = {}
        self._gpu_clean_cols_state: list[int] = [0]

        if self.use_hybrid_blocks:
            self._kernel_block_arange = np.arange(0, self.blocks_per_kv_block).reshape(
                1, -1
            )
        else:
            self._kernel_block_arange = None

        try:
            self.pcp_world_size = get_pcp_group().world_size
            self.pcp_rank = get_pcp_group().rank_in_group
        except AssertionError:
            # PCP might not be initialized in testing
            self.pcp_world_size = 1
            self.pcp_rank = 0
        try:
            self.dcp_world_size = get_dcp_group().world_size
            self.dcp_rank = get_dcp_group().rank_in_group
        except AssertionError:
            # DCP might not be initialized in testing
            self.dcp_world_size = 1
            self.dcp_rank = 0
        self.cp_kv_cache_interleave_size = cp_kv_cache_interleave_size

    def share_device_buffers(self, owner: "BlockTable") -> None:
        """Use ``owner``'s device table and slot mapping; host rows stay own."""
        if self.stack_family is not None:
            assert self.stack_group_idx is not None
            assert self.stack_family.block_buffer is not None
            assert self.stack_family.slot_buffer is not None
            self.block_table = _StackedBufferView(
                self.stack_family.block_buffer, self.stack_group_idx
            )
            self.slot_mapping = _StackedBufferView(
                self.stack_family.slot_buffer, self.stack_group_idx
            )
        else:
            assert owner.stack_family is None
            self.block_table.gpu = owner.block_table.gpu
            self.slot_mapping.gpu = owner.slot_mapping.gpu
            self._gpu_clean_cols_state = owner._gpu_clean_cols_state
        self.mark_dirty(shadow=False)

    def enable_shadow_gpu(self, shadow_rows: int) -> None:
        """Allocate a per-phase HBM shadow for standalone incremental staging."""
        assert self.stack_family is None
        rows = min(self.max_num_reqs, max(1, int(shadow_rows)))
        self._shadow_gpu = torch.zeros(
            (rows, self.max_num_blocks_per_req), dtype=torch.int32, device=self.device
        )
        self._shadow_cap = rows
        self._shadow_dirty_start = 0
        self._shadow_dirty_end = rows
        self._shadow_appended.clear()

    def _mark_shadow_dirty(self, start: int = 0, end: int | None = None) -> None:
        cap = self._shadow_cap
        if cap <= 0:
            return
        end_clamped = cap if end is None else min(cap, end)
        if start < end_clamped:
            self._shadow_dirty_start = min(self._shadow_dirty_start, start)
            self._shadow_dirty_end = max(self._shadow_dirty_end, end_clamped)
            if end_clamped - start == 1:
                self._shadow_appended.pop(start, None)
                return
            for row in [r for r in self._shadow_appended if start <= r < end_clamped]:
                del self._shadow_appended[row]

    def _mark_shadow_committed(self, num_reqs: int) -> None:
        cap = self._shadow_cap
        if cap <= 0:
            return
        if self._shadow_dirty_end <= num_reqs:
            self._shadow_dirty_start = cap
            self._shadow_dirty_end = 0
        elif self._shadow_dirty_start < num_reqs:
            self._shadow_dirty_start = num_reqs

    def _pop_shadow_appended_cells(
        self, num_reqs: int, copied_start: int, copied_end: int
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self._shadow_appended:
            return _NO_CELLS
        rows: list[int] = []
        cols: list[int] = []
        for row in [r for r in self._shadow_appended if r < num_reqs]:
            first = self._shadow_appended.pop(row)
            if copied_start <= row < copied_end:
                continue
            end = int(self.num_blocks_per_row[row])
            if end > first:
                rows.extend([row] * (end - first))
                cols.extend(range(first, end))
        return np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)

    def append_row(
        self,
        block_ids: list[int],
        row_idx: int,
    ) -> None:
        if not block_ids:
            return
        start = self._write_blocks(block_ids, row_idx)
        if self._shadow_cap > 0 and row_idx < self._shadow_cap:
            self._shadow_appended.setdefault(row_idx, start)
        if self.incremental_commit:
            self._appended.setdefault(row_idx, start)
        else:
            self.mark_dirty(row_idx, row_idx + 1, shadow=False)

    def add_row(self, block_ids: list[int], row_idx: int) -> None:
        prev_len = int(self.num_blocks_per_row[row_idx])
        self.num_blocks_per_row[row_idx] = 0
        self._appended.pop(row_idx, None)
        self._shadow_appended.pop(row_idx, None)
        if block_ids:
            self._write_blocks(block_ids, row_idx)
            self.mark_dirty(row_idx, row_idx + 1)
        elif prev_len > 0:
            self._mark_shadow_dirty(row_idx, row_idx + 1)

    def park_rows(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Copy out ``rows`` and their lengths, then clear them."""
        lens = self.num_blocks_per_row[rows]
        width = int(lens.max(initial=0))
        saved = self.block_table.np[rows, :width]
        if width:
            self.block_table.np[rows, :width] = 0
        self.num_blocks_per_row[rows] = 0
        for row in rows.tolist():
            self._appended.pop(row, None)
        self.mark_dirty(int(rows.min()), int(rows.max()) + 1)
        return saved, lens

    def restore_rows(
        self,
        rows: np.ndarray,
        saved: np.ndarray,
        lens: np.ndarray,
        block_ids: Sequence[list[int]],
    ) -> None:
        """``add_row`` for ``rows`` from ``park_rows`` output.

        The saved prefixes are authoritative for the blocks they cover; only
        the part of each ``block_ids`` past them is read from the Python list.
        """
        width = saved.shape[1]
        # Values before the lengths: other threads read rows up to their length.
        if width:
            self.block_table.np[rows, :width] = saved
        self.num_blocks_per_row[rows] = lens
        if self._appended:
            for row in rows.tolist():
                self._appended.pop(row, None)
        covered = lens // self.blocks_per_kv_block
        num_ids = np.fromiter(map(len, block_ids), dtype=covered.dtype, count=len(rows))
        for i in np.flatnonzero(num_ids > covered).tolist():
            self._write_blocks(block_ids[i][covered[i] :], int(rows[i]))
        self.mark_dirty(int(rows.min()), int(rows.max()) + 1)

    def _write_blocks(self, block_ids: list[int], row_idx: int) -> int:
        """Append ``block_ids`` to the CPU row; returns the first new column."""
        if self.use_hybrid_blocks:
            block_ids = self.map_to_kernel_blocks(
                np.array(block_ids), self.blocks_per_kv_block, self._kernel_block_arange
            )

        num_blocks = len(block_ids)
        start = int(self.num_blocks_per_row[row_idx])
        # Values before the length: other threads read rows up to their length.
        self.block_table.np[row_idx, start : start + num_blocks] = block_ids
        self.num_blocks_per_row[row_idx] += num_blocks
        return start

    def set_entries(
        self,
        row_idx: int,
        cols: Sequence[int],
        block_ids: Sequence[int],
    ) -> None:
        """Replace existing entries in one row without changing its length."""
        if len(cols) != len(block_ids):
            raise ValueError(
                f"cols has length {len(cols)} but block_ids has length "
                f"{len(block_ids)}."
            )
        num_kernel_blocks = int(self.num_blocks_per_row[row_idx])
        max_logical_blocks = num_kernel_blocks // self.blocks_per_kv_block
        normalized_cols = [int(col) for col in cols]
        if any(col < 0 or col >= max_logical_blocks for col in normalized_cols):
            raise IndexError(
                f"set_entries columns must be in [0, {max_logical_blocks}), got "
                f"{normalized_cols}."
            )
        if self.use_hybrid_blocks:
            for col, block_id in zip(normalized_cols, block_ids, strict=True):
                start = col * self.blocks_per_kv_block
                end = start + self.blocks_per_kv_block
                self.block_table.np[row_idx, start:end] = int(
                    block_id
                ) * self.blocks_per_kv_block + np.arange(
                    self.blocks_per_kv_block, dtype=np.int32
                )
            if normalized_cols:
                self.mark_dirty(row_idx, row_idx + 1)
            return
        self.block_table.np[row_idx, normalized_cols] = np.asarray(
            block_ids, dtype=np.int32
        )
        # Keep the device side coherent immediately: the Unified KV
        # pending-remap drain patches rows mid-forward, after this step's
        # commit_block_table, and the same step's miss detect reads .gpu.
        # Without this the detect sees the pre-patch (remote) view and
        # fetches a page whose producer row is already decode-owned.
        # The CPU row is pinned and already updated, so one non-blocking
        # row copy on the current stream keeps the same-stream visibility
        # of the old element scatter without aten::to's per-call
        # cudaStreamSynchronize on pageable staging.
        self.block_table.gpu[row_idx, :num_kernel_blocks].copy_(
            self.block_table.cpu[row_idx, :num_kernel_blocks], non_blocking=True
        )
        self._mark_shadow_dirty(row_idx, row_idx + 1)
        # This prefix copy does not resolve a dirty tail (e.g. after clear_row).
        # Native CPU+GPU patches likewise leave any existing interval intact.

    def clear_row(self, row_idx: int) -> None:
        num_blocks = self.num_blocks_per_row[row_idx]
        if num_blocks > 0:
            self.block_table.np[row_idx, :num_blocks] = 0
            self.mark_dirty(row_idx, row_idx + 1)
        self.num_blocks_per_row[row_idx] = 0

    def move_row(self, src: int, tgt: int) -> None:
        prev_tgt = int(self.num_blocks_per_row[tgt])
        num_blocks = self.num_blocks_per_row[src]
        block_table_np = self.block_table.np
        block_table_np[tgt, :num_blocks] = block_table_np[src, :num_blocks]
        self.num_blocks_per_row[tgt] = num_blocks
        self._appended.pop(tgt, None)
        self._shadow_appended.pop(tgt, None)
        if num_blocks > 0:
            self.mark_dirty(tgt, tgt + 1)
        elif prev_tgt > 0:
            self._mark_shadow_dirty(tgt, tgt + 1)

    def swap_row(self, src: int, tgt: int) -> None:
        src_tgt, tgt_src = [src, tgt], [tgt, src]
        self.num_blocks_per_row[src_tgt] = self.num_blocks_per_row[tgt_src]
        self.block_table.np[src_tgt] = self.block_table.np[tgt_src]
        self.mark_dirty(min(src, tgt), max(src, tgt) + 1)

    def compute_slot_mapping(
        self,
        num_reqs: int,
        query_start_loc: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc_cpu: np.ndarray | None = None,
        positions_cpu: np.ndarray | None = None,
    ) -> None:
        num_tokens = positions.shape[0]
        total_cp_world_size = self.pcp_world_size * self.dcp_world_size
        total_cp_rank = self.pcp_rank * self.dcp_world_size + self.dcp_rank
        if _lserve_hang_diag_enabled():
            logger.warning(
                "[LSERVE_HANG_DIAG] BlockTable compute_slot_mapping kernel begin "
                "block_size=%d num_reqs=%d num_tokens=%d max_tokens=%d",
                self.block_size,
                num_reqs,
                num_tokens,
                self.max_num_batched_tokens,
            )
        _compute_slot_mapping_kernel[(num_reqs + 1,)](
            num_tokens,
            self.max_num_batched_tokens,
            query_start_loc,
            positions,
            self.block_table.gpu,
            self.block_table.gpu.stride(0),
            self.block_size,
            self.slot_mapping.gpu,
            TOTAL_CP_WORLD_SIZE=total_cp_world_size,
            TOTAL_CP_RANK=total_cp_rank,
            CP_KV_CACHE_INTERLEAVE_SIZE=self.cp_kv_cache_interleave_size,
            PAD_ID=PAD_SLOT_ID,
            BLOCK_SIZE=1024,
        )
        if _lserve_hang_diag_enabled():
            logger.warning(
                "[LSERVE_HANG_DIAG] BlockTable compute_slot_mapping kernel done "
                "block_size=%d",
                self.block_size,
            )

    def prewarm_compute_slot_mapping(self) -> None:
        """Preload the Triton slot-mapping kernel before service kernels run."""
        query_start_loc = torch.tensor(
            [0, 1],
            dtype=torch.int32,
            device=self.device,
        )
        positions = torch.zeros(1, dtype=torch.int64, device=self.device)
        if _lserve_hang_diag_enabled():
            logger.warning(
                "[LSERVE_HANG_DIAG] BlockTable prewarm slot mapping begin "
                "block_size=%d",
                self.block_size,
            )
        _compute_slot_mapping_kernel[(2,)](
            1,
            1,
            query_start_loc,
            positions,
            self.block_table.gpu,
            self.block_table.gpu.stride(0),
            self.block_size,
            self.slot_mapping.gpu,
            TOTAL_CP_WORLD_SIZE=self.pcp_world_size * self.dcp_world_size,
            TOTAL_CP_RANK=self.pcp_rank * self.dcp_world_size + self.dcp_rank,
            CP_KV_CACHE_INTERLEAVE_SIZE=self.cp_kv_cache_interleave_size,
            PAD_ID=PAD_SLOT_ID,
            BLOCK_SIZE=1024,
        )
        torch.cuda.current_stream(self.device).synchronize()
        if _lserve_hang_diag_enabled():
            logger.warning(
                "[LSERVE_HANG_DIAG] BlockTable prewarm slot mapping done block_size=%d",
                self.block_size,
            )

    def set_incremental_commit(self, enabled: bool) -> None:
        if enabled and not self.incremental_commit:
            self.mark_dirty(shadow=False)
        if not enabled:
            self._appended.clear()
        self.incremental_commit = enabled

    def mark_dirty(
        self, start: int = 0, end: int | None = None, *, shadow: bool = True
    ) -> None:
        """Restore these rows from the CPU mirror at the next prefix commit."""
        if end is None:
            end = self.max_num_reqs
        if start < end:
            self._dirty_start = min(self._dirty_start, start)
            self._dirty_end = max(self._dirty_end, end)
            if end - start == 1:
                self._appended.pop(start, None)
            else:
                for row in [row for row in self._appended if start <= row < end]:
                    del self._appended[row]
        if shadow:
            self._mark_shadow_dirty(start, end)

    def _mark_committed(self, num_reqs: int) -> None:
        if self._dirty_end <= num_reqs:
            self._dirty_start = self.max_num_reqs
            self._dirty_end = 0
        elif self._dirty_start < num_reqs:
            self._dirty_start = num_reqs

    def _pop_appended_cells(
        self, num_reqs: int, copied_start: int, copied_end: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """(rows, cols) of the appended cells a ``num_reqs`` commit uploads.

        Rows in ``[copied_start, copied_end)`` were just copied whole; rows at
        or past ``num_reqs`` stay pending.
        """
        if not self._appended:
            return _NO_CELLS
        rows: list[int] = []
        cols: list[int] = []
        for row in [row for row in self._appended if row < num_reqs]:
            first = self._appended.pop(row)
            if copied_start <= row < copied_end:
                continue
            end = int(self.num_blocks_per_row[row])
            rows.extend([row] * (end - first))
            cols.extend(range(first, end))
        return np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)

    def commit_block_table(self, num_reqs: int) -> None:
        if not self.incremental_commit:
            self.block_table.copy_to_gpu(num_reqs)
        else:
            start = self._dirty_start
            end = min(self._dirty_end, num_reqs)
            if start < end:
                self.block_table.gpu[start:end].copy_(
                    self.block_table.cpu[start:end], non_blocking=True
                )
            rows, cols = self._pop_appended_cells(num_reqs, start, end)
            if len(rows):
                gpu = self.block_table.gpu
                _upload_cells(
                    gpu,
                    rows * gpu.stride(0) + cols * gpu.stride(1),
                    self.block_table.np[rows, cols],
                    self.pin_memory,
                )
        self._mark_committed(num_reqs)

    def prewarm_cell_upload(self) -> None:
        """Load the appended-cell upload kernel; rewrites cell (0, 0) as is."""
        _upload_cells(
            self.block_table.gpu,
            np.zeros(1, dtype=np.int64),
            self.block_table.np[0, :1],
            self.pin_memory,
        )

    def clear(self) -> None:
        self.block_table.gpu.fill_(0)
        self.block_table.cpu.fill_(0)
        self._dirty_start = self.max_num_reqs
        self._dirty_end = 0
        self._appended.clear()
        if self._shadow_gpu is not None:
            self._shadow_gpu.fill_(0)
        self._shadow_dirty_start = self._shadow_cap
        self._shadow_dirty_end = 0
        self._shadow_appended.clear()

    @staticmethod
    def map_to_kernel_blocks(
        kv_manager_block_ids: np.ndarray,
        blocks_per_kv_block: int,
        kernel_block_arange: np.ndarray,
    ) -> np.ndarray:
        """Convert kv_manager_block_id IDs to kernel block IDs.

        Example:
            # kv_manager_block_ids: 32 tokens,
            # Kernel block size: 16 tokens
            # blocks_per_kv_block = 2
            >>> kv_manager_block_ids = np.array([0, 1, 2])
            >>> Result: [0, 1, 2, 3, 4, 5]

            # Each kv_manager_block_id maps to 2 kernel block id:
            # kv_manager_block_id 0 → kernel block id [0, 1]
            # kv_manager_block_id 1 → kernel block id [2, 3]
            # kv_manager_block_id 2 → kernel block id [4, 5]
        """
        if blocks_per_kv_block == 1:
            return kv_manager_block_ids

        kernel_block_ids = (
            kv_manager_block_ids.reshape(-1, 1) * blocks_per_kv_block
            + kernel_block_arange
        )

        return kernel_block_ids.reshape(-1)

    def get_device_tensor(self, num_reqs: int) -> torch.Tensor:
        """Returns the device tensor of the block table."""
        return self.block_table.gpu[:num_reqs]

    def get_cpu_tensor(self) -> torch.Tensor:
        """Returns the CPU tensor of the block table."""
        return self.block_table.cpu

    def get_numpy_array(self) -> np.ndarray:
        """Returns the numpy array of the block table."""
        return self.block_table.np

    def _make_buffer(
        self, *size: int | torch.SymInt, dtype: torch.dtype
    ) -> CpuGpuBuffer:
        return CpuGpuBuffer(
            *size, dtype=dtype, device=self.device, pin_memory=self.pin_memory
        )


class ParkedRows:
    """Rows a step took out of a block table, kept for their requests' return.

    One ``(saved, lens)`` pair per KV cache group: the row prefixes as a
    ``[num_rows, width]`` array and each row's length.
    """

    def __init__(
        self,
        groups: list[tuple[np.ndarray, np.ndarray]],
        stacked_saved: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]]
        | None = None,
    ) -> None:
        self.groups = groups
        self.stacked_saved = stacked_saved or {}

    def row(self, group_idx: int, i: int) -> np.ndarray:
        saved, lens = self.groups[group_idx]
        return saved[i, : lens[i]]


class MultiGroupBlockTable:
    """The BlockTables for each KV cache group."""

    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        max_num_batched_tokens: int,
        pin_memory: bool,
        device: torch.device,
        block_sizes: list[int],
        kernel_block_sizes: list[int],
        max_num_blocks: list[int] | None = None,
        cp_kv_cache_interleave_size: int = 1,
        stacked_group_families: list[list[int]] | None = None,
        inactive_groups: Collection[int] | None = None,
    ) -> None:
        if len(kernel_block_sizes) != len(block_sizes):
            raise ValueError(
                f"kernel_block_sizes length ({len(kernel_block_sizes)}) "
                f"must match block_sizes length ({len(block_sizes)})"
            )
        if max_num_blocks is None:
            # Note(hc): each dcp rank only store
            # (max_model_len//dcp_world_size) tokens in kvcache,
            # so the block_size which used for calc max_num_blocks_per_req
            # must be multiplied by dcp_world_size.
            total_cp_world_size = get_total_cp_world_size()
            max_num_blocks = [
                cdiv(max_model_len, block_size * total_cp_world_size)
                for block_size in block_sizes
            ]

        if len(max_num_blocks) != len(block_sizes):
            raise ValueError(
                f"max_num_blocks length ({len(max_num_blocks)}) "
                f"must match block_sizes length ({len(block_sizes)})"
            )

        # Align to a multiple of (128 / block_size) as required
        # by some attention backends such as TRTLLM (#39324)
        max_num_blocks = [
            cdiv(n, 128 // bs) * (128 // bs) if bs <= 128 else n
            for n, bs in zip(max_num_blocks, block_sizes)
        ]

        self.inactive_groups: frozenset[int] = frozenset(inactive_groups or ())
        self.stacked_families: list[_StackedFamily] = []
        stack_entry_by_group: dict[int, tuple[_StackedFamily, int]] = {}
        for group_indices in stacked_group_families or []:
            if len(group_indices) < 2:
                continue
            if any(g in self.inactive_groups for g in group_indices):
                raise ValueError(
                    f"Stacked block-table family {group_indices} includes "
                    f"inactive groups {sorted(self.inactive_groups)}."
                )
            if group_indices != list(
                range(group_indices[0], group_indices[0] + len(group_indices))
            ):
                raise ValueError(
                    f"Stacked block-table families must be contiguous group "
                    f"indices, got {group_indices}."
                )
            geometries = {
                (block_sizes[i], kernel_block_sizes[i], max_num_blocks[i])
                for i in group_indices
            }
            if len(geometries) != 1:
                raise ValueError(
                    f"Stacked block-table family {group_indices} mixes group "
                    f"geometries: {geometries}."
                )
            family = _StackedFamily(list(group_indices))
            self.stacked_families.append(family)
            for member_idx, group_idx in enumerate(group_indices):
                stack_entry_by_group[group_idx] = (family, member_idx)

        self.block_tables = []
        for i, (block_size, kernel_block_size, max_num_blocks_per_req) in enumerate(
            zip(block_sizes, kernel_block_sizes, max_num_blocks, strict=True)
        ):
            stack_entry = stack_entry_by_group.get(i)
            self.block_tables.append(
                BlockTable(
                    block_size,
                    max_num_reqs,
                    max_num_blocks_per_req,
                    max_num_batched_tokens,
                    pin_memory,
                    device,
                    kernel_block_size,
                    cp_kv_cache_interleave_size,
                    stack_family=stack_entry[0] if stack_entry else None,
                    stack_group_idx=stack_entry[1] if stack_entry else None,
                    is_inactive=i in self.inactive_groups,
                )
            )
        self._stacked_commit_tables = tuple(
            (family, tuple(self.block_tables[g] for g in family.group_indices))
            for family in self.stacked_families
        )
        self._standalone_commit_tables = tuple(
            table
            for table in self.block_tables
            if table.stack_family is None and not table.is_inactive
        )
        self._shadow_standalone_tables: tuple[BlockTable, ...] = ()
        self._non_shadow_standalone_tables: tuple[BlockTable, ...] = (
            self._standalone_commit_tables
        )
        self._shadow_d2d_desc: CpuGpuBuffer | None = None
        self._shadow_cells_cpu: torch.Tensor | None = None
        self._shadow_cells_gpu: torch.Tensor | None = None
        self._shadow_cells_fence: torch.cuda.Event | None = None
        self._standalone_active_pairs = tuple(
            (i, table)
            for i, table in enumerate(self.block_tables)
            if table.stack_family is None and not table.is_inactive
        )
        self._active_slot_tables = tuple(
            table for table in self.block_tables if not table.is_inactive
        )
        self._slot_mapping_metadata: CpuGpuBuffer | None = None
        if len(self._active_slot_tables) > 1 and device.type == "cuda":
            # One row per active group: input pointer, output pointer, row stride, size.
            self._slot_mapping_metadata = self._active_slot_tables[0]._make_buffer(
                len(self._active_slot_tables), 4, dtype=torch.uint64
            )
        self.refresh_slot_mapping_metadata()

    def refresh_slot_mapping_metadata(self) -> None:
        """Refresh pointers and CP constants after storage recreation or wake-up.

        Call with no slot-mapping work in flight. The metadata buffer itself
        stays at the same address for captured graphs.
        """
        if self._slot_mapping_metadata is None:
            return
        head = self._active_slot_tables[0]
        cp_params = (
            head.pcp_world_size * head.dcp_world_size,
            head.pcp_rank * head.dcp_world_size + head.dcp_rank,
            head.cp_kv_cache_interleave_size,
        )
        for table in self._active_slot_tables:
            if (
                table.pcp_world_size * table.dcp_world_size,
                table.pcp_rank * table.dcp_world_size + table.dcp_rank,
                table.cp_kv_cache_interleave_size,
            ) != cp_params:
                raise ValueError("Slot-mapping groups must share CP parameters.")
        (
            self._slot_mapping_cp_world_size,
            self._slot_mapping_cp_rank,
            self._slot_mapping_cp_interleave_size,
        ) = cp_params
        for slot_idx, table in enumerate(self._active_slot_tables):
            self._slot_mapping_metadata.np[slot_idx] = (
                table.block_table.gpu.data_ptr(),
                table.slot_mapping.gpu.data_ptr(),
                table.block_table.gpu.stride(0),
                table.block_size,
            )
        self._slot_mapping_metadata.copy_to_gpu()

    def share_device_buffers(self, owner: "MultiGroupBlockTable") -> None:
        """Back the device side with ``owner``'s buffers, keeping own host rows.

        The device rows then hold whichever table committed last, so a table
        must ``mark_dirty`` every row before committing after the other one.
        """
        for family, owner_family in zip(
            self.stacked_families, owner.stacked_families, strict=True
        ):
            assert family.group_indices == owner_family.group_indices
            assert family.block_buffer is not None
            assert owner_family.block_buffer is not None
            family.block_buffer.gpu = owner_family.block_buffer.gpu
            family.slot_buffer = owner_family.slot_buffer
            family._gpu_clean_cols_state = owner_family._gpu_clean_cols_state
        for table, owner_table in zip(
            self.block_tables, owner.block_tables, strict=True
        ):
            table.share_device_buffers(owner_table)
        self.refresh_slot_mapping_metadata()

    def append_row(self, block_ids: tuple[list[int], ...], row_idx: int) -> None:
        for i, block_table in self._standalone_active_pairs:
            block_table.append_row(block_ids[i], row_idx)
        for family, tables in self._stacked_commit_tables:
            family.append_stacked_row(tables, block_ids, row_idx)

    def add_row(
        self,
        block_ids: tuple[list[int], ...],
        row_idx: int,
        block_ids_np: tuple[np.ndarray, ...] | None = None,
    ) -> None:
        for i, block_table in self._standalone_active_pairs:
            block_table.add_row(block_ids[i], row_idx)
        for family, tables in self._stacked_commit_tables:
            family.add_stacked_row(tables, block_ids, row_idx, block_ids_np=block_ids_np)

    def park_rows(self, rows: Sequence[int]) -> "ParkedRows":
        index = np.asarray(rows, dtype=np.int64)
        num_rows = len(index)
        empty_saved = np.empty((num_rows, 0), dtype=np.int32)
        empty_lens = np.zeros(num_rows, dtype=np.int32)
        groups: list[tuple[np.ndarray, np.ndarray]] = [
            (empty_saved, empty_lens) for _ in range(len(self.block_tables))
        ]
        stacked_saved: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
        for i, table in self._standalone_active_pairs:
            groups[i] = table.park_rows(index)
        if num_rows > 0:
            r_min, r_max = int(index.min()), int(index.max()) + 1
            row_list = index.tolist()
            for family, tables in self._stacked_commit_tables:
                assert family.block_buffer is not None
                all_lens = np.stack(
                    [t.num_blocks_per_row[index] for t in tables], axis=0
                )
                width = int(all_lens.max(initial=0))
                saved_3d = family.block_buffer.np[:, index, :width]
                if width > 0:
                    family.block_buffer.np[:, index, :width] = 0
                for k, (g, t) in enumerate(
                    zip(family.group_indices, tables, strict=True)
                ):
                    t.num_blocks_per_row[index] = 0
                    if t._appended:
                        for r in row_list:
                            t._appended.pop(r, None)
                    t.mark_dirty(r_min, r_max)
                    groups[g] = (saved_3d[k], all_lens[k])
                stacked_saved[tuple(family.group_indices)] = (saved_3d, all_lens)
        return ParkedRows(groups, stacked_saved)

    def restore_rows(
        self,
        rows: Sequence[int],
        parked: "ParkedRows",
        picks: Sequence[int],
        block_ids: Sequence[tuple[list[int], ...]],
    ) -> None:
        """Restore ``parked`` rows ``picks`` into ``rows``; see ``park_rows``."""
        index = np.asarray(rows, dtype=np.int64)
        if len(index) == 0:
            return
        pick = np.asarray(picks, dtype=np.int64)
        for group_idx, table in self._standalone_active_pairs:
            saved, lens = parked.groups[group_idx]
            table.restore_rows(
                index, saved[pick], lens[pick], [ids[group_idx] for ids in block_ids]
            )
        r_min, r_max = int(index.min()), int(index.max()) + 1
        row_list = index.tolist()
        for family, tables in self._stacked_commit_tables:
            key = tuple(family.group_indices)
            if key in parked.stacked_saved and not tables[0].use_hybrid_blocks:
                assert family.block_buffer is not None
                saved_3d, all_lens = parked.stacked_saved[key]
                width = saved_3d.shape[2]
                if width > 0:
                    family.block_buffer.np[:, index, :width] = saved_3d[:, pick]
                picked_lens = all_lens[:, pick]
                for k, (g, t) in enumerate(
                    zip(family.group_indices, tables, strict=True)
                ):
                    lens_k = picked_lens[k]
                    t.num_blocks_per_row[index] = lens_k
                    if t._appended:
                        for r in row_list:
                            t._appended.pop(r, None)
                    b_ids_g = [ids[g] for ids in block_ids]
                    num_ids = np.fromiter(
                        map(len, b_ids_g), dtype=lens_k.dtype, count=len(index)
                    )
                    for idx_i in np.flatnonzero(num_ids > lens_k).tolist():
                        t._write_blocks(
                            b_ids_g[idx_i][lens_k[idx_i] :], int(index[idx_i])
                        )
                    t.mark_dirty(r_min, r_max)
            else:
                for g, t in zip(family.group_indices, tables, strict=True):
                    saved, lens = parked.groups[g]
                    t.restore_rows(
                        index, saved[pick], lens[pick], [ids[g] for ids in block_ids]
                    )

    def set_entries(
        self,
        row_idx: int,
        cols: tuple[Sequence[int], ...],
        block_ids: tuple[Sequence[int], ...],
    ) -> None:
        if len(cols) != len(self.block_tables):
            raise ValueError(
                f"Expected {len(self.block_tables)} column groups, got {len(cols)}."
            )
        if len(block_ids) != len(self.block_tables):
            raise ValueError(
                f"Expected {len(self.block_tables)} block-id groups, got "
                f"{len(block_ids)}."
            )
        for i, block_table in enumerate(self.block_tables):
            if not block_table.is_inactive:
                block_table.set_entries(row_idx, cols[i], block_ids[i])

    def clear_row(self, row_idx: int) -> None:
        for _, block_table in self._standalone_active_pairs:
            block_table.clear_row(row_idx)
        for family, tables in self._stacked_commit_tables:
            family.clear_stacked_row(tables, row_idx)

    def move_row(self, src: int, tgt: int) -> None:
        for _, block_table in self._standalone_active_pairs:
            block_table.move_row(src, tgt)
        for family, tables in self._stacked_commit_tables:
            family.move_stacked_row(tables, src, tgt)

    def swap_row(self, src: int, tgt: int) -> None:
        for _, block_table in self._standalone_active_pairs:
            block_table.swap_row(src, tgt)
        for family, tables in self._stacked_commit_tables:
            family.swap_stacked_row(tables, src, tgt)

    def compute_slot_mapping(
        self,
        num_reqs: int,
        query_start_loc: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc_cpu: np.ndarray | None = None,
        positions_cpu: np.ndarray | None = None,
    ) -> None:
        if not self._active_slot_tables:
            return
        if self._slot_mapping_metadata is None:
            # Single active group or CPU fallback.
            for table in self._active_slot_tables:
                table.compute_slot_mapping(
                    num_reqs,
                    query_start_loc,
                    positions,
                    query_start_loc_cpu=query_start_loc_cpu,
                    positions_cpu=positions_cpu,
                )
            return
        diag_enabled = _lserve_hang_diag_enabled()
        num_active = len(self._active_slot_tables)
        if diag_enabled:
            logger.warning(
                "[LSERVE_HANG_DIAG] MultiGroupBlockTable compute_slot_mapping "
                "all groups begin num_groups=%d num_reqs=%d",
                num_active,
                num_reqs,
            )
        assert self._slot_mapping_metadata is not None
        _compute_slot_mapping_all_groups_kernel[(num_reqs + 1, num_active)](
            positions.shape[0],
            self._active_slot_tables[0].max_num_batched_tokens,
            query_start_loc,
            positions,
            self._slot_mapping_metadata.gpu,
            TOTAL_CP_WORLD_SIZE=self._slot_mapping_cp_world_size,
            TOTAL_CP_RANK=self._slot_mapping_cp_rank,
            CP_KV_CACHE_INTERLEAVE_SIZE=self._slot_mapping_cp_interleave_size,
            PAD_ID=PAD_SLOT_ID,
            BLOCK_SIZE=1024,
        )
        if diag_enabled:
            logger.warning(
                "[LSERVE_HANG_DIAG] MultiGroupBlockTable compute_slot_mapping "
                "all groups done num_groups=%d",
                num_active,
            )

    def _compute_stacked_slot_mapping(
        self,
        family: _StackedFamily,
        num_reqs: int,
        query_start_loc: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        """One grouped kernel launch for every block table in the family."""
        assert family.block_buffer is not None and family.slot_buffer is not None
        num_tokens = positions.shape[0]
        head = self.block_tables[family.group_indices[0]]
        num_groups = len(family.group_indices)
        if _lserve_hang_diag_enabled():
            logger.warning(
                "[LSERVE_HANG_DIAG] MultiGroupBlockTable compute_slot_mapping "
                "stacked family begin num_groups=%d num_reqs=%d num_tokens=%d",
                num_groups,
                num_reqs,
                num_tokens,
            )
        _compute_slot_mapping_grouped_kernel[(num_reqs + 1, num_groups)](
            num_tokens,
            head.max_num_batched_tokens,
            query_start_loc,
            positions,
            family.block_buffer.gpu,
            family.block_buffer.gpu.stride(0),
            family.block_buffer.gpu.stride(1),
            head.block_size,
            family.slot_buffer,
            family.slot_buffer.stride(0),
            TOTAL_CP_WORLD_SIZE=head.pcp_world_size * head.dcp_world_size,
            TOTAL_CP_RANK=head.pcp_rank * head.dcp_world_size + head.dcp_rank,
            CP_KV_CACHE_INTERLEAVE_SIZE=head.cp_kv_cache_interleave_size,
            PAD_ID=PAD_SLOT_ID,
            BLOCK_SIZE=1024,
        )
        if _lserve_hang_diag_enabled():
            logger.warning(
                "[LSERVE_HANG_DIAG] MultiGroupBlockTable compute_slot_mapping "
                "stacked family done num_groups=%d",
                num_groups,
            )

    def prewarm_compute_slot_mapping(self) -> None:
        """Preload the runtime kernel with one startup-only synchronization."""
        if not self._active_slot_tables:
            return
        # Dirty-row commits can be the first strided int32 copy after warmup.
        # Load its CUDA kernel before persistent peer-fetch kernels are live.
        for family in self.stacked_families:
            assert family.block_buffer is not None
            family.block_buffer.gpu[:, :1].copy_(
                family.block_buffer.cpu[:, :1], non_blocking=True
            )
            if family.block_buffer.gpu.shape[2] > 64:
                family.commit_rows(0, 1, active_cols=64)
                family._gpu_clean_cols_state[0] = 0
        for table in self._active_slot_tables:
            if table.incremental_commit:
                table.prewarm_cell_upload()
                break
        head = self._active_slot_tables[0]
        if len(self._active_slot_tables) == 1:
            head.prewarm_compute_slot_mapping()
            return
        query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=head.device)
        positions = torch.zeros(1, dtype=torch.int64, device=head.device)
        self.compute_slot_mapping(1, query_start_loc, positions)
        torch.cuda.current_stream(head.device).synchronize()

    def _prewarm_stacked_slot_mapping(self, family: _StackedFamily) -> None:
        """Preload the grouped slot-mapping kernel before service kernels run."""
        assert family.block_buffer is not None and family.slot_buffer is not None
        head = self.block_tables[family.group_indices[0]]
        device = head.device
        query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=device)
        positions = torch.zeros(1, dtype=torch.int64, device=device)
        num_groups = len(family.group_indices)
        _compute_slot_mapping_grouped_kernel[(2, num_groups)](
            1,
            1,
            query_start_loc,
            positions,
            family.block_buffer.gpu,
            family.block_buffer.gpu.stride(0),
            family.block_buffer.gpu.stride(1),
            head.block_size,
            family.slot_buffer,
            family.slot_buffer.stride(0),
            TOTAL_CP_WORLD_SIZE=head.pcp_world_size * head.dcp_world_size,
            TOTAL_CP_RANK=head.pcp_rank * head.dcp_world_size + head.dcp_rank,
            CP_KV_CACHE_INTERLEAVE_SIZE=head.cp_kv_cache_interleave_size,
            PAD_ID=PAD_SLOT_ID,
            BLOCK_SIZE=1024,
        )
        torch.cuda.current_stream(device).synchronize()

    def enable_pp_shadow(
        self, shadow_rows: int, eligible_groups: Collection[int]
    ) -> int:
        """Enable per-phase HBM shadows for eligible standalone tables."""
        eligible = set(eligible_groups)
        shadow_tables: list[BlockTable] = []
        non_shadow: list[BlockTable] = []
        for idx, table in enumerate(self.block_tables):
            if table.stack_family is not None or table.is_inactive:
                continue
            if idx in eligible:
                table.enable_shadow_gpu(shadow_rows)
                shadow_tables.append(table)
            else:
                non_shadow.append(table)
        self._shadow_standalone_tables = tuple(shadow_tables)
        self._non_shadow_standalone_tables = tuple(non_shadow)
        if not shadow_tables:
            self._shadow_d2d_desc = None
            return 0
        head = shadow_tables[0]
        desc = head._make_buffer(len(shadow_tables), 6, dtype=torch.int64)
        desc_np = desc.np
        for idx, table in enumerate(shadow_tables):
            assert table._shadow_gpu is not None
            desc_np[idx, 0] = table._shadow_gpu.data_ptr()
            desc_np[idx, 1] = table.block_table.gpu.data_ptr()
            desc_np[idx, 2] = table._shadow_gpu.stride(0)
            desc_np[idx, 3] = table.block_table.gpu.stride(0)
            desc_np[idx, 4] = 1
            desc_np[idx, 5] = min(64, table.max_num_blocks_per_req)
        self._shadow_d2d_desc = desc
        self._shadow_cells_cpu = None
        self._shadow_cells_gpu = None
        self._shadow_cells_fence = None
        # Prewarm Triton D2D and multi-table cell scatter kernels during startup.
        desc.copy_to_gpu()
        _copy_2d_tables_kernel[(len(shadow_tables), 1)](desc.gpu, BLOCK_SIZE=2048)
        assert head._shadow_gpu is not None
        self._upload_shadow_cells(
            np.array([head._shadow_gpu.data_ptr()], dtype=np.int64),
            np.array([0], dtype=np.int64),
            head.device,
            head.pin_memory,
        )
        torch.cuda.current_stream(head.device).synchronize()
        return len(shadow_tables)

    def enable_stacked_pp_shadow(self, shadow_rows: int) -> int:
        """Enable per-phase HBM shadows for all stacked families."""
        if not self._stacked_commit_tables:
            return 0
        count = 0
        dev: torch.device | None = None
        for family, tables in self._stacked_commit_tables:
            family.enable_shadow_gpu(shadow_rows, tables)
            assert family._shadow_gpu is not None and family.block_buffer is not None
            shadow = family._shadow_gpu
            dst = family.block_buffer.gpu
            dev = dst.device
            _copy_stacked_3d_kernel[(shadow.shape[0], 1)](
                shadow,
                dst,
                shadow.stride(0),
                shadow.stride(1),
                dst.stride(0),
                dst.stride(1),
                min(64, shadow.shape[2]),
                BLOCK_SIZE=2048,
            )
            count += len(tables)
        if dev is not None:
            torch.cuda.current_stream(dev).synchronize()
        return count

    def _upload_shadow_cells(
        self,
        byte_addrs: np.ndarray,
        values: np.ndarray,
        device: torch.device,
        pin_memory: bool,
    ) -> None:
        """Scatter int32 values across multiple shadow GPU tables in one launch."""
        num_cells = len(byte_addrs)
        if num_cells == 0:
            return
        need = 2 * num_cells
        if self._shadow_cells_cpu is None or self._shadow_cells_cpu.numel() < need:
            cap = max(512, 1 << (need - 1).bit_length())
            self._shadow_cells_cpu = torch.empty(
                cap, dtype=torch.int64, pin_memory=pin_memory
            )
            self._shadow_cells_gpu = torch.empty(cap, dtype=torch.int64, device=device)
            self._shadow_cells_fence = torch.cuda.Event()
        else:
            assert self._shadow_cells_fence is not None
            self._shadow_cells_fence.synchronize()
        assert self._shadow_cells_gpu is not None
        assert self._shadow_cells_fence is not None
        cpu_view = self._shadow_cells_cpu[:need]
        cpu_np = cpu_view.numpy()
        cpu_np[:num_cells] = byte_addrs
        cpu_np[num_cells:] = values
        gpu_view = self._shadow_cells_gpu[:need]
        gpu_view.copy_(cpu_view, non_blocking=True)
        _scatter_multi_table_cells_kernel[(triton.cdiv(num_cells, 1024),)](
            gpu_view,
            num_cells,
            num_cells,
            BLOCK_SIZE=1024,
        )
        cur_stream = torch.cuda.current_stream(device)
        if isinstance(cur_stream, torch.cuda.Stream):
            self._shadow_cells_fence.record(cur_stream)
        else:
            self._shadow_cells_fence.record(
                torch.cuda.ExternalStream(
                    torch._C._cuda_getCurrentRawStream(device.index),
                    device,
                )
            )

    def _commit_shadow_standalone_tables(self, num_reqs: int) -> None:
        shadow_tables = self._shadow_standalone_tables
        if not shadow_tables:
            return
        if num_reqs <= 0:
            for table in shadow_tables:
                table._mark_committed(0)
            return
        shadow_cap = shadow_tables[0]._shadow_gpu.shape[0]  # type: ignore[union-attr]
        if num_reqs > shadow_cap:
            for table in shadow_tables:
                table.commit_block_table(num_reqs)
                table._gpu_clean_cols_state[0] = table.max_num_blocks_per_req
                table._mark_shadow_dirty(0, shadow_cap)
            return
        desc = self._shadow_d2d_desc
        assert desc is not None
        desc_np = desc.np
        addr_chunks: list[np.ndarray] = []
        val_chunks: list[np.ndarray] = []
        for idx, table in enumerate(shadow_tables):
            shadow = table._shadow_gpu
            assert shadow is not None
            ds = table._shadow_dirty_start
            de = min(table._shadow_dirty_end, num_reqs)
            if ds < de:
                shadow[ds:de].copy_(table.block_table.cpu[ds:de], non_blocking=True)
            rows, cols = table._pop_shadow_appended_cells(num_reqs, ds, de)
            if len(rows):
                base_ptr = shadow.data_ptr()
                stride0 = shadow.stride(0)
                addr_chunks.append(base_ptr + (rows * stride0 + cols) * 4)
                val_chunks.append(table.block_table.np[rows, cols].astype(np.int64))
            table._mark_shadow_committed(num_reqs)
            table._mark_committed(num_reqs)

            max_cols = table.max_num_blocks_per_req
            if max_cols <= 64:
                copy_cols = max_cols
                table._gpu_clean_cols_state[0] = max_cols
            else:
                active = int(table.num_blocks_per_row[:num_reqs].max(initial=0))
                clamped = min(max_cols, max(64, cdiv(max(1, active), 64) * 64))
                copy_cols = max(clamped, table._gpu_clean_cols_state[0])
                table._gpu_clean_cols_state[0] = clamped
            desc_np[idx, 4] = num_reqs
            desc_np[idx, 5] = copy_cols

        if addr_chunks:
            head = shadow_tables[0]
            self._upload_shadow_cells(
                np.concatenate(addr_chunks),
                np.concatenate(val_chunks),
                head.device,
                head.pin_memory,
            )
        desc.copy_to_gpu()
        _copy_2d_tables_kernel[(len(shadow_tables), num_reqs)](
            desc.gpu, BLOCK_SIZE=2048
        )

    def _commit_shadow_stacked_family(
        self,
        family: _StackedFamily,
        tables: tuple[BlockTable, ...],
        num_reqs: int,
    ) -> None:
        assert family.block_buffer is not None and family._shadow_gpu is not None
        shadow = family._shadow_gpu
        dst = family.block_buffer.gpu
        if num_reqs <= 0:
            for table in tables:
                table._mark_committed(0)
            return
        shadow_cap = shadow.shape[1]
        max_cols = dst.shape[2]
        if num_reqs > shadow_cap:
            active_cols = (
                max(
                    int(table.num_blocks_per_row[:num_reqs].max(initial=0))
                    for table in tables
                )
                if max_cols > 64
                else None
            )
            family.commit_rows(0, num_reqs, active_cols=active_cols)
            for table in tables:
                table._mark_committed(num_reqs)
                table._mark_shadow_dirty(0, shadow_cap)
            return

        s_start, s_end = num_reqs, 0
        for table in tables:
            s_start = min(s_start, table._shadow_dirty_start)
            s_end = max(s_end, min(table._shadow_dirty_end, num_reqs))

        active = max(
            int(table.num_blocks_per_row[:num_reqs].max(initial=0)) for table in tables
        )
        if s_start < s_end:
            family.commit_rows_to_shadow(
                s_start, s_end, active_cols=active if max_cols > 64 else None
            )

        offsets: list[np.ndarray] = []
        values: list[np.ndarray] = []
        for table in tables:
            rows, cols = table._pop_shadow_appended_cells(num_reqs, s_start, s_end)
            if len(rows):
                assert table.stack_group_idx is not None
                offsets.append(
                    table.stack_group_idx * shadow.stride(0)
                    + rows * shadow.stride(1)
                    + cols * shadow.stride(2)
                )
                values.append(table.block_table.np[rows, cols])
            table._mark_shadow_committed(num_reqs)
            table._mark_committed(num_reqs)
        if offsets:
            _upload_cells(
                shadow,
                np.concatenate(offsets),
                np.concatenate(values),
                tables[0].pin_memory,
            )

        if max_cols <= 64:
            copy_cols = max_cols
            family._gpu_clean_cols_state[0] = max_cols
        else:
            clamped = min(max_cols, max(64, cdiv(max(1, active), 64) * 64))
            copy_cols = max(clamped, family._gpu_clean_cols_state[0])
            family._gpu_clean_cols_state[0] = clamped
            family._shadow_clean_cols = max(family._shadow_clean_cols, clamped)

        _copy_stacked_3d_kernel[(shadow.shape[0], num_reqs)](
            shadow,
            dst,
            shadow.stride(0),
            shadow.stride(1),
            dst.stride(0),
            dst.stride(1),
            copy_cols,
            BLOCK_SIZE=2048,
        )

    def commit_block_table(self, num_reqs: int) -> None:
        for family, tables in self._stacked_commit_tables:
            if family._shadow_gpu is not None:
                self._commit_shadow_stacked_family(family, tables, num_reqs)
                continue
            start, end = num_reqs, 0
            for table in tables:
                if not table.incremental_commit:
                    # One unaudited member keeps the entire family full-copy.
                    start, end = 0, num_reqs
                    break
                start = min(start, table._dirty_start)
                end = max(end, min(table._dirty_end, num_reqs))
            assert family.block_buffer is not None
            gpu = family.block_buffer.gpu
            if start < end:
                # Keep a single family copy, trimmed to active columns when wide.
                active_cols = (
                    max(
                        int(table.num_blocks_per_row[:end].max(initial=0))
                        for table in tables
                    )
                    if gpu.shape[2] > 64
                    else None
                )
                family.commit_rows(start, end, active_cols=active_cols)
            offsets: list[np.ndarray] = []
            values: list[np.ndarray] = []
            for table in tables:
                rows, cols = table._pop_appended_cells(num_reqs, start, end)
                if len(rows):
                    assert table.stack_group_idx is not None
                    offsets.append(
                        table.stack_group_idx * gpu.stride(0)
                        + rows * gpu.stride(1)
                        + cols * gpu.stride(2)
                    )
                    values.append(table.block_table.np[rows, cols])
                table._mark_committed(num_reqs)
            if offsets:
                _upload_cells(
                    gpu,
                    np.concatenate(offsets),
                    np.concatenate(values),
                    tables[0].pin_memory,
                )
        if self._shadow_standalone_tables:
            self._commit_shadow_standalone_tables(num_reqs)
        for table in self._non_shadow_standalone_tables:
            table.commit_block_table(num_reqs)

    def commit_copies_rows(self, group_indices: set[int] | None, num_reqs: int) -> bool:
        """Whether ``commit_block_table(num_reqs)`` copies rows of these groups.

        ``None`` means every group. A stacked family copies all members' rows
        together, so any dirty member counts for the whole family. Appended
        cells do not count: they never alias a cell a native writeback patches.
        """

        def copies(table: BlockTable) -> bool:
            if not table.incremental_commit:
                return num_reqs > 0
            return table._dirty_start < min(table._dirty_end, num_reqs)

        for family, tables in self._stacked_commit_tables:
            if group_indices is not None and group_indices.isdisjoint(
                family.group_indices
            ):
                continue
            if any(copies(table) for table in tables):
                return True
        return any(
            copies(table)
            for group_idx, table in enumerate(self.block_tables)
            if table.stack_family is None
            and not table.is_inactive
            and (group_indices is None or group_idx in group_indices)
        )

    def stacked_family_for(self, group_idx: int) -> _StackedFamily | None:
        """The stacked family owning ``group_idx``, if any."""
        for family in self.stacked_families:
            if group_idx in family.group_indices:
                return family
        return None

    def clear(self) -> None:
        for family in self.stacked_families:
            if family._shadow_gpu is not None:
                family._shadow_gpu.fill_(0)
                family._shadow_clean_cols = 0
        for block_table in self.block_tables:
            block_table.clear()

    def __getitem__(self, idx: int) -> "BlockTable":
        """Returns the BlockTable for the i-th KV cache group."""
        return self.block_tables[idx]


@triton.jit(do_not_specialize=["num_cells"])
def _scatter_cells_kernel(
    table_ptr,  # int32 (flat)
    cells_ptr,  # [2, num_cells], int64: flat offsets, then values
    num_cells,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_cells
    dst = tl.load(cells_ptr + offsets, mask=mask, other=0)
    values = tl.load(cells_ptr + num_cells + offsets, mask=mask, other=0)
    tl.store(table_ptr + dst, values.to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["row_stride", "num_cells"])
def _scatter_multi_table_cells_kernel(
    cells_ptr,  # [2, cap], int64: int32 element byte addresses, then values
    row_stride,
    num_cells,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_cells
    ptrs = tl.load(cells_ptr + offsets, mask=mask, other=0).to(
        tl.pointer_type(tl.int32)
    )
    values = tl.load(cells_ptr + row_stride + offsets, mask=mask, other=0)
    tl.store(ptrs, values.to(tl.int32), mask=mask)


@triton.jit
def _copy_2d_tables_kernel(
    desc_ptr,  # [num_tables, 6] int64: src, dst, src_stride, dst_stride, rows, cols
    BLOCK_SIZE: tl.constexpr,
):
    tid = tl.program_id(0)
    row = tl.program_id(1)
    base = desc_ptr + tid * 6
    num_rows = tl.load(base + 4)
    if row >= num_rows:
        return
    src_ptr = tl.load(base + 0).to(tl.pointer_type(tl.int32))
    dst_ptr = tl.load(base + 1).to(tl.pointer_type(tl.int32))
    src_stride = tl.load(base + 2)
    dst_stride = tl.load(base + 3)
    num_cols = tl.load(base + 5)
    src_row = src_ptr + row * src_stride
    dst_row = dst_ptr + row * dst_stride
    for start in range(0, num_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < num_cols
        vals = tl.load(src_row + offs, mask=mask)
        tl.store(dst_row + offs, vals, mask=mask)


@triton.jit(do_not_specialize=["num_cols"])
def _copy_stacked_3d_kernel(
    src_ptr,  # [num_groups, shadow_rows, max_cols], int32
    dst_ptr,  # [num_groups, max_reqs, max_cols], int32
    src_stride0,
    src_stride1,
    dst_stride0,
    dst_stride1,
    num_cols,
    BLOCK_SIZE: tl.constexpr,
):
    gid = tl.program_id(0)
    row = tl.program_id(1)
    src_row = src_ptr + gid * src_stride0 + row * src_stride1
    dst_row = dst_ptr + gid * dst_stride0 + row * dst_stride1
    for start in range(0, num_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < num_cols
        vals = tl.load(src_row + offs, mask=mask)
        tl.store(dst_row + offs, vals, mask=mask)


@triton.jit(do_not_specialize=["num_tokens", "max_num_tokens"])
def _compute_slot_mapping_kernel(
    num_tokens,
    max_num_tokens,
    query_start_loc_ptr,  # [num_reqs + 1], int32
    positions_ptr,  # [num_tokens], int64
    block_table_ptr,  # [max_num_reqs, max_num_blocks_per_req], int32 (flat)
    block_table_stride,  # max_num_blocks_per_req
    block_size,
    slot_mapping_ptr,  # [max_num_tokens], int64
    TOTAL_CP_WORLD_SIZE: tl.constexpr,
    TOTAL_CP_RANK: tl.constexpr,
    CP_KV_CACHE_INTERLEAVE_SIZE: tl.constexpr,
    PAD_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)

    if req_idx == tl.num_programs(0) - 1:
        # Pad remaining slots for CUDA graph compatibility.
        for i in range(num_tokens, max_num_tokens, BLOCK_SIZE):
            offsets = i + tl.arange(0, BLOCK_SIZE)
            tl.store(
                slot_mapping_ptr + offsets,
                PAD_ID,
                mask=offsets < max_num_tokens,
            )
        return

    start_idx = tl.load(query_start_loc_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(query_start_loc_ptr + req_idx + 1).to(tl.int64)

    virtual_block_size = block_size * TOTAL_CP_WORLD_SIZE
    row_offset = req_idx * block_table_stride
    for i in range(start_idx, end_idx, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = offsets < end_idx
        pos = tl.load(positions_ptr + offsets, mask=mask, other=0)
        block_indices = pos // virtual_block_size
        block_numbers = tl.load(block_table_ptr + row_offset + block_indices).to(
            tl.int64
        )

        virtual_block_offsets = pos - block_indices * virtual_block_size
        is_local = (
            virtual_block_offsets // CP_KV_CACHE_INTERLEAVE_SIZE
        ) % TOTAL_CP_WORLD_SIZE == TOTAL_CP_RANK
        local_block_offsets = (
            virtual_block_offsets // (TOTAL_CP_WORLD_SIZE * CP_KV_CACHE_INTERLEAVE_SIZE)
        ) * CP_KV_CACHE_INTERLEAVE_SIZE + (
            virtual_block_offsets % CP_KV_CACHE_INTERLEAVE_SIZE
        )

        slot_ids = block_numbers * block_size + local_block_offsets
        slot_ids = tl.where(is_local, slot_ids, PAD_ID)
        tl.store(slot_mapping_ptr + offsets, slot_ids, mask=mask)


@triton.jit(do_not_specialize=["num_tokens", "max_num_tokens"])
def _compute_slot_mapping_grouped_kernel(
    num_tokens,
    max_num_tokens,
    query_start_loc_ptr,  # [num_reqs + 1], int32
    positions_ptr,  # [num_tokens], int64
    block_table_ptr,  # [num_groups, max_num_reqs, max_num_blocks_per_req], int32
    block_table_group_stride,  # max_num_reqs * max_num_blocks_per_req
    block_table_stride,  # max_num_blocks_per_req
    block_size,
    slot_mapping_ptr,  # [num_groups, max_num_tokens], int64
    slot_mapping_group_stride,  # max_num_tokens
    TOTAL_CP_WORLD_SIZE: tl.constexpr,
    TOTAL_CP_RANK: tl.constexpr,
    CP_KV_CACHE_INTERLEAVE_SIZE: tl.constexpr,
    PAD_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Same slot-mapping computation as _compute_slot_mapping_kernel, with a
    # group dimension so one launch covers every per-layer block table that
    # backs a stacked family (Unified KV C4A per-layer groups).
    req_idx = tl.program_id(0)
    group_idx = tl.program_id(1)
    group_block_table_ptr = block_table_ptr + group_idx * block_table_group_stride
    group_slot_mapping_ptr = slot_mapping_ptr + group_idx * slot_mapping_group_stride

    if req_idx == tl.num_programs(0) - 1:
        # Pad remaining slots for CUDA graph compatibility.
        for i in range(num_tokens, max_num_tokens, BLOCK_SIZE):
            offsets = i + tl.arange(0, BLOCK_SIZE)
            tl.store(
                group_slot_mapping_ptr + offsets,
                PAD_ID,
                mask=offsets < max_num_tokens,
            )
        return

    start_idx = tl.load(query_start_loc_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(query_start_loc_ptr + req_idx + 1).to(tl.int64)

    virtual_block_size = block_size * TOTAL_CP_WORLD_SIZE
    row_offset = req_idx * block_table_stride
    for i in range(start_idx, end_idx, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = offsets < end_idx
        pos = tl.load(positions_ptr + offsets, mask=mask, other=0)
        block_indices = pos // virtual_block_size
        block_numbers = tl.load(group_block_table_ptr + row_offset + block_indices).to(
            tl.int64
        )

        virtual_block_offsets = pos - block_indices * virtual_block_size
        is_local = (
            virtual_block_offsets // CP_KV_CACHE_INTERLEAVE_SIZE
        ) % TOTAL_CP_WORLD_SIZE == TOTAL_CP_RANK
        local_block_offsets = (
            virtual_block_offsets // (TOTAL_CP_WORLD_SIZE * CP_KV_CACHE_INTERLEAVE_SIZE)
        ) * CP_KV_CACHE_INTERLEAVE_SIZE + (
            virtual_block_offsets % CP_KV_CACHE_INTERLEAVE_SIZE
        )

        slot_ids = block_numbers * block_size + local_block_offsets
        slot_ids = tl.where(is_local, slot_ids, PAD_ID)
        tl.store(group_slot_mapping_ptr + offsets, slot_ids, mask=mask)


@triton.jit(do_not_specialize=["num_tokens", "max_num_tokens"])
def _compute_slot_mapping_all_groups_kernel(
    num_tokens,
    max_num_tokens,
    query_start_loc_ptr,  # [num_reqs + 1], int32
    positions_ptr,  # [num_tokens], int64
    metadata_ptr,  # [num_groups, 4], uint64
    TOTAL_CP_WORLD_SIZE: tl.constexpr,
    TOTAL_CP_RANK: tl.constexpr,
    CP_KV_CACHE_INTERLEAVE_SIZE: tl.constexpr,
    PAD_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    metadata_ptr += tl.program_id(1) * 4
    slot_mapping_ptr = tl.load(metadata_ptr + 1).to(tl.pointer_type(tl.int64))

    if req_idx == tl.num_programs(0) - 1:
        for i in range(num_tokens, max_num_tokens, BLOCK_SIZE):
            offsets = i + tl.arange(0, BLOCK_SIZE)
            tl.store(
                slot_mapping_ptr + offsets,
                PAD_ID,
                mask=offsets < max_num_tokens,
            )
        return

    block_table_ptr = tl.load(metadata_ptr).to(tl.pointer_type(tl.int32))
    block_table_stride = tl.load(metadata_ptr + 2).to(tl.int64)
    block_size = tl.load(metadata_ptr + 3).to(tl.int64)
    start_idx = tl.load(query_start_loc_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(query_start_loc_ptr + req_idx + 1).to(tl.int64)
    virtual_block_size = block_size * TOTAL_CP_WORLD_SIZE
    row_offset = req_idx * block_table_stride
    for i in range(start_idx, end_idx, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = offsets < end_idx
        pos = tl.load(positions_ptr + offsets, mask=mask, other=0)
        block_indices = pos // virtual_block_size
        block_numbers = tl.load(
            block_table_ptr + row_offset + block_indices, mask=mask, other=0
        ).to(tl.int64)
        virtual_block_offsets = pos - block_indices * virtual_block_size
        is_local = (
            virtual_block_offsets // CP_KV_CACHE_INTERLEAVE_SIZE
        ) % TOTAL_CP_WORLD_SIZE == TOTAL_CP_RANK
        local_block_offsets = (
            virtual_block_offsets // (TOTAL_CP_WORLD_SIZE * CP_KV_CACHE_INTERLEAVE_SIZE)
        ) * CP_KV_CACHE_INTERLEAVE_SIZE + (
            virtual_block_offsets % CP_KV_CACHE_INTERLEAVE_SIZE
        )
        slot_ids = block_numbers * block_size + local_block_offsets
        slot_ids = tl.where(is_local, slot_ids, PAD_ID)
        tl.store(slot_mapping_ptr + offsets, slot_ids, mask=mask)


@triton.jit
def _zero_rows_kernel(descriptors_ptr, BLOCK_SIZE: tl.constexpr):
    descriptor = descriptors_ptr + tl.program_id(0) * 4
    row = tl.program_id(1)
    if row >= tl.load(descriptor + 2).to(tl.int64):
        return
    table_ptr = tl.load(descriptor).to(tl.pointer_type(tl.int32))
    row_ptr = table_ptr + row * tl.load(descriptor + 1).to(tl.int64)
    num_cols = tl.load(descriptor + 3).to(tl.int64)
    for start in range(0, num_cols, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        tl.store(row_ptr + offsets, 0, mask=offsets < num_cols)


def batched_row_zeroer(views: Sequence[torch.Tensor]):
    """A callable zeroing every view in one launch.

    Each view is a 2D range of int32 table rows, or a 3D stack of such ranges,
    with contiguous rows. The descriptors capture the views' addresses once;
    the callable keeps the views alive. Other views zero one by one.
    """
    views = list(views)
    rows = []
    for view in views:
        if (
            not view.is_cuda
            or view.dtype != torch.int32
            or view.dim() not in (2, 3)
            or view.stride(-1) != 1
        ):
            return lambda: [view.zero_() for view in views]
        for plane in view.unsqueeze(0) if view.dim() == 2 else view:
            if plane.numel():
                rows.append(
                    (plane.data_ptr(), plane.stride(0), plane.shape[0], plane.shape[1])
                )
    if not rows:
        return lambda: None
    descriptors = torch.tensor(rows, dtype=torch.uint64).to(views[0].device)
    grid = (len(rows), max(num_rows for _, _, num_rows, _ in rows))

    def zero(views=views) -> None:
        _zero_rows_kernel[grid](descriptors, BLOCK_SIZE=1024)

    return zero
