# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LServe TMA Fetch — Python wrapper for GPU-native remote KV page fetch.

This module provides the :class:`TmaFetchWorker` class which manages the
prefill-side persistent TMA gather kernel and exposes the decode-side API for
detecting miss pages, signaling prefill, and building pointer tables.

Feature flag: ``LSERVE_UNIFIED_KV_FETCH_MODE=tma``

Usage::

    worker = TmaFetchWorker(
        kv_cache_pool=prefill_kv_pool,
        block_table=prefill_block_table,
        decode_device=1,
        decode_staging=staging_buf,
    )
    # ... inside decode attention forward ...
    worker.detect_misses(block_tables, selected_pages, context_lens, ...)
    worker.fire_and_wait(request_tag=tag)
    ptr_table = worker.build_pointer_table(block_tables, retrieval_layout)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Extension loading
# ---------------------------------------------------------------------------

_extension = None


def _validate_extension_abi(ext) -> None:
    """Fail fast when an installed extension was built from an old ABI."""
    required_symbols = (
        "get_request_buffer_bytes",
        "pk_install_request_slot",
        "lru_abi_version",
        "lru_get_block_rows_for_layer_cpu",
        "lru_plan_installs_from_compact_cpu",
        "lru_plan_installs_from_compact_gpu_inputs",
        "lru_commit_installs_cpu",
        "lru_clear_cpu",
        "launch_build_remote_page_table_with_lru_inputs",
        # Split fire/wait entry points for overlapped fetch. Without them a
        # caller would hit AttributeError deep inside a decode layer instead of
        # a clear error at load time.
        "launch_fire",
        "launch_wait",
        "copy_fetch_status_async",
        "fetch_status_bytes",
    )
    missing = [name for name in required_symbols if not hasattr(ext, name)]
    if missing:
        raise RuntimeError(
            "lserve_tma_fetch CUDA extension ABI is outdated; missing "
            f"{missing}. Rebuild and reinstall it with: "
            "cd csrc/lserve_tma_fetch && python setup.py install"
        )
    request_buffer_bytes = int(ext.get_request_buffer_bytes())
    # Header + offsets + page ids + req ids + row_to_slot + row_to_slot_epoch.
    min_request_buffer_bytes = (4 + 257 + 4096 + 4096 + 256 + 256) * 4
    if request_buffer_bytes < min_request_buffer_bytes:
        raise RuntimeError(
            "lserve_tma_fetch CUDA extension ABI is outdated: "
            f"request buffer is {request_buffer_bytes} bytes, expected at "
            f"least {min_request_buffer_bytes}. Rebuild and reinstall it with: "
            "cd csrc/lserve_tma_fetch && python setup.py install"
        )
    # The overlapped driver decodes four int32 fields out of this record.
    status_bytes = int(ext.fetch_status_bytes())
    if status_bytes < 16:
        raise RuntimeError(
            "lserve_tma_fetch CUDA extension ABI is outdated: FetchStatus is "
            f"{status_bytes} bytes, expected at least 16. Rebuild and "
            "reinstall it with: cd csrc/lserve_tma_fetch && "
            "python setup.py install"
        )


def _load_extension():
    """Load the pre-built lserve_tma_fetch CUDA extension.

    The extension MUST be pre-compiled and installed. Run:
        cd csrc/lserve_tma_fetch && python setup.py install
    """
    global _extension
    if _extension is not None:
        return _extension

    try:
        from vllm._lserve_tma_fetch_C import lserve_tma_fetch as ext

        _validate_extension_abi(ext)
        _extension = ext
        return ext
    except ImportError:
        pass

    try:
        import vllm._lserve_tma_fetch_C as ext  # type: ignore[import]

        _validate_extension_abi(ext)
        _extension = ext
        return ext
    except ImportError:
        pass

    try:
        import lserve_tma_fetch as ext  # type: ignore[import]

        _validate_extension_abi(ext)
        _extension = ext
        return ext
    except ImportError:
        pass

    raise RuntimeError(
        "lserve_tma_fetch CUDA extension not found. "
        "It must be pre-compiled and installed before running with "
        "LSERVE_UNIFIED_KV_FETCH_MODE=tma. "
        "Build with: cd csrc/lserve_tma_fetch && python setup.py install"
    )


# ---------------------------------------------------------------------------
# Constants (must match CUDA side)
# ---------------------------------------------------------------------------

MAX_TOTAL_MISS_PAGES = 4096
PERSISTENT_NUM_SMS = 4
PERSISTENT_BLOCK_THREADS = 128
DEFAULT_TIMEOUT_ITERS = 100000
LRU_ABI_VERSION = 1

# Error codes from FetchStatus
ERROR_OK = 0
ERROR_TIMEOUT = 1
ERROR_OVERFLOW = 2


def _require_lru_extension():
    """Return extension only when the full C++ LRU manager ABI is present."""
    ext = _load_extension()
    version_fn = getattr(ext, "lru_abi_version", None)
    if version_fn is None:
        raise RuntimeError(
            "lserve_tma_fetch CUDA extension ABI is outdated; missing C++ "
            "LRU manager. Rebuild and reinstall it with: "
            "cd csrc/lserve_tma_fetch && python setup.py install"
        )
    version = int(version_fn())
    if version < LRU_ABI_VERSION:
        raise RuntimeError(
            "lserve_tma_fetch CUDA extension C++ LRU ABI is outdated: "
            f"version={version}, expected>={LRU_ABI_VERSION}. Rebuild with: "
            "cd csrc/lserve_tma_fetch && python setup.py install"
        )
    required_symbols = (
        "lru_get_block_rows_for_layer_cpu",
        "lru_plan_installs_from_compact_cpu",
        "lru_commit_installs_cpu",
        "lru_clear_cpu",
        "launch_build_remote_page_table_with_lru_inputs",
    )
    missing = [name for name in required_symbols if not hasattr(ext, name)]
    if missing:
        raise RuntimeError(
            "lserve_tma_fetch CUDA extension C++ LRU ABI is incomplete; "
            f"missing {missing}. Rebuild with: "
            "cd csrc/lserve_tma_fetch && python setup.py install"
        )
    return ext


def lru_get_block_rows_for_layer_cpu(
    *,
    request_ids: list[str],
    layer_name: str,
    group_idx: int,
    base_rows: torch.Tensor,
    row_lengths: torch.Tensor,
    prompt_lens: torch.Tensor,
    access_steps: torch.Tensor,
    tokens_per_block: int,
    local_page_budget: int,
) -> dict[str, object]:
    """Batched C++ LRU row overlay for one layer/group."""
    ext = _require_lru_extension()
    return dict(
        ext.lru_get_block_rows_for_layer_cpu(
            request_ids,
            layer_name,
            int(group_idx),
            base_rows.contiguous().to("cpu", dtype=torch.int64),
            row_lengths.contiguous().to("cpu", dtype=torch.int64),
            prompt_lens.contiguous().to("cpu", dtype=torch.int64),
            access_steps.contiguous().to("cpu", dtype=torch.int64),
            int(tokens_per_block),
            int(local_page_budget),
        )
    )


def lru_plan_installs_from_compact_cpu(
    *,
    request_ids: list[str],
    layer_name: str,
    group_idx: int,
    row_request_indices: torch.Tensor,
    context_lens: torch.Tensor,
    remote_page_ids: torch.Tensor,
    remote_page_table: torch.Tensor,
    remote_page_counts: torch.Tensor,
    local_page_ids: torch.Tensor,
    local_page_counts: torch.Tensor,
    fallback_access_step: int,
    include_details: bool,
) -> dict[str, torch.Tensor]:
    """Plan request-granular LRU installs from compact PK/TMA GPU inputs.

    The extension packs the small GPU tensors and performs a single D2H copy
    internally to avoid many tiny `.to("cpu")` copy launches in Python.
    """
    ext = _require_lru_extension()
    return dict(
        ext.lru_plan_installs_from_compact_gpu_inputs(
            request_ids,
            layer_name,
            int(group_idx),
            row_request_indices.contiguous().to("cpu", dtype=torch.int64),
            context_lens.contiguous(),
            remote_page_ids.contiguous(),
            remote_page_table.contiguous(),
            remote_page_counts.contiguous(),
            local_page_ids.contiguous(),
            local_page_counts.contiguous(),
            int(fallback_access_step),
            bool(include_details),
        )
    )


def lru_commit_installs_cpu(
    *,
    request_ids: list[str],
    layer_name: str,
    group_idx: int,
    plan: dict[str, torch.Tensor],
    request_success_mask: torch.Tensor,
) -> None:
    """Commit only successful request slices from a C++ LRU install plan."""
    ext = _require_lru_extension()
    ext.lru_commit_installs_cpu(
        request_ids,
        layer_name,
        int(group_idx),
        plan["request_indices"].contiguous().to("cpu", dtype=torch.int64),
        plan["request_offsets"].contiguous().to("cpu", dtype=torch.int64),
        plan["logical_page_ids"].contiguous().to("cpu", dtype=torch.int64),
        plan["target_block_ids"].contiguous().to("cpu", dtype=torch.int64),
        plan["victim_page_ids"].contiguous().to("cpu", dtype=torch.int64),
        plan["access_steps"].contiguous().to("cpu", dtype=torch.int64),
        request_success_mask.contiguous().to("cpu", dtype=torch.int64),
    )


def lru_clear_cpu(request_id: str | None = None) -> None:
    """Clear C++ decode-side LRU state for one request or all requests."""
    ext = _require_lru_extension()
    ext.lru_clear_cpu(request_id)


# ---------------------------------------------------------------------------
# TmaFetchWorker
# ---------------------------------------------------------------------------


class TmaFetchWorker:
    """Manages the prefill-side persistent TMA gather kernel and decode-side
    launch wrappers.

    Parameters
    ----------
    kv_cache_pool : torch.Tensor
        Prefill's full KV cache pool, shape ``[total_blocks, page_elems]``,
        dtype ``bfloat16``, on the prefill GPU.
    block_table : torch.Tensor
        Prefill's existing block table, shape ``[max_reqs, max_pages]``,
        dtype ``int32``, on the prefill GPU.  The scheduler continues to
        own and update this tensor in-place.
    decode_device : int
        CUDA device index of the decode GPU.
    decode_staging : torch.Tensor
        Pre-allocated staging buffer on decode GPU, shape
        ``[MAX_MISS_PAGES, page_elems]``, dtype ``bfloat16``.
    num_sms : int
        Number of SMs to reserve for the persistent kernel (default 4).
    block_threads : int
        Threads per block for the persistent kernel (default 128).
    """

    def __init__(
        self,
        *,
        kv_cache_pool: torch.Tensor,
        block_table: torch.Tensor,
        decode_device: int,
        decode_staging: torch.Tensor,
        num_sms: int = PERSISTENT_NUM_SMS,
        block_threads: int = PERSISTENT_BLOCK_THREADS,
    ) -> None:
        self._ext = _load_extension()
        self._ext.init_prefill_worker(
            kv_cache_pool,
            block_table,
            decode_device,
            decode_staging,
            num_sms,
            block_threads,
        )

        # Cache signal addresses for kernel launches
        (
            self._request_signal_ptr,
            self._completion_signal_ptr,
            self._request_buf_ptr,
            self._staging_ptr,
            self._total_miss_count_ptr,
            self._status_ptr,
        ) = self._ext.get_signal_addresses()

        self._staging_buffer = decode_staging
        self._page_elems = int(kv_cache_pool.shape[1])
        self._request_tag = 0
        self._decode_device = decode_device
        self._shutdown = False

        logger.info(
            "TmaFetchWorker initialized: prefill_device=%d, decode_device=%d, "
            "page_elems=%d, num_sms=%d, staging_pages=%d",
            kv_cache_pool.device.index,
            decode_device,
            self._page_elems,
            num_sms,
            MAX_TOTAL_MISS_PAGES,
        )

    @property
    def staging_buffer(self) -> torch.Tensor:
        """The decode-side staging buffer tensor (kept alive for pointer table)."""
        return self._staging_buffer

    def next_tag(self) -> int:
        """Generate a monotonically increasing request tag."""
        self._request_tag += 1
        return self._request_tag

    def detect_misses(
        self,
        *,
        block_tables: torch.Tensor,
        selected_pages: torch.Tensor,
        context_lens: torch.Tensor,
        row_to_request: torch.Tensor | None = None,
        request_tag: int,
        layer_idx: int,
        tokens_per_block: int = 64,
    ) -> None:
        """Launch the detect_misses_kernel on the current CUDA stream.

        Scans ``block_tables`` for entries equal to REMOTE_BLOCK_ID (-1) among
        the pages indicated by ``selected_pages``, and writes the miss list
        directly into the peer request buffer.

        Parameters
        ----------
        block_tables : Tensor[int32]
            Shape ``[num_rows, max_table_len]``.
        selected_pages : Tensor[int32]
            Shape ``[num_rows, budget]`` — page indices selected by the sparse
            attention selector.
        context_lens : Tensor[int32]
            Shape ``[num_rows]`` — per-row context lengths.
        row_to_request : Tensor[int32] | None
            Shape ``[num_rows]`` — maps each row to its request index.
            If None, assumes identity mapping (row_i -> request_i).
        request_tag : int
            Unique tag for this fetch round.
        layer_idx : int
            Layer position index.
        tokens_per_block : int
            Tokens per KV page (default 64).
        """
        num_rows = block_tables.shape[0]

        if row_to_request is None:
            row_to_request = torch.arange(
                num_rows, dtype=torch.int32, device=block_tables.device
            )

        self._ext.launch_detect_misses(
            block_tables.contiguous(),
            selected_pages.contiguous(),
            context_lens.contiguous(),
            row_to_request.contiguous(),
            tokens_per_block,
            request_tag,
            layer_idx,
        )

    def fire_and_wait(
        self,
        *,
        request_tag: int,
        timeout_iters: int = DEFAULT_TIMEOUT_ITERS,
    ) -> None:
        """Launch fire_and_wait_kernel: signal prefill + poll completion.

        This kernel blocks the decode stream until prefill completes the fetch
        or a timeout occurs.  On timeout, raises RuntimeError so the caller
        can fall back to the host path.

        Parameters
        ----------
        request_tag : int
            Must match the tag passed to ``detect_misses``.
        timeout_iters : int
            Maximum poll iterations (each ~100ns). Default ~10ms.
        """
        self._ext.launch_fire_and_wait(request_tag, timeout_iters)

    def check_status(self) -> None:
        """Synchronize and check the last fetch status.  Raises on error."""
        torch.cuda.current_stream(self._decode_device).synchronize()
        error_code, last_tag = self._ext.get_fetch_status()
        if error_code == ERROR_TIMEOUT:
            raise RuntimeError(
                f"LServe TMA fetch timed out (last_tag={last_tag}). "
                "Falling back to host path."
            )
        elif error_code == ERROR_OVERFLOW:
            raise RuntimeError(
                f"LServe TMA fetch overflow: miss pages > {MAX_TOTAL_MISS_PAGES}. "
                "Falling back to host path."
            )

    def get_fire_and_wait_timing(
        self,
        *,
        synchronize: bool = True,
    ) -> dict[str, int | float]:
        """Return the last fire-and-wait timing counters.

        Values with ``_cycles`` suffix are raw device-clock cycles; values with
        ``_us`` suffix are approximate microseconds converted with the device
        clock rate.
        """
        if synchronize:
            torch.cuda.current_stream(self._decode_device).synchronize()
        return dict(self._ext.get_fire_and_wait_timing())

    def get_prefill_gather_timing(self) -> dict[str, int | float]:
        """Return the last prefill persistent-gather timing counters."""
        return dict(self._ext.get_prefill_gather_timing())

    def build_pointer_table(
        self,
        *,
        block_tables: torch.Tensor,
        miss_index_table: torch.Tensor,
        retrieval_layout: tuple[int, int, int, int],
    ) -> torch.Tensor:
        """Build K/V pointer table for attention, matching host path format.

        Output shape: ``[num_rows, 2, max_pages]`` int64, where:
          - ``[row, 0, page]`` = K raw pointer
          - ``[row, 1, page]`` = V raw pointer

        For local pages: ptr = base + block_id * stride.
        For fetched remote pages: ptr = staging_base + miss_index * page_stride.

        Parameters
        ----------
        block_tables : Tensor[int32]
            Shape ``[num_rows, max_pages]``.  Contains block IDs for local
            pages and REMOTE_BLOCK_ID (-1) for remote pages.
        miss_index_table : Tensor[int32]
            Shape ``[num_rows, max_pages]``.  For remote pages, contains the
            index into the staging buffer (0-based).  For local/invalid pages,
            contains -1.
        retrieval_layout : tuple[int, int, int, int]
            ``(base_k_ptr, base_v_ptr, bytes_per_block_k, bytes_per_block_v)``
            from attention metadata.

        Returns
        -------
        Tensor[int64]
            Shape ``[num_rows, 2, max_pages]``.
        """
        base_k_ptr = int(retrieval_layout[0])
        base_v_ptr = int(retrieval_layout[1])
        stride_k = int(retrieval_layout[2])
        stride_v = int(retrieval_layout[3])

        # Staging page stride = full page size in bytes
        # (staging stores complete pages: K + quant + V + quant + stats)
        staging_page_stride = self._page_elems * 2  # page_elems is in bf16 units

        # V offset within a staging page = same as local V offset from K
        v_offset_in_staging = base_v_ptr - base_k_ptr

        return self._ext.launch_build_pointer_table(
            block_tables.contiguous(),
            miss_index_table.contiguous(),
            base_k_ptr,
            base_v_ptr,
            stride_k,
            stride_v,
            self._staging_ptr,
            staging_page_stride,
            v_offset_in_staging,
        )

    def get_miss_count(self) -> int:
        """Read the total miss count from the last detect_misses call (sync)."""
        return self._ext.get_total_miss_count()

    def build_remote_page_table(
        self,
        *,
        block_tables: torch.Tensor,
        selected_pages: torch.Tensor,
        context_lens: torch.Tensor,
        row_to_request: torch.Tensor,
        tokens_per_block: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build compact per-row remote page table for Phase 4 remote attention.

        Must be called AFTER ``detect_misses`` (which fills page_to_staging_map).

        Returns
        -------
        remote_page_table : Tensor[int32]
            Shape ``[num_rows, budget]``.  Each row's remote pages' staging
            indices, compactly packed (unused slots = -1).
        remote_page_counts : Tensor[int32]
            Shape ``[num_rows]``.  Number of remote pages per row.
        """
        return self._ext.launch_build_remote_page_table(
            block_tables.contiguous(),
            selected_pages.contiguous(),
            context_lens.contiguous(),
            row_to_request.contiguous(),
            tokens_per_block,
        )

    def build_remote_page_table_with_lru_inputs(
        self,
        *,
        block_tables: torch.Tensor,
        selected_pages: torch.Tensor,
        context_lens: torch.Tensor,
        row_to_request: torch.Tensor,
        tokens_per_block: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build remote page table and compact CPU-side LRU install inputs.

        Returns ``remote_page_table`` and ``remote_page_counts`` for attention,
        plus aligned ``remote_page_ids`` and compact selected-local page ids so
        Python does not need to rescan ``selected_pages``.
        """
        return self._ext.launch_build_remote_page_table_with_lru_inputs(
            block_tables.contiguous(),
            selected_pages.contiguous(),
            context_lens.contiguous(),
            row_to_request.contiguous(),
            tokens_per_block,
        )

    def shutdown(self) -> None:
        """Stop the persistent kernel and release resources."""
        if self._shutdown:
            return
        self._shutdown = True
        self._ext.shutdown_worker()
        logger.info("TmaFetchWorker shut down.")

    def __del__(self):
        try:
            self.shutdown()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Global singleton management (same pattern as kv_transfer_state.py)
# ---------------------------------------------------------------------------

_TMA_FETCH_WORKER: TmaFetchWorker | None = None


def get_tma_fetch_worker() -> TmaFetchWorker:
    """Return the global TMA fetch worker singleton.

    Raises AssertionError if not initialized.
    """
    assert _TMA_FETCH_WORKER is not None, (
        "TmaFetchWorker is not initialized. Ensure LSERVE_UNIFIED_KV_FETCH_MODE=tma "
        "and P/D mode is active."
    )
    return _TMA_FETCH_WORKER


def has_tma_fetch_worker() -> bool:
    """Return whether a TMA fetch worker has been initialized."""
    return _TMA_FETCH_WORKER is not None


def initialize_tma_fetch_worker(
    *,
    kv_cache_pool: torch.Tensor,
    block_table: torch.Tensor,
    decode_device: int,
    staging_pages: int = MAX_TOTAL_MISS_PAGES,
    num_sms: int = PERSISTENT_NUM_SMS,
    block_threads: int = PERSISTENT_BLOCK_THREADS,
) -> TmaFetchWorker:
    """Initialize the global TMA fetch worker singleton.

    Called from gpu_model_runner after KV cache allocation when P/D mode
    is active and LSERVE_UNIFIED_KV_FETCH_MODE=tma.

    Parameters
    ----------
    kv_cache_pool : torch.Tensor
        Prefill's KV cache pool [total_blocks, page_elems], bfloat16.
    block_table : torch.Tensor
        Prefill's block table [max_reqs, max_pages], int32.
    decode_device : int
        CUDA device index of the decode GPU.
    staging_pages : int
        Number of pages in the decode staging buffer.
    num_sms : int
        SMs reserved for the persistent kernel.
    block_threads : int
        Threads per block for the persistent kernel.
    """
    global _TMA_FETCH_WORKER

    if _TMA_FETCH_WORKER is not None:
        logger.warning(
            "TmaFetchWorker already initialized, shutting down old instance."
        )
        _TMA_FETCH_WORKER.shutdown()

    page_elems = int(kv_cache_pool.shape[1])
    staging = torch.zeros(
        staging_pages, page_elems, dtype=torch.bfloat16, device=f"cuda:{decode_device}"
    )

    worker = TmaFetchWorker(
        kv_cache_pool=kv_cache_pool,
        block_table=block_table,
        decode_device=decode_device,
        decode_staging=staging,
        num_sms=num_sms,
        block_threads=block_threads,
    )

    _TMA_FETCH_WORKER = worker
    return worker


def shutdown_tma_fetch_worker() -> None:
    """Shutdown and clear the global TMA fetch worker singleton."""
    global _TMA_FETCH_WORKER
    if _TMA_FETCH_WORKER is not None:
        _TMA_FETCH_WORKER.shutdown()
        _TMA_FETCH_WORKER = None
