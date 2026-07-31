# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import ctypes
import ctypes.util
import importlib
import json
import os
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable, ClassVar, Literal, Protocol, TypeAlias, TypeVar, cast

import numpy as np
from typing_extensions import override

import torch
import torch.nn.functional as F

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.logger import init_logger
from vllm.lserve.attn_config import CtxAttnConfig, CtxSparseMode
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends import fa_utils
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.lserve_kv_cache import compute_kv_block_bytes
from vllm.v1.lserve_unified_kv import (
    LSERVE_REMOTE_BLOCK_ID,
    LServeDecodeLRUInstall,
    commit_lserve_decode_lru_installs,
    get_unified_kv_warm_page_budget,
    get_unified_kv_warm_topk_tokens,
    get_unified_kv_warm_policy,
    is_lserve_unified_kv_enabled,
    is_lserve_unified_kv_lru_enabled,
    plan_lserve_decode_lru_installs,
    select_lserve_unified_kv_warm_pages,
    touch_lserve_decode_lru_pages,
)

if TYPE_CHECKING:
    from vllm.config.cache import CacheDType

LServeKVQuantGranularity = Literal["fine_grained", "per_tensor"]
LServeSparseDecodeMode = Literal["dense", "sparse", "pure_dense"]
LServeBlockTable: TypeAlias = torch.Tensor | Sequence[Sequence[int]] | Sequence[int]
_T = TypeVar("_T")
logger = init_logger(__name__)
_LSERVE_UNIFIED_KV_METRIC_LOG_LOCK = threading.Lock()
_LSERVE_PK_FIRE_AND_WAIT_LOG_LOCK = threading.Lock()
_LSERVE_PAGE_SIZE_LOG_LOCK = threading.Lock()
_LSERVE_PAGE_SIZE_LOGGED = False


def _lserve_pk_fire_and_wait_metrics_enabled() -> bool:
    """Return whether PK fire_and_wait timing metrics should be written."""
    value = os.environ.get("LSERVE_PK_FIRE_AND_WAIT_RECORD_METRICS", "")
    return value.lower() in {"1", "true", "yes", "on"}


def _lserve_pk_fire_and_wait_metrics_file() -> str:
    """Return the JSONL file for PK fire_and_wait timing records."""
    return (
        os.environ.get("LSERVE_PK_FIRE_AND_WAIT_METRICS_FILE")
        or os.environ.get("LSERVE_PK_FIRE_AND_WAIT_TIMINGS_FILE")
        or "lserve_pk_fire_and_wait_metrics.jsonl"
    )


def _lserve_unified_kv_lru_async_install_enabled() -> bool:
    """Return whether PK/TMA LRU installs run on a background worker thread."""
    value = os.environ.get("LSERVE_UNIFIED_KV_LRU_ASYNC_INSTALL", "")
    return value.lower() in {"1", "true", "yes", "on"}


def _lserve_unified_kv_lru_copy_kernel_enabled() -> bool:
    """Return whether the staging->KV install copy uses the CUDA scatter kernel.

    Default ON. Set ``LSERVE_UNIFIED_KV_LRU_COPY_KERNEL=0`` to force the legacy
    per-page ``cudaMemcpyAsync`` ctypes loop (e.g. for A/B ``identical`` 对拍).
    """
    value = os.environ.get("LSERVE_UNIFIED_KV_LRU_COPY_KERNEL", "1")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _lserve_unified_kv_lru_skip_snapshot() -> bool:
    """EXPERIMENT: skip the staging->snapshot D2D and install from LIVE staging.

    In the single-buffer process pipeline the pending plan is applied at the top
    of the next PK fetch, BEFORE that fetch overwrites staging, so live staging
    still holds this plan's source pages at apply time -- making the snapshot
    (which only exists to survive staging reuse) potentially redundant.

    Default OFF. This is only safe when the pipeline stays depth-1 and nothing
    else overwrites staging between submit and apply; verify with a same-node
    ``SKIP=1`` vs ``SKIP=0`` ``identical`` 对拍 under high install pressure
    before trusting it. Set ``LSERVE_UNIFIED_KV_LRU_SKIP_SNAPSHOT=1`` to enable.
    """
    return os.environ.get(
        "LSERVE_UNIFIED_KV_LRU_SKIP_SNAPSHOT", "0"
    ).strip().lower() in {"1", "true", "yes", "on"}


def _lserve_unified_kv_lru_async_send_enabled() -> bool:
    """EXPERIMENT: overlap the plan-input D2H off the decode critical path.

    Instead of a synchronous D2H (blocking decode ~100µs while the GPU drains),
    the plan inputs are packed and copied D2H *asynchronously* (into pinned
    memory, guarded by a CUDA event); the send-to-worker is deferred to the next
    layer's fetch, by which time the copy has completed for free. This makes the
    install pipeline depth-2 (submit at L, send at L+1, apply at L+2), so it uses
    a 2-slot snapshot ring and always keeps the snapshot on (skip-snapshot is
    incompatible -- live staging would be stale two layers later).

    Default OFF. Set ``LSERVE_UNIFIED_KV_LRU_ASYNC_SEND=1``. Validate with a
    same-node ``identical`` 对拍 (against the sync path / inline) before trusting.
    """
    return os.environ.get(
        "LSERVE_UNIFIED_KV_LRU_ASYNC_SEND", "0"
    ).strip().lower() in {"1", "true", "yes", "on"}


def _lserve_unified_kv_lru_thread_fused_enabled() -> bool:
    """Thread mode: run the ENTIRE LRU install (plan + staging->KV copy + commit)
    in ONE GIL-free C++ call (``run_lru_install_fused``) on the background thread,
    instead of the Python ``run_pk_lru_install_core`` whose ``.tolist()`` calls,
    per-request loop, and plan-dict marshalling hold the GIL and stall the decode
    main loop (the reason thread mode was previously abandoned).

    The heavy work then runs on the worker thread with the GIL released, so decode
    keeps launching CUDA kernels while it overlaps this layer's attention; the
    per-fetch ``drain`` becomes ~free (the worker finished during the overlap).

    Default OFF. Requires the rebuilt ``lserve_tma_fetch`` extension (falls back to
    the Python thread path if the ``run_lru_install_fused`` symbol is missing).
    Metrics mode also falls back (the fused path skips per-request detail).
    Validate with a same-node ``THREAD_FUSED=1`` vs ``inline`` ``identical`` 对拍
    (REPEAT=1). Set ``LSERVE_UNIFIED_KV_LRU_THREAD_FUSED=1``.
    """
    return os.environ.get(
        "LSERVE_UNIFIED_KV_LRU_THREAD_FUSED", "0"
    ).strip().lower() in {"1", "true", "yes", "on"}


def _lserve_lru_install_fused_available() -> bool:
    """Whether the (rebuilt) extension exposes the fused GIL-free install entry."""
    try:
        from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension
        ext = _load_extension()
        return ext is not None and hasattr(ext, "run_lru_install_fused")
    except Exception:
        return False


_LSERVE_PK_FETCH_FUSED_ENABLED: bool | None = None
_LSERVE_PK_FETCH_FUSED_AVAILABLE: bool | None = None


def _lserve_unified_kv_pk_fetch_fused_enabled() -> bool:
    """Hot path: run ``detect_misses`` + ``fire_and_wait`` + status read +
    ``build_remote_page_table_with_lru_inputs`` as ONE fused C++ call
    (``pk_fetch_detect_and_build``) instead of ~4 separate pybind calls plus the
    Python glue in ``_launch_lserve_pk_fire_and_wait_and_record``. It also
    collapses the two synchronous D2H reads (``get_fetch_status`` +
    ``get_total_miss_count``) into a single ``FetchStatus`` copy.

    Default ON. Set ``LSERVE_UNIFIED_KV_PK_FETCH_FUSED=0`` to force the unfused
    per-op path for A/B ``identical`` 对拍. Falls back automatically when the
    extension lacks the symbol (old build, see ``_lserve_pk_fetch_fused_available``)
    or when fire-and-wait metrics are enabled (the fused path is metrics-off only;
    the metrics path needs CUDA-event timing + selected/diagnostics). Memoized —
    the env var is constant per process (avoids a per-layer os.environ read).
    """
    global _LSERVE_PK_FETCH_FUSED_ENABLED
    if _LSERVE_PK_FETCH_FUSED_ENABLED is None:
        _LSERVE_PK_FETCH_FUSED_ENABLED = os.environ.get(
            "LSERVE_UNIFIED_KV_PK_FETCH_FUSED", "1"
        ).strip().lower() in {"1", "true", "yes", "on"}
    return _LSERVE_PK_FETCH_FUSED_ENABLED


def _lserve_pk_fetch_fused_available() -> bool:
    """Whether the (rebuilt) extension exposes the fused PK-fetch entry."""
    global _LSERVE_PK_FETCH_FUSED_AVAILABLE
    if _LSERVE_PK_FETCH_FUSED_AVAILABLE is None:
        try:
            from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension
            ext = _load_extension()
            _LSERVE_PK_FETCH_FUSED_AVAILABLE = (
                ext is not None and hasattr(ext, "pk_fetch_detect_and_build")
            )
        except Exception:
            _LSERVE_PK_FETCH_FUSED_AVAILABLE = False
    return _LSERVE_PK_FETCH_FUSED_AVAILABLE


_LSERVE_PK_FETCH_MEGA_ENABLED: bool | None = None
_LSERVE_PK_FETCH_MEGA_AVAILABLE: bool | None = None


def _lserve_unified_kv_pk_fetch_mega_enabled() -> bool:
    """Run the whole PK-fetch hot path (reset + detect + fire_and_wait + build) as
    ONE cooperative grid-stride mega-kernel (``pk_fetch_mega``) instead of the
    ~9-launch ``pk_fetch_detect_and_build`` sequence. Collapses the host launch
    overhead into a single ``cudaLaunchCooperativeKernel``; batch-agnostic
    (grid-stride over rows) so no per-shape handling is needed.

    Sub-mode of the fused path: requires ``_lserve_unified_kv_pk_fetch_fused_enabled``
    (both default-honoring) and metrics off. **Default OFF** — opt in with
    ``LSERVE_UNIFIED_KV_PK_FETCH_MEGA=1`` and validate with a same-node ``MEGA=1``
    vs ``MEGA=0`` (=the fused multi-launch path) REPEAT=1 ``identical`` 对拍. Falls
    back automatically when the extension lacks the symbol or the device / launch
    does not support cooperative launch (handled C++-side). Memoized.
    """
    global _LSERVE_PK_FETCH_MEGA_ENABLED
    if _LSERVE_PK_FETCH_MEGA_ENABLED is None:
        _LSERVE_PK_FETCH_MEGA_ENABLED = os.environ.get(
            "LSERVE_UNIFIED_KV_PK_FETCH_MEGA", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
    return _LSERVE_PK_FETCH_MEGA_ENABLED


def _lserve_pk_fetch_mega_available() -> bool:
    """Whether the (rebuilt) extension exposes the cooperative mega-kernel entry."""
    global _LSERVE_PK_FETCH_MEGA_AVAILABLE
    if _LSERVE_PK_FETCH_MEGA_AVAILABLE is None:
        try:
            from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension
            ext = _load_extension()
            _LSERVE_PK_FETCH_MEGA_AVAILABLE = (
                ext is not None and hasattr(ext, "pk_fetch_mega")
            )
        except Exception:
            _LSERVE_PK_FETCH_MEGA_AVAILABLE = False
    return _LSERVE_PK_FETCH_MEGA_AVAILABLE


_LSERVE_PK_FETCH_OVERLAP_ENABLED: bool | None = None
_LSERVE_PK_FETCH_OVERLAP_AVAILABLE: bool | None = None


def _lserve_unified_kv_pk_fetch_overlap_enabled() -> bool:
    """Overlap the remote PK fetch with local (resident-page) attention: kick the
    fetch (signal prefill, non-blocking) BEFORE local attention, then wait for it
    AFTER. Because prefill gathers on the other GPU, its ~90µs latency hides behind
    the local-attention compute instead of adding to it. This is the real lever
    (the fetch wait, not launch overhead, dominates ``_pk_fetch_remote_pointer_table``).

    **Default OFF** — opt in with ``LSERVE_UNIFIED_KV_PK_FETCH_OVERLAP=1`` and
    validate with a same-node ``OVERLAP=1`` vs ``=0`` REPEAT=1 ``identical`` 对拍.
    **Mutually exclusive with the mega-kernel** (cooperative launch monopolizes the
    GPU and cannot run concurrently with local attention). Metrics mode forces the
    unsplit blocking path (fire_and_wait timing must be one unit). Memoized.
    """
    global _LSERVE_PK_FETCH_OVERLAP_ENABLED
    if _LSERVE_PK_FETCH_OVERLAP_ENABLED is None:
        _LSERVE_PK_FETCH_OVERLAP_ENABLED = os.environ.get(
            "LSERVE_UNIFIED_KV_PK_FETCH_OVERLAP", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
    return _LSERVE_PK_FETCH_OVERLAP_ENABLED


def _lserve_pk_fetch_overlap_available() -> bool:
    """Whether the (rebuilt) extension exposes the split kick/wait entries."""
    global _LSERVE_PK_FETCH_OVERLAP_AVAILABLE
    if _LSERVE_PK_FETCH_OVERLAP_AVAILABLE is None:
        try:
            from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension
            ext = _load_extension()
            _LSERVE_PK_FETCH_OVERLAP_AVAILABLE = (
                ext is not None
                and hasattr(ext, "pk_fetch_kick")
                and hasattr(ext, "pk_fetch_wait_and_build")
            )
        except Exception:
            _LSERVE_PK_FETCH_OVERLAP_AVAILABLE = False
    return _LSERVE_PK_FETCH_OVERLAP_AVAILABLE


_LSERVE_PK_FETCH_NOSYNC_ENABLED: bool | None = None
_LSERVE_PK_FETCH_NOSYNC_AVAILABLE: bool | None = None


def _lserve_unified_kv_pk_fetch_nosync_enabled() -> bool:
    """NOSYNC: in the overlap wait phase, DON'T read the fetch status back to host
    (no blocking D2H). The wait kernel still makes the decode *stream* wait for the
    cross-GPU fetch, so remote attention + the worker install (which waits on a
    CUDA event) read fetched staging by stream ordering -- the host never blocks on
    the ~50µs fetch and races ahead to the next layer.

    Trade-offs: (1) remote attention + merge run **unconditionally** (no host-side
    miss==0 skip; an empty remote table is a correct no-op); (2) fetch errors
    (timeout/overflow) are not raised synchronously. Sub-mode of OVERLAP + thread
    install (the worker runs the install off the main thread with event ordering).
    **Default OFF** -- ``LSERVE_UNIFIED_KV_PK_FETCH_NOSYNC=1``. Validate with a
    same-node REPEAT=1 ``identical`` 对拍. Memoized.
    """
    global _LSERVE_PK_FETCH_NOSYNC_ENABLED
    if _LSERVE_PK_FETCH_NOSYNC_ENABLED is None:
        _LSERVE_PK_FETCH_NOSYNC_ENABLED = os.environ.get(
            "LSERVE_UNIFIED_KV_PK_FETCH_NOSYNC", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
    return _LSERVE_PK_FETCH_NOSYNC_ENABLED


def _lserve_pk_fetch_nosync_available() -> bool:
    """Whether the (rebuilt) extension exposes the no-D2H wait/build entry."""
    global _LSERVE_PK_FETCH_NOSYNC_AVAILABLE
    if _LSERVE_PK_FETCH_NOSYNC_AVAILABLE is None:
        try:
            from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension
            ext = _load_extension()
            _LSERVE_PK_FETCH_NOSYNC_AVAILABLE = (
                ext is not None
                and hasattr(ext, "pk_fetch_wait_and_build_nosync")
            )
        except Exception:
            _LSERVE_PK_FETCH_NOSYNC_AVAILABLE = False
    return _LSERVE_PK_FETCH_NOSYNC_AVAILABLE


def _ensure_int32(t: torch.Tensor) -> torch.Tensor:
    """Return ``t`` as int32, skipping the ``.to`` dispatch when already int32.

    The PK-fetch inputs (retrieval block tables, retrieval context lens, and the
    selector's ``dynamic_sparse_page_idx``) are all constructed as int32 upstream
    (``_normalize_block_table`` / ``_optional_lserve_tensor`` / the selector
    postprocess). An unconditional ``.to(torch.int32)`` is then a no-op copy that
    still pays the Python ``Tensor.to`` dispatch (~3µs each). This guard avoids it
    while staying correct (and cheap) if the dtype ever changes upstream.
    """
    return t if t.dtype == torch.int32 else t.to(torch.int32)





_LSERVE_LRU_INSTALL_MODE: str | None = None


def _lserve_unified_kv_lru_install_mode() -> str:
    """Return the PK/TMA LRU install execution mode: inline | thread | process.

    ``LSERVE_UNIFIED_KV_LRU_INSTALL_MODE`` takes precedence. For back-compat, if
    it is unset, ``LSERVE_UNIFIED_KV_LRU_ASYNC_INSTALL=1`` maps to ``thread``,
    else ``inline``. Memoized — the env vars are constant per process, and this is
    read on every retrieval layer's PK-fetch path (kick/blocking).
    """
    global _LSERVE_LRU_INSTALL_MODE
    if _LSERVE_LRU_INSTALL_MODE is None:
        mode = os.environ.get(
            "LSERVE_UNIFIED_KV_LRU_INSTALL_MODE", "",
        ).strip().lower()
        if mode in {"inline", "thread", "process"}:
            _LSERVE_LRU_INSTALL_MODE = mode
        else:
            _LSERVE_LRU_INSTALL_MODE = (
                "thread"
                if _lserve_unified_kv_lru_async_install_enabled()
                else "inline"
            )
    return _LSERVE_LRU_INSTALL_MODE


def _lserve_unified_kv_lru_install_cpu_core() -> int:
    """CPU core id to pin the LRU install *process* to (-1 = no pinning)."""
    try:
        return int(os.environ.get("LSERVE_UNIFIED_KV_LRU_INSTALL_CPU", "-1"))
    except ValueError:
        return -1


def dispatch_lru_clear(request_id: str | None) -> None:
    """Route a request-teardown LRU clear to the active install worker.

    Mode-aware: if the background install *process* is running, the clear is
    enqueued there (ordered behind its installs; the decode process must never
    touch the C++ LRU state itself in process mode). Otherwise it falls to the
    thread worker helper, which runs the clear inline when no thread worker
    exists (thread/inline modes).
    """
    from vllm.v1.attention.backends.lserve_lru_install_process_worker import (
        get_lru_install_process_worker,
        has_lru_install_process_worker,
    )

    if has_lru_install_process_worker():
        get_lru_install_process_worker().submit_lru_clear(request_id)
        return

    from vllm.v1.attention.backends.lserve_lru_install_worker import (
        submit_or_run_lru_clear,
    )
    from vllm.v1.attention.backends.lserve_tma_fetch import lru_clear_cpu

    submit_or_run_lru_clear(lambda rid=request_id: lru_clear_cpu(rid))




def _lserve_pk_lru_metrics_file() -> str:
    """Return the JSONL file for PK/TMA LRU install metrics."""
    configured_path = os.environ.get("LSERVE_PK_LRU_METRICS_FILE")
    if configured_path:
        return configured_path
    fire_wait_path = _lserve_pk_fire_and_wait_metrics_file()
    fire_wait_dir = os.path.dirname(os.path.expanduser(fire_wait_path))
    if fire_wait_dir:
        return os.path.join(fire_wait_dir, "lserve_pk_lru_metrics.jsonl")
    return "lserve_pk_lru_metrics.jsonl"


def _lserve_pk_selected_page_count_for_metrics(
    selected_rows: torch.Tensor,
    context_lens: torch.Tensor,
    row_to_request: torch.Tensor,
    *,
    tokens_per_block: int,
    max_table_len: int,
) -> int:
    """Return count of unique valid selected (request, page) pairs."""
    selected_int64 = selected_rows.to(dtype=torch.int64)
    context_lens_int64 = context_lens.to(
        device=selected_rows.device,
        dtype=torch.int64,
    )
    row_to_request_int64 = row_to_request.to(
        device=selected_rows.device,
        dtype=torch.int64,
    )
    max_logical_pages = torch.div(
        context_lens_int64 + (tokens_per_block - 1),
        tokens_per_block,
        rounding_mode="floor",
    )
    valid_mask = (
        (selected_int64 >= 0)
        & (selected_int64 < max_table_len)
        & (selected_int64 < max_logical_pages.unsqueeze(1))
        & (row_to_request_int64.unsqueeze(1) >= 0)
    )
    if not valid_mask.any():
        return 0
    pair_ids = row_to_request_int64.unsqueeze(1) * max_table_len + selected_int64
    return int(torch.unique(pair_ids[valid_mask]).numel())


def _lserve_pk_head_page_metrics_for_metrics(
    selected_pages: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    row_to_request: torch.Tensor,
    *,
    tokens_per_block: int,
    request_ids: Sequence[str] | None,
) -> dict[str, object]:
    """Return miss stats with identity keyed by (request, head, page)."""
    if (
        selected_pages.numel() == 0
        or block_tables.ndim != 2
        or block_tables.shape[1] == 0
    ):
        return {}

    if selected_pages.ndim == 2:
        selected_by_head = selected_pages.unsqueeze(1)
    elif selected_pages.ndim == 3:
        selected_by_head = selected_pages
    else:
        return {}

    selected_cpu = selected_by_head.detach().to("cpu", dtype=torch.int64)
    block_tables_cpu = block_tables.detach().to("cpu", dtype=torch.int64)
    context_lens_cpu = context_lens.detach().reshape(-1).to("cpu", dtype=torch.int64)
    row_to_request_cpu = row_to_request.detach().reshape(-1).to(
        "cpu", dtype=torch.int64,
    )
    num_rows = min(
        int(selected_cpu.shape[0]),
        int(block_tables_cpu.shape[0]),
        int(context_lens_cpu.numel()),
        int(row_to_request_cpu.numel()),
    )
    if num_rows <= 0:
        return {}

    selected_head_pages: set[tuple[int, int, int]] = set()
    miss_head_pages: set[tuple[int, int, int]] = set()
    max_table_len = int(block_tables_cpu.shape[1])
    num_heads = int(selected_cpu.shape[1])
    selected_counts_by_head = [0 for _ in range(num_heads)]
    miss_counts_by_head = [0 for _ in range(num_heads)]
    per_head_selected: list[set[tuple[int, int]]] = [
        set() for _ in range(num_heads)
    ]
    per_head_miss: list[set[tuple[int, int]]] = [set() for _ in range(num_heads)]
    per_request_selected: dict[str, list[set[int]]] = {}
    per_request_miss: dict[str, list[set[int]]] = {}

    for row_idx in range(num_rows):
        req_idx = int(row_to_request_cpu[row_idx].item())
        if req_idx < 0:
            continue
        if request_ids is not None and req_idx < len(request_ids):
            req_key = str(request_ids[req_idx])
        else:
            req_key = str(req_idx)
        request_selected = per_request_selected.setdefault(
            req_key,
            [set() for _ in range(num_heads)],
        )
        request_miss = per_request_miss.setdefault(
            req_key,
            [set() for _ in range(num_heads)],
        )
        context_len = max(0, int(context_lens_cpu[row_idx].item()))
        max_logical_pages = min(
            max_table_len,
            (context_len + tokens_per_block - 1) // tokens_per_block,
        )
        if max_logical_pages <= 0:
            continue

        for head_idx in range(num_heads):
            row_head_pages = {
                int(page_id)
                for page_id in selected_cpu[row_idx, head_idx].tolist()
                if 0 <= int(page_id) < max_logical_pages
            }
            for page_id in row_head_pages:
                selected_key = (req_idx, head_idx, page_id)
                selected_head_pages.add(selected_key)
                per_head_selected[head_idx].add((req_idx, page_id))
                request_selected[head_idx].add(page_id)
                block_id = int(block_tables_cpu[row_idx, page_id].item())
                if block_id == LSERVE_REMOTE_BLOCK_ID:
                    miss_head_pages.add(selected_key)
                    per_head_miss[head_idx].add((req_idx, page_id))
                    request_miss[head_idx].add(page_id)

    for head_idx in range(num_heads):
        selected_counts_by_head[head_idx] = len(per_head_selected[head_idx])
        miss_counts_by_head[head_idx] = len(per_head_miss[head_idx])

    selected_count = len(selected_head_pages)
    miss_count = len(miss_head_pages)
    selected_page_ids_by_head = {
        str(head_idx): sorted({
            page_id for _req_idx, page_id in per_head_selected[head_idx]
        })
        for head_idx in range(num_heads)
        if per_head_selected[head_idx]
    }
    miss_page_ids_by_head = {
        str(head_idx): sorted({
            page_id for _req_idx, page_id in per_head_miss[head_idx]
        })
        for head_idx in range(num_heads)
        if per_head_miss[head_idx]
    }
    head_page_index_diagnostics = {
        req_key: {
            "selected_page_ids_by_head": {
                str(head_idx): sorted(pages)
                for head_idx, pages in enumerate(selected_by_head)
                if pages
            },
            "miss_page_ids_by_head": {
                str(head_idx): sorted(pages)
                for head_idx, pages in enumerate(per_request_miss[req_key])
                if pages
            },
        }
        for req_key, selected_by_head in per_request_selected.items()
    }
    return {
        "selected_head_page_num": selected_count,
        "miss_head_page_num": miss_count,
        "head_page_miss_rate": (
            float(miss_count) / float(selected_count)
            if selected_count > 0
            else 0.0
        ),
        "selected_head_page_num_by_head": selected_counts_by_head,
        "miss_head_page_num_by_head": miss_counts_by_head,
        "selected_page_ids_by_head": selected_page_ids_by_head,
        "miss_page_ids_by_head": miss_page_ids_by_head,
        "head_page_index_diagnostics": head_page_index_diagnostics,
    }


def _lserve_pk_page_index_diagnostics_for_metrics(
    selected_rows: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    row_to_request: torch.Tensor,
    *,
    tokens_per_block: int,
    request_ids: Sequence[str] | None,
) -> dict[str, object]:
    """Return local-resident and miss page indexes for PK metrics."""
    if (
        selected_rows.numel() == 0
        or block_tables.ndim != 2
        or block_tables.shape[1] == 0
    ):
        return {}

    selected_cpu = selected_rows.detach().reshape(selected_rows.shape[0], -1).to(
        "cpu", dtype=torch.int64,
    )
    block_tables_cpu = block_tables.detach().to("cpu", dtype=torch.int64)
    context_lens_cpu = context_lens.detach().reshape(-1).to("cpu", dtype=torch.int64)
    row_to_request_cpu = row_to_request.detach().reshape(-1).to(
        "cpu", dtype=torch.int64,
    )
    num_rows = min(
        int(selected_cpu.shape[0]),
        int(block_tables_cpu.shape[0]),
        int(context_lens_cpu.numel()),
        int(row_to_request_cpu.numel()),
    )
    if num_rows <= 0:
        return {}

    by_request: dict[str, dict[str, object]] = {}
    max_table_len = int(block_tables_cpu.shape[1])
    for row_idx in range(num_rows):
        req_idx = int(row_to_request_cpu[row_idx].item())
        if req_idx < 0:
            continue
        if request_ids is not None and req_idx < len(request_ids):
            req_key = str(request_ids[req_idx])
        else:
            req_key = str(req_idx)

        context_len = max(0, int(context_lens_cpu[row_idx].item()))
        max_logical_pages = min(
            max_table_len,
            (context_len + tokens_per_block - 1) // tokens_per_block,
        )
        if max_logical_pages <= 0:
            continue

        entry = by_request.setdefault(
            req_key,
            {
                "context_len": context_len,
                "cached_pages": set(),
                "selected_pages": set(),
                "miss_pages": set(),
            },
        )
        entry["context_len"] = max(int(entry["context_len"]), context_len)
        cached_pages = entry["cached_pages"]
        selected_pages = entry["selected_pages"]
        miss_pages = entry["miss_pages"]
        assert isinstance(cached_pages, set)
        assert isinstance(selected_pages, set)
        assert isinstance(miss_pages, set)

        for page_id in range(max_logical_pages):
            block_id = int(block_tables_cpu[row_idx, page_id].item())
            if block_id != LSERVE_REMOTE_BLOCK_ID:
                cached_pages.add(page_id)

        for raw_page_id in selected_cpu[row_idx].tolist():
            page_id = int(raw_page_id)
            if page_id < 0 or page_id >= max_logical_pages:
                continue
            selected_pages.add(page_id)
            block_id = int(block_tables_cpu[row_idx, page_id].item())
            if block_id == LSERVE_REMOTE_BLOCK_ID:
                miss_pages.add(page_id)

    serializable: dict[str, object] = {}
    for req_key, entry in by_request.items():
        context_len = int(entry["context_len"])
        cached_page_ids = sorted(cast(set[int], entry["cached_pages"]))
        selected_page_ids = sorted(cast(set[int], entry["selected_pages"]))
        miss_page_ids = sorted(cast(set[int], entry["miss_pages"]))
        serializable[req_key] = {
            "context_len": context_len,
            "cached_page_ids": cached_page_ids,
            "selected_page_ids": selected_page_ids,
            "miss_page_ids": miss_page_ids,
        }
    return {"page_index_diagnostics": serializable} if serializable else {}


def _record_lserve_pk_fire_and_wait_timing(
    *,
    elapsed_ms: float,
    miss_page_num: int,
    selected_page_num: int | None = None,
    diagnostics: dict[str, object] | None = None,
) -> None:
    if not _lserve_pk_fire_and_wait_metrics_enabled():
        return
    record: dict[str, object] = {
        "elapsed_ms": float(elapsed_ms),
        "miss_page_num": int(miss_page_num),
    }
    if selected_page_num is not None:
        record["selected_page_num"] = int(selected_page_num)
        record["miss_rate"] = (
            float(miss_page_num) / float(selected_page_num)
            if selected_page_num > 0
            else 0.0
        )
    if diagnostics:
        record.update(diagnostics)
    path = _lserve_pk_fire_and_wait_metrics_file()
    try:
        expanded_path = os.path.abspath(os.path.expanduser(path))
        os.makedirs(os.path.dirname(expanded_path), exist_ok=True)
        line = json.dumps(record, sort_keys=True, separators=(",", ":"))
        with _LSERVE_PK_FIRE_AND_WAIT_LOG_LOCK:
            with open(expanded_path, "a", encoding="utf-8") as metric_file:
                metric_file.write(line + "\n")
    except OSError:
        logger.warning(
            "Failed to append LServe PK fire_and_wait timing metrics path=%s",
            path,
            exc_info=True,
        )


def _record_lserve_pk_lru_metrics(record: dict[str, object]) -> None:
    """Record one PK/TMA LRU install event."""
    if not _lserve_pk_fire_and_wait_metrics_enabled():
        return
    path = _lserve_pk_lru_metrics_file()
    try:
        expanded_path = os.path.abspath(os.path.expanduser(path))
        os.makedirs(os.path.dirname(expanded_path), exist_ok=True)
        record.setdefault("schema_version", 1)
        record.setdefault("pid", os.getpid())
        record.setdefault("timestamp", time.time())
        line = json.dumps(record, sort_keys=True, separators=(",", ":"))
        with _LSERVE_PK_FIRE_AND_WAIT_LOG_LOCK:
            with open(expanded_path, "a", encoding="utf-8") as metric_file:
                metric_file.write(line + "\n")
    except OSError:
        logger.warning(
            "Failed to append LServe PK/TMA LRU metrics path=%s",
            path,
            exc_info=True,
        )


# ---------------------------------------------------------------------------
# Shared PK/TMA LRU install core (module-level so the background *process*
# worker can call the exact same logic as the main-process thread/inline path).
# ---------------------------------------------------------------------------
_LSERVE_LRU_CUDA_RT: object | None = None
_LSERVE_LRU_CUDA_MEMCPY_ASYNC: object | None = None


def _get_lserve_lru_cuda_memcpy_async() -> object | None:
    """Lazily load ``cudaMemcpyAsync`` from libcudart (cached module-wide)."""
    global _LSERVE_LRU_CUDA_RT, _LSERVE_LRU_CUDA_MEMCPY_ASYNC
    if _LSERVE_LRU_CUDA_MEMCPY_ASYNC is None:
        try:
            cuda_rt = ctypes.CDLL("libcudart.so")
            memcpy_async = cuda_rt.cudaMemcpyAsync
            memcpy_async.restype = ctypes.c_int
            memcpy_async.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
        except (OSError, AttributeError):
            logger.warning(
                "LServe Unified KV LRU could not load cudaMemcpyAsync "
                "for PK/TMA install.",
                exc_info=True,
            )
            return None
        _LSERVE_LRU_CUDA_RT = cuda_rt
        _LSERVE_LRU_CUDA_MEMCPY_ASYNC = memcpy_async
    return _LSERVE_LRU_CUDA_MEMCPY_ASYNC


_LRU_COPY_EXT: object | None | bool = None


def _get_lru_copy_ext() -> object | None:
    """Return the loaded extension iff it exposes the C++ install-copy entries.

    Cached module-wide after the first call (so the hot path pays no per-call
    import / hasattr). Returns ``None`` when unavailable.
    """
    global _LRU_COPY_EXT
    if _LRU_COPY_EXT is None:
        try:
            from vllm.v1.attention.backends.lserve_tma_fetch import (
                _load_extension,
            )
            ext = _load_extension()
            _LRU_COPY_EXT = (
                ext
                if ext is not None
                and hasattr(ext, "copy_staging_pages_to_blocks_from_lists")
                and hasattr(ext, "copy_staging_pages_to_blocks_from_tensor")
                else False
            )
        except Exception:
            _LRU_COPY_EXT = False
    return _LRU_COPY_EXT or None


def _copy_unified_kv_staging_pages_to_blocks_cuda_kernel(
    *,
    staging_base_ptr: int,
    page_stride: int,
    target_block_ids: Sequence[int],
    staging_indices: Sequence[int],
    base_k_ptr: int,
    device: torch.device,
) -> bool | None:
    """Install staging pages via one CUDA scatter-kernel launch.

    The index H2D + kernel launch happen entirely in C++ (persistent pinned /
    device scratch), so the Python side does no ``torch.tensor`` construction or
    per-op dispatch. CPU int64 tensor inputs (inline path) go straight through
    without ``.tolist()``; Python-list inputs (process path) are handed to the
    ``std::vector`` entry directly. Returns ``True`` on success, or ``None`` to
    fall back to the ctypes loop (extension unavailable / launch raised).
    """
    ext = _get_lru_copy_ext()
    if ext is None:
        return None
    try:
        if isinstance(target_block_ids, torch.Tensor):
            if target_block_ids.numel() == 0:
                return True
            ext.copy_staging_pages_to_blocks_from_tensor(
                target_block_ids,
                staging_indices,
                int(staging_base_ptr),
                int(base_k_ptr),
                int(page_stride),
            )
        else:
            if len(target_block_ids) == 0:
                return True
            ext.copy_staging_pages_to_blocks_from_lists(
                target_block_ids,
                staging_indices,
                int(staging_base_ptr),
                int(base_k_ptr),
                int(page_stride),
            )
        return True
    except Exception:
        logger.warning(
            "LServe Unified KV LRU PK/TMA install CUDA scatter kernel failed; "
            "falling back to per-page ctypes copy.",
            exc_info=True,
        )
        return None


def copy_unified_kv_staging_pages_to_blocks(
    *,
    staging_base_ptr: int,
    page_stride: int,
    target_block_ids: Sequence[int],
    staging_indices: Sequence[int],
    base_k_ptr: int,
    device: torch.device,
    stream_ptr: int,
) -> bool:
    """Copy PK/TMA staging pages into existing decode KV cache blocks.

    ``base_k_ptr`` is the (already-resolved) device base of the local retrieval
    KV cache for this layer, and ``stream_ptr`` is the CUDA stream handle to
    issue the D2D copies on. Both are passed in explicitly so this can run on a
    worker's own stream / in a worker process holding an IPC-mapped pointer.
    """
    # ``len(...) == 0`` (not ``if not ...``) so CPU tensor inputs, which the
    # inline path now passes directly, don't hit tensor bool ambiguity.
    if len(target_block_ids) == 0:
        return True
    if (
        device.type != "cuda"
        or staging_base_ptr <= 0
        or page_stride <= 0
        or base_k_ptr <= 0
        or len(target_block_ids) != len(staging_indices)
    ):
        return False

    # Preferred path: one CUDA scatter-kernel launch instead of N per-page
    # cudaMemcpyAsync host launches. Falls through to the ctypes loop below when
    # the extension is missing/outdated, the toggle is off, or anything raises.
    if _lserve_unified_kv_lru_copy_kernel_enabled():
        result = _copy_unified_kv_staging_pages_to_blocks_cuda_kernel(
            staging_base_ptr=staging_base_ptr,
            page_stride=page_stride,
            target_block_ids=target_block_ids,
            staging_indices=staging_indices,
            base_k_ptr=base_k_ptr,
            device=device,
        )
        if result is not None:
            return result

    cuda_memcpy_async = _get_lserve_lru_cuda_memcpy_async()
    if cuda_memcpy_async is None:
        return False

    for target_block_id, staging_idx in zip(
        target_block_ids,
        staging_indices,
        strict=True,
    ):
        target_block_id = int(target_block_id)
        staging_idx = int(staging_idx)
        if target_block_id < 0 or staging_idx < 0:
            return False
        dst_addr = base_k_ptr + target_block_id * page_stride
        src_addr = staging_base_ptr + staging_idx * page_stride
        if dst_addr <= 0 or src_addr <= 0:
            return False
        ret = cuda_memcpy_async(
            ctypes.c_void_p(dst_addr),
            ctypes.c_void_p(src_addr),
            ctypes.c_size_t(page_stride),
            ctypes.c_int(1),  # cudaMemcpyDeviceToDevice
            ctypes.c_void_p(stream_ptr),
        )
        if ret != 0:
            logger.warning(
                "LServe Unified KV LRU PK/TMA install copy failed: "
                "cuda_error=%d target_block=%d staging_idx=%d",
                ret,
                target_block_id,
                staging_idx,
            )
            return False
    return True


# ---------------------------------------------------------------------------
# Process-mode async pipeline: staging snapshot + deferred plan apply.
# The worker plans on its own CPU core; decode snapshots the fetched staging
# pages (so they survive staging reuse), fires the plan request without blocking,
# and applies the returned plan (copy snapshot->KV + commit) at the next layer's
# fetch. Single snapshot buffer: the previous layer's pending is fully applied
# before the current layer overwrites the buffer.
# ---------------------------------------------------------------------------
_LSERVE_LRU_SNAP_BUF: "torch.Tensor | None" = None
_LSERVE_LRU_SNAP_NBYTES: int = 0
_LSERVE_LRU_PROC_PENDING: dict[str, object] | None = None

# Async-send pipeline (LSERVE_UNIFIED_KV_LRU_ASYNC_SEND). The plan input D2H runs
# async into pinned memory; the send-to-worker is deferred one layer, so the
# pipeline is depth-2 and needs 2-slot rings for the snapshot + pinned + event so
# a slot is fully consumed before it is reused. _PENDING_SEND holds the in-flight
# (async-D2H'd, not-yet-sent) plan; _PROC_PENDING (above) holds the sent one.
_LSERVE_LRU_PROC_PENDING_SEND: dict[str, object] | None = None
_LSERVE_LRU_ASYNC_COUNTER: int = 0
_LSERVE_LRU_ASYNC_SNAP_RING: list = [None, None]
_LSERVE_LRU_ASYNC_SNAP_NBYTES: list = [0, 0]
_LSERVE_LRU_ASYNC_PINNED_RING: list = [None, None]
_LSERVE_LRU_ASYNC_EVENT_RING: list = [None, None]

# Diagnostic counters for ③ seed dedup (how many per-layer seeds decode actually
# sends to the worker vs skips because base is unchanged). Surfaced on every LRU
# install metrics record so the effectiveness is readable from the jsonl (no
# reliance on log-line thresholds / which process's log captures it).
_LSERVE_SEED_SENT: int = 0
_LSERVE_SEED_SKIPPED: int = 0


def _note_lru_seed_decision(skipped: bool) -> None:
    """Record one seed send/skip decision (process-mode ③ dedup diagnostics)."""
    global _LSERVE_SEED_SENT, _LSERVE_SEED_SKIPPED
    if skipped:
        _LSERVE_SEED_SKIPPED += 1
    else:
        _LSERVE_SEED_SENT += 1


def _get_lru_snap_buf(nbytes: int, device: torch.device) -> "torch.Tensor":
    """Return a device byte buffer >= nbytes (grown/realloced as needed)."""
    global _LSERVE_LRU_SNAP_BUF, _LSERVE_LRU_SNAP_NBYTES
    if (
        _LSERVE_LRU_SNAP_BUF is None
        or _LSERVE_LRU_SNAP_NBYTES < nbytes
        or _LSERVE_LRU_SNAP_BUF.device != device
    ):
        _LSERVE_LRU_SNAP_BUF = torch.empty(
            nbytes, dtype=torch.uint8, device=device
        )
        _LSERVE_LRU_SNAP_NBYTES = nbytes
    return _LSERVE_LRU_SNAP_BUF


def _get_lru_snap_buf_slot(
    nbytes: int, device: torch.device, slot: int
) -> "torch.Tensor":
    """Return the ring-slot device snapshot buffer >= nbytes (async-send mode)."""
    global _LSERVE_LRU_ASYNC_SNAP_RING, _LSERVE_LRU_ASYNC_SNAP_NBYTES
    buf = _LSERVE_LRU_ASYNC_SNAP_RING[slot]
    if (
        buf is None
        or _LSERVE_LRU_ASYNC_SNAP_NBYTES[slot] < nbytes
        or buf.device != device
    ):
        buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
        _LSERVE_LRU_ASYNC_SNAP_RING[slot] = buf
        _LSERVE_LRU_ASYNC_SNAP_NBYTES[slot] = nbytes
    return _LSERVE_LRU_ASYNC_SNAP_RING[slot]


def _get_lru_pinned_slot(numel: int, slot: int) -> "torch.Tensor":
    """Return the ring-slot pinned host int64 buffer >= numel (async-send mode)."""
    global _LSERVE_LRU_ASYNC_PINNED_RING
    buf = _LSERVE_LRU_ASYNC_PINNED_RING[slot]
    if buf is None or buf.numel() < numel:
        buf = torch.empty(numel, dtype=torch.int64, pin_memory=True)
        _LSERVE_LRU_ASYNC_PINNED_RING[slot] = buf
    return _LSERVE_LRU_ASYNC_PINNED_RING[slot]


def _get_lru_event_slot(slot: int) -> "torch.cuda.Event":
    """Return the ring-slot CUDA event marking that slot's D2H completed."""
    global _LSERVE_LRU_ASYNC_EVENT_RING
    if _LSERVE_LRU_ASYNC_EVENT_RING[slot] is None:
        _LSERVE_LRU_ASYNC_EVENT_RING[slot] = torch.cuda.Event()
    return _LSERVE_LRU_ASYNC_EVENT_RING[slot]


def _snapshot_lru_staging_into(
    staging_base_ptr: int,
    dst_buf: "torch.Tensor",
    nbytes: int,
    device: torch.device,
    stream_ptr: int,
) -> int:
    """Async D2D copy staging -> ``dst_buf`` (a specific ring slot). Returns the
    dst device pointer, or 0 on failure. Same layout as staging so the plan's
    ``staging_indices`` still index correctly."""
    if staging_base_ptr <= 0 or nbytes <= 0 or device.type != "cuda":
        return 0
    memcpy = _get_lserve_lru_cuda_memcpy_async()
    if memcpy is None:
        return 0
    dst = int(dst_buf.data_ptr())
    ret = memcpy(
        ctypes.c_void_p(dst),
        ctypes.c_void_p(int(staging_base_ptr)),
        ctypes.c_size_t(int(nbytes)),
        ctypes.c_int(1),  # device-to-device
        ctypes.c_void_p(int(stream_ptr)),
    )
    if ret != 0:
        logger.warning("LServe LRU async snapshot copy failed: cuda_error=%d", ret)
        return 0
    return dst


def _snapshot_lru_staging(
    staging_base_ptr: int,
    nbytes: int,
    device: torch.device,
    stream_ptr: int,
) -> int:
    """D2D-copy the fetched staging region into a decode-owned buffer.

    Returns the snapshot device pointer (same page layout as staging, so plan
    ``staging_indices`` still index correctly), or 0 on failure.
    """
    if staging_base_ptr <= 0 or nbytes <= 0 or device.type != "cuda":
        return 0
    memcpy = _get_lserve_lru_cuda_memcpy_async()
    if memcpy is None:
        return 0
    buf = _get_lru_snap_buf(nbytes, device)
    dst = int(buf.data_ptr())
    ret = memcpy(
        ctypes.c_void_p(dst),
        ctypes.c_void_p(int(staging_base_ptr)),
        ctypes.c_size_t(int(nbytes)),
        ctypes.c_int(1),  # device-to-device (matches copy_unified_kv_...)
        ctypes.c_void_p(int(stream_ptr)),
    )
    if ret != 0:
        logger.warning("LServe LRU snapshot copy failed: cuda_error=%d", ret)
        return 0
    return dst


def _flush_pending_lru_send() -> None:
    """Async-send phase 2: send the previous layer's async-D2H'd plan to the worker.

    Called at the next PK fetch's top (after ``_apply_pending``). By now the async
    D2H issued at the previous layer's submit has (almost always) completed, so
    ``event.synchronize()`` is ~free; we then hand the packed inputs to the worker
    and promote this record to ``_LSERVE_LRU_PROC_PENDING`` (collected+applied one
    layer later). No-op unless async-send is on / nothing is pending.
    """
    global _LSERVE_LRU_PROC_PENDING_SEND, _LSERVE_LRU_PROC_PENDING
    ps = _LSERVE_LRU_PROC_PENDING_SEND
    _LSERVE_LRU_PROC_PENDING_SEND = None
    if ps is None:
        return
    try:
        # Wait until the plan-input D2H finished (normally already done -> ~0).
        cast(torch.cuda.Event, ps["event"]).synchronize()
        pinned = cast(torch.Tensor, ps["pinned"])
        n = int(cast(int, ps["n"]))
        plan_msg = cast(dict, ps["plan_msg"])
        plan_msg["packed"] = pinned[:n]
        worker = ps["worker"]
        if not worker.send_plan_request(plan_msg):  # type: ignore[attr-defined]
            return
        _LSERVE_LRU_PROC_PENDING = {
            "snap_ptr": ps["snap_ptr"],
            "page_stride": ps["page_stride"],
            "base_k_ptr": ps["base_k_ptr"],
            "device": ps["device"],
            "request_ids": ps["request_ids"],
            "layer_name": ps["layer_name"],
            "group_idx": ps["group_idx"],
            "layer_idx": ps["layer_idx"],
        }
    except Exception:
        logger.warning(
            "LServe LRU async-send flush failed; dropping this install.",
            exc_info=True,
        )


def _apply_pending_lru_install_process() -> None:
    """Collect the in-flight plan and execute decode's part: the snapshot->KV copy.

    Plan B (bookless decode): the LRU book lives only in the worker, which has
    already committed this plan on its authoritative ``g_lru_states`` and
    published the resulting logical_to_block deviation to decode's overlay pipe.
    So decode no longer commits here -- it only performs the GPU copy (which needs
    target_block_ids/staging_indices from the plan) and records metrics. The
    ``collect_plan`` wait is inherent (the copy depends on the plan) and is
    unchanged by moving the book to the worker. No-op when nothing is pending.
    """
    global _LSERVE_LRU_PROC_PENDING
    pending = _LSERVE_LRU_PROC_PENDING
    _LSERVE_LRU_PROC_PENDING = None
    if pending is None:
        return
    from vllm.v1.attention.backends.lserve_lru_install_process_worker import (
        get_lru_install_process_worker,
    )

    worker = get_lru_install_process_worker()
    plan = worker.collect_plan()
    if plan is None:
        return
    target_block_ids = plan["target_block_ids"]  # plain list[int] (worker trims + tolist)
    staging_indices = plan["staging_indices"]     # plain list[int]
    installed = len(target_block_ids)
    device = cast(torch.device, pending["device"])
    copied = True
    if (
        installed > 0
        and int(cast(int, pending["base_k_ptr"])) > 0
        and int(cast(int, pending["snap_ptr"])) > 0
    ):
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        copied = copy_unified_kv_staging_pages_to_blocks(
            staging_base_ptr=int(cast(int, pending["snap_ptr"])),
            page_stride=int(cast(int, pending["page_stride"])),
            target_block_ids=target_block_ids,
            staging_indices=staging_indices,
            base_k_ptr=int(cast(int, pending["base_k_ptr"])),
            device=device,
            stream_ptr=stream_ptr,
        )
        if not copied:
            logger.warning(
                "LServe LRU process install: snapshot->KV copy failed "
                "(%d pages, layer=%s).",
                installed,
                pending["layer_name"],
            )

    # NOTE (Plan B): no lru_commit_installs_cpu here. The worker owns the book
    # and already committed + published this install; decode's overlay map picks
    # it up from the publish pipe at the next block-table build.

    if _lserve_pk_fire_and_wait_metrics_enabled():
        _record_lserve_pk_lru_metrics({
            "event": "lserve_pk_lru_install",
            "layer": pending["layer_name"],
            "layer_idx": pending["layer_idx"],
            "group_idx": pending["group_idx"],
            "installed_pages": installed if copied else 0,
            "copy_failed_pages": 0 if copied else installed,
            "install_mode": "process_async_bookless",
            # Pure worker-side planning+commit time (µs), so the metrics file can
            # separate plan *compute* from the collect_plan transfer/queue wait.
            "plan_compute_us": plan.get("plan_compute_us"),
            # Worker's post-plan get_block_rows re-run time (µs); large => the
            # re-run (Plan B 1-step-latency device) is what serializes ahead of
            # the next plan and fills collect_plan's residual wait.
            "postplan_us": plan.get("postplan_us"),
            # Split of the collect_plan wait inside _recv (µs): "poll" is the
            # blocking wait for the worker to have data ready (round-trip +
            # cross-process wakeup + worker compute/queue); "recv" is the pickle/
            # transport of the (trimmed) response. Compare collect_poll_us against
            # plan_compute_us: the gap is the round-trip/wakeup/queue overhead,
            # not the planning itself. ready_immediately=True means the response
            # was already in the pipe on arrival (overlap fully hid the wait).
            "collect_poll_us": plan.get("collect_poll_us"),
            "collect_recv_us": plan.get("collect_recv_us"),
            "collect_ready_immediately": plan.get("collect_ready_immediately"),
            # ③ seed dedup running totals (cumulative across the run): how many
            # per-layer seeds were sent to the worker vs skipped (base unchanged).
            "seed_sent": _LSERVE_SEED_SENT,
            "seed_skipped": _LSERVE_SEED_SKIPPED,
        })


def run_pk_lru_install_core(
    *,
    layer_idx: int,
    layer_position: int,
    layer_name: str,
    retrieval_group_idx: int | None,
    req_ids: list[str] | None,
    max_seq_len: int,
    num_rows: int,
    max_table_len: int,
    block_table_ndim: int,
    device: torch.device,
    row_request_indices: list[int],
    retrieval_context_lens: torch.Tensor,
    remote_page_table: torch.Tensor,
    remote_page_counts: torch.Tensor,
    staging_base_ptr: int,
    base_k_ptr: int,
    page_stride: int,
    stream_ptr: int,
    request_tag: int | None = None,
    pk_miss_count: int | None = None,
    remote_page_ids: torch.Tensor | None = None,
    local_page_ids: torch.Tensor | None = None,
    local_page_counts: torch.Tensor | None = None,
) -> dict[str, object]:
    """Install PK/TMA-fetched staging pages into LRU-selected local blocks.

    This is the shared body used by the main-process thread/inline path and by
    the background install *process*. All tensor inputs are consumed as CPU
    tensors by the C++ planner; ``base_k_ptr``/``staging_base_ptr`` are device
    pointers and ``stream_ptr`` is the CUDA stream to copy on. Returns a small
    summary dict (counts / skip_reason) for the caller to log or ack.
    """
    base_record: dict[str, object] = {
        "event": "lserve_pk_lru_install",
        "layer": layer_name,
        "layer_idx": layer_idx,
        "layer_position": layer_position,
        "request_tag": request_tag,
        "pk_miss_count": pk_miss_count,
        "timestep": max_seq_len,
    }
    if retrieval_group_idx is not None:
        base_record["group_idx"] = retrieval_group_idx

    def record_lru_event(
        skip_reason: str | None = None,
        **extra: object,
    ) -> None:
        record = dict(base_record)
        if skip_reason is not None:
            record["skip_reason"] = skip_reason
        record.update(extra)
        _record_lserve_pk_lru_metrics(record)

    if not is_lserve_unified_kv_lru_enabled():
        record_lru_event("lru_disabled")
        return {"skip_reason": "lru_disabled"}
    if req_ids is None or retrieval_group_idx is None:
        record_lru_event("missing_request_metadata")
        return {"skip_reason": "missing_request_metadata"}
    if block_table_ndim != 2:
        record_lru_event(
            "invalid_block_table",
            block_table_ndim=int(block_table_ndim),
        )
        return {"skip_reason": "invalid_block_table"}
    if remote_page_table.numel() == 0:
        record_lru_event("empty_remote_page_table")
        return {"skip_reason": "empty_remote_page_table"}

    if num_rows == 0:
        record_lru_event("no_rows")
        return {"skip_reason": "no_rows"}
    table_device = device
    if max_table_len <= 0:
        record_lru_event("empty_block_table")
        return {"skip_reason": "empty_block_table"}

    if (
        remote_page_ids is None
        or local_page_ids is None
        or local_page_counts is None
    ):
        raise RuntimeError(
            "LServe PK/TMA C++ LRU install requires compact LRU inputs. "
            "Rebuild lserve_tma_fetch with "
            "launch_build_remote_page_table_with_lru_inputs."
        )

    from vllm.v1.attention.backends.lserve_tma_fetch import (
        lru_commit_installs_cpu,
        lru_plan_installs_from_compact_cpu,
    )

    metrics_enabled = _lserve_pk_fire_and_wait_metrics_enabled()
    row_request_tensor = torch.tensor(
        row_request_indices[:num_rows],
        dtype=torch.int64,
    )
    request_ids = [str(request_id) for request_id in req_ids]
    plan = lru_plan_installs_from_compact_cpu(
        request_ids=request_ids,
        layer_name=layer_name,
        group_idx=retrieval_group_idx,
        row_request_indices=row_request_tensor,
        context_lens=retrieval_context_lens[:num_rows],
        remote_page_ids=remote_page_ids[:num_rows],
        remote_page_table=remote_page_table[:num_rows],
        remote_page_counts=remote_page_counts[:num_rows],
        local_page_ids=local_page_ids[:num_rows],
        local_page_counts=local_page_counts[:num_rows],
        fallback_access_step=max_seq_len,
        include_details=metrics_enabled,
    )

    request_indices = plan["request_indices"].tolist()
    request_offsets = plan["request_offsets"].tolist()
    access_steps = plan["access_steps"].tolist()
    selected_counts = plan["selected_counts"].tolist()
    remote_counts = plan["remote_counts"].tolist()
    fallback_counts = plan["fallback_counts"].tolist()
    no_plan_counts = plan["no_plan_counts"].tolist()
    logical_page_ids = plan["logical_page_ids"]
    target_block_ids = plan["target_block_ids"]
    victim_page_ids = plan["victim_page_ids"]
    staging_indices = plan["staging_indices"]
    request_success = [0] * len(request_indices)

    request_records: list[dict[str, object]] = [] if metrics_enabled else []
    total_remote_pages = 0
    total_planned_installs = 0
    total_installed_pages = 0
    total_evicted_pages = 0
    total_fallback_pages = 0
    total_no_plan_pages = 0
    total_copy_failed_pages = 0
    total_selected_pages = 0

    selected_offsets = (
        plan["selected_offsets"].tolist() if metrics_enabled else []
    )
    selected_page_details = (
        plan["selected_page_ids"].tolist() if metrics_enabled else []
    )
    miss_offsets = plan["miss_offsets"].tolist() if metrics_enabled else []
    miss_page_details = plan["miss_page_ids"].tolist() if metrics_enabled else []
    fallback_offsets = (
        plan["fallback_offsets"].tolist() if metrics_enabled else []
    )
    fallback_page_details = (
        plan["fallback_page_ids"].tolist() if metrics_enabled else []
    )

    for plan_idx, req_idx in enumerate(request_indices):
        begin = int(request_offsets[plan_idx])
        end = int(request_offsets[plan_idx + 1])
        install_count = max(0, end - begin)
        selected_page_count = int(selected_counts[plan_idx])
        remote_page_count = int(remote_counts[plan_idx])
        fallback_page_count = int(fallback_counts[plan_idx])
        no_plan_page_count = int(no_plan_counts[plan_idx])
        total_remote_pages += remote_page_count
        total_fallback_pages += fallback_page_count
        total_selected_pages += selected_page_count
        total_no_plan_pages += no_plan_page_count

        request_record: dict[str, object] | None = None
        if metrics_enabled:
            selected_pages = selected_page_details[
                selected_offsets[plan_idx]:selected_offsets[plan_idx + 1]
            ]
            miss_pages = miss_page_details[
                miss_offsets[plan_idx]:miss_offsets[plan_idx + 1]
            ]
            fallback_pages = fallback_page_details[
                fallback_offsets[plan_idx]:fallback_offsets[plan_idx + 1]
            ]
            request_record = {
                "request_id": req_ids[int(req_idx)],
                "access_step": int(access_steps[plan_idx]),
                "selected_pages": selected_pages,
                "selected_pages_count": selected_page_count,
                "remote_pages": miss_pages,
                "remote_pages_count": remote_page_count,
                "miss_rate": (
                    float(remote_page_count) / float(selected_page_count)
                    if selected_page_count > 0
                    else 0.0
                ),
                "planned_install_pages": logical_page_ids[begin:end].tolist(),
                "fallback_pages": fallback_pages,
                "target_block_ids": target_block_ids[begin:end].tolist(),
                "victim_logical_page_ids": victim_page_ids[begin:end].tolist(),
                "staging_indices": staging_indices[begin:end].tolist(),
            }

        if install_count == 0:
            if request_record is not None:
                request_record["copied"] = False
                request_record["committed"] = False
                request_record["skip_reason"] = "no_lru_victim"
                request_records.append(request_record)
            continue

        total_planned_installs += install_count
        copied = copy_unified_kv_staging_pages_to_blocks(
            staging_base_ptr=staging_base_ptr,
            page_stride=page_stride,
            # Pass the CPU int64 tensor slices directly (no .tolist()): the C++
            # from_tensor entry reads them without a Python-side rebuild.
            target_block_ids=target_block_ids[begin:end],
            staging_indices=staging_indices[begin:end],
            base_k_ptr=base_k_ptr,
            device=table_device,
            stream_ptr=stream_ptr,
        )
        if request_record is not None:
            request_record["copied"] = bool(copied)
        if not copied:
            total_copy_failed_pages += install_count
            if request_record is not None:
                request_record["committed"] = False
                request_record["skip_reason"] = "copy_failed"
                request_records.append(request_record)
            continue
        request_success[plan_idx] = 1
        total_installed_pages += install_count
        total_evicted_pages += install_count
        if request_record is not None:
            request_record["committed"] = True
            request_records.append(request_record)

    if request_indices:
        lru_commit_installs_cpu(
            request_ids=request_ids,
            layer_name=layer_name,
            group_idx=retrieval_group_idx,
            plan=plan,
            request_success_mask=torch.tensor(
                request_success,
                dtype=torch.int64,
            ),
        )

    if metrics_enabled:
        record_lru_event(
            None,
            num_rows=num_rows,
            selected_pages=total_selected_pages,
            remote_pages=total_remote_pages,
            miss_rate=(
                float(total_remote_pages) / float(total_selected_pages)
                if total_selected_pages > 0
                else 0.0
            ),
            planned_installs=total_planned_installs,
            installed_pages=total_installed_pages,
            evicted_pages=total_evicted_pages,
            fallback_pages=total_fallback_pages,
            no_plan_pages=total_no_plan_pages,
            copy_failed_pages=total_copy_failed_pages,
            requests=request_records,
            staging_base_ptr=int(staging_base_ptr),
            page_stride=int(page_stride),
        )

    return {
        "num_rows": num_rows,
        "planned_installs": total_planned_installs,
        "installed_pages": total_installed_pages,
        "evicted_pages": total_evicted_pages,
        "copy_failed_pages": total_copy_failed_pages,
        "remote_pages": total_remote_pages,
    }


def _launch_lserve_pk_fire_and_wait_and_record(
    ext: object,
    request_tag: int,
    timeout_iters: int = 10000000,
    selected_page_count: int | None = None,
    diagnostics: dict[str, object] | None = None,
) -> tuple[int, int, int]:
    if _lserve_pk_fire_and_wait_metrics_enabled():
        fire_wait_start = torch.cuda.Event(enable_timing=True)
        fire_wait_end = torch.cuda.Event(enable_timing=True)
        fire_wait_start.record()
        ext.launch_fire_and_wait(request_tag, timeout_iters)
        fire_wait_end.record()
        torch.cuda.synchronize()
        error_code, last_tag = ext.get_fetch_status()
        miss_count = int(ext.get_total_miss_count())
        _record_lserve_pk_fire_and_wait_timing(
            elapsed_ms=fire_wait_start.elapsed_time(fire_wait_end),
            miss_page_num=miss_count,
            selected_page_num=selected_page_count,
            diagnostics=diagnostics,
        )
        return int(error_code), int(last_tag), miss_count

    ext.launch_fire_and_wait(request_tag, timeout_iters)
    error_code, last_tag = ext.get_fetch_status()
    miss_count = int(ext.get_total_miss_count())
    return int(error_code), int(last_tag), miss_count


def _report_lserve_page_size_once(
    *,
    tokens_per_block: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: Literal["int4", "int8"],
    kv_quant_granularity: LServeKVQuantGranularity,
    sparse_decode_mode: LServeSparseDecodeMode,
    sub_chunk_size: int,
) -> None:
    """
    在模型初始化期间仅记录一次本地 worker 的 LServe 页面大小。
    
    通过全局标志确保跨多次调用只打印一次日志。分别计算 retrieval 和 streaming
    两种缓存模式的页大小，并输出其字节数、KiB 换算值及相关配置参数。
    
    Args:
        tokens_per_block (int): 每个 KV 页的 token 数（页大小）。
        num_kv_heads (int): KV 头数。
        head_dim (int): 每个头的维度。
        kv_dtype (Literal["int4", "int8"]): KV 缓存的量化数据类型。
        kv_quant_granularity (LServeKVQuantGranularity): KV 量化的粒度。
        sparse_decode_mode (LServeSparseDecodeMode): 稀疏解码模式。
        sub_chunk_size (int): 每个 block 的子 chunk 数。
    
    Returns:
        None
    """
    """Log the local-worker LServe page size once during model init."""
    global _LSERVE_PAGE_SIZE_LOGGED
    with _LSERVE_PAGE_SIZE_LOG_LOCK:
        if _LSERVE_PAGE_SIZE_LOGGED:
            return
        _LSERVE_PAGE_SIZE_LOGGED = True

    retrieval_page_bytes = compute_kv_block_bytes(
        block_size=tokens_per_block,
        num_heads=num_kv_heads,
        head_dim=head_dim,
        kv_dtype=kv_dtype,
        kv_quant_granularity=kv_quant_granularity,
        cache_mode="retrieval",
        sparse_decode_mode=sparse_decode_mode,
        sub_chunk_per_block=sub_chunk_size,
    )
    streaming_page_bytes = compute_kv_block_bytes(
        block_size=tokens_per_block,
        num_heads=num_kv_heads,
        head_dim=head_dim,
        kv_dtype=kv_dtype,
        kv_quant_granularity=kv_quant_granularity,
        cache_mode="streaming",
        sparse_decode_mode=sparse_decode_mode,
        sub_chunk_per_block=sub_chunk_size,
    )
    logger.info(
        "LServe page size: tokens_per_page=%d retrieval_page_bytes=%d "
        "(%.2f KiB) streaming_page_bytes=%d (%.2f KiB) "
        "num_kv_heads=%d head_dim=%d kv_dtype=%s kv_quant_granularity=%s "
        "sparse_decode_mode=%s sub_chunk_size=%d",
        tokens_per_block,
        retrieval_page_bytes,
        retrieval_page_bytes / 1024.0,
        streaming_page_bytes,
        streaming_page_bytes / 1024.0,
        num_kv_heads,
        head_dim,
        kv_dtype,
        kv_quant_granularity,
        sparse_decode_mode,
        sub_chunk_size,
    )


def _lserve_debug_enabled() -> bool:
    """Return whether LServe runtime debug logging is enabled."""
    value = os.environ.get("LSERVE_RUNTIME_DEBUG", "")
    return value.lower() in {"1", "true", "yes", "on"}


def _lserve_legacy_pointer_component_enabled(component: str) -> bool:
    """Return whether one LServe component should use legacy pointer tables."""
    if os.environ.get("LSERVE_USE_LEGACY_POINTER_TABLE", "0") == "1":
        return True
    value = os.environ.get("LSERVE_LEGACY_POINTER_COMPONENTS", "")
    components = {
        item.strip().lower()
        for item in value.replace("+", ",").split(",")
        if item.strip()
    }
    return "all" in components or component.lower() in components


_LSERVE_UNIFIED_KV_FETCH_MODE_CACHE: str | None = None


def _lserve_unified_kv_fetch_mode() -> str:
    """Return the active Unified KV fetch mode: 'disabled', 'host', or 'tma'.

    Memoized: the env vars are process-constant and this is read on the per-layer
    decode path (e.g. by _maybe_fetch_unified_kv_selector_stats), so the repeated
    os.environ lookups showed up in traces.
    """
    global _LSERVE_UNIFIED_KV_FETCH_MODE_CACHE
    if _LSERVE_UNIFIED_KV_FETCH_MODE_CACHE is None:
        if not is_lserve_unified_kv_enabled():
            _LSERVE_UNIFIED_KV_FETCH_MODE_CACHE = "disabled"
        else:
            _LSERVE_UNIFIED_KV_FETCH_MODE_CACHE = os.environ.get(
                "LSERVE_UNIFIED_KV_FETCH_MODE", "host"
            ).lower()
    return _LSERVE_UNIFIED_KV_FETCH_MODE_CACHE


_LSERVE_KV_SELECTOR_FUSED_AVAILABLE: bool | None = None


def _lserve_unified_kv_selector_fused_available() -> bool:
    """Whether to use the fused ``build_selector_stats_table_fused`` kernel.

    Gated by ``LSERVE_UNIFIED_KV_SELECTOR_FUSED`` (default ON); set =0 to force the
    legacy aten arithmetic + separate pointer-table build for an A/B ``identical``
    对拍. Requires the rebuilt lserve_tma_fetch extension (falls back to the aten
    path if the symbol is missing). Memoized (per-layer hot path).
    """
    global _LSERVE_KV_SELECTOR_FUSED_AVAILABLE
    if _LSERVE_KV_SELECTOR_FUSED_AVAILABLE is None:
        enabled = os.environ.get(
            "LSERVE_UNIFIED_KV_SELECTOR_FUSED", "1"
        ).strip().lower() in {"1", "true", "yes", "on"}
        if not enabled:
            _LSERVE_KV_SELECTOR_FUSED_AVAILABLE = False
        else:
            try:
                from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension
                ext = _load_extension()
                _LSERVE_KV_SELECTOR_FUSED_AVAILABLE = (
                    ext is not None
                    and hasattr(ext, "build_selector_stats_table_from_reqs")
                )
            except Exception:
                _LSERVE_KV_SELECTOR_FUSED_AVAILABLE = False
    return _LSERVE_KV_SELECTOR_FUSED_AVAILABLE


def _lserve_unified_kv_attention_fetch_enabled() -> bool:
    """Return whether attention may fetch remote Unified KV pages."""
    return _lserve_unified_kv_fetch_mode() in ("host", "tma")


def _lserve_unified_kv_metrics_enabled() -> bool:
    """Return whether Unified KV miss/fetch metrics should be written."""
    value = os.environ.get("LSERVE_UNIFIED_KV_RECORD_METRICS", "")
    if value.lower() in {"1", "true", "yes", "on"}:
        return True
    return bool(
        os.environ.get("LSERVE_UNIFIED_KV_MISS_RATE_FILE")
        or os.environ.get("LSERVE_UNIFIED_KV_MISS_RATE_LOG_PATH")
        or os.environ.get("LSERVE_UNIFIED_KV_FETCH_LATENCY_FILE")
        or os.environ.get("LSERVE_UNIFIED_KV_FETCH_LATENCY_LOG_PATH")
    )


def _lserve_unified_kv_miss_rate_file() -> str:
    """Return the JSONL file for Unified KV miss-rate records."""
    return (
        os.environ.get("LSERVE_UNIFIED_KV_MISS_RATE_FILE")
        or os.environ.get("LSERVE_UNIFIED_KV_MISS_RATE_LOG_PATH")
        or "lserve_unified_kv_miss_rate.jsonl"
    )


def _lserve_unified_kv_fetch_latency_file() -> str:
    """Return the JSONL file for Unified KV remote-fetch timing records."""
    return (
        os.environ.get("LSERVE_UNIFIED_KV_FETCH_LATENCY_FILE")
        or os.environ.get("LSERVE_UNIFIED_KV_FETCH_LATENCY_LOG_PATH")
        or "lserve_unified_kv_fetch_latency.jsonl"
    )


def _append_lserve_unified_kv_metric(path: str, record: dict[str, object]) -> None:
    """Append one Unified KV metric record as JSONL."""
    if not _lserve_unified_kv_metrics_enabled():
        return
    try:
        expanded_path = os.path.abspath(os.path.expanduser(path))
        os.makedirs(os.path.dirname(expanded_path), exist_ok=True)
        record = dict(record)
        record.setdefault("schema_version", 1)
        record.setdefault("pid", os.getpid())
        record.setdefault("timestamp", time.time())
        line = json.dumps(record, sort_keys=True, separators=(",", ":"))
        with _LSERVE_UNIFIED_KV_METRIC_LOG_LOCK:
            with open(expanded_path, "a", encoding="utf-8") as metric_file:
                metric_file.write(line + "\n")
    except OSError:
        logger.warning(
            "Failed to append LServe Unified KV metric path=%s",
            path,
            exc_info=True,
        )


def _record_lserve_unified_kv_miss_rate(record: dict[str, object]) -> None:
    """Record one Unified KV miss-rate event."""
    _append_lserve_unified_kv_metric(
        _lserve_unified_kv_miss_rate_file(),
        record,
    )


def _record_lserve_unified_kv_fetch_latency(record: dict[str, object]) -> None:
    """Record one Unified KV remote-fetch timing event."""
    _append_lserve_unified_kv_metric(
        _lserve_unified_kv_fetch_latency_file(),
        record,
    )


def _lserve_debug_max_events() -> int:
    """Return the maximum number of debug events emitted per process."""
    value = os.environ.get("LSERVE_RUNTIME_DEBUG_MAX_EVENTS", "16")
    try:
        return max(1, int(value))
    except ValueError:
        return 16


def _lserve_debug_layer_filter() -> int | None:
    """Return the optional per-layer debug filter."""
    value = os.environ.get("LSERVE_RUNTIME_DEBUG_LAYER")
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        logger.warning(
            "Ignoring invalid LSERVE_RUNTIME_DEBUG_LAYER=%r; expected an int.",
            value,
        )
        return None


def _lserve_parse_int_set(value: str | None) -> set[int] | None:
    """Parse comma-separated integers; return None when unset or invalid."""
    if value is None or value.strip() == "":
        return None
    result: set[int] = set()
    try:
        for item in value.replace("+", ",").split(","):
            item = item.strip()
            if item:
                result.add(int(item))
    except ValueError:
        logger.warning("Ignoring invalid integer list %r.", value)
        return None
    return result


def _lserve_unified_kv_debug_compare_enabled() -> bool:
    """Return whether phase4/baseline comparison logs are enabled."""
    value = os.environ.get("LSERVE_UNIFIED_KV_DEBUG_COMPARE", "")
    return value.lower() in {"1", "true", "yes", "on"}


def _lserve_unified_kv_debug_layers() -> set[int] | None:
    """Return optional layer filters for phase4 comparison logs."""
    layers = _lserve_parse_int_set(os.environ.get("LSERVE_UNIFIED_KV_DEBUG_LAYERS"))
    if layers is not None:
        return layers
    layer = _lserve_debug_layer_filter()
    return None if layer is None else {layer}


def _lserve_unified_kv_debug_timesteps() -> set[int] | None:
    """Return optional timestep filters for phase4 comparison logs."""
    return _lserve_parse_int_set(os.environ.get("LSERVE_UNIFIED_KV_DEBUG_TIMESTEPS"))


def _lserve_unified_kv_debug_row() -> int:
    """Return row index to sample in phase4 comparison logs."""
    value = os.environ.get("LSERVE_UNIFIED_KV_DEBUG_ROW", "0")
    try:
        return max(0, int(value))
    except ValueError:
        logger.warning(
            "Ignoring invalid LSERVE_UNIFIED_KV_DEBUG_ROW=%r; using 0.",
            value,
        )
        return 0


def _lserve_unified_kv_debug_max_events() -> int:
    """Return maximum phase4 comparison events emitted per decode object."""
    value = os.environ.get(
        "LSERVE_UNIFIED_KV_DEBUG_MAX_EVENTS",
        os.environ.get("LSERVE_RUNTIME_DEBUG_MAX_EVENTS", "64"),
    )
    try:
        return max(1, int(value))
    except ValueError:
        return 64


def _lserve_pd_skip_prompt_extend_attention() -> bool:
    """Return whether P/D prompt-extend should skip synthetic D recomputation."""
    if not has_kv_transfer_group():
        return False
    kv_connector = get_kv_transfer_group()
    return not bool(getattr(kv_connector, "is_producer", False))


def _lserve_cudagraph_unsafe_env_enabled() -> bool:
    """Return whether debug or legacy LServe paths make CUDA graphs unsafe."""
    unsafe_env_names = (
        "LSERVE_RUNTIME_DEBUG",
        "LSERVE_LOGIT_DEBUG",
        "LSERVE_DECODE_LOGIT_DEBUG",
        "LSERVE_HIDDEN_DEBUG",
        "LSERVE_COMPARE_POINTER_TABLES",
        "LSERVE_USE_LEGACY_POINTER_TABLE",
        "LSERVE_UNIFIED_KV_RECORD_METRICS",
        "LSERVE_UNIFIED_KV_DEBUG_COMPARE",
        "LSERVE_UNIFIED_KV_MISS_RATE_FILE",
        "LSERVE_UNIFIED_KV_MISS_RATE_LOG_PATH",
        "LSERVE_UNIFIED_KV_FETCH_LATENCY_FILE",
        "LSERVE_UNIFIED_KV_FETCH_LATENCY_LOG_PATH",
        "LSERVE_PK_FIRE_AND_WAIT_RECORD_METRICS",
    )
    for env_name in unsafe_env_names:
        if os.environ.get(env_name, "").lower() in {"1", "true", "yes", "on"}:
            return True
    return bool(
        os.environ.get("LSERVE_LEGACY_POINTER_COMPONENTS", "")
        or os.environ.get("LSERVE_UNIFIED_KV_MISS_RATE_FILE")
        or os.environ.get("LSERVE_UNIFIED_KV_MISS_RATE_LOG_PATH")
        or os.environ.get("LSERVE_UNIFIED_KV_FETCH_LATENCY_FILE")
        or os.environ.get("LSERVE_UNIFIED_KV_FETCH_LATENCY_LOG_PATH")
    )


def _summarize_tensor(
    tensor: torch.Tensor | None,
    *,
    limit: int = 8,
) -> str:
    """Return a compact summary string for a small tensor prefix."""
    if tensor is None:
        return "None"
    flat = tensor.detach().cpu().reshape(-1)
    prefix = flat[:limit].tolist()
    suffix = "..." if flat.numel() > limit else ""
    return (
        f"shape={tuple(tensor.shape)}, dtype={tensor.dtype}, "
        f"device={tensor.device}, values={prefix}{suffix}"
    )


def _summarize_block_table(
    table: torch.Tensor | None,
    *,
    limit: int = 8,
) -> str:
    """Return a compact summary of a LServe block or pointer table."""
    if table is None:
        return "None"
    if table.ndim == 3:
        k_prefix = table[0, 0, : min(limit, table.shape[-1])].detach().cpu().tolist()
        v_prefix = table[0, 1, : min(limit, table.shape[-1])].detach().cpu().tolist()
        return (
            f"shape={tuple(table.shape)}, dtype={table.dtype}, device={table.device}, "
            f"k_ptrs={k_prefix}, v_ptrs={v_prefix}"
        )
    prefix = table.reshape(-1)[:limit].detach().cpu().tolist()
    suffix = "..." if table.numel() > limit else ""
    return (
        f"shape={tuple(table.shape)}, dtype={table.dtype}, device={table.device}, "
        f"values={prefix}{suffix}"
    )


def _lserve_rope_debug_enabled() -> bool:
    """Return whether RoPE reference-vs-fused comparison is enabled."""
    value = os.environ.get("LSERVE_RUNTIME_DEBUG_ROPE", "")
    return value.lower() in {"1", "true", "yes", "on"}


def _lserve_kv_debug_enabled() -> bool:
    """Return whether KV-cache readback debugging is enabled."""
    value = os.environ.get("LSERVE_RUNTIME_DEBUG_KV", "")
    return value.lower() in {"1", "true", "yes", "on"}


def _lserve_kv_debug_block() -> int | None:
    """Return the optional retrieval block index to scan during KV debug."""
    value = os.environ.get("LSERVE_RUNTIME_DEBUG_KV_BLOCK")
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        logger.warning(
            "Ignoring invalid LSERVE_RUNTIME_DEBUG_KV_BLOCK=%r; expected an int.",
            value,
        )
        return None


def _lserve_selector_debug_enabled() -> bool:
    """Return whether selector-side pointer/stat snapshots are enabled."""
    value = os.environ.get("LSERVE_RUNTIME_DEBUG_SELECTOR", "")
    return value.lower() in {"1", "true", "yes", "on"}


def _lserve_recompute_debug_enabled() -> bool:
    """Return whether decode-side one-token prefill KV update debug is enabled."""
    value = os.environ.get("LSERVE_RUNTIME_DEBUG_RECOMPUTE", "")
    return value.lower() in {"1", "true", "yes", "on"}


_CUDA_MEMCPY_DEVICE_TO_HOST = 2
_CUDART = None


def _get_cudart() -> ctypes.CDLL | None:
    """Load libcudart lazily for small device-to-host debug copies."""
    global _CUDART
    if _CUDART is not None:
        return _CUDART
    library_name = ctypes.util.find_library("cudart")
    if library_name is None:
        return None
    cudart = ctypes.CDLL(library_name)
    cudart.cudaMemcpy.restype = ctypes.c_int
    cudart.cudaMemcpy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    _CUDART = cudart
    return cudart


def _cuda_copy_device_bytes(device_ptr: int, num_bytes: int) -> bytes:
    """Copy a small byte range from a CUDA device pointer into host memory."""
    cudart = _get_cudart()
    if cudart is None:
        raise RuntimeError("Could not load libcudart for LSERVE runtime KV debug.")
    host_buffer = (ctypes.c_ubyte * num_bytes)()
    status = cudart.cudaMemcpy(
        ctypes.cast(host_buffer, ctypes.c_void_p),
        ctypes.c_void_p(device_ptr),
        num_bytes,
        _CUDA_MEMCPY_DEVICE_TO_HOST,
    )
    if status != 0:
        raise RuntimeError(
            f"cudaMemcpy(device->host) failed with status {status} during LSERVE KV debug."
        )
    return bytes(host_buffer)


def _build_token_positions(
    attn_metadata: "LServeAttentionMetadata",
    *,
    device: torch.device,
) -> torch.Tensor:
    """Build per-token position ids for a packed prompt batch."""
    cu_seqlens = attn_metadata.cu_seqlens
    if cu_seqlens is None:
        cu_seqlens = attn_metadata.query_start_loc
    cu_seqlens = cu_seqlens.to(device=device, dtype=torch.int32)
    positions: list[torch.Tensor] = []
    for req_idx in range(cu_seqlens.numel() - 1):
        start = int(cu_seqlens[req_idx].item())
        end = int(cu_seqlens[req_idx + 1].item())
        seq_len = max(0, end - start)
        if seq_len > 0:
            positions.append(torch.arange(seq_len, device=device, dtype=torch.float32))
    if not positions:
        return torch.empty(0, device=device, dtype=torch.float32)
    return torch.cat(positions, dim=0)


def _rotate_half_neox(x: torch.Tensor) -> torch.Tensor:
    """Apply GPT-NeoX-style half-rotation to the last dimension."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rotate_half_interleaved(x: torch.Tensor) -> torch.Tensor:
    """Apply interleaved pairwise half-rotation to the last dimension."""
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    rotated = torch.stack((-x_odd, x_even), dim=-1)
    return rotated.flatten(start_dim=-2)


def _apply_reference_rope(
    x: torch.Tensor,
    *,
    positions: torch.Tensor,
    rotary_dim: int,
    rope_theta: float,
    neox_rotary_style: bool,
) -> torch.Tensor:
    """Apply a reference RoPE transform for debugging fused-kernel correctness."""
    if rotary_dim <= 0:
        return x.clone()
    rotary_dim = min(rotary_dim, x.shape[-1])
    x_fp32 = x.float()
    x_rot = x_fp32[..., :rotary_dim]
    x_pass = x_fp32[..., rotary_dim:]

    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, rotary_dim, 2, device=x.device, dtype=torch.float32)
            / rotary_dim)
    )
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(1)
    sin = emb.sin().unsqueeze(1)

    rotate_half = _rotate_half_neox if neox_rotary_style else _rotate_half_interleaved
    x_rot_out = (x_rot * cos) + (rotate_half(x_rot) * sin)
    return torch.cat((x_rot_out, x_pass), dim=-1).to(dtype=x.dtype)


def _compute_uint8_quant_params(values: np.ndarray) -> tuple[float, float]:
    """Compute uint8 scale/zero parameters matching the fused fine-grained K/V path."""
    v_max = float(values.max())
    v_min = float(values.min())
    denom = v_max - v_min
    if abs(denom) < 1e-12:
        return 1.0, 0.0
    scale = denom / 255.0
    zero = -255.0 * v_min / denom
    return scale, zero


def _quantize_uint8(values: np.ndarray, *, scale: float, zero: float) -> np.ndarray:
    """Quantize a float vector into uint8 using the fused kernel's affine form."""
    if abs(scale) < 1e-12:
        return np.zeros_like(values, dtype=np.uint8)
    quant = np.rint(values / scale + zero)
    quant = np.clip(quant, 0.0, 255.0)
    return quant.astype(np.uint8)


def _load_block_sparse_attention_kernels(
) -> tuple[bool, Callable[..., object] | None, Callable[..., object] | None]:
    """Load the optional block-sparse prefill kernels without hard dependency."""
    try:
        module = importlib.import_module("block_sparse_attn")
    except ImportError:
        return False, None, None
    return (
        True,
        cast(Callable[..., object], getattr(module, "block_streaming_attn_func")),
        cast(Callable[..., object], getattr(module, "token_streaming_attn_func")),
    )


HAS_BLOCK_SPARSE, block_streaming_attn_func, token_streaming_attn_func = (
    _load_block_sparse_attention_kernels()
)


class _LServeAttentionKernels(Protocol):
    """Protocol for the Task 12 decode-kernel wrapper surface."""

    def pure_dense_attention(self, *args: object) -> torch.Tensor: ...

    def fine_grained_dense_attention(self, *args: object) -> torch.Tensor: ...

    def fine_grained_sparse_attention(self, *args: object) -> torch.Tensor: ...

    def fine_grained_sparse_attention_with_lse(
        self,
        *args: object,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def fine_grained_remote_attention(
        self,
        *args: object,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def per_tensor_dense_attention(self, *args: object) -> torch.Tensor: ...

    def per_tensor_sparse_attention(self, *args: object) -> torch.Tensor: ...

    def page_selector(self, *args: object) -> torch.Tensor: ...

    def build_selector_stats_pointer_table(self, *args: object) -> torch.Tensor: ...


class _LServeContextKernels(Protocol):
    def apply_bias_rope_update_kv_cache_per_tensor(
        self,
        *args: object,
    ) -> None: ...

    def apply_bias_rope_update_kv_cache_fine_grained(
        self,
        *args: object,
    ) -> None: ...

    def paged_min_max_pool(self, *args: object) -> None: ...


@dataclass
class LServeAttentionMetadata(AttentionMetadata):
    """Per-batch metadata consumed by future LServe attention implementations."""

    num_reqs: int
    num_actual_tokens: int
    seq_lens: torch.Tensor
    max_seq_len: int
    query_start_loc: torch.Tensor
    is_prompt: bool
    is_single_token_prompt_extend: bool

    retrieval_block_tables: tuple[torch.Tensor, ...]
    streaming_block_tables: tuple[torch.Tensor, ...]
    legacy_retrieval_block_tables: tuple[torch.Tensor, ...] | None
    legacy_streaming_block_tables: tuple[torch.Tensor, ...] | None
    retrieval_context_lens: torch.Tensor
    streaming_context_lens: torch.Tensor
    retrieval_kv_layouts: tuple[tuple[int, int, int, int], ...]
    streaming_kv_layouts: tuple[tuple[int, int, int, int], ...]
    retrieval_stats_layouts: tuple[tuple[int, int], ...]
    head_mask_type: tuple[torch.Tensor, ...]
    retrieval_head_flags: tuple[torch.Tensor, ...]
    retrieval_head_indices: tuple[torch.Tensor, ...]
    head_rank_table: tuple[torch.Tensor, ...]
    num_retrieval_kv_heads: tuple[int, ...]
    num_streaming_kv_heads: tuple[int, ...]
    layer_indices: tuple[int, ...]
    layer_names: tuple[str, ...]
    max_retrieval_block_table_len: int
    max_streaming_block_table_len: int

    kv_page_indices: torch.Tensor | None = None
    cu_seqlens: torch.Tensor | None = None
    padding_offsets: torch.Tensor | None = None
    is_prefilling: torch.Tensor | None = None
    req_ids: tuple[str, ...] | None = None
    retrieval_group_idx: int | None = None


def _move_tensor(
    value: torch.Tensor | None,
    *,
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    """Move an optional tensor to the builder device with an optional dtype."""
    if value is None:
        return None
    return value.to(device=device, dtype=dtype or value.dtype)


def _pad_block_rows(
    rows: Sequence[Sequence[int]],
    *,
    device: torch.device,
) -> torch.Tensor:
    """Pad ragged block-table rows with ``-1`` to form a dense tensor."""
    max_len = max((len(row) for row in rows), default=0)
    table = torch.full((len(rows), max_len), -1, dtype=torch.int32, device=device)
    for row_idx, row in enumerate(rows):
        if row:
            table[row_idx, : len(row)] = torch.as_tensor(
                row, dtype=torch.int32, device=device
            )
    return table


def _normalize_block_table(
    block_table: LServeBlockTable,
    *,
    num_reqs: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize a block table into int32 ids or int64 pointer-table form."""
    if isinstance(block_table, torch.Tensor):
        if block_table.ndim == 3:
            if block_table.shape[1] != 2:
                raise ValueError(
                    "A 3D LServe pointer table must have shape [batch, 2, blocks]."
                )
            return block_table.to(device=device, dtype=torch.int64)
        if block_table.ndim == 2:
            return block_table.to(device=device, dtype=torch.int32)
        if block_table.ndim == 1:
            if num_reqs != 1:
                raise ValueError(
                    "A 1D LServe block table is only valid for single-request batches."
                )
            return block_table.unsqueeze(0).to(device=device, dtype=torch.int32)
        raise ValueError(
            f"Expected a 1D, 2D, or 3D LServe block-table tensor, but got rank {block_table.ndim}."
        )

    rows = list(block_table)
    if not rows:
        return torch.empty((num_reqs, 0), dtype=torch.int32, device=device)

    first_row = rows[0]
    if isinstance(first_row, int):
        if num_reqs != 1:
            raise ValueError(
                "A flat Python LServe block table is only valid for single-request batches."
            )
        return _pad_block_rows([cast(Sequence[int], rows)], device=device)

    return _pad_block_rows(cast(Sequence[Sequence[int]], rows), device=device)


def _select_layer_entry(
    entries: torch.Tensor | Sequence[_T],
    *,
    layer_index: int,
    layer_position: int,
    field_name: str,
) -> torch.Tensor | _T:
    """Select one layer entry from either global or local layer-ordered data."""
    if isinstance(entries, torch.Tensor):
        if entries.ndim == 1:
            return entries
        if entries.ndim == 2:
            if entries.shape[0] > layer_index:
                return entries[layer_index]
            if entries.shape[0] > layer_position:
                return entries[layer_position]
            raise ValueError(
                f"LServe field {field_name!r} does not contain layer index {layer_index}."
            )
        if entries.shape[0] > layer_index:
            return entries[layer_index]
        if entries.shape[0] > layer_position:
            return entries[layer_position]
        raise ValueError(
            f"LServe field {field_name!r} does not contain layer index {layer_index}."
        )

    if len(entries) > layer_index:
        return entries[layer_index]
    if len(entries) > layer_position:
        return entries[layer_position]
    raise ValueError(
        f"LServe field {field_name!r} does not contain layer index {layer_index}."
    )


def _build_head_rank_table(head_mask_type: torch.Tensor) -> torch.Tensor:
    """Rank retrieval and streaming heads independently in encounter order."""
    head_mask = head_mask_type.to(dtype=torch.int32)
    retrieval_ranks = torch.cumsum(head_mask, dim=0, dtype=torch.int32) - 1
    streaming_mask = 1 - head_mask
    streaming_ranks = torch.cumsum(streaming_mask, dim=0, dtype=torch.int32) - 1
    return torch.where(head_mask.bool(), retrieval_ranks, streaming_ranks)


def _ceil_div(value: int, divisor: int) -> int:
    """Compute integer ceil-division for non-negative values."""
    if divisor <= 0:
        raise ValueError(f"divisor must be positive, but got {divisor}.")
    if value <= 0:
        return 0
    return (value + divisor - 1) // divisor


def _kv_token_bytes(
    *,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: Literal["int4", "int8"],
) -> int:
    """Return the packed byte size for one KV token across ``num_kv_heads``."""
    pack_factor = 2 if kv_dtype == "int4" else 1
    return (num_kv_heads * head_dim) // pack_factor


def _normalize_alibi_slopes(
    alibi_slopes: torch.Tensor | Sequence[float] | None,
) -> torch.Tensor | None:
    """Normalize ALiBi slopes to an optional float32 tensor."""
    if alibi_slopes is None:
        return None
    if isinstance(alibi_slopes, torch.Tensor):
        return alibi_slopes.to(dtype=torch.float32)
    return torch.tensor(alibi_slopes, dtype=torch.float32)


def _expand_head_mask_type(
    head_mask_type: torch.Tensor,
    *,
    num_query_heads: int,
) -> torch.Tensor:
    """Expand KV-head classifications to query heads for sparse prefill kernels."""
    kv_heads = head_mask_type.numel()
    if kv_heads == 0:
        return head_mask_type
    if kv_heads == num_query_heads:
        return head_mask_type
    if num_query_heads % kv_heads != 0:
        raise ValueError(
            f"LServe prefill requires query heads to be a multiple of KV heads for sparse mode, but got {num_query_heads} and {kv_heads}."
        )
    repeats = num_query_heads // kv_heads
    return head_mask_type.repeat_interleave(repeats)


def _build_sparse_streaming_info(
    *,
    head_mask_type: torch.Tensor,
    num_query_heads: int,
    retrieval_context_lens: torch.Tensor,
    streaming_context_lens: torch.Tensor,
    max_seq_len: int,
    mode: CtxSparseMode,
    tokens_per_block: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build sparse-prefill head masks and per-head streaming configuration."""
    expanded_head_mask = _expand_head_mask_type(
        head_mask_type.to(dtype=torch.int32).reshape(-1),
        num_query_heads=num_query_heads,
    )
    kernel_head_mask = torch.where(
        expanded_head_mask > 0,
        torch.zeros_like(expanded_head_mask),
        -torch.ones_like(expanded_head_mask),
    )
    retrieval_span = min(
        int(retrieval_context_lens.max().item()) if retrieval_context_lens.numel() else 0,
        max_seq_len,
    )
    streaming_span = min(
        int(streaming_context_lens.max().item()) if streaming_context_lens.numel() else 0,
        max_seq_len,
    )
    if mode == "block_sparse":
        retrieval_span = _ceil_div(retrieval_span, tokens_per_block)
        streaming_span = _ceil_div(streaming_span, tokens_per_block)
    streaming_info = torch.tensor(
        [value for _ in range(kernel_head_mask.numel())
         for value in (retrieval_span, streaming_span)],
        device=kernel_head_mask.device,
        dtype=torch.int32,
    )
    return kernel_head_mask, streaming_info


def _run_flash_attn_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    max_seq_len: int,
    causal: bool,
    fa_version: int | None,
) -> torch.Tensor:
    """Invoke FlashAttention through fa_utils without direct symbol import."""
    flash_attn_impl = cast(Callable[..., object], getattr(fa_utils, "flash_attn_varlen_func"))
    return cast(
        torch.Tensor,
        flash_attn_impl(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens,
            max_seqlen_q=max_seq_len,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_k=max_seq_len,
            dropout_p=0.0,
            causal=causal,
            fa_version=fa_version,
        ),
    )


def _load_lserve_attention_kernels() -> _LServeAttentionKernels:
    """Import the installed ``lserve_kernels.attention`` wrapper module lazily."""
    module = importlib.import_module("lserve_kernels.attention")
    return cast(_LServeAttentionKernels, cast(object, module))


def _load_lserve_context_kernels() -> _LServeContextKernels:
    module = importlib.import_module("lserve_kernels.context")
    return cast(_LServeContextKernels, cast(object, module))


_LSERVE_SELECTOR_STATS_KERNEL_WARMED = False


def _warm_selector_stats_pointer_table(kernels: _LServeAttentionKernels) -> None:
    """Force the ``build_selector_stats_pointer_table`` CUDA module to load once.

    The Unified KV remote-stats selector kernel is only exercised on real decode
    requests, so under default lazy CUDA module loading its cubin is loaded the
    first time it runs. When that first load happens inside a torch-profiler
    (CUPTI) window it triggers a cross-thread module-load callback that crashes
    the process. Launching a tiny no-op invocation here during normal warmup
    (well before ``/start_profile``) pre-loads the module and avoids that.
    """
    global _LSERVE_SELECTOR_STATS_KERNEL_WARMED
    if _LSERVE_SELECTOR_STATS_KERNEL_WARMED:
        return
    if not torch.cuda.is_available():
        return
    fn = getattr(kernels, "build_selector_stats_pointer_table", None)
    if fn is None:
        # Older kernel builds without the Unified KV selector entry point.
        _LSERVE_SELECTOR_STATS_KERNEL_WARMED = True
        return
    try:
        device = torch.cuda.current_device()
        max_logical_pages = torch.zeros(1, dtype=torch.int64, device=device)
        stats_base_ptrs = torch.zeros(1, dtype=torch.int64, device=device)
        stats_pages = torch.zeros(1, dtype=torch.int64, device=device)
        valid_req_rows = torch.zeros(1, dtype=torch.bool, device=device)
        # base_ptr == 0 makes the kernel emit 0 without dereferencing anything.
        fn(max_logical_pages, stats_base_ptrs, stats_pages, valid_req_rows, 1, 1)
        torch.cuda.synchronize(device)
    except Exception:
        logger.warning(
            "LServe: failed to pre-warm build_selector_stats_pointer_table "
            "kernel module; torch profiler may segfault on first remote-stats "
            "decode.",
            exc_info=True,
        )
    finally:
        _LSERVE_SELECTOR_STATS_KERNEL_WARMED = True


class LServeAttentionMetadataBuilder(AttentionMetadataBuilder[LServeAttentionMetadata]):
    """Build Task 11 LServe metadata from ``CommonAttentionMetadata``."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.NEVER

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.layer_indices: tuple[int, ...] = tuple(
            extract_layer_index(name) for name in layer_names
        )
        self.layer_names: tuple[str, ...] = tuple(layer_names)
        self.compilation_config = vllm_config.compilation_config
        sp_attn_config = getattr(vllm_config, "lserve_sp_attn_config", None)
        self._cached_head_masks: tuple[torch.Tensor, ...] | None = None
        self._cached_retrieval_head_indices: tuple[torch.Tensor, ...] | None = None
        self._cached_head_rank_tables: tuple[torch.Tensor, ...] | None = None
        self._cached_num_retrieval_kv_heads: tuple[int, ...] | None = None
        self._cached_num_streaming_kv_heads: tuple[int, ...] | None = None

        if sp_attn_config is not None:
            full_attention_heads = torch.as_tensor(
                sp_attn_config.full_attention_heads,
                dtype=torch.int32,
            )
            head_masks: list[torch.Tensor] = []
            retrieval_head_indices: list[torch.Tensor] = []
            head_rank_tables: list[torch.Tensor] = []
            num_retrieval_kv_heads: list[int] = []
            num_streaming_kv_heads: list[int] = []
            for layer_index in self.layer_indices:
                head_mask_cpu = full_attention_heads[layer_index].reshape(-1)
                retrieval_count = int(head_mask_cpu.sum().item())
                head_mask = head_mask_cpu.to(device=self.device)
                retrieval_head_idx = torch.nonzero(
                    head_mask_cpu != 0,
                    as_tuple=False,
                ).reshape(-1).to(device=self.device, dtype=torch.int32)
                head_masks.append(head_mask)
                retrieval_head_indices.append(retrieval_head_idx)
                head_rank_tables.append(_build_head_rank_table(head_mask))
                num_retrieval_kv_heads.append(retrieval_count)
                num_streaming_kv_heads.append(
                    int(head_mask_cpu.numel() - retrieval_count)
                )

            self._cached_head_masks = tuple(head_masks)
            self._cached_retrieval_head_indices = tuple(retrieval_head_indices)
            self._cached_head_rank_tables = tuple(head_rank_tables)
            self._cached_num_retrieval_kv_heads = tuple(num_retrieval_kv_heads)
            self._cached_num_streaming_kv_heads = tuple(num_streaming_kv_heads)

    @classmethod
    @override
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: AttentionSpec,
    ) -> AttentionCGSupport:
        """Disable full CUDA graphs for LServe attention.

        LServe sparse/page-selector decode has dynamic timestep-dependent
        launch semantics. vLLM can still use piecewise CUDA graphs around the
        unified attention split, leaving LServe attention itself eager.
        """
        del vllm_config, kv_cache_spec
        return cls._cudagraph_support

    def _require_lserve_metadata(
        self,
        common_attn_metadata: CommonAttentionMetadata,
    ) -> tuple[torch.Tensor | Sequence[object], torch.Tensor | Sequence[object], torch.Tensor]:
        """Validate that the LServe-specific CommonAttentionMetadata fields exist."""
        missing_fields: list[str] = []
        if common_attn_metadata.lserve_retrieval_block_tables is None:
            missing_fields.append("lserve_retrieval_block_tables")
        if common_attn_metadata.lserve_streaming_block_tables is None:
            missing_fields.append("lserve_streaming_block_tables")
        if common_attn_metadata.lserve_head_mask_type is None:
            missing_fields.append("lserve_head_mask_type")

        if missing_fields:
            missing = ", ".join(missing_fields)
            raise ValueError(
                f"LServeAttentionMetadataBuilder requires {missing} in CommonAttentionMetadata."
            )

        return (
            cast(
                torch.Tensor | Sequence[object],
                common_attn_metadata.lserve_retrieval_block_tables,
            ),
            cast(
                torch.Tensor | Sequence[object],
                common_attn_metadata.lserve_streaming_block_tables,
            ),
            cast(torch.Tensor, common_attn_metadata.lserve_head_mask_type),
        )

    def _optional_lserve_tensor(
        self,
        value: torch.Tensor | None,
        fallback: torch.Tensor,
    ) -> torch.Tensor:
        """Use the provided LServe tensor or fall back to an existing common tensor."""
        if value is None:
            value = fallback
        return value.to(device=self.device, dtype=torch.int32)

    @override
    def build_for_cudagraph_capture(
        self,
        common_attn_metadata: CommonAttentionMetadata,
    ) -> LServeAttentionMetadata:
        """Build metadata for piecewise captures that leave LServe eager."""
        return self.build(0, common_attn_metadata)

    @override
    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> LServeAttentionMetadata:
        """Build per-layer LServe metadata for the current attention group."""
        del common_prefix_len, fast_build
        cm = common_attn_metadata
        retrieval_sources, streaming_sources, head_mask_source = (
            self._require_lserve_metadata(cm)
        )
        legacy_retrieval_sources = cm.lserve_legacy_retrieval_block_tables
        legacy_streaming_sources = cm.lserve_legacy_streaming_block_tables

        retrieval_block_tables: list[torch.Tensor] = []
        streaming_block_tables: list[torch.Tensor] = []
        legacy_retrieval_block_tables: list[torch.Tensor] = []
        legacy_streaming_block_tables: list[torch.Tensor] = []
        head_mask_types: list[torch.Tensor] = []
        retrieval_head_flags: list[torch.Tensor] = []
        retrieval_head_indices: list[torch.Tensor] = []
        head_rank_tables: list[torch.Tensor] = []
        num_retrieval_kv_heads: list[int] = []
        num_streaming_kv_heads: list[int] = []

        for layer_position, layer_index in enumerate(self.layer_indices):
            retrieval_entry = cast(
                LServeBlockTable,
                _select_layer_entry(
                retrieval_sources,
                layer_index=layer_index,
                layer_position=layer_position,
                field_name="lserve_retrieval_block_tables",
                ),
            )
            streaming_entry = cast(
                LServeBlockTable,
                _select_layer_entry(
                streaming_sources,
                layer_index=layer_index,
                layer_position=layer_position,
                field_name="lserve_streaming_block_tables",
                ),
            )
            head_mask_entry = cast(
                torch.Tensor | Sequence[int],
                _select_layer_entry(
                head_mask_source,
                layer_index=layer_index,
                layer_position=layer_position,
                field_name="lserve_head_mask_type",
                ),
            )

            retrieval_table = _normalize_block_table(
                retrieval_entry,
                num_reqs=cm.num_reqs,
                device=self.device,
            )
            streaming_table = _normalize_block_table(
                streaming_entry,
                num_reqs=cm.num_reqs,
                device=self.device,
            )
            if legacy_retrieval_sources is not None:
                legacy_retrieval_entry = cast(
                    LServeBlockTable,
                    _select_layer_entry(
                        legacy_retrieval_sources,
                        layer_index=layer_index,
                        layer_position=layer_position,
                        field_name="lserve_legacy_retrieval_block_tables",
                    ),
                )
                legacy_retrieval_block_tables.append(
                    _normalize_block_table(
                        legacy_retrieval_entry,
                        num_reqs=cm.num_reqs,
                        device=self.device,
                    )
                )
            if legacy_streaming_sources is not None:
                legacy_streaming_entry = cast(
                    LServeBlockTable,
                    _select_layer_entry(
                        legacy_streaming_sources,
                        layer_index=layer_index,
                        layer_position=layer_position,
                        field_name="lserve_legacy_streaming_block_tables",
                    ),
                )
                legacy_streaming_block_tables.append(
                    _normalize_block_table(
                        legacy_streaming_entry,
                        num_reqs=cm.num_reqs,
                        device=self.device,
                    )
                )
            if self._cached_head_masks is not None:
                assert self._cached_retrieval_head_indices is not None
                assert self._cached_head_rank_tables is not None
                assert self._cached_num_retrieval_kv_heads is not None
                assert self._cached_num_streaming_kv_heads is not None
                head_mask = self._cached_head_masks[layer_position]
                retrieval_head_idx = self._cached_retrieval_head_indices[
                    layer_position
                ]
                head_rank_table = self._cached_head_rank_tables[layer_position]
                retrieval_count = self._cached_num_retrieval_kv_heads[layer_position]
                streaming_count = self._cached_num_streaming_kv_heads[layer_position]
            else:
                head_mask_entry_cpu = torch.as_tensor(
                    head_mask_entry,
                    dtype=torch.int32,
                    device="cpu",
                ).reshape(-1)
                retrieval_count = int(head_mask_entry_cpu.sum().item())
                streaming_count = int(head_mask_entry_cpu.numel() - retrieval_count)
                head_mask = head_mask_entry_cpu.to(device=self.device)
                retrieval_head_idx = torch.nonzero(
                    head_mask_entry_cpu != 0,
                    as_tuple=False,
                ).reshape(-1).to(device=self.device, dtype=torch.int32)
                head_rank_table = _build_head_rank_table(head_mask)

            retrieval_block_tables.append(retrieval_table)
            streaming_block_tables.append(streaming_table)
            head_mask_types.append(head_mask)
            retrieval_head_flags.append(head_mask)
            retrieval_head_indices.append(retrieval_head_idx)
            head_rank_tables.append(head_rank_table)
            num_retrieval_kv_heads.append(retrieval_count)
            num_streaming_kv_heads.append(streaming_count)

        retrieval_context_lens = self._optional_lserve_tensor(
            cm.lserve_retrieval_context_lens,
            cm.seq_lens,
        )
        streaming_context_lens = self._optional_lserve_tensor(
            cm.lserve_streaming_context_lens,
            cm.seq_lens,
        )
        cu_seqlens = self._optional_lserve_tensor(
            cm.lserve_cu_seqlens,
            cm.query_start_loc,
        )
        padding_offsets = _move_tensor(
            cm.lserve_padding_offsets,
            device=self.device,
            dtype=torch.int32,
        )
        kv_page_indices = _move_tensor(
            cm.lserve_kv_page_indices,
            device=self.device,
            dtype=torch.int32,
        )
        retrieval_layout_sources = tuple(cm.lserve_retrieval_kv_layouts or ())
        streaming_layout_sources = tuple(cm.lserve_streaming_kv_layouts or ())
        retrieval_stats_layout_sources = tuple(
            cm.lserve_retrieval_stats_layouts or ()
        )
        if retrieval_layout_sources:
            retrieval_kv_layouts = tuple(
                cast(
                    tuple[int, int, int, int],
                    _select_layer_entry(
                        retrieval_layout_sources,
                        layer_index=layer_index,
                        layer_position=layer_position,
                        field_name="lserve_retrieval_kv_layouts",
                    ),
                )
                for layer_position, layer_index in enumerate(self.layer_indices)
            )
        else:
            retrieval_kv_layouts = tuple((0, 0, 0, 0) for _ in retrieval_block_tables)
        if streaming_layout_sources:
            streaming_kv_layouts = tuple(
                cast(
                    tuple[int, int, int, int],
                    _select_layer_entry(
                        streaming_layout_sources,
                        layer_index=layer_index,
                        layer_position=layer_position,
                        field_name="lserve_streaming_kv_layouts",
                    ),
                )
                for layer_position, layer_index in enumerate(self.layer_indices)
            )
        else:
            streaming_kv_layouts = tuple((0, 0, 0, 0) for _ in streaming_block_tables)
        if retrieval_stats_layout_sources:
            retrieval_stats_layouts = tuple(
                cast(
                    tuple[int, int],
                    _select_layer_entry(
                        retrieval_stats_layout_sources,
                        layer_index=layer_index,
                        layer_position=layer_position,
                        field_name="lserve_retrieval_stats_layouts",
                    ),
                )
                for layer_position, layer_index in enumerate(self.layer_indices)
            )
        else:
            retrieval_stats_layouts = tuple((0, 0) for _ in retrieval_block_tables)
        if len(retrieval_kv_layouts) != len(retrieval_block_tables):
            raise ValueError(
                "LServe retrieval KV layout count must match retrieval block "
                f"tables, got {len(retrieval_kv_layouts)} layouts for "
                f"{len(retrieval_block_tables)} tables."
            )
        if len(streaming_kv_layouts) != len(streaming_block_tables):
            raise ValueError(
                "LServe streaming KV layout count must match streaming block "
                f"tables, got {len(streaming_kv_layouts)} layouts for "
                f"{len(streaming_block_tables)} tables."
            )
        for table, layout, head_count in zip(
            retrieval_block_tables, retrieval_kv_layouts,
            num_retrieval_kv_heads, strict=True
        ):
            if head_count > 0 and table.ndim == 2 and table.shape[-1] > 0 and (
                layout[0] == 0 or layout[1] == 0 or
                layout[2] <= 0 or layout[3] <= 0
            ):
                raise ValueError(
                    "2D LServe retrieval block-id tables require non-zero "
                    "base K/V pointers and positive K/V block strides."
                )
        for table, layout, head_count in zip(
            streaming_block_tables, streaming_kv_layouts,
            num_streaming_kv_heads, strict=True
        ):
            if head_count > 0 and table.ndim == 2 and table.shape[-1] > 0 and (
                layout[0] == 0 or layout[1] == 0 or
                layout[2] <= 0 or layout[3] <= 0
            ):
                raise ValueError(
                    "2D LServe streaming block-id tables require non-zero "
                    "base K/V pointers and positive K/V block strides."
                )
        is_prompt = bool(cm.max_query_len > 1)
        if cm.is_prefilling is not None:
            is_prompt = bool(torch.all(cm.is_prefilling).item())

        metadata = LServeAttentionMetadata(
            num_reqs=cm.num_reqs,
            num_actual_tokens=cm.num_actual_tokens,
            seq_lens=cm.seq_lens,
            max_seq_len=cm.max_seq_len,
            query_start_loc=cm.query_start_loc,
            is_prompt=is_prompt,
            is_single_token_prompt_extend=cm.lserve_is_single_token_prompt_extend,
            retrieval_block_tables=tuple(retrieval_block_tables),
            streaming_block_tables=tuple(streaming_block_tables),
            legacy_retrieval_block_tables=(
                tuple(legacy_retrieval_block_tables)
                if legacy_retrieval_sources is not None else None
            ),
            legacy_streaming_block_tables=(
                tuple(legacy_streaming_block_tables)
                if legacy_streaming_sources is not None else None
            ),
            retrieval_context_lens=retrieval_context_lens,
            streaming_context_lens=streaming_context_lens,
            retrieval_kv_layouts=retrieval_kv_layouts,
            streaming_kv_layouts=streaming_kv_layouts,
            retrieval_stats_layouts=retrieval_stats_layouts,
            head_mask_type=tuple(head_mask_types),
            retrieval_head_flags=tuple(retrieval_head_flags),
            retrieval_head_indices=tuple(retrieval_head_indices),
            head_rank_table=tuple(head_rank_tables),
            num_retrieval_kv_heads=tuple(num_retrieval_kv_heads),
            num_streaming_kv_heads=tuple(num_streaming_kv_heads),
            layer_indices=self.layer_indices,
            layer_names=self.layer_names,
            max_retrieval_block_table_len=max(
                (table.shape[-1] for table in retrieval_block_tables), default=0
            ),
            max_streaming_block_table_len=max(
                (table.shape[-1] for table in streaming_block_tables), default=0
            ),
            kv_page_indices=kv_page_indices,
            cu_seqlens=cu_seqlens,
            padding_offsets=padding_offsets,
            is_prefilling=cm.is_prefilling,
            req_ids=(
                tuple(cm.lserve_req_ids)
                if cm.lserve_req_ids is not None else None
            ),
            retrieval_group_idx=cm.lserve_retrieval_group_idx,
        )
        return metadata


class LServePrefillAttention:
    """Task 13 prefill dispatcher for dense, token-sparse, and block-sparse modes."""

    layer_idx: int
    tokens_per_block: int
    sparse_context_mode: CtxSparseMode
    causal: bool
    vllm_flash_attn_version: int | None
    _dispatch_table: dict[CtxSparseMode, Callable[..., torch.Tensor]]

    def __init__(
        self,
        *,
        layer_idx: int,
        ctx_attn_config: CtxAttnConfig | None = None,
        tokens_per_block: int = 64,
        causal: bool = True,
    ) -> None:
        """Store the Task 13 prefill configuration for one LServe layer."""
        self.layer_idx = layer_idx
        self.tokens_per_block = tokens_per_block
        self.sparse_context_mode = (
            ctx_attn_config or CtxAttnConfig()
        ).sparse_context_mode
        self.causal = causal
        self.vllm_flash_attn_version = fa_utils.get_flash_attn_version()
        self._dispatch_table = {
            "dense": self._forward_dense,
            "token_sparse": self._forward_token_sparse,
            "block_sparse": self._forward_block_sparse,
        }

    def _resolve_layer_position(self, attn_metadata: LServeAttentionMetadata) -> int:
        """Map ``self.layer_idx`` to the corresponding metadata tuple position."""
        try:
            return attn_metadata.layer_indices.index(self.layer_idx)
        except ValueError as exc:
            raise ValueError(
                f"LServe metadata does not contain layer index {self.layer_idx}."
            ) from exc

    def _get_prefill_cu_seqlens(
        self,
        attn_metadata: LServeAttentionMetadata,
    ) -> torch.Tensor:
        """Return int32 cumulative sequence lengths for variable-length prefill."""
        cu_seqlens = attn_metadata.cu_seqlens
        if cu_seqlens is None:
            cu_seqlens = attn_metadata.query_start_loc
        return cu_seqlens.to(dtype=torch.int32, device=attn_metadata.query_start_loc.device)

    def _maybe_warn_sparse_fallback(self, requested_mode: CtxSparseMode) -> None:
        """Warn once when sparse prefill falls back to dense attention."""
        if requested_mode != "dense" and not HAS_BLOCK_SPARSE:
            logger.warning_once(
                "LServe %s prefill requested, but block_sparse_attn is not installed; falling back to dense FlashAttention prefill.",
                requested_mode,
            )

    def _get_sparse_inputs(
        self,
        q: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
        mode: CtxSparseMode,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Construct sparse-prefill masks and streaming metadata from Task 11 state."""
        layer_position = self._resolve_layer_position(attn_metadata)
        return _build_sparse_streaming_info(
            head_mask_type=attn_metadata.head_mask_type[layer_position],
            num_query_heads=q.shape[1],
            retrieval_context_lens=attn_metadata.retrieval_context_lens,
            streaming_context_lens=attn_metadata.streaming_context_lens,
            max_seq_len=attn_metadata.max_seq_len,
            mode=mode,
            tokens_per_block=self.tokens_per_block,
        )

    def _forward_dense(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
    ) -> torch.Tensor:
        """Run dense variable-length prefill via vLLM's FlashAttention wrapper."""
        if not fa_utils.is_flash_attn_varlen_func_available():
            raise ImportError(
                "LServe dense prefill requires flash_attn_varlen_func to be available."
            )
        assert self.vllm_flash_attn_version is not None, (
            "LServe dense prefill requires a supported FlashAttention version."
        )
        cu_seqlens = self._get_prefill_cu_seqlens(attn_metadata)
        return _run_flash_attn_varlen(
            q,
            k,
            v,
            cu_seqlens,
            max_seq_len=attn_metadata.max_seq_len,
            causal=self.causal,
            fa_version=self.vllm_flash_attn_version,
        )

    def _forward_token_sparse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
    ) -> torch.Tensor:
        """Run token-sparse prefill, or fall back to dense if sparse kernels are absent."""
        self._maybe_warn_sparse_fallback("token_sparse")
        if not HAS_BLOCK_SPARSE:
            return self._forward_dense(q, k, v, attn_metadata)
        if token_streaming_attn_func is None:
            raise RuntimeError(
                "token_streaming_attn_func should exist when HAS_BLOCK_SPARSE is true."
            )
        cu_seqlens = self._get_prefill_cu_seqlens(attn_metadata)
        head_mask_type, streaming_info = self._get_sparse_inputs(
            q,
            attn_metadata,
            "token_sparse",
        )
        return cast(
            torch.Tensor,
            token_streaming_attn_func(
                q,
                k,
                v,
                cu_seqlens,
                cu_seqlens,
                head_mask_type,
                streaming_info,
                attn_metadata.max_seq_len,
                attn_metadata.max_seq_len,
            ),
        )

    def _forward_block_sparse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
    ) -> torch.Tensor:
        """Run block-sparse prefill, or fall back to dense if sparse kernels are absent."""
        self._maybe_warn_sparse_fallback("block_sparse")
        if not HAS_BLOCK_SPARSE:
            return self._forward_dense(q, k, v, attn_metadata)
        if block_streaming_attn_func is None:
            raise RuntimeError(
                "block_streaming_attn_func should exist when HAS_BLOCK_SPARSE is true."
            )
        cu_seqlens = self._get_prefill_cu_seqlens(attn_metadata)
        head_mask_type, streaming_info = self._get_sparse_inputs(
            q,
            attn_metadata,
            "block_sparse",
        )
        return cast(
            torch.Tensor,
            block_streaming_attn_func(
                q,
                k,
                v,
                cu_seqlens,
                cu_seqlens,
                head_mask_type,
                streaming_info,
                attn_metadata.max_seq_len,
                attn_metadata.max_seq_len,
                p_dropout=0.0,
                is_causal=self.causal,
            ),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
    ) -> torch.Tensor:
        """Run the configured prefill path for one LServe layer."""
        if not attn_metadata.is_prompt:
            raise ValueError("LServePrefillAttention only supports prompt/prefill batches.")
        dispatch = self._dispatch_table[self.sparse_context_mode]
        return dispatch(q, k, v, attn_metadata)


class LServeDecodeAttention:
    """Task 12 decode dispatcher for LServe's six logical decode variants.

    This class mirrors OmniServe's decode-only wrapper without implementing
    prefill attention or fused RoPE+KV update. It selects one of the following
    logical configuration variants:

    * ``(fine_grained, dense)``
    * ``(fine_grained, sparse)``
    * ``(per_tensor, dense)``
    * ``(per_tensor, sparse)``
    * ``(fine_grained, pure_dense)``
    * ``(per_tensor, pure_dense)``

    Both ``pure_dense`` keys dispatch to the same kernel wrapper, matching the
    current plan requirement while keeping the interface explicit.
    """

    layer_idx: int
    head_dim: int
    memory_max_len: int
    tokens_per_block: int
    rotary_embedding_dim: int
    rotary_base: float
    kv_quant_granularity: LServeKVQuantGranularity
    sparse_decode_mode: LServeSparseDecodeMode
    kv_dtype: Literal["int4", "int8"]
    alibi_slopes: torch.Tensor | None
    rope_scaling_factor: float
    neox_rotary_style: bool
    kv_cache_with_zeros: bool
    sink_size: int
    local_size: int
    sub_chunk_size: int
    dynamic_sparse_token_budget: int
    multiblock_switch: int
    selector_update_interval: int
    selector_postprocess_cudagraph: bool
    _kernels: _LServeAttentionKernels | None
    _selector_postprocess_graphs: dict[tuple[object, ...], dict[str, object]]
    _dispatch_table: dict[
        tuple[LServeKVQuantGranularity, LServeSparseDecodeMode],
        Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    ]

    def __init__(
        self,
        *,
        layer_idx: int,
        head_dim: int,
        memory_max_len: int,
        tokens_per_block: int,
        rotary_embedding_dim: int,
        rotary_base: float,
        kv_quant_granularity: LServeKVQuantGranularity,
        sparse_decode_mode: LServeSparseDecodeMode,
        kv_dtype: Literal["int4", "int8"] = "int4",
        alibi_slopes: torch.Tensor | Sequence[float] | None = None,
        rope_scaling_factor: float = 1.0,
        neox_rotary_style: bool = True,
        kv_cache_with_zeros: bool = True,
        sink_size: int = 0,
        local_size: int = 0,
        sub_chunk_size: int = 16,
        dynamic_sparse_token_budget: int = 0,
        multiblock_switch: int = 2048,
        selector_update_interval: int = 1,
        selector_postprocess_cudagraph: bool = True,
        kernels: _LServeAttentionKernels | None = None,
    ) -> None:
        """Store the decode-dispatch configuration for one attention layer."""
        self.layer_idx = layer_idx
        self.head_dim = head_dim
        self.memory_max_len = memory_max_len
        self.tokens_per_block = tokens_per_block
        self.rotary_embedding_dim = rotary_embedding_dim
        self.rotary_base = rotary_base
        self.kv_quant_granularity = kv_quant_granularity
        self.sparse_decode_mode = sparse_decode_mode
        self.kv_dtype = kv_dtype
        self.alibi_slopes = _normalize_alibi_slopes(alibi_slopes)
        self.rope_scaling_factor = rope_scaling_factor
        self.neox_rotary_style = neox_rotary_style
        self.kv_cache_with_zeros = kv_cache_with_zeros
        self.sink_size = sink_size
        self.local_size = local_size
        self.sub_chunk_size = sub_chunk_size
        self.dynamic_sparse_token_budget = dynamic_sparse_token_budget
        self.multiblock_switch = multiblock_switch
        self.selector_update_interval = max(selector_update_interval, 1)
        self.selector_postprocess_cudagraph = selector_postprocess_cudagraph
        self._kernels = kernels
        self._selector_postprocess_graphs = {}
        self._dispatch_table = {
            ("fine_grained", "dense"): self._forward_fine_grained_dense,
            ("fine_grained", "sparse"): self._forward_fine_grained_sparse,
            ("per_tensor", "dense"): self._forward_per_tensor_dense,
            ("per_tensor", "sparse"): self._forward_per_tensor_sparse,
            ("fine_grained", "pure_dense"): self._forward_pure_dense,
            ("per_tensor", "pure_dense"): self._forward_per_tensor_dense,
        }
        # GPU-native TMA fetch state (lazily resolved from global singleton)
        self._tma_fetch_enabled = (
            _lserve_unified_kv_fetch_mode() == "tma"
        )
        self._tma_fetch_worker: "TmaFetchWorker | None" = None
        self._pk_request_tag = int(time.time() * 1000) % (2**30)
        self._phase4_debug_events_emitted = 0

    def _next_pk_request_tag(self) -> int:
        self._pk_request_tag = (self._pk_request_tag + 1) % (2**30)
        if self._pk_request_tag == 0:
            self._pk_request_tag = 1
        return self._pk_request_tag

    @property
    def _tma_worker(self) -> "TmaFetchWorker | None":
        """Lazily resolve TMA fetch worker from global singleton."""
        if self._tma_fetch_worker is None and self._tma_fetch_enabled:
            from vllm.v1.attention.backends.lserve_tma_fetch import (
                has_tma_fetch_worker,
                get_tma_fetch_worker,
            )
            if has_tma_fetch_worker():
                self._tma_fetch_worker = get_tma_fetch_worker()
        return self._tma_fetch_worker

    @property
    def int4_kv(self) -> bool:
        """Return whether the decode path uses INT4 KV packing."""
        return self.kv_dtype == "int4"

    def _get_kernels(self) -> _LServeAttentionKernels:
        """Return injected kernels or load the installed wrapper module lazily."""
        if self._kernels is None:
            self._kernels = _load_lserve_attention_kernels()
        _warm_selector_stats_pointer_table(self._kernels)
        return self._kernels

    def _resolve_layer_position(self, attn_metadata: LServeAttentionMetadata) -> int:
        """Map ``self.layer_idx`` to the corresponding metadata tuple position."""
        try:
            return attn_metadata.layer_indices.index(self.layer_idx)
        except ValueError as exc:
            raise ValueError(
                f"LServe metadata does not contain layer index {self.layer_idx}."
            ) from exc

    def _pk_fetch_layer_idx(self, attn_metadata: LServeAttentionMetadata) -> int:
        """Return the globally stable layer key used by the PK fetch protocol."""
        self._resolve_layer_position(attn_metadata)
        return self.layer_idx

    def _phase4_debug_should_log(self, timestep: int) -> bool:
        """Return whether to emit a phase4 comparison debug event."""
        if not _lserve_unified_kv_debug_compare_enabled():
            return False
        if self._phase4_debug_events_emitted >= _lserve_unified_kv_debug_max_events():
            return False
        layers = _lserve_unified_kv_debug_layers()
        if layers is not None and self.layer_idx not in layers:
            return False
        timesteps = _lserve_unified_kv_debug_timesteps()
        if timesteps is not None and timestep not in timesteps:
            return False
        return True

    def _phase4_debug_emit(self, record: dict[str, object]) -> None:
        """Emit one JSON phase4 comparison debug record."""
        if not _lserve_unified_kv_debug_compare_enabled():
            return
        if self._phase4_debug_events_emitted >= _lserve_unified_kv_debug_max_events():
            return
        self._phase4_debug_events_emitted += 1
        record = dict(record)
        record.setdefault("tag", "lserve_phase4_compare")
        record.setdefault("layer", self.layer_idx)
        record.setdefault("pid", os.getpid())
        logger.warning(
            "[LSERVE_PHASE4_COMPARE] %s",
            json.dumps(record, sort_keys=True, separators=(",", ":")),
        )

    @staticmethod
    def _phase4_tensor_stats(tensor: torch.Tensor | None) -> dict[str, object]:
        """Return compact numeric stats for debug comparisons."""
        if tensor is None:
            return {"is_none": True}
        data = tensor.detach().float()
        if data.numel() == 0:
            return {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "numel": 0,
            }
        finite = torch.isfinite(data)
        finite_count = int(finite.sum().item())
        stats: dict[str, object] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "numel": int(data.numel()),
            "nan_count": int(torch.isnan(data).sum().item()),
            "inf_count": int(torch.isinf(data).sum().item()),
            "finite_count": finite_count,
            "abs_max": float(data.abs().max().item()),
            "norm": float(torch.linalg.vector_norm(data).item()),
        }
        if finite_count > 0:
            finite_data = data[finite]
            stats.update({
                "min": float(finite_data.min().item()),
                "max": float(finite_data.max().item()),
                "mean": float(finite_data.mean().item()),
            })
        return stats

    @staticmethod
    def _phase4_page_stats(
        pages: torch.Tensor | None,
        *,
        row: int,
        limit: int = 16,
    ) -> dict[str, object]:
        """Return compact stats for selected/local/remote page tensors."""
        if pages is None:
            return {"is_none": True}
        detached = pages.detach()
        flat = detached.reshape(-1)
        stats: dict[str, object] = {
            "shape": list(detached.shape),
            "dtype": str(detached.dtype),
            "numel": int(detached.numel()),
            "negative_count": int((flat < 0).sum().item()) if flat.numel() else 0,
            "nonnegative_count": int((flat >= 0).sum().item()) if flat.numel() else 0,
        }
        if detached.ndim == 3 and detached.shape[0] > 0:
            row_idx = min(row, int(detached.shape[0]) - 1)
            sample = detached[row_idx, 0, :]
        elif detached.ndim == 2 and detached.shape[0] > 0:
            row_idx = min(row, int(detached.shape[0]) - 1)
            sample = detached[row_idx, :]
        else:
            sample = flat
        sample_cpu = sample[:limit].to("cpu", dtype=torch.int64).tolist()
        stats["sample"] = [int(x) for x in sample_cpu]
        return stats

    def _phase4_split_stats(
        self,
        selected: torch.Tensor,
        local: torch.Tensor,
        remote: torch.Tensor,
        *,
        row: int,
    ) -> dict[str, object]:
        """Return row/head-0 set coverage stats for split selected pages."""
        def _sample(tensor: torch.Tensor) -> list[int]:
            if tensor.ndim == 3 and tensor.shape[0] > 0:
                row_idx = min(row, int(tensor.shape[0]) - 1)
                values = tensor[row_idx, 0, :]
            elif tensor.ndim == 2 and tensor.shape[0] > 0:
                row_idx = min(row, int(tensor.shape[0]) - 1)
                values = tensor[row_idx, :]
            else:
                values = tensor.reshape(-1)
            return [int(x) for x in values.detach().to("cpu", dtype=torch.int64).tolist()]

        selected_set = {x for x in _sample(selected) if x >= 0}
        local_set = {x for x in _sample(local) if x >= 0}
        remote_set = {x for x in _sample(remote) if x >= 0}
        return {
            "coverage_ok": selected_set == (local_set | remote_set),
            "disjoint_ok": len(local_set & remote_set) == 0,
            "selected_count": len(selected_set),
            "local_count": len(local_set),
            "remote_count": len(remote_set),
            "missing_from_split": sorted(selected_set - (local_set | remote_set)),
            "overlap": sorted(local_set & remote_set),
        }

    def _get_cached_page_indices(
        self,
        attn_metadata: LServeAttentionMetadata,
        cached_dynamic_sparse_page_idx: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Pick a caller-provided or metadata-provided cached sparse page tensor."""
        if cached_dynamic_sparse_page_idx is not None:
            return cached_dynamic_sparse_page_idx
        if attn_metadata.kv_page_indices is None or attn_metadata.kv_page_indices.ndim != 3:
            return None
        return attn_metadata.kv_page_indices

    def _get_layer_decode_inputs(
        self,
        attn_metadata: LServeAttentionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """Extract layer-local metadata tensors needed by the decode kernels."""
        layer_position = self._resolve_layer_position(attn_metadata)
        retrieval_head_flags = attn_metadata.retrieval_head_flags[layer_position]
        head_rank_table = attn_metadata.head_rank_table[layer_position]
        retrieval_heads = attn_metadata.num_retrieval_kv_heads[layer_position]
        streaming_heads = attn_metadata.num_streaming_kv_heads[layer_position]
        return (
            attn_metadata.retrieval_block_tables[layer_position],
            attn_metadata.streaming_block_tables[layer_position],
            retrieval_head_flags,
            head_rank_table,
            retrieval_heads,
            streaming_heads,
        )

    def _get_component_block_tables(
        self,
        attn_metadata: LServeAttentionMetadata,
        component: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return primary or legacy block tables for one decode component."""
        layer_position = self._resolve_layer_position(attn_metadata)
        use_legacy = _lserve_legacy_pointer_component_enabled(component)
        if (
            use_legacy
            and attn_metadata.legacy_retrieval_block_tables is not None
            and attn_metadata.legacy_streaming_block_tables is not None
        ):
            return (
                attn_metadata.legacy_retrieval_block_tables[layer_position],
                attn_metadata.legacy_streaming_block_tables[layer_position],
            )
        return (
            attn_metadata.retrieval_block_tables[layer_position],
            attn_metadata.streaming_block_tables[layer_position],
        )

    def _get_layer_kv_layout_args(
        self,
        attn_metadata: LServeAttentionMetadata,
    ) -> tuple[int, int, int, int, int, int, int, int]:
        layer_position = self._resolve_layer_position(attn_metadata)
        retrieval_layout = attn_metadata.retrieval_kv_layouts[layer_position]
        streaming_layout = attn_metadata.streaming_kv_layouts[layer_position]
        return (*retrieval_layout, *streaming_layout)

    def _should_split_heterogeneous_decode_batch(
        self,
        q: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
    ) -> bool:
        """Return whether decode rows should be dispatched per request.

        Some LServe decode kernels receive a single batch-level timestep through
        ``attn_metadata.max_seq_len``.  Concurrent serving can batch requests
        with different context lengths, which is unsafe for kernels that still
        use that timestep for page addressing.  Split only that heterogeneous
        case so uniform decode keeps the faster batched path.
        """
        num_reqs = int(attn_metadata.num_reqs)
        if num_reqs <= 1 or int(q.shape[0]) != num_reqs:
            return False
        lengths = attn_metadata.retrieval_context_lens[:num_reqs]
        if lengths.numel() <= 1:
            return False
        return bool(torch.any(lengths != lengths[0]).item())

    def _can_batch_heterogeneous_decode(self) -> bool:
        """Return whether the selected decode kernel is row-length aware."""
        if self.sparse_decode_mode == "pure_dense":
            return True
        return (
            self.kv_quant_granularity == "fine_grained"
            and self.sparse_decode_mode == "sparse"
        )

    def _slice_decode_metadata_for_request(
        self,
        attn_metadata: LServeAttentionMetadata,
        req_idx: int,
    ) -> LServeAttentionMetadata:
        """Build single-request metadata for one heterogeneous decode row."""

        def slice_request_tensor(value: torch.Tensor | None) -> torch.Tensor | None:
            """Slice a request-major tensor when it contains per-request rows."""
            if value is None:
                return None
            if value.ndim > 0 and value.shape[0] >= req_idx + 1:
                return value[req_idx : req_idx + 1].contiguous()
            return value

        def slice_block_tables(
            tables: tuple[torch.Tensor, ...],
        ) -> tuple[torch.Tensor, ...]:
            """Slice request-major LServe block tables for one request."""
            sliced: list[torch.Tensor] = []
            for table in tables:
                if table.ndim > 0 and table.shape[0] >= req_idx + 1:
                    sliced.append(table[req_idx : req_idx + 1].contiguous())
                else:
                    sliced.append(table)
            return tuple(sliced)

        query_start_loc = torch.tensor(
            [0, 1],
            dtype=attn_metadata.query_start_loc.dtype,
            device=attn_metadata.query_start_loc.device,
        )
        seq_len = int(attn_metadata.seq_lens[req_idx].item())
        retrieval_len = int(attn_metadata.retrieval_context_lens[req_idx].item())
        per_request_max_seq_len = max(seq_len, retrieval_len, 1)

        return replace(
            attn_metadata,
            num_reqs=1,
            num_actual_tokens=1,
            seq_lens=attn_metadata.seq_lens[req_idx : req_idx + 1].contiguous(),
            max_seq_len=per_request_max_seq_len,
            query_start_loc=query_start_loc,
            retrieval_block_tables=slice_block_tables(
                attn_metadata.retrieval_block_tables
            ),
            streaming_block_tables=slice_block_tables(
                attn_metadata.streaming_block_tables
            ),
            legacy_retrieval_block_tables=(
                slice_block_tables(attn_metadata.legacy_retrieval_block_tables)
                if attn_metadata.legacy_retrieval_block_tables is not None
                else None
            ),
            legacy_streaming_block_tables=(
                slice_block_tables(attn_metadata.legacy_streaming_block_tables)
                if attn_metadata.legacy_streaming_block_tables is not None
                else None
            ),
            retrieval_context_lens=attn_metadata.retrieval_context_lens[
                req_idx : req_idx + 1
            ].contiguous(),
            streaming_context_lens=attn_metadata.streaming_context_lens[
                req_idx : req_idx + 1
            ].contiguous(),
            kv_page_indices=slice_request_tensor(attn_metadata.kv_page_indices),
            cu_seqlens=query_start_loc,
            padding_offsets=slice_request_tensor(attn_metadata.padding_offsets),
            is_prefilling=slice_request_tensor(attn_metadata.is_prefilling),
            req_ids=(
                attn_metadata.req_ids[req_idx : req_idx + 1]
                if attn_metadata.req_ids is not None
                and len(attn_metadata.req_ids) >= req_idx + 1
                else attn_metadata.req_ids
            ),
        )

    def _get_decode_cu_seqlens(
        self,
        attn_metadata: LServeAttentionMetadata,
    ) -> torch.Tensor:
        """Return decode cumulative query-row offsets for the active requests."""
        cu_seqlens = attn_metadata.cu_seqlens
        if cu_seqlens is None:
            cu_seqlens = attn_metadata.query_start_loc
        return cu_seqlens[: attn_metadata.num_reqs + 1].to(
            device=attn_metadata.query_start_loc.device,
            dtype=torch.int32,
        )

    def _get_metadata_row_cache(
        self,
        attn_metadata: LServeAttentionMetadata,
    ) -> dict[tuple[object, ...], object]:
        """Return per-metadata scratch cache shared across LServe decode helpers."""
        cache = getattr(attn_metadata, "_lserve_decode_row_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            try:
                setattr(attn_metadata, "_lserve_decode_row_cache", cache)
            except AttributeError:
                return {}
        return cache

    def _maybe_expand_decode_inputs(
        self,
        q: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
        retrieval_block_tables: torch.Tensor,
        streaming_block_tables: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expand request-level decode metadata to packed query rows when needed.

        LServe decode metadata is built per request, but eager batched decode can
        pack multiple query rows into ``q`` so that ``q.shape[0]`` equals the sum
        of per-request query lengths rather than ``num_reqs``. The selector and
        decode kernels index batch-sized inputs by the leading dimension of ``q``,
        so this helper repeats request-level block tables and context lengths to
        match packed query rows when the packed layout can be proven from
        ``cu_seqlens`` / ``query_start_loc``. If the packed row count does not
        match the cumulative query lengths, the inputs are returned unchanged so
        other execution modes keep their existing behavior.
        """
        q_rows = int(q.shape[0])
        num_reqs = int(attn_metadata.num_reqs)
        if q_rows == num_reqs:
            return retrieval_block_tables, streaming_block_tables, retrieval_context_lens

        cu_seqlens = self._get_decode_cu_seqlens(attn_metadata)
        query_lens = cu_seqlens[1:] - cu_seqlens[:-1]
        total_query_rows = int(query_lens.sum().item())
        if total_query_rows != q_rows:
            return retrieval_block_tables, streaming_block_tables, retrieval_context_lens

        index_device = retrieval_context_lens.device
        row_req_idx = torch.repeat_interleave(
            torch.arange(num_reqs, device=index_device, dtype=torch.int64),
            query_lens.to(device=index_device, dtype=torch.int64),
        )
        return (
            retrieval_block_tables.index_select(0, row_req_idx).contiguous(),
            streaming_block_tables.index_select(0, row_req_idx).contiguous(),
            retrieval_context_lens.index_select(0, row_req_idx).contiguous(),
        )

    def _get_unified_kv_row_request_indices(
        self,
        attn_metadata: LServeAttentionMetadata,
        num_rows: int,
    ) -> list[int] | None:
        """Map expanded decode rows back to request rows for remote-page fetches."""
        if attn_metadata.req_ids is None:
            return None

        cache = self._get_metadata_row_cache(attn_metadata)
        cache_key = ("row_request_indices", num_rows)
        if cache_key in cache:
            return cast(list[int] | None, cache[cache_key])

        num_req_ids = len(attn_metadata.req_ids)
        if num_rows <= num_req_ids:
            row_req_indices: list[int] | None = list(range(num_rows))
            cache[cache_key] = row_req_indices
            return row_req_indices

        cu_seqlens = self._get_decode_cu_seqlens(attn_metadata)
        query_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).detach().to("cpu")
        if int(query_lens.sum().item()) != num_rows:
            cache[cache_key] = None
            return None
        expanded_indices: list[int] = []
        for req_idx, query_len in enumerate(query_lens.tolist()):
            expanded_indices.extend([req_idx] * int(query_len))
        row_req_indices = (
            expanded_indices if len(expanded_indices) == num_rows else None
        )
        cache[cache_key] = row_req_indices
        return row_req_indices

    def _collect_unified_kv_selected_and_miss_pages_for_row(
        self,
        *,
        row_table: torch.Tensor,
        selected_pages: torch.Tensor,
        retrieval_context_len: int,
    ) -> tuple[int, list[int]]:
        """Count valid selected pages and collect selected remote pages."""
        if row_table.numel() == 0 or selected_pages.numel() == 0:
            return 0, []
        max_logical_pages = _ceil_div(retrieval_context_len, self.tokens_per_block)
        if max_logical_pages <= 0:
            return 0, []

        selected_cpu = selected_pages.detach().reshape(-1).to(
            "cpu",
            dtype=torch.int64,
        )
        row_table_cpu = row_table.detach().to("cpu", dtype=torch.int64)
        selected_page_count = 0
        miss_pages: list[int] = []
        seen: set[int] = set()
        for page_id_value in selected_cpu.tolist():
            page_id = int(page_id_value)
            if (
                page_id < 0
                or page_id >= row_table_cpu.numel()
                or page_id >= max_logical_pages
                or page_id in seen
            ):
                continue
            seen.add(page_id)
            selected_page_count += 1
            block_id = int(row_table_cpu[page_id].item())
            if block_id == LSERVE_REMOTE_BLOCK_ID:
                miss_pages.append(page_id)
        return selected_page_count, miss_pages

    def _collect_unified_kv_selected_and_miss_pages_for_rows(
        self,
        *,
        retrieval_block_tables: torch.Tensor,
        selected_pages: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
    ) -> list[tuple[int, list[int]]]:
        """Batch selected-page miss collection with one GPU-to-CPU sync.

        The per-row helper above is intentionally simple, but calling it on CUDA
        tensors creates a small host sync per decode row and copies the full block
        table row.  This batched path gathers only the selected block ids on the
        tensor device, then copies compact selected-page/block-id rows to CPU once.
        """
        num_rows = int(retrieval_block_tables.shape[0])
        if num_rows == 0:
            return []
        empty_result = [(0, []) for _ in range(num_rows)]
        if (
            retrieval_block_tables.numel() == 0
            or selected_pages.numel() == 0
            or retrieval_context_lens.numel() == 0
        ):
            return empty_result

        row_tables = retrieval_block_tables[:num_rows].detach()
        num_table_pages = int(row_tables.shape[1]) if row_tables.ndim == 2 else 0
        if num_table_pages <= 0:
            return empty_result

        selected_rows = selected_pages[:num_rows].detach().reshape(num_rows, -1)
        if selected_rows.shape[1] == 0:
            return empty_result

        table_device = row_tables.device
        selected_on_table = selected_rows.to(device=table_device, dtype=torch.int64)
        context_lens = retrieval_context_lens[:num_rows].detach().to(
            device=table_device,
            dtype=torch.int64,
        )
        context_lens = torch.clamp(context_lens, min=0)
        max_logical_pages = torch.div(
            context_lens + (self.tokens_per_block - 1),
            self.tokens_per_block,
            rounding_mode="floor",
        )
        valid_mask = (
            (selected_on_table >= 0)
            & (selected_on_table < num_table_pages)
            & (selected_on_table < max_logical_pages.unsqueeze(1))
        )
        safe_page_ids = selected_on_table.clamp(0, num_table_pages - 1)
        selected_block_ids = row_tables.gather(1, safe_page_ids)

        selected_cpu = selected_on_table.to("cpu", dtype=torch.int64)
        valid_cpu = valid_mask.to("cpu")
        block_cpu = selected_block_ids.to("cpu", dtype=torch.int64)

        results: list[tuple[int, list[int]]] = []
        for row_idx in range(num_rows):
            selected_page_count = 0
            miss_pages: list[int] = []
            seen: set[int] = set()
            for page_id_value, block_id_value, is_valid in zip(
                selected_cpu[row_idx].tolist(),
                block_cpu[row_idx].tolist(),
                valid_cpu[row_idx].tolist(),
            ):
                if not is_valid:
                    continue
                page_id = int(page_id_value)
                if page_id in seen:
                    continue
                seen.add(page_id)
                selected_page_count += 1
                if int(block_id_value) == LSERVE_REMOTE_BLOCK_ID:
                    miss_pages.append(page_id)
            results.append((selected_page_count, miss_pages))
        return results

    def _collect_unified_kv_misses_for_row(
        self,
        *,
        row_table: torch.Tensor,
        selected_pages: torch.Tensor,
        retrieval_context_len: int,
    ) -> list[int]:
        """Collect selected logical retrieval pages whose local block id is remote."""
        return self._collect_unified_kv_selected_and_miss_pages_for_row(
            row_table=row_table,
            selected_pages=selected_pages,
            retrieval_context_len=retrieval_context_len,
        )[1]

    def _build_unified_kv_pointer_table(
        self,
        *,
        retrieval_block_tables: torch.Tensor,
        row_request_indices: list[int],
        fetched_ptrs_by_request: dict[int, dict[int, tuple[int, int]]],
        retrieval_layout: tuple[int, int, int, int],
    ) -> torch.Tensor:
        """Build a temporary K/V pointer table that can reference staged pages."""
        base_k_ptr, base_v_ptr, bytes_per_block_k, bytes_per_block_v = (
            retrieval_layout
        )
        table_cpu = retrieval_block_tables.detach().to("cpu", dtype=torch.int64)
        pointer_np = np.zeros(
            (table_cpu.shape[0], 2, table_cpu.shape[1]),
            dtype=np.int64,
        )
        for row_idx in range(table_cpu.shape[0]):
            fetched_ptrs = fetched_ptrs_by_request.get(
                row_request_indices[row_idx],
                {},
            )
            for page_id in range(table_cpu.shape[1]):
                fetched = fetched_ptrs.get(page_id)
                if fetched is not None:
                    pointer_np[row_idx, 0, page_id] = fetched[0]
                    pointer_np[row_idx, 1, page_id] = fetched[1]
                    continue
                block_id = int(table_cpu[row_idx, page_id].item())
                if block_id >= 0:
                    pointer_np[row_idx, 0, page_id] = (
                        base_k_ptr + block_id * bytes_per_block_k
                    )
                    pointer_np[row_idx, 1, page_id] = (
                        base_v_ptr + block_id * bytes_per_block_v
                    )
        return torch.from_numpy(pointer_np).to(
            device=retrieval_block_tables.device,
            non_blocking=False,
        )

    def _copy_unified_kv_staging_pages_to_blocks(
        self,
        *,
        staging_base_ptr: int,
        page_stride: int,
        target_block_ids: Sequence[int],
        staging_indices: Sequence[int],
        retrieval_layout: tuple[int, int, int, int],
        device: torch.device,
    ) -> bool:
        """Copy PK/TMA staging pages into existing decode KV cache blocks.

        Thin wrapper over the module-level
        :func:`copy_unified_kv_staging_pages_to_blocks`, resolving ``base_k_ptr``
        from ``retrieval_layout`` and using the current CUDA stream.
        """
        try:
            base_k_ptr = int(retrieval_layout[0])
        except (TypeError, ValueError, IndexError):
            return False
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        return copy_unified_kv_staging_pages_to_blocks(
            staging_base_ptr=staging_base_ptr,
            page_stride=page_stride,
            target_block_ids=target_block_ids,
            staging_indices=staging_indices,
            base_k_ptr=base_k_ptr,
            device=device,
            stream_ptr=stream_ptr,
        )

    def _maybe_install_pk_lru_pages_from_staging(
        self,
        *,
        attn_metadata: LServeAttentionMetadata,
        retrieval_block_tables: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
        dynamic_sparse_page_idx: torch.Tensor,
        selected_rows: torch.Tensor,
        block_tables_i32: torch.Tensor,
        row_request_indices: list[int],
        remote_page_table: torch.Tensor,
        remote_page_counts: torch.Tensor,
        staging_base_ptr: int,
        page_stride: int,
        retrieval_layout: tuple[int, int, int, int],
        request_tag: int | None = None,
        pk_miss_count: int | None = None,
        remote_page_ids: torch.Tensor | None = None,
        local_page_ids: torch.Tensor | None = None,
        local_page_counts: torch.Tensor | None = None,
        install_wait_event: "torch.cuda.Event | None" = None,
    ) -> None:
        """Dispatch the PK/TMA LRU install inline, on a background thread, or on
        a dedicated background process.

        The install only benefits *future* decode steps (the current step reads
        remote pages straight from staging), so it can run off the critical path.
        ``LSERVE_UNIFIED_KV_LRU_INSTALL_MODE`` selects ``inline`` / ``thread`` /
        ``process``. In ``thread``/``process`` modes the job reads the *live*
        staging buffer on the worker's own stream, overlapping this layer's GPU
        attention; the next PK fetch drains the worker before overwriting staging
        (see ``_pk_fetch_remote_pointer_table``). All ``attn_metadata`` reads
        happen here on the main thread; the worker sees only immutable scalars /
        CPU tensors, never the reused metadata object. ``process`` mode falls
        back to ``thread`` if the worker/CUDA-IPC handshake cannot be set up.
        """
        # Snapshot the metadata scalars now, on the main thread. attn_metadata is
        # reused/mutated across layers, so the worker must not read it later.
        layer_position = self._resolve_layer_position(attn_metadata)
        layer_name = attn_metadata.layer_names[layer_position]
        retrieval_group_idx = attn_metadata.retrieval_group_idx
        req_ids = (
            list(attn_metadata.req_ids)
            if attn_metadata.req_ids is not None
            else None
        )
        max_seq_len = int(attn_metadata.max_seq_len)

        run_kwargs: dict[str, object] = dict(
            layer_position=layer_position,
            layer_name=layer_name,
            retrieval_group_idx=retrieval_group_idx,
            req_ids=req_ids,
            max_seq_len=max_seq_len,
            retrieval_block_tables=retrieval_block_tables,
            retrieval_context_lens=retrieval_context_lens,
            dynamic_sparse_page_idx=dynamic_sparse_page_idx,
            selected_rows=selected_rows,
            block_tables_i32=block_tables_i32,
            row_request_indices=row_request_indices,
            remote_page_table=remote_page_table,
            remote_page_counts=remote_page_counts,
            page_stride=page_stride,
            retrieval_layout=retrieval_layout,
            request_tag=request_tag,
            pk_miss_count=pk_miss_count,
            remote_page_ids=remote_page_ids,
            local_page_ids=local_page_ids,
            local_page_counts=local_page_counts,
        )

        mode = _lserve_unified_kv_lru_install_mode()

        # Process mode: go straight to the async CPU-worker offload. It self-guards
        # (re-checks enabled / group / req_ids / remote+local ids / miss>0 / rows>0)
        # and returns False to decline, so the previous outer ``can_offload`` gate
        # was redundant for this path. On success the install runs off the critical
        # path; return.
        if mode == "process" and self._try_submit_lru_install_process(
            layer_position=layer_position,
            layer_name=layer_name,
            retrieval_group_idx=retrieval_group_idx,
            req_ids=req_ids,
            max_seq_len=max_seq_len,
            retrieval_block_tables=retrieval_block_tables,
            retrieval_context_lens=retrieval_context_lens,
            row_request_indices=row_request_indices,
            remote_page_table=remote_page_table,
            remote_page_counts=remote_page_counts,
            staging_base_ptr=staging_base_ptr,
            page_stride=page_stride,
            retrieval_layout=retrieval_layout,
            request_tag=request_tag,
            pk_miss_count=pk_miss_count,
            remote_page_ids=remote_page_ids,
            local_page_ids=local_page_ids,
            local_page_counts=local_page_counts,
        ):
            return

        # Thread mode: offload to the background thread only when there is real
        # work; degenerate cases fall through to the cheap inline skip below.
        can_offload_thread = (
            mode == "thread"
            and is_lserve_unified_kv_lru_enabled()
            and retrieval_group_idx is not None
            and req_ids is not None
            and remote_page_table.numel() != 0
            and int(retrieval_block_tables.shape[0]) != 0
            and pk_miss_count is not None
            and int(pk_miss_count) > 0
            and staging_base_ptr > 0
            and page_stride > 0
            and retrieval_block_tables.device.type == "cuda"
        )
        if can_offload_thread:
            # The job reads the *live* staging buffer on the worker stream; the
            # next PK fetch drains first.
            from vllm.v1.attention.backends.lserve_lru_install_worker import (
                get_lru_install_worker,
            )

            worker = get_lru_install_worker()

            # Plan B: run the WHOLE install as one GIL-free C++ call on the worker
            # thread so it genuinely overlaps this layer's attention. The Python
            # core (run_pk_lru_install_core) holds the GIL across .tolist()/the
            # per-request loop/plan-dict marshalling, which is why thread mode used
            # to stall the decode main loop. Fall back to the Python core when the
            # flag is off or the extension wasn't rebuilt with the fused entry.
            # Under RECORD_METRICS the fused path still runs and records a light
            # installed_pages record (for the identical 对拍); the Python core's
            # richer per-request detail is available with THREAD_FUSED=0.
            use_fused = (
                _lserve_unified_kv_lru_thread_fused_enabled()
                and _lserve_lru_install_fused_available()
            )
            if use_fused:
                def _job() -> None:
                    self._run_pk_lru_install_fused(
                        staging_base_ptr=int(staging_base_ptr), **run_kwargs
                    )
            else:
                def _job() -> None:
                    self._run_pk_lru_install(
                        staging_base_ptr=int(staging_base_ptr), **run_kwargs
                    )

            worker.submit(
                retrieval_block_tables.device, _job, wait_event=install_wait_event,
            )
            return

        # inline mode, or a declined process/thread offload (e.g. no miss pages):
        # run inline -- cheap, records skip metrics, no worker spin.
        self._run_pk_lru_install(
            staging_base_ptr=staging_base_ptr, **run_kwargs
        )

    def _try_submit_lru_install_process(
        self,
        *,
        layer_position: int,
        layer_name: str,
        retrieval_group_idx: int | None,
        req_ids: list[str] | None,
        max_seq_len: int,
        retrieval_block_tables: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
        row_request_indices: list[int],
        remote_page_table: torch.Tensor,
        remote_page_counts: torch.Tensor,
        staging_base_ptr: int,
        page_stride: int,
        retrieval_layout: tuple[int, int, int, int],
        request_tag: int | None,
        pk_miss_count: int | None,
        remote_page_ids: torch.Tensor | None,
        local_page_ids: torch.Tensor | None,
        local_page_counts: torch.Tensor | None,
    ) -> bool:
        """Offload LRU *planning* to the CPU worker asynchronously.

        Returns ``False`` to fall back to thread/inline. Pipeline (single snapshot
        buffer): snapshot this layer's fetched staging pages into a decode-owned
        buffer (so they survive staging reuse), fire the plan request WITHOUT
        blocking, and record it as ``pending``. The previous layer's pending is
        collected + applied (copy snapshot->KV + commit decode's book) at the next
        fetch, so the heavy planning overlaps this layer's attention on the
        worker's own CPU core.
        """
        if (
            not is_lserve_unified_kv_lru_enabled()
            or retrieval_group_idx is None
            or req_ids is None
            or remote_page_ids is None
            or local_page_ids is None
            or local_page_counts is None
            or retrieval_block_tables.ndim != 2
            or pk_miss_count is None
            or int(pk_miss_count) <= 0
        ):
            return False
        num_rows = int(retrieval_block_tables.shape[0])
        if num_rows == 0:
            return False

        from vllm.v1.attention.backends.lserve_lru_install_process_worker import (
            get_lru_install_process_worker,
        )

        worker = get_lru_install_process_worker()
        if worker.is_failed:
            return False
        if not worker.is_started and not worker.ensure_started(
            _lserve_unified_kv_lru_install_cpu_core()
        ):
            return False

        request_ids = [str(r) for r in req_ids]

        # Snapshot the fetched staging pages (before staging is reused) + pack the
        # 6 plan inputs. Prefer ONE C++ call that does snapshot(D2D)+pack+D2H;
        # fall back to separate snapshot + (C++ or torch) pack.
        device = retrieval_block_tables.device
        try:
            base_k_ptr = int(retrieval_layout[0])
        except (TypeError, ValueError, IndexError):
            base_k_ptr = 0
        nbytes = int(pk_miss_count) * int(page_stride)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream

        # Async-send pipeline: pack + async D2H off the critical path, defer the
        # worker send to the next layer's fetch (see the flag docstring).
        if _lserve_unified_kv_lru_async_send_enabled():
            return self._try_submit_lru_install_process_async(
                worker=worker,
                request_ids=request_ids,
                layer_name=layer_name,
                retrieval_group_idx=retrieval_group_idx,
                max_seq_len=max_seq_len,
                num_rows=num_rows,
                row_request_indices=row_request_indices,
                retrieval_context_lens=retrieval_context_lens,
                remote_page_counts=remote_page_counts,
                local_page_counts=local_page_counts,
                remote_page_ids=remote_page_ids,
                remote_page_table=remote_page_table,
                local_page_ids=local_page_ids,
                staging_base_ptr=staging_base_ptr,
                page_stride=page_stride,
                base_k_ptr=base_k_ptr,
                device=device,
                nbytes=nbytes,
                stream_ptr=stream_ptr,
            )

        try:
            rb = int(remote_page_ids.shape[1]) if remote_page_ids.ndim == 2 else 0
            lb = int(local_page_ids.shape[1]) if local_page_ids.ndim == 2 else 0

            # Install source for the deferred apply. Normally a decode-owned
            # snapshot buffer (survives staging reuse). With skip-snapshot the
            # apply reads LIVE staging directly (valid only in the depth-1
            # apply-before-next-fetch pipeline; experimental).
            skip_snapshot = _lserve_unified_kv_lru_skip_snapshot()
            if skip_snapshot:
                install_source_ptr = int(staging_base_ptr)
            else:
                snap_buf = _get_lru_snap_buf(nbytes, device)
                install_source_ptr = int(snap_buf.data_ptr())

            try:
                from vllm.v1.attention.backends.lserve_tma_fetch import (
                    _load_extension,
                )
                _ext = _load_extension()
            except Exception:
                _ext = None

            packed_cpu = None
            # Preferred: single C++ call = snapshot (D2D) + pack + D2H. Skipped in
            # skip-snapshot mode (no D2D); pack-only path is used instead.
            if (
                not skip_snapshot
                and _ext is not None
                and hasattr(_ext, "snapshot_and_pack_lru_inputs")
            ):
                try:
                    packed_cpu = _ext.snapshot_and_pack_lru_inputs(
                        int(staging_base_ptr),
                        install_source_ptr,
                        int(nbytes),
                        retrieval_context_lens,
                        remote_page_counts,
                        local_page_counts,
                        remote_page_ids,
                        remote_page_table,
                        local_page_ids,
                        int(num_rows),
                    ).contiguous()
                except Exception:
                    packed_cpu = None

            if packed_cpu is None:
                # Fallback: snapshot separately (unless skipping), then pack
                # (C++ pack or torch).
                if not skip_snapshot and _snapshot_lru_staging(
                    int(staging_base_ptr), nbytes, device, stream_ptr
                ) <= 0:
                    return False
                try:
                    if _ext is not None and hasattr(_ext, "pack_lru_plan_inputs"):
                        packed_cpu = _ext.pack_lru_plan_inputs(
                            retrieval_context_lens,
                            remote_page_counts,
                            local_page_counts,
                            remote_page_ids,
                            remote_page_table,
                            local_page_ids,
                            int(num_rows),
                        ).contiguous()
                except Exception:
                    packed_cpu = None
                if packed_cpu is None:
                    def _row(t: torch.Tensor) -> torch.Tensor:
                        return t[:num_rows].to(torch.int32).reshape(-1)

                    packed_gpu = torch.cat([
                        _row(retrieval_context_lens),
                        _row(remote_page_counts),
                        _row(local_page_counts),
                        _row(remote_page_ids),
                        _row(remote_page_table),
                        _row(local_page_ids),
                    ])
                    packed_cpu = packed_gpu.to("cpu").to(torch.int64).contiguous()

            plan_msg: dict[str, object] = {
                "request_ids": request_ids,
                "layer_name": layer_name,
                "group_idx": int(retrieval_group_idx),
                "num_rows": num_rows,
                "remote_budget": rb,
                "local_budget": lb,
                "row_request_indices": list(row_request_indices[:num_rows]),
                "packed": packed_cpu,
                "fallback_access_step": int(max_seq_len),
            }
        except Exception:
            logger.warning(
                "LServe LRU process install: failed to build plan message; "
                "falling back to thread install.",
                exc_info=True,
            )
            return False

        if not worker.send_plan_request(plan_msg):
            return False

        global _LSERVE_LRU_PROC_PENDING
        _LSERVE_LRU_PROC_PENDING = {
            # Source the deferred apply copies from: the snapshot buffer, or live
            # staging when skip-snapshot is on.
            "snap_ptr": install_source_ptr,
            "page_stride": int(page_stride),
            "base_k_ptr": base_k_ptr,
            "device": device,
            "request_ids": request_ids,
            "layer_name": layer_name,
            "group_idx": int(retrieval_group_idx),
            "layer_idx": self.layer_idx,
        }
        return True

    def _try_submit_lru_install_process_async(
        self,
        *,
        worker: object,
        request_ids: list[str],
        layer_name: str,
        retrieval_group_idx: int,
        max_seq_len: int,
        num_rows: int,
        row_request_indices: list[int],
        retrieval_context_lens: torch.Tensor,
        remote_page_counts: torch.Tensor,
        local_page_counts: torch.Tensor,
        remote_page_ids: torch.Tensor,
        remote_page_table: torch.Tensor,
        local_page_ids: torch.Tensor,
        staging_base_ptr: int,
        page_stride: int,
        base_k_ptr: int,
        device: torch.device,
        nbytes: int,
        stream_ptr: int,
    ) -> bool:
        """Async-send phase 1 (see ``_lserve_unified_kv_lru_async_send_enabled``).

        Snapshot staging into a 2-slot ring (async D2D), pack the 6 inputs on GPU
        and copy them D2H *asynchronously* into a pinned ring slot guarded by a
        CUDA event, and record it as ``_LSERVE_LRU_PROC_PENDING_SEND`` -- WITHOUT
        blocking on the D2H and WITHOUT sending. The send happens next layer in
        ``_flush_pending_lru_send`` (by when the copy has completed for free).
        """
        global _LSERVE_LRU_PROC_PENDING_SEND, _LSERVE_LRU_ASYNC_COUNTER
        try:
            rb = int(remote_page_ids.shape[1]) if remote_page_ids.ndim == 2 else 0
            lb = int(local_page_ids.shape[1]) if local_page_ids.ndim == 2 else 0
            slot = _LSERVE_LRU_ASYNC_COUNTER % 2

            # Snapshot staging -> ring slot + pack the 6 inputs. Prefer ONE C++
            # call (snapshot D2D + pack) that returns the packed tensor STILL ON
            # GPU with no sync -- so the ~100µs "wait for the GPU" of a sync D2H
            # never lands on the decode critical path. Fall back to a ctypes
            # snapshot + torch pack when the extension lacks the symbol.
            snap_buf = _get_lru_snap_buf_slot(nbytes, device, slot)
            snap_ptr = int(snap_buf.data_ptr())
            install_source_ptr = snap_ptr

            packed_gpu = None
            try:
                from vllm.v1.attention.backends.lserve_tma_fetch import (
                    _load_extension,
                )
                _ext = _load_extension()
            except Exception:
                _ext = None
            if _ext is not None and hasattr(
                _ext, "snapshot_and_pack_lru_inputs_gpu"
            ):
                try:
                    packed_gpu = _ext.snapshot_and_pack_lru_inputs_gpu(
                        int(staging_base_ptr),
                        snap_ptr,
                        int(nbytes),
                        retrieval_context_lens,
                        remote_page_counts,
                        local_page_counts,
                        remote_page_ids,
                        remote_page_table,
                        local_page_ids,
                        int(num_rows),
                    )
                except Exception:
                    packed_gpu = None

            if packed_gpu is None:
                # Fallback: ctypes snapshot + torch pack (more Python dispatch;
                # the C++ path above is what makes async-send actually pay off).
                if _snapshot_lru_staging_into(
                    int(staging_base_ptr), snap_buf, nbytes, device, stream_ptr
                ) <= 0:
                    return False

                def _row(t: torch.Tensor) -> torch.Tensor:
                    return t[:num_rows].to(torch.int32).reshape(-1)

                packed_gpu = torch.cat([
                    _row(retrieval_context_lens),
                    _row(remote_page_counts),
                    _row(local_page_counts),
                    _row(remote_page_ids),
                    _row(remote_page_table),
                    _row(local_page_ids),
                ]).to(torch.int64)

            # Async D2H into the pinned ring slot; the event fires when done.
            n = int(packed_gpu.numel())
            pinned = _get_lru_pinned_slot(n, slot)
            pinned[:n].copy_(packed_gpu, non_blocking=True)
            event = _get_lru_event_slot(slot)
            event.record()

            plan_msg: dict[str, object] = {
                "request_ids": request_ids,
                "layer_name": layer_name,
                "group_idx": int(retrieval_group_idx),
                "num_rows": num_rows,
                "remote_budget": rb,
                "local_budget": lb,
                "row_request_indices": list(row_request_indices[:num_rows]),
                "fallback_access_step": int(max_seq_len),
                # "packed" is filled from the pinned buffer at flush time.
            }
            _LSERVE_LRU_PROC_PENDING_SEND = {
                "pinned": pinned,
                "n": n,
                "event": event,
                # Keep the GPU source alive until the async D2H is flushed, so the
                # caching allocator can't reuse its block before the copy runs.
                "packed_gpu": packed_gpu,
                "plan_msg": plan_msg,
                "worker": worker,
                "snap_ptr": install_source_ptr,
                "page_stride": int(page_stride),
                "base_k_ptr": base_k_ptr,
                "device": device,
                "request_ids": request_ids,
                "layer_name": layer_name,
                "group_idx": int(retrieval_group_idx),
                "layer_idx": self.layer_idx,
            }
            _LSERVE_LRU_ASYNC_COUNTER += 1
            return True
        except Exception:
            logger.warning(
                "LServe LRU async submit failed; falling back to thread install.",
                exc_info=True,
            )
            return False

    def _run_pk_lru_install(
        self,
        *,
        layer_position: int,
        layer_name: str,
        retrieval_group_idx: int | None,
        req_ids: list[str] | None,
        max_seq_len: int,
        retrieval_block_tables: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
        dynamic_sparse_page_idx: torch.Tensor,
        selected_rows: torch.Tensor,
        block_tables_i32: torch.Tensor,
        row_request_indices: list[int],
        remote_page_table: torch.Tensor,
        remote_page_counts: torch.Tensor,
        staging_base_ptr: int,
        page_stride: int,
        retrieval_layout: tuple[int, int, int, int],
        request_tag: int | None = None,
        pk_miss_count: int | None = None,
        remote_page_ids: torch.Tensor | None = None,
        local_page_ids: torch.Tensor | None = None,
        local_page_counts: torch.Tensor | None = None,
    ) -> None:
        """Install PK/TMA-fetched staging pages into LRU-selected local blocks.

        ``staging_base_ptr`` is the base of the pages to copy from: live staging
        in the synchronous path, or a compute-stream snapshot in the async path.
        Metadata is passed as immutable scalars so this may run on a worker
        thread without touching the reused ``attn_metadata`` object.

        Thin wrapper over the module-level :func:`run_pk_lru_install_core` (which
        is also called by the background install *process*). ``base_k_ptr`` is
        resolved from ``retrieval_layout`` and copies run on the current stream.
        """
        try:
            base_k_ptr = int(retrieval_layout[0])
        except (TypeError, ValueError, IndexError):
            base_k_ptr = 0
        table_device = retrieval_block_tables.device
        stream_ptr = torch.cuda.current_stream(table_device).cuda_stream
        run_pk_lru_install_core(
            layer_idx=self.layer_idx,
            layer_position=layer_position,
            layer_name=layer_name,
            retrieval_group_idx=retrieval_group_idx,
            req_ids=req_ids,
            max_seq_len=max_seq_len,
            num_rows=int(retrieval_block_tables.shape[0]),
            max_table_len=(
                int(retrieval_block_tables.shape[1])
                if retrieval_block_tables.ndim == 2
                else 0
            ),
            block_table_ndim=int(retrieval_block_tables.ndim),
            device=table_device,
            row_request_indices=row_request_indices,
            retrieval_context_lens=retrieval_context_lens,
            remote_page_table=remote_page_table,
            remote_page_counts=remote_page_counts,
            staging_base_ptr=staging_base_ptr,
            base_k_ptr=base_k_ptr,
            page_stride=page_stride,
            stream_ptr=stream_ptr,
            request_tag=request_tag,
            pk_miss_count=pk_miss_count,
            remote_page_ids=remote_page_ids,
            local_page_ids=local_page_ids,
            local_page_counts=local_page_counts,
        )

    def _run_pk_lru_install_fused(
        self,
        *,
        layer_name: str,
        retrieval_group_idx: int | None,
        req_ids: list[str] | None,
        max_seq_len: int,
        retrieval_block_tables: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
        row_request_indices: list[int],
        remote_page_table: torch.Tensor,
        remote_page_counts: torch.Tensor,
        staging_base_ptr: int,
        page_stride: int,
        retrieval_layout: tuple[int, int, int, int],
        pk_miss_count: int | None = None,
        remote_page_ids: torch.Tensor | None = None,
        local_page_ids: torch.Tensor | None = None,
        local_page_counts: torch.Tensor | None = None,
        **_ignored: object,
    ) -> None:
        """Plan B fast path: the entire LRU install in one GIL-free C++ call.

        Mirrors :meth:`_run_pk_lru_install`, but calls ``ext.run_lru_install_fused``
        (plan + staging->KV scatter + commit inside C++, GIL released the whole
        time) instead of the Python ``run_pk_lru_install_core`` whose GIL-held
        glue used to stall the decode main loop. Runs on the background worker
        thread inside its CUDA-stream context, so the C++ scatter uses that worker
        stream (``getCurrentCUDAStream``) -- identical stream semantics to the
        legacy thread path. Selection between this and the Python core happens at
        dispatch (metrics off + flag on + symbol present); the guards here only
        mirror the core's cheap skips (no work to do), which are safe because a
        skipped install just leaves those pages to be re-fetched remotely.
        """
        if (
            retrieval_group_idx is None
            or req_ids is None
            or remote_page_ids is None
            or local_page_ids is None
            or local_page_counts is None
            or retrieval_block_tables.ndim != 2
            or pk_miss_count is None
            or int(pk_miss_count) <= 0
        ):
            return
        num_rows = int(retrieval_block_tables.shape[0])
        if num_rows == 0:
            return
        try:
            base_k_ptr = int(retrieval_layout[0])
        except (TypeError, ValueError, IndexError):
            base_k_ptr = 0
        if base_k_ptr <= 0 or int(staging_base_ptr) <= 0 or int(page_stride) <= 0:
            return

        from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension
        ext = _load_extension()
        # Keep the worker thread's GIL-held glue near zero: pass row_request as a
        # plain list (-> std::vector, no torch.tensor build) and the compact inputs
        # RAW (no [:num_rows] slice, no .contiguous()). The fused C++ makes them
        # contiguous, packs, and D2Hs internally with the GIL released, and takes
        # num_rows from the request-index list length. Minimising Python here is
        # what stops the worker stalling the decode main thread at submit time.
        summary = ext.run_lru_install_fused(
            request_ids=[str(request_id) for request_id in req_ids],
            layer_name=layer_name,
            group_idx=int(retrieval_group_idx),
            row_request_indices=list(row_request_indices[:num_rows]),
            context_lens=retrieval_context_lens,
            remote_page_ids=remote_page_ids,
            remote_page_table=remote_page_table,
            remote_page_counts=remote_page_counts,
            local_page_ids=local_page_ids,
            local_page_counts=local_page_counts,
            fallback_access_step=int(max_seq_len),
            staging_base_ptr=int(staging_base_ptr),
            base_k_ptr=int(base_k_ptr),
            page_stride=int(page_stride),
        )
        # Light metric (installed_pages) for the same-node identical 对拍. The
        # fused entry doesn't emit per-request detail; use THREAD_FUSED=0 for that.
        if _lserve_pk_fire_and_wait_metrics_enabled():
            _record_lserve_pk_lru_metrics({
                "event": "lserve_pk_lru_install",
                "layer": layer_name,
                "layer_idx": self.layer_idx,
                "group_idx": int(retrieval_group_idx),
                "installed_pages": int(summary.get("installed_pages", 0)),
                "install_mode": "thread_fused",
            })

    def _maybe_fetch_unified_kv_selector_stats(
        self,
        *,
        attn_metadata: LServeAttentionMetadata,
        retrieval_block_tables: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor]]:
        """Build compact stats pointers for all sidecar-covered selector pages."""
        if (
            not _lserve_unified_kv_attention_fetch_enabled()
            or retrieval_block_tables.ndim != 2
            or retrieval_block_tables.numel() == 0
            or attn_metadata.req_ids is None
            or attn_metadata.retrieval_group_idx is None
            or not has_kv_transfer_group()
        ):
            return retrieval_block_tables, None, []

        num_rows = int(retrieval_block_tables.shape[0])
        row_request_indices = self._get_unified_kv_row_request_indices(
            attn_metadata,
            num_rows,
        )
        if row_request_indices is None:
            return retrieval_block_tables, None, []

        layer_position = self._resolve_layer_position(attn_metadata)
        stats_offset, stats_bytes = attn_metadata.retrieval_stats_layouts[
            layer_position
        ]
        if stats_offset <= 0 or stats_bytes <= 0:
            return retrieval_block_tables, None, []

        table_device = retrieval_block_tables.device
        num_table_pages = int(retrieval_block_tables.shape[1])

        # Active requests = unique valid request indices in this batch, derived
        # from the CPU row_request_indices list -- NO GPU->CPU sync. Fetching the
        # sidecar for a request whose rows happen to have zero selector pages is
        # harmless: the pointer table yields 0 (invalid) for those rows.
        active_req_indices: list[int] = []
        seen_req_indices: set[int] = set()
        for req_idx in row_request_indices:
            if req_idx >= len(attn_metadata.req_ids) or req_idx in seen_req_indices:
                continue
            seen_req_indices.add(req_idx)
            active_req_indices.append(req_idx)
        if not active_req_indices:
            return retrieval_block_tables, None, []

        connector = get_kv_transfer_group()
        sidecar_method = getattr(connector, "get_lserve_decode_all_page_stats", None)
        if sidecar_method is None:
            raise RuntimeError(
                "LServe Unified KV selector needs remote page stats, but the "
                "active KV connector does not support the decode stats sidecar."
            )

        layer_name = attn_metadata.layer_names[layer_position]
        sidecar_stats_by_req: dict[int, torch.Tensor] = {}
        sidecar_tensors: list[torch.Tensor] = []
        for req_idx in active_req_indices:
            page_stats = sidecar_method(
                request_id=attn_metadata.req_ids[req_idx],
                layer_name=layer_name,
                group_idx=attn_metadata.retrieval_group_idx,
            )
            if (
                page_stats is None
                or page_stats.ndim != 2
                or page_stats.element_size() != 1
                or int(page_stats.shape[1]) != stats_bytes
            ):
                raise RuntimeError(
                    "LServe Unified KV decode stats sidecar is missing or "
                    "invalid for "
                    f"request={attn_metadata.req_ids[req_idx]!r} "
                    f"layer={layer_name!r} "
                    f"shape={None if page_stats is None else tuple(page_stats.shape)}."
                )
            sidecar_stats_by_req[req_idx] = page_stats
            sidecar_tensors.append(page_stats)

        # Per-request sidecar arrays indexed by request idx (0 = no sidecar). Tiny
        # loop over active requests only; NO per-row torch.tensor builds here.
        num_reqs = len(attn_metadata.req_ids)
        req_base_ptrs = [0] * num_reqs
        req_pages = [0] * num_reqs
        for req_idx, stats in sidecar_stats_by_req.items():
            req_base_ptrs[req_idx] = stats.data_ptr()
            req_pages[req_idx] = int(stats.shape[0])

        context_lens_i64 = retrieval_context_lens[:num_rows].to(
            device=table_device, dtype=torch.int64
        )

        if _lserve_unified_kv_selector_fused_available():
            # Deep-fused path: the per-row gather (row -> request -> base_ptr /
            # pages), the valid-row mask, max_logical_pages, and the pointer table
            # are ALL done in C++/CUDA. Python only passes small lists -- no per-row
            # Python loop, no 3x torch.tensor(list) H2D, no GPU->CPU sync.
            from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension
            stats_pointer_table = _load_extension().build_selector_stats_table_from_reqs(
                context_lens_i64,
                list(row_request_indices[:num_rows]),
                req_base_ptrs,
                req_pages,
                int(self.tokens_per_block),
                num_table_pages,
                stats_bytes,
            )
        else:
            # Legacy path: assemble per-row tensors in Python, then aten arithmetic
            # + the separate pointer-table build.
            row_stats_base_ptrs = [
                req_base_ptrs[r] if 0 <= r < num_reqs else 0
                for r in row_request_indices[:num_rows]
            ]
            row_stats_pages = [
                req_pages[r] if 0 <= r < num_reqs else 0
                for r in row_request_indices[:num_rows]
            ]
            stats_base_ptrs = torch.tensor(
                row_stats_base_ptrs, device=table_device, dtype=torch.int64
            )
            stats_pages = torch.tensor(
                row_stats_pages, device=table_device, dtype=torch.int64
            )
            valid_req_rows = torch.tensor(
                [r < num_reqs for r in row_request_indices[:num_rows]],
                device=table_device,
                dtype=torch.bool,
            )
            selector_context_lens = torch.clamp(context_lens_i64 - 1, min=0)
            max_logical_pages = torch.div(
                selector_context_lens + (self.tokens_per_block - 1),
                self.tokens_per_block,
                rounding_mode="floor",
            )
            max_logical_pages = torch.clamp(
                max_logical_pages, min=0, max=num_table_pages
            )
            stats_pointer_table = self._get_kernels().build_selector_stats_pointer_table(
                max_logical_pages.contiguous(),
                stats_base_ptrs,
                stats_pages,
                valid_req_rows,
                stats_bytes,
                num_table_pages,
            )
        return retrieval_block_tables, stats_pointer_table, sidecar_tensors

    def _maybe_fetch_unified_kv_remote_pages(
        self,
        *,
        attn_metadata: LServeAttentionMetadata,
        retrieval_block_tables: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
        dynamic_sparse_page_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Fetch selected remote retrieval pages and return a decode pointer table."""
        if (
            not _lserve_unified_kv_attention_fetch_enabled()
            or retrieval_block_tables.ndim != 2
            or dynamic_sparse_page_idx.numel() == 0
            or attn_metadata.req_ids is None
            or attn_metadata.retrieval_group_idx is None
            or not has_kv_transfer_group()
        ):
            return retrieval_block_tables, []

        num_rows = int(retrieval_block_tables.shape[0])
        row_request_indices = self._get_unified_kv_row_request_indices(
            attn_metadata,
            num_rows,
        )
        if row_request_indices is None:
            return retrieval_block_tables, []
        if dynamic_sparse_page_idx.shape[0] < num_rows:
            return retrieval_block_tables, []

        layer_position = self._resolve_layer_position(attn_metadata)
        layer_name = attn_metadata.layer_names[layer_position]
        connector = get_kv_transfer_group()
        request_pages_by_req: dict[int, set[int]] = {}
        selected_page_sets_by_req: dict[int, set[int]] = {}
        access_step_by_req: dict[int, int] = {}
        selected_pages_by_req: dict[int, int] = {}
        miss_pages_by_req: dict[int, int] = {}
        active_req_indices: set[int] = set()

        # GPU-side miss detection: replaces _collect_unified_kv_selected_and_miss_pages_for_rows
        # No large GPU→CPU sync needed — only the small miss page IDs are read back.
        row_tables = retrieval_block_tables[:num_rows]
        selected_rows = dynamic_sparse_page_idx[:num_rows].reshape(num_rows, -1)
        max_table_len = int(row_tables.shape[1])
        budget = int(selected_rows.shape[1])
        table_device = row_tables.device

        context_lens_gpu = retrieval_context_lens[:num_rows].to(
            device=table_device, dtype=torch.int64
        )
        max_logical_pages = torch.div(
            context_lens_gpu + (self.tokens_per_block - 1),
            self.tokens_per_block,
            rounding_mode="floor",
        )

        # Gather block_ids for all selected pages (GPU-side)
        selected_int64 = selected_rows.to(device=table_device, dtype=torch.int64)
        valid_mask = (
            (selected_int64 >= 0)
            & (selected_int64 < max_table_len)
            & (selected_int64 < max_logical_pages.unsqueeze(1))
        )
        safe_ids = selected_int64.clamp(0, max_table_len - 1)
        selected_block_ids = row_tables.gather(1, safe_ids)

        # Identify remote pages on GPU
        is_remote = valid_mask & (selected_block_ids == LSERVE_REMOTE_BLOCK_ID)

        # Count selected and miss pages per row (GPU → small CPU readback)
        valid_counts = valid_mask.sum(dim=1)  # [num_rows]
        miss_counts = is_remote.sum(dim=1)    # [num_rows]

        if valid_mask.any():
            valid_row_indices, valid_col_indices = torch.where(valid_mask)
            valid_page_ids_gpu = selected_int64[
                valid_row_indices, valid_col_indices
            ]
            valid_rows_cpu = valid_row_indices.cpu().tolist()
            valid_pages_cpu = valid_page_ids_gpu.cpu().tolist()
            for row_idx, page_id in zip(valid_rows_cpu, valid_pages_cpu):
                req_idx = row_request_indices[row_idx]
                if req_idx >= len(attn_metadata.req_ids):
                    continue
                selected_page_sets_by_req.setdefault(req_idx, set()).add(
                    int(page_id)
                )

        # Get unique remote page IDs per request (small readback)
        # Only transfer the remote page indices to CPU (not the full block table)
        if is_remote.any():
            # For each row, extract the page_ids where is_remote=True
            # Use a compact representation: get all (row, page_id) pairs
            remote_row_indices, remote_col_indices = torch.where(is_remote)
            remote_page_ids_gpu = selected_int64[remote_row_indices, remote_col_indices]

            # Small GPU→CPU transfer (just the remote page IDs + row indices)
            remote_rows_cpu = remote_row_indices.cpu().tolist()
            remote_pages_cpu = remote_page_ids_gpu.cpu().tolist()

            # Group by request (CPU, but on the small list only)
            for row_idx, page_id in zip(remote_rows_cpu, remote_pages_cpu):
                req_idx = row_request_indices[row_idx]
                if req_idx >= len(attn_metadata.req_ids):
                    continue
                request_pages_by_req.setdefault(req_idx, set()).add(page_id)

        # Build per-request metrics from the GPU counts (small transfer)
        valid_counts_cpu = valid_counts.cpu().tolist()
        miss_counts_cpu = miss_counts.cpu().tolist()
        context_lens_cpu = context_lens_gpu.cpu().tolist()
        for row_idx in range(num_rows):
            req_idx = row_request_indices[row_idx]
            if req_idx >= len(attn_metadata.req_ids):
                continue
            active_req_indices.add(req_idx)
            access_step_by_req[req_idx] = max(
                access_step_by_req.get(req_idx, 0),
                int(context_lens_cpu[row_idx]),
            )
            selected_pages_by_req[req_idx] = (
                selected_pages_by_req.get(req_idx, 0) + valid_counts_cpu[row_idx]
            )
            if miss_counts_cpu[row_idx] > 0:
                miss_pages_by_req[req_idx] = (
                    miss_pages_by_req.get(req_idx, 0) + miss_counts_cpu[row_idx]
                )

        total_selected_pages = sum(selected_pages_by_req.values())
        total_miss_pages = sum(miss_pages_by_req.values())
        total_dedup_miss_pages = sum(
            len(miss_pages) for miss_pages in request_pages_by_req.values()
        )
        miss_rate = (
            float(total_miss_pages) / float(total_selected_pages)
            if total_selected_pages > 0
            else 0.0
        )
        request_metric_records: list[dict[str, object]] = []
        for req_idx in sorted(active_req_indices):
            request_metric_records.append({
                "request_id": attn_metadata.req_ids[req_idx],
                "selected_pages": selected_pages_by_req.get(req_idx, 0),
                "miss_pages": miss_pages_by_req.get(req_idx, 0),
                "dedup_miss_pages": len(request_pages_by_req.get(req_idx, set())),
            })
        common_metric_record: dict[str, object] = {
            "event": "lserve_unified_kv_attention",
            "layer": layer_name,
            "layer_position": layer_position,
            "group_idx": attn_metadata.retrieval_group_idx,
            "timestep": int(attn_metadata.max_seq_len),
            "num_rows": num_rows,
            "selected_pages": total_selected_pages,
            "miss_pages": total_miss_pages,
            "dedup_miss_pages": total_dedup_miss_pages,
            "hit_pages": max(0, total_selected_pages - total_miss_pages),
            "miss_rate": miss_rate,
            "requests": request_metric_records,
        }
        _record_lserve_unified_kv_miss_rate(common_metric_record)

        if is_lserve_unified_kv_lru_enabled():
            for req_idx, selected_pages in selected_page_sets_by_req.items():
                touch_lserve_decode_lru_pages(
                    request_id=attn_metadata.req_ids[req_idx],
                    layer_name=layer_name,
                    group_idx=attn_metadata.retrieval_group_idx,
                    logical_page_ids=sorted(selected_pages),
                    access_step=access_step_by_req.get(
                        req_idx,
                        int(attn_metadata.max_seq_len),
                    ),
                )

        if not request_pages_by_req:
            _record_lserve_unified_kv_fetch_latency({
                **common_metric_record,
                "event": "lserve_unified_kv_fetch_latency",
                "fetch_time_ms": 0.0,
                "fetched_pages": 0,
                "fetches": [],
            })
            return retrieval_block_tables, []
        fetch_method = getattr(connector, "request_lserve_remote_pages", None)
        if fetch_method is None:
            raise RuntimeError(
                "LServe Unified KV selected remote pages, but the active KV "
                "connector does not support remote-page fetch."
            )
        install_fetch_method = getattr(connector, "fetch_lserve_remote_pages", None)

        retrieval_layout = attn_metadata.retrieval_kv_layouts[layer_position]
        staged_page_tensors: list[torch.Tensor] = []
        fetched_ptrs_by_request: dict[int, dict[int, tuple[int, int]]] = {}
        fetch_metric_records: list[dict[str, object]] = []
        fetch_window_start_s = time.perf_counter()
        v_offset = retrieval_layout[1] - retrieval_layout[0]
        page_stride = retrieval_layout[2]
        overlay_table_cpu: torch.Tensor | None = None
        installed_page_count = 0
        evicted_page_count = 0
        no_victim_fallback_pages = 0

        def ensure_overlay_table_cpu() -> torch.Tensor:
            nonlocal overlay_table_cpu
            if overlay_table_cpu is None:
                overlay_table_cpu = retrieval_block_tables.detach().to(
                    "cpu",
                    dtype=torch.int64,
                )
            return overlay_table_cpu

        def apply_installs_to_overlay(
            req_idx: int,
            installs: Sequence[LServeDecodeLRUInstall],
        ) -> None:
            if not installs:
                return
            table_cpu = ensure_overlay_table_cpu()
            table_cols = int(table_cpu.shape[1])
            for row_idx, row_req_idx in enumerate(row_request_indices):
                if row_req_idx != req_idx:
                    continue
                for install in installs:
                    victim_page = install.victim_logical_page_id
                    if 0 <= victim_page < table_cols:
                        table_cpu[row_idx, victim_page] = LSERVE_REMOTE_BLOCK_ID
                    page_id = install.logical_page_id
                    if 0 <= page_id < table_cols:
                        table_cpu[row_idx, page_id] = install.target_block_id

        for req_idx, miss_pages_set in request_pages_by_req.items():
            miss_pages = sorted(miss_pages_set)
            lru_installs: list[LServeDecodeLRUInstall] = []
            staging_pages = miss_pages
            access_step = access_step_by_req.get(
                req_idx,
                int(attn_metadata.max_seq_len),
            )
            if (
                is_lserve_unified_kv_lru_enabled()
                and install_fetch_method is not None
            ):
                lru_installs, staging_pages = plan_lserve_decode_lru_installs(
                    request_id=attn_metadata.req_ids[req_idx],
                    layer_name=layer_name,
                    group_idx=attn_metadata.retrieval_group_idx,
                    miss_page_ids=miss_pages,
                    selected_page_ids=sorted(
                        selected_page_sets_by_req.get(req_idx, set())
                    ),
                    access_step=access_step,
                )
                if lru_installs:
                    install_pages = [
                        install.logical_page_id for install in lru_installs
                    ]
                    target_block_ids = torch.tensor(
                        [install.target_block_id for install in lru_installs],
                        dtype=torch.long,
                        device=table_device,
                    )
                    install_start_s = time.perf_counter()
                    installed = install_fetch_method(
                        request_id=attn_metadata.req_ids[req_idx],
                        layer_name=layer_name,
                        group_idx=attn_metadata.retrieval_group_idx,
                        logical_page_ids=install_pages,
                        target_block_ids=target_block_ids,
                    )
                    install_time_ms = (
                        time.perf_counter() - install_start_s
                    ) * 1000.0
                    fetch_metric_records.append({
                        "request_id": attn_metadata.req_ids[req_idx],
                        "pages": len(install_pages),
                        "logical_page_ids": install_pages,
                        "target_block_ids": [
                            install.target_block_id for install in lru_installs
                        ],
                        "evicted_logical_page_ids": [
                            install.victim_logical_page_id
                            for install in lru_installs
                        ],
                        "fetch_time_ms": install_time_ms,
                        "installed": bool(installed),
                    })
                    if installed:
                        commit_lserve_decode_lru_installs(
                            request_id=attn_metadata.req_ids[req_idx],
                            layer_name=layer_name,
                            group_idx=attn_metadata.retrieval_group_idx,
                            installs=lru_installs,
                            access_step=access_step,
                        )
                        apply_installs_to_overlay(req_idx, lru_installs)
                        installed_page_count += len(lru_installs)
                        evicted_page_count += len(lru_installs)
                    else:
                        staging_pages = sorted(set(staging_pages) | set(
                            install_pages
                        ))
                no_victim_fallback_pages += len(staging_pages)
            if not staging_pages:
                continue
            fetch_start_s = time.perf_counter()
            page_tensor = fetch_method(
                request_id=attn_metadata.req_ids[req_idx],
                layer_name=layer_name,
                group_idx=attn_metadata.retrieval_group_idx,
                logical_page_ids=staging_pages,
            )
            fetch_time_ms = (time.perf_counter() - fetch_start_s) * 1000.0
            fetch_metric_records.append({
                "request_id": attn_metadata.req_ids[req_idx],
                "pages": len(staging_pages),
                "logical_page_ids": staging_pages,
                "fetch_time_ms": fetch_time_ms,
                "installed": False,
            })
            if page_tensor is None or page_tensor.shape[0] != len(staging_pages):
                raise RuntimeError(
                    "LServe Unified KV remote-page fetch failed for "
                    f"request={attn_metadata.req_ids[req_idx]!r} "
                    f"layer={layer_name!r} pages={staging_pages}."
                )
            if page_tensor.ndim != 2 or int(page_tensor.shape[1]) < page_stride:
                raise RuntimeError(
                    "LServe Unified KV remote-page fetch returned an invalid "
                    f"page tensor shape={tuple(page_tensor.shape)} "
                    f"expected_stride={page_stride}."
                )
            staged_page_tensors.append(page_tensor)
            fetched_ptrs: dict[int, tuple[int, int]] = {}
            for fetch_row, page_id in enumerate(staging_pages):
                page_base_ptr = page_tensor.data_ptr() + fetch_row * page_stride
                fetched_ptrs[page_id] = (page_base_ptr, page_base_ptr + v_offset)
            existing_ptrs = fetched_ptrs_by_request.setdefault(req_idx, {})
            existing_ptrs.update(fetched_ptrs)
        total_fetch_time_ms = (time.perf_counter() - fetch_window_start_s) * 1000.0
        _record_lserve_unified_kv_fetch_latency({
            **common_metric_record,
            "event": "lserve_unified_kv_fetch_latency",
            "fetch_time_ms": total_fetch_time_ms,
            "fetched_pages": total_dedup_miss_pages,
            "installed_pages": installed_page_count,
            "evicted_pages": evicted_page_count,
            "no_victim_fallback_pages": no_victim_fallback_pages,
            "fetches": fetch_metric_records,
        })

        for page_tensor in staged_page_tensors:
            if page_tensor.is_cuda:
                # The CUDA kernel receives raw addresses through the pointer
                # table, not the staged tensors themselves.  Record the current
                # stream so PyTorch's allocator keeps the buffers alive until
                # the decode attention launch has consumed those addresses.
                page_tensor.record_stream(
                    torch.cuda.current_stream(page_tensor.device)
                )

        overlay_block_tables = (
            overlay_table_cpu.to(
                device=retrieval_block_tables.device,
                dtype=retrieval_block_tables.dtype,
                non_blocking=False,
            )
            if overlay_table_cpu is not None
            else retrieval_block_tables
        )
        if not staged_page_tensors:
            return overlay_block_tables, []

        pointer_table = self._build_unified_kv_pointer_table(
            retrieval_block_tables=overlay_block_tables,
            row_request_indices=row_request_indices,
            fetched_ptrs_by_request=fetched_ptrs_by_request,
            retrieval_layout=retrieval_layout,
        )
        return pointer_table, staged_page_tensors

    def _pk_fetch_remote_pages(
        self,
        *,
        attn_metadata: LServeAttentionMetadata,
        retrieval_block_tables: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
        dynamic_sparse_page_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Fetch remote pages via persistent kernel (GPU-native, ~0.3ms).

        Uses the pre-launched persistent kernel on prefill to gather pages.
        Decode fires detect_misses + fire_and_wait; prefill's kernel does the
        actual NVLink transfer.

        Raises RuntimeError on any failure — no fallback to host path.
        PK must be initialized during engine init (bind_kv_cache_raw_tensors).
        """
        from vllm.distributed.kv_transfer import get_kv_transfer_group

        # --- Strict readiness checks ---
        connector = get_kv_transfer_group()
        is_ready = getattr(connector, "is_pk_ready", None)
        if is_ready is None or not is_ready():
            raise RuntimeError(
                "LServe PK fetch: persistent kernel not ready. "
                "This should never happen — PK is initialized during engine init. "
                f"is_pk_ready={is_ready() if is_ready else 'N/A'}, "
                f"connector={type(connector).__name__}."
            )

        from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension
        ext = _load_extension()
        if not ext.is_initialized():
            raise RuntimeError(
                "LServe PK fetch: CUDA extension not initialized. "
                "init_decode_worker_ipc() should have been called during engine init."
            )

        # Preconditions (these are expected "no remote pages" cases, not errors)
        if (
            retrieval_block_tables.ndim != 2
            or dynamic_sparse_page_idx.numel() == 0
            or attn_metadata.req_ids is None
            or attn_metadata.retrieval_group_idx is None
        ):
            return retrieval_block_tables, []

        num_rows = int(retrieval_block_tables.shape[0])
        row_request_indices = self._get_unified_kv_row_request_indices(
            attn_metadata, num_rows,
        )
        if row_request_indices is None:
            return retrieval_block_tables, []

        layer_position = self._resolve_layer_position(attn_metadata)
        retrieval_layout = attn_metadata.retrieval_kv_layouts[layer_position]

        # Prepare inputs for detect_misses
        selected_rows = dynamic_sparse_page_idx[:num_rows].reshape(
            num_rows, -1
        ).contiguous().to(torch.int32)
        context_lens_i32 = retrieval_context_lens[:num_rows].contiguous().to(
            torch.int32
        )
        block_tables_i32 = retrieval_block_tables[:num_rows].contiguous().to(
            torch.int32
        )
        row_to_request = self._get_unified_kv_row_to_request_tensor(
            attn_metadata, num_rows, device=retrieval_block_tables.device,
        )
        row_to_slot, row_to_slot_epoch, num_requests = (
            self._get_unified_kv_row_to_slot_tensors(
                attn_metadata,
                device=retrieval_block_tables.device,
            )
        )
        selected_page_count = (
            _lserve_pk_selected_page_count_for_metrics(
                selected_rows,
                context_lens_i32,
                row_to_request,
                tokens_per_block=self.tokens_per_block,
                max_table_len=int(block_tables_i32.shape[1]),
            )
            if _lserve_pk_fire_and_wait_metrics_enabled()
            else None
        )
        page_index_diagnostics = (
            _lserve_pk_page_index_diagnostics_for_metrics(
                selected_rows,
                block_tables_i32,
                context_lens_i32,
                row_to_request,
                tokens_per_block=self.tokens_per_block,
                request_ids=attn_metadata.req_ids,
            )
            if _lserve_pk_fire_and_wait_metrics_enabled()
            else None
        )
        if page_index_diagnostics is not None:
            page_index_diagnostics.update(
                _lserve_pk_head_page_metrics_for_metrics(
                    dynamic_sparse_page_idx[:num_rows],
                    block_tables_i32,
                    context_lens_i32,
                    row_to_request,
                    tokens_per_block=self.tokens_per_block,
                    request_ids=attn_metadata.req_ids,
                )
            )

        # Step 1: detect_misses (writes to IPC request buffer)
        request_tag = self._next_pk_request_tag()
        ext.launch_detect_misses(
            block_tables_i32,
            selected_rows,
            context_lens_i32,
            row_to_request,
            row_to_slot,
            row_to_slot_epoch,
            num_requests,
            self.tokens_per_block,
            request_tag,
            self._pk_fetch_layer_idx(attn_metadata),
        )

        # Step 2: fire_and_wait (signal prefill, poll completion)
        error_code, last_tag, miss_count = _launch_lserve_pk_fire_and_wait_and_record(
            ext,
            request_tag,
            selected_page_count=selected_page_count,
            diagnostics=page_index_diagnostics,
        )

        # Check status
        if error_code != 0:
            error_names = {0: "OK", 1: "TIMEOUT", 2: "OVERFLOW"}
            raise RuntimeError(
                f"LServe PK fetch FAILED: error_code={error_code} "
                f"({error_names.get(error_code, 'UNKNOWN')}), "
                f"request_tag={request_tag}, last_completed_tag={last_tag}, "
                f"miss_count={miss_count}, "
                f"layer={layer_position}, num_rows={num_rows}, "
                f"budget={selected_rows.shape[1]}, "
                f"tokens_per_block={self.tokens_per_block}. "
                f"{'Prefill persistent kernel not running or IPC broken.' if error_code == 1 else ''}"
                f"{'Too many miss pages (>{4096}). Reduce sparse budget.' if error_code == 2 else ''}"
            )

        if miss_count == 0:
            return retrieval_block_tables, []

        # Step 3: Build pointer table
        staging_ptr = connector.get_pk_staging_ptr()
        if staging_ptr == 0:
            raise RuntimeError(
                "LServe PK fetch: staging_ptr is 0. "
                "Decode staging buffer was not allocated. "
                "Check _pk_allocate_buffers() in connector init."
            )
        page_stride = retrieval_layout[2]  # bytes per block
        v_offset = retrieval_layout[1] - retrieval_layout[0]

        # Build the remote page table (staging indices per row)
        remote_page_table, remote_page_counts = (
            ext.launch_build_remote_page_table(
                block_tables_i32,
                selected_rows,
                context_lens_i32,
                row_to_request,
                self.tokens_per_block,
            )
        )
        torch.cuda.synchronize()

        # Build fetched_ptrs_by_request for _build_unified_kv_pointer_table
        fetched_ptrs_by_request: dict[int, dict[int, tuple[int, int]]] = {}

        for row_idx in range(num_rows):
            req_idx = row_request_indices[row_idx]
            if req_idx >= len(attn_metadata.req_ids):
                continue
            if req_idx not in fetched_ptrs_by_request:
                fetched_ptrs_by_request[req_idx] = {}

            row_count = int(remote_page_counts[row_idx].item())
            if row_count == 0:
                continue

            # Map selected pages that are remote to their staging slot
            for col_idx in range(int(selected_rows.shape[1])):
                page_id = int(selected_rows[row_idx, col_idx].item())
                if page_id < 0 or page_id >= block_tables_i32.shape[1]:
                    continue
                block_id = int(block_tables_i32[row_idx, page_id].item())
                if block_id != -1:
                    continue
                # Remote page — assign staging slot (sequential, matches detect_misses)
                if page_id not in fetched_ptrs_by_request[req_idx]:
                    slot = len(fetched_ptrs_by_request[req_idx])
                    page_base_ptr = staging_ptr + slot * page_stride
                    fetched_ptrs_by_request[req_idx][page_id] = (
                        page_base_ptr,
                        page_base_ptr + v_offset,
                    )

        # Build unified pointer table
        pointer_table = self._build_unified_kv_pointer_table(
            retrieval_block_tables=retrieval_block_tables,
            row_request_indices=row_request_indices,
            fetched_ptrs_by_request=fetched_ptrs_by_request,
            retrieval_layout=retrieval_layout,
        )

        logger.debug(
            "LServe PK fetch: %d pages via persistent kernel "
            "(tag=%d, layer=%d)",
            miss_count, request_tag, layer_position,
        )
        return pointer_table, []

    def _ipc_direct_fetch_remote_pages(
        self,
        *,
        attn_metadata: LServeAttentionMetadata,
        retrieval_block_tables: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
        dynamic_sparse_page_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Fetch remote pages directly via CUDA IPC (no CPU round-trip).

        Uses decode's IPC-mapped pointer to prefill's KV pool to gather remote
        pages with GPU-side device-to-device copies. This eliminates the ZMQ
        request/response round-trip and NCCL transfer overhead of the host path.

        Raises RuntimeError on any failure — no fallback to host path.

        Returns:
            (pointer_table, staged_page_tensors) — same contract as host path.
        """
        from vllm.distributed.kv_transfer import get_kv_transfer_group

        def fallback_to_host() -> tuple[torch.Tensor, list[torch.Tensor]]:
            raise RuntimeError(
                "IPC direct fetch: FAILED. No fallback allowed. "
                "Check IPC handle exchange and prefill/decode logs."
            )

        connector = get_kv_transfer_group()

        # Check if IPC pointers are available.
        ipc_ptrs = getattr(connector, "get_ipc_mapped_kv_ptrs", None)
        if ipc_ptrs is None:
            return fallback_to_host()
        try:
            ipc_mapped_ptrs = ipc_ptrs()
        except Exception as exc:
            logger.warning(
                "IPC direct fetch: failed to get mapped pointers (%s), "
                "falling back to host path",
                exc,
            )
            return fallback_to_host()
        if not ipc_mapped_ptrs:
            return fallback_to_host()

        # Preconditions check.
        if (
            retrieval_block_tables.ndim != 2
            or dynamic_sparse_page_idx.ndim < 2
            or dynamic_sparse_page_idx.numel() == 0
            or attn_metadata.req_ids is None
            or attn_metadata.retrieval_group_idx is None
        ):
            return retrieval_block_tables, []

        num_rows = int(retrieval_block_tables.shape[0])
        if num_rows == 0:
            return retrieval_block_tables, []
        if (
            int(dynamic_sparse_page_idx.shape[0]) < num_rows
            or int(retrieval_context_lens.numel()) < num_rows
        ):
            logger.warning(
                "IPC direct fetch: malformed selector metadata, "
                "falling back to host path",
            )
            return fallback_to_host()

        row_request_indices = self._get_unified_kv_row_request_indices(
            attn_metadata, num_rows,
        )
        if row_request_indices is None:
            return retrieval_block_tables, []

        layer_position = self._resolve_layer_position(attn_metadata)
        layer_name = attn_metadata.layer_names[layer_position]

        # Get IPC-mapped pointer for this layer.
        raw_ipc_base_ptr = ipc_mapped_ptrs.get(layer_name)
        if raw_ipc_base_ptr is None:
            return fallback_to_host()
        try:
            ipc_base_ptr = int(raw_ipc_base_ptr)
        except (TypeError, ValueError):
            logger.warning(
                "IPC direct fetch: invalid IPC pointer for layer %s, "
                "falling back to host path",
                layer_name,
            )
            return fallback_to_host()
        if ipc_base_ptr <= 0:
            return fallback_to_host()

        retrieval_layout = attn_metadata.retrieval_kv_layouts[layer_position]
        try:
            page_stride = int(retrieval_layout[2])  # bytes per block (stride)
            v_offset = int(retrieval_layout[1]) - int(retrieval_layout[0])
        except (TypeError, ValueError, IndexError):
            logger.warning(
                "IPC direct fetch: invalid retrieval layout for layer %s, "
                "falling back to host path",
                layer_name,
            )
            return fallback_to_host()
        if page_stride <= 0 or v_offset < 0 or v_offset >= page_stride:
            logger.warning(
                "IPC direct fetch: invalid page layout for layer %s "
                "(page_stride=%d, v_offset=%d), falling back to host path",
                layer_name, page_stride, v_offset,
            )
            return fallback_to_host()

        # GPU-side miss detection (same as host path).
        table_device = retrieval_block_tables.device
        if table_device.type != "cuda":
            return fallback_to_host()
        row_tables = retrieval_block_tables[:num_rows]
        selected_rows = dynamic_sparse_page_idx[:num_rows].reshape(num_rows, -1)
        max_table_len = int(row_tables.shape[1])
        if max_table_len <= 0 or selected_rows.shape[1] == 0:
            return retrieval_block_tables, []

        context_lens_gpu = retrieval_context_lens[:num_rows].to(
            device=table_device, dtype=torch.int64,
        )
        max_logical_pages = torch.div(
            context_lens_gpu + (self.tokens_per_block - 1),
            self.tokens_per_block,
            rounding_mode="floor",
        )

        selected_int64 = selected_rows.to(device=table_device, dtype=torch.int64)
        valid_mask = (
            (selected_int64 >= 0)
            & (selected_int64 < max_table_len)
            & (selected_int64 < max_logical_pages.unsqueeze(1))
        )
        safe_ids = selected_int64.clamp(0, max_table_len - 1)
        selected_block_ids = row_tables.gather(1, safe_ids)

        is_remote = valid_mask & (selected_block_ids == LSERVE_REMOTE_BLOCK_ID)

        if not bool(is_remote.any().item()):
            # No remote pages — no fetch needed.
            return retrieval_block_tables, []

        # Extract remote (row, page_id) pairs (small GPU→CPU transfer).
        remote_row_indices, remote_col_indices = torch.where(is_remote)
        remote_page_ids_gpu = selected_int64[remote_row_indices, remote_col_indices]
        remote_rows_cpu = remote_row_indices.cpu().tolist()
        remote_pages_cpu = remote_page_ids_gpu.cpu().tolist()

        # Group by request and deduplicate.
        request_pages_by_req: dict[int, set[int]] = {}
        for row_idx, page_id in zip(remote_rows_cpu, remote_pages_cpu):
            req_idx = int(row_request_indices[row_idx])
            if req_idx < 0 or req_idx >= len(attn_metadata.req_ids):
                continue
            request_pages_by_req.setdefault(req_idx, set()).add(int(page_id))

        if not request_pages_by_req:
            return retrieval_block_tables, []

        # Get prefill's block IDs for each request via connector.
        get_prefill_blocks = getattr(
            connector, "get_prefill_block_ids_for_request", None
        )
        if get_prefill_blocks is None:
            return fallback_to_host()

        # ipc_base_ptr points to the same physical memory as prefill's raw KV
        # tensor start. Block B is at: ipc_base_ptr + B * page_stride.
        src_block_ids: list[int] = []
        page_entries: list[tuple[int, int]] = []

        for req_idx, miss_pages_set in request_pages_by_req.items():
            miss_pages = sorted(miss_pages_set)
            request_id = attn_metadata.req_ids[req_idx]
            prefill_blocks = get_prefill_blocks(
                request_id, attn_metadata.retrieval_group_idx
            )
            if prefill_blocks is None:
                logger.warning(
                    "IPC direct fetch: no prefill blocks for request %s, "
                    "falling back to host path",
                    request_id,
                )
                return fallback_to_host()

            num_prefill_blocks = len(prefill_blocks)
            for page_id in miss_pages:
                if page_id < 0 or page_id >= num_prefill_blocks:
                    logger.warning(
                        "IPC direct fetch: page %d out of range for request %s "
                        "(%d blocks), falling back to host path",
                        page_id, request_id, num_prefill_blocks,
                    )
                    return fallback_to_host()
                prefill_block = prefill_blocks[page_id]
                if hasattr(prefill_block, "item"):
                    prefill_block = prefill_block.item()
                prefill_block_id = int(prefill_block)
                if prefill_block_id < 0:
                    logger.warning(
                        "IPC direct fetch: invalid prefill block %d for "
                        "request %s, falling back to host path",
                        prefill_block_id, request_id,
                    )
                    return fallback_to_host()
                src_block_ids.append(prefill_block_id)
                page_entries.append((req_idx, page_id))

        if not src_block_ids:
            return retrieval_block_tables, []

        staging_tensor = torch.empty(
            (len(src_block_ids), page_stride),
            dtype=torch.int8,
            device=table_device,
        )
        fetched_ptrs_by_request: dict[int, dict[int, tuple[int, int]]] = {}
        for staging_row, (req_idx, page_id) in enumerate(page_entries):
            page_base_ptr = staging_tensor.data_ptr() + staging_row * page_stride
            fetched_ptrs_by_request.setdefault(req_idx, {})[page_id] = (
                page_base_ptr,
                page_base_ptr + v_offset,
            )

        import ctypes

        cuda_memcpy_async = getattr(self, "_lserve_ipc_cuda_memcpy_async", None)
        if cuda_memcpy_async is None:
            try:
                cuda_rt = ctypes.CDLL("libcudart.so")
                cuda_memcpy_async = cuda_rt.cudaMemcpyAsync
                cuda_memcpy_async.restype = ctypes.c_int
                cuda_memcpy_async.argtypes = [
                    ctypes.c_void_p,  # dst
                    ctypes.c_void_p,  # src
                    ctypes.c_size_t,  # count
                    ctypes.c_int,     # kind
                    ctypes.c_void_p,  # stream
                ]
            except (OSError, AttributeError) as exc:
                logger.warning(
                    "IPC direct fetch: failed to load cudaMemcpyAsync (%s), "
                    "falling back to host path",
                    exc,
                )
                return fallback_to_host()
            self._lserve_ipc_cuda_rt = cuda_rt
            self._lserve_ipc_cuda_memcpy_async = cuda_memcpy_async

        stream = torch.cuda.current_stream(table_device)
        stream_ptr = stream.cuda_stream  # raw stream pointer

        # Copy each requested page from the IPC-mapped pool to staging.
        for i, block_id in enumerate(src_block_ids):
            src_addr = ipc_base_ptr + block_id * page_stride
            dst_addr = staging_tensor.data_ptr() + i * page_stride
            if src_addr <= 0 or dst_addr <= 0:
                logger.warning(
                    "IPC direct fetch: invalid memcpy address "
                    "(src=0x%x, dst=0x%x), falling back to host path",
                    src_addr, dst_addr,
                )
                return fallback_to_host()
            ret = cuda_memcpy_async(
                ctypes.c_void_p(dst_addr),
                ctypes.c_void_p(src_addr),
                ctypes.c_size_t(page_stride),
                ctypes.c_int(1),  # cudaMemcpyDeviceToDevice
                ctypes.c_void_p(stream_ptr),
            )
            if ret != 0:
                logger.warning(
                    "IPC direct fetch: cudaMemcpyAsync failed with error %d "
                    "for block %d (src=0x%x, dst=0x%x)",
                    ret, block_id, src_addr, dst_addr,
                )
                return fallback_to_host()

        # Synchronize to ensure copies complete before attention reads.
        stream.synchronize()

        # Record stream to keep staging alive.
        staging_tensor.record_stream(stream)

        # Build pointer table using the same method as host path.
        pointer_table = self._build_unified_kv_pointer_table(
            retrieval_block_tables=retrieval_block_tables,
            row_request_indices=row_request_indices,
            fetched_ptrs_by_request=fetched_ptrs_by_request,
            retrieval_layout=retrieval_layout,
        )

        logger.debug(
            "IPC direct fetch: copied %d pages for %d requests via CUDA IPC "
            "(layer=%s, page_stride=%d)",
            len(src_block_ids),
            len(request_pages_by_req),
            layer_name,
            page_stride,
        )

        return pointer_table, [staging_tensor]

    def _gpu_native_fetch_remote_pages(
        self,
        *,
        attn_metadata: LServeAttentionMetadata,
        retrieval_block_tables: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
        dynamic_sparse_page_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """GPU-native TMA fetch: detect_misses -> fire_and_wait -> staging.

        Replaces the CPU-orchestrated host path with a fully GPU-resident
        pipeline.  On failure, automatically disables itself and falls back to
        the host path for the remainder of the session.
        """
        try:
            worker = self._tma_worker
            assert worker is not None
            tag = worker.next_tag()
            layer_position = self._resolve_layer_position(attn_metadata)

            # Kernel 1: detect misses (writes directly to peer request buffer)
            worker.detect_misses(
                block_tables=retrieval_block_tables,
                selected_pages=dynamic_sparse_page_idx,
                context_lens=retrieval_context_lens,
                request_tag=tag,
                layer_idx=layer_position,
            )

            # Kernel 2: signal prefill persistent kernel + poll completion
            worker.fire_and_wait(request_tag=tag)

            # Build pointer table from staging buffer addresses
            retrieval_layout = attn_metadata.retrieval_kv_layouts[layer_position]
            num_rows = int(retrieval_block_tables.shape[0])
            row_request_indices = self._get_unified_kv_row_request_indices(
                attn_metadata, num_rows,
            )
            pointer_table = worker.build_pointer_table(
                block_tables=retrieval_block_tables,
                retrieval_layout=retrieval_layout,
            )
            return pointer_table, [worker.staging_buffer]
        except Exception:
            logger.warning(
                "LServe TMA fetch failed, falling back to host path for "
                "remainder of session.",
                exc_info=True,
            )
            self._tma_fetch_enabled = False
            return self._maybe_fetch_unified_kv_remote_pages(
                attn_metadata=attn_metadata,
                retrieval_block_tables=retrieval_block_tables,
                retrieval_context_lens=retrieval_context_lens,
                dynamic_sparse_page_idx=dynamic_sparse_page_idx,
            )

    def _split_selected_pages_by_residency(
        self,
        block_tables: torch.Tensor,
        selected_pages: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Split selected pages into local-only and remote-only tensors.

        Excluded entries are replaced by -1.  The sparse decode kernel maps
        negative selected pages to invalid time positions, so they do not
        contribute to the softmax state.
        """
        if block_tables.ndim != 2 or selected_pages.ndim not in (2, 3):
            return selected_pages, selected_pages
        if block_tables.shape[1] == 0 or selected_pages.numel() == 0:
            return selected_pages, selected_pages

        if (block_tables.is_cuda and selected_pages.is_cuda
                and block_tables.dtype == torch.int32
                and selected_pages.dtype == torch.int32):
            ext = None
            try:
                from vllm.v1.attention.backends.lserve_tma_fetch import (
                    _load_extension,
                )
                ext = _load_extension()
            except RuntimeError:
                ext = None
            split_fn = getattr(
                ext, "launch_split_selected_pages_by_residency", None,
            )
            if split_fn is not None:
                return split_fn(block_tables.contiguous(), selected_pages.contiguous())

        squeezed_head_dim = selected_pages.ndim == 2
        pages = selected_pages.unsqueeze(1) if squeezed_head_dim else selected_pages
        num_rows = int(pages.shape[0])
        num_heads = int(pages.shape[1])
        max_table_len = int(block_tables.shape[1])
        table_rows = min(num_rows, int(block_tables.shape[0]))
        if table_rows == 0:
            return selected_pages, selected_pages

        pages = pages[:table_rows]
        page_ids = pages.to(dtype=torch.int64)
        valid = (page_ids >= 0) & (page_ids < max_table_len)
        safe_ids = page_ids.clamp(0, max_table_len - 1)
        expanded_tables = block_tables[:table_rows].unsqueeze(1).expand(
            table_rows, num_heads, max_table_len,
        )
        block_ids = expanded_tables.gather(2, safe_ids)

        masked_out_pages = torch.full_like(page_ids, -1)
        local_pages = torch.where(
            valid & (block_ids >= 0), page_ids, masked_out_pages,
        ).to(selected_pages.dtype)
        remote_pages = torch.where(
            valid & (block_ids == LSERVE_REMOTE_BLOCK_ID), page_ids, masked_out_pages,
        ).to(selected_pages.dtype)

        if table_rows != num_rows:
            tail = pages.new_full(
                (num_rows - table_rows, num_heads, pages.shape[2]),
                0,
            )
            local_pages = torch.cat((local_pages, tail), dim=0)
            remote_pages = torch.cat((remote_pages, tail), dim=0)
        if squeezed_head_dim:
            return (
                local_pages[:, 0, :].contiguous(),
                remote_pages[:, 0, :].contiguous(),
            )
        return local_pages.contiguous(), remote_pages.contiguous()

    def _filter_local_pages(
        self,
        block_tables: torch.Tensor,
        selected_pages: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Filter selected pages to keep only locally-resident ones.

        For each (row, slot) in selected_pages, looks up block_tables[row, page_id].
        If block_id >= 0 (local): keeps the page_id.
        If block_id == -1 (remote): replaces with the LAST valid page of that
        row (safe padding — kernel re-reads same page, no impact on correctness
        since the merge step properly weights via LSE).

        Returns a tensor of same shape as selected_pages.
        """
        orig_shape = selected_pages.shape
        device = selected_pages.device
        max_table_len = block_tables.shape[1]
        num_bt_rows = block_tables.shape[0]

        # Flatten selected_pages to 2D [num_rows, budget] for gather
        if selected_pages.ndim == 3:
            flat_pages = selected_pages.reshape(-1, orig_shape[-1])
        elif selected_pages.ndim == 2:
            flat_pages = selected_pages
        else:
            return selected_pages

        num_rows = flat_pages.shape[0]
        budget = flat_pages.shape[1]

        # Clamp page_ids into valid table range for safe gather
        page_ids = flat_pages.to(dtype=torch.int64)
        valid_mask = (page_ids >= 0) & (page_ids < max_table_len)
        safe_ids = page_ids.clamp(0, max_table_len - 1)

        # block_tables may have fewer rows than flat num_rows (multi-head expansion)
        # Map each row to the correct block_table row
        if num_rows > num_bt_rows:
            # Multi-head case: rows repeat the same block table row
            # Use modulo to map back
            bt_row_idx = torch.arange(num_rows, device=device) % num_bt_rows
            expanded_bt = block_tables[bt_row_idx]  # [num_rows, max_table_len]
        else:
            expanded_bt = block_tables[:num_rows]

        # Gather block_ids for all selected pages
        block_ids = expanded_bt.gather(1, safe_ids)  # [num_rows, budget]

        # Mask: keep page_id if block_id >= 0 and page_id was valid
        is_local = valid_mask & (block_ids >= 0)

        # For remote entries, use the last valid page of that row as padding.
        # This is safe: the kernel will read that page's KV data (already counted
        # in local attention), and the merge step uses LSE to properly weight.
        # Compute last valid page per row: (context_len - 1) / tokens_per_block
        # Expand retrieval_context_lens to match flat_pages rows
        if retrieval_context_lens.shape[0] < num_rows:
            # Multi-head expansion: repeat context_lens
            ctx_expanded = retrieval_context_lens.repeat(
                (num_rows + retrieval_context_lens.shape[0] - 1)
                // retrieval_context_lens.shape[0]
            )[:num_rows]
        else:
            ctx_expanded = retrieval_context_lens[:num_rows]
        last_page = (
            (ctx_expanded.to(torch.int64) - 1) // self.tokens_per_block
        ).clamp(min=0)
        # Broadcast to [num_rows, budget]
        pad_values = last_page.unsqueeze(1).expand_as(flat_pages)

        # Build output: keep original page_ids where local, use last_page where remote
        local_pages = torch.where(
            is_local,
            flat_pages,
            pad_values,
        )
        # Reshape back to original shape
        return local_pages.reshape(orig_shape).to(selected_pages.dtype)

    def _filter_remote_pages(
        self,
        block_tables: torch.Tensor,
        selected_pages: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Filter selected pages to keep only remote ones (complement of local).

        Keeps page_ids where block_id == REMOTE_BLOCK_ID (-1).
        Replaces local/invalid entries with last_valid_page (safe padding).
        """
        from vllm.v1.lserve_unified_kv import LSERVE_REMOTE_BLOCK_ID

        orig_shape = selected_pages.shape
        device = selected_pages.device
        max_table_len = block_tables.shape[1]
        num_bt_rows = block_tables.shape[0]

        if selected_pages.ndim == 3:
            flat_pages = selected_pages.reshape(-1, orig_shape[-1])
        elif selected_pages.ndim == 2:
            flat_pages = selected_pages
        else:
            return selected_pages

        num_rows = flat_pages.shape[0]

        page_ids = flat_pages.to(dtype=torch.int64)
        valid_mask = (page_ids >= 0) & (page_ids < max_table_len)
        safe_ids = page_ids.clamp(0, max_table_len - 1)

        if num_rows > num_bt_rows:
            bt_row_idx = torch.arange(num_rows, device=device) % num_bt_rows
            expanded_bt = block_tables[bt_row_idx]
        else:
            expanded_bt = block_tables[:num_rows]

        block_ids = expanded_bt.gather(1, safe_ids)

        # Keep only remote pages
        is_remote = valid_mask & (block_ids == LSERVE_REMOTE_BLOCK_ID)

        # Pad non-remote entries with last valid page (safe for kernel access)
        if retrieval_context_lens.shape[0] < num_rows:
            ctx_expanded = retrieval_context_lens.repeat(
                (num_rows + retrieval_context_lens.shape[0] - 1)
                // retrieval_context_lens.shape[0]
            )[:num_rows]
        else:
            ctx_expanded = retrieval_context_lens[:num_rows]
        last_page = (
            (ctx_expanded.to(torch.int64) - 1) // self.tokens_per_block
        ).clamp(min=0)
        pad_values = last_page.unsqueeze(1).expand_as(flat_pages)

        remote_pages = torch.where(
            is_remote,
            flat_pages,
            pad_values,
        )
        return remote_pages.reshape(orig_shape).to(selected_pages.dtype)

    def _build_remote_attention_inputs(
        self,
        q: torch.Tensor,
        staging_buffer: torch.Tensor,
        remote_page_table: torch.Tensor,
        remote_page_counts: torch.Tensor,
        retrieval_head_flags: torch.Tensor,
        head_rank_table: torch.Tensor,
        num_retrieval_kv_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert remote_page_table into CSR format for fine_grained_remote_attention.

        Parameters
        ----------
        q : Tensor
            Query tensor [batch, num_heads, head_dim].
        staging_buffer : Tensor
            Staging buffer [max_pages, page_elems] bf16 (raw page bytes).
        remote_page_table : Tensor[int32]
            [num_rows, budget] — staging indices per row, compact, -1 for unused.
        remote_page_counts : Tensor[int32]
            [num_rows] — number of remote pages per row.

        Returns
        -------
        remote_pages : Tensor
            [total_remote_pages, page_size_bytes] int8 — gathered remote pages.
        row_head_offsets : Tensor[int32]
            [num_rows + 1] — CSR offsets (cumulative page counts).
        row_head_lengths : Tensor[int32]
            [num_rows] — token counts per row (pages * tokens_per_block).
        """
        device = q.device
        num_rows = remote_page_counts.shape[0]

        # Build CSR offsets from remote_page_counts
        row_head_offsets = torch.zeros(
            num_rows + 1, dtype=torch.int32, device=device
        )
        row_head_offsets[1:] = remote_page_counts.cumsum(0).to(torch.int32)
        total_remote_pages = int(row_head_offsets[-1].item())

        # Token lengths per row
        row_head_lengths = (
            remote_page_counts * self.tokens_per_block
        ).to(torch.int32)

        if total_remote_pages == 0:
            # No remote pages: return empty tensors
            page_bytes = staging_buffer.shape[1] * 2  # bf16 → bytes
            remote_pages = torch.empty(
                (0, page_bytes), dtype=torch.int8, device=device
            )
            return remote_pages, row_head_offsets, row_head_lengths

        # Gather staging indices for all rows (compact)
        # Collect all valid indices from remote_page_table
        all_staging_indices = torch.empty(
            total_remote_pages, dtype=torch.int64, device=device
        )
        # Build the flat index list from per-row compact table
        offsets_cpu = row_head_offsets.cpu()
        counts_cpu = remote_page_counts.cpu()
        # Use a vectorized approach: flatten the valid entries
        # remote_page_table[row, :count] for each row
        idx_list = []
        for row in range(num_rows):
            cnt = int(counts_cpu[row].item())
            if cnt > 0:
                idx_list.append(remote_page_table[row, :cnt])
        if idx_list:
            all_staging_indices = torch.cat(idx_list).to(torch.int64)
        else:
            all_staging_indices = torch.empty(0, dtype=torch.int64, device=device)

        # Gather pages from staging buffer
        # staging_buffer is [max_pages, page_elems] bf16
        # Reinterpret as int8 for the kernel: [max_pages, page_bytes]
        page_elems = staging_buffer.shape[1]
        staging_int8 = staging_buffer.view(torch.int8).reshape(-1, page_elems * 2)
        remote_pages = staging_int8.index_select(0, all_staging_indices).contiguous()

        return remote_pages, row_head_offsets, row_head_lengths

    def _expand_kv_head_metadata_to_query_heads(
        self,
        retrieval_head_flags: torch.Tensor,
        head_rank_table: torch.Tensor,
        *,
        num_query_heads: int,
        num_retrieval_kv_heads: int,
        num_streaming_kv_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Expand KV-head metadata to query-head metadata for remote attention."""
        if int(retrieval_head_flags.numel()) == num_query_heads:
            return retrieval_head_flags, head_rank_table
        num_kv_heads = num_retrieval_kv_heads + num_streaming_kv_heads
        if num_kv_heads <= 0 or num_query_heads % num_kv_heads != 0:
            raise RuntimeError(
                "Cannot expand LServe head metadata: "
                f"num_query_heads={num_query_heads}, num_kv_heads={num_kv_heads}, "
                f"flags={int(retrieval_head_flags.numel())}."
            )
        repeat = num_query_heads // num_kv_heads
        if int(retrieval_head_flags.numel()) != num_kv_heads:
            raise RuntimeError(
                "Unexpected LServe head metadata shape: "
                f"flags={int(retrieval_head_flags.numel())}, "
                f"expected {num_kv_heads} or {num_query_heads}."
            )
        return (
            retrieval_head_flags.repeat_interleave(repeat).contiguous(),
            head_rank_table.repeat_interleave(repeat).contiguous(),
        )

    def _pk_fetch_remote_attention_inputs(
        self,
        *,
        attn_metadata: LServeAttentionMetadata,
        retrieval_block_tables: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
        dynamic_sparse_page_idx: torch.Tensor,
        num_query_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fetch selected remote pages and build CSR inputs for remote attention."""
        from vllm.distributed.kv_transfer import get_kv_transfer_group
        from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension

        connector = get_kv_transfer_group()
        is_ready = getattr(connector, "is_pk_ready", None)
        if is_ready is None or not is_ready():
            raise RuntimeError("LServe split attention requires a ready PK fetcher.")
        ext = _load_extension()
        if not ext.is_initialized():
            raise RuntimeError("LServe split attention PK extension is not initialized.")

        if (
            retrieval_block_tables.ndim != 2
            or dynamic_sparse_page_idx.numel() == 0
            or attn_metadata.req_ids is None
            or attn_metadata.retrieval_group_idx is None
        ):
            empty_pages = torch.empty(
                (0, 0), dtype=torch.int8, device=retrieval_block_tables.device,
            )
            empty_offsets = torch.zeros(
                num_query_heads + 1,
                dtype=torch.int32,
                device=retrieval_block_tables.device,
            )
            empty_lengths = torch.zeros(
                num_query_heads,
                dtype=torch.int32,
                device=retrieval_block_tables.device,
            )
            return empty_pages, empty_offsets, empty_lengths

        num_rows = int(retrieval_block_tables.shape[0])
        row_request_indices = self._get_unified_kv_row_request_indices(
            attn_metadata, num_rows,
        )
        if row_request_indices is None:
            return (
                torch.empty((0, 0), dtype=torch.int8, device=retrieval_block_tables.device),
                torch.zeros(num_rows * num_query_heads + 1, dtype=torch.int32,
                            device=retrieval_block_tables.device),
                torch.zeros(num_rows * num_query_heads, dtype=torch.int32,
                            device=retrieval_block_tables.device),
            )

        layer_position = self._resolve_layer_position(attn_metadata)
        selected_rows = _ensure_int32(
            dynamic_sparse_page_idx[:num_rows].reshape(num_rows, -1).contiguous()
        )
        context_lens_i32 = _ensure_int32(
            retrieval_context_lens[:num_rows].contiguous()
        )
        block_tables_i32 = _ensure_int32(
            retrieval_block_tables[:num_rows].contiguous()
        )
        row_to_request = self._get_unified_kv_row_to_request_tensor(
            attn_metadata, num_rows, device=retrieval_block_tables.device,
        )
        row_to_slot, row_to_slot_epoch, num_requests = (
            self._get_unified_kv_row_to_slot_tensors(
                attn_metadata,
                device=retrieval_block_tables.device,
            )
        )
        selected_page_count = (
            _lserve_pk_selected_page_count_for_metrics(
                selected_rows,
                context_lens_i32,
                row_to_request,
                tokens_per_block=self.tokens_per_block,
                max_table_len=int(block_tables_i32.shape[1]),
            )
            if _lserve_pk_fire_and_wait_metrics_enabled()
            else None
        )
        page_index_diagnostics = (
            _lserve_pk_page_index_diagnostics_for_metrics(
                selected_rows,
                block_tables_i32,
                context_lens_i32,
                row_to_request,
                tokens_per_block=self.tokens_per_block,
                request_ids=attn_metadata.req_ids,
            )
            if _lserve_pk_fire_and_wait_metrics_enabled()
            else None
        )
        if page_index_diagnostics is not None:
            page_index_diagnostics.update(
                _lserve_pk_head_page_metrics_for_metrics(
                    dynamic_sparse_page_idx[:num_rows],
                    block_tables_i32,
                    context_lens_i32,
                    row_to_request,
                    tokens_per_block=self.tokens_per_block,
                    request_ids=attn_metadata.req_ids,
                )
            )

        request_tag = self._next_pk_request_tag()
        ext.launch_detect_misses(
            block_tables_i32,
            selected_rows,
            context_lens_i32,
            row_to_request,
            row_to_slot,
            row_to_slot_epoch,
            num_requests,
            self.tokens_per_block,
            request_tag,
            self._pk_fetch_layer_idx(attn_metadata),
        )
        error_code, last_tag, miss_count = _launch_lserve_pk_fire_and_wait_and_record(
            ext,
            request_tag,
            selected_page_count=selected_page_count,
            diagnostics=page_index_diagnostics,
        )
        if error_code != 0:
            error_names = {0: "OK", 1: "TIMEOUT", 2: "OVERFLOW"}
            raise RuntimeError(
                "LServe split attention PK fetch failed: "
                f"error_code={error_code} ({error_names.get(error_code, 'UNKNOWN')}), "
                f"request_tag={request_tag}, last_completed_tag={last_tag}."
            )
        if miss_count == 0:
            empty_pages = torch.empty(
                (0, 0), dtype=torch.int8, device=retrieval_block_tables.device,
            )
            empty_offsets = torch.zeros(
                num_rows * num_query_heads + 1,
                dtype=torch.int32,
                device=retrieval_block_tables.device,
            )
            empty_lengths = torch.zeros(
                num_rows * num_query_heads,
                dtype=torch.int32,
                device=retrieval_block_tables.device,
            )
            return empty_pages, empty_offsets, empty_lengths

        staging_ptr = connector.get_pk_staging_ptr()
        if staging_ptr == 0:
            raise RuntimeError("LServe split attention: PK staging pointer is 0.")
        retrieval_layout = attn_metadata.retrieval_kv_layouts[layer_position]
        page_stride = int(retrieval_layout[2])

        if dynamic_sparse_page_idx.ndim == 3:
            selected_by_head = dynamic_sparse_page_idx[:num_rows].reshape(
                num_rows * num_query_heads, -1,
            )
        else:
            selected_by_head = dynamic_sparse_page_idx[:num_rows].unsqueeze(1).expand(
                num_rows, num_query_heads, -1,
            ).reshape(num_rows * num_query_heads, -1)
        selected_by_head = selected_by_head.contiguous().to(torch.int32)
        row_to_request_heads = row_to_request.repeat_interleave(num_query_heads)

        remote_page_table, _remote_page_counts = (
            ext.launch_build_remote_page_table_for_heads(
                block_tables_i32,
                selected_by_head,
                context_lens_i32,
                row_to_request_heads,
                self.tokens_per_block,
            )
        )
        remote_valid = remote_page_table >= 0
        row_page_counts = remote_valid.sum(dim=1).to(torch.int32)
        row_head_offsets = torch.zeros(
            row_page_counts.numel() + 1,
            dtype=torch.int32,
            device=retrieval_block_tables.device,
        )
        row_head_offsets[1:] = row_page_counts.cumsum(0).to(torch.int32)
        row_head_lengths = (row_page_counts * self.tokens_per_block).to(torch.int32)
        staging_indices = remote_page_table[remote_valid].to(torch.int64).contiguous()
        remote_pages = ext.launch_gather_staging_pages(
            staging_indices,
            int(staging_ptr),
            page_stride,
        )
        return remote_pages, row_head_offsets, row_head_lengths

    def _pk_fetch_remote_pointer_table(
        self,
        *,
        attn_metadata: LServeAttentionMetadata,
        retrieval_block_tables: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
        dynamic_sparse_page_idx: torch.Tensor,
    ) -> torch.Tensor | None:
        """Fetch selected remote pages and build a remote-only 3D pointer table."""
        from vllm.distributed.kv_transfer import get_kv_transfer_group
        from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension

        # Pipeline join before this fetch reuses the shared staging buffer:
        # - process mode: collect + apply the previous layer's async plan (copy
        #   its snapshot->KV + commit), which also frees the snapshot buffer for
        #   this layer. The snapshot means we don't depend on live staging here.
        # - thread mode: drain the thread worker (it reads live staging).
        # Both are no-ops in inline mode / when their path was never used.
        mode = _lserve_unified_kv_lru_install_mode()
        if mode != "inline":
            _apply_pending_lru_install_process()
            if mode == "process":
                # Async-send phase 2: send the previous layer's async-D2H'd plan
                # (its D2H has completed for free during the intervening work).
                # No-op unless LSERVE_UNIFIED_KV_LRU_ASYNC_SEND is on.
                _flush_pending_lru_send()
            from vllm.v1.attention.backends.lserve_lru_install_worker import (
                drain_lru_install_worker,
            )
            drain_lru_install_worker()


        connector = get_kv_transfer_group()
        is_ready = getattr(connector, "is_pk_ready", None)
        if is_ready is None or not is_ready():
            raise RuntimeError("LServe split attention requires a ready PK fetcher.")
        ext = _load_extension()
        if not ext.is_initialized():
            raise RuntimeError("LServe split attention PK extension is not initialized.")
        if (
            retrieval_block_tables.ndim != 2
            or dynamic_sparse_page_idx.numel() == 0
            or attn_metadata.req_ids is None
            or attn_metadata.retrieval_group_idx is None
        ):
            return None

        num_rows = int(retrieval_block_tables.shape[0])
        row_request_indices = self._get_unified_kv_row_request_indices(
            attn_metadata, num_rows,
        )
        if row_request_indices is None:
            return None

        layer_position = self._resolve_layer_position(attn_metadata)
        selected_rows = _ensure_int32(
            dynamic_sparse_page_idx[:num_rows].reshape(num_rows, -1).contiguous()
        )
        context_lens_i32 = _ensure_int32(
            retrieval_context_lens[:num_rows].contiguous()
        )
        block_tables_i32 = _ensure_int32(
            retrieval_block_tables[:num_rows].contiguous()
        )
        row_to_request = self._get_unified_kv_row_to_request_tensor(
            attn_metadata, num_rows, device=retrieval_block_tables.device,
        )
        row_to_slot, row_to_slot_epoch, num_requests = (
            self._get_unified_kv_row_to_slot_tensors(
                attn_metadata,
                device=retrieval_block_tables.device,
            )
        )
        selected_page_count = (
            _lserve_pk_selected_page_count_for_metrics(
                selected_rows,
                context_lens_i32,
                row_to_request,
                tokens_per_block=self.tokens_per_block,
                max_table_len=int(block_tables_i32.shape[1]),
            )
            if _lserve_pk_fire_and_wait_metrics_enabled()
            else None
        )
        page_index_diagnostics = (
            _lserve_pk_page_index_diagnostics_for_metrics(
                selected_rows,
                block_tables_i32,
                context_lens_i32,
                row_to_request,
                tokens_per_block=self.tokens_per_block,
                request_ids=attn_metadata.req_ids,
            )
            if _lserve_pk_fire_and_wait_metrics_enabled()
            else None
        )
        if page_index_diagnostics is not None:
            page_index_diagnostics.update(
                _lserve_pk_head_page_metrics_for_metrics(
                    dynamic_sparse_page_idx[:num_rows],
                    block_tables_i32,
                    context_lens_i32,
                    row_to_request,
                    tokens_per_block=self.tokens_per_block,
                    request_ids=attn_metadata.req_ids,
                )
            )

        request_tag = self._next_pk_request_tag()

        # Fused hot path: one C++ call does detect_misses -> fire_and_wait ->
        # single status D2H -> build_remote_page_table_with_lru_inputs, replacing
        # ~4 pybind calls + the Python glue and collapsing the two blocking D2H
        # reads into one. Metrics mode keeps the unfused per-op path (it needs
        # CUDA-event timing + selected/diagnostics). hasattr + env double fallback.
        use_fused = (
            not _lserve_pk_fire_and_wait_metrics_enabled()
            and _lserve_unified_kv_pk_fetch_fused_enabled()
            and _lserve_pk_fetch_fused_available()
        )
        remote_tables: tuple[torch.Tensor, ...] | None = None
        if use_fused:
            # Sub-choice: the cooperative mega-kernel (one launch) when enabled +
            # available, else the multi-launch fused entry. Same args/return.
            if (
                _lserve_unified_kv_pk_fetch_mega_enabled()
                and _lserve_pk_fetch_mega_available()
            ):
                pk_fetch_fn = ext.pk_fetch_mega
            else:
                pk_fetch_fn = ext.pk_fetch_detect_and_build
            (
                error_code,
                last_tag,
                miss_count,
                *remote_tables_list,
            ) = pk_fetch_fn(
                block_tables_i32,
                selected_rows,
                context_lens_i32,
                row_to_request,
                row_to_slot,
                row_to_slot_epoch,
                num_requests,
                self.tokens_per_block,
                request_tag,
                self._pk_fetch_layer_idx(attn_metadata),
                10000000,  # timeout_iters: match the unfused wrapper default
            )
            remote_tables = tuple(remote_tables_list)
        else:
            ext.launch_detect_misses(
                block_tables_i32,
                selected_rows,
                context_lens_i32,
                row_to_request,
                row_to_slot,
                row_to_slot_epoch,
                num_requests,
                self.tokens_per_block,
                request_tag,
                self._pk_fetch_layer_idx(attn_metadata),
            )
            error_code, last_tag, miss_count = _launch_lserve_pk_fire_and_wait_and_record(
                ext,
                request_tag,
                selected_page_count=selected_page_count,
                diagnostics=page_index_diagnostics,
            )
        if error_code != 0:
            error_names = {0: "OK", 1: "TIMEOUT", 2: "OVERFLOW"}
            raise RuntimeError(
                "LServe split attention PK fetch failed: "
                f"error_code={error_code} ({error_names.get(error_code, 'UNKNOWN')}), "
                f"request_tag={request_tag}, last_completed_tag={last_tag}."
            )
        if miss_count == 0:
            return None

        staging_ptr = connector.get_pk_staging_ptr()
        if staging_ptr == 0:
            raise RuntimeError("LServe split attention: PK staging pointer is 0.")
        retrieval_layout = attn_metadata.retrieval_kv_layouts[layer_position]
        page_stride = int(retrieval_layout[2])
        v_offset = int(retrieval_layout[1]) - int(retrieval_layout[0])
        get_layer_page_bytes = getattr(
            connector, "get_lserve_pk_page_bytes_for_layer", None,
        )
        if get_layer_page_bytes is not None:
            expected_page_stride = get_layer_page_bytes(self.layer_idx)
            if (
                expected_page_stride is not None
                and int(expected_page_stride) != page_stride
            ):
                raise RuntimeError(
                    "LServe split attention PK staging stride mismatch: "
                    f"layer_idx={self.layer_idx} pointer_stride={page_stride} "
                    f"producer_page_bytes={expected_page_stride}."
                )
        if remote_tables is not None:
            (
                remote_page_table,
                remote_page_counts,
                remote_page_ids,
                local_page_ids,
                local_page_counts,
            ) = remote_tables
        else:
            (
                remote_page_table,
                remote_page_counts,
                remote_page_ids,
                local_page_ids,
                local_page_counts,
            ) = ext.launch_build_remote_page_table_with_lru_inputs(
                block_tables_i32,
                selected_rows,
                context_lens_i32,
                row_to_request,
                self.tokens_per_block,
            )
        self._maybe_install_pk_lru_pages_from_staging(
            attn_metadata=attn_metadata,
            retrieval_block_tables=retrieval_block_tables,
            retrieval_context_lens=context_lens_i32,
            dynamic_sparse_page_idx=dynamic_sparse_page_idx,
            selected_rows=selected_rows,
            block_tables_i32=block_tables_i32,
            row_request_indices=row_request_indices,
            remote_page_table=remote_page_table,
            remote_page_counts=remote_page_counts,
            staging_base_ptr=int(staging_ptr),
            page_stride=page_stride,
            retrieval_layout=retrieval_layout,
            request_tag=request_tag,
            pk_miss_count=miss_count,
            remote_page_ids=remote_page_ids,
            local_page_ids=local_page_ids,
            local_page_counts=local_page_counts,
        )
        return ext.launch_build_remote_pointer_table(
            block_tables_i32,
            row_to_request,
            int(staging_ptr),
            page_stride,
            v_offset,
        )

    def _pk_fetch_kick(
        self,
        *,
        attn_metadata: LServeAttentionMetadata,
        retrieval_block_tables: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
        dynamic_sparse_page_idx: torch.Tensor,
    ) -> dict | None:
        """OVERLAP part 1: prep + detect + FIRE (signal prefill, non-blocking).

        Returns a context for :meth:`_pk_fetch_wait_and_build`, or ``None`` when
        there is nothing to fetch. The signal is sent here so prefill gathers on
        the other GPU while the caller runs local attention; the wait happens in
        part 2. Prep mirrors :meth:`_pk_fetch_remote_pointer_table` (non-metrics).
        """
        from vllm.distributed.kv_transfer import get_kv_transfer_group
        from vllm.v1.attention.backends.lserve_tma_fetch import _load_extension

        # Same pipeline join as the blocking path: drain the previous layer's
        # async install before this layer reuses the shared staging buffer.
        mode = _lserve_unified_kv_lru_install_mode()
        if mode != "inline":
            _apply_pending_lru_install_process()
            if mode == "process":
                _flush_pending_lru_send()
            from vllm.v1.attention.backends.lserve_lru_install_worker import (
                drain_lru_install_worker,
            )
            drain_lru_install_worker()

        connector = get_kv_transfer_group()
        is_ready = getattr(connector, "is_pk_ready", None)
        if is_ready is None or not is_ready():
            raise RuntimeError("LServe split attention requires a ready PK fetcher.")
        ext = _load_extension()
        if not ext.is_initialized():
            raise RuntimeError("LServe split attention PK extension is not initialized.")
        if (
            retrieval_block_tables.ndim != 2
            or dynamic_sparse_page_idx.numel() == 0
            or attn_metadata.req_ids is None
            or attn_metadata.retrieval_group_idx is None
        ):
            return None

        num_rows = int(retrieval_block_tables.shape[0])
        row_request_indices = self._get_unified_kv_row_request_indices(
            attn_metadata, num_rows,
        )
        if row_request_indices is None:
            return None

        layer_position = self._resolve_layer_position(attn_metadata)
        selected_rows = _ensure_int32(
            dynamic_sparse_page_idx[:num_rows].reshape(num_rows, -1).contiguous()
        )
        context_lens_i32 = _ensure_int32(
            retrieval_context_lens[:num_rows].contiguous()
        )
        block_tables_i32 = _ensure_int32(
            retrieval_block_tables[:num_rows].contiguous()
        )
        row_to_request = self._get_unified_kv_row_to_request_tensor(
            attn_metadata, num_rows, device=retrieval_block_tables.device,
        )
        row_to_slot, row_to_slot_epoch, num_requests = (
            self._get_unified_kv_row_to_slot_tensors(
                attn_metadata, device=retrieval_block_tables.device,
            )
        )

        request_tag = self._next_pk_request_tag()
        ext.pk_fetch_kick(
            block_tables_i32,
            selected_rows,
            context_lens_i32,
            row_to_request,
            row_to_slot,
            row_to_slot_epoch,
            num_requests,
            self.tokens_per_block,
            request_tag,
            self._pk_fetch_layer_idx(attn_metadata),
        )
        return {
            "ext": ext,
            "connector": connector,
            "attn_metadata": attn_metadata,
            "retrieval_block_tables": retrieval_block_tables,
            "dynamic_sparse_page_idx": dynamic_sparse_page_idx,
            "block_tables_i32": block_tables_i32,
            "selected_rows": selected_rows,
            "context_lens_i32": context_lens_i32,
            "row_to_request": row_to_request,
            "num_requests": num_requests,
            "request_tag": request_tag,
            "layer_position": layer_position,
            "row_request_indices": row_request_indices,
        }

    def _pk_fetch_wait_and_build(self, ctx: dict) -> torch.Tensor | None:
        """OVERLAP part 2: WAIT (poll completion) + build + install + pointer table.

        Consumes the context from :meth:`_pk_fetch_kick`. By now most of the remote
        gather has overlapped with local attention, so the wait is short. Returns
        the remote pointer table, or ``None`` when there are no remote pages.
        """
        ext = ctx["ext"]
        connector = ctx["connector"]
        attn_metadata = ctx["attn_metadata"]
        block_tables_i32 = ctx["block_tables_i32"]
        selected_rows = ctx["selected_rows"]
        context_lens_i32 = ctx["context_lens_i32"]
        row_to_request = ctx["row_to_request"]
        request_tag = ctx["request_tag"]
        layer_position = ctx["layer_position"]
        row_request_indices = ctx["row_request_indices"]

        # NOSYNC: skip the status D2H entirely. The wait kernel makes the decode
        # stream wait for the cross-GPU fetch, so remote attention (same stream)
        # and the worker install (via the recorded event) read fetched staging by
        # stream ordering -- the host never blocks on the fetch here. The remote
        # path then runs unconditionally (empty tables => correct no-op); errors
        # are not surfaced synchronously.
        use_nosync = (
            _lserve_unified_kv_pk_fetch_nosync_enabled()
            and _lserve_pk_fetch_nosync_available()
        )
        install_wait_event = None
        if use_nosync:
            remote_tables_list = list(
                ext.pk_fetch_wait_and_build_nosync(
                    block_tables_i32,
                    selected_rows,
                    context_lens_i32,
                    row_to_request,
                    self.tokens_per_block,
                    request_tag,
                    10000000,  # timeout_iters
                )
            )
            # Persistent event + cached stream: a fresh torch.cuda.Event() every
            # layer and .record()'s internal torch.cuda.current_stream() lookup
            # cost ~38µs of Python (device-resolution machinery) -- more than the
            # D2H we just removed. Reuse one event (safe: the next layer's kick
            # drains this install before we re-record) and record on the cached
            # decode stream to skip the current_stream() resolution.
            install_wait_event = getattr(self, "_pk_fetch_fetch_event", None)
            if install_wait_event is None:
                install_wait_event = torch.cuda.Event()
                self._pk_fetch_fetch_event = install_wait_event
                self._pk_fetch_fetch_stream = torch.cuda.current_stream()
            install_wait_event.record(self._pk_fetch_fetch_stream)
            # Sentinel: run the install + remote path unconditionally (we don't
            # know the real miss count without a D2H; empty tables install 0).
            miss_count = 1
        else:
            (
                error_code,
                last_tag,
                miss_count,
                *remote_tables_list,
            ) = ext.pk_fetch_wait_and_build(
                block_tables_i32,
                selected_rows,
                context_lens_i32,
                row_to_request,
                self.tokens_per_block,
                request_tag,
                10000000,  # timeout_iters: match the unfused wrapper default
            )
            if error_code != 0:
                error_names = {0: "OK", 1: "TIMEOUT", 2: "OVERFLOW"}
                raise RuntimeError(
                    "LServe split attention PK fetch failed: "
                    f"error_code={error_code} ({error_names.get(error_code, 'UNKNOWN')}), "
                    f"request_tag={request_tag}, last_completed_tag={last_tag}."
                )
            if miss_count == 0:
                return None

        staging_ptr = connector.get_pk_staging_ptr()
        if staging_ptr == 0:
            raise RuntimeError("LServe split attention: PK staging pointer is 0.")
        retrieval_layout = attn_metadata.retrieval_kv_layouts[layer_position]
        page_stride = int(retrieval_layout[2])
        v_offset = int(retrieval_layout[1]) - int(retrieval_layout[0])
        get_layer_page_bytes = getattr(
            connector, "get_lserve_pk_page_bytes_for_layer", None,
        )
        if get_layer_page_bytes is not None:
            expected_page_stride = get_layer_page_bytes(self.layer_idx)
            if (
                expected_page_stride is not None
                and int(expected_page_stride) != page_stride
            ):
                raise RuntimeError(
                    "LServe split attention PK staging stride mismatch: "
                    f"layer_idx={self.layer_idx} pointer_stride={page_stride} "
                    f"producer_page_bytes={expected_page_stride}."
                )
        (
            remote_page_table,
            remote_page_counts,
            remote_page_ids,
            local_page_ids,
            local_page_counts,
        ) = tuple(remote_tables_list)
        self._maybe_install_pk_lru_pages_from_staging(
            attn_metadata=attn_metadata,
            retrieval_block_tables=ctx["retrieval_block_tables"],
            retrieval_context_lens=context_lens_i32,
            dynamic_sparse_page_idx=ctx["dynamic_sparse_page_idx"],
            selected_rows=selected_rows,
            block_tables_i32=block_tables_i32,
            row_request_indices=row_request_indices,
            remote_page_table=remote_page_table,
            remote_page_counts=remote_page_counts,
            staging_base_ptr=int(staging_ptr),
            page_stride=page_stride,
            retrieval_layout=retrieval_layout,
            request_tag=request_tag,
            pk_miss_count=miss_count,
            remote_page_ids=remote_page_ids,
            local_page_ids=local_page_ids,
            local_page_counts=local_page_counts,
            install_wait_event=install_wait_event,
        )
        return ext.launch_build_remote_pointer_table(
            block_tables_i32,
            row_to_request,
            int(staging_ptr),
            page_stride,
            v_offset,
        )

    def _forward_fine_grained_sparse_phase4(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
        decode_retrieval_block_tables: torch.Tensor,
        decode_streaming_block_tables: torch.Tensor,
        retrieval_head_flags: torch.Tensor,
        head_rank_table: torch.Tensor,
        dynamic_sparse_page_idx: torch.Tensor,
        retrieval_context_lens: torch.Tensor,
        *,
        num_retrieval_kv_heads: int,
        num_streaming_kv_heads: int,
        timestep: int,
        size_per_retrieval_token: int,
        size_per_streaming_token: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Phase 4: split resident/remote retrieval attention and merge LSE."""
        local_selected_pages, remote_selected_pages = (
            self._split_selected_pages_by_residency(
                decode_retrieval_block_tables,
                dynamic_sparse_page_idx,
                retrieval_context_lens,
            )
        )
        debug_enabled = self._phase4_debug_should_log(timestep)
        debug_row = _lserve_unified_kv_debug_row()
        if debug_enabled:
            self._phase4_debug_emit({
                "event": "phase4_split",
                "timestep": int(timestep),
                "mode": "unified",
                "q_shape": list(q.shape),
                "retrieval_context_lens": self._phase4_page_stats(
                    retrieval_context_lens, row=debug_row,
                ),
                "selected": self._phase4_page_stats(
                    dynamic_sparse_page_idx, row=debug_row,
                ),
                "local": self._phase4_page_stats(
                    local_selected_pages, row=debug_row,
                ),
                "remote": self._phase4_page_stats(
                    remote_selected_pages, row=debug_row,
                ),
                "split": self._phase4_split_stats(
                    dynamic_sparse_page_idx,
                    local_selected_pages,
                    remote_selected_pages,
                    row=debug_row,
                ),
            })

        # OVERLAP: kick the remote fetch NOW (signal prefill, non-blocking) so it
        # gathers on the other GPU while local attention runs below; we wait for
        # it afterwards. Mutually exclusive with mega; metrics forces the blocking
        # path. When off, the blocking fetch stays after local attention.
        use_pk_overlap = (
            not _lserve_pk_fire_and_wait_metrics_enabled()
            and _lserve_unified_kv_pk_fetch_overlap_enabled()
            and _lserve_pk_fetch_overlap_available()
        )
        pk_overlap_ctx = None
        if use_pk_overlap:
            pk_overlap_ctx = self._pk_fetch_kick(
                attn_metadata=attn_metadata,
                retrieval_block_tables=decode_retrieval_block_tables,
                retrieval_context_lens=retrieval_context_lens,
                dynamic_sparse_page_idx=dynamic_sparse_page_idx,
            )

        local_output, local_lse = (
            self._get_kernels().fine_grained_sparse_attention_with_lse(
                q, k, v,
                decode_retrieval_block_tables,
                decode_streaming_block_tables,
                retrieval_head_flags,
                head_rank_table,
                local_selected_pages.contiguous(),
                retrieval_context_lens,
                self.alibi_slopes,
                self.memory_max_len,
                self.tokens_per_block,
                size_per_retrieval_token,
                size_per_streaming_token,
                self.sink_size,
                self.local_size,
                _ceil_div(self.sink_size, self.tokens_per_block),
                _ceil_div(self.local_size, self.tokens_per_block),
                num_retrieval_kv_heads,
                num_streaming_kv_heads,
                timestep,
                self.rotary_embedding_dim,
                self.rotary_base,
                self.rope_scaling_factor,
                self.neox_rotary_style,
                self.int4_kv,
                self.kv_cache_with_zeros,
                self.sub_chunk_size,
                num_retrieval_kv_heads * self.head_dim,
                self.multiblock_switch,
                *self._get_layer_kv_layout_args(attn_metadata),
            )
        )
        if debug_enabled:
            self._phase4_debug_emit({
                "event": "phase4_local",
                "timestep": int(timestep),
                "mode": "unified",
                "local_output": self._phase4_tensor_stats(local_output),
                "local_lse": self._phase4_tensor_stats(local_lse),
            })

        if use_pk_overlap:
            # OVERLAP: wait for the fetch we kicked before local attention (most of
            # the gather already overlapped with it) and build the tables.
            remote_pointer_table = (
                self._pk_fetch_wait_and_build(pk_overlap_ctx)
                if pk_overlap_ctx is not None
                else None
            )
        else:
            remote_pointer_table = self._pk_fetch_remote_pointer_table(
                attn_metadata=attn_metadata,
                retrieval_block_tables=decode_retrieval_block_tables,
                retrieval_context_lens=retrieval_context_lens,
                dynamic_sparse_page_idx=dynamic_sparse_page_idx,
            )
        if remote_pointer_table is None:
            if debug_enabled:
                self._phase4_debug_emit({
                    "event": "phase4_no_remote",
                    "timestep": int(timestep),
                    "mode": "unified",
                    "output": self._phase4_tensor_stats(local_output),
                    "local_lse": self._phase4_tensor_stats(local_lse),
                })
            return local_output, dynamic_sparse_page_idx
        if debug_enabled:
            self._phase4_debug_emit({
                "event": "phase4_remote_pointer_table",
                "timestep": int(timestep),
                "mode": "unified",
                "remote_pointer_table": _summarize_block_table(remote_pointer_table),
            })
        remote_output, remote_lse = (
            self._get_kernels().fine_grained_sparse_attention_with_lse(
                q, k, v,
                remote_pointer_table,
                decode_streaming_block_tables,
                retrieval_head_flags,
                head_rank_table,
                remote_selected_pages.contiguous(),
                retrieval_context_lens,
                self.alibi_slopes,
                self.memory_max_len,
                self.tokens_per_block,
                size_per_retrieval_token,
                size_per_streaming_token,
                self.sink_size,
                self.local_size,
                _ceil_div(self.sink_size, self.tokens_per_block),
                _ceil_div(self.local_size, self.tokens_per_block),
                num_retrieval_kv_heads,
                num_streaming_kv_heads,
                timestep,
                self.rotary_embedding_dim,
                self.rotary_base,
                self.rope_scaling_factor,
                self.neox_rotary_style,
                self.int4_kv,
                self.kv_cache_with_zeros,
                self.sub_chunk_size,
                num_retrieval_kv_heads * self.head_dim,
                self.multiblock_switch,
                *self._get_layer_kv_layout_args(attn_metadata),
                include_current_token=False,
                disable_streaming_heads=True,
            )
        )
        # Reuse persistent merge-output buffers instead of allocating every step.
        # A fresh torch.empty_like here otherwise hits the caching allocator on
        # every decode step -- with the background install thread that means
        # allocator-lock contention while the GPU is idle (~50µs of pure host
        # stall, observed in traces). merge overwrites the whole buffer, and the
        # result is consumed within the same step (o_proj) before the next phase4
        # call reuses it, so same-stream ordering makes reuse race-free. Realloc
        # only when shape/dtype/device changes (e.g. batch size change).
        out_buf = getattr(self, "_merge_output_buf", None)
        lse_buf = getattr(self, "_merge_output_lse_buf", None)
        if (
            out_buf is None
            or out_buf.shape != local_output.shape
            or out_buf.dtype != local_output.dtype
            or out_buf.device != local_output.device
            or lse_buf is None
            or lse_buf.shape != local_lse.shape
            or lse_buf.device != local_lse.device
        ):
            out_buf = torch.empty_like(local_output)
            lse_buf = torch.empty_like(local_lse, dtype=torch.float32)
            self._merge_output_buf = out_buf
            self._merge_output_lse_buf = lse_buf
        output = out_buf
        output_lse = lse_buf
        merge_attn_states(
            output,
            local_output,
            local_lse,
            remote_output,
            remote_lse,
            output_lse,
            None,
        )
        if debug_enabled:
            self._phase4_debug_emit({
                "event": "phase4_remote_merge",
                "timestep": int(timestep),
                "mode": "unified",
                "local_output": self._phase4_tensor_stats(local_output),
                "remote_output": self._phase4_tensor_stats(remote_output),
                "merged_output": self._phase4_tensor_stats(output),
                "local_lse": self._phase4_tensor_stats(local_lse),
                "remote_lse": self._phase4_tensor_stats(remote_lse),
                "merged_lse": self._phase4_tensor_stats(output_lse),
            })
        return output, dynamic_sparse_page_idx

    def _get_unified_kv_row_to_request_tensor(
        self,
        attn_metadata: LServeAttentionMetadata,
        num_rows: int,
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Build a GPU [num_rows] int32 tensor mapping rows to request indices."""
        if device is None:
            device = attn_metadata.retrieval_context_lens.device

        cache = self._get_metadata_row_cache(attn_metadata)
        cache_key = ("row_to_request_tensor", num_rows, device.type, device.index)
        cached = cache.get(cache_key)
        if isinstance(cached, torch.Tensor) and cached.device == device:
            return cached

        if attn_metadata.req_ids is None:
            row_to_request = torch.arange(num_rows, dtype=torch.int32, device=device)
            cache[cache_key] = row_to_request
            return row_to_request

        num_req_ids = len(attn_metadata.req_ids)
        if num_rows <= num_req_ids:
            row_to_request = torch.arange(num_rows, dtype=torch.int32, device=device)
            cache[cache_key] = row_to_request
            return row_to_request

        cu_seqlens = self._get_decode_cu_seqlens(attn_metadata)
        query_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(
            device=device, dtype=torch.int64,
        )
        row_to_request = torch.repeat_interleave(
            torch.arange(num_req_ids, device=device, dtype=torch.int32),
            query_lens,
        )[:num_rows].contiguous()
        cache[cache_key] = row_to_request
        return row_to_request

    def _get_unified_kv_row_to_slot_tensors(
        self,
        attn_metadata: LServeAttentionMetadata,
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Build request-indexed producer PK slot/epoch tensors."""
        if attn_metadata.req_ids is None:
            empty = torch.empty(0, dtype=torch.int32, device=device)
            return empty, empty, 0
        cache = self._get_metadata_row_cache(attn_metadata)
        cache_key = ("row_to_slot_tensors", device.type, device.index)
        cached = cache.get(cache_key)
        if (
            isinstance(cached, tuple)
            and len(cached) == 3
            and isinstance(cached[0], torch.Tensor)
            and isinstance(cached[1], torch.Tensor)
            and cached[0].device == device
            and cached[1].device == device
        ):
            return cast(tuple[torch.Tensor, torch.Tensor, int], cached)

        connector = get_kv_transfer_group()
        get_slot = getattr(connector, "get_lserve_pk_slot_for_request", None)
        if get_slot is None:
            raise RuntimeError(
                "LServe PK fetch requires connector slot metadata support."
            )
        slots: list[int] = []
        epochs: list[int] = []
        for request_id in attn_metadata.req_ids:
            slot_epoch = get_slot(request_id)
            if slot_epoch is None:
                raise RuntimeError(
                    "LServe PK fetch missing producer slot metadata for "
                    f"request {request_id!r}."
                )
            slot, epoch = slot_epoch
            slots.append(int(slot))
            epochs.append(int(epoch))
        row_to_slot = torch.tensor(slots, dtype=torch.int32, device=device)
        row_to_slot_epoch = torch.tensor(epochs, dtype=torch.int32, device=device)
        result = (row_to_slot, row_to_slot_epoch, len(slots))
        cache[cache_key] = result
        return result

    def _dynamic_select_topk_pages(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        retrieval_block_tables: torch.Tensor,
        retrieval_stats_pointers: torch.Tensor | None,
        streaming_block_tables: torch.Tensor,
        retrieval_head_flags: torch.Tensor,
        head_rank_table: torch.Tensor,
        lengths_per_sample: torch.Tensor,
        *,
        num_retrieval_kv_heads: int,
        num_streaming_kv_heads: int,
        timestep: int,
        size_per_retrieval_token: int,
        size_per_streaming_token: int,
        kv_layout_args: tuple[int, int, int, int, int, int, int, int],
    ) -> torch.Tensor:
        """Run the LServe page selector and convert stats into top-k page ids."""
        # Fix 13: When the sparse token budget is zero (or negative), no
        # retrieval pages should be selected.  Return only the last page
        # (containing the most recent tokens) so that the attention kernel
        # still has valid input.  Without this guard the page_selector
        # kernel launches with an invalid budget and triggers an illegal
        # memory access.
        if self.dynamic_sparse_token_budget <= 0:
            last_page = max(timestep - 1, 0) // self.tokens_per_block
            idx = torch.full(
                (q.shape[0], q.shape[1], 1),
                last_page,
                dtype=torch.int32,
                device=q.device,
            )
            return idx.contiguous()

        if timestep <= self.dynamic_sparse_token_budget:
            all_pages = torch.arange(
                0,
                max(timestep - 1, 0) // self.tokens_per_block + 1,
                device=q.device,
                dtype=torch.int32,
            )
            # expand() returns a view with broadcasted strides, but the sparse
            # attention extension requires a contiguous page-index tensor.
            return (
                all_pages.unsqueeze(0)
                .unsqueeze(0)
                .expand(q.shape[0], q.shape[1], -1)
                .contiguous()
            )

        expected_batch_size = q.shape[0]
        shape_issues: list[str] = []
        if lengths_per_sample.ndim != 1:
            shape_issues.append(
                "lengths_per_sample must be 1D, "
                f"got ndim={lengths_per_sample.ndim}"
            )
        if lengths_per_sample.shape[0] != expected_batch_size:
            shape_issues.append(
                "lengths_per_sample batch dimension mismatch: "
                f"expected {expected_batch_size}, got {lengths_per_sample.shape[0]}"
            )
        if retrieval_block_tables.shape[0] != expected_batch_size:
            shape_issues.append(
                "retrieval_block_tables batch dimension mismatch: "
                f"expected {expected_batch_size}, got "
                f"{retrieval_block_tables.shape[0]}"
            )
        if streaming_block_tables.shape[0] != expected_batch_size:
            shape_issues.append(
                "streaming_block_tables batch dimension mismatch: "
                f"expected {expected_batch_size}, got "
                f"{streaming_block_tables.shape[0]}"
            )

        if shape_issues:
            logger.error(
                (
                    "[LSERVE_PAGE_SELECTOR_INPUT_ERROR] layer=%s timestep=%d "
                    "issues=%s q=%s retrieval_bt=%s streaming_bt=%s "
                    "lengths_per_sample=%s"
                ),
                self.layer_idx,
                timestep,
                " | ".join(shape_issues),
                _summarize_tensor(q),
                _summarize_tensor(retrieval_block_tables),
                _summarize_tensor(streaming_block_tables),
                _summarize_tensor(lengths_per_sample),
            )
            raise RuntimeError(
                "Invalid page_selector inputs: " + " | ".join(shape_issues)
            )

        hidden_dim_per_retrieval_token = num_retrieval_kv_heads * self.head_dim
        selected_page_stats = self._get_kernels().page_selector(
            q,
            k,
            v,
            retrieval_block_tables,
            retrieval_stats_pointers,
            streaming_block_tables,
            retrieval_head_flags,
            head_rank_table,
            None,
            lengths_per_sample,
            self.alibi_slopes,
            self.memory_max_len,
            self.tokens_per_block,
            size_per_retrieval_token,
            size_per_streaming_token,
            self.sink_size,
            self.local_size,
            _ceil_div(self.sink_size, self.tokens_per_block),
            _ceil_div(self.local_size, self.tokens_per_block),
            num_retrieval_kv_heads,
            num_streaming_kv_heads,
            timestep,
            self.rotary_embedding_dim,
            self.rotary_base,
            self.rope_scaling_factor,
            self.neox_rotary_style,
            self.int4_kv,
            self.kv_cache_with_zeros,
            self.sub_chunk_size,
            hidden_dim_per_retrieval_token,
            1_000_000,
            *kv_layout_args,
        )
        sub_chunks_per_block = self.tokens_per_block // self.sub_chunk_size
        if sub_chunks_per_block <= 0:
            raise ValueError(
                "tokens_per_block must be >= sub_chunk_size for sparse decode selection."
            )
        if selected_page_stats.shape[-1] % sub_chunks_per_block != 0:
            raise ValueError(
                "KV page selector returned a stats tensor incompatible with sub_chunk_size."
            )
        return self._selector_postprocess_topk_pages(
            selected_page_stats,
            batch_size=q.shape[0],
            num_heads=q.shape[1],
            sub_chunks_per_block=sub_chunks_per_block,
            timestep=timestep,
            device=q.device,
        )

    def _selector_postprocess_topk_pages_eager(
        self,
        selected_page_stats: torch.Tensor,
        *,
        batch_size: int,
        num_heads: int,
        sub_chunks_per_block: int,
        topk_pages: int,
        total_page_num: int,
    ) -> torch.Tensor:
        """Convert page-selector stats into top-k page IDs using GPU ops."""

        selected_page_stats = selected_page_stats.view(
            batch_size,
            num_heads,
            -1,
            sub_chunks_per_block,
        )
        selected_page_stats = torch.max(selected_page_stats, dim=-1).values
        _, selected_page_idx = selected_page_stats[:, :, :-1].topk(
            k=topk_pages - 1,
            dim=-1,
        )
        latest_page = torch.full_like(selected_page_idx[..., :1], total_page_num - 1)
        return torch.cat([selected_page_idx, latest_page], dim=-1).to(
            torch.int32
        ).contiguous()

    def _selector_postprocess_topk_pages(
        self,
        selected_page_stats: torch.Tensor,
        *,
        batch_size: int,
        num_heads: int,
        sub_chunks_per_block: int,
        timestep: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Run graph-captured GPU postprocessing for page-selector stats."""
        total_page_num = selected_page_stats.shape[-1] // sub_chunks_per_block
        if total_page_num == 0:
            return torch.empty((batch_size, num_heads, 0),
                               dtype=torch.int32, device=device)
        if total_page_num == 1:
            return torch.zeros((batch_size, num_heads, 1),
                               dtype=torch.int32, device=device)

        dynamic_sparse_token_budget = min(self.dynamic_sparse_token_budget, timestep)
        topk_pages = min(
            max(3, dynamic_sparse_token_budget // self.tokens_per_block),
            total_page_num,
        )
        if (
            device.type != "cuda"
            or not self.selector_postprocess_cudagraph
        ):
            return self._selector_postprocess_topk_pages_eager(
                selected_page_stats,
                batch_size=batch_size,
                num_heads=num_heads,
                sub_chunks_per_block=sub_chunks_per_block,
                topk_pages=topk_pages,
                total_page_num=total_page_num,
            )

        is_capturing = getattr(
            torch.cuda, "is_current_stream_capturing", lambda: False
        )
        if is_capturing():
            return self._selector_postprocess_topk_pages_eager(
                selected_page_stats,
                batch_size=batch_size,
                num_heads=num_heads,
                sub_chunks_per_block=sub_chunks_per_block,
                topk_pages=topk_pages,
                total_page_num=total_page_num,
            )

        key = (
            tuple(selected_page_stats.shape),
            selected_page_stats.dtype,
            selected_page_stats.device.index,
            sub_chunks_per_block,
            topk_pages,
            total_page_num,
        )
        entry = self._selector_postprocess_graphs.get(key)
        if entry is not None and entry.get("disabled", False):
            return self._selector_postprocess_topk_pages_eager(
                selected_page_stats,
                batch_size=batch_size,
                num_heads=num_heads,
                sub_chunks_per_block=sub_chunks_per_block,
                topk_pages=topk_pages,
                total_page_num=total_page_num,
            )
        if entry is None:
            static_input = torch.empty_like(selected_page_stats)
            static_input.copy_(selected_page_stats, non_blocking=True)
            graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize(device)
            # Keep this local graph capture from invalidating unrelated CUDA
            # work in P/D listener threads, such as NCCL recv stream syncs.
            try:
                with torch.cuda.graph(graph, capture_error_mode="relaxed"):
                    output = self._selector_postprocess_topk_pages_eager(
                        static_input,
                        batch_size=batch_size,
                        num_heads=num_heads,
                        sub_chunks_per_block=sub_chunks_per_block,
                        topk_pages=topk_pages,
                        total_page_num=total_page_num,
                    )
            except Exception:
                logger.exception(
                    "Failed to capture LServe selector postprocess graph; "
                    "falling back to eager for this shape."
                )
                self._selector_postprocess_graphs[key] = {"disabled": True}
                return self._selector_postprocess_topk_pages_eager(
                    selected_page_stats,
                    batch_size=batch_size,
                    num_heads=num_heads,
                    sub_chunks_per_block=sub_chunks_per_block,
                    topk_pages=topk_pages,
                    total_page_num=total_page_num,
                )
            entry = {
                "graph": graph,
                "input": static_input,
                "output": output,
            }
            self._selector_postprocess_graphs[key] = entry
            return self._selector_postprocess_topk_pages_eager(
                selected_page_stats,
                batch_size=batch_size,
                num_heads=num_heads,
                sub_chunks_per_block=sub_chunks_per_block,
                topk_pages=topk_pages,
                total_page_num=total_page_num,
            )

        static_input = cast(torch.Tensor, entry["input"])
        static_input.copy_(selected_page_stats, non_blocking=True)
        cast(torch.cuda.CUDAGraph, entry["graph"]).replay()
        return cast(torch.Tensor, entry["output"])

    def _forward_pure_dense(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
        retrieval_block_tables: torch.Tensor,
        streaming_block_tables: torch.Tensor,
        retrieval_head_flags: torch.Tensor,
        head_rank_table: torch.Tensor,
        *,
        num_retrieval_kv_heads: int,
        num_streaming_kv_heads: int,
        kv_scale_quant_orig: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None]:
        """Dispatch the pure-dense decode kernel variant."""
        retrieval_block_tables, _, retrieval_context_lens = self._maybe_expand_decode_inputs(
            q,
            attn_metadata,
            retrieval_block_tables,
            streaming_block_tables,
            attn_metadata.retrieval_context_lens,
        )
        del (
            streaming_block_tables,
            retrieval_head_flags,
            head_rank_table,
            num_streaming_kv_heads,
            kv_scale_quant_orig,
        )
        size_per_retrieval_token = _kv_token_bytes(
            num_kv_heads=num_retrieval_kv_heads,
            head_dim=self.head_dim,
            kv_dtype=self.kv_dtype,
        )
        output = self._get_kernels().pure_dense_attention(
            q,
            k,
            v,
            retrieval_block_tables,
            retrieval_context_lens,
            self.alibi_slopes,
            self.memory_max_len,
            self.tokens_per_block,
            size_per_retrieval_token,
            attn_metadata.max_seq_len,
            self.rotary_embedding_dim,
            self.rotary_base,
            self.neox_rotary_style,
            self.int4_kv,
            self.kv_cache_with_zeros,
            *self._get_layer_kv_layout_args(attn_metadata)[:4],
        )
        return output, None

    def _forward_fine_grained_dense(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
        retrieval_block_tables: torch.Tensor,
        streaming_block_tables: torch.Tensor,
        retrieval_head_flags: torch.Tensor,
        head_rank_table: torch.Tensor,
        *,
        num_retrieval_kv_heads: int,
        num_streaming_kv_heads: int,
        kv_scale_quant_orig: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None]:
        """Dispatch the fine-grained dense decode kernel variant."""
        retrieval_block_tables, streaming_block_tables, retrieval_context_lens = (
            self._maybe_expand_decode_inputs(
                q,
                attn_metadata,
                retrieval_block_tables,
                streaming_block_tables,
                attn_metadata.retrieval_context_lens,
            )
        )
        del kv_scale_quant_orig
        output = self._get_kernels().fine_grained_dense_attention(
            q,
            k,
            v,
            retrieval_block_tables,
            streaming_block_tables,
            retrieval_head_flags,
            head_rank_table,
            retrieval_context_lens,
            self.alibi_slopes,
            self.memory_max_len,
            self.tokens_per_block,
            _kv_token_bytes(
                num_kv_heads=num_retrieval_kv_heads,
                head_dim=self.head_dim,
                kv_dtype=self.kv_dtype,
            ),
            _kv_token_bytes(
                num_kv_heads=num_streaming_kv_heads,
                head_dim=self.head_dim,
                kv_dtype=self.kv_dtype,
            ),
            self.sink_size,
            self.local_size,
            _ceil_div(self.sink_size, self.tokens_per_block),
            _ceil_div(self.local_size, self.tokens_per_block),
            num_retrieval_kv_heads,
            num_streaming_kv_heads,
            attn_metadata.max_seq_len,
            self.rotary_embedding_dim,
            self.rotary_base,
            self.rope_scaling_factor,
            self.neox_rotary_style,
            self.int4_kv,
            self.kv_cache_with_zeros,
            self.multiblock_switch,
            *self._get_layer_kv_layout_args(attn_metadata),
        )
        return output, None

    def _forward_fine_grained_sparse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
        retrieval_block_tables: torch.Tensor,
        streaming_block_tables: torch.Tensor,
        retrieval_head_flags: torch.Tensor,
        head_rank_table: torch.Tensor,
        *,
        num_retrieval_kv_heads: int,
        num_streaming_kv_heads: int,
        kv_scale_quant_orig: torch.Tensor | None,
        cached_dynamic_sparse_page_idx: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dispatch the fine-grained sparse decode kernel variant."""
        # DEBUG: trace decode path inputs for illegal memory access diagnosis
        # if self.layer_idx == 0:
        #     import sys
        #     print(
        #         f"[DECODE-DEBUG] q.shape={list(q.shape)}, q.dtype={q.dtype}, "
        #         f"k.shape={list(k.shape)}, v.shape={list(v.shape)}\n"
        #         f"  retrieval_bt.shape={list(retrieval_block_tables.shape)}, "
        #         f"streaming_bt.shape={list(streaming_block_tables.shape)}\n"
        #         f"  retrieval_head_flags={retrieval_head_flags.tolist()}, "
        #         f"head_rank_table={head_rank_table.tolist()}\n"
        #         f"  num_retrieval_kv_heads={num_retrieval_kv_heads}, "
        #         f"num_streaming_kv_heads={num_streaming_kv_heads}\n"
        #         f"  max_seq_len={attn_metadata.max_seq_len}, "
        #         f"num_reqs={attn_metadata.num_reqs}, "
        #         f"num_actual_tokens={attn_metadata.num_actual_tokens}\n"
        #         f"  retrieval_context_lens={attn_metadata.retrieval_context_lens}\n"
        #         f"  streaming_context_lens={attn_metadata.streaming_context_lens}\n"
        #         f"  seq_lens={attn_metadata.seq_lens}\n"
        #         f"  memory_max_len={self.memory_max_len}, "
        #         f"tokens_per_block={self.tokens_per_block}, "
        #         f"sub_chunk_size={self.sub_chunk_size}\n"
        #         f"  sink_size={self.sink_size}, local_size={self.local_size}\n"
        #         f"  dynamic_sparse_token_budget={self.dynamic_sparse_token_budget}\n"
        #         f"  cached_page_idx={'None' if cached_dynamic_sparse_page_idx is None else list(cached_dynamic_sparse_page_idx.shape)}",
        #         file=sys.stderr, flush=True,
        #     )
        retrieval_block_tables, streaming_block_tables, retrieval_context_lens = (
            self._maybe_expand_decode_inputs(
                q,
                attn_metadata,
                retrieval_block_tables,
                streaming_block_tables,
                attn_metadata.retrieval_context_lens,
            )
        )
        del kv_scale_quant_orig
        size_per_retrieval_token = _kv_token_bytes(
            num_kv_heads=num_retrieval_kv_heads,
            head_dim=self.head_dim,
            kv_dtype=self.kv_dtype,
        )
        size_per_streaming_token = _kv_token_bytes(
            num_kv_heads=num_streaming_kv_heads,
            head_dim=self.head_dim,
            kv_dtype=self.kv_dtype,
        )
        timestep = attn_metadata.max_seq_len
        selector_retrieval_block_tables = retrieval_block_tables
        selector_streaming_block_tables = streaming_block_tables
        if _lserve_legacy_pointer_component_enabled("selector"):
            (
                selector_retrieval_block_tables,
                selector_streaming_block_tables,
            ) = self._get_component_block_tables(attn_metadata, "selector")
            selector_retrieval_block_tables, selector_streaming_block_tables, _ = (
                self._maybe_expand_decode_inputs(
                    q,
                    attn_metadata,
                    selector_retrieval_block_tables,
                    selector_streaming_block_tables,
                    attn_metadata.retrieval_context_lens,
                )
            )
        selector_needs_update = not (
            timestep % self.selector_update_interval != 0
            and cached_dynamic_sparse_page_idx is not None
        )
        selector_stats_pointers: torch.Tensor | None = None
        selector_stats_tensors: list[torch.Tensor] = []
        if (
            selector_needs_update
            and self.dynamic_sparse_token_budget > 0
            and timestep > self.dynamic_sparse_token_budget
        ):
            (
                selector_retrieval_block_tables,
                selector_stats_pointers,
                selector_stats_tensors,
            ) = (
                self._maybe_fetch_unified_kv_selector_stats(
                    attn_metadata=attn_metadata,
                    retrieval_block_tables=selector_retrieval_block_tables,
                    retrieval_context_lens=retrieval_context_lens,
                )
            )
        if not selector_needs_update:
            dynamic_sparse_page_idx = cached_dynamic_sparse_page_idx
        else:
            dynamic_sparse_page_idx = self._dynamic_select_topk_pages(
                q,
                k,
                v,
                selector_retrieval_block_tables,
                selector_stats_pointers,
                selector_streaming_block_tables,
                retrieval_head_flags,
                head_rank_table,
                retrieval_context_lens,
                num_retrieval_kv_heads=num_retrieval_kv_heads,
                num_streaming_kv_heads=num_streaming_kv_heads,
                timestep=timestep,
                size_per_retrieval_token=size_per_retrieval_token,
                size_per_streaming_token=size_per_streaming_token,
                kv_layout_args=self._get_layer_kv_layout_args(attn_metadata),
            )
        del selector_stats_tensors

        decode_retrieval_block_tables = retrieval_block_tables
        decode_streaming_block_tables = streaming_block_tables
        if _lserve_legacy_pointer_component_enabled("decode"):
            (
                decode_retrieval_block_tables,
                decode_streaming_block_tables,
            ) = self._get_component_block_tables(attn_metadata, "decode")
            decode_retrieval_block_tables, decode_streaming_block_tables, _ = (
                self._maybe_expand_decode_inputs(
                    q,
                    attn_metadata,
                    decode_retrieval_block_tables,
                    decode_streaming_block_tables,
                    attn_metadata.retrieval_context_lens,
                )
            )
        remote_page_tensors: list[torch.Tensor] = []
        if _lserve_unified_kv_fetch_mode() == "tma":
            # Phase 4: split local/remote attention + merge
            # Works with or without TMA worker — uses host fetch as fallback
            return self._forward_fine_grained_sparse_phase4(
                q, k, v, attn_metadata,
                decode_retrieval_block_tables,
                decode_streaming_block_tables,
                retrieval_head_flags,
                head_rank_table,
                dynamic_sparse_page_idx,
                retrieval_context_lens,
                num_retrieval_kv_heads=num_retrieval_kv_heads,
                num_streaming_kv_heads=num_streaming_kv_heads,
                timestep=timestep,
                size_per_retrieval_token=size_per_retrieval_token,
                size_per_streaming_token=size_per_streaming_token,
            )
        else:
            decode_retrieval_block_tables, remote_page_tensors = (
                self._maybe_fetch_unified_kv_remote_pages(
                    attn_metadata=attn_metadata,
                    retrieval_block_tables=decode_retrieval_block_tables,
                    retrieval_context_lens=retrieval_context_lens,
                    dynamic_sparse_page_idx=dynamic_sparse_page_idx,
                )
            )
        output = self._get_kernels().fine_grained_sparse_attention(
            q,
            k,
            v,
            decode_retrieval_block_tables,
            decode_streaming_block_tables,
            retrieval_head_flags,
            head_rank_table,
            dynamic_sparse_page_idx.contiguous(),
            retrieval_context_lens,
            self.alibi_slopes,
            self.memory_max_len,
            self.tokens_per_block,
            size_per_retrieval_token,
            size_per_streaming_token,
            self.sink_size,
            self.local_size,
            _ceil_div(self.sink_size, self.tokens_per_block),
            _ceil_div(self.local_size, self.tokens_per_block),
            num_retrieval_kv_heads,
            num_streaming_kv_heads,
            timestep,
            self.rotary_embedding_dim,
            self.rotary_base,
            self.rope_scaling_factor,
            self.neox_rotary_style,
            self.int4_kv,
            self.kv_cache_with_zeros,
            self.sub_chunk_size,
            num_retrieval_kv_heads * self.head_dim,
            self.multiblock_switch,
            *self._get_layer_kv_layout_args(attn_metadata),
        )
        if self._phase4_debug_should_log(timestep):
            debug_row = _lserve_unified_kv_debug_row()
            self._phase4_debug_emit({
                "event": "sparse_output",
                "timestep": int(timestep),
                "mode": (
                    "baseline" if not is_lserve_unified_kv_enabled()
                    else _lserve_unified_kv_fetch_mode()
                ),
                "q_shape": list(q.shape),
                "selected": self._phase4_page_stats(
                    dynamic_sparse_page_idx, row=debug_row,
                ),
                "retrieval_context_lens": self._phase4_page_stats(
                    retrieval_context_lens, row=debug_row,
                ),
                "output": self._phase4_tensor_stats(output),
            })
        del remote_page_tensors
        return output, dynamic_sparse_page_idx

    def _forward_per_tensor_dense(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
        retrieval_block_tables: torch.Tensor,
        streaming_block_tables: torch.Tensor,
        retrieval_head_flags: torch.Tensor,
        head_rank_table: torch.Tensor,
        *,
        num_retrieval_kv_heads: int,
        num_streaming_kv_heads: int,
        kv_scale_quant_orig: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None]:
        """Dispatch the per-tensor dense decode kernel variant."""
        retrieval_block_tables, streaming_block_tables, retrieval_context_lens = (
            self._maybe_expand_decode_inputs(
                q,
                attn_metadata,
                retrieval_block_tables,
                streaming_block_tables,
                attn_metadata.retrieval_context_lens,
            )
        )
        if kv_scale_quant_orig is None:
            raise ValueError(
                "Per-tensor LServe decode requires kv_scale_quant_orig to be provided."
            )
        kv_scale_quant_orig = kv_scale_quant_orig.float()
        output = self._get_kernels().per_tensor_dense_attention(
            q,
            k,
            v,
            kv_scale_quant_orig,
            1 / kv_scale_quant_orig,
            retrieval_block_tables,
            streaming_block_tables,
            retrieval_head_flags,
            head_rank_table,
            retrieval_context_lens,
            self.alibi_slopes,
            self.memory_max_len,
            self.tokens_per_block,
            _kv_token_bytes(
                num_kv_heads=num_retrieval_kv_heads,
                head_dim=self.head_dim,
                kv_dtype=self.kv_dtype,
            ),
            _kv_token_bytes(
                num_kv_heads=num_streaming_kv_heads,
                head_dim=self.head_dim,
                kv_dtype=self.kv_dtype,
            ),
            self.sink_size,
            self.local_size,
            _ceil_div(self.sink_size, self.tokens_per_block),
            _ceil_div(self.local_size, self.tokens_per_block),
            num_retrieval_kv_heads,
            num_streaming_kv_heads,
            attn_metadata.max_seq_len,
            self.rotary_embedding_dim,
            self.rotary_base,
            self.rope_scaling_factor,
            self.neox_rotary_style,
            self.int4_kv,
            self.kv_cache_with_zeros,
            self.multiblock_switch,
            *self._get_layer_kv_layout_args(attn_metadata),
        )
        return output, None

    def _forward_per_tensor_sparse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
        retrieval_block_tables: torch.Tensor,
        streaming_block_tables: torch.Tensor,
        retrieval_head_flags: torch.Tensor,
        head_rank_table: torch.Tensor,
        *,
        num_retrieval_kv_heads: int,
        num_streaming_kv_heads: int,
        kv_scale_quant_orig: torch.Tensor | None,
        cached_dynamic_sparse_page_idx: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dispatch the per-tensor sparse decode kernel variant."""
        retrieval_block_tables, streaming_block_tables, retrieval_context_lens = (
            self._maybe_expand_decode_inputs(
                q,
                attn_metadata,
                retrieval_block_tables,
                streaming_block_tables,
                attn_metadata.retrieval_context_lens,
            )
        )
        if kv_scale_quant_orig is None:
            raise ValueError(
                "Per-tensor LServe decode requires kv_scale_quant_orig to be provided."
            )
        size_per_retrieval_token = _kv_token_bytes(
            num_kv_heads=num_retrieval_kv_heads,
            head_dim=self.head_dim,
            kv_dtype=self.kv_dtype,
        )
        size_per_streaming_token = _kv_token_bytes(
            num_kv_heads=num_streaming_kv_heads,
            head_dim=self.head_dim,
            kv_dtype=self.kv_dtype,
        )
        timestep = attn_metadata.max_seq_len
        selector_needs_update = not (
            timestep % self.selector_update_interval != 0
            and cached_dynamic_sparse_page_idx is not None
        )
        selector_stats_pointers: torch.Tensor | None = None
        selector_stats_tensors: list[torch.Tensor] = []
        if (
            selector_needs_update
            and self.dynamic_sparse_token_budget > 0
            and timestep > self.dynamic_sparse_token_budget
        ):
            (
                retrieval_block_tables,
                selector_stats_pointers,
                selector_stats_tensors,
            ) = (
                self._maybe_fetch_unified_kv_selector_stats(
                    attn_metadata=attn_metadata,
                    retrieval_block_tables=retrieval_block_tables,
                    retrieval_context_lens=retrieval_context_lens,
                )
            )
        if not selector_needs_update:
            dynamic_sparse_page_idx = cached_dynamic_sparse_page_idx
        else:
            dynamic_sparse_page_idx = self._dynamic_select_topk_pages(
                q,
                k,
                v,
                retrieval_block_tables,
                selector_stats_pointers,
                streaming_block_tables,
                retrieval_head_flags,
                head_rank_table,
                retrieval_context_lens,
                num_retrieval_kv_heads=num_retrieval_kv_heads,
                num_streaming_kv_heads=num_streaming_kv_heads,
                timestep=timestep,
                size_per_retrieval_token=size_per_retrieval_token,
                size_per_streaming_token=size_per_streaming_token,
                kv_layout_args=self._get_layer_kv_layout_args(attn_metadata),
            )
        del selector_stats_tensors
        remote_page_tensors: list[torch.Tensor] = []
        retrieval_block_tables, remote_page_tensors = (
            self._maybe_fetch_unified_kv_remote_pages(
                attn_metadata=attn_metadata,
                retrieval_block_tables=retrieval_block_tables,
                retrieval_context_lens=retrieval_context_lens,
                dynamic_sparse_page_idx=dynamic_sparse_page_idx,
            )
        )
        kv_scale_quant_orig = kv_scale_quant_orig.float()
        output = self._get_kernels().per_tensor_sparse_attention(
            q,
            k,
            v,
            kv_scale_quant_orig,
            1 / kv_scale_quant_orig,
            retrieval_block_tables,
            streaming_block_tables,
            retrieval_head_flags,
            head_rank_table,
            dynamic_sparse_page_idx,
            retrieval_context_lens,
            self.alibi_slopes,
            self.memory_max_len,
            self.tokens_per_block,
            size_per_retrieval_token,
            size_per_streaming_token,
            self.sink_size,
            self.local_size,
            _ceil_div(self.sink_size, self.tokens_per_block),
            _ceil_div(self.local_size, self.tokens_per_block),
            num_retrieval_kv_heads,
            num_streaming_kv_heads,
            timestep,
            self.rotary_embedding_dim,
            self.rotary_base,
            self.rope_scaling_factor,
            self.neox_rotary_style,
            self.int4_kv,
            self.kv_cache_with_zeros,
            self.sub_chunk_size,
            num_retrieval_kv_heads * self.head_dim,
            self.multiblock_switch,
            *self._get_layer_kv_layout_args(attn_metadata),
        )
        del remote_page_tensors
        return output, dynamic_sparse_page_idx

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
        *,
        cached_dynamic_sparse_page_idx: torch.Tensor | None = None,
        kv_scale_quant_orig: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the configured decode dispatch path for one LServe layer."""
        dispatch_key: tuple[LServeKVQuantGranularity, LServeSparseDecodeMode] = (
            self.kv_quant_granularity,
            self.sparse_decode_mode,
        )
        dispatch = self._dispatch_table.get(dispatch_key)
        if dispatch is None:
            raise NotImplementedError(
                f"Unsupported LServe decode dispatch combination: {dispatch_key}."
            )

        (
            retrieval_block_tables,
            streaming_block_tables,
            retrieval_head_flags,
            head_rank_table,
            num_retrieval_kv_heads,
            num_streaming_kv_heads,
        ) = self._get_layer_decode_inputs(attn_metadata)
        cached_page_idx = self._get_cached_page_indices(
            attn_metadata,
            cached_dynamic_sparse_page_idx,
        )

        def run_dispatch(
            q_arg: torch.Tensor,
            k_arg: torch.Tensor,
            v_arg: torch.Tensor,
            metadata_arg: LServeAttentionMetadata,
            retrieval_tables_arg: torch.Tensor,
            streaming_tables_arg: torch.Tensor,
            cached_page_idx_arg: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            """Invoke the selected LServe decode kernel variant."""
            if self.sparse_decode_mode == "sparse":
                return dispatch(
                    q_arg,
                    k_arg,
                    v_arg,
                    metadata_arg,
                    retrieval_tables_arg,
                    streaming_tables_arg,
                    retrieval_head_flags,
                    head_rank_table,
                    num_retrieval_kv_heads=num_retrieval_kv_heads,
                    num_streaming_kv_heads=num_streaming_kv_heads,
                    kv_scale_quant_orig=kv_scale_quant_orig,
                    cached_dynamic_sparse_page_idx=cached_page_idx_arg,
                )
            if self.sparse_decode_mode == "pure_dense":
                return dispatch(
                    q_arg,
                    k_arg,
                    v_arg,
                    metadata_arg,
                    retrieval_tables_arg,
                    streaming_tables_arg,
                    retrieval_head_flags,
                    head_rank_table,
                    num_retrieval_kv_heads=num_retrieval_kv_heads,
                    num_streaming_kv_heads=num_streaming_kv_heads,
                    kv_scale_quant_orig=kv_scale_quant_orig,
                )
            return dispatch(
                q_arg,
                k_arg,
                v_arg,
                metadata_arg,
                retrieval_tables_arg,
                streaming_tables_arg,
                retrieval_head_flags,
                head_rank_table,
                num_retrieval_kv_heads=num_retrieval_kv_heads,
                num_streaming_kv_heads=num_streaming_kv_heads,
                kv_scale_quant_orig=kv_scale_quant_orig,
            )

        if (
            not self._can_batch_heterogeneous_decode()
            and self._should_split_heterogeneous_decode_batch(q, attn_metadata)
        ):
            # Kernels that are not yet row-length aware still have batch-max
            # timestep assumptions in their launch/template paths. Split only
            # those heterogeneous batches until their CUDA paths are fixed.
            outputs: list[torch.Tensor] = []
            extras: list[torch.Tensor] = []
            for req_idx in range(int(attn_metadata.num_reqs)):
                sliced_metadata = self._slice_decode_metadata_for_request(
                    attn_metadata,
                    req_idx,
                )
                (
                    sliced_retrieval_tables,
                    sliced_streaming_tables,
                    _,
                    _,
                    _,
                    _,
                ) = self._get_layer_decode_inputs(sliced_metadata)
                sliced_cached_page_idx = (
                    None
                    if cached_page_idx is None
                    else cached_page_idx[req_idx : req_idx + 1].contiguous()
                )
                output_row, extra_row = run_dispatch(
                    q[req_idx : req_idx + 1].contiguous(),
                    k[req_idx : req_idx + 1].contiguous(),
                    v[req_idx : req_idx + 1].contiguous(),
                    sliced_metadata,
                    sliced_retrieval_tables,
                    sliced_streaming_tables,
                    sliced_cached_page_idx,
                )
                outputs.append(output_row)
                if extra_row is not None:
                    extras.append(extra_row)
            combined_output = torch.cat(outputs, dim=0)
            combined_extra = torch.cat(extras, dim=0) if extras else None
            return combined_output, combined_extra

        return run_dispatch(
            q,
            k,
            v,
            attn_metadata,
            retrieval_block_tables,
            streaming_block_tables,
            cached_page_idx,
        )


class LServeRoPEKVUpdate(torch.nn.Module):
    layer_idx: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    max_position_embeddings: int
    tokens_per_block: int
    rotary_base: float
    kv_quant_granularity: LServeKVQuantGranularity
    kv_dtype: Literal["int4", "int8"]
    rope_scaling_factor: float
    neox_rotary_style: bool
    kv_cache_with_zeros: bool
    sink_size: int
    local_size: int
    _kernels: _LServeContextKernels | None

    def __init__(
        self,
        *,
        layer_idx: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_position_embeddings: int,
        tokens_per_block: int = 64,
        rotary_base: float = 10000.0,
        kv_quant_granularity: LServeKVQuantGranularity = "fine_grained",
        kv_dtype: Literal["int4", "int8"] = "int4",
        rope_scaling_factor: float = 1.0,
        neox_rotary_style: bool = True,
        kv_cache_with_zeros: bool = True,
        sink_size: int = 0,
        local_size: int = 0,
        kernels: _LServeContextKernels | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.tokens_per_block = tokens_per_block
        self.rotary_base = rotary_base
        self.kv_quant_granularity = kv_quant_granularity
        self.kv_dtype = kv_dtype
        self.rope_scaling_factor = rope_scaling_factor
        self.neox_rotary_style = neox_rotary_style
        self.kv_cache_with_zeros = kv_cache_with_zeros
        self.sink_size = sink_size
        self.local_size = local_size
        self._kernels = kernels

    @property
    def int4_kv(self) -> bool:
        return self.kv_dtype == "int4"

    def _get_kernels(self) -> _LServeContextKernels:
        if self._kernels is None:
            self._kernels = _load_lserve_context_kernels()
        return self._kernels

    def _resolve_layer_position(self, attn_metadata: LServeAttentionMetadata) -> int:
        try:
            return attn_metadata.layer_indices.index(self.layer_idx)
        except ValueError as exc:
            raise ValueError(
                f"LServe metadata does not contain layer index {self.layer_idx}."
            ) from exc

    def _get_layer_inputs(
        self,
        attn_metadata: LServeAttentionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        layer_position = self._resolve_layer_position(attn_metadata)
        return (
            attn_metadata.retrieval_block_tables[layer_position],
            attn_metadata.streaming_block_tables[layer_position],
            attn_metadata.retrieval_head_flags[layer_position],
            attn_metadata.head_rank_table[layer_position],
            attn_metadata.num_retrieval_kv_heads[layer_position],
            attn_metadata.num_streaming_kv_heads[layer_position],
        )

    def _get_update_block_tables(
        self,
        attn_metadata: LServeAttentionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return primary or legacy block tables for KV update."""
        layer_position = self._resolve_layer_position(attn_metadata)
        if (
            _lserve_legacy_pointer_component_enabled("update")
            and attn_metadata.legacy_retrieval_block_tables is not None
            and attn_metadata.legacy_streaming_block_tables is not None
        ):
            return (
                attn_metadata.legacy_retrieval_block_tables[layer_position],
                attn_metadata.legacy_streaming_block_tables[layer_position],
            )
        return (
            attn_metadata.retrieval_block_tables[layer_position],
            attn_metadata.streaming_block_tables[layer_position],
        )

    def _get_layer_kv_layout_args(
        self,
        attn_metadata: LServeAttentionMetadata,
    ) -> tuple[int, int, int, int, int, int, int, int]:
        layer_position = self._resolve_layer_position(attn_metadata)
        retrieval_layout = attn_metadata.retrieval_kv_layouts[layer_position]
        streaming_layout = attn_metadata.streaming_kv_layouts[layer_position]
        return (*retrieval_layout, *streaming_layout)

    def _get_query_lens(
        self,
        attn_metadata: LServeAttentionMetadata,
    ) -> torch.Tensor:
        """Build packed prefill query lengths from cumulative query offsets."""
        query_start_loc = attn_metadata.query_start_loc
        return (
            query_start_loc[1: attn_metadata.num_reqs + 1]
            - query_start_loc[: attn_metadata.num_reqs]
        ).to(dtype=torch.int32, device=query_start_loc.device).contiguous()

    def forward_per_tensor(
        self,
        qkv_proj_act_buffer: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
        *,
        kv_scale_orig_quant: torch.Tensor | None = None,
    ) -> None:
        if attn_metadata.padding_offsets is None:
            raise ValueError(
                "LServeRoPEKVUpdate requires padding_offsets in attention metadata."
            )
        padding_offsets = attn_metadata.padding_offsets
        (
            retrieval_block_tables,
            streaming_block_tables,
            retrieval_head_flags,
            head_rank_table,
            num_retrieval_kv_heads,
            num_streaming_kv_heads,
        ) = self._get_layer_inputs(attn_metadata)
        retrieval_block_tables, streaming_block_tables = (
            self._get_update_block_tables(attn_metadata)
        )
        query_lens = self._get_query_lens(attn_metadata)
        self._get_kernels().apply_bias_rope_update_kv_cache_per_tensor(
            qkv_proj_act_buffer,
            kv_scale_orig_quant,
            query_lens,
            attn_metadata.retrieval_context_lens,
            padding_offsets,
            retrieval_block_tables,
            streaming_block_tables,
            retrieval_head_flags,
            head_rank_table,
            self.num_heads,
            self.num_kv_heads,
            attn_metadata.max_seq_len,
            self.tokens_per_block,
            _kv_token_bytes(
                num_kv_heads=num_retrieval_kv_heads,
                head_dim=self.head_dim,
                kv_dtype=self.kv_dtype,
            ),
            _kv_token_bytes(
                num_kv_heads=num_streaming_kv_heads,
                head_dim=self.head_dim,
                kv_dtype=self.kv_dtype,
            ),
            self.sink_size,
            self.local_size,
            _ceil_div(self.sink_size, self.tokens_per_block),
            _ceil_div(self.local_size, self.tokens_per_block),
            num_retrieval_kv_heads,
            num_streaming_kv_heads,
            self.head_dim,
            self.rotary_base,
            self.rope_scaling_factor,
            self.max_position_embeddings,
            self.neox_rotary_style,
            self.int4_kv,
            self.kv_cache_with_zeros,
            *self._get_layer_kv_layout_args(attn_metadata),
        )

    def forward_fine_grained(
        self,
        qkv_proj_act_buffer: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
    ) -> None:
        if attn_metadata.padding_offsets is None:
            raise ValueError(
                "LServeRoPEKVUpdate requires padding_offsets in attention metadata."
            )
        padding_offsets = attn_metadata.padding_offsets
        (
            retrieval_block_tables,
            streaming_block_tables,
            retrieval_head_flags,
            head_rank_table,
            num_retrieval_kv_heads,
            num_streaming_kv_heads,
        ) = self._get_layer_inputs(attn_metadata)
        retrieval_block_tables, streaming_block_tables = (
            self._get_update_block_tables(attn_metadata)
        )
        query_lens = self._get_query_lens(attn_metadata)

        if num_streaming_kv_heads == 0:
            # The fine-grained prefill kernel receives a dual-path parameter set,
            # but the all-retrieval edge case has no valid streaming KV path.
            # Collapse the streaming-side block table here so the fused RoPE +
            # KV update only sees retrieval semantics for this layer.
            streaming_block_tables = streaming_block_tables[..., :0].contiguous()

        retrieval_token_bytes = _kv_token_bytes(
            num_kv_heads=num_retrieval_kv_heads,
            head_dim=self.head_dim,
            kv_dtype=self.kv_dtype,
        )
        streaming_token_bytes = _kv_token_bytes(
            num_kv_heads=num_streaming_kv_heads,
            head_dim=self.head_dim,
            kv_dtype=self.kv_dtype,
        )

        self._get_kernels().apply_bias_rope_update_kv_cache_fine_grained(
            qkv_proj_act_buffer,
            query_lens,
            attn_metadata.retrieval_context_lens,
            padding_offsets,
            retrieval_block_tables,
            streaming_block_tables,
            retrieval_head_flags,
            head_rank_table,
            self.num_heads,
            self.num_kv_heads,
            attn_metadata.max_seq_len,
            self.tokens_per_block,
            retrieval_token_bytes,
            streaming_token_bytes,
            self.sink_size,
            self.local_size,
            _ceil_div(self.sink_size, self.tokens_per_block),
            _ceil_div(self.local_size, self.tokens_per_block),
            num_retrieval_kv_heads,
            num_streaming_kv_heads,
            self.head_dim,
            self.rotary_base,
            self.rope_scaling_factor,
            self.max_position_embeddings,
            self.neox_rotary_style,
            self.int4_kv,
            self.kv_cache_with_zeros,
            *self._get_layer_kv_layout_args(attn_metadata),
        )

    @override
    def forward(
        self,
        qkv_proj_act_buffer: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
        *,
        kv_scale_orig_quant: torch.Tensor | None = None,
    ) -> None:
        if not attn_metadata.is_prompt:
            raise ValueError(
                "LServeRoPEKVUpdate only supports prompt/prefill attention metadata."
            )
        if self.kv_quant_granularity == "per_tensor":
            self.forward_per_tensor(
                qkv_proj_act_buffer,
                attn_metadata,
                kv_scale_orig_quant=kv_scale_orig_quant,
            )
            return
        if self.kv_quant_granularity == "fine_grained":
            self.forward_fine_grained(qkv_proj_act_buffer, attn_metadata)
            return
        raise NotImplementedError(
            f"Unsupported LServe KV quantization mode: {self.kv_quant_granularity}."
        )


class LServePagedMinMaxPool(torch.nn.Module):
    layer_idx: int
    tokens_per_block: int
    sub_chunk_size: int
    head_dim: int
    kv_dtype: Literal["int4", "int8"]
    kv_cache_with_zeros: bool
    _kernels: _LServeContextKernels | None

    def __init__(
        self,
        *,
        layer_idx: int,
        head_dim: int,
        tokens_per_block: int = 64,
        sub_chunk_size: int = 16,
        kv_dtype: Literal["int4", "int8"] = "int4",
        kv_cache_with_zeros: bool = True,
        kernels: _LServeContextKernels | None = None,
    ) -> None:
        super().__init__()
        if tokens_per_block % sub_chunk_size != 0:
            raise ValueError(
                "LServePagedMinMaxPool requires tokens_per_block to be divisible by sub_chunk_size."
            )
        self.layer_idx = layer_idx
        self.tokens_per_block = tokens_per_block
        self.sub_chunk_size = sub_chunk_size
        self.head_dim = head_dim
        self.kv_dtype = kv_dtype
        self.kv_cache_with_zeros = kv_cache_with_zeros
        self._kernels = kernels

    def _get_kernels(self) -> _LServeContextKernels:
        if self._kernels is None:
            self._kernels = _load_lserve_context_kernels()
        return self._kernels

    def _resolve_layer_position(self, attn_metadata: LServeAttentionMetadata) -> int:
        try:
            return attn_metadata.layer_indices.index(self.layer_idx)
        except ValueError as exc:
            raise ValueError(
                f"LServe metadata does not contain layer index {self.layer_idx}."
            ) from exc

    @override
    def forward(
        self,
        keys: torch.Tensor,
        attn_metadata: "LServeAttentionMetadata",
        pooling_heads_idx: torch.Tensor,
    ) -> None:
        if attn_metadata.cu_seqlens is None:
            raise ValueError(
                "LServePagedMinMaxPool requires cu_seqlens in attention metadata."
            )
        layer_position = self._resolve_layer_position(attn_metadata)
        num_retrieval_kv_heads = attn_metadata.num_retrieval_kv_heads[layer_position]
        retrieval_block_tables = attn_metadata.retrieval_block_tables[layer_position]
        if (
            _lserve_legacy_pointer_component_enabled("context_pool")
            and attn_metadata.legacy_retrieval_block_tables is not None
        ):
            retrieval_block_tables = (
                attn_metadata.legacy_retrieval_block_tables[layer_position]
            )
        self._get_kernels().paged_min_max_pool(
            keys,
            retrieval_block_tables,
            attn_metadata.cu_seqlens,
            pooling_heads_idx,
            attn_metadata.max_seq_len,
            self.sub_chunk_size,
            self.tokens_per_block,
            _kv_token_bytes(
                num_kv_heads=num_retrieval_kv_heads,
                head_dim=self.head_dim,
                kv_dtype=self.kv_dtype,
            ),
            self.kv_cache_with_zeros,
            *attn_metadata.retrieval_kv_layouts[layer_position],
        )


class LServeAttentionBackend(AttentionBackend):
    accept_output_buffer: bool = True
    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
    ]
    supported_kv_cache_dtypes: ClassVar[list["CacheDType"]] = [
        "auto",
        "float16",
        "bfloat16",
    ]
    forward_includes_kv_cache_update: bool = True
    forward_includes_rope: bool = True

    @staticmethod
    @override
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        return [64]

    @staticmethod
    @override
    def get_name() -> str:
        return "LSERVE"

    @staticmethod
    def get_metadata_cls() -> type["LServeAttentionMetadata"]:
        return LServeAttentionMetadata

    @staticmethod
    @override
    def get_impl_cls() -> type["LServeAttentionImpl"]:
        return LServeAttentionImpl

    @staticmethod
    @override
    def get_builder_cls() -> type["LServeAttentionMetadataBuilder"]:
        return LServeAttentionMetadataBuilder

    @staticmethod
    @override
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        del cache_dtype_str
        if block_size != 64:
            raise ValueError(
                f"LServe requires block_size=64, but got {block_size}."
            )
        return (2, num_blocks, block_size, num_kv_heads, head_size)


class LServeAttentionImpl(AttentionImpl[LServeAttentionMetadata]):
    num_heads: int
    head_size: int
    scale: float
    num_kv_heads: int
    alibi_slopes: torch.Tensor | None
    sliding_window: int | None
    kv_cache_dtype: str
    logits_soft_cap: float | None
    attn_type: str
    kv_sharing_target_layer_name: str | None
    layer_idx: int | None
    ctx_attn_config: CtxAttnConfig
    sparse_decode_mode: LServeSparseDecodeMode
    kv_quant_granularity: LServeKVQuantGranularity
    kv_dtype: Literal["int4", "int8"]
    tokens_per_block: int
    memory_max_len: int
    rotary_embedding_dim: int
    rotary_base: float
    rope_scaling_factor: float
    max_position_embeddings: int
    neox_rotary_style: bool
    kv_cache_with_zeros: bool
    sink_size: int
    local_size: int
    sub_chunk_size: int
    dynamic_sparse_token_budget: int
    multiblock_switch: int
    selector_update_interval: int
    selector_postprocess_cudagraph: bool
    _decode_attn: LServeDecodeAttention | None
    _prefill_attn: LServePrefillAttention | None
    _rope_kv_update: LServeRoPEKVUpdate | None
    _paged_min_max_pool: LServePagedMinMaxPool | None
    _debug_events_emitted: int

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: torch.Tensor | Sequence[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        layer_idx: int | None = None,
        ctx_attn_config: CtxAttnConfig | None = None,
        sparse_decode_mode: LServeSparseDecodeMode | None = None,
        kv_quant_granularity: LServeKVQuantGranularity | None = None,
        kv_dtype: Literal["int4", "int8"] | None = None,
        tokens_per_block: int = 64,
        memory_max_len: int | None = None,
        rotary_embedding_dim: int | None = None,
        rotary_base: float | None = None,
        rope_scaling_factor: float | None = None,
        max_position_embeddings: int | None = None,
        neox_rotary_style: bool = True,
        kv_cache_with_zeros: bool = True,
        sink_size: int = 0,
        local_size: int = 0,
        sub_chunk_size: int = 16,
        dynamic_sparse_token_budget: int = 0,
        multiblock_switch: int = 2048,
        selector_update_interval: int = 1,
    ) -> None:
        vllm_config = get_current_vllm_config()
        model_config = vllm_config.model_config
        hf_config = model_config.hf_config
        sp_attn_config = getattr(vllm_config, "lserve_sp_attn_config", None)
        dec_attn_config = getattr(sp_attn_config, "dec_attn_config", None)

        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.alibi_slopes = _normalize_alibi_slopes(alibi_slopes)
        self.sliding_window = sliding_window
        self.kv_cache_dtype = kv_cache_dtype
        self.logits_soft_cap = logits_soft_cap
        self.attn_type = attn_type
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        self.layer_idx = layer_idx
        self.ctx_attn_config = ctx_attn_config or getattr(
            sp_attn_config, "ctx_attn_config", None
        ) or CtxAttnConfig()
        self.sparse_decode_mode = (
            sparse_decode_mode
            or getattr(dec_attn_config, "sparse_decode_mode", None)
            or "sparse"
        )
        self.kv_quant_granularity = (
            kv_quant_granularity
            or getattr(dec_attn_config, "kv_quant_granularity", None)
            or "fine_grained"
        )
        self.kv_dtype = (
            kv_dtype or getattr(dec_attn_config, "kv_dtype", None) or "int4"
        )
        self.tokens_per_block = tokens_per_block
        self.memory_max_len = memory_max_len or model_config.max_model_len
        self.rotary_embedding_dim = rotary_embedding_dim or head_size
        self.rotary_base = float(
            getattr(hf_config, "rope_theta", 10000.0)
            if rotary_base is None
            else rotary_base
        )
        # NOTE: LServe CUDA kernels only support linear RoPE scaling.
        # For models using non-linear RoPE (e.g. llama3 piecewise scaling),
        # passing the config's factor (e.g. 8.0) causes the kernel to apply
        # linear scaling to ALL dimensions, which is catastrophically wrong.
        # Setting factor=1.0 makes the kernel apply basic RoPE (base=theta,
        # no scaling), which is correct for high-freq dims and much closer
        # for low/mid-freq dims than applying the wrong scaling type.
        # TODO: Implement proper llama3 RoPE support in CUDA kernels or
        # decouple RoPE from the fused KV-cache-update kernel.
        rope_scaling = cast(dict[str, object] | None,
                            getattr(hf_config, "rope_scaling", None))
        default_rope_scaling_factor = 1.0
        if rope_scaling is not None:
            rope_type = rope_scaling.get("type") or rope_scaling.get(
                "rope_type")
            if rope_type == "linear":
                # Only linear RoPE is natively supported by the kernel
                factor = rope_scaling.get("factor")
                if isinstance(factor, int | float):
                    default_rope_scaling_factor = float(factor)
            else:
                # Non-linear RoPE (llama3, yarn, etc.): force factor=1.0
                # to avoid applying wrong linear scaling
                logger.warning(
                    "LServe kernels only support linear RoPE scaling, "
                    "but model uses '%s'. Forcing rope_scaling_factor=1.0. "
                    "This may cause minor accuracy loss for long-context "
                    "tasks on low-frequency RoPE dimensions.", rope_type)
        self.rope_scaling_factor = (
            default_rope_scaling_factor
            if rope_scaling_factor is None
            else rope_scaling_factor
        )
        self.max_position_embeddings = max_position_embeddings or int(
            getattr(hf_config, "max_position_embeddings", self.memory_max_len)
        )
        self.neox_rotary_style = neox_rotary_style
        self.kv_cache_with_zeros = kv_cache_with_zeros
        self.sink_size = sink_size or int(
            getattr(dec_attn_config, "dec_sink_token", 0) or 0
        )
        self.local_size = local_size or int(
            getattr(dec_attn_config, "dec_local_token", 0) or 0
        )
        self.sub_chunk_size = sub_chunk_size
        self.dynamic_sparse_token_budget = (
            dynamic_sparse_token_budget
            or int(
                getattr(dec_attn_config, "dynamic_sparse_token_budget", 0) or 0
            )
        )
        self.multiblock_switch = multiblock_switch
        self.selector_update_interval = selector_update_interval
        self.selector_postprocess_cudagraph = not bool(model_config.enforce_eager)

        self._decode_attn = None
        self._prefill_attn = None
        self._rope_kv_update = None
        self._paged_min_max_pool = None
        self._debug_events_emitted = 0

        _report_lserve_page_size_once(
            tokens_per_block=self.tokens_per_block,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_size,
            kv_dtype=self.kv_dtype,
            kv_quant_granularity=self.kv_quant_granularity,
            sparse_decode_mode=self.sparse_decode_mode,
            sub_chunk_size=self.sub_chunk_size,
        )
        self._debug_log_init()

    def _should_debug_layer(self, layer_idx: int) -> bool:
        """Return whether runtime debug should be emitted for this layer."""
        if not _lserve_debug_enabled():
            return False
        layer_filter = _lserve_debug_layer_filter()
        return layer_filter is None or layer_filter == layer_idx

    def _debug_log(self, message: str, *args: object) -> None:
        """Emit one bounded LServe debug log message."""
        if not _lserve_debug_enabled():
            return
        if self._debug_events_emitted >= _lserve_debug_max_events():
            return
        self._debug_events_emitted += 1
        logger.warning("[LSERVE_RUNTIME_DEBUG] " + message, *args)

    def _debug_log_init(self) -> None:
        """Log one-time kernel configuration that affects correctness."""
        if not _lserve_debug_enabled():
            return
        self._debug_log(
            (
                "init: kv_dtype=%s kv_quant_granularity=%s sparse_decode_mode=%s "
                "tokens_per_block=%d sink=%d local=%d rope_base=%s "
                "rope_scaling_factor=%s max_position_embeddings=%d "
                "memory_max_len=%d kv_cache_with_zeros=%s"
            ),
            self.kv_dtype,
            self.kv_quant_granularity,
            self.sparse_decode_mode,
            self.tokens_per_block,
            self.sink_size,
            self.local_size,
            self.rotary_base,
            self.rope_scaling_factor,
            self.max_position_embeddings,
            self.memory_max_len,
            self.kv_cache_with_zeros,
        )

    def _debug_log_attn_metadata(
        self,
        *,
        phase: str,
        layer_idx: int,
        attn_metadata: LServeAttentionMetadata,
        kv_scale_quant_orig: torch.Tensor | None = None,
    ) -> None:
        """Log the per-layer metadata that determines LServe attention semantics."""
        if not self._should_debug_layer(layer_idx):
            return
        layer_position = self._get_layer_position(layer_idx, attn_metadata)
        self._debug_log(
            (
                "%s layer=%d is_prompt=%s num_reqs=%d num_actual_tokens=%d "
                "max_seq_len=%d seq_lens=%s retrieval_context_lens=%s "
                "streaming_context_lens=%s retrieval_heads=%d streaming_heads=%d "
                "head_mask=%s retrieval_head_flags=%s kv_scale=%s "
                "query_start_loc=%s cu_seqlens=%s kv_page_indices=%s "
                "padding_offsets=%s "
                "retrieval_block_table=%s streaming_block_table=%s "
                "max_retrieval_blocks=%d max_streaming_blocks=%d"
            ),
            phase,
            layer_idx,
            attn_metadata.is_prompt,
            attn_metadata.num_reqs,
            attn_metadata.num_actual_tokens,
            attn_metadata.max_seq_len,
            _summarize_tensor(attn_metadata.seq_lens),
            _summarize_tensor(attn_metadata.retrieval_context_lens),
            _summarize_tensor(attn_metadata.streaming_context_lens),
            attn_metadata.num_retrieval_kv_heads[layer_position],
            attn_metadata.num_streaming_kv_heads[layer_position],
            _summarize_tensor(attn_metadata.head_mask_type[layer_position]),
            _summarize_tensor(attn_metadata.retrieval_head_flags[layer_position]),
            _summarize_tensor(kv_scale_quant_orig),
            _summarize_tensor(attn_metadata.query_start_loc),
            _summarize_tensor(attn_metadata.cu_seqlens),
            _summarize_tensor(attn_metadata.kv_page_indices),
            _summarize_tensor(attn_metadata.padding_offsets),
            _summarize_block_table(
                attn_metadata.retrieval_block_tables[layer_position]
            ),
            _summarize_block_table(
                attn_metadata.streaming_block_tables[layer_position]
            ),
            attn_metadata.max_retrieval_block_table_len,
            attn_metadata.max_streaming_block_table_len,
        )

    def _debug_log_rope_comparison(
        self,
        *,
        layer_idx: int,
        attn_metadata: LServeAttentionMetadata,
        key_before_rope: torch.Tensor,
        key_after_rope: torch.Tensor,
    ) -> None:
        """Compare fused-kernel key rotation against a PyTorch reference RoPE."""
        if not _lserve_rope_debug_enabled() or not self._should_debug_layer(layer_idx):
            return
        num_actual = attn_metadata.num_actual_tokens
        if num_actual <= 0:
            return
        positions = _build_token_positions(attn_metadata, device=key_before_rope.device)
        if positions.numel() != num_actual:
            self._debug_log(
                "rope_compare layer=%d skipped: positions=%d num_actual=%d",
                layer_idx,
                positions.numel(),
                num_actual,
            )
            return
        ref_key = _apply_reference_rope(
            key_before_rope[:num_actual],
            positions=positions,
            rotary_dim=self.rotary_embedding_dim,
            rope_theta=self.rotary_base,
            neox_rotary_style=self.neox_rotary_style,
        )
        fused_key = key_after_rope[:num_actual].float()
        ref_key = ref_key.float()
        abs_diff = (fused_key - ref_key).abs()
        max_abs_diff = float(abs_diff.max().item())
        mean_abs_diff = float(abs_diff.mean().item())
        fused_flat = fused_key.reshape(num_actual, -1)
        ref_flat = ref_key.reshape(num_actual, -1)
        cosine = F.cosine_similarity(fused_flat, ref_flat, dim=-1, eps=1e-8)
        cosine_mean = float(cosine.mean().item())
        cosine_min = float(cosine.min().item())
        self._debug_log(
            (
                "rope_compare layer=%d rope_theta=%s rotary_dim=%d "
                "max_abs_diff=%.6e mean_abs_diff=%.6e "
                "cosine_mean=%.6f cosine_min=%.6f "
                "positions=%s fused_key=%s ref_key=%s"
            ),
            layer_idx,
            self.rotary_base,
            self.rotary_embedding_dim,
            max_abs_diff,
            mean_abs_diff,
            cosine_mean,
            cosine_min,
            _summarize_tensor(positions, limit=6),
            _summarize_tensor(fused_key[0, 0, : min(8, fused_key.shape[-1])]),
            _summarize_tensor(ref_key[0, 0, : min(8, ref_key.shape[-1])]),
        )

    def _debug_log_kv_cache_comparison(
        self,
        *,
        layer_idx: int,
        attn_metadata: LServeAttentionMetadata,
        prompt_key: torch.Tensor,
        prompt_value: torch.Tensor,
    ) -> None:
        """Read back quantized K/V vectors from cache and compare with prompt activations."""
        if not _lserve_kv_debug_enabled() or not self._should_debug_layer(layer_idx):
            return
        if self.kv_quant_granularity != "fine_grained":
            self._debug_log(
                "kv_cache_compare layer=%d skipped: kv_quant_granularity=%s",
                layer_idx,
                self.kv_quant_granularity,
            )
            return
        if self.kv_dtype != "int8":
            self._debug_log(
                "kv_cache_compare layer=%d skipped: kv_dtype=%s",
                layer_idx,
                self.kv_dtype,
            )
            return
        layer_position = self._get_layer_position(layer_idx, attn_metadata)
        layer_name = attn_metadata.layer_names[layer_position]
        retrieval_flags = attn_metadata.retrieval_head_flags[layer_position]
        retrieval_heads = torch.where(retrieval_flags != 0)[0]
        if retrieval_heads.numel() == 0:
            self._debug_log("kv_cache_compare layer=%d skipped: no retrieval heads", layer_idx)
            return
        req_idx = 0
        seq_len = int(attn_metadata.retrieval_context_lens[req_idx].item())
        if seq_len <= 0:
            self._debug_log("kv_cache_compare layer=%d skipped: seq_len=%d", layer_idx, seq_len)
            return
        if prompt_key.shape[0] < seq_len or prompt_value.shape[0] < seq_len:
            self._debug_log(
                (
                    "kv_cache_compare layer=%d skipped: activation rows do not "
                    "cover full retrieval context. key_rows=%d value_rows=%d "
                    "seq_len=%d is_prompt=%s num_actual_tokens=%d"
                ),
                layer_idx,
                prompt_key.shape[0],
                prompt_value.shape[0],
                seq_len,
                attn_metadata.is_prompt,
                attn_metadata.num_actual_tokens,
            )
            return
        token_idx = seq_len - 1
        head_idx = int(retrieval_heads[0].item())
        head_rank = int(attn_metadata.head_rank_table[layer_position][head_idx].item())
        retrieval_block_tables = attn_metadata.retrieval_block_tables[layer_position]
        if retrieval_block_tables.ndim != 3 or retrieval_block_tables.shape[1] != 2:
            self._debug_log(
                "kv_cache_compare layer=%d skipped: unexpected block table shape=%s",
                layer_idx,
                tuple(retrieval_block_tables.shape),
            )
            return
        num_retrieval_heads = int(attn_metadata.num_retrieval_kv_heads[layer_position])
        size_per_token = self.head_size * num_retrieval_heads

        def _read_cache_vec(token_pos: int, kv_idx: int) -> tuple[np.ndarray, np.ndarray, float, float]:
            cur_block_idx = token_pos // self.tokens_per_block
            cur_local_idx = token_pos % self.tokens_per_block
            block_ptr = int(retrieval_block_tables[req_idx, kv_idx, cur_block_idx].item())
            if block_ptr == 0:
                raise RuntimeError(f"block_ptr=0 for kv_idx={kv_idx}, block={cur_block_idx}")
            data_offset = head_rank * self.tokens_per_block * self.head_size + cur_local_idx * self.head_size
            scale_base_offset = self.tokens_per_block * size_per_token
            scale_offset = scale_base_offset + 2 * (head_rank * self.tokens_per_block + cur_local_idx)
            zero_offset = scale_base_offset + 2 * (
                num_retrieval_heads * self.tokens_per_block
                + head_rank * self.tokens_per_block
                + cur_local_idx
            )
            quant_bytes = _cuda_copy_device_bytes(block_ptr + data_offset, self.head_size)
            scale_bytes = _cuda_copy_device_bytes(block_ptr + scale_offset, 2)
            zero_bytes = _cuda_copy_device_bytes(block_ptr + zero_offset, 2)
            quant = np.frombuffer(quant_bytes, dtype=np.uint8).astype(np.float32)
            scale = float(np.frombuffer(scale_bytes, dtype=np.float16)[0])
            zero = float(np.frombuffer(zero_bytes, dtype=np.float16)[0])
            dequant = (quant - zero) * scale
            return quant, dequant, scale, zero

        sample_positions = [0, seq_len // 2, token_idx]
        seen_positions: set[int] = set()
        for sample_pos in sample_positions:
            if sample_pos in seen_positions:
                continue
            seen_positions.add(sample_pos)
            try:
                k_quant, k_dequant, k_scale, k_zero = _read_cache_vec(sample_pos, 0)
                v_quant, v_dequant, v_scale, v_zero = _read_cache_vec(sample_pos, 1)
            except Exception as exc:
                self._debug_log(
                    "kv_cache_compare layer=%d failed during cudaMemcpy/readback: %s",
                    layer_idx,
                    exc,
                )
                return

            prompt_k = prompt_key[sample_pos, head_idx].detach().float().cpu().numpy()
            prompt_v = prompt_value[sample_pos, head_idx].detach().float().cpu().numpy()
            k_abs_diff = np.abs(k_dequant - prompt_k)
            v_abs_diff = np.abs(v_dequant - prompt_v)
            k_cosine = float(np.dot(k_dequant, prompt_k) / (np.linalg.norm(k_dequant) * np.linalg.norm(prompt_k) + 1e-12))
            v_cosine = float(np.dot(v_dequant, prompt_v) / (np.linalg.norm(v_dequant) * np.linalg.norm(prompt_v) + 1e-12))
            self._debug_log(
                (
                    "kv_cache_compare layer=%d req=%d token=%d head=%d head_rank=%d "
                    "K(scale=%.6e zero=%.6e max_abs=%.6e mean_abs=%.6e cosine=%.6f) "
                    "V(scale=%.6e zero=%.6e max_abs=%.6e mean_abs=%.6e cosine=%.6f) "
                    "k_quant=%s k_dequant=%s prompt_k=%s "
                    "v_quant=%s v_dequant=%s prompt_v=%s"
                ),
                layer_idx,
                req_idx,
                sample_pos,
                head_idx,
                head_rank,
                k_scale,
                k_zero,
                float(k_abs_diff.max()),
                float(k_abs_diff.mean()),
                k_cosine,
                v_scale,
                v_zero,
                float(v_abs_diff.max()),
                float(v_abs_diff.mean()),
                v_cosine,
                k_quant[:8].tolist(),
                k_dequant[:8].tolist(),
                prompt_k[:8].tolist(),
                v_quant[:8].tolist(),
                v_dequant[:8].tolist(),
                prompt_v[:8].tolist(),
            )

        debug_block = _lserve_kv_debug_block()
        if debug_block is None:
            return
        max_block_idx = retrieval_block_tables.shape[-1] - 1
        if debug_block < 0 or debug_block > max_block_idx:
            self._debug_log(
                "kv_block_scan layer=%d skipped: requested block=%d, available=[0,%d]",
                layer_idx,
                debug_block,
                max_block_idx,
            )
            return

        block_start = debug_block * self.tokens_per_block
        if block_start >= seq_len:
            self._debug_log(
                "kv_block_scan layer=%d skipped: block=%d starts at token=%d beyond seq_len=%d",
                layer_idx,
                debug_block,
                block_start,
                seq_len,
            )
            return

        k_cosines: list[float] = []
        v_cosines: list[float] = []
        bad_k_tokens: list[int] = []
        bad_v_tokens: list[int] = []
        first_bad_k: tuple[int, float, float] | None = None
        first_bad_v: tuple[int, float, float] | None = None
        scanned_tokens = min(self.tokens_per_block, seq_len - block_start)

        bad_k_details: list[tuple[int, float, float, float, float, list[float], list[int], list[int], list[int]]] = []

        for local_token in range(scanned_tokens):
            token_pos = block_start + local_token
            try:
                k_quant, k_dequant, k_scale, k_zero = _read_cache_vec(token_pos, 0)
                _, v_dequant, _, _ = _read_cache_vec(token_pos, 1)
            except Exception as exc:
                self._debug_log(
                    "kv_block_scan layer=%d block=%d failed during readback at token=%d: %s",
                    layer_idx,
                    debug_block,
                    token_pos,
                    exc,
                )
                return

            prompt_k = prompt_key[token_pos, head_idx].detach().float().cpu().numpy()
            prompt_v = prompt_value[token_pos, head_idx].detach().float().cpu().numpy()
            k_abs = np.abs(k_dequant - prompt_k)
            v_abs = np.abs(v_dequant - prompt_v)
            k_cos = float(np.dot(k_dequant, prompt_k) / (np.linalg.norm(k_dequant) * np.linalg.norm(prompt_k) + 1e-12))
            v_cos = float(np.dot(v_dequant, prompt_v) / (np.linalg.norm(v_dequant) * np.linalg.norm(prompt_v) + 1e-12))
            k_cosines.append(k_cos)
            v_cosines.append(v_cos)
            if k_cos < 0.99:
                bad_k_tokens.append(token_pos)
                if first_bad_k is None:
                    first_bad_k = (token_pos, k_cos, float(k_abs.max()))
                if len(bad_k_details) < 4:
                    ref_scale, ref_zero = _compute_uint8_quant_params(prompt_k)
                    requant_cache = _quantize_uint8(
                        prompt_k,
                        scale=k_scale,
                        zero=k_zero,
                    )
                    requant_ref = _quantize_uint8(
                        prompt_k,
                        scale=ref_scale,
                        zero=ref_zero,
                    )
                    bad_k_details.append((
                        token_pos,
                        k_scale,
                        k_zero,
                        ref_scale,
                        ref_zero,
                        prompt_k[:8].tolist(),
                        k_quant[:8].astype(np.int32).tolist(),
                        requant_cache[:8].astype(np.int32).tolist(),
                        requant_ref[:8].astype(np.int32).tolist(),
                    ))
            if v_cos < 0.99:
                bad_v_tokens.append(token_pos)
                if first_bad_v is None:
                    first_bad_v = (token_pos, v_cos, float(v_abs.max()))

        self._debug_log(
            (
                "kv_block_scan layer=%d block=%d token_range=[%d,%d] head=%d head_rank=%d "
                "K(cos_min=%.6f cos_mean=%.6f bad_tokens=%s first_bad=%s) "
                "V(cos_min=%.6f cos_mean=%.6f bad_tokens=%s first_bad=%s)"
            ),
            layer_idx,
            debug_block,
            block_start,
            block_start + scanned_tokens - 1,
            head_idx,
            head_rank,
            min(k_cosines) if k_cosines else 1.0,
            float(np.mean(k_cosines)) if k_cosines else 1.0,
            bad_k_tokens[:12],
            first_bad_k,
            min(v_cosines) if v_cosines else 1.0,
            float(np.mean(v_cosines)) if v_cosines else 1.0,
            bad_v_tokens[:12],
            first_bad_v,
        )
        for (
            token_pos,
            cache_scale,
            cache_zero,
            ref_scale,
            ref_zero,
            prompt_prefix,
            cache_quant_prefix,
            requant_cache_prefix,
            requant_ref_prefix,
        ) in bad_k_details:
            self._debug_log(
                (
                    "kv_block_scan_detail layer=%d block=%d token=%d "
                    "cache_scale=%.6e cache_zero=%.6e ref_scale=%.6e ref_zero=%.6e "
                    "prompt_k=%s cache_quant=%s requant_cache=%s requant_ref=%s"
                ),
                layer_idx,
                debug_block,
                token_pos,
                cache_scale,
                cache_zero,
                ref_scale,
                ref_zero,
                prompt_prefix,
                cache_quant_prefix,
                requant_cache_prefix,
                requant_ref_prefix,
            )

    def _debug_collect_recompute_kv_snapshot(
        self,
        *,
        layer_idx: int,
        attn_metadata: LServeAttentionMetadata,
    ) -> dict[int, tuple[int, int, bytes, bytes, bytes, bytes, bytes, bytes]] | None:
        """Read small KV-cache byte snapshots around one-token prefill updates.

        Decode-side P/D transfer normally loads the whole prompt KV cache, then
        the scheduler runs a one-token prompt pass to produce logits.  This
        helper samples token 0 and the final prompt token before/after the
        fused RoPE+KV update, so logs can prove whether that update writes the
        intended cache slot or accidentally mutates an unrelated token.
        """
        if not _lserve_recompute_debug_enabled():
            return None
        if not self._should_debug_layer(layer_idx):
            return None
        if self.kv_quant_granularity != "fine_grained":
            self._debug_log(
                "recompute_kv_snapshot layer=%d skipped: kv_quant_granularity=%s",
                layer_idx,
                self.kv_quant_granularity,
            )
            return None
        if attn_metadata.num_reqs <= 0 or attn_metadata.num_actual_tokens != 1:
            return None

        layer_position = self._get_layer_position(layer_idx, attn_metadata)
        layer_name = attn_metadata.layer_names[layer_position]
        retrieval_flags = attn_metadata.retrieval_head_flags[layer_position]
        retrieval_heads = torch.where(retrieval_flags != 0)[0]
        if retrieval_heads.numel() == 0:
            self._debug_log(
                "recompute_kv_snapshot layer=%d skipped: no retrieval heads",
                layer_idx,
            )
            return None

        req_idx = 0
        seq_len = int(attn_metadata.retrieval_context_lens[req_idx].item())
        if seq_len <= 1:
            return None

        retrieval_block_tables = attn_metadata.retrieval_block_tables[layer_position]
        if retrieval_block_tables.ndim != 3 or retrieval_block_tables.shape[1] != 2:
            self._debug_log(
                "recompute_kv_snapshot layer=%d skipped: unexpected block table shape=%s",
                layer_idx,
                tuple(retrieval_block_tables.shape),
            )
            return None

        head_idx = int(retrieval_heads[0].item())
        head_rank = int(attn_metadata.head_rank_table[layer_position][head_idx].item())
        num_retrieval_heads = int(attn_metadata.num_retrieval_kv_heads[layer_position])
        data_bytes_per_token = (
            self.head_size if self.kv_dtype == "int8" else _ceil_div(self.head_size, 2)
        )
        size_per_token = _kv_token_bytes(
            num_kv_heads=num_retrieval_heads,
            head_dim=self.head_size,
            kv_dtype=self.kv_dtype,
        )
        scale_region_offset = self.tokens_per_block * size_per_token
        sample_data_bytes = min(16, data_bytes_per_token)
        sample_scale_bytes = 2
        snapshots: dict[
            int,
            tuple[int, int, bytes, bytes, bytes, bytes, bytes, bytes],
        ] = {}

        for token_pos in sorted({0, seq_len - 1}):
            block_idx = token_pos // self.tokens_per_block
            local_idx = token_pos % self.tokens_per_block
            if block_idx >= retrieval_block_tables.shape[-1]:
                self._debug_log(
                    "recompute_kv_snapshot layer=%d skipped token=%d: "
                    "block=%d outside table_shape=%s",
                    layer_idx,
                    token_pos,
                    block_idx,
                    tuple(retrieval_block_tables.shape),
                )
                continue

            k_block_ptr = int(retrieval_block_tables[req_idx, 0, block_idx].item())
            v_block_ptr = int(retrieval_block_tables[req_idx, 1, block_idx].item())
            if k_block_ptr == 0 or v_block_ptr == 0:
                self._debug_log(
                    "recompute_kv_snapshot layer=%d skipped token=%d: "
                    "k_ptr=%d v_ptr=%d",
                    layer_idx,
                    token_pos,
                    k_block_ptr,
                    v_block_ptr,
                )
                continue

            data_offset = (
                head_rank * self.tokens_per_block * data_bytes_per_token
                + local_idx * data_bytes_per_token
            )
            scale_offset = scale_region_offset + 2 * (
                head_rank * self.tokens_per_block + local_idx
            )
            if self.kv_cache_with_zeros:
                zero_offset = scale_region_offset + 2 * (
                    num_retrieval_heads * self.tokens_per_block
                    + head_rank * self.tokens_per_block
                    + local_idx
                )
            else:
                zero_offset = scale_offset

            try:
                snapshots[token_pos] = (
                    k_block_ptr,
                    v_block_ptr,
                    _cuda_copy_device_bytes(k_block_ptr + data_offset, sample_data_bytes),
                    _cuda_copy_device_bytes(v_block_ptr + data_offset, sample_data_bytes),
                    _cuda_copy_device_bytes(k_block_ptr + scale_offset, sample_scale_bytes),
                    _cuda_copy_device_bytes(v_block_ptr + scale_offset, sample_scale_bytes),
                    _cuda_copy_device_bytes(k_block_ptr + zero_offset, sample_scale_bytes),
                    _cuda_copy_device_bytes(v_block_ptr + zero_offset, sample_scale_bytes),
                )
            except Exception as exc:
                self._debug_log(
                    "recompute_kv_snapshot layer=%d failed token=%d: %s",
                    layer_idx,
                    token_pos,
                    exc,
                )
                return None

        return snapshots

    def _debug_log_recompute_kv_update_effect(
        self,
        *,
        layer_idx: int,
        attn_metadata: LServeAttentionMetadata,
        before: dict[
            int,
            tuple[int, int, bytes, bytes, bytes, bytes, bytes, bytes],
        ] | None,
        after: dict[
            int,
            tuple[int, int, bytes, bytes, bytes, bytes, bytes, bytes],
        ] | None,
    ) -> None:
        """Log which sampled KV-cache tokens changed across one recompute update."""
        if before is None or after is None:
            return
        if not before and not after:
            return

        query_lens = (
            attn_metadata.query_start_loc[1: attn_metadata.num_reqs + 1]
            - attn_metadata.query_start_loc[: attn_metadata.num_reqs]
        )
        padding_prefix = (
            None
            if attn_metadata.padding_offsets is None
            else attn_metadata.padding_offsets[: min(8, attn_metadata.padding_offsets.numel())]
            .detach()
            .cpu()
            .tolist()
        )
        seq_len = int(attn_metadata.retrieval_context_lens[0].item())
        token_reports: list[str] = []
        for token_pos in sorted(set(before) | set(after)):
            before_value = before.get(token_pos)
            after_value = after.get(token_pos)
            changed = before_value != after_value
            if after_value is None:
                token_reports.append(f"token={token_pos}:missing_after")
                continue
            k_ptr, v_ptr, k_data, v_data, k_scale, v_scale, k_zero, v_zero = after_value
            before_k = [] if before_value is None else list(before_value[2])
            before_v = [] if before_value is None else list(before_value[3])
            before_k_scale = [] if before_value is None else list(before_value[4])
            before_v_scale = [] if before_value is None else list(before_value[5])
            before_k_zero = [] if before_value is None else list(before_value[6])
            before_v_zero = [] if before_value is None else list(before_value[7])
            k_data_changed = before_value is not None and before_value[2] != k_data
            v_data_changed = before_value is not None and before_value[3] != v_data
            k_scale_changed = before_value is not None and before_value[4] != k_scale
            v_scale_changed = before_value is not None and before_value[5] != v_scale
            k_zero_changed = before_value is not None and before_value[6] != k_zero
            v_zero_changed = before_value is not None and before_value[7] != v_zero
            token_reports.append(
                "token=%d changed=%s k_ptr=%d v_ptr=%d "
                "k_data_changed=%s v_data_changed=%s "
                "k_scale_changed=%s v_scale_changed=%s "
                "k_zero_changed=%s v_zero_changed=%s "
                "k_data_before=%s k_data_after=%s "
                "v_data_before=%s v_data_after=%s "
                "k_scale_before=%s k_scale_after=%s "
                "v_scale_before=%s v_scale_after=%s "
                "k_zero_before=%s k_zero_after=%s "
                "v_zero_before=%s v_zero_after=%s"
                % (
                    token_pos,
                    changed,
                    k_ptr,
                    v_ptr,
                    k_data_changed,
                    v_data_changed,
                    k_scale_changed,
                    v_scale_changed,
                    k_zero_changed,
                    v_zero_changed,
                    before_k,
                    list(k_data),
                    before_v,
                    list(v_data),
                    before_k_scale,
                    list(k_scale),
                    before_v_scale,
                    list(v_scale),
                    before_k_zero,
                    list(k_zero),
                    before_v_zero,
                    list(v_zero),
                )
            )

        self._debug_log(
            (
                "recompute_kv_update_effect layer=%d seq_len=%d "
                "num_actual_tokens=%d max_seq_len=%d query_lens=%s "
                "query_start_loc=%s padding_offsets_prefix=%s reports=%s"
            ),
            layer_idx,
            seq_len,
            attn_metadata.num_actual_tokens,
            attn_metadata.max_seq_len,
            query_lens.detach().cpu().tolist(),
            attn_metadata.query_start_loc.detach().cpu().tolist(),
            padding_prefix,
            " | ".join(token_reports),
        )

    def _debug_log_recompute_kv_activation_match(
        self,
        *,
        layer_idx: int,
        attn_metadata: LServeAttentionMetadata,
        prompt_key: torch.Tensor,
        prompt_value: torch.Tensor,
    ) -> None:
        """Compare recomputed one-token K/V activations with the last cache slot."""
        if not _lserve_recompute_debug_enabled():
            return
        if not self._should_debug_layer(layer_idx):
            return
        if self.kv_quant_granularity != "fine_grained" or self.kv_dtype != "int8":
            self._debug_log(
                "recompute_kv_activation_match layer=%d skipped: "
                "granularity=%s kv_dtype=%s",
                layer_idx,
                self.kv_quant_granularity,
                self.kv_dtype,
            )
            return
        if attn_metadata.num_reqs <= 0 or attn_metadata.num_actual_tokens != 1:
            return
        if prompt_key.shape[0] == 0 or prompt_value.shape[0] == 0:
            return

        layer_position = self._get_layer_position(layer_idx, attn_metadata)
        layer_name = attn_metadata.layer_names[layer_position]
        retrieval_flags = attn_metadata.retrieval_head_flags[layer_position]
        retrieval_heads = torch.where(retrieval_flags != 0)[0]
        if retrieval_heads.numel() == 0:
            return

        req_idx = 0
        seq_len = int(attn_metadata.retrieval_context_lens[req_idx].item())
        if seq_len <= 0:
            return
        token_pos = seq_len - 1
        block_idx = token_pos // self.tokens_per_block
        local_idx = token_pos % self.tokens_per_block
        retrieval_block_tables = attn_metadata.retrieval_block_tables[layer_position]
        if block_idx >= retrieval_block_tables.shape[-1]:
            self._debug_log(
                "recompute_kv_activation_match layer=%d skipped: "
                "last_block=%d table_shape=%s",
                layer_idx,
                block_idx,
                tuple(retrieval_block_tables.shape),
            )
            return

        head_idx = int(retrieval_heads[0].item())
        head_rank = int(attn_metadata.head_rank_table[layer_position][head_idx].item())
        num_retrieval_heads = int(attn_metadata.num_retrieval_kv_heads[layer_position])
        size_per_token = _kv_token_bytes(
            num_kv_heads=num_retrieval_heads,
            head_dim=self.head_size,
            kv_dtype=self.kv_dtype,
        )
        scale_region_offset = self.tokens_per_block * size_per_token
        data_offset = (
            head_rank * self.tokens_per_block * self.head_size
            + local_idx * self.head_size
        )
        scale_offset = scale_region_offset + 2 * (
            head_rank * self.tokens_per_block + local_idx
        )
        zero_offset = scale_region_offset + 2 * (
            num_retrieval_heads * self.tokens_per_block
            + head_rank * self.tokens_per_block
            + local_idx
        )

        try:
            k_block_ptr = int(retrieval_block_tables[req_idx, 0, block_idx].item())
            v_block_ptr = int(retrieval_block_tables[req_idx, 1, block_idx].item())
            k_quant = np.frombuffer(
                _cuda_copy_device_bytes(k_block_ptr + data_offset, self.head_size),
                dtype=np.uint8,
            ).astype(np.float32)
            v_quant = np.frombuffer(
                _cuda_copy_device_bytes(v_block_ptr + data_offset, self.head_size),
                dtype=np.uint8,
            ).astype(np.float32)
            k_scale = float(
                np.frombuffer(
                    _cuda_copy_device_bytes(k_block_ptr + scale_offset, 2),
                    dtype=np.float16,
                )[0]
            )
            v_scale = float(
                np.frombuffer(
                    _cuda_copy_device_bytes(v_block_ptr + scale_offset, 2),
                    dtype=np.float16,
                )[0]
            )
            k_zero = float(
                np.frombuffer(
                    _cuda_copy_device_bytes(k_block_ptr + zero_offset, 2),
                    dtype=np.float16,
                )[0]
            )
            v_zero = float(
                np.frombuffer(
                    _cuda_copy_device_bytes(v_block_ptr + zero_offset, 2),
                    dtype=np.float16,
                )[0]
            )
        except Exception as exc:
            self._debug_log(
                "recompute_kv_activation_match layer=%d failed: %s",
                layer_idx,
                exc,
            )
            return

        cache_k = (k_quant - k_zero) * k_scale
        cache_v = (v_quant - v_zero) * v_scale
        activation_k = prompt_key[0, head_idx].detach().float().cpu().numpy()
        activation_v = prompt_value[0, head_idx].detach().float().cpu().numpy()
        k_abs = np.abs(cache_k - activation_k)
        v_abs = np.abs(cache_v - activation_v)
        k_cosine = float(
            np.dot(cache_k, activation_k)
            / (np.linalg.norm(cache_k) * np.linalg.norm(activation_k) + 1e-12)
        )
        v_cosine = float(
            np.dot(cache_v, activation_v)
            / (np.linalg.norm(cache_v) * np.linalg.norm(activation_v) + 1e-12)
        )
        self._debug_log(
            (
                "recompute_kv_activation_match layer=%d seq_len=%d token=%d "
                "head=%d head_rank=%d "
                "K(scale=%.6e zero=%.6e max_abs=%.6e mean_abs=%.6e "
                "cosine=%.6f) "
                "V(scale=%.6e zero=%.6e max_abs=%.6e mean_abs=%.6e "
                "cosine=%.6f) "
                "k_quant=%s cache_k=%s activation_k=%s "
                "v_quant=%s cache_v=%s activation_v=%s"
            ),
            layer_idx,
            seq_len,
            token_pos,
            head_idx,
            head_rank,
            k_scale,
            k_zero,
            float(k_abs.max()),
            float(k_abs.mean()),
            k_cosine,
            v_scale,
            v_zero,
            float(v_abs.max()),
            float(v_abs.mean()),
            v_cosine,
            k_quant[:8].astype(np.int32).tolist(),
            cache_k[:8].tolist(),
            activation_k[:8].tolist(),
            v_quant[:8].astype(np.int32).tolist(),
            cache_v[:8].tolist(),
            activation_v[:8].tolist(),
        )

    def _debug_log_selector_snapshot(
        self,
        *,
        layer_idx: int,
        attn_metadata: LServeAttentionMetadata,
    ) -> None:
        """Dump retrieval-page pointers and min/max stats before selector runs."""
        if not _lserve_selector_debug_enabled() or not self._should_debug_layer(
            layer_idx
        ):
            return
        layer_position = self._get_layer_position(layer_idx, attn_metadata)
        layer_name = attn_metadata.layer_names[layer_position]
        retrieval_flags = attn_metadata.retrieval_head_flags[layer_position]
        retrieval_heads = torch.where(retrieval_flags != 0)[0]
        if retrieval_heads.numel() == 0:
            self._debug_log(
                "selector_snapshot layer=%d skipped: no retrieval heads",
                layer_idx,
            )
            return
        retrieval_block_tables = attn_metadata.retrieval_block_tables[layer_position]
        if retrieval_block_tables.ndim != 3 or retrieval_block_tables.shape[1] != 2:
            self._debug_log(
                "selector_snapshot layer=%d skipped: unexpected block table shape=%s",
                layer_idx,
                tuple(retrieval_block_tables.shape),
            )
            return

        req_idx = 0
        seq_len = int(attn_metadata.retrieval_context_lens[req_idx].item())
        if seq_len <= 0:
            self._debug_log(
                "selector_snapshot layer=%d skipped: seq_len=%d",
                layer_idx,
                seq_len,
            )
            return

        head_idx = int(retrieval_heads[0].item())
        head_rank = int(attn_metadata.head_rank_table[layer_position][head_idx].item())
        num_retrieval_heads = int(attn_metadata.num_retrieval_kv_heads[layer_position])
        size_per_token = _kv_token_bytes(
            num_kv_heads=num_retrieval_heads,
            head_dim=self.head_size,
            kv_dtype=self.kv_dtype,
        )
        half_bytes = np.dtype(np.float16).itemsize
        zeros_multiplier = 2 if self.kv_cache_with_zeros else 1
        scale_region_bytes = (
            self.tokens_per_block
            * num_retrieval_heads
            * zeros_multiplier
            * half_bytes
        )
        sub_chunks_per_block = self.tokens_per_block // self.sub_chunk_size
        stats_stride_bytes = num_retrieval_heads * self.head_size * half_bytes
        first_block = 0
        last_block = (seq_len - 1) // self.tokens_per_block
        valid_tokens_in_last_block = ((seq_len - 1) % self.tokens_per_block) + 1
        block_indices = sorted({first_block, last_block})
        stats_present = self.sparse_decode_mode == "sparse"

        table_prefix = retrieval_block_tables[
            req_idx, 0, : min(6, retrieval_block_tables.shape[-1])
        ]
        table_prefix_list = [int(x) for x in table_prefix.detach().cpu().tolist()]
        summaries: list[str] = []
        for block_idx in block_indices:
            if block_idx >= retrieval_block_tables.shape[-1]:
                summaries.append(f"block={block_idx}:out_of_table")
                continue
            k_block_ptr = int(retrieval_block_tables[req_idx, 0, block_idx].item())
            if k_block_ptr == 0:
                summaries.append(f"block={block_idx}:k_ptr=0")
                continue

            if not stats_present:
                summaries.append(
                    f"block={block_idx} k_ptr={k_block_ptr} stats_present=False"
                )
                continue

            block_logs: list[str] = []
            stats_nan_count = 0
            stats_inf_count = 0
            stats_finite_count = 0
            for sub_chunk_idx in range(min(2, sub_chunks_per_block)):
                stats_base = (
                    k_block_ptr
                    + self.tokens_per_block * size_per_token
                    + scale_region_bytes
                )
                sub_chunk_offset = sub_chunk_idx * stats_stride_bytes
                head_offset = head_rank * self.head_size * half_bytes
                stats_region_bytes = sub_chunks_per_block * stats_stride_bytes
                max_ptr = stats_base + sub_chunk_offset + head_offset
                min_ptr = (
                    stats_base
                    + stats_region_bytes
                    + sub_chunk_offset
                    + head_offset
                )
                stats_sample_bytes = min(8, self.head_size) * half_bytes
                max_vals = np.frombuffer(
                    _cuda_copy_device_bytes(max_ptr, stats_sample_bytes),
                    dtype=np.float16,
                ).astype(np.float32)
                min_vals = np.frombuffer(
                    _cuda_copy_device_bytes(min_ptr, stats_sample_bytes),
                    dtype=np.float16,
                ).astype(np.float32)
                stats_nan_count += int(np.isnan(max_vals).sum())
                stats_nan_count += int(np.isnan(min_vals).sum())
                stats_inf_count += int(np.isinf(max_vals).sum())
                stats_inf_count += int(np.isinf(min_vals).sum())
                stats_finite_count += int(np.isfinite(max_vals).sum())
                stats_finite_count += int(np.isfinite(min_vals).sum())
                block_logs.append(
                    f"sub={sub_chunk_idx} max={max_vals.tolist()} "
                    f"min={min_vals.tolist()}"
                )
            summaries.append(
                f"block={block_idx} k_ptr={k_block_ptr} stats_present=True "
                f"nan={stats_nan_count} inf={stats_inf_count} "
                f"finite={stats_finite_count} {' ; '.join(block_logs)}"
            )

        self._debug_log(
            (
                "selector_snapshot layer=%d req=%d seq_len=%d head_idx=%d "
                "head_rank=%d retrieval_heads=%d table_shape=%s "
                "last_block=%d valid_tokens_in_last_block=%d "
                "stats_present=%s k_ptr_prefix=%s %s"
            ),
            layer_idx,
            req_idx,
            seq_len,
            head_idx,
            head_rank,
            num_retrieval_heads,
            tuple(retrieval_block_tables.shape),
            last_block,
            valid_tokens_in_last_block,
            stats_present,
            table_prefix_list,
            " | ".join(summaries),
        )

    def _record_score_topk_warm_pages(
        self,
        *,
        layer_idx: int,
        attn_metadata: LServeAttentionMetadata,
        prompt_query: torch.Tensor,
        prompt_key: torch.Tensor,
    ) -> None:
        """Record score-topk warm retrieval pages from last-token attention."""
        if (
            not _lserve_pk_fire_and_wait_metrics_enabled()
            or not is_lserve_unified_kv_enabled()
            or get_unified_kv_warm_policy() != "score_topk"
            or attn_metadata.req_ids is None
            or attn_metadata.retrieval_group_idx is None
            or attn_metadata.cu_seqlens is None
            or not has_kv_transfer_group()
        ):
            return
        connector = get_kv_transfer_group()
        if not bool(getattr(connector, "is_producer", False)):
            return
        record_method = getattr(connector, "record_lserve_score_topk_pages", None)
        if record_method is None:
            return

        layer_position = self._get_layer_position(layer_idx, attn_metadata)
        layer_name = attn_metadata.layer_names[layer_position]
        retrieval_flags = attn_metadata.retrieval_head_flags[layer_position]
        retrieval_kv_heads = torch.where(retrieval_flags != 0)[0].to(
            device=prompt_query.device,
            dtype=torch.long,
        )
        if retrieval_kv_heads.numel() == 0:
            return
        if prompt_query.shape[1] % prompt_key.shape[1] != 0:
            return
        query_group = prompt_query.shape[1] // prompt_key.shape[1]
        cu_seqlens = attn_metadata.cu_seqlens.detach().to("cpu", dtype=torch.int64)
        for req_idx, request_id in enumerate(attn_metadata.req_ids):
            if req_idx + 1 >= cu_seqlens.numel():
                continue
            start = int(cu_seqlens[req_idx].item())
            end = int(cu_seqlens[req_idx + 1].item())
            seq_len = end - start
            if seq_len <= 0:
                continue
            if req_idx < attn_metadata.retrieval_context_lens.numel():
                seq_len = min(
                    seq_len,
                    int(attn_metadata.retrieval_context_lens[req_idx].item()),
                )
            if seq_len <= 0:
                continue
            req_start = start
            req_end = start + seq_len
            if req_end > prompt_key.shape[0] or req_end > prompt_query.shape[0]:
                continue
            q_last = prompt_query[req_end - 1].float()
            q_by_kv_head = q_last.reshape(
                prompt_key.shape[1],
                query_group,
                prompt_query.shape[-1],
            )
            q_retrieval = q_by_kv_head.index_select(0, retrieval_kv_heads)
            k_retrieval = prompt_key[req_start:req_end].float().index_select(
                1,
                retrieval_kv_heads,
            )
            token_scores_by_query_head = torch.einsum(
                "hgd,thd->hgt",
                q_retrieval,
                k_retrieval,
            ) * self.scale
            token_scores_by_query_head = torch.softmax(
                token_scores_by_query_head,
                dim=-1,
            )
            token_scores_by_head = token_scores_by_query_head.mean(dim=1)
            token_scores = token_scores_by_head.mean(dim=0)
            num_pages = _ceil_div(seq_len, self.tokens_per_block)
            if num_pages <= 0:
                continue
            page_ids = torch.arange(
                seq_len,
                device=token_scores.device,
                dtype=torch.long,
            ) // self.tokens_per_block
            page_scores = torch.zeros(
                num_pages,
                device=token_scores.device,
                dtype=torch.float32,
            )
            page_scores.scatter_add_(0, page_ids, token_scores.to(torch.float32))
            page_scores_by_head = torch.zeros(
                (token_scores_by_head.shape[0], num_pages),
                device=token_scores_by_head.device,
                dtype=torch.float32,
            )
            page_scores_by_head.scatter_add_(
                1,
                page_ids.unsqueeze(0).expand(token_scores_by_head.shape[0], -1),
                token_scores_by_head.to(torch.float32),
            )
            configured_page_budget = get_unified_kv_warm_page_budget()
            if configured_page_budget > 0:
                topk_pages = min(num_pages, configured_page_budget)
            else:
                topk_tokens = get_unified_kv_warm_topk_tokens(seq_len)
                topk_pages = min(
                    num_pages,
                    max(1, _ceil_div(topk_tokens, self.tokens_per_block)),
                )
            selected_pages = select_lserve_unified_kv_warm_pages(
                num_pages,
                policy="score_topk",
                page_budget=topk_pages,
                scores=page_scores.detach().cpu().tolist(),
            )
            page_scores_by_head_cpu = page_scores_by_head.detach().cpu().tolist()
            retrieval_head_ids = retrieval_kv_heads.detach().cpu().tolist()
            selected_pages_by_head = {
                int(head_id): select_lserve_unified_kv_warm_pages(
                    num_pages,
                    policy="score_topk",
                    page_budget=topk_pages,
                    scores=page_scores_by_head_cpu[head_rank],
                )
                for head_rank, head_id in enumerate(retrieval_head_ids)
            }
            record_method(
                request_id=request_id,
                layer_name=layer_name,
                group_idx=attn_metadata.retrieval_group_idx,
                logical_page_ids=selected_pages,
                logical_page_ids_by_head=selected_pages_by_head,
            )

    def _resolve_layer_idx(self, layer: AttentionLayer) -> int:
        if self.layer_idx is not None:
            return self.layer_idx
        layer_name = getattr(layer, "layer_name", "")
        self.layer_idx = extract_layer_index(layer_name)
        return self.layer_idx

    def _get_layer_position(
        self,
        layer_idx: int,
        attn_metadata: LServeAttentionMetadata,
    ) -> int:
        try:
            return attn_metadata.layer_indices.index(layer_idx)
        except ValueError as exc:
            raise ValueError(
                f"LServe metadata does not contain layer index {layer_idx}."
            ) from exc

    def _get_kv_scale_quant_orig(
        self,
        layer: AttentionLayer,
        *,
        device: torch.device,
    ) -> torch.Tensor | None:
        if self.kv_quant_granularity != "per_tensor":
            return None
        k_scale = getattr(layer, "_k_scale", None)
        v_scale = getattr(layer, "_v_scale", None)
        if k_scale is None or v_scale is None:
            raise ValueError(
                "Per-tensor LServe attention requires layer._k_scale and layer._v_scale."
            )
        return torch.stack(
            (
                torch.as_tensor(k_scale, device=device, dtype=torch.float32).reshape(-1)[0],
                torch.as_tensor(v_scale, device=device, dtype=torch.float32).reshape(-1)[0],
            )
        )

    def _get_pooling_heads_idx(
        self,
        layer_idx: int,
        attn_metadata: LServeAttentionMetadata,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        del device
        layer_position = self._get_layer_position(layer_idx, attn_metadata)
        return attn_metadata.retrieval_head_indices[layer_position]

    def _get_decode_attn(self, layer_idx: int) -> LServeDecodeAttention:
        if self._decode_attn is None:
            self._decode_attn = LServeDecodeAttention(
                layer_idx=layer_idx,
                head_dim=self.head_size,
                memory_max_len=self.memory_max_len,
                tokens_per_block=self.tokens_per_block,
                rotary_embedding_dim=self.rotary_embedding_dim,
                rotary_base=self.rotary_base,
                sparse_decode_mode=self.sparse_decode_mode,
                kv_quant_granularity=self.kv_quant_granularity,
                kv_dtype=self.kv_dtype,
                alibi_slopes=self.alibi_slopes,
                rope_scaling_factor=self.rope_scaling_factor,
                neox_rotary_style=self.neox_rotary_style,
                kv_cache_with_zeros=self.kv_cache_with_zeros,
                sink_size=self.sink_size,
                local_size=self.local_size,
                sub_chunk_size=self.sub_chunk_size,
                dynamic_sparse_token_budget=self.dynamic_sparse_token_budget,
                multiblock_switch=self.multiblock_switch,
                selector_update_interval=self.selector_update_interval,
                selector_postprocess_cudagraph=(
                    self.selector_postprocess_cudagraph
                ),
            )
        return self._decode_attn

    def _get_prefill_attn(self, layer_idx: int) -> LServePrefillAttention:
        if self._prefill_attn is None:
            self._prefill_attn = LServePrefillAttention(
                layer_idx=layer_idx,
                ctx_attn_config=self.ctx_attn_config,
                tokens_per_block=self.tokens_per_block,
            )
        return self._prefill_attn

    def _get_rope_kv_update(self, layer_idx: int) -> LServeRoPEKVUpdate:
        if self._rope_kv_update is None:
            self._rope_kv_update = LServeRoPEKVUpdate(
                layer_idx=layer_idx,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_size,
                max_position_embeddings=self.max_position_embeddings,
                tokens_per_block=self.tokens_per_block,
                rotary_base=self.rotary_base,
                kv_quant_granularity=self.kv_quant_granularity,
                kv_dtype=self.kv_dtype,
                rope_scaling_factor=self.rope_scaling_factor,
                neox_rotary_style=self.neox_rotary_style,
                kv_cache_with_zeros=self.kv_cache_with_zeros,
                sink_size=self.sink_size,
                local_size=self.local_size,
            )
        return self._rope_kv_update

    def _get_paged_min_max_pool(self, layer_idx: int) -> LServePagedMinMaxPool:
        if self._paged_min_max_pool is None:
            self._paged_min_max_pool = LServePagedMinMaxPool(
                layer_idx=layer_idx,
                head_dim=self.head_size,
                tokens_per_block=self.tokens_per_block,
                sub_chunk_size=self.sub_chunk_size,
                kv_dtype=self.kv_dtype,
                kv_cache_with_zeros=self.kv_cache_with_zeros,
            )
        return self._paged_min_max_pool

    def _slice_decode_tensors_to_actual_tokens(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Drop CUDAGraph padding rows before dispatching decode kernels."""
        num_actual = int(attn_metadata.num_actual_tokens)
        if num_actual <= 0 or num_actual > query.shape[0]:
            raise RuntimeError(
                "Invalid LServe decode num_actual_tokens: "
                f"num_actual={num_actual}, query_rows={query.shape[0]}"
            )
        return (
            query[:num_actual].contiguous(),
            key[:num_actual].contiguous(),
            value[:num_actual].contiguous(),
            num_actual,
        )

    def _restore_decode_output_shape(
        self,
        result: torch.Tensor,
        *,
        original_num_rows: int,
        num_actual: int,
    ) -> torch.Tensor:
        """Pad decode output back to the graph-captured row count if required."""
        if num_actual == original_num_rows:
            return result
        padded_result = result.new_zeros((original_num_rows, *result.shape[1:]))
        padded_result[:num_actual].copy_(result)
        return padded_result

    def _is_single_token_prompt_extend(
        self,
        attn_metadata: LServeAttentionMetadata,
    ) -> bool:
        """Return whether a prompt batch is a one-token cached-prefix extend."""
        if not attn_metadata.is_prompt or attn_metadata.max_seq_len <= 1:
            return False
        return attn_metadata.is_single_token_prompt_extend

    def _cast_reuse(self, name: str, src: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Cast ``src`` to ``dtype`` into a persistent per-role buffer.

        A plain ``src.to(dtype)`` allocates a fresh tensor every decode step. The
        allocation -- not the cast kernel -- is what stalls the host ~100µs+ here:
        the background LRU install thread holds the CUDA caching-allocator lock,
        so a per-step allocation blocks on that lock while the GPU idles (a large
        bubble). Reusing the buffer needs no allocation, so it never contends for
        that lock; ``copy_`` does the dtype cast in place. The kernel consumes the
        buffer within the same step before the next reuse, so same-stream ordering
        makes it race-free (same reasoning as ``_merge_output_buf``). Realloc only
        on shape/device change.
        """
        buf = getattr(self, name, None)
        if buf is None or buf.shape != src.shape or buf.device != src.device or buf.dtype != dtype:
            buf = torch.empty_like(src, dtype=dtype)
            setattr(self, name, buf)
        buf.copy_(src)
        return buf

    @override
    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: LServeAttentionMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del kv_cache
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "LServeAttentionImpl does not support fused output quantization."
            )

        if attn_metadata is None:
            # Profiling run.
            return output.fill_(0)

        layer_idx = self._resolve_layer_idx(layer)
        if (
            attn_metadata.is_prompt
            and self._is_single_token_prompt_extend(attn_metadata)
            and _lserve_pd_skip_prompt_extend_attention()
        ):
            # In P/D serving the final prompt token D is already included in
            # prefill-side KV, and the exact hidden state for D is transferred
            # separately for first-token sampling. This prompt-extend step exists
            # only to let vLLM's scheduler advance the decode worker request from
            # "prompt" to "decode"; it must not recompute attention for D or write
            # D into KV again. Returning zero preserves tensor shape while the
            # model runner later replaces the sampled hidden row with prefill's
            # transferred hidden state.
            self._debug_log(
                "prompt_extend_skip_attention layer=%d num_actual_tokens=%d "
                "max_seq_len=%d seq_lens=%s",
                layer_idx,
                attn_metadata.num_actual_tokens,
                attn_metadata.max_seq_len,
                _summarize_tensor(attn_metadata.seq_lens),
            )
            result = torch.zeros_like(query)
            if output is not None:
                _ = output.copy_(result)
                return output
            return result

        if attn_metadata.is_prompt:
            q_size = self.num_heads * self.head_size
            kv_size = self.num_kv_heads * self.head_size
            key_before_rope = None
            if _lserve_rope_debug_enabled() and self._should_debug_layer(layer_idx):
                key_before_rope = key.detach().clone()
            qkv_proj_act_buffer = torch.cat(
                (
                    query.reshape(query.shape[0], q_size),
                    key.reshape(key.shape[0], kv_size),
                    value.reshape(value.shape[0], kv_size),
                ),
                dim=-1,
            ).contiguous()

            kv_scale_quant_orig = self._get_kv_scale_quant_orig(layer, device=query.device)
            kv_scale_orig_quant = (
                None
                if kv_scale_quant_orig is None
                else torch.reciprocal(kv_scale_quant_orig)
            )
            self._debug_log_attn_metadata(
                phase="prefill",
                layer_idx=layer_idx,
                attn_metadata=attn_metadata,
                kv_scale_quant_orig=kv_scale_quant_orig,
            )

            # The LServe CUDA kernels (apply_bias_rope_update_kv_cache) are
            # compiled for FP16 only.  Cast to FP16 before the kernel call and
            # restore the original dtype afterward so downstream attention sees
            # the model's native precision.
            orig_dtype = qkv_proj_act_buffer.dtype
            if orig_dtype != torch.float16:
                qkv_proj_act_buffer = qkv_proj_act_buffer.to(torch.float16)

            # Truncate the qkv buffer to only real (non-padding) tokens before
            # passing to the RoPE/KV-update kernel.  CUDAGraph may pad the
            # activation tensors beyond batch_size * max_seq_len.  The C++
            # kernel derives token_num from qkv.size(0) and unconditionally
            # accesses block tables using batch_beam_idx = global_token_idx /
            # max_seq_len.  Padded tokens get batch_beam_idx >= batch_size,
            # causing an out-of-bounds block-table access and a CUDA illegal-
            # memory-access error.  Truncating here ensures the kernel only
            # processes valid tokens.
            num_actual = attn_metadata.num_actual_tokens
            qkv_for_kernel = qkv_proj_act_buffer[:num_actual]
            recompute_kv_before = self._debug_collect_recompute_kv_snapshot(
                layer_idx=layer_idx,
                attn_metadata=attn_metadata,
            )

            self._get_rope_kv_update(layer_idx).forward(
                qkv_for_kernel,
                attn_metadata=attn_metadata,
                kv_scale_orig_quant=kv_scale_orig_quant,
            )
            recompute_kv_after = self._debug_collect_recompute_kv_snapshot(
                layer_idx=layer_idx,
                attn_metadata=attn_metadata,
            )
            self._debug_log_recompute_kv_update_effect(
                layer_idx=layer_idx,
                attn_metadata=attn_metadata,
                before=recompute_kv_before,
                after=recompute_kv_after,
            )

            # Copy the RoPE-transformed values back into the full padded buffer
            # so downstream code (view_as, flash-attn) sees the original shape.
            qkv_proj_act_buffer[:num_actual] = qkv_for_kernel

            prompt_query = qkv_proj_act_buffer[:, :q_size]
            prompt_key = qkv_proj_act_buffer[:, q_size:q_size + kv_size]
            prompt_value = qkv_proj_act_buffer[:, q_size + kv_size:]
            prompt_query = prompt_query.view_as(query)
            prompt_key = prompt_key.view_as(key)
            prompt_value = prompt_value.view_as(value)
            if key_before_rope is not None:
                self._debug_log_rope_comparison(
                    layer_idx=layer_idx,
                    attn_metadata=attn_metadata,
                    key_before_rope=key_before_rope,
                    key_after_rope=prompt_key,
                )
            self._debug_log_kv_cache_comparison(
                layer_idx=layer_idx,
                attn_metadata=attn_metadata,
                prompt_key=prompt_key,
                prompt_value=prompt_value,
            )
            self._debug_log_recompute_kv_activation_match(
                layer_idx=layer_idx,
                attn_metadata=attn_metadata,
                prompt_key=prompt_key,
                prompt_value=prompt_value,
            )

            if self.sparse_decode_mode == "sparse" and attn_metadata.cu_seqlens is not None:
                pooling_heads_idx = self._get_pooling_heads_idx(
                    layer_idx,
                    attn_metadata,
                    device=prompt_key.device,
                )
                if pooling_heads_idx.numel() > 0:
                    self._get_paged_min_max_pool(layer_idx).forward(
                        prompt_key.contiguous(),
                        attn_metadata,
                        pooling_heads_idx,
                    )
            self._record_score_topk_warm_pages(
                layer_idx=layer_idx,
                attn_metadata=attn_metadata,
                prompt_query=prompt_query,
                prompt_key=prompt_key,
            )

            # Restore the original dtype after all LServe FP16-only kernels
            # (RoPE/KV-update and paged min-max pooling) have finished.
            if orig_dtype != torch.float16:
                prompt_query = prompt_query.to(orig_dtype)
                prompt_key = prompt_key.to(orig_dtype)
                prompt_value = prompt_value.to(orig_dtype)

            if self._is_single_token_prompt_extend(attn_metadata):
                self._debug_log(
                    "prompt_extend_decode layer=%d num_actual_tokens=%d "
                    "max_seq_len=%d seq_lens=%s",
                    layer_idx,
                    attn_metadata.num_actual_tokens,
                    attn_metadata.max_seq_len,
                    _summarize_tensor(attn_metadata.seq_lens),
                )
                self._debug_log_selector_snapshot(
                    layer_idx=layer_idx,
                    attn_metadata=attn_metadata,
                )
                original_num_rows = query.shape[0]
                decode_query, decode_key, decode_value, num_actual = (
                    self._slice_decode_tensors_to_actual_tokens(
                        query,
                        key,
                        value,
                        attn_metadata,
                    )
                )
                if decode_query.dtype != torch.float16:
                    decode_query = self._cast_reuse("_dec_q_f16", decode_query, torch.float16)
                    decode_key = self._cast_reuse("_dec_k_f16", decode_key, torch.float16)
                    decode_value = self._cast_reuse("_dec_v_f16", decode_value, torch.float16)
                result, extra = self._get_decode_attn(layer_idx).forward(
                    decode_query,
                    decode_key,
                    decode_value,
                    attn_metadata=attn_metadata,
                    kv_scale_quant_orig=kv_scale_quant_orig,
                )
                del extra
                result = self._restore_decode_output_shape(
                    result,
                    original_num_rows=original_num_rows,
                    num_actual=num_actual,
                )
                if result.dtype != orig_dtype:
                    result = result.to(orig_dtype)
            else:
                result = self._get_prefill_attn(layer_idx).forward(
                    prompt_query,
                    prompt_key,
                    prompt_value,
                    attn_metadata,
                )
        else:
            orig_dtype = query.dtype
            if orig_dtype != torch.float16:
                query = self._cast_reuse("_dec_q2_f16", query, torch.float16)
                key = self._cast_reuse("_dec_k2_f16", key, torch.float16)
                value = self._cast_reuse("_dec_v2_f16", value, torch.float16)

            kv_scale_quant_orig = self._get_kv_scale_quant_orig(
                layer,
                device=query.device,
            )
            self._debug_log_attn_metadata(
                phase="decode",
                layer_idx=layer_idx,
                attn_metadata=attn_metadata,
                kv_scale_quant_orig=kv_scale_quant_orig,
            )
            self._debug_log_selector_snapshot(
                layer_idx=layer_idx,
                attn_metadata=attn_metadata,
            )

            original_num_rows = query.shape[0]
            query, key, value, num_actual = self._slice_decode_tensors_to_actual_tokens(
                query,
                key,
                value,
                attn_metadata,
            )
            result, extra = self._get_decode_attn(layer_idx).forward(
                query,
                key,
                value,
                attn_metadata=attn_metadata,
                kv_scale_quant_orig=kv_scale_quant_orig,
            )
            result = self._restore_decode_output_shape(
                result,
                original_num_rows=original_num_rows,
                num_actual=num_actual,
            )

            if orig_dtype != torch.float16:
                result = result.to(orig_dtype)

        if output is not None:
            _ = output.copy_(result)
            return output
        return result
