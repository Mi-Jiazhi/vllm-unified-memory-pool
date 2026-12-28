# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Monolithic full-step CUDA graph for Unified KV split decode.

Replaces per-layer ``BreakableCUDAGraphWrapper`` breaks + ``LayoutGraphCache``
segment graphs with ONE full-model CUDA graph per ``(batch_descriptor,
active_pages_bucket, producer_topology, tokbuf_mode, input_addresses)`` key.

Only the per-round scalar/slice fields on the ``ukv_detect_publish_map_p16``
nodes change from step to step; :class:`DpmBatchUpdater` in
``unified_kv_peer_fetch`` patches all layers in a single C++ call before one
``graph.replay()`` launches the entire PP stage without graph-boundary bubbles.
"""

from __future__ import annotations

import os
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.offloader.base import get_offloader
from vllm.utils.torch_utils import weak_ref_tensors

logger = init_logger(__name__)

_WARMING = object()
_FAILED = object()
_MAX_FULL_STEP_GRAPHS = max(
    16, int(os.environ.get("UNIFIED_KV_MAX_FULL_STEP_GRAPHS", "128"))
)
# Maximum active_pages supported by ukv_detect_publish_map_p16_kernel on-chip SMEM.
_DPM_MAX_SMEM_PAGES = 16384
_DPM_ACTIVE_PAGES_BUCKET = int(
    os.environ.get("UNIFIED_KV_DPM_ACTIVE_PAGES_BUCKET", "0")
)


def is_full_step_graph_enabled() -> bool:
    return os.environ.get("UNIFIED_KV_FULL_STEP_GRAPH", "1") == "1"


def is_defer_kv_update_enabled() -> bool:
    return os.environ.get("UNIFIED_KV_DEFER_KV_CACHE_UPDATE", "1") == "1"


def is_hoist_tokbuf_join_enabled() -> bool:
    return os.environ.get("UNIFIED_KV_HOIST_TOKBUF_JOIN", "1") == "1"


def is_topk_dpm_pdl_enabled() -> bool:
    return os.environ.get("UNIFIED_KV_TOPK_DPM_PDL", "1") == "1"


@dataclass
class FullStepLayerRecord:
    """Captured metadata for one CSA layer's DPM node in a full-step graph."""

    layer_name: str
    layer_index: int
    provider: Any
    session: Any
    arena: Any
    page_ids_capacity: int
    max_miss_pages: int
    staging_units: int
    # Precomputed per-partition (slot_base, masks_ptr, whole_ptr, mask_cap,
    # rows_ptr, max_staging_rows) to avoid tensor slicing on replay.
    partition_table: tuple[tuple[int, int, int, int, int, int], ...]


@dataclass
class FullStepCaptureContext:
    """Thread-local state active while capturing a monolithic full-step graph."""

    key: tuple
    expected_layers: int
    dpm_active_pages: int
    layers: list[FullStepLayerRecord] = field(default_factory=list)
    deferred_kv_updates: dict[str, Callable[[], None]] = field(default_factory=dict)
    pending_hot_wb: dict[str, Any] | None = None
    invalid_reason: str | None = None

    def mark_invalid(self, reason: str) -> None:
        if self.invalid_reason is None:
            self.invalid_reason = reason

    def defer_kv_update(self, layer_name: str, fn: Callable[[], None]) -> None:
        self.deferred_kv_updates[layer_name] = fn

    def take_deferred_kv_update(self, layer_name: str) -> Callable[[], None] | None:
        return self.deferred_kv_updates.pop(layer_name, None)

    def flush_remaining_kv_updates(self) -> None:
        while self.deferred_kv_updates:
            _, fn = self.deferred_kv_updates.popitem()
            fn()

    def set_pending_hot_wb(self, payload: dict[str, Any]) -> None:
        self.pending_hot_wb = payload

    def take_pending_hot_wb(self) -> dict[str, Any] | None:
        payload = self.pending_hot_wb
        self.pending_hot_wb = None
        return payload

    def flush_pending_hot_wb(self) -> None:
        payload = self.take_pending_hot_wb()
        if payload is not None:
            ws = payload["ws"]
            ws.launch_swap_and_push(
                layer_index=payload["layer_index"],
                kv_cache=payload["kv_cache"],
                block_table=payload["block_table"],
                session=payload["session"],
                num_requests=payload["num_requests"],
                hot_max_swaps=payload["hot_max_swaps"],
                wb_ctas_override=payload["wb_ctas_override"],
            )


_tls = threading.local()


def get_full_step_capture_context() -> FullStepCaptureContext | None:
    return getattr(_tls, "capture_ctx", None)


def is_full_step_capturing() -> bool:
    return getattr(_tls, "capture_ctx", None) is not None


def _build_partition_table(
    provider: Any, device: torch.device, storage_block_size: int
) -> tuple[tuple[int, int, int, int, int, int], ...]:
    arena = provider.arena
    slot_count = arena.event_capacity_pages
    max_staging_rows = slot_count * storage_block_size
    rows: list[tuple[int, int, int, int, int, int]] = []
    for part in range(arena.partitions):
        slot_base = arena.partition_slot_base(part)
        row_masks, whole_pages = provider._row_mask_buffer(
            device, slot_base, slot_count
        )
        staging_rows = provider._staging_rows_buffer(device, slot_base, slot_count)
        rows.append(
            (
                int(slot_base),
                int(row_masks.data_ptr()),
                int(whole_pages.data_ptr()),
                int(row_masks.numel()),
                int(staging_rows.data_ptr()),
                int(max_staging_rows),
            )
        )
    return tuple(rows)


def _bucket_dpm_active_pages(raw_active_pages: int, page_stride: int) -> int:
    """Bucket DPM active_pages to avoid full-step CUDA graph cache thrashing.

    When ``page_stride <= _DPM_MAX_SMEM_PAGES`` (e.g. 12,672 pages for 200K
    context), pinning ``active_pages`` to ``page_stride`` collapses the graph
    working set to a single bucket per batch size at negligible SMEM/Phase-0
    cost (Phase 0 is hidden under cooperative_topk via SM90 PDL and Phase 2
    scans <= 512 words in one pass).
    """
    if _DPM_ACTIVE_PAGES_BUCKET > 0:
        b = _DPM_ACTIVE_PAGES_BUCKET
        return min(page_stride, ((raw_active_pages + b - 1) // b) * b)
    if page_stride <= _DPM_MAX_SMEM_PAGES:
        return page_stride
    return min(page_stride, ((raw_active_pages + 4095) // 4096) * 4096)


def _compute_step_dpm_active_pages(meta: Any, page_stride: int) -> int:
    ukv = meta.unified_kv
    num_decodes = ukv.num_decodes
    active_words = 0
    if ukv.seq_lens_cpu and num_decodes > 0:
        max_seq = max(ukv.seq_lens_cpu[:num_decodes])
        max_pages = min(meta.block_table.shape[1], (max_seq + 15) // 16 + 2)
        cand_words = max(1, (max_pages + 31) // 32)
        if cand_words < page_stride // 32:
            active_words = cand_words
    raw_active_pages = active_words * 32 if active_words > 0 else page_stride
    return _bucket_dpm_active_pages(raw_active_pages, page_stride)


class FullStepGraphEntry:
    """One captured monolithic full-step CUDA graph and its batch updater."""

    def __init__(
        self,
        *,
        graph: torch.cuda.CUDAGraph,
        updater: Any,
        output: Any,
        layers: tuple[FullStepLayerRecord, ...],
        first_layer_name: str,
        num_requests: int,
        num_tokens: int,
        rows_per_req: int,
        dpm_active_pages: int,
        topk_width: int,
        device: torch.device,
    ) -> None:
        self.graph = graph
        self.graph_exec = int(graph.raw_cuda_graph_exec())
        self.updater = updater
        self.output = output
        self.layers = layers
        self.first_layer_name = first_layer_name
        self.num_requests = num_requests
        self.num_tokens = num_tokens
        self.rows_per_req = rows_per_req
        self.dpm_active_pages = dpm_active_pages
        self.topk_width = topk_width
        self.device = device
        self.primary_provider = layers[0].provider
        self.primary_session = layers[0].session
        self.arena = layers[0].arena
        self.multi_sessions = (
            tuple(self.primary_session.multi_sessions)
            if getattr(self.primary_session, "is_multi_producer", False)
            else ()
        )
        self.num_producers = len(self.multi_sessions)
        n = len(layers)
        # Pre-allocated scratch lists reused every step.
        self._fetch_seqs = [0] * n
        self._slot_bases = [0] * n
        self._max_miss = [rec.max_miss_pages for rec in layers]
        self._page_caps = [rec.page_ids_capacity for rec in layers]
        self._masks_ptrs = [0] * n
        self._whole_ptrs = [0] * n
        self._mask_caps = [0] * n
        self._rows_ptrs = [0] * n
        self._rows_caps = [0] * n
        self._multi_seqs_flat = [0] * (n * self.num_producers)

    def prepare_replay(self, forward_context: Any) -> tuple[bool, str]:
        from vllm.v1.unified_kv.config import get_unified_kv_config
        from vllm.v1.unified_kv.patch_worker import flush_patches
        from vllm.v1.unified_kv.sparse_mla_split import (
            _staging_claim,
            _step_row_bound,
        )

        attn_metadata = forward_context.attn_metadata
        if not isinstance(attn_metadata, dict):
            return False, "prepare_no_meta"
        meta0 = attn_metadata.get(self.first_layer_name)
        if meta0 is None or getattr(meta0, "unified_kv", None) is None:
            return False, "prepare_no_meta"
        ukv0 = meta0.unified_kv
        if (
            ukv0.num_decodes != self.num_requests
            or ukv0.num_decode_tokens != self.num_tokens
        ):
            return False, "prepare_shape_mismatch"

        flush_patches()
        config = get_unified_kv_config()
        hot_wb_active = bool(
            config.nvls_hot_wb
            and config.conserve_pool
            and config.hot_max_swaps > 0
            and getattr(self.primary_session, "nvls_hot_wb_ready", False)
        )
        if config.conserve_pool and not hot_wb_active:
            for rec in self.layers:
                rec.provider.drain_pending_remaps(wait=True, layer_name=rec.layer_name)

        provider = self.primary_provider
        arena = self.arena
        # Refuse if any staging partition is still held by an active owner.
        if any(o is not None for o in arena._active_owners):
            return False, "prepare_active_owners"

        req_id_per_token = meta0.req_id_per_token[: self.num_tokens]
        identity = provider._resolve_token_identity(
            req_ids=req_id_per_token,
            n_tokens=self.num_tokens,
            request_ids=ukv0.request_ids,
            request_generations=ukv0.request_generations,
            token_request_ids=ukv0.token_request_ids,
            token_request_generations=ukv0.token_request_generations,
        )
        if (
            not provider._rows_are_uniform_ordinals(identity, self.rows_per_req)
            or len(identity.ordinal_to_request) != self.num_requests
        ):
            return False, "prepare_non_uniform_ordinals"

        step_page_bound, staging_units = _staging_claim(
            arena, ukv0, self.topk_width, meta0.block_size
        )
        if staging_units != 1:
            return False, "prepare_staging_units"
        step_row_bound = _step_row_bound(
            arena,
            ukv0,
            self.topk_width,
            meta0.block_size,
            config.hot_max_swaps if hot_wb_active else 0,
        )
        preamble = provider._peer_fetch_preamble(
            identity=identity,
            topk_shape=(self.num_tokens, self.topk_width),
            step_page_bound=step_page_bound,
            staging_units=staging_units,
            step_row_bound=step_row_bound,
        )
        if preamble is None:
            return False, "prepare_preamble_none"
        num_requests, _, prefill_request_ids = preamble
        if num_requests != self.num_requests:
            return False, "prepare_req_count_mismatch"

        # Refresh step-invariant device buffers in-place (memoized per identity).
        provider._peer_fetch_token_to_request(identity, self.device)
        provider._peer_fetch_stage_prefill_ids(
            self.device, prefill_request_ids, identity
        )
        if hot_wb_active:
            ws = self.primary_session.get_hot_wb_workspace(
                max_pages=int(meta0.block_table.shape[1]),
            )
            prompt_pages_list = [
                int(p)
                for p in (getattr(ukv0, "prompt_logical_pages", None) or ())
            ] or None
            ws.prepare_step(
                prefill_request_ids=[int(x) for x in prefill_request_ids.tolist()],
                request_generations=getattr(ukv0, "request_generations", None),
                prompt_logical_pages=prompt_pages_list,
                fallback_pages=int(meta0.block_table.shape[1]),
                advance_step=True,
            )
        if self.num_producers > 0:
            slot_lookup = provider._peer_fetch_producer_slots
            raw_slots = (
                slot_lookup(identity.ordinal_to_request)
                if slot_lookup is not None
                else None
            )
            if raw_slots is None:
                return False, "prepare_producer_slots_none"
            provider._peer_fetch_stage_producer_slots(self.device, raw_slots, identity)

        # If any previous fallback step left pending fence events, order behind
        # them on the current stream before replaying the monolithic graph.
        arena.drain_fences_on_stream(torch.cuda.current_stream(self.device))

        # Advance arena partition ring & reserve fetch sequences for all layers.
        partitions = arena.partitions
        next_part = arena._next_partition
        fetch_seqs = self._fetch_seqs
        slot_bases = self._slot_bases
        masks_ptrs = self._masks_ptrs
        whole_ptrs = self._whole_ptrs
        mask_caps = self._mask_caps
        rows_ptrs = self._rows_ptrs
        rows_caps = self._rows_caps
        multi_flat = self._multi_seqs_flat
        n_prod = self.num_producers

        for i, rec in enumerate(self.layers):
            part = next_part
            next_part = (part + 1) % partitions if partitions > 1 else 0
            (
                slot_base,
                m_ptr,
                w_ptr,
                m_cap,
                r_ptr,
                r_cap,
            ) = rec.partition_table[part]
            slot_bases[i] = slot_base
            masks_ptrs[i] = m_ptr
            whole_ptrs[i] = w_ptr
            mask_caps[i] = m_cap
            rows_ptrs[i] = r_ptr
            rows_caps[i] = r_cap
            if n_prod > 0:
                base = i * n_prod
                ms = rec.session.multi_sessions
                for p in range(n_prod):
                    multi_flat[base + p] = ms[p].reserve_fetch_seq()
                fetch_seqs[i] = multi_flat[base]
            else:
                fetch_seqs[i] = rec.session.reserve_fetch_seq()

        arena._next_partition = next_part
        arena.current_partition = (next_part - 1) % partitions if partitions > 1 else 0

        self.updater.update(
            self.graph_exec,
            fetch_seqs,
            slot_bases,
            self._max_miss,
            self._page_caps,
            masks_ptrs,
            whole_ptrs,
            mask_caps,
            rows_ptrs,
            rows_caps,
            multi_flat,
            n_prod,
        )
        return True, ""


class FullStepUKVGraphManager:
    """Manages lazy full-step UKV CUDA graph warmup, capture, and replay."""

    def __init__(self) -> None:
        self._entries: OrderedDict[tuple, Any] = OrderedDict()
        self._capture_streams: dict[int, torch.cuda.Stream] = {}
        self._pool: Any = None
        self._retired: list[torch.cuda.CUDAGraph] = []
        self._stats_hits: int = 0
        self._stats_misses: Counter[str] = Counter()
        self._stats_miss_shapes: Counter[tuple[int, int]] = Counter()
        self._stats_last_log: float = time.monotonic()
        self._last_topk_width: int = 0
        self._miss_stats_prev: list[int] | None = None

    def _maybe_log_miss_stats(self) -> None:
        if os.environ.get("UNIFIED_KV_LOG_MISS_STATS", "0") != "1":
            return
        if torch.cuda.is_current_stream_capturing():
            return
        from vllm.v1.unified_kv.token_buffer import get_token_buffer

        tb = get_token_buffer()
        if tb is None or tb._tables is None:
            return
        topk = self._last_topk_width or 2048
        cur = [int(x) for x in tb._tables.stats.sum(0).cpu().tolist()]
        prev = self._miss_stats_prev or [0] * len(cur)
        self._miss_stats_prev = cur
        delta = [c - p for c, p in zip(cur, prev)]

        def _fmt(arr: list[int]) -> str:
            remote, hits, ins, evict, _inv, drop, rows = (
                arr[0],
                arr[1],
                arr[2],
                arr[3],
                arr[4],
                arr[5],
                arr[6],
            )
            slots = rows * topk
            fmiss = max(0, remote - hits)
            wm = (100.0 * remote / slots) if slots > 0 else 0.0
            tbh = (100.0 * hits / remote) if remote > 0 else 0.0
            tbm = (100.0 * fmiss / remote) if remote > 0 else 0.0
            e2e = (100.0 * fmiss / slots) if slots > 0 else 0.0
            return (
                f"rows={rows} slots={slots} remote={remote} tb_hits={hits} "
                f"final_miss={fmiss} warm_miss={wm:.2f}% tb_hit={tbh:.2f}% "
                f"tb_miss={tbm:.2f}% e2e_miss={e2e:.2f}% "
                f"ins={ins} evict={evict} drop={drop}"
            )

        if cur[6] > 0:
            logger.info(
                "ukv-miss-stats: topk=%d win(%s) cum(%s)",
                topk,
                _fmt(delta),
                _fmt(cur),
            )

    def _record_stat(
        self,
        hit: bool,
        reason: str = "",
        shape: tuple[int, int] | None = None,
    ) -> None:
        if hit:
            self._stats_hits += 1
        else:
            self._stats_misses[reason] += 1
            if shape is not None:
                self._stats_miss_shapes[shape] += 1
        now = time.monotonic()
        if now - self._stats_last_log >= 10.0:
            total_misses = sum(self._stats_misses.values())
            total = self._stats_hits + total_misses
            if total > 0:
                hit_pct = 100.0 * self._stats_hits / total
                reasons = dict(self._stats_misses.most_common(8))
                shapes = dict(self._stats_miss_shapes.most_common(6))
                logger.info(
                    "ukv-fsg-stats: hits=%d misses=%d hit_rate=%.1f%% "
                    "entries=%d reasons=%s top_miss_shapes=%s",
                    self._stats_hits,
                    total_misses,
                    hit_pct,
                    len(self._entries),
                    reasons,
                    shapes,
                )
            self._maybe_log_miss_stats()
            self._stats_hits = 0
            self._stats_misses.clear()
            self._stats_miss_shapes.clear()
            self._stats_last_log = now

    def clear(self) -> None:
        for entry in self._entries.values():
            if isinstance(entry, FullStepGraphEntry):
                self._retired.append(entry.graph)
        self._entries.clear()

    def _probe_step(
        self,
        forward_context: Any,
        batch_descriptor: Any,
        input_addresses: tuple[int, ...],
    ) -> tuple[dict[str, Any] | None, str, tuple[int, int] | None]:
        if not is_full_step_graph_enabled():
            return None, "disabled", None
        attn_metadata = forward_context.attn_metadata
        if not isinstance(attn_metadata, dict) or not attn_metadata:
            return None, "no_meta", None

        from vllm.v1.unified_kv.config import get_unified_kv_config
        from vllm.v1.unified_kv.fused_publish import (
            DETECT_PUBLISH_MAP,
            FUSED_PUBLISH_CHECK_EVERY,
            GRAPH_FRONT,
            page_stride_for,
        )
        from vllm.v1.unified_kv.sparse_mla_split import (
            _MISS_RECORDER,
            _SINGLE_PASS,
            _SINGLE_PASS_CHECK_EVERY,
            _SPLIT_STATS_EVERY,
            _single_pass_available,
        )
        from vllm.v1.unified_kv.staging import WorkerStagingWorkspace
        from vllm.v1.unified_kv.staging_registry import (
            get_staging_provider,
            has_staging_provider,
        )
        from vllm.v1.unified_kv.token_buffer import get_token_buffer

        if (
            not DETECT_PUBLISH_MAP
            or not GRAPH_FRONT
            or not _SINGLE_PASS
            or _SPLIT_STATS_EVERY > 0
            or FUSED_PUBLISH_CHECK_EVERY > 0
            or _SINGLE_PASS_CHECK_EVERY > 0
            or _MISS_RECORDER is not None
            or not _single_pass_available()
        ):
            return None, "env_gated", None

        config = get_unified_kv_config()
        if not config.split_attention_enabled or not config.peer_fetch_enabled:
            return None, "config_disabled", None

        csa_layers: list[tuple[str, Any, Any]] = []
        first_meta = None
        first_provider = None
        for layer_name, meta in attn_metadata.items():
            ukv = getattr(meta, "unified_kv", None)
            if ukv is None:
                continue
            if not has_staging_provider(layer_name):
                return None, "no_provider", None
            provider = get_staging_provider(layer_name)
            session = getattr(provider, "_peer_fetch", None)
            if (
                session is None
                or not getattr(session, "ready", False)
                or not getattr(session, "token_rows", False)
                or not getattr(session, "row_masks", False)
                or not getattr(session, "supports_fused_publish", False)
                or not hasattr(session._ext, "DpmBatchUpdater")
            ):
                return None, "session_not_ready", None
            # Single-producer conserve_pool runs admission/writeback per layer;
            # multi-producer (DP>1) skips plan_pipeline just like
            # sparse_mla_split._begin() (lines 1378-1384).
            if (
                config.worker_page_placement
                and config.worker_placement_fast_path
                and config.conserve_pool
                and not getattr(session, "is_multi_producer", False)
                and not (
                    config.nvls_hot_wb
                    and getattr(session, "nvls_hot_wb_ready", False)
                )
            ):
                return None, "single_prod_conserve", None
            shape = (int(ukv.num_decodes), int(ukv.num_decode_tokens))
            if getattr(meta, "num_actual_tokens", -1) != ukv.num_decode_tokens:
                return None, "mixed_prefill", shape
            if getattr(meta, "block_size", 0) != 16:
                return None, "block_size_ne_16", shape
            rows_per_req = (
                ukv.num_decode_tokens // ukv.num_decodes
                if ukv.num_decodes > 0
                and ukv.num_decode_tokens % ukv.num_decodes == 0
                else 0
            )
            if rows_per_req not in (1, 2, 3):
                return None, "non_uniform_rows_per_req", shape
            arena = getattr(provider, "arena", None)
            if not isinstance(arena, WorkerStagingWorkspace):
                return None, "no_arena", shape
            if first_meta is None:
                first_meta = meta
                first_provider = provider
            csa_layers.append((layer_name, meta, provider))

        if not csa_layers or first_meta is None or first_provider is None:
            return None, "no_csa_layers", None

        session0 = getattr(first_provider, "_peer_fetch", None)
        if session0 is None:
            return None, "session_not_ready", None
        wait_words = session0.completion_wait_words()
        if wait_words is None:
            return None, "no_wait_words", None

        ukv0 = first_meta.unified_kv
        num_decodes = ukv0.num_decodes
        num_tokens = ukv0.num_decode_tokens
        shape0 = (int(num_decodes), int(num_tokens))
        rows_per_req = num_tokens // num_decodes
        page_stride = page_stride_for(first_meta.block_table.shape[1])
        if page_stride is None:
            return None, "page_stride_none", shape0
        dpm_active_pages = _compute_step_dpm_active_pages(first_meta, page_stride)

        token_buffer = get_token_buffer()
        has_tokbuf = token_buffer is not None and token_buffer.active(num_decodes)
        tb_slots = (
            token_buffer.slots if (has_tokbuf and token_buffer is not None) else 0
        )
        tb_fill_mode = (
            token_buffer.fill_mode
            if (has_tokbuf and token_buffer is not None)
            else "none"
        )
        if tb_fill_mode == "merged":
            return None, "tokbuf_merged", shape0

        can_dpm = (
            session0._ext.can_detect_publish_map(
                num_decodes, dpm_active_pages, has_tokbuf, tb_slots, rows_per_req
            )
            if rows_per_req > 1
            else session0._ext.can_detect_publish_map(
                num_decodes, dpm_active_pages, has_tokbuf, tb_slots
            )
        )
        if not can_dpm:
            return None, "bs_out_of_range", shape0

        if getattr(session0, "is_multi_producer", False):
            topo_key = tuple(
                (int(s.control_ptr), int(s.request_ptr))
                for s in session0.multi_sessions
            )
        else:
            topo_key = ((int(session0.control_ptr), int(session0.request_ptr)),)

        # Bind static step metadata tensor pointers so address changes miss.
        meta_ptrs = (
            int(first_meta.block_table.data_ptr()),
            int(first_meta.req_id_per_token.data_ptr()),
            int(ukv0.token_to_req.data_ptr()),
            int(ukv0.is_valid.data_ptr()),
            int(ukv0.seq_lens.data_ptr()),
        )
        key = (
            batch_descriptor,
            num_decodes,
            rows_per_req,
            len(csa_layers),
            dpm_active_pages,
            topo_key,
            has_tokbuf,
            tb_fill_mode,
            input_addresses,
            meta_ptrs,
        )
        return (
            {
                "key": key,
                "csa_layers": csa_layers,
                "first_layer_name": csa_layers[0][0],
                "first_meta": first_meta,
                "first_provider": first_provider,
                "first_session": session0,
                "num_decodes": num_decodes,
                "num_tokens": num_tokens,
                "rows_per_req": rows_per_req,
                "dpm_active_pages": dpm_active_pages,
                "has_tokbuf": has_tokbuf,
                "token_buffer": token_buffer,
            },
            "",
            shape0,
        )

    def try_run(
        self,
        runnable: Callable[..., Any],
        forward_context: Any,
        batch_descriptor: Any,
        input_addresses: tuple[int, ...],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[bool, Any]:
        probe, miss_reason, shape = self._probe_step(
            forward_context, batch_descriptor, input_addresses
        )
        if probe is None:
            self._record_stat(False, miss_reason, shape)
            return False, None

        key = probe["key"]
        entry = self._entries.get(key)
        if entry is _FAILED:
            self._record_stat(False, "entry_failed", shape)
            return False, None

        if entry is None:
            # Sighting #1: run one warmup step on the normal segmented path so
            # all persistent workspaces, FlashMLA sched_meta, tokbuf events,
            # and Triton/GEMM kernels are initialized before full-step capture.
            self._entries[key] = _WARMING
            if len(self._entries) > _MAX_FULL_STEP_GRAPHS:
                _, evicted = self._entries.popitem(last=False)
                if isinstance(evicted, FullStepGraphEntry):
                    self._retired.append(evicted.graph)
            self._record_stat(False, "warming", shape)
            return False, None

        if entry is _WARMING:
            captured = self._capture_and_replay(runnable, probe, args, kwargs)
            if captured is None:
                self._entries[key] = _FAILED
                self._record_stat(False, "capture_failed", shape)
                return False, None
            self._entries[key] = captured
            self._last_topk_width = captured.topk_width
            self._record_stat(True)
            return True, captured.output

        assert isinstance(entry, FullStepGraphEntry)
        self._entries.move_to_end(key)
        self._last_topk_width = entry.topk_width
        ok, prep_reason = entry.prepare_replay(forward_context)
        if not ok:
            self._record_stat(False, prep_reason, shape)
            return False, None

        get_offloader().sync_prev_onload()
        entry.graph.replay()
        self._post_replay_fault_check(entry.primary_session)
        self._record_stat(True)
        return True, entry.output

    @staticmethod
    def _post_replay_fault_check(session: Any) -> None:
        from vllm.v1.unified_kv.staging_provider import _fault_check_debug_enabled

        if _fault_check_debug_enabled():
            session.arm_snapshot()
            session.raise_on_fault()

    def _capture_and_replay(
        self,
        runnable: Callable[..., Any],
        probe: dict[str, Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> FullStepGraphEntry | None:
        from vllm.v1.unified_kv.detect_kernel import detect_kernel_module
        from vllm.v1.unified_kv.patch_worker import flush_patches
        from vllm.v1.unified_kv.staging_provider import _fault_check_debug_enabled
        from vllm.v1.unified_kv.worker_placement import (
            drain_pending_writeback_submit,
        )

        first_meta = probe["first_meta"]
        first_provider = probe["first_provider"]
        first_session = probe["first_session"]
        ukv0 = first_meta.unified_kv
        num_decodes = probe["num_decodes"]
        num_tokens = probe["num_tokens"]
        rows_per_req = probe["rows_per_req"]
        device = first_meta.block_table.device
        dev_idx = device.index or 0
        arena = first_provider.arena
        token_buffer = probe["token_buffer"]
        has_tokbuf = probe["has_tokbuf"]
        csa_layers = probe["csa_layers"]

        # Pre-capture preparation on current stream (NEVER captured inside graph).
        drain_pending_writeback_submit()
        flush_patches()
        get_offloader().sync_prev_onload()
        if token_buffer is not None:
            token_buffer.drain_fill()
            if has_tokbuf and token_buffer.fill_mode == "stream":
                # Ensure side stream + fork/done events are created before capture.
                detect_ext = detect_kernel_module()
                if detect_ext is not None:
                    token_buffer.fork_handles(0, detect_ext)

        if any(o is not None for o in arena._active_owners):
            logger.warning(
                "Full-step UKV graph skipped: staging arena has active owners."
            )
            return None

        # Pre-stage step-invariant H2D buffers (token_to_request, prefill ids,
        # producer slots) on current stream BEFORE capture so zero H2D copies
        # get recorded inside the CUDA graph.
        req_id_per_token = first_meta.req_id_per_token[:num_tokens]
        identity = first_provider._resolve_token_identity(
            req_ids=req_id_per_token,
            n_tokens=num_tokens,
            request_ids=ukv0.request_ids,
            request_generations=ukv0.request_generations,
            token_request_ids=ukv0.token_request_ids,
            token_request_generations=ukv0.token_request_generations,
        )
        if (
            not first_provider._rows_are_uniform_ordinals(identity, rows_per_req)
            or len(identity.ordinal_to_request) != num_decodes
        ):
            return None
        topk_width = 2048
        from vllm.v1.unified_kv.sparse_mla_split import (
            _staging_claim,
            _step_row_bound,
        )

        # Infer exact topk width from arena geometry if available, else 2048.
        step_page_bound, staging_units = _staging_claim(
            arena, ukv0, topk_width, first_meta.block_size
        )
        if staging_units != 1:
            return None
        from vllm.v1.unified_kv.config import get_unified_kv_config

        config = get_unified_kv_config()
        hot_wb_active = bool(
            config.nvls_hot_wb
            and config.conserve_pool
            and config.hot_max_swaps > 0
            and getattr(first_session, "nvls_hot_wb_ready", False)
        )
        step_row_bound = _step_row_bound(
            arena,
            ukv0,
            topk_width,
            first_meta.block_size,
            config.hot_max_swaps if hot_wb_active else 0,
        )
        preamble = first_provider._peer_fetch_preamble(
            identity=identity,
            topk_shape=(num_tokens, topk_width),
            step_page_bound=step_page_bound,
            staging_units=staging_units,
            step_row_bound=step_row_bound,
        )
        if preamble is None:
            return None
        _, _, prefill_request_ids = preamble
        first_provider._peer_fetch_token_to_request(identity, device)
        first_provider._peer_fetch_stage_prefill_ids(
            device, prefill_request_ids, identity
        )
        if hot_wb_active:
            ws = first_session.get_hot_wb_workspace(
                max_pages=int(first_meta.block_table.shape[1]),
            )
            prompt_pages_list = [
                int(p)
                for p in (getattr(ukv0, "prompt_logical_pages", None) or ())
            ] or None
            ws.prepare_step(
                prefill_request_ids=[int(x) for x in prefill_request_ids.tolist()],
                request_generations=getattr(ukv0, "request_generations", None),
                prompt_logical_pages=prompt_pages_list,
                fallback_pages=int(first_meta.block_table.shape[1]),
                advance_step=True,
            )
        if getattr(first_session, "is_multi_producer", False):
            slot_lookup = first_provider._peer_fetch_producer_slots
            raw_slots = (
                slot_lookup(identity.ordinal_to_request)
                if slot_lookup is not None
                else None
            )
            if raw_slots is None:
                return None
            first_provider._peer_fetch_stage_producer_slots(device, raw_slots, identity)

        current = torch.cuda.current_stream(dev_idx)
        arena.drain_fences_on_stream(current)

        cap_stream = self._capture_streams.get(dev_idx)
        if cap_stream is None:
            cap_stream = self._capture_streams[dev_idx] = torch.cuda.Stream(
                device=dev_idx
            )
        cap_stream.wait_stream(current)

        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        ctx = FullStepCaptureContext(
            key=probe["key"],
            expected_layers=len(csa_layers),
            dpm_active_pages=probe["dpm_active_pages"],
        )
        saved_next_partition = arena._next_partition
        saved_current_partition = arena.current_partition
        begun = False
        output = None
        try:
            _tls.capture_ctx = ctx
            with torch.cuda.stream(cap_stream):
                graph.capture_begin(pool=self._pool, capture_error_mode="thread_local")
                begun = True
                try:
                    output = runnable(*args, **kwargs)
                    ctx.flush_remaining_kv_updates()
                    ctx.flush_pending_hot_wb()
                    if token_buffer is not None:
                        token_buffer.flush_deferred_fork_fill()
                        token_buffer.join_fill()
                    if _fault_check_debug_enabled():
                        first_session.snapshot_control_in_stream()
                    get_offloader().join_after_forward()
                    output = weak_ref_tensors(output)
                finally:
                    if begun:
                        graph.capture_end()
        except Exception:
            logger.warning(
                "Full-step UKV CUDA graph capture failed; falling back to "
                "segmented BreakableCUDAGraph.",
                exc_info=True,
            )
            arena._next_partition = saved_next_partition
            arena.current_partition = saved_current_partition
            for p in range(arena.partitions):
                arena._active_owners[p] = None
            if token_buffer is not None:
                token_buffer.discard_deferred_fork_fill()
                token_buffer._pending_fill = None
            return None
        finally:
            _tls.capture_ctx = None

        if ctx.invalid_reason is not None or len(ctx.layers) != len(csa_layers):
            logger.warning(
                "Full-step UKV CUDA graph capture incomplete "
                "(layers=%d/%d, reason=%s); falling back to segmented path.",
                len(ctx.layers),
                len(csa_layers),
                ctx.invalid_reason,
            )
            arena._next_partition = saved_next_partition
            arena.current_partition = saved_current_partition
            return None

        try:
            graph.instantiate()
            expected_layer_indices = [rec.layer_index for rec in ctx.layers]
            updater = first_session._ext.DpmBatchUpdater(
                graph.raw_cuda_graph(), expected_layer_indices
            )
        except Exception:
            logger.warning(
                "Full-step UKV CUDA graph instantiate/DpmBatchUpdater failed; "
                "falling back to segmented path.",
                exc_info=True,
            )
            arena._next_partition = saved_next_partition
            arena.current_partition = saved_current_partition
            return None

        entry = FullStepGraphEntry(
            graph=graph,
            updater=updater,
            output=weak_ref_tensors(output),
            layers=tuple(ctx.layers),
            first_layer_name=probe["first_layer_name"],
            num_requests=num_decodes,
            num_tokens=num_tokens,
            rows_per_req=rows_per_req,
            dpm_active_pages=probe["dpm_active_pages"],
            topk_width=topk_width,
            device=device,
        )

        # Execute the captured step right now on the current stream (capture
        # recorded the kernels without running them, using this step's reserved
        # fetch_seq values!).
        current.wait_stream(cap_stream)
        entry.graph.replay()
        self._post_replay_fault_check(entry.primary_session)
        logger.info(
            "Captured monolithic full-step UKV CUDA graph: layers=%d, "
            "bs=%d, next_n=%d, active_pages=%d, tokbuf=%s (%s)",
            len(ctx.layers),
            num_decodes,
            rows_per_req,
            probe["dpm_active_pages"],
            has_tokbuf,
            token_buffer.fill_mode if has_tokbuf else "none",
        )
        return entry
