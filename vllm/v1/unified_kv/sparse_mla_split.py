# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unified KV split decode for token-level sparse MLA (DeepSeek V3.2 / GLM-5).

The indexer selects ``index_topk`` raw tokens per query from one main MLA
cache stored in 64-token pages. Under partial residency some selected pages
are remote: the decode attends the resident pages directly, fetches the
missing ones into the staging arena, attends those in a second pass, and
merges both passes by log-sum-exp. There is no sliding window and no
attention sink, so the remote pass sees only staged pages and the merge is
the whole epilogue.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.compilation.layout_graph import LayoutGraphCache
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache, get_mla_metadata
from vllm.v1.unified_kv.config import get_unified_kv_config
from vllm.v1.unified_kv.detect_kernel import detect_kernel_module
from vllm.v1.unified_kv.miss_detection import MissDetectionResult
from vllm.v1.unified_kv.peer_fetch import (
    UKV_FAULT_HOST_INELIGIBLE,
    UKV_PEER_FETCH_FAULT_CTX_KEY,
    PeerFetchFault,
    PeerFetchUnavailable,
)
from vllm.v1.unified_kv.split_attention import (
    assert_disjoint_cover,
    fused_merge_and_sink,
)

if TYPE_CHECKING:
    from vllm.v1.unified_kv.staging_registry import StagingProviderProtocol

logger = init_logger(__name__)

# Debug-only: every N-th split decode of the first layer logs how many selected
# tokens were attended locally vs. from fetched staging pages. Synchronizes the
# stream; never enable for benchmarking.
_SPLIT_STATS_EVERY = int(os.environ.get("UNIFIED_KV_SPLIT_STATS_EVERY", "0"))
# Replay each layer's local attention + in-stream fetch wait + remote attention
# + merge as one CUDA graph per input layout; "0" keeps the segment eager.
_SEGMENT_GRAPH = os.environ.get("UNIFIED_KV_MLA_SEGMENT_GRAPH", "1") == "1"

# FlashMLA's tile schedule depends only on the shapes here (no cache_seqlens or
# topk_length), so every layer and both split passes share one per shape.
_SCHED_METAS: dict[tuple, Any] = {}


def _shared_sched_meta(num_tokens: int, num_heads: int, topk: int, device) -> Any:
    key = (num_tokens, num_heads, topk, device)
    meta = _SCHED_METAS.get(key)
    if meta is None:
        meta = get_mla_metadata()[0]
        _SCHED_METAS[key] = meta
    return meta


@dataclass
class SparseMLAUnifiedKVMetadata:
    """Per-step decode identity and admission handles for one partial layer."""

    num_decodes: int
    num_decode_tokens: int
    token_to_req: torch.Tensor
    is_valid: torch.Tensor
    request_ids: tuple[str | None, ...]
    request_generations: tuple[int, ...]
    prompt_lens: tuple[int, ...]
    seq_lens_cpu: tuple[int, ...]
    token_request_ids: tuple[str | None, ...]
    token_request_generations: tuple[int, ...]
    worker_lru: Any
    group_idx: int
    row_index_map: Any
    mirror_requests: Any
    block_table_cpu: Any
    block_table_gpu: Any
    block_table_row_lens: Any


@dataclass(frozen=True)
class _StepRequestIdentity:
    request_ids: tuple[str | None, ...]
    request_generations: tuple[int, ...]
    prompt_lens: tuple[int, ...]
    seq_lens_cpu: tuple[int, ...]
    token_request_ids: tuple[str | None, ...]
    token_request_generations: tuple[int, ...]


# One entry: every partial KV cache group of a step builds from the same
# per-step tuples (the runner shallow-copies one CommonAttentionMetadata per
# group and creates the tuples afresh each step). Sharing one result keeps the
# staging provider's identity-keyed step memos hitting across layers.
_step_identity_memo: tuple[tuple, _StepRequestIdentity] | None = None


def _step_request_identity(
    cm, num_decodes: int, num_decode_tokens: int
) -> _StepRequestIdentity | None:
    global _step_identity_memo
    sources = (
        cm.unified_kv_request_ids,
        cm.unified_kv_request_generations,
        cm.unified_kv_prompt_lens,
        cm.query_start_loc_cpu,
    )
    memo = _step_identity_memo
    if (
        memo is not None
        and all(a is b for a, b in zip(memo[0][:4], sources))
        and memo[0][4:] == (num_decodes, num_decode_tokens)
    ):
        return memo[1]
    num_reqs = cm.num_reqs
    request_ids = tuple(cm.unified_kv_request_ids)
    if len(request_ids) != num_reqs:
        return None
    request_generations = tuple(cm.unified_kv_request_generations or (0,) * num_reqs)
    prompt_lens = tuple(cm.unified_kv_prompt_lens or (0,) * num_reqs)
    query_lens = np.diff(np.asarray(cm.query_start_loc_cpu, dtype=np.int64))
    token_request_ids: list[str | None] = []
    token_request_generations: list[int] = []
    for req_idx, query_len in enumerate(query_lens.tolist()):
        token_request_ids.extend([request_ids[req_idx]] * query_len)
        token_request_generations.extend([request_generations[req_idx]] * query_len)
    identity = _StepRequestIdentity(
        request_ids=request_ids[:num_decodes],
        request_generations=request_generations[:num_decodes],
        prompt_lens=prompt_lens[:num_decodes],
        seq_lens_cpu=tuple(int(v) for v in cm.seq_lens_cpu[:num_decodes].tolist()),
        token_request_ids=tuple(token_request_ids[:num_decode_tokens]),
        token_request_generations=tuple(token_request_generations[:num_decode_tokens]),
    )
    _step_identity_memo = (sources + (num_decodes, num_decode_tokens), identity)
    return identity


def build_sparse_mla_unified_kv_metadata(
    cm,
    *,
    num_decodes: int,
    num_decode_tokens: int,
    req_id_per_token: torch.Tensor,
    is_valid_buffer: torch.Tensor,
) -> SparseMLAUnifiedKVMetadata | None:
    """Collect the split-decode inputs from the common attention metadata."""
    if num_decode_tokens == 0 or cm.unified_kv_request_ids is None:
        return None
    identity = _step_request_identity(cm, num_decodes, num_decode_tokens)
    if identity is None:
        return None
    is_valid = is_valid_buffer[:num_decode_tokens]
    torch.ge(cm.slot_mapping[:num_decode_tokens], 0, out=is_valid)
    return SparseMLAUnifiedKVMetadata(
        num_decodes=num_decodes,
        num_decode_tokens=num_decode_tokens,
        token_to_req=req_id_per_token[:num_decode_tokens],
        is_valid=is_valid,
        request_ids=identity.request_ids,
        request_generations=identity.request_generations,
        prompt_lens=identity.prompt_lens,
        seq_lens_cpu=identity.seq_lens_cpu,
        token_request_ids=identity.token_request_ids,
        token_request_generations=identity.token_request_generations,
        worker_lru=cm.unified_kv_worker_lru,
        group_idx=cm.unified_kv_group_idx,
        row_index_map=cm.unified_kv_row_index_map,
        mirror_requests=cm.unified_kv_mirror_requests,
        block_table_cpu=cm.unified_kv_block_table_cpu,
        block_table_gpu=cm.unified_kv_block_table_gpu,
        block_table_row_lens=cm.unified_kv_block_table_row_lens,
    )


def detect_split_misses(
    workspaces: dict,
    topk_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    is_valid: torch.Tensor,
    page_block: int,
) -> tuple[MissDetectionResult, torch.Tensor, torch.Tensor]:
    """Classify each selected token as local or remote and resolve the locals.

    Returns the miss classification plus the left-compacted global slots
    (``block * page_block + offset``) of the local entries and their counts.
    ``workspaces`` caches the output buffers per shape across steps.
    """
    num_tokens, width = topk_indices.shape
    detect_ext = detect_kernel_module()
    if detect_ext is not None:
        key = (num_tokens, width, topk_indices.device.index)
        bufs = workspaces.get(key)
        if bufs is None:
            i32 = dict(dtype=torch.int32, device=topk_indices.device)
            bufs = (
                torch.empty((num_tokens, width), **i32),
                torch.empty((num_tokens, width), **i32),
                torch.empty((num_tokens, width), **i32),
                torch.empty(
                    (num_tokens, width),
                    dtype=torch.uint8,
                    device=topk_indices.device,
                ),
                torch.empty((num_tokens, width), **i32),
                torch.empty(num_tokens, **i32),
            )
            workspaces[key] = bufs
        page_ids, local_pages, remote_pages, is_remote, glo, lens = bufs
        detect_ext.detect_compact_global(
            topk_indices,
            block_table,
            token_to_req,
            is_valid,
            page_ids,
            local_pages,
            remote_pages,
            is_remote,
            glo,
            lens,
            page_block,
        )
        is_remote = is_remote.view(torch.bool)
    else:
        from vllm.v1.unified_kv.miss_detection import detect_remote_pages
        from vllm.v1.unified_kv.split_attention import (
            mask_compact_and_resolve_global,
        )
        from vllm.v1.unified_kv.split_triton_kernels import (
            run_detect_compact_global,
        )

        def _chained():
            miss = detect_remote_pages(
                topk_indices,
                block_table[token_to_req.long()],
                storage_block_size=page_block,
            )
            glo, lens = mask_compact_and_resolve_global(
                topk_indices,
                miss.is_remote,
                token_to_req,
                block_table,
                page_block,
                is_valid,
            )
            return (
                miss.page_ids,
                miss.local_pages,
                miss.remote_pages,
                miss.is_remote,
                glo,
                lens,
            )

        (
            page_ids,
            local_pages,
            remote_pages,
            is_remote,
            glo,
            lens,
        ) = run_detect_compact_global(
            topk_indices, block_table, token_to_req, is_valid, page_block, _chained
        )
    miss = MissDetectionResult(
        local_pages=local_pages,
        remote_pages=remote_pages,
        page_ids=page_ids,
        is_remote=is_remote,
    )
    assert_disjoint_cover(miss.page_ids, miss.local_pages, miss.remote_pages)
    return miss, glo, lens


class SparseMLAUnifiedKVDecoder:
    """Split decode of one partial-residency sparse MLA layer."""

    def __init__(self, layer_name: str, softmax_scale: float, padded_heads: int):
        self.layer_name = layer_name
        self.softmax_scale = softmax_scale
        self.padded_heads = padded_heads
        self._provider: StagingProviderProtocol | None = None
        self._detect_ws: dict = {}
        self._stats_calls = 0
        self._ticket_kinds: set[str] = set()
        self._stats_enabled = _SPLIT_STATS_EVERY > 0 and ".layers.0." in layer_name
        self._log_ticket_kind = ".layers.0." in layer_name
        # Persistent padded-Q and merged-output buffers per shape: the fused
        # segment graph bakes their addresses.
        self._q_pad: dict[tuple, torch.Tensor] = {}
        self._out: dict[tuple, torch.Tensor] = {}
        self._segment_graphs = LayoutGraphCache(
            f"{layer_name} split segment", enabled=_SEGMENT_GRAPH
        )

    def _staging_provider(self):
        if self._provider is None:
            from vllm.v1.unified_kv.staging_registry import (
                get_staging_provider,
                has_staging_provider,
            )

            if has_staging_provider(self.layer_name):
                self._provider = get_staging_provider(self.layer_name)
        return self._provider

    def _detect(
        self,
        topk_indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        is_valid: torch.Tensor,
        page_block: int,
    ) -> tuple[MissDetectionResult, torch.Tensor, torch.Tensor]:
        return detect_split_misses(
            self._detect_ws,
            topk_indices,
            block_table,
            token_to_req,
            is_valid,
            page_block,
        )

    def _attend(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The V3.2-layout sparse decode kernel rejects topk_length; both index
        # sets are left-compacted with UNSELECTED (-1) tails instead.
        return flash_mla_with_kvcache(
            q=q,
            k_cache=cache.unsqueeze(-2),
            block_table=None,
            cache_seqlens=None,
            head_dim_v=512,
            tile_scheduler_metadata=_shared_sched_meta(
                q.shape[0], q.shape[2], indices.shape[-1], q.device
            ),
            is_fp8_kvcache=True,
            indices=indices.view(q.shape[0], 1, -1),
            softmax_scale=self.softmax_scale,
        )

    def _padded_q(self, q: torch.Tensor) -> torch.Tensor:
        """``[tokens, 1, padded_heads, dim]`` copy of ``q`` with zero pad heads."""
        num_tokens, num_heads, dim = q.shape
        if num_heads >= self.padded_heads:
            return q.unsqueeze(1)
        key = (num_tokens, dim, q.dtype, q.device)
        buf = self._q_pad.get(key)
        if buf is None:
            buf = q.new_zeros((num_tokens, self.padded_heads, dim))
            self._q_pad[key] = buf
        buf[:, :num_heads].copy_(q)
        return buf.unsqueeze(1)

    def _out_buffer(self, like: torch.Tensor) -> torch.Tensor:
        key = (tuple(like.shape), like.dtype, like.device)
        buf = self._out.get(key)
        if buf is None:
            buf = torch.empty_like(like)
            self._out[key] = buf
        return buf

    def _log_split_stats(self, local_indices, prepared, remote_lse) -> None:
        self._stats_calls += 1
        if self._stats_calls % _SPLIT_STATS_EVERY:
            return
        remote_indices = prepared.remote_indices
        staged = (remote_indices >= 0).sum().item()
        logger.info(
            "UKV split stats %s call=%d: local_tokens=%d remote_tokens=%d "
            "remote_lse_finite=%d",
            self.layer_name,
            self._stats_calls,
            (local_indices >= 0).sum().item(),
            staged,
            torch.isfinite(remote_lse).sum().item(),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        block_table: torch.Tensor,
        req_id_per_token: torch.Tensor,
        page_block: int,
        ukv: SparseMLAUnifiedKVMetadata,
    ) -> torch.Tensor | None:
        """Attend ``q`` (decode tokens) over local + fetched remote pages.

        ``kv_cache`` must be the bound persistent cache itself: the admission
        worker copies into it from another thread, outside inference mode,
        where in-place writes to views created under inference mode fail.

        Returns ``(num_decode_tokens, num_heads, 512)``, or None when a
        peer-fetch fault was recorded for this step (the runner aborts the
        step on every rank together after the forward pass).
        """
        provider = self._staging_provider()
        if provider is None:
            raise RuntimeError(
                "Unified KV split decode reached a partial layer with no "
                f"staging provider for {self.layer_name!r}."
            )
        context = get_forward_context() if is_forward_context_available() else None
        if context is not None and context.additional_kwargs.get(
            UKV_PEER_FETCH_FAULT_CTX_KEY
        ):
            return None
        from vllm.v1.unified_kv.patch_worker import flush_patches

        flush_patches()

        num_tokens, num_heads, _ = q.shape
        num_decodes = ukv.num_decodes
        topk_indices = topk_indices[:num_tokens]
        miss, local_indices, _ = self._detect(
            topk_indices,
            block_table[:num_decodes],
            ukv.token_to_req,
            ukv.is_valid,
            page_block,
        )

        q_padded = self._padded_q(q)

        config = get_unified_kv_config()
        admission_pipeline = None
        if config.worker_page_placement and config.worker_placement_fast_path:
            from vllm.v1.unified_kv.worker_placement import get_admission_pipeline

            admission_pipeline = get_admission_pipeline(ukv.worker_lru)
        if admission_pipeline is not None:
            admission_pipeline.drain(getattr(provider.arena, "next_partition", 0))

        try:
            prepared = provider.submit(
                req_ids=req_id_per_token[:num_tokens],
                is_valid=ukv.is_valid,
                topk_indices=topk_indices,
                is_remote=miss.is_remote,
                storage_block_size=page_block,
                request_ids=ukv.request_ids,
                request_generations=ukv.request_generations,
                token_request_ids=ukv.token_request_ids,
                token_request_generations=ukv.token_request_generations,
            )
        except PeerFetchUnavailable as exc:
            logger.error(
                "Unified KV peer fetch ineligible on %s after READY: %s",
                self.layer_name,
                exc,
            )
            if context is not None:
                context.additional_kwargs[UKV_PEER_FETCH_FAULT_CTX_KEY] = (
                    UKV_FAULT_HOST_INELIGIBLE,
                    0,
                )
            return None

        if self._log_ticket_kind:
            ticket_kind = type(getattr(prepared, "ticket", None)).__name__
            if ticket_kind not in self._ticket_kinds:
                self._ticket_kinds.add(ticket_kind)
                logger.info(
                    "UKV split fetch path on %s: %s", self.layer_name, ticket_kind
                )
        async_pipeline = (
            admission_pipeline
            if ukv.worker_lru is not None and getattr(prepared, "compact_slots", False)
            else None
        )
        try:
            if async_pipeline is not None:
                async_pipeline.submit(
                    prepared=prepared,
                    provider=provider,
                    page_ids=miss.page_ids,
                    remote_pages=miss.remote_pages,
                    token_to_req=ukv.token_to_req,
                    is_valid=ukv.is_valid,
                    persistent_kv_cache=kv_cache,
                    layer_name=self.layer_name,
                    group_idx=ukv.group_idx,
                    num_requests=num_decodes,
                    request_ids=ukv.request_ids,
                    request_generations=ukv.request_generations,
                    prompt_lens=ukv.prompt_lens,
                    access_steps=ukv.seq_lens_cpu,
                    block_table_cpu=ukv.block_table_cpu,
                    block_table_gpu=ukv.block_table_gpu,
                    block_table_row_lens=ukv.block_table_row_lens,
                    row_index_map=ukv.row_index_map,
                    tokens_per_page=page_block,
                    staging_slot_base=getattr(prepared, "staging_slot_base", 0),
                    staging_partition=getattr(prepared, "staging_partition", 0),
                    mirror_requests=ukv.mirror_requests,
                )

            local_cache = kv_cache.view(torch.uint8)
            session = getattr(prepared.ticket, "session", None)
            protocol = (
                getattr(session, "_control_ptr", None),
                getattr(session, "_request_ptr", None),
            )
            if (
                self._stats_enabled
                or not getattr(prepared.ticket, "supports_in_graph_wait", False)
                or None in protocol
            ):
                local_out, local_lse = self._attend(
                    q_padded, local_cache, local_indices
                )
                provider.wait_stream(prepared)
                remote_out, remote_lse = self._attend(
                    q_padded, prepared.staging_cache, prepared.remote_indices
                )
                merged = fused_merge_and_sink(
                    local_out, local_lse, remote_out, remote_lse, None
                )
                if self._stats_enabled:
                    self._log_split_stats(local_indices, prepared, remote_lse)
            else:
                # One segment: local attention overlaps the fetch, the in-stream
                # spin (it reads the current fetch sequence from the request
                # block) orders the remote pass behind the bytes, and the merge
                # lands in a persistent buffer.
                merged = self._out_buffer(q_padded[..., :512])

                def segment() -> None:
                    local = self._attend(q_padded, local_cache, local_indices)
                    session.wait_completion_in_stream()
                    remote = self._attend(
                        q_padded, prepared.staging_cache, prepared.remote_indices
                    )
                    merged.copy_(fused_merge_and_sink(*local, *remote, None))

                self._segment_graphs.run(
                    segment,
                    (
                        q_padded,
                        local_cache,
                        local_indices,
                        prepared.staging_cache,
                        prepared.remote_indices,
                        merged,
                    ),
                    (protocol, self.softmax_scale),
                )
                prepared.ticket.mark_ordered_in_graph()

            if getattr(prepared, "consumed_event", None) is not None:
                if async_pipeline is not None:
                    async_pipeline.signal_consumed(prepared)
                else:
                    prepared.consumed_event.record(torch.cuda.current_stream())
            provider.wait_host(prepared)
            if async_pipeline is None:
                # Without admission the misses stay remote and are fetched
                # again on their next selection.
                provider.release_after_current_stream(prepared)
        except PeerFetchFault as fault:
            try:
                if async_pipeline is not None:
                    async_pipeline.discard()
            finally:
                torch.accelerator.synchronize()
                provider.abort(prepared)
            if context is not None:
                context.additional_kwargs[UKV_PEER_FETCH_FAULT_CTX_KEY] = (
                    fault.fault_code,
                    fault.fault_detail,
                )
            return None
        except BaseException:
            try:
                if async_pipeline is not None:
                    async_pipeline.discard()
            finally:
                torch.accelerator.synchronize()
                provider.abort(prepared)
            raise
        return merged.squeeze(1)[:, :num_heads]
