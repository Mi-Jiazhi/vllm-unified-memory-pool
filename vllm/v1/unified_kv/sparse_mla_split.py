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
    is_valid = is_valid_buffer[:num_decode_tokens]
    is_valid.copy_(cm.slot_mapping[:num_decode_tokens] >= 0)
    return SparseMLAUnifiedKVMetadata(
        num_decodes=num_decodes,
        num_decode_tokens=num_decode_tokens,
        token_to_req=req_id_per_token[:num_decode_tokens],
        is_valid=is_valid,
        request_ids=request_ids[:num_decodes],
        request_generations=request_generations[:num_decodes],
        prompt_lens=prompt_lens[:num_decodes],
        seq_lens_cpu=tuple(int(v) for v in cm.seq_lens_cpu[:num_decodes].tolist()),
        token_request_ids=tuple(token_request_ids[:num_decode_tokens]),
        token_request_generations=tuple(token_request_generations[:num_decode_tokens]),
        worker_lru=cm.unified_kv_worker_lru,
        group_idx=cm.unified_kv_group_idx,
        row_index_map=cm.unified_kv_row_index_map,
        mirror_requests=cm.unified_kv_mirror_requests,
        block_table_cpu=cm.unified_kv_block_table_cpu,
        block_table_gpu=cm.unified_kv_block_table_gpu,
        block_table_row_lens=cm.unified_kv_block_table_row_lens,
    )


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
        num_tokens, width = topk_indices.shape
        detect_ext = detect_kernel_module()
        if detect_ext is not None:
            key = (num_tokens, width, topk_indices.device.index)
            bufs = self._detect_ws.get(key)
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
                self._detect_ws[key] = bufs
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
            tile_scheduler_metadata=get_mla_metadata()[0],
            is_fp8_kvcache=True,
            indices=indices.view(q.shape[0], 1, -1),
            softmax_scale=self.softmax_scale,
        )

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

        q_padded = q
        if num_heads < self.padded_heads:
            q_padded = q.new_zeros((num_tokens, self.padded_heads, q.shape[-1]))
            q_padded[:, :num_heads] = q
        q_padded = q_padded.unsqueeze(1)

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

        if self._stats_enabled or ".layers.0." in self.layer_name:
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

            local_out, local_lse = self._attend(
                q_padded, kv_cache.view(torch.uint8), local_indices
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
