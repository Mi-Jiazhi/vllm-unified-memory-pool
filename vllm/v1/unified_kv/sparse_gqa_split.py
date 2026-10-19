# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unified KV decode for block-sparse GQA (MiniMax M3).

The indexer selects ``topk`` whole KV pages per KV head and query token. Under
partial residency some selected pages are remote: the decode fetches them into
the staging arena and runs the attention kernel once with two page sources,
so every entry keeps its baseline position in the split-K order and identical
page bytes give an identical result. The kernel launches only after the fetch
has landed; it never re-reads the layer's block table, which the admission
worker patches concurrently.
"""

from __future__ import annotations

import os
import time
from typing import Any

import torch

from vllm.compilation.layout_graph import LayoutGraphCache
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.unified_kv.config import get_unified_kv_config
from vllm.v1.unified_kv.detect_kernel import detect_kernel_module
from vllm.v1.unified_kv.peer_fetch import (
    UKV_FAULT_HOST_INELIGIBLE,
    UKV_PEER_FETCH_FAULT_CTX_KEY,
    PeerFetchFault,
    PeerFetchUnavailable,
)
from vllm.v1.unified_kv.sparse_mla_split import (
    SparseMLAUnifiedKVMetadata,
    detect_split_misses,
)

logger = init_logger(__name__)

# Debug-only: every N-th decode of the first partial layer logs how many
# selected entries were attended locally vs. from staging. Synchronizes the
# stream; never enable for benchmarking.
_SPLIT_STATS_EVERY = int(os.environ.get("UNIFIED_KV_SPLIT_STATS_EVERY", "0"))
_stats_layer: str | None = None
# Debug-only: checksum every selected page each step and require a page's bytes
# to stay what was first seen for it (a staged copy or its local block), so a
# wrong admission copy or a stray write into a resident block is reported at
# the step and layer it first shows up. Synchronizes every layer.
_VERIFY_PAGES = os.environ.get("UNIFIED_KV_DEBUG_VERIFY_PAGES") == "1"
_CHECK_FAULT = os.environ.get("UNIFIED_KV_DEBUG_CHECK_FAULT", "0") == "1"
# Replay the post-fetch tail (source resolve + split-K attention + merge) of
# each layer as a CUDA graph per input layout; "0" keeps it eager.
_TAIL_GRAPH = os.environ.get("UNIFIED_KV_GQA_TAIL_GRAPH", "1") == "1"


@triton.jit
def _resolve_sources_kernel(
    local_pages_ptr,
    remote_pages_ptr,
    local_slots_ptr,
    staged_ptr,
    pages_out_ptr,
    slots_out_ptr,
    width,
    stride_staged,
    page_block,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    off = tl.arange(0, BLOCK)
    in_row = off < width
    base = row * width
    local = tl.load(local_pages_ptr + base + off, mask=in_row, other=-1) >= 0
    remote = tl.load(remote_pages_ptr + base + off, mask=in_row, other=-1) >= 0
    # Both inputs are stable left-compactions in column order, so an entry's
    # compact position is the count of same-kind entries before it.
    local_rank = tl.cumsum(local.to(tl.int32), axis=0) - 1
    remote_rank = tl.cumsum(remote.to(tl.int32), axis=0) - 1
    slot = tl.load(local_slots_ptr + base + local_rank, mask=in_row & local, other=0)
    staged = tl.load(
        staged_ptr + row * stride_staged + remote_rank,
        mask=in_row & remote,
        other=0,
    )
    tl.store(
        pages_out_ptr + base + off, tl.where(local, slot // page_block, -1), mask=in_row
    )
    tl.store(
        slots_out_ptr + base + off,
        tl.where(remote, staged // page_block, -1),
        mask=in_row,
    )


def resolve_split_sources(
    local_pages: torch.Tensor,
    remote_pages: torch.Tensor,
    local_slots: torch.Tensor,
    staged_indices: torch.Tensor,
    page_block: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Positional ``(physical page, staging slot)`` for every top-k entry.

    Args:
        local_pages: ``[rows, width]`` logical page of local entries, else -1.
        remote_pages: ``[rows, width]`` logical page of remote entries, else -1.
        local_slots: ``[rows, width]`` left-compacted ``block * page_block``
            global slots of the local entries.
        staged_indices: ``[rows, width]`` left-compacted
            ``slot * page_block`` staging indices of the remote entries.
        page_block: Tokens per page.

    Returns:
        ``(pages, slots)``, each ``[rows, width]`` int32 and -1 where the entry
        uses the other source.
    """
    rows, width = local_pages.shape
    pages = torch.empty_like(local_pages)
    slots = torch.empty_like(local_pages)
    if rows:
        _resolve_sources_kernel[(rows,)](
            local_pages,
            remote_pages,
            local_slots,
            staged_indices,
            pages,
            slots,
            width,
            staged_indices.stride(0),
            page_block,
            BLOCK=triton.next_power_of_2(width),
        )
    return pages, slots


def _check_dense_pages(kv_cache: torch.Tensor) -> int:
    """Return the elements per page; each page must fill a dense extent."""
    inner = kv_cache.shape[1:]
    page_elems = 1
    for size in inner:
        page_elems *= size
    extent = 1 + sum((s - 1) * st for s, st in zip(inner, kv_cache.stride()[1:]))
    if extent != page_elems or kv_cache.stride(0) < page_elems:
        raise ValueError(
            "Unified KV block-sparse decode needs each KV page to be one dense "
            f"extent; got shape {tuple(kv_cache.shape)} strides "
            f"{tuple(kv_cache.stride())}."
        )
    return page_elems


def staging_kv_view(
    staging_cache: torch.Tensor, kv_cache: torch.Tensor
) -> torch.Tensor:
    """View uint8 ``[slots, storage, token_bytes]`` staging pages like the pool.

    A staged page is a byte copy of the producer's page, laid out like the
    local pool's pages, so only the page stride differs.
    """
    page_elems = _check_dense_pages(kv_cache)
    elem = kv_cache.element_size()
    if staging_cache.shape[1] * staging_cache.shape[2] != page_elems * elem:
        raise ValueError(
            f"Staging page of {staging_cache.shape[1] * staging_cache.shape[2]} B "
            f"does not match the {page_elems * elem} B KV page."
        )
    typed = staging_cache.view(kv_cache.dtype)
    return typed.as_strided(
        (staging_cache.shape[0], *kv_cache.shape[1:]),
        (staging_cache.stride(0) // elem, *kv_cache.stride()[1:]),
        typed.storage_offset(),
    )


def persistent_page_view(
    kv_cache: torch.Tensor, storage_block_size: int
) -> torch.Tensor:
    """Byte view ``[blocks, storage, token_bytes]`` of each page of ``kv_cache``.

    The admission worker copies whole staged pages into this view from its own
    thread, outside inference mode, so the view is created outside it too.
    """
    page_bytes = _check_dense_pages(kv_cache) * kv_cache.element_size()
    with torch.inference_mode(False):
        raw = kv_cache.view(torch.uint8)
        token_bytes = page_bytes // storage_block_size
        return raw.as_strided(
            (kv_cache.shape[0], storage_block_size, token_bytes),
            (kv_cache.stride(0) * kv_cache.element_size(), token_bytes, 1),
            raw.storage_offset(),
        )


class SparseGQAUnifiedKVDecoder:
    """Two-source decode of one partial-residency block-sparse GQA layer."""

    def __init__(self, layer_name: str, page_block: int):
        global _stats_layer
        if get_unified_kv_config().conserve_pool:
            # Admission here never writes victims back, which conservation
            # needs: the producer has already released the warm pages.
            raise NotImplementedError(
                "UNIFIED_KV_CONSERVE_POOL=1 is not supported for block-sparse "
                "GQA split decode."
            )
        self.layer_name = layer_name
        self.page_block = page_block
        self._provider: Any = None
        self._detect_ws: dict = {}
        self._persistent: tuple[tuple, torch.Tensor] | None = None
        self._staging_view: tuple[tuple, torch.Tensor] | None = None
        self._row_topk_ws: dict[tuple, torch.Tensor] = {}
        self._stats_calls = 0
        if _SPLIT_STATS_EVERY > 0 and _stats_layer is None:
            _stats_layer = layer_name
        self._stats_enabled = _stats_layer == layer_name
        self._tail_graphs = LayoutGraphCache(
            f"{layer_name} decode tail", enabled=_TAIL_GRAPH
        )
        self._debug_tail = _CHECK_FAULT or _VERIFY_PAGES or self._stats_enabled
        self._verify_calls = 0
        self._verify_remapped: set[str] = set()
        self._verify_pins_seen: set[str] = set()
        self._verify_weights: torch.Tensor | None = None
        # (request id, logical page) -> (checksum, "local:block" or
        # "staged:slot", call)
        self._verify_ref: dict[tuple[str, int], tuple[int, str, int]] = {}

    def _staging_provider(self):
        if self._provider is None:
            from vllm.v1.unified_kv.staging_registry import (
                get_staging_provider,
                has_staging_provider,
            )

            if has_staging_provider(self.layer_name):
                self._provider = get_staging_provider(self.layer_name)
        return self._provider

    def _persistent_view(self, kv_cache: torch.Tensor) -> torch.Tensor:
        key = (kv_cache.data_ptr(), tuple(kv_cache.shape), tuple(kv_cache.stride()))
        if self._persistent is None or self._persistent[0] != key:
            self._persistent = (key, persistent_page_view(kv_cache, self.page_block))
        return self._persistent[1]

    def _staging_kv_view(
        self, staging_cache: torch.Tensor, attn_kv_cache: torch.Tensor
    ) -> torch.Tensor:
        key = (
            staging_cache.data_ptr(),
            tuple(staging_cache.shape),
            tuple(staging_cache.stride()),
            attn_kv_cache.dtype,
            tuple(attn_kv_cache.shape[1:]),
            tuple(attn_kv_cache.stride()),
        )
        if self._staging_view is None or self._staging_view[0] != key:
            self._staging_view = (key, staging_kv_view(staging_cache, attn_kv_cache))
        return self._staging_view[1]

    def _row_topk(self, topk: torch.Tensor) -> torch.Tensor:
        """``[rows, width]`` token-granular top-k: page * page_block.

        The CUDA detect and peer-fetch kernels treat any negative entry as
        unselected; only the Triton detect fallback needs the exact -1.
        """
        key = (tuple(topk.shape), topk.dtype, topk.device)
        out = self._row_topk_ws.get(key)
        if out is None:
            out = torch.empty(topk.shape, dtype=topk.dtype, device=topk.device)
            self._row_topk_ws[key] = out
        torch.mul(topk, self.page_block, out=out)
        if detect_kernel_module() is None:
            out.clamp_(min=-1)
        return out.view(-1, topk.shape[-1])

    def _assert_source_bounds(
        self,
        pages: torch.Tensor,
        slots: torch.Tensor,
        kv_cache: torch.Tensor,
        staging_cache: torch.Tensor,
        topk: torch.Tensor,
    ) -> None:
        """Host-side check that every selected entry names a live page or slot."""
        selected = topk >= 0
        local = selected & (pages >= 0)
        remote = selected & (slots >= 0)
        uncovered = selected & ~local & ~remote
        oob_page = local & (pages >= kv_cache.shape[0])
        oob_slot = remote & (slots >= staging_cache.shape[0])
        if not (uncovered.any() or oob_page.any() or oob_slot.any()):
            return
        raise RuntimeError(
            f"Unified KV {self.layer_name} source bounds: "
            f"uncovered={int(uncovered.sum())} "
            f"oob_page={int(oob_page.sum())}/{kv_cache.shape[0]} "
            f"oob_slot={int(oob_slot.sum())}/{staging_cache.shape[0]}"
        )

    def _page_checksums(self, page_view: torch.Tensor, idx: torch.Tensor) -> list:
        flat = page_view[idx.long()].reshape(idx.numel(), -1).view(torch.int16)
        if self._verify_weights is None:
            gen = torch.Generator(device="cpu").manual_seed(0)
            self._verify_weights = torch.randint(
                1, 1 << 20, (flat.shape[1],), generator=gen, dtype=torch.int64
            ).to(flat.device)
        return (flat.to(torch.int64) * self._verify_weights).sum(dim=1).tolist()

    def _verify_pages(
        self,
        topk: torch.Tensor,
        pages: torch.Tensor,
        slots: torch.Tensor,
        kv_cache: torch.Tensor,
        staging: torch.Tensor,
        token_to_req: torch.Tensor,
        request_ids: tuple[str | None, ...],
        prompt_lens: tuple[int, ...],
        slot_base: int,
    ) -> None:
        self._verify_calls += 1
        call = self._verify_calls
        width = topk.shape[-1]
        logical = topk.reshape(-1, width)
        pages = pages.reshape(-1, width)
        slots = slots.reshape(-1, width)
        local = (logical >= 0) & (pages >= 0)
        remote = (logical >= 0) & (slots >= 0)
        rows = torch.arange(logical.shape[0], device=logical.device)
        rows = rows[:, None].expand_as(logical)
        entries = []
        for mask, view, idx, src in (
            (local, kv_cache, pages, "local"),
            (remote, staging, slots, "staged"),
        ):
            if not bool(mask.any()):
                continue
            sums = self._page_checksums(view, idx[mask])
            if src == "staged":
                if view.is_cuda:
                    torch.accelerator.synchronize()
                time.sleep(0.002)
                settled = self._page_checksums(view, idx[mask])
                moved = sum(a != b for a, b in zip(sums, settled, strict=True))
                if moved:
                    logger.error(
                        "ukv-verify unsettled-after-landed %s call=%d: %d of %d "
                        "staged pages changed after the fetch completed "
                        "slot_base=%d slots=%s",
                        self.layer_name,
                        call,
                        moved,
                        len(sums),
                        slot_base,
                        idx[mask].tolist(),
                    )
                sums = settled
            req = token_to_req[rows[mask]].tolist()
            for r, p, i, s in zip(
                req, logical[mask].tolist(), idx[mask].tolist(), sums, strict=True
            ):
                entries.append((request_ids[r], r, p, src, i, s))
        mismatches = 0
        for rid, r, page, src, index, value in entries:
            # Decode writes from the last prompt token onward.
            if rid is None or page >= (prompt_lens[r] - 1) // self.page_block:
                continue
            key = (rid, page)
            where = f"{src}:{index}"
            seen = self._verify_ref.get(key)
            if seen is None:
                self._verify_ref[key] = (value, where, call)
                continue
            ref_value, ref_where, ref_call = seen
            if value == ref_value:
                self._verify_ref[key] = (value, where, ref_call)
                continue
            mismatches += 1
            if mismatches <= 8:
                kind = "mutated-in-place" if where == ref_where else "content-changed"
                logger.error(
                    "ukv-verify %s %s call=%d req_row=%d req=%s page=%d now=%s "
                    "ref=%s ref_call=%d slot_base=%d rows=%s",
                    kind,
                    self.layer_name,
                    call,
                    r,
                    rid,
                    page,
                    where,
                    ref_where,
                    ref_call,
                    slot_base,
                    request_ids,
                )
        if mismatches:
            logger.error(
                "ukv-verify %s call=%d: %d mismatched of %d entries",
                self.layer_name,
                call,
                mismatches,
                len(entries),
            )

    def _log_first_remaps(self, ukv: SparseMLAUnifiedKVMetadata) -> None:
        """Log each request's warm-pin count and its first admission remap."""
        if ukv.worker_lru is None:
            return
        from vllm.v1.unified_kv.warm_pins import warm_pin_groups

        pins = warm_pin_groups(ukv.group_idx)
        for rid, gen in zip(ukv.request_ids, ukv.request_generations, strict=True):
            if rid is None or rid in self._verify_remapped:
                continue
            pinned = len(pins.get((rid, int(gen)), ()))
            if rid not in self._verify_pins_seen:
                self._verify_pins_seen.add(rid)
                logger.info(
                    "ukv-verify pins %s req=%s gen=%d pinned=%d",
                    self.layer_name,
                    rid,
                    int(gen),
                    pinned,
                )
            state = ukv.worker_lru.debug_state(
                rid, int(gen), self.layer_name, ukv.group_idx
            )
            if state is not None and state.get("version", 0):
                self._verify_remapped.add(rid)
                logger.error(
                    "ukv-verify first-remap %s req=%s gen=%d pinned=%d",
                    self.layer_name,
                    rid,
                    int(gen),
                    pinned,
                )

    def _log_split_stats(self, pages: torch.Tensor, slots: torch.Tensor) -> None:
        self._stats_calls += 1
        if self._stats_calls % _SPLIT_STATS_EVERY:
            return
        logger.info(
            "UKV split stats %s call=%d: local_entries=%d remote_entries=%d",
            self.layer_name,
            self._stats_calls,
            (pages >= 0).sum().item(),
            (slots >= 0).sum().item(),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_kv_cache: torch.Tensor,
        topk: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        ukv: SparseMLAUnifiedKVMetadata,
        *,
        num_kv_heads: int,
        scale: float,
        output: torch.Tensor,
    ) -> bool:
        """Attend the decode tokens ``q`` over local and fetched pages.

        Args:
            q: ``[decode_tokens, heads, dim]`` queries.
            kv_cache: The layer's bound persistent cache; admission writes it.
            attn_kv_cache: ``kv_cache`` in the dtype the kernel reads.
            topk: ``[kv_heads, decode_tokens, topk]`` selected logical pages.
            block_table: ``[decode_reqs, pages]`` this layer's block table.
            seq_lens: ``[decode_reqs]`` sequence lengths.
            ukv: Per-step request identity and admission handles.
            num_kv_heads: KV heads on this rank.
            scale: Softmax scale.
            output: ``[decode_tokens, heads, dim]`` attention output.

        Returns:
            False when a peer-fetch fault was recorded for this step; the
            runner then aborts the step on every rank after the forward pass
            and ``output`` is left unwritten.
        """
        from vllm.models.minimax_m3.common.ops.sparse_attn import (
            minimax_m3_sparse_attn_decode,
        )
        from vllm.v1.unified_kv.patch_worker import flush_patches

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
            return False
        flush_patches()

        heads, num_tokens, width = topk.shape
        page = self.page_block
        num_decodes = ukv.num_decodes
        # One detect/fetch row per (KV head, token); head-major like topk.
        row_topk = self._row_topk(topk)
        token_to_req = ukv.token_to_req
        is_valid = ukv.is_valid
        token_request_ids = ukv.token_request_ids
        token_request_generations = ukv.token_request_generations
        if heads > 1:
            token_to_req = token_to_req.repeat(heads)
            is_valid = is_valid.repeat(heads)
            token_request_ids = token_request_ids * heads
            token_request_generations = token_request_generations * heads
        miss, local_slots, _ = detect_split_misses(
            self._detect_ws,
            row_topk,
            block_table[:num_decodes],
            token_to_req,
            is_valid,
            page,
        )

        config = get_unified_kv_config()
        admission_pipeline = None
        if config.worker_page_placement and config.worker_placement_fast_path:
            from vllm.v1.unified_kv.worker_placement import get_admission_pipeline

            admission_pipeline = get_admission_pipeline(ukv.worker_lru)
        if admission_pipeline is not None:
            admission_pipeline.drain(getattr(provider.arena, "next_partition", 0))

        try:
            prepared = provider.submit(
                req_ids=token_to_req,
                is_valid=is_valid,
                topk_indices=row_topk,
                is_remote=miss.is_remote,
                storage_block_size=page,
                request_ids=ukv.request_ids,
                request_generations=ukv.request_generations,
                token_request_ids=token_request_ids,
                token_request_generations=token_request_generations,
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
            return False

        if ukv.worker_lru is None or not getattr(prepared, "compact_slots", False):
            admission_pipeline = None
        try:
            if admission_pipeline is not None:
                admission_pipeline.submit(
                    prepared=prepared,
                    provider=provider,
                    page_ids=miss.page_ids,
                    remote_pages=miss.remote_pages,
                    token_to_req=token_to_req,
                    is_valid=is_valid,
                    persistent_kv_cache=self._persistent_view(kv_cache),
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
                    tokens_per_page=page,
                    staging_slot_base=getattr(prepared, "staging_slot_base", 0),
                    staging_partition=getattr(prepared, "staging_partition", 0),
                    mirror_requests=ukv.mirror_requests,
                )
            staged = prepared.remote_indices.view(-1, width)
            staging = self._staging_kv_view(prepared.staging_cache, attn_kv_cache)

            def resolve() -> tuple[torch.Tensor, torch.Tensor]:
                pages, slots = resolve_split_sources(
                    miss.local_pages, miss.remote_pages, local_slots, staged, page
                )
                return (
                    pages.view(heads, num_tokens, width),
                    slots.view(heads, num_tokens, width),
                )

            def attend(pages: torch.Tensor, slots: torch.Tensor) -> None:
                minimax_m3_sparse_attn_decode(
                    q,
                    attn_kv_cache,
                    topk,
                    block_table,
                    seq_lens,
                    num_kv_heads,
                    scale,
                    output,
                    1,
                    staging_cache=staging,
                    local_pages=pages,
                    staging_slots=slots,
                )

            if self._debug_tail:
                pages, slots = resolve()
                if _CHECK_FAULT:
                    self._assert_source_bounds(
                        pages, slots, attn_kv_cache, prepared.staging_cache, topk
                    )
                provider.wait_stream(prepared)
                if _VERIFY_PAGES:
                    self._log_first_remaps(ukv)
                    self._verify_pages(
                        topk,
                        pages,
                        slots,
                        attn_kv_cache,
                        staging,
                        token_to_req,
                        ukv.request_ids,
                        ukv.prompt_lens,
                        int(getattr(prepared, "staging_slot_base", 0)),
                    )
                attend(pages, slots)
                if self._stats_enabled:
                    self._log_split_stats(pages, slots)
            else:
                provider.wait_stream(prepared)
                self._tail_graphs.run(
                    lambda: attend(*resolve()),
                    (
                        q,
                        attn_kv_cache,
                        topk,
                        block_table,
                        seq_lens,
                        output,
                        staging,
                        miss.local_pages,
                        miss.remote_pages,
                        local_slots,
                        staged,
                    ),
                    (num_kv_heads, scale, page),
                )

            if getattr(prepared, "consumed_event", None) is not None:
                if admission_pipeline is not None:
                    admission_pipeline.signal_consumed(prepared)
                else:
                    prepared.consumed_event.record()
            provider.wait_host(prepared)
            if admission_pipeline is None:
                # Without admission the misses stay remote and are fetched
                # again on their next selection.
                provider.release_after_current_stream(prepared)
        except PeerFetchFault as fault:
            try:
                if admission_pipeline is not None:
                    admission_pipeline.discard()
            finally:
                torch.accelerator.synchronize()
                provider.abort(prepared)
            if context is not None:
                context.additional_kwargs[UKV_PEER_FETCH_FAULT_CTX_KEY] = (
                    fault.fault_code,
                    fault.fault_detail,
                )
            return False
        except BaseException:
            try:
                if admission_pipeline is not None:
                    admission_pipeline.discard()
            finally:
                torch.accelerator.synchronize()
                provider.abort(prepared)
            raise
        return True
