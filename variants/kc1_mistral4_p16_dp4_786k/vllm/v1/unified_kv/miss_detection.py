# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Miss detection for Unified KV partial residency.

A residency test in a paged system is constrained twice. First by *granularity*:
the mapping structure records residency per page, so a selector coordinate must
be reduced to a page number before the table can be consulted. Second by
*ordering*: the test must happen before address translation, because translation
destroys the distinction it depends on -- it either yields a valid address or
garbage, and garbage is generally indistinguishable from a legal value.

The ordering constraint is what fixes where this code runs. DeepSeek V4's
selector emits *token*-granular indices, and the step that maps them to global
slots also folds in the block-table lookup, so after that point a page's
residency can no longer be recovered. Miss detection therefore runs on the raw
per-layer selector output, upstream of global resolution.

That upstream step is also not fail-closed on its own: it validates only that a
local index is non-negative, not that the block-table entry it read is. With a
remote sentinel of ``-1`` and a block size of ``B``, it computes
``-1 * B + offset``, which is negative but generally *not* equal to the padding
sentinel ``-1``, so it would flow into the kernel as neither a legal slot nor
recognizable padding. ``assert_no_unresolved_slots`` closes that hole.

See docs/design/unified-kv-staging-workspace.md section 6.1.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.v1.unified_kv.residency import REMOTE_PAGE_BLOCK_ID
from vllm.v1.unified_kv.split_attention import UNSELECTED_SLOT

logger = init_logger(__name__)


@dataclass(kw_only=True)
class MissDetectionResult:
    """Outcome of one layer's residency test.

    ``local_pages`` and ``remote_pages`` keep the selector's width and use
    ``UNSELECTED_SLOT`` for entries belonging to the other set. Widths are
    preserved rather than compacted because the attention plan asserts a fixed
    top-k width across calls.
    """

    local_pages: torch.Tensor
    remote_pages: torch.Tensor
    page_ids: torch.Tensor
    is_remote: torch.Tensor
    is_remote_u8: torch.Tensor | None = None
    _num_remote: int | None = None

    @property
    def num_remote(self) -> int:
        if self._num_remote is None:
            self._num_remote = int((self.remote_pages != UNSELECTED_SLOT).sum().item())
        return self._num_remote


def compressed_indices_to_page_ids(
    topk_indices: torch.Tensor,
    storage_block_size: int,
) -> torch.Tensor:
    """Reduce compressed-token indices to logical page ids.

    The selector indexes compressed tokens within the request, and the storage
    page holds ``storage_block_size`` compressed tokens, so the page number is
    the quotient. Padding entries stay ``UNSELECTED_SLOT`` instead of mapping to
    page 0, which a plain floor division would do for any index in ``[-B, -1]``.
    """
    if storage_block_size <= 0:
        raise ValueError(
            f"storage_block_size must be positive, got {storage_block_size}."
        )
    valid = topk_indices >= 0
    page_ids = torch.div(topk_indices, storage_block_size, rounding_mode="floor")
    return torch.where(valid, page_ids, torch.full_like(page_ids, UNSELECTED_SLOT))


def _detect_split_core(
    flat: torch.Tensor,
    block_table_row: torch.Tensor,
    storage_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Residency split: page reduction, table gather, local/remote cut.

    Integer-only and allocation-free of host decisions, so it maps cleanly
    onto a single fused kernel if the dispatch overhead ever justifies one.
    """
    valid = flat >= 0
    page_ids = torch.div(flat, storage_block_size, rounding_mode="floor")
    page_ids = torch.where(valid, page_ids, torch.full_like(page_ids, UNSELECTED_SLOT))
    # Clamp so an upstream bug (page id beyond the table) reads garbage but
    # never out of bounds; the caller's assert_async still fails closed with
    # the precise error afterwards.
    max_pages = block_table_row.shape[1]
    gather_idx = torch.where(valid, page_ids, torch.zeros_like(page_ids))
    gather_idx = gather_idx.clamp(0, max_pages - 1)
    block_ids = torch.gather(block_table_row, 1, gather_idx.to(torch.int64))
    is_remote = valid & (block_ids < 0)
    sentinel = torch.full_like(page_ids, UNSELECTED_SLOT)
    local_pages = torch.where(valid & ~is_remote, page_ids, sentinel)
    remote_pages = torch.where(is_remote, page_ids, sentinel)
    return page_ids, local_pages, remote_pages, is_remote


def _run_detect_split(
    flat: torch.Tensor,
    block_table_row: torch.Tensor,
    storage_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # The triton kernel collapses the ~8 dispatches below into one launch.
    # (A torch.compile variant was measured slower here: per-call dynamo
    # guard + inductor dispatch exceeds the fusion savings at this call
    # frequency.)
    from vllm.v1.unified_kv.split_triton_kernels import run_detect_split

    return run_detect_split(
        flat,
        block_table_row,
        storage_block_size,
        eager_fallback=lambda: _detect_split_core(
            flat, block_table_row, storage_block_size
        ),
    )


def detect_remote_pages(
    topk_indices: torch.Tensor,
    block_table_row: torch.Tensor,
    storage_block_size: int,
) -> MissDetectionResult:
    """Split one layer's selection into locally resident and remote pages.

    Args:
        topk_indices: ``[num_tokens, topk]`` (or ``[num_tokens, 1, topk]``)
            int32 compressed-token indices as written by the indexer, with
            negative entries as padding.
        block_table_row: ``[num_tokens, max_pages]`` int32 rows giving, per
            token, the local block id of each logical page. Negative entries are
            remote (``REMOTE_PAGE_BLOCK_ID``). Rows must already be aligned to
            ``topk_indices``; use ``CommonAttentionMetadata.for_layer`` to pick
            the layer's own table, since under per-layer residency two layers
            disagree about which pages are local.
        storage_block_size: Compressed tokens per storage page.

    Returns:
        A :class:`MissDetectionResult` whose two page sets are disjoint and
        together cover the valid selection.
    """
    squeeze_dim = topk_indices.dim() == 3
    flat = topk_indices.squeeze(1) if squeeze_dim else topk_indices
    if flat.dim() != 2:
        raise ValueError(
            "topk_indices must be [num_tokens, topk] or [num_tokens, 1, topk], "
            f"got {tuple(topk_indices.shape)}."
        )
    if block_table_row.dim() != 2:
        raise ValueError(
            f"block_table_row must be 2D, got {tuple(block_table_row.shape)}."
        )
    if block_table_row.shape[0] != flat.shape[0]:
        raise ValueError(
            f"block_table_row has {block_table_row.shape[0]} rows but "
            f"topk_indices has {flat.shape[0]}; rows must be aligned per token."
        )

    page_ids, local_pages, remote_pages, is_remote = _run_detect_split(
        flat, block_table_row, storage_block_size
    )

    max_pages = block_table_row.shape[1]
    # A selected page beyond the table is a bug upstream, not a miss. Keep the
    # fail-closed check on device so the normal path does not synchronize.
    torch._assert_async(
        (page_ids < max_pages).all(),
        "Unified KV miss detection selected a logical page outside the "
        "block-table width.",
    )
    if squeeze_dim:
        local_pages = local_pages.unsqueeze(1)
        remote_pages = remote_pages.unsqueeze(1)
        page_ids = page_ids.unsqueeze(1)
        is_remote = is_remote.unsqueeze(1)

    return MissDetectionResult(
        local_pages=local_pages,
        remote_pages=remote_pages,
        page_ids=page_ids,
        is_remote=is_remote,
    )


def unique_miss_pages(
    remote_pages: torch.Tensor,
    token_to_request: list[str],
) -> dict[str, list[int]]:
    """Deduplicate remote pages per request.

    Several query rows of one request, and several heads within a row, routinely
    select the same page. Fetching it once per occurrence would multiply
    transfer volume and let two transfers race into the same slot, so the arena
    is claimed on the deduplicated union.
    """
    flat = remote_pages.reshape(remote_pages.shape[0], -1)
    if len(token_to_request) != flat.shape[0]:
        raise ValueError(
            f"token_to_request has {len(token_to_request)} entries but "
            f"remote_pages has {flat.shape[0]} rows."
        )
    per_request: dict[str, set[int]] = {}
    rows = flat.tolist()
    for request_id, row in zip(token_to_request, rows):
        bucket = per_request.setdefault(request_id, set())
        for page_id in row:
            if page_id != UNSELECTED_SLOT:
                bucket.add(int(page_id))
    return {request_id: sorted(pages) for request_id, pages in per_request.items()}


def assert_no_unresolved_slots(
    global_slots: torch.Tensor,
    *,
    layer_name: str = "<unknown>",
) -> None:
    """Fail closed if resolved slot ids contain anything but valid or padding.

    Reject before the kernel runs. A slot derived from a remote sentinel is
    negative but not the padding sentinel, so it is neither skipped nor legal;
    downstream it would be clamped or read out of bounds, producing wrong output
    with no error.
    """
    bad = (global_slots < 0) & (global_slots != UNSELECTED_SLOT)
    if bool(bad.any().item()):
        raise RuntimeError(
            f"Unified KV: layer {layer_name!r} resolved a selected page to an "
            f"invalid slot id (min={int(global_slots.min().item())}). This "
            f"happens when a block table still holds REMOTE_PAGE_BLOCK_ID="
            f"{REMOTE_PAGE_BLOCK_ID} at global-index resolution: the product "
            "with the block size is negative but not the padding sentinel, so "
            "the kernel would read the wrong KV instead of skipping it. Run "
            "miss detection before resolving indices."
        )
