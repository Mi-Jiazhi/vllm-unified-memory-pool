# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Triton kernels for the Unified KV split-attention control path.

The decode split path runs eagerly by design (it sits inside the
``forward_mqa`` eager break), so its per-step cost is dominated by host
dispatch of small torch ops. Both kernels here collapse a chain of ~8
torch dispatches into one launch each:

* ``detect_split``: page-id reduction + block-table gather + local/remote
  partition (replaces the core of ``miss_detection.detect_remote_pages``);
* ``mask_compact``: remote masking + stable left-compaction (replaces
  ``torch.where`` + ``split_attention.compact_selected_slots``).

Both are integer-only and bit-exact with their eager references; the parity
tests in tests/v1/unified_kv/test_split_triton_kernels.py pin that down.
Each wrapper falls back to the eager path permanently on any failure, and
``UNIFIED_KV_TRITON_DETECT=0`` / ``UNIFIED_KV_TRITON_COMPACT=0`` disable
the kernels outright.
"""

from __future__ import annotations

import os

import torch
from triton.language.extra import libdevice

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

# Padding sentinel, mirrors split_attention.UNSELECTED_SLOT. Must be a
# tl.constexpr instance to be visible inside @triton.jit kernels.
UNSELECTED = tl.constexpr(-1)


@triton.jit
def _detect_split_kernel(
    topk_ptr,
    row_ptr,
    page_out,
    local_out,
    remote_out,
    mask_out,
    width,
    max_pages,
    topk_stride,
    row_stride,
    PAGE_BLOCK: tl.constexpr,
    WIDTH_POW2: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, WIDTH_POW2)
    mask = cols < width
    t = tl.load(topk_ptr + row * topk_stride + cols, mask=mask, other=UNSELECTED)
    valid = t >= 0
    page = tl.where(valid, t // PAGE_BLOCK, UNSELECTED)
    clamped = tl.minimum(tl.maximum(page, 0), max_pages - 1)
    block = tl.load(row_ptr + row * row_stride + clamped, mask=mask, other=0)
    is_remote = valid & (block < 0)
    local = tl.where(valid & (block >= 0), page, UNSELECTED)
    remote = tl.where(is_remote, page, UNSELECTED)
    tl.store(page_out + row * width + cols, page, mask=mask)
    tl.store(local_out + row * width + cols, local, mask=mask)
    tl.store(remote_out + row * width + cols, remote, mask=mask)
    tl.store(mask_out + row * width + cols, is_remote.to(tl.int8), mask=mask)


@triton.jit
def _mask_compact_kernel(
    topk_ptr,
    mask_ptr,
    out_ptr,
    len_out,
    width,
    topk_stride,
    mask_stride,
    WIDTH_POW2: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, WIDTH_POW2)
    mask = cols < width
    t = tl.load(topk_ptr + row * topk_stride + cols, mask=mask, other=UNSELECTED)
    is_remote = tl.load(mask_ptr + row * mask_stride + cols, mask=mask, other=0)
    x = tl.where(is_remote != 0, UNSELECTED, t)
    valid = x != UNSELECTED
    # Inclusive cumsum gives each valid entry its stable left-packed position,
    # matching the eager argsort (whose keys are unique by construction).
    cum = tl.cumsum(valid.to(tl.int32), axis=0)
    count = tl.sum(valid.to(tl.int32))
    tl.store(out_ptr + row * width + (cum - 1), x, mask=valid)
    tl.store(out_ptr + row * width + cols, UNSELECTED, mask=mask & (cols >= count))
    tl.store(len_out + row, count)


_TRITON_DETECT_FAILED = False
_TRITON_COMPACT_FAILED = False
_TRITON_MERGE_FAILED = False
_TRITON_MASK_GLOBAL_FAILED = False
_TRITON_DETECT_GLOBAL_FAILED = False


def detect_split_triton(
    flat: torch.Tensor,
    block_table_row: torch.Tensor,
    storage_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One-launch equivalent of the eager detect split core."""
    num_tokens, width = flat.shape
    device = flat.device
    page_ids = torch.empty((num_tokens, width), dtype=torch.int32, device=device)
    local_pages = torch.empty_like(page_ids)
    remote_pages = torch.empty_like(page_ids)
    is_remote_u8 = torch.empty((num_tokens, width), dtype=torch.uint8, device=device)
    _detect_split_kernel[(num_tokens,)](
        flat,
        block_table_row,
        page_ids,
        local_pages,
        remote_pages,
        is_remote_u8,
        width,
        block_table_row.shape[1],
        flat.stride(0),
        block_table_row.stride(0),
        PAGE_BLOCK=storage_block_size,
        WIDTH_POW2=triton.next_power_of_2(width),
        num_warps=4,
    )
    return page_ids, local_pages, remote_pages, is_remote_u8.view(torch.bool)


def mask_compact_triton(
    selected_slots: torch.Tensor,
    slot_is_remote: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One-launch equivalent of where(mask, UNSELECTED, x) + compaction."""
    num_tokens, width = selected_slots.shape
    device = selected_slots.device
    compacted = torch.empty((num_tokens, width), dtype=torch.int32, device=device)
    lengths = torch.empty(num_tokens, dtype=torch.int32, device=device)
    _mask_compact_kernel[(num_tokens,)](
        selected_slots,
        slot_is_remote,
        compacted,
        lengths,
        width,
        selected_slots.stride(0),
        slot_is_remote.stride(0),
        WIDTH_POW2=triton.next_power_of_2(width),
        num_warps=4,
    )
    return compacted, lengths


@triton.jit
def _mask_compact_global_kernel(
    topk_ptr,
    mask_ptr,
    out_ptr,
    len_out,
    token_to_req_ptr,
    block_table_ptr,
    is_valid_ptr,
    width,
    block_table_stride,
    topk_stride,
    mask_stride,
    BLOCK_SIZE: tl.constexpr,
    WIDTH_POW2: tl.constexpr,
):
    # mask+compact (as _mask_compact_kernel) fused with the block-table
    # global-slot resolution (as _compute_global_topk_indices_and_lens):
    # one launch instead of two, one intermediate tensor less.
    row = tl.program_id(0)
    cols = tl.arange(0, WIDTH_POW2)
    mask = cols < width
    t = tl.load(topk_ptr + row * topk_stride + cols, mask=mask, other=UNSELECTED)
    is_remote = tl.load(mask_ptr + row * mask_stride + cols, mask=mask, other=0)
    x = tl.where(is_remote != 0, UNSELECTED, t)
    valid = x != UNSELECTED
    cum = tl.cumsum(valid.to(tl.int32), axis=0)
    count = tl.sum(valid.to(tl.int32))
    req = tl.load(token_to_req_ptr + row)
    # Compaction treats only UNSELECTED as padding (mask_compact), but the
    # block-table resolution rejects any negative index (compute_global);
    # other negatives compact left yet resolve to the -1 sentinel.
    resolve = x >= 0
    block_idx = tl.where(resolve, x // BLOCK_SIZE, 0)
    block = tl.load(
        block_table_ptr + req * block_table_stride + block_idx, mask=resolve, other=0
    )
    slot = tl.where(resolve, block * BLOCK_SIZE + (x % BLOCK_SIZE), UNSELECTED)
    tl.store(out_ptr + row * width + (cum - 1), slot, mask=valid)
    tl.store(out_ptr + row * width + cols, UNSELECTED, mask=mask & (cols >= count))
    is_valid_tok = tl.load(is_valid_ptr + row)
    # The chain's lens counts resolved (>= 0) entries, not compacted ones.
    resolved_count = tl.sum(resolve.to(tl.int32))
    tl.store(len_out + row, tl.where(is_valid_tok != 0, resolved_count, 0))


def mask_compact_global_triton(
    topk_indices: torch.Tensor,
    slot_is_remote: torch.Tensor,
    token_to_req: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    is_valid_token: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """mask_and_compact_selected_slots + compute_global_topk_indices_and_lens."""
    num_tokens, width = topk_indices.shape
    device = topk_indices.device
    global_slots = torch.empty((num_tokens, width), dtype=torch.int32, device=device)
    lengths = torch.empty(num_tokens, dtype=torch.int32, device=device)
    _mask_compact_global_kernel[(num_tokens,)](
        topk_indices,
        slot_is_remote,
        global_slots,
        lengths,
        token_to_req,
        block_table,
        is_valid_token,
        width,
        block_table.stride(0),
        topk_indices.stride(0),
        slot_is_remote.stride(0),
        BLOCK_SIZE=block_size,
        WIDTH_POW2=triton.next_power_of_2(width),
        num_warps=4,
    )
    return global_slots, lengths


def run_mask_compact_global(
    topk_indices: torch.Tensor,
    slot_is_remote: torch.Tensor,
    token_to_req: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    is_valid_token: torch.Tensor,
    eager_fallback,
):
    """Triton mask-compact-global with permanent eager fallback on failure."""
    global _TRITON_MASK_GLOBAL_FAILED
    if (
        _TRITON_MASK_GLOBAL_FAILED
        or os.environ.get("UNIFIED_KV_TRITON_MASK_GLOBAL", "1") == "0"
    ):
        return eager_fallback()
    try:
        return mask_compact_global_triton(
            topk_indices,
            slot_is_remote,
            token_to_req,
            block_table,
            block_size,
            is_valid_token,
        )
    except Exception:
        logger.warning(
            "Unified KV triton mask-compact-global kernel failed; using the eager path",
            exc_info=True,
        )
        _TRITON_MASK_GLOBAL_FAILED = True
        return eager_fallback()


@triton.jit
def _merge_sink_kernel(
    local_out_ptr,
    remote_out_ptr,
    local_lse_ptr,
    remote_lse_ptr,
    sink_ptr,
    out_ptr,
    s_q,
    lo_b_stride,
    lo_sq_stride,
    lo_h_stride,
    ro_b_stride,
    ro_sq_stride,
    ro_h_stride,
    ll_b_stride,
    ll_h_stride,
    ll_sq_stride,
    rl_b_stride,
    rl_h_stride,
    rl_sq_stride,
    o_b_stride,
    o_sq_stride,
    o_h_stride,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    # One program per (token, head): LSE-merge the local/remote partial
    # attention results and fold the attention sink in, replicating
    # merge_attn_states + apply_attn_sink bit for bit.
    token = tl.program_id(0)
    head = tl.program_id(1)
    b = token // s_q
    sq = token % s_q

    neg_inf = float("-inf")
    pos_inf = float("inf")
    ll = tl.load(
        local_lse_ptr + b * ll_b_stride + head * ll_h_stride + sq * ll_sq_stride
    )
    rl = tl.load(
        remote_lse_ptr + b * rl_b_stride + head * rl_h_stride + sq * rl_sq_stride
    )
    # merge_attn_states normalizes any inf input to -inf before the max.
    ll = tl.where((ll == pos_inf) | (ll == neg_inf), neg_inf, ll)
    rl = tl.where((rl == pos_inf) | (rl == neg_inf), neg_inf, rl)
    max_lse = tl.maximum(ll, rl)
    both_inf = max_lse == neg_inf

    p_se = libdevice.exp(ll - max_lse)
    s_se = libdevice.exp(rl - max_lse)
    out_se = p_se + s_se

    cols = tl.arange(0, BLOCK_D)
    dmask = cols < D
    lo = tl.load(
        local_out_ptr + b * lo_b_stride + sq * lo_sq_stride + head * lo_h_stride + cols,
        mask=dmask,
        other=0.0,
    ).to(tl.float32)
    ro = tl.load(
        remote_out_ptr
        + b * ro_b_stride
        + sq * ro_sq_stride
        + head * ro_h_stride
        + cols,
        mask=dmask,
        other=0.0,
    ).to(tl.float32)

    # Both -inf: the CUDA merge emits prefix (local) verbatim and lse = -inf.
    # div_rn: plain triton `/` lowers to the approximate div.full.f32, which
    # is 1-2 ulp off the IEEE div.rn.f32 that the CUDA merge kernel uses.
    merged = tl.where(
        both_inf,
        lo,
        lo * tl.math.div_rn(p_se, out_se) + ro * tl.math.div_rn(s_se, out_se),
    )
    out_lse = tl.where(both_inf, max_lse, libdevice.log(out_se) + max_lse)

    # merge_attn_states stores in the input dtype; the eager sink path then
    # upcasts, scales, and rounds a second time. Reproduce both roundings.
    out_dtype = out_ptr.dtype.element_ty
    result = merged.to(out_dtype)
    if HAS_SINK:
        sink = tl.load(sink_ptr + head)
        scale = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-(out_lse - sink)))
        result = (result.to(tl.float32) * scale).to(out_dtype)
    tl.store(
        out_ptr + b * o_b_stride + sq * o_sq_stride + head * o_h_stride + cols,
        result,
        mask=dmask,
    )


def merge_sink_triton(
    local_out: torch.Tensor,
    local_lse: torch.Tensor,
    remote_out: torch.Tensor,
    remote_lse: torch.Tensor,
    attn_sink: torch.Tensor | None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """One-launch equivalent of merge_split_attention + apply_attn_sink."""
    b, s_q, h, d = local_out.shape
    if out is None:
        out = torch.empty_like(local_out)
    # sink_ptr is unread when HAS_SINK is False; reuse local_lse as a dummy.
    sink = attn_sink if attn_sink is not None else local_lse
    _merge_sink_kernel[(b * s_q, h)](
        local_out,
        remote_out,
        local_lse,
        remote_lse,
        sink,
        out,
        s_q,
        local_out.stride(0),
        local_out.stride(1),
        local_out.stride(2),
        remote_out.stride(0),
        remote_out.stride(1),
        remote_out.stride(2),
        local_lse.stride(0),
        local_lse.stride(1),
        local_lse.stride(2),
        remote_lse.stride(0),
        remote_lse.stride(1),
        remote_lse.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        D=d,
        BLOCK_D=triton.next_power_of_2(d),
        HAS_SINK=attn_sink is not None,
        num_warps=4,
    )
    return out


def run_merge_sink(
    local_out: torch.Tensor,
    local_lse: torch.Tensor,
    remote_out: torch.Tensor,
    remote_lse: torch.Tensor,
    attn_sink: torch.Tensor | None,
    eager_fallback,
    out: torch.Tensor | None = None,
):
    """Triton merge+sink with permanent eager fallback on failure."""
    global _TRITON_MERGE_FAILED
    if _TRITON_MERGE_FAILED or os.environ.get("UNIFIED_KV_TRITON_MERGE", "1") == "0":
        return eager_fallback()
    try:
        return merge_sink_triton(
            local_out, local_lse, remote_out, remote_lse, attn_sink, out=out
        )
    except Exception:
        logger.warning(
            "Unified KV triton merge-sink kernel failed; using the eager path",
            exc_info=True,
        )
        _TRITON_MERGE_FAILED = True
        return eager_fallback()


@triton.jit
def _detect_compact_global_kernel(
    topk_ptr,
    block_table_ptr,
    token_to_req_ptr,
    is_valid_ptr,
    page_out,
    local_out,
    remote_out,
    mask_out,
    global_out,
    len_out,
    width,
    max_pages,
    block_table_stride,
    topk_stride,
    PAGE_BLOCK: tl.constexpr,
    WIDTH_POW2: tl.constexpr,
):
    # detect + mask-compact + global-slot resolution in one launch. The
    # detect gather and the slot resolution read the same block-table row at
    # the same pages, so a single gather serves both: local entries resolve
    # to block * PAGE_BLOCK + offset with the already-loaded block id.
    row = tl.program_id(0)
    cols = tl.arange(0, WIDTH_POW2)
    mask = cols < width
    t = tl.load(topk_ptr + row * topk_stride + cols, mask=mask, other=UNSELECTED)
    valid = t >= 0
    page = tl.where(valid, t // PAGE_BLOCK, UNSELECTED)
    clamped = tl.minimum(tl.maximum(page, 0), max_pages - 1)
    req = tl.load(token_to_req_ptr + row)
    block = tl.load(
        block_table_ptr + req * block_table_stride + clamped, mask=mask, other=0
    )
    is_remote = valid & (block < 0)
    local = tl.where(valid & (block >= 0), page, UNSELECTED)
    remote = tl.where(is_remote, page, UNSELECTED)
    tl.store(page_out + row * width + cols, page, mask=mask)
    tl.store(local_out + row * width + cols, local, mask=mask)
    tl.store(remote_out + row * width + cols, remote, mask=mask)
    tl.store(mask_out + row * width + cols, is_remote.to(tl.int8), mask=mask)

    # Stable left-compaction of the local entries (mask_compact semantics:
    # only UNSELECTED is padding) + global resolution (compute_global
    # semantics: only >= 0 resolves).
    x = tl.where(is_remote, UNSELECTED, t)
    cvalid = x != UNSELECTED
    cum = tl.cumsum(cvalid.to(tl.int32), axis=0)
    count = tl.sum(cvalid.to(tl.int32))
    resolve = x >= 0
    slot = tl.where(resolve, block * PAGE_BLOCK + (x % PAGE_BLOCK), UNSELECTED)
    tl.store(global_out + row * width + (cum - 1), slot, mask=cvalid)
    tl.store(global_out + row * width + cols, UNSELECTED, mask=mask & (cols >= count))
    is_valid_tok = tl.load(is_valid_ptr + row)
    resolved_count = tl.sum(resolve.to(tl.int32))
    tl.store(len_out + row, tl.where(is_valid_tok != 0, resolved_count, 0))


def detect_compact_global_triton(
    flat: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    is_valid_token: torch.Tensor,
    storage_block_size: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """One-launch detect + mask-compact + global-slot resolution."""
    num_tokens, width = flat.shape
    device = flat.device
    page_ids = torch.empty((num_tokens, width), dtype=torch.int32, device=device)
    local_pages = torch.empty_like(page_ids)
    remote_pages = torch.empty_like(page_ids)
    is_remote_u8 = torch.empty((num_tokens, width), dtype=torch.uint8, device=device)
    global_slots = torch.empty_like(page_ids)
    lens = torch.empty(num_tokens, dtype=torch.int32, device=device)
    _detect_compact_global_kernel[(num_tokens,)](
        flat,
        block_table,
        token_to_req,
        is_valid_token,
        page_ids,
        local_pages,
        remote_pages,
        is_remote_u8,
        global_slots,
        lens,
        width,
        block_table.shape[1],
        block_table.stride(0),
        flat.stride(0),
        PAGE_BLOCK=storage_block_size,
        WIDTH_POW2=triton.next_power_of_2(width),
        num_warps=4,
    )
    return (
        page_ids,
        local_pages,
        remote_pages,
        is_remote_u8.view(torch.bool),
        global_slots,
        lens,
    )


def run_detect_compact_global(
    flat: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    is_valid_token: torch.Tensor,
    storage_block_size: int,
    eager_fallback,
):
    """Triton detect-compact-global with permanent eager fallback."""
    global _TRITON_DETECT_GLOBAL_FAILED
    if (
        _TRITON_DETECT_GLOBAL_FAILED
        or os.environ.get("UNIFIED_KV_TRITON_DETECT_GLOBAL", "1") == "0"
    ):
        return eager_fallback()
    try:
        return detect_compact_global_triton(
            flat, block_table, token_to_req, is_valid_token, storage_block_size
        )
    except Exception:
        logger.warning(
            "Unified KV triton detect-compact-global kernel failed; using the "
            "eager path",
            exc_info=True,
        )
        _TRITON_DETECT_GLOBAL_FAILED = True
        return eager_fallback()


def run_detect_split(
    flat: torch.Tensor,
    block_table_row: torch.Tensor,
    storage_block_size: int,
    eager_fallback,
):
    """Triton detect with permanent eager fallback on failure."""
    global _TRITON_DETECT_FAILED
    if _TRITON_DETECT_FAILED or os.environ.get("UNIFIED_KV_TRITON_DETECT", "1") == "0":
        return eager_fallback()
    try:
        return detect_split_triton(flat, block_table_row, storage_block_size)
    except Exception:
        logger.warning(
            "Unified KV triton detect kernel failed; using the eager path",
            exc_info=True,
        )
        _TRITON_DETECT_FAILED = True
        return eager_fallback()


def run_mask_compact(
    selected_slots: torch.Tensor,
    slot_is_remote: torch.Tensor,
    eager_fallback,
):
    """Triton mask+compact with permanent eager fallback on failure."""
    global _TRITON_COMPACT_FAILED
    if (
        _TRITON_COMPACT_FAILED
        or os.environ.get("UNIFIED_KV_TRITON_COMPACT", "1") == "0"
    ):
        return eager_fallback()
    try:
        return mask_compact_triton(selected_slots, slot_is_remote)
    except Exception:
        logger.warning(
            "Unified KV triton mask-compact kernel failed; using the eager path",
            exc_info=True,
        )
        _TRITON_COMPACT_FAILED = True
        return eager_fallback()
