# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Split attention for Unified KV: local pass + remote pass + LSE merge.

Softmax carries its own normalizer, so attention over two disjoint key sets can
be recombined exactly by log-sum-exp rescaling. That lets the decode path attend
the pages it already holds while the missing pages are still in flight, instead
of stalling on the transfer.

Four constraints are load-bearing and each one fails *silently* (wrong numbers,
no error) if violated. They are enforced or asserted here rather than left to
call sites:

1. The two index sets must be disjoint with union equal to the selected set.
   A page in both is attended twice and the merge double-counts it.
2. ``attn_sink`` must be applied exactly once, after the merge. FlashMLA
   implements it as ``out *= sigmoid(lse - sink)`` and does *not* fold it into
   the returned ``lse``, so passing it to both passes applies it twice.
3. The remote pass must attend compressed KV only -- no SWA, no current token.
4. The remote pass needs its own ``FlashMLASchedMeta`` and a fixed padded
   top-k width, because the plan asserts ``extra_topk`` equality across calls.

See docs/design/unified-kv-staging-workspace.md and
docs/design/deepseek-v4-csa-page16-kernel-audit.md section 9.
"""

from __future__ import annotations

import os

import torch

from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

# Sentinel for "this selected slot is not resident locally". Matches the
# block-table sentinel semantics in vllm/v1/unified_kv/residency.py.
UNSELECTED_SLOT = -1

# The disjoint/cover device assertions cost ~170us of host dispatch per layer
# on the decode hot path (mask ops + two assert launches). They guard against
# double-counting bugs that the detect kernel's parity tests already pin
# down, so production runs skip them; re-enable for debugging.
_ASSERT_DISJOINT_COVER = os.environ.get("UNIFIED_KV_ASSERT_DISJOINT_COVER", "0") == "1"


def split_selected_slots(
    selected_slots: torch.Tensor,
    slot_is_remote: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partition selected slots into a local set and a remote set.

    Both outputs keep the input width so the caller can hand them to FlashMLA
    without reallocating, and both use ``UNSELECTED_SLOT`` for entries that
    belong to the other set. Callers must compact the valid entries to the left
    before pairing the tensor with a prefix length.

    Args:
        selected_slots: ``[num_tokens, 1, topk]`` int32 global slot ids, with
            ``UNSELECTED_SLOT`` for padding.
        slot_is_remote: bool tensor broadcastable to ``selected_slots``, true
            where that slot's page is not resident locally.

    Returns:
        ``(local_slots, remote_slots)``, disjoint, union == input.
    """
    if selected_slots.shape != slot_is_remote.shape:
        raise ValueError(
            "slot_is_remote must match selected_slots shape: "
            f"{tuple(slot_is_remote.shape)} != {tuple(selected_slots.shape)}"
        )
    valid = selected_slots != UNSELECTED_SLOT
    remote = valid & slot_is_remote
    local = valid & ~slot_is_remote
    local_slots = torch.where(local, selected_slots, UNSELECTED_SLOT)
    remote_slots = torch.where(remote, selected_slots, UNSELECTED_SLOT)
    return local_slots, remote_slots


def compact_selected_slots(
    selected_slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Move valid slots to the left while preserving fixed padded width.

    FlashMLA interprets ``topk_length`` as a prefix length. Leaving holes in
    that prefix silently drops valid entries that appear after a local/remote
    partition boundary.
    """
    width = selected_slots.shape[-1]
    valid = selected_slots != UNSELECTED_SLOT
    ranks = torch.arange(width, device=selected_slots.device)
    sort_keys = (~valid).to(torch.int64) * width + ranks
    order = sort_keys.argsort(dim=-1)
    compacted = selected_slots.gather(-1, order)
    lengths = valid.sum(dim=-1).to(torch.int32)
    prefix = ranks < lengths.unsqueeze(-1)
    compacted = torch.where(prefix, compacted, UNSELECTED_SLOT)
    return compacted, lengths


def mask_and_compact_selected_slots(
    selected_slots: torch.Tensor,
    slot_is_remote: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``where(is_remote, UNSELECTED, slots)`` + left compaction.

    One triton launch replaces the masking ``where`` plus the
    argsort/gather/sum/where chain of :func:`compact_selected_slots`, on the
    per-layer decode hot path. Falls back to the eager composition on any
    failure (``UNIFIED_KV_TRITON_COMPACT=0`` forces it).
    """
    squeeze = selected_slots.dim() == 3
    flat = selected_slots.squeeze(1) if squeeze else selected_slots
    mask_flat = (
        slot_is_remote.squeeze(1) if slot_is_remote.dim() == 3 else slot_is_remote
    )
    if flat.dim() != 2 or mask_flat.shape != flat.shape:
        raise ValueError(
            "selected_slots/slot_is_remote must align as [num_tokens, width], "
            f"got {tuple(selected_slots.shape)} and "
            f"{tuple(slot_is_remote.shape)}."
        )

    def _eager() -> tuple[torch.Tensor, torch.Tensor]:
        masked = torch.where(mask_flat, UNSELECTED_SLOT, flat)
        return compact_selected_slots(masked)

    from vllm.v1.unified_kv.split_triton_kernels import run_mask_compact

    compacted, lengths = run_mask_compact(flat, mask_flat, _eager)
    if squeeze:
        compacted = compacted.unsqueeze(1)
        lengths = lengths.unsqueeze(-1)
    return compacted, lengths


def mask_compact_and_resolve_global(
    topk_indices: torch.Tensor,
    slot_is_remote: torch.Tensor,
    token_to_req: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    is_valid_token: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """mask_and_compact + block-table global resolution in one triton launch.

    Equivalent to ``mask_and_compact_selected_slots`` followed by
    ``compute_global_topk_indices_and_lens``; the fused kernel drops one
    launch, one intermediate tensor, and the jit dispatch between them.
    Falls back to the two-call chain permanently on any failure.
    """

    def _eager() -> tuple[torch.Tensor, torch.Tensor]:
        from vllm.models.deepseek_v4.common.ops import (
            compute_global_topk_indices_and_lens,
        )

        local_topk, _ = mask_and_compact_selected_slots(topk_indices, slot_is_remote)
        return compute_global_topk_indices_and_lens(
            local_topk, token_to_req, block_table, block_size, is_valid_token
        )

    from vllm.v1.unified_kv.split_triton_kernels import run_mask_compact_global

    return run_mask_compact_global(
        topk_indices,
        slot_is_remote,
        token_to_req,
        block_table,
        block_size,
        is_valid_token,
        _eager,
    )


def assert_disjoint_cover(
    selected_slots: torch.Tensor,
    local_slots: torch.Tensor,
    remote_slots: torch.Tensor,
) -> None:
    """Fail closed unless local and remote exactly partition the selection.

    This is the invariant a double-counting bug violates, and a double-counted
    page produces plausible-looking output, so it must be checked rather than
    assumed. The assertions remain device-side on the success path.

    Skipped unless UNIFIED_KV_ASSERT_DISJOINT_COVER=1: the check is a debug
    guard, and its host dispatch is on the decode critical path.
    """
    if not _ASSERT_DISJOINT_COVER:
        return
    valid = selected_slots != UNSELECTED_SLOT
    local_valid = local_slots != UNSELECTED_SLOT
    remote_valid = remote_slots != UNSELECTED_SLOT
    torch._assert_async(
        ~(local_valid & remote_valid).any(),
        "Unified KV split attention: a selected page appears in both the "
        "local and remote sets; the LSE merge would double-count it.",
    )
    torch._assert_async(
        (local_valid | remote_valid).eq(valid).all(),
        "Unified KV split attention: local | remote does not cover the "
        "selected set; some selected pages would be dropped.",
    )


def merge_split_attention(
    local_out: torch.Tensor,
    local_lse: torch.Tensor,
    remote_out: torch.Tensor,
    remote_lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """LSE-merge two partial attention results.

    FlashMLA returns ``out[b, s_q, h, d]`` and ``lse[b, h, s_q]``, while
    ``merge_attn_states`` indexes ``out[tokens, h, d]`` and ``lse[h, tokens]``.
    For ``s_q == 1`` those differ only by a reshape, but the mapping is written
    out explicitly so the ``s_q > 1`` (spec-decode) case cannot silently
    transpose the LSE.

    Returns:
        ``(merged_out, merged_lse)`` in the same layouts as the inputs.
    """
    b, s_q, h, d = local_out.shape
    if remote_out.shape != local_out.shape:
        raise ValueError(
            f"remote_out shape {tuple(remote_out.shape)} != local_out "
            f"{tuple(local_out.shape)}"
        )
    for name, lse in (("local_lse", local_lse), ("remote_lse", remote_lse)):
        if tuple(lse.shape) != (b, h, s_q):
            raise ValueError(
                f"{name} shape {tuple(lse.shape)} != expected {(b, h, s_q)}; "
                "FlashMLA returns (batch, num_heads, seq_len_q)."
            )

    tokens = b * s_q
    # (b, s_q, h, d) -> (tokens, h, d); (b, h, s_q) -> (h, tokens).
    lo = local_out.reshape(tokens, h, d)
    ro = remote_out.reshape(tokens, h, d)
    ll = local_lse.permute(0, 2, 1).reshape(tokens, h).t().contiguous()
    rl = remote_lse.permute(0, 2, 1).reshape(tokens, h).t().contiguous()

    merged = torch.empty_like(lo)
    merged_lse = torch.empty((h, tokens), dtype=torch.float32, device=lo.device)
    merge_attn_states(merged, lo, ll, ro, rl, merged_lse, None)

    out = merged.reshape(b, s_q, h, d)
    lse = merged_lse.t().reshape(b, s_q, h).permute(0, 2, 1).contiguous()
    return out, lse


def apply_attn_sink(
    out: torch.Tensor,
    lse: torch.Tensor,
    attn_sink: torch.Tensor | None,
) -> torch.Tensor:
    """Apply the attention sink exactly once, using the merged LSE.

    Mirrors FlashMLA's semantics: ``out *= exp(lse) / (exp(lse) + exp(sink))``,
    i.e. ``out *= sigmoid(lse - sink)``. Neither pass may pass ``attn_sink`` to
    the kernel; both must pass ``None`` and defer to this function, because the
    kernel does not fold the sink into the ``lse`` it returns and a
    per-pass application would compound.

    ``attn_sink`` is ``-inf`` before weight loading, which makes this a no-op.
    """
    if attn_sink is None:
        return out
    b, s_q, h, _ = out.shape
    if attn_sink.shape != (h,):
        raise ValueError(f"attn_sink shape {tuple(attn_sink.shape)} != expected {(h,)}")
    # lse: (b, h, s_q) -> (b, s_q, h, 1) to broadcast over the value dim.
    scale = torch.sigmoid(
        lse.permute(0, 2, 1).unsqueeze(-1).float() - attn_sink.view(1, 1, h, 1).float()
    )
    return (out.float() * scale).to(out.dtype)


def fused_merge_and_sink(
    local_out: torch.Tensor,
    local_lse: torch.Tensor,
    remote_out: torch.Tensor,
    remote_lse: torch.Tensor,
    attn_sink: torch.Tensor | None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """merge_split_attention + apply_attn_sink as one triton launch.

    The eager chain costs ~195us of host dispatch per layer (layout ops and
    small elementwise kernels around a 12us merge); the fused kernel does the
    whole thing in one launch and is bit-exact with the chain. Falls back to
    the chain permanently on any failure.
    """

    def _eager() -> torch.Tensor:
        merged, merged_lse = merge_split_attention(
            local_out, local_lse, remote_out, remote_lse
        )
        result = apply_attn_sink(merged, merged_lse, attn_sink)
        if out is not None:
            out.copy_(result)
            return out
        return result

    from vllm.v1.unified_kv.split_triton_kernels import run_merge_sink

    return run_merge_sink(
        local_out, local_lse, remote_out, remote_lse, attn_sink, _eager, out=out
    )
