# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Remote pass of the sparse MLA split decode, fused with the LSE merge.

The remote pass attends only the few tokens a row fetched into staging (about
4.5% of a 2048-token selection at 24K), where FlashMLA's split-KV schedule,
its combine and the separate merge are almost all fixed cost. This kernel
gathers each row's staged fp8_ds_mla tokens (512 fp8 NoPE values with four
fp32 scales, then 64 bf16 RoPE values), runs an online softmax over them for
the real heads only, and merges the result with the local pass's
``(out, lse)`` exactly as ``fused_merge_and_sink`` does (natural-log LSE,
infinities normalized to -inf, local copied verbatim when both are -inf).

A row's remote tokens are spread over up to ``S_MAX`` splits of whole
``BLOCK_N`` tiles. With one split the program merges directly; otherwise each
split leaves an unnormalized partial in scratch and the last split to arrive
combines them in split order (so the result is deterministic) and merges.
The grid is fixed for a given shape, so the launch can be captured.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from vllm.triton_utils import tl, triton

REMOTE_ATTN_TRITON = os.environ.get("UNIFIED_KV_MLA_REMOTE_TRITON", "0") == "1"
# Debug: every N-th remote pass also runs the FlashMLA path on the same
# inputs and logs the largest difference. Synchronizes the stream.
REMOTE_ATTN_TRITON_CHECK_EVERY = int(
    os.environ.get("UNIFIED_KV_MLA_REMOTE_TRITON_CHECK", "0")
)

NOPE_DIM = 512
ROPE_DIM = 64
TOKEN_BYTES = 656  # 512 fp8 + 4 fp32 scales + 64 bf16


@dataclass(frozen=True)
class RemoteAttnConfig:
    block_h: int
    block_n: int
    max_splits: int
    num_warps: int
    num_stages: int


# Picked offline on H20 at the split-decode shapes (32 real heads, ~92
# remote tokens per row); keyed by the number of rows. About 64 programs fill
# the GPU at one per SM, so only small batches split a row.
_CONFIGS = (
    (
        16,
        RemoteAttnConfig(
            block_h=16, block_n=64, max_splits=2, num_warps=8, num_stages=1
        ),
    ),
    (
        1 << 30,
        RemoteAttnConfig(
            block_h=16, block_n=64, max_splits=1, num_warps=8, num_stages=1
        ),
    ),
)


def remote_attn_config(num_tokens: int) -> RemoteAttnConfig:
    for max_tokens, config in _CONFIGS:
        if num_tokens <= max_tokens:
            return config
    raise AssertionError("unreachable")


def supports(num_heads: int, staging_cache: torch.Tensor) -> bool:
    """Whether the kernel handles this layer's heads and staging layout."""
    return (
        num_heads % 16 == 0
        and staging_cache.dtype == torch.uint8
        and staging_cache.dim() == 3
        and staging_cache.shape[2] == TOKEN_BYTES
        and staging_cache.stride(2) == 1
        and staging_cache.stride(1) == TOKEN_BYTES
        and staging_cache.stride(0) % 4 == 0
        and staging_cache.data_ptr() % 16 == 0
    )


@triton.jit
def _remote_attn_merge_kernel(
    q_ptr,
    q_t,
    q_h,
    cache_ptr,
    page_stride,
    idx_ptr,
    idx_t,
    lens_ptr,
    lo_ptr,
    lo_t,
    lo_h,
    ll_ptr,
    ll_t,
    ll_h,
    out_ptr,
    out_t,
    out_h,
    part_o_ptr,
    part_ml_ptr,
    counter_ptr,
    sm_scale,
    PAGE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    S_MAX: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    t = tl.program_id(0)
    hb = tl.program_id(1)
    split = tl.program_id(2)
    n = tl.load(lens_ptr + t)
    tiles = tl.cdiv(n, BLOCK_N)
    active = tl.maximum(tl.minimum(tiles, S_MAX), 1)
    if split >= active:
        return
    per = tl.cdiv(tiles, active) * BLOCK_N
    lo_tok = split * per
    hi_tok = tl.minimum(n, lo_tok + per)

    heads = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    dn = tl.arange(0, 512)
    dr = tl.arange(0, 64)
    d4 = tl.arange(0, 4)
    q_row = q_ptr + t * q_t + heads[:, None] * q_h
    q_nope = tl.load(q_row + dn[None, :])
    q_rope = tl.load(q_row + 512 + dr[None, :])

    m_i = tl.full([BLOCK_H], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_H], tl.float32)
    acc = tl.zeros([BLOCK_H, 512], tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    for start in tl.range(lo_tok, hi_tok, BLOCK_N, num_stages=NUM_STAGES):
        offs = start + tl.arange(0, BLOCK_N)
        valid = offs < hi_tok
        idx = tl.load(idx_ptr + t * idx_t + offs, mask=valid, other=0)
        base = (idx // PAGE).to(tl.int64) * page_stride + (idx % PAGE) * 656
        kb = cache_ptr + base[:, None]
        k8 = tl.load(kb + dn[None, :], mask=valid[:, None], other=0)
        k8 = k8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        sc = tl.load(
            (kb + 512 + d4[None, :] * 4).to(tl.pointer_type(tl.float32)),
            mask=valid[:, None],
            other=0.0,
        )
        k = tl.reshape(
            tl.reshape(k8, (BLOCK_N, 4, 128)) * sc[:, :, None], (BLOCK_N, 512)
        ).to(tl.bfloat16)
        kr = tl.load(
            (kb + 528 + dr[None, :] * 2).to(tl.pointer_type(tl.bfloat16)),
            mask=valid[:, None],
            other=0.0,
        )
        s = tl.dot(q_nope, tl.trans(k)) + tl.dot(q_rope, tl.trans(kr))
        s = tl.where(valid[None, :], s * qk_scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(s - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), k)
        m_i = m_new

    if active > 1:
        # Unnormalized partial per split; the split arriving last combines.
        group = t * tl.num_programs(1) + hb
        rows_h = tl.arange(0, BLOCK_H)
        base_p = (group * S_MAX + split) * BLOCK_H
        tl.store(part_o_ptr + (base_p + rows_h)[:, None] * 512 + dn[None, :], acc)
        tl.store(part_ml_ptr + (base_p + rows_h) * 2, m_i)
        tl.store(part_ml_ptr + (base_p + rows_h) * 2 + 1, l_i)
        tl.debug_barrier()
        arrived = tl.atomic_add(counter_ptr + group, 1, sem="acq_rel", scope="gpu")
        if arrived != active - 1:
            return
        tl.atomic_xchg(counter_ptr + group, 0, sem="relaxed", scope="gpu")
        m_i = tl.full([BLOCK_H], float("-inf"), tl.float32)
        for s_idx in range(0, active):
            ps = (group * S_MAX + s_idx) * BLOCK_H
            m_s = tl.load(part_ml_ptr + (ps + rows_h) * 2, cache_modifier=".cg")
            m_i = tl.maximum(m_i, m_s)
        m_safe_all = tl.where(m_i == float("-inf"), 0.0, m_i)
        l_i = tl.zeros([BLOCK_H], tl.float32)
        acc = tl.zeros([BLOCK_H, 512], tl.float32)
        for s_idx in range(0, active):
            ps = (group * S_MAX + s_idx) * BLOCK_H
            m_s = tl.load(part_ml_ptr + (ps + rows_h) * 2, cache_modifier=".cg")
            w = tl.exp2(m_s - m_safe_all)
            l_i += w * tl.load(
                part_ml_ptr + (ps + rows_h) * 2 + 1, cache_modifier=".cg"
            )
            acc += w[:, None] * tl.load(
                part_o_ptr + (ps + rows_h)[:, None] * 512 + dn[None, :],
                cache_modifier=".cg",
            )

    # Remote (out, lse), lse in natural log and -inf for an empty row, then
    # the merge of fused_merge_and_sink.
    has = l_i > 0
    lse_r = tl.where(
        has,
        (m_i + tl.log2(tl.where(has, l_i, 1.0))) * 0.6931471805599453,
        float("-inf"),
    )
    o_r = acc / tl.where(has, l_i, 1.0)[:, None]
    ll = tl.load(ll_ptr + t * ll_t + heads * ll_h)
    ll = tl.where((ll == float("inf")) | (ll == float("-inf")), float("-inf"), ll)
    max_lse = tl.maximum(ll, lse_r)
    both_inf = max_lse == float("-inf")
    p_se = tl.exp(ll - max_lse)
    s_se = tl.exp(lse_r - max_lse)
    out_se = p_se + s_se
    lo = tl.load(lo_ptr + t * lo_t + heads[:, None] * lo_h + dn[None, :]).to(tl.float32)
    merged = tl.where(
        both_inf[:, None],
        lo,
        lo * tl.math.div_rn(p_se, out_se)[:, None]
        + o_r * tl.math.div_rn(s_se, out_se)[:, None],
    )
    tl.store(
        out_ptr + t * out_t + heads[:, None] * out_h + dn[None, :],
        merged.to(out_ptr.dtype.element_ty),
    )


_scratch: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def remote_attn_scratch(
    device: torch.device, num_tokens: int, num_heads: int, config: RemoteAttnConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(partial outputs, partial (m, l), arrival counters) for a shape.

    Every layer shares them: the layers run one after another on one stream,
    and the counters are back at zero when a launch ends.
    """
    groups = num_tokens * (num_heads // config.block_h)
    key = (device, groups, config.max_splits, config.block_h)
    scratch = _scratch.get(key)
    if scratch is None:
        rows = groups * config.max_splits * config.block_h
        scratch = (
            torch.empty((rows, NOPE_DIM), dtype=torch.float32, device=device),
            torch.empty((rows, 2), dtype=torch.float32, device=device),
            torch.zeros(groups, dtype=torch.int32, device=device),
        )
        _scratch[key] = scratch
    return scratch


def remote_attn_merge(
    q: torch.Tensor,
    staging_cache: torch.Tensor,
    remote_indices: torch.Tensor,
    remote_lens: torch.Tensor,
    local_out: torch.Tensor,
    local_lse: torch.Tensor,
    out: torch.Tensor,
    softmax_scale: float,
    num_heads: int,
    config: RemoteAttnConfig | None = None,
) -> None:
    """Attend each row's staged tokens and merge with the local pass.

    ``q`` is ``[tokens, 1, padded_heads, 576]`` bf16; ``staging_cache`` the
    ``[slots, page, 656]`` uint8 staging arena; ``remote_indices`` the
    ``[tokens, width]`` (or ``[tokens, 1, width]``) left-compacted staging
    token indices with ``remote_lens`` valid each; ``local_out`` and ``out``
    are ``[tokens, 1, padded_heads, 512]`` and ``local_lse`` is
    ``[tokens, padded_heads, 1]`` (FlashMLA's outputs). Writes heads
    ``[0, num_heads)`` of ``out``.
    """
    num_tokens = q.shape[0]
    if num_tokens == 0:
        return
    config = config or remote_attn_config(num_tokens)
    indices = remote_indices.reshape(num_tokens, -1)
    part_o, part_ml, counter = remote_attn_scratch(
        q.device, num_tokens, num_heads, config
    )
    grid = (num_tokens, num_heads // config.block_h, config.max_splits)
    _remote_attn_merge_kernel[grid](
        q,
        q.stride(0),
        q.stride(2),
        staging_cache,
        staging_cache.stride(0),
        indices,
        indices.stride(0),
        remote_lens,
        local_out,
        local_out.stride(0),
        local_out.stride(2),
        local_lse,
        local_lse.stride(0),
        local_lse.stride(1),
        out,
        out.stride(0),
        out.stride(2),
        part_o,
        part_ml,
        counter,
        softmax_scale,
        PAGE=staging_cache.shape[1],
        BLOCK_H=config.block_h,
        BLOCK_N=config.block_n,
        S_MAX=config.max_splits,
        NUM_STAGES=config.num_stages,
        num_warps=config.num_warps,
    )
