# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online LogSumExp draft/rejection sampling and TP batch-sharded helpers for V1."""

from __future__ import annotations

import torch
import torch.distributed as dist

from vllm.distributed.parallel_state import get_tp_group
from vllm.triton_utils import tl, triton

PLACEHOLDER_TOKEN_ID: tl.constexpr = -1
BLOCK_VOCAB: tl.constexpr = 4096


@triton.jit
def _gumbel_draft_stage1_kernel(
    logits_ptr,
    logits_stride,
    cache_ptr,
    cache_stride_0,
    cache_stride_1,
    req_row_ptr,
    temp_ptr,
    seed_ptr,
    local_max_ptr,
    local_argmax_ptr,
    local_stride,
    step_idx,
    vocab_size,
    NUM_BLOCKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_CACHE: tl.constexpr,
):
    req_i = tl.program_id(0)
    block_i = tl.program_id(1)
    cols = block_i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < vocab_size

    raw = tl.load(logits_ptr + req_i * logits_stride + cols, mask=mask, other=0.0)
    if HAS_CACHE:
        row = tl.load(req_row_ptr + req_i)
        if row >= 0:
            tl.store(
                cache_ptr + row * cache_stride_0 + step_idx * cache_stride_1 + cols,
                raw,
                mask=mask,
            )

    val = tl.where(mask, raw.to(tl.float32), float("-inf"))
    val = tl.where(val == val, val, float("-inf"))
    temp = tl.load(temp_ptr + req_i).to(tl.float32)
    if temp >= 1e-5:
        seed = tl.load(seed_ptr + req_i).to(tl.int32)
        u = tl.rand(seed, cols.to(tl.int32))
        u = tl.minimum(tl.maximum(u, 1e-7), 1.0 - 1e-7)
        gumbel = -tl.log(-tl.log(u))
        val = val / temp + gumbel

    b_max = tl.max(val, axis=0)
    b_argmax = block_i * BLOCK_SIZE + tl.argmax(val, axis=0)
    tl.store(local_max_ptr + req_i * local_stride + block_i, b_max)
    tl.store(local_argmax_ptr + req_i * local_stride + block_i, b_argmax)


@triton.jit
def _argmax_stage2_kernel(
    local_max_ptr,
    local_argmax_ptr,
    local_stride,
    out_token_ptr,
    num_blocks,
    PADDED_NUM_BLOCKS: tl.constexpr,
):
    req_i = tl.program_id(0)
    blocks = tl.arange(0, PADDED_NUM_BLOCKS)
    mask = blocks < num_blocks
    m = tl.load(local_max_ptr + req_i * local_stride + blocks, mask=mask, other=float("-inf"))
    m = tl.where(m == m, m, float("-inf"))
    best_b = tl.argmax(m, axis=0)
    tok = tl.load(local_argmax_ptr + req_i * local_stride + best_b)
    tl.store(out_token_ptr + req_i, tok)


def sample_draft_logits_and_cache(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    seed_offset: int,
    cache_buf: torch.Tensor | None = None,
    req_rows: torch.Tensor | None = None,
    step_idx: int = 0,
) -> torch.Tensor:
    """Sample draft tokens via Triton Gumbel-Max and cache pre-temp BF16 logits."""
    num_reqs, vocab_size = logits.shape
    if num_reqs == 0:
        return torch.empty((0,), dtype=torch.int64, device=logits.device)

    num_blocks = triton.cdiv(vocab_size, BLOCK_VOCAB)
    padded_blocks = triton.next_power_of_2(num_blocks)
    local_max = torch.empty((num_reqs, num_blocks), dtype=torch.float32, device=logits.device)
    local_argmax = torch.empty((num_reqs, num_blocks), dtype=torch.int64, device=logits.device)
    out_tokens = torch.empty((num_reqs,), dtype=torch.int64, device=logits.device)

    seeds = torch.arange(num_reqs, dtype=torch.int64, device=logits.device) + int(seed_offset)
    has_cache = cache_buf is not None and req_rows is not None
    _gumbel_draft_stage1_kernel[(num_reqs, num_blocks)](
        logits,
        logits.stride(0),
        cache_buf if has_cache else logits,
        cache_buf.stride(0) if has_cache else 0,
        cache_buf.stride(1) if has_cache else 0,
        req_rows if has_cache else seeds,
        temperature,
        seeds,
        local_max,
        local_argmax,
        local_max.stride(0),
        step_idx,
        vocab_size,
        NUM_BLOCKS=num_blocks,
        BLOCK_SIZE=BLOCK_VOCAB,
        HAS_CACHE=has_cache,
    )
    _argmax_stage2_kernel[(num_reqs,)](
        local_max,
        local_argmax,
        local_max.stride(0),
        out_tokens,
        num_blocks,
        PADDED_NUM_BLOCKS=padded_blocks,
    )
    return out_tokens


@triton.jit
def _rejection_stats_kernel(
    target_logits_ptr,
    target_stride,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    req_draft_row_ptr,
    logit_to_req_ptr,
    logit_to_step_ptr,
    temp_ptr,
    t_max_ptr,
    t_sumexp_ptr,
    t_argmax_ptr,
    d_max_ptr,
    d_sumexp_ptr,
    stats_stride,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    HAS_DRAFT_BUF: tl.constexpr,
):
    logit_idx = tl.program_id(0)
    block_i = tl.program_id(1)
    req_i = tl.load(logit_to_req_ptr + logit_idx)
    temp = tl.load(temp_ptr + req_i).to(tl.float32)

    cols = block_i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < vocab_size

    t_val = tl.load(target_logits_ptr + logit_idx * target_stride + cols, mask=mask, other=float("-inf")).to(tl.float32)
    t_val = tl.where(mask & (t_val == t_val), t_val, float("-inf"))
    if temp >= 1e-5:
        t_val = t_val / temp

    t_m = tl.max(t_val, axis=0)
    t_se = tl.where(t_m > float("-inf"), tl.sum(tl.exp(t_val - t_m), axis=0), 0.0)
    t_am = block_i * BLOCK_SIZE + tl.argmax(t_val, axis=0)

    tl.store(t_max_ptr + logit_idx * stats_stride + block_i, t_m)
    tl.store(t_sumexp_ptr + logit_idx * stats_stride + block_i, t_se)
    tl.store(t_argmax_ptr + logit_idx * stats_stride + block_i, t_am)

    if HAS_DRAFT_BUF and temp >= 1e-5:
        row = tl.load(req_draft_row_ptr + req_i)
        if row >= 0:
            step = tl.load(logit_to_step_ptr + logit_idx)
            d_val = tl.load(
                draft_logits_ptr + row * draft_stride_0 + step * draft_stride_1 + cols,
                mask=mask,
                other=float("-inf"),
            ).to(tl.float32)
            d_val = tl.where(mask & (d_val == d_val), d_val / temp, float("-inf"))
            d_m = tl.max(d_val, axis=0)
            d_se = tl.where(d_m > float("-inf"), tl.sum(tl.exp(d_val - d_m), axis=0), 0.0)
            tl.store(d_max_ptr + logit_idx * stats_stride + block_i, d_m)
            tl.store(d_sumexp_ptr + logit_idx * stats_stride + block_i, d_se)


@triton.jit
def _reduce_lse(max_ptr, sumexp_ptr, stride, idx, num_blocks, PADDED_NUM_BLOCKS: tl.constexpr):
    blocks = tl.arange(0, PADDED_NUM_BLOCKS)
    mask = blocks < num_blocks
    m = tl.load(max_ptr + idx * stride + blocks, mask=mask, other=float("-inf"))
    se = tl.load(sumexp_ptr + idx * stride + blocks, mask=mask, other=0.0)
    g_max = tl.max(m, axis=0)
    g_lse = g_max + tl.log(tl.sum(se * tl.exp(m - g_max), axis=0))
    return g_lse


@triton.jit
def _rejection_decide_kernel(
    target_logits_ptr,
    target_stride,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    req_draft_row_ptr,
    cu_num_drafts_ptr,
    draft_token_ids_ptr,
    bonus_token_ids_ptr,
    temp_ptr,
    uniform_ptr,
    t_max_ptr,
    t_sumexp_ptr,
    t_argmax_ptr,
    d_max_ptr,
    d_sumexp_ptr,
    stats_stride,
    out_tokens_ptr,
    out_stride,
    rejected_step_ptr,
    rejected_t_lse_ptr,
    rejected_d_lse_ptr,
    rejected_t_argmax_ptr,
    num_blocks,
    PADDED_NUM_BLOCKS: tl.constexpr,
    HAS_DRAFT_BUF: tl.constexpr,
):
    req_i = tl.program_id(0)
    start = tl.load(cu_num_drafts_ptr + req_i)
    end = tl.load(cu_num_drafts_ptr + req_i + 1)
    num_drafts = end - start
    temp = tl.load(temp_ptr + req_i).to(tl.float32)
    row = tl.load(req_draft_row_ptr + req_i) if HAS_DRAFT_BUF else -1
    has_draft = HAS_DRAFT_BUF and (row >= 0)

    blocks = tl.arange(0, PADDED_NUM_BLOCKS)
    bmask = blocks < num_blocks

    accepted_all = True
    rej_step = -1
    rej_t_lse = 0.0
    rej_d_lse = 0.0
    rej_t_argmax = 0

    for s in range(num_drafts):
        if accepted_all:
            logit_idx = start + s
            draft_tok = tl.load(draft_token_ids_ptr + logit_idx)
            tm = tl.load(t_max_ptr + logit_idx * stats_stride + blocks, mask=bmask, other=float("-inf"))
            best_b = tl.argmax(tm, axis=0)
            t_argmax = tl.load(t_argmax_ptr + logit_idx * stats_stride + best_b)

            if temp < 1e-5:
                if draft_tok >= 0 and draft_tok == t_argmax:
                    tl.store(out_tokens_ptr + req_i * out_stride + s, draft_tok.to(tl.int32))
                else:
                    tl.store(out_tokens_ptr + req_i * out_stride + s, t_argmax.to(tl.int32))
                    accepted_all = False
            else:
                t_lse = _reduce_lse(t_max_ptr, t_sumexp_ptr, stats_stride, logit_idx, num_blocks, PADDED_NUM_BLOCKS)
                if draft_tok < 0:
                    accepted_all = False
                    rej_step = s
                    rej_t_lse = t_lse
                    rej_d_lse = 0.0
                    rej_t_argmax = t_argmax.to(tl.int32)
                else:
                    t_logit = tl.load(target_logits_ptr + logit_idx * target_stride + draft_tok).to(tl.float32) / temp
                    p_t = tl.exp(t_logit - t_lse)
                    if has_draft:
                        d_lse = _reduce_lse(d_max_ptr, d_sumexp_ptr, stats_stride, logit_idx, num_blocks, PADDED_NUM_BLOCKS)
                        d_logit = tl.load(draft_logits_ptr + row * draft_stride_0 + s * draft_stride_1 + draft_tok).to(tl.float32) / temp
                        p_d = tl.exp(d_logit - d_lse)
                    else:
                        d_lse = 0.0
                        p_d = 1.0
                    u = tl.load(uniform_ptr + logit_idx).to(tl.float32)
                    if u * p_d <= p_t:
                        tl.store(out_tokens_ptr + req_i * out_stride + s, draft_tok.to(tl.int32))
                    else:
                        accepted_all = False
                        rej_step = s
                        rej_t_lse = t_lse
                        rej_d_lse = d_lse
                        rej_t_argmax = t_argmax.to(tl.int32)

    if accepted_all:
        bonus_tok = tl.load(bonus_token_ids_ptr + req_i)
        tl.store(out_tokens_ptr + req_i * out_stride + num_drafts, bonus_tok.to(tl.int32))

    tl.store(rejected_step_ptr + req_i, rej_step)
    tl.store(rejected_t_lse_ptr + req_i, rej_t_lse)
    tl.store(rejected_d_lse_ptr + req_i, rej_d_lse)
    tl.store(rejected_t_argmax_ptr + req_i, rej_t_argmax)


@triton.jit
def _rejection_resample_stage1_kernel(
    target_logits_ptr,
    target_stride,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    req_draft_row_ptr,
    cu_num_drafts_ptr,
    draft_token_ids_ptr,
    temp_ptr,
    seed_ptr,
    rejected_step_ptr,
    rejected_t_lse_ptr,
    rejected_d_lse_ptr,
    local_max_ptr,
    local_argmax_ptr,
    local_stride,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    HAS_DRAFT_BUF: tl.constexpr,
):
    req_i = tl.program_id(0)
    rej_step = tl.load(rejected_step_ptr + req_i)
    if rej_step < 0:
        return

    block_i = tl.program_id(1)
    cols = block_i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < vocab_size

    temp = tl.load(temp_ptr + req_i).to(tl.float32)
    start = tl.load(cu_num_drafts_ptr + req_i)
    logit_idx = start + rej_step
    t_lse = tl.load(rejected_t_lse_ptr + req_i)
    t_val = tl.load(target_logits_ptr + logit_idx * target_stride + cols, mask=mask, other=float("-inf")).to(tl.float32) / temp
    p_t = tl.where(mask, tl.exp(t_val - t_lse), 0.0)

    row = tl.load(req_draft_row_ptr + req_i) if HAS_DRAFT_BUF else -1
    if HAS_DRAFT_BUF and row >= 0:
        d_lse = tl.load(rejected_d_lse_ptr + req_i)
        d_val = tl.load(
            draft_logits_ptr + row * draft_stride_0 + rej_step * draft_stride_1 + cols,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32) / temp
        p_d = tl.where(mask, tl.exp(d_val - d_lse), 0.0)
    else:
        draft_tok = tl.load(draft_token_ids_ptr + logit_idx)
        p_d = tl.where(mask & (cols == draft_tok), 1.0, 0.0)

    res = tl.maximum(p_t - p_d, 0.0)
    seed = tl.load(seed_ptr + req_i).to(tl.int32)
    u = tl.rand(seed, cols.to(tl.int32))
    u = tl.minimum(tl.maximum(u, 1e-7), 1.0 - 1e-7)
    gumbel = -tl.log(-tl.log(u))
    score = tl.where(res > 0.0, tl.log(res) + gumbel, float("-inf"))
    score = tl.where(score == score, score, float("-inf"))

    tl.store(local_max_ptr + req_i * local_stride + block_i, tl.max(score, axis=0))
    tl.store(local_argmax_ptr + req_i * local_stride + block_i, block_i * BLOCK_SIZE + tl.argmax(score, axis=0))


@triton.jit
def _rejection_resample_stage2_kernel(
    local_max_ptr,
    local_argmax_ptr,
    local_stride,
    rejected_step_ptr,
    rejected_t_argmax_ptr,
    out_tokens_ptr,
    out_stride,
    num_blocks,
    PADDED_NUM_BLOCKS: tl.constexpr,
):
    req_i = tl.program_id(0)
    rej_step = tl.load(rejected_step_ptr + req_i)
    if rej_step < 0:
        return
    blocks = tl.arange(0, PADDED_NUM_BLOCKS)
    mask = blocks < num_blocks
    m = tl.load(local_max_ptr + req_i * local_stride + blocks, mask=mask, other=float("-inf"))
    m = tl.where(m == m, m, float("-inf"))
    g_max = tl.max(m, axis=0)
    if g_max > float("-inf"):
        best_b = tl.argmax(m, axis=0)
        tok = tl.load(local_argmax_ptr + req_i * local_stride + best_b).to(tl.int32)
    else:
        tok = tl.load(rejected_t_argmax_ptr + req_i).to(tl.int32)
    tl.store(out_tokens_ptr + req_i * out_stride + rej_step, tok)


def online_rejection_sample(
    target_logits: torch.Tensor,
    draft_token_ids: torch.Tensor,
    cu_num_drafts: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    temperature: torch.Tensor,
    max_spec_len: int,
    draft_logits_buf: torch.Tensor | None = None,
    req_draft_row: torch.Tensor | None = None,
    uniform_samples: torch.Tensor | None = None,
    resample_seeds: torch.Tensor | None = None,
    logit_to_req: torch.Tensor | None = None,
    logit_to_step: torch.Tensor | None = None,
) -> torch.Tensor:
    """Online LogSumExp rejection sampling without materializing FP32 draft_probs."""
    num_reqs = bonus_token_ids.shape[0]
    device = target_logits.device
    out_tokens = torch.full(
        (num_reqs, max_spec_len + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )
    if num_reqs == 0:
        return out_tokens

    num_draft_logits, vocab_size = target_logits.shape
    if num_draft_logits == 0:
        out_tokens[:, 0] = bonus_token_ids.to(torch.int32)
        return out_tokens

    # Map each draft logit row to (req_i, step_i) without GPU->CPU sync!
    if logit_to_req is None or logit_to_step is None:
        if num_draft_logits == num_reqs * max_spec_len and max_spec_len > 0:
            idx = torch.arange(num_draft_logits, dtype=torch.int32, device=device)
            logit_to_req = idx // max_spec_len
            logit_to_step = idx % max_spec_len
        else:
            counts = cu_num_drafts[1:] - cu_num_drafts[:-1]
            logit_to_req = torch.repeat_interleave(
                torch.arange(num_reqs, dtype=torch.int32, device=device), counts
            )
            logit_to_step = (
                torch.arange(num_draft_logits, dtype=torch.int32, device=device)
                - cu_num_drafts[logit_to_req]
            )

    num_blocks = triton.cdiv(vocab_size, BLOCK_VOCAB)
    padded_blocks = triton.next_power_of_2(num_blocks)
    t_max = torch.empty((num_draft_logits, num_blocks), dtype=torch.float32, device=device)
    t_sumexp = torch.empty((num_draft_logits, num_blocks), dtype=torch.float32, device=device)
    t_argmax = torch.empty((num_draft_logits, num_blocks), dtype=torch.int64, device=device)

    has_draft_buf = draft_logits_buf is not None and req_draft_row is not None
    if has_draft_buf:
        d_max = torch.empty((num_draft_logits, num_blocks), dtype=torch.float32, device=device)
        d_sumexp = torch.empty((num_draft_logits, num_blocks), dtype=torch.float32, device=device)
    else:
        d_max = t_max
        d_sumexp = t_sumexp

    _rejection_stats_kernel[(num_draft_logits, num_blocks)](
        target_logits,
        target_logits.stride(0),
        draft_logits_buf if has_draft_buf else target_logits,
        draft_logits_buf.stride(0) if has_draft_buf else 0,
        draft_logits_buf.stride(1) if has_draft_buf else 0,
        req_draft_row if has_draft_buf else logit_to_req,
        logit_to_req,
        logit_to_step,
        temperature,
        t_max,
        t_sumexp,
        t_argmax,
        d_max,
        d_sumexp,
        t_max.stride(0),
        vocab_size,
        BLOCK_SIZE=BLOCK_VOCAB,
        HAS_DRAFT_BUF=has_draft_buf,
    )

    if uniform_samples is None:
        uniform_samples = torch.rand((num_draft_logits,), dtype=torch.float32, device=device)
    if resample_seeds is None:
        resample_seeds = torch.randint(
            0, 2**31 - 1, (num_reqs,), dtype=torch.int64, device=device
        )

    rejected_step = torch.empty((num_reqs,), dtype=torch.int32, device=device)
    rejected_t_lse = torch.empty((num_reqs,), dtype=torch.float32, device=device)
    rejected_d_lse = torch.empty((num_reqs,), dtype=torch.float32, device=device)
    rejected_t_argmax = torch.empty((num_reqs,), dtype=torch.int64, device=device)

    _rejection_decide_kernel[(num_reqs,)](
        target_logits,
        target_logits.stride(0),
        draft_logits_buf if has_draft_buf else target_logits,
        draft_logits_buf.stride(0) if has_draft_buf else 0,
        draft_logits_buf.stride(1) if has_draft_buf else 0,
        req_draft_row if has_draft_buf else logit_to_req,
        cu_num_drafts,
        draft_token_ids,
        bonus_token_ids,
        temperature,
        uniform_samples,
        t_max,
        t_sumexp,
        t_argmax,
        d_max,
        d_sumexp,
        t_max.stride(0),
        out_tokens,
        out_tokens.stride(0),
        rejected_step,
        rejected_t_lse,
        rejected_d_lse,
        rejected_t_argmax,
        num_blocks,
        PADDED_NUM_BLOCKS=padded_blocks,
        HAS_DRAFT_BUF=has_draft_buf,
    )

    res_max = torch.empty((num_reqs, num_blocks), dtype=torch.float32, device=device)
    res_argmax = torch.empty((num_reqs, num_blocks), dtype=torch.int64, device=device)
    _rejection_resample_stage1_kernel[(num_reqs, num_blocks)](
        target_logits,
        target_logits.stride(0),
        draft_logits_buf if has_draft_buf else target_logits,
        draft_logits_buf.stride(0) if has_draft_buf else 0,
        draft_logits_buf.stride(1) if has_draft_buf else 0,
        req_draft_row if has_draft_buf else logit_to_req,
        cu_num_drafts,
        draft_token_ids,
        temperature,
        resample_seeds,
        rejected_step,
        rejected_t_lse,
        rejected_d_lse,
        res_max,
        res_argmax,
        res_max.stride(0),
        vocab_size,
        BLOCK_SIZE=BLOCK_VOCAB,
        HAS_DRAFT_BUF=has_draft_buf,
    )
    _rejection_resample_stage2_kernel[(num_reqs,)](
        res_max,
        res_argmax,
        res_max.stride(0),
        rejected_step,
        rejected_t_argmax,
        out_tokens,
        out_tokens.stride(0),
        num_blocks,
        PADDED_NUM_BLOCKS=padded_blocks,
    )
    return out_tokens


def all_to_all_vocab_logits(
    local_vocab_logits: torch.Tensor,
    num_logits_per_rank: list[int],
    org_vocab_size: int,
) -> torch.Tensor:
    """Exchange [N_local, V_shard] logits for owner `dst` using ncclReduce to root=dst
    or single collective all_gather. Here local_vocab_logits has shape [N_total, V_shard]
    sorted by owner rank!
    """
    from vllm.distributed.communication_op import tensor_model_parallel_all_gather

    tp_group = get_tp_group()
    tp_size = tp_group.world_size
    tp_rank = tp_group.rank_in_group
    num_local = num_logits_per_rank[tp_rank]
    v_shard = local_vocab_logits.shape[1]
    max_rows = max(num_logits_per_rank)
    if max_rows == 0:
        return torch.empty(
            (0, org_vocab_size),
            dtype=local_vocab_logits.dtype,
            device=local_vocab_logits.device,
        )

    if len(set(num_logits_per_rank)) == 1:
        padded_send = local_vocab_logits.contiguous().view(tp_size, max_rows, v_shard)
    else:
        padded_send = torch.empty(
            (tp_size, max_rows, v_shard),
            dtype=local_vocab_logits.dtype,
            device=local_vocab_logits.device,
        )
        s_off = 0
        for r, cnt in enumerate(num_logits_per_rank):
            if cnt > 0:
                padded_send[r, :cnt].copy_(local_vocab_logits[s_off : s_off + cnt])
            s_off += cnt

    gathered = tensor_model_parallel_all_gather(
        padded_send.view(tp_size * max_rows, v_shard), dim=-1
    ).view(tp_size, max_rows, tp_size * v_shard)

    if num_local == 0:
        return torch.empty(
            (0, org_vocab_size),
            dtype=local_vocab_logits.dtype,
            device=local_vocab_logits.device,
        )
    return gathered[tp_rank, :num_local, :org_vocab_size]
