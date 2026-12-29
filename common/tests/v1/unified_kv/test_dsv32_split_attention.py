# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split-attention parity for the DeepSeek V3.2 FlashMLA sparse decode layout.

V3.2 stores 656 B/token (512 fp8 NoPE + 4 fp32 scales + 64 bf16 RoPE) in
64-token pages and attends one main cache with token-granular top-k indices.
Unified KV runs that attention as a local pass over the resident pages plus a
remote pass over a staging copy of the missing pages, merged by LSE. Both index
sets are left-compacted with ``-1`` tails, and a pass may be entirely empty for
a token. The decode passes their valid counts as ``topk_length`` against one
plan made without lengths, which lets the kernel skip the tails.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

PAGE = 64
TOKEN_BYTES = 656
HEADS = 64
TOPK = 2048


def _flashmla():
    import vllm.v1.attention.ops.flashmla as fm

    ok, reason = fm.is_flashmla_sparse_supported()
    if not ok:
        pytest.skip(reason)
    return fm


def _fill_cache(num_blocks: int, device) -> torch.Tensor:
    from vllm import _custom_ops as ops

    cache = torch.zeros(
        (num_blocks, PAGE, TOKEN_BYTES), dtype=torch.uint8, device=device
    )
    num_tokens = num_blocks * PAGE
    kv_c = torch.randn(num_tokens, 512, dtype=torch.bfloat16, device=device)
    k_pe = torch.randn(num_tokens, 64, dtype=torch.bfloat16, device=device)
    slots = torch.arange(num_tokens, dtype=torch.int64, device=device)
    scale = torch.ones(1, dtype=torch.float32, device=device)
    ops.concat_and_cache_mla(kv_c, k_pe, cache, slots, "fp8_ds_mla", scale)
    return cache


def _attend(fm, q, cache, indices, sched_meta=None):
    """Attend ``indices``; with ``sched_meta`` (planned without lengths), pass
    their valid counts as ``topk_length``, as the split decode does."""
    lengths = None
    if sched_meta is not None and sched_meta.have_initialized:
        lengths = (indices >= 0).sum(-1).view(-1).to(torch.int32)
    return fm.flash_mla_with_kvcache(
        q=q,
        k_cache=cache.unsqueeze(-2),
        block_table=None,
        cache_seqlens=None,
        head_dim_v=512,
        tile_scheduler_metadata=sched_meta or fm.get_mla_metadata()[0],
        is_fp8_kvcache=True,
        indices=indices,
        softmax_scale=576**-0.5,
        topk_length=lengths,
    )


def _compact(rows: list[list[int]], device) -> torch.Tensor:
    out = torch.full((len(rows), 1, TOPK), -1, dtype=torch.int32)
    for i, row in enumerate(rows):
        if row:
            out[i, 0, : len(row)] = torch.tensor(row, dtype=torch.int32)
    return out.to(device)


@pytest.mark.parametrize("remote_fraction", [0.0, 0.03, 0.3, 1.0])
@pytest.mark.parametrize("lengths", [False, True])
def test_split_attention_matches_single_pass(remote_fraction: float, lengths: bool):
    fm = _flashmla()
    from vllm.v1.unified_kv.split_attention import fused_merge_and_sink

    torch.manual_seed(0)
    device = torch.device("cuda")
    num_blocks = 96
    num_tokens_q = 5
    cache = _fill_cache(num_blocks, device)
    q = torch.randn(num_tokens_q, 1, HEADS, 576, dtype=torch.bfloat16, device=device)

    total_slots = num_blocks * PAGE
    selected = []
    for i in range(num_tokens_q):
        count = TOPK if i % 2 == 0 else TOPK // 3
        selected.append(torch.randperm(total_slots)[:count].tolist())
    full_out, _ = _attend(fm, q, cache, _compact(selected, device))

    num_remote_pages = int(num_blocks * remote_fraction)
    remote_pages = set(torch.randperm(num_blocks)[:num_remote_pages].tolist())
    staging_page_of = {page: i for i, page in enumerate(sorted(remote_pages))}
    staging = torch.zeros(
        (max(1, len(staging_page_of)), PAGE, TOKEN_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    for page, slot in staging_page_of.items():
        staging[slot].copy_(cache[page])

    local_rows, remote_rows = [], []
    for row in selected:
        local_rows.append([s for s in row if s // PAGE not in remote_pages])
        remote_rows.append(
            [
                staging_page_of[s // PAGE] * PAGE + s % PAGE
                for s in row
                if s // PAGE in remote_pages
            ]
        )
    meta = None
    if lengths:
        meta = fm.get_mla_metadata()[0]
        _attend(fm, q, cache, _compact(selected, device), meta)
    local_out, local_lse = _attend(fm, q, cache, _compact(local_rows, device), meta)
    remote_out, remote_lse = _attend(
        fm, q, staging, _compact(remote_rows, device), meta
    )
    merged = fused_merge_and_sink(local_out, local_lse, remote_out, remote_lse, None)

    assert torch.isfinite(merged.float()).all()
    torch.testing.assert_close(merged.float(), full_out.float(), atol=2e-2, rtol=2e-2)


def test_empty_rows_merge_to_the_other_pass():
    fm = _flashmla()
    from vllm.v1.unified_kv.split_attention import fused_merge_and_sink

    torch.manual_seed(1)
    device = torch.device("cuda")
    cache = _fill_cache(16, device)
    q = torch.randn(2, 1, HEADS, 576, dtype=torch.bfloat16, device=device)
    rows = [list(range(0, 300)), list(range(200, 900))]
    present = _compact(rows, device)
    empty = _compact([[], []], device)
    ref, _ = _attend(fm, q, cache, present)
    out, lse = _attend(fm, q, cache, present)
    empty_out, empty_lse = _attend(fm, q, cache, empty)
    for merged in (
        fused_merge_and_sink(out, lse, empty_out, empty_lse, None),
        fused_merge_and_sink(empty_out, empty_lse, out, lse, None),
    ):
        assert torch.isfinite(merged.float()).all()
        torch.testing.assert_close(merged.float(), ref.float(), atol=1e-2, rtol=1e-2)
