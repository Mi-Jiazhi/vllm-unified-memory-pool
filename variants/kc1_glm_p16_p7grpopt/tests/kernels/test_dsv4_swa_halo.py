# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4 SWA prefill with VLLM_DSV4_SWA_HALO.

The step's K rows go to a token-ordered scratch buffer; only rows on
materialized blocks (window and checkpoint tails) are copied into the paged
cache, and the prefill gather reads rows before each chunk from the paged
cache and the chunk's own rows from the scratch. The gathered K must be
bitwise identical to the dense path, and the null block must stay untouched.
"""

import pytest
import torch

from vllm.models.deepseek_v4.common.ops import (
    copy_k_cache_rows,
    dequantize_and_gather_k_cache,
    dequantize_and_gather_k_cache_two_source,
    quantize_and_insert_k_cache,
    swa_scratch,
)
from vllm.utils.math_utils import cdiv

WINDOW = 128
BLOCK = 64
# One layer's SWA page as the model views it: [64, 584] uint8.
PAGE_BYTES = BLOCK * 584
# The packed layout's block stride is wider than one layer's page.
PACKED_STRIDE = 157248
OFFSET = 7

# (prefix tokens, chunk tokens): unaligned starts, chunks shorter than the
# window, a chunk from 0, a single token, an aligned chunk, a long prefix.
REQUESTS = [(0, 300), (37, 5), (1000, 513), (130, 1), (64, 64), (4100, 200)]


def _checkpoint_block(prefix: int, seq_len: int) -> int | None:
    """A block inside the chunk kept for a store checkpoint, if any."""
    block = (prefix + 2 * BLOCK) // BLOCK
    return block if (block + 1) * BLOCK < seq_len - WINDOW else None


def _materialized(prefix: int, seq_len: int) -> set[int]:
    def tail(end: int) -> set[int]:
        if end == 0:
            return set()
        return set(range(max(0, end - WINDOW + 1) // BLOCK, cdiv(end, BLOCK)))

    blocks = tail(prefix) | tail(seq_len)
    checkpoint = _checkpoint_block(prefix, seq_len)
    if checkpoint is not None:
        blocks.add(checkpoint)
    return blocks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_swa_halo_gather_matches_dense_cache():
    device = torch.device("cuda")
    torch.manual_seed(0)
    seq_lens_list = [p + q for p, q in REQUESTS]
    max_blocks = max(cdiv(s, BLOCK) for s in seq_lens_list)
    num_reqs = len(REQUESTS)

    # Dense block ids; block 0 is the null block.
    dense_table = torch.zeros((num_reqs, max_blocks), dtype=torch.int32)
    next_block = 1
    for r, seq_len in enumerate(seq_lens_list):
        n = cdiv(seq_len, BLOCK)
        dense_table[r, :n] = torch.arange(next_block, next_block + n)
        next_block += n
    halo_table = dense_table.clone()
    for r, (prefix, q) in enumerate(REQUESTS):
        keep = _materialized(prefix, prefix + q)
        for b in range(cdiv(prefix + q, BLOCK)):
            if b not in keep:
                halo_table[r, b] = 0

    k_rows = [
        torch.randn(s, 512, dtype=torch.bfloat16, device=device) for s in seq_lens_list
    ]

    def slots(table: torch.Tensor, r: int, positions: range) -> list[int]:
        out = []
        for pos in positions:
            block = int(table[r, pos // BLOCK])
            out.append(block * BLOCK + pos % BLOCK if block else -1)
        return out

    def new_cache() -> torch.Tensor:
        backing = torch.full(
            (next_block, PACKED_STRIDE), 0xFF, dtype=torch.uint8, device=device
        )
        return backing[:, :PAGE_BYTES].view(next_block, BLOCK, 584)

    # Dense reference: every row of every position written.
    dense = new_cache()
    for r, seq_len in enumerate(seq_lens_list):
        mapping = torch.tensor(
            slots(dense_table, r, range(seq_len)), dtype=torch.int64, device=device
        )
        quantize_and_insert_k_cache(k_rows[r], dense, mapping)

    # Halo: earlier chunks left only their materialized rows; this step's rows
    # go to the scratch and are copied where the paged block is real.
    halo = new_cache()
    chunk_k, insert_slots = [], []
    for r, (prefix, q) in enumerate(REQUESTS):
        prior = torch.tensor(
            slots(halo_table, r, range(prefix)), dtype=torch.int64, device=device
        )
        quantize_and_insert_k_cache(k_rows[r][:prefix], halo, prior)
        chunk_k.append(k_rows[r][prefix:])
        insert_slots += slots(halo_table, r, range(prefix, prefix + q))
    chunk_k_all = torch.cat(chunk_k)
    num_tokens = chunk_k_all.shape[0]
    scratch, scratch_slots = swa_scratch(num_tokens, PAGE_BYTES, device)
    quantize_and_insert_k_cache(chunk_k_all, scratch, scratch_slots)
    insert_slot_mapping = torch.tensor(insert_slots, dtype=torch.int64, device=device)
    halo_2d = halo.view(halo.shape[0], -1)
    copy_k_cache_rows(scratch, halo_2d, insert_slot_mapping)

    assert bool((halo_2d[0] == 0xFF).all()), "the null block was written"
    dense_2d = dense.view(dense.shape[0], -1)
    for r, (prefix, q) in enumerate(REQUESTS):
        for pos in range(prefix + q):
            block = int(halo_table[r, pos // BLOCK])
            if not block:
                continue
            dense_block = int(dense_table[r, pos // BLOCK])
            assert block == dense_block
            p = pos % BLOCK
            assert torch.equal(
                halo_2d[block, p * 576 : (p + 1) * 576],
                dense_2d[block, p * 576 : (p + 1) * 576],
            )
            scale = BLOCK * 576 + p * 8
            assert torch.equal(
                halo_2d[block, scale : scale + 8], dense_2d[block, scale : scale + 8]
            )

    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=device)
    gather_lens = torch.tensor(
        [q + min(p, WINDOW - 1) for p, q in REQUESTS], dtype=torch.int32, device=device
    )
    query_start_loc = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor([q for _, q in REQUESTS]), 0)),
        dtype=torch.int32,
        device=device,
    )
    width = OFFSET + int(gather_lens.max())
    ref = torch.zeros((num_reqs, width, 512), dtype=torch.bfloat16, device=device)
    out = torch.zeros_like(ref)
    dequantize_and_gather_k_cache(
        ref,
        dense,
        seq_lens=seq_lens,
        gather_lens=gather_lens,
        block_table=dense_table.to(device),
        block_size=BLOCK,
        offset=OFFSET,
    )
    dequantize_and_gather_k_cache_two_source(
        out,
        halo_2d,
        scratch,
        seq_lens=seq_lens,
        gather_lens=gather_lens,
        query_start_loc=query_start_loc,
        block_table=halo_table.to(device),
        block_size=BLOCK,
        offset=OFFSET,
    )
    for r in range(num_reqs):
        n = int(gather_lens[r])
        assert torch.equal(
            out[r, OFFSET : OFFSET + n].view(torch.int16),
            ref[r, OFFSET : OFFSET + n].view(torch.int16),
        ), f"request {r} differs"


def _has_fused_insert() -> bool:
    return torch.cuda.is_available() and hasattr(
        torch.ops._C, "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert"
    )


@pytest.mark.skipif(not _has_fused_insert(), reason="needs the fused insert op")
def test_fused_insert_through_scratch_writes_the_same_rows():
    device = torch.device("cuda")
    torch.manual_seed(1)
    num_tokens, num_heads, padded_heads, num_blocks = 200, 8, 16, 12
    q = torch.randn(num_tokens, num_heads, 512, dtype=torch.bfloat16, device=device)
    kv = torch.randn(num_tokens, 512, dtype=torch.bfloat16, device=device)
    positions = torch.arange(1000, 1000 + num_tokens, device=device)
    cos_sin_cache = torch.randn(4096, 64, dtype=torch.float32, device=device)
    slot_mapping = (
        torch.randperm((num_blocks - 1) * BLOCK, device=device)[:num_tokens] + BLOCK
    )
    slot_mapping[::7] = -1
    insert = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert

    def cache() -> torch.Tensor:
        backing = torch.zeros(
            (num_blocks, PACKED_STRIDE), dtype=torch.uint8, device=device
        )
        return backing[:, :PAGE_BYTES]

    direct = cache()
    q_direct = insert(
        q, kv, direct, slot_mapping, positions, cos_sin_cache, padded_heads, 1e-6, BLOCK
    )
    via_scratch = cache()
    scratch, scratch_slots = swa_scratch(num_tokens, PAGE_BYTES, device)
    q_scratch = insert(
        q,
        kv,
        scratch,
        scratch_slots,
        positions,
        cos_sin_cache,
        padded_heads,
        1e-6,
        BLOCK,
    )
    copy_k_cache_rows(scratch, via_scratch, slot_mapping)

    assert torch.equal(q_direct.view(torch.int16), q_scratch.view(torch.int16))
    assert torch.equal(direct, via_scratch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_swa_scratch_is_reused_and_grows():
    device = torch.device("cuda")
    first, slots = swa_scratch(100, PAGE_BYTES, device)
    again, _ = swa_scratch(64, PAGE_BYTES, device)
    assert again.data_ptr() == first.data_ptr()
    assert torch.equal(slots.cpu(), torch.arange(100))
    bigger, slots = swa_scratch(first.shape[0] * BLOCK + 1, PAGE_BYTES, device)
    assert bigger.shape[0] * BLOCK >= first.shape[0] * BLOCK + 1
    assert slots.shape[0] == first.shape[0] * BLOCK + 1
