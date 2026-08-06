# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel-level geometry tests for CSA storage pages 16/32 (Milestone 1.4b).

Page16 means the C4A main KV page holds 16 compressed tokens (64 original
tokens, ``MLAAttentionSpec.block_size=64``) and the derived C4A compressor
state page holds 1 fp32 state slot. These tests exercise the kernels with the
new geometries directly:

- ``save_partial_states`` with state block sizes 1/2/4.
- ``get_compressed_slot_mapping`` with storage block sizes 16/32/64.
- ``compute_global_topk_indices_and_lens`` local->global conversion.
- The fused C4 cutedsl compress->norm->rope->quant->paged-store kernel with
  (state block 4 — the production allocation-granularity floor — and KV
  storage block 16/32/64), including the per-token FP8 scale region at
  ``block_size * 576 + offset * 8``.
- ``dequantize_and_gather_k_cache`` round trip and page64-vs-page16 output
  equivalence.
"""

import math

import pytest
import torch

from vllm.models.deepseek_v4.common.ops import dequantize_and_gather_k_cache
from vllm.models.deepseek_v4.common.ops.cache_utils import (
    compute_global_topk_indices_and_lens,
)
from vllm.models.deepseek_v4.common.ops.save_partial_states import (
    save_partial_states,
)
from vllm.v1.attention.backends.mla.compressor_utils import (
    get_compressed_slot_mapping,
)

from tests.kernels.test_compressor_kv_cache import (
    _reference_kv_compress_norm_rope,
    _ue8m0_reference,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)

HEAD_DIM = 512
NOPE_DIM = 448
ROPE_DIM = 64
HEAD_BYTES = 584  # 448 fp8 + 128 bf16 + 8 ue8m0 scale
TOKEN_STRIDE = 576  # 448 + 128
SCALE_DIM = 8
FP8_MAX = 448.0
RMS_EPS = 1e-6
COMPRESS_RATIO = 4
# Derived C4A state block size per CSA storage page (Milestone 1.3/1.4b rule:
# max(4, main_page_bytes // 8192); the legacy granularity of 4 is the floor
# because smaller blocks explode shared-BlockPool admission demand).
STATE_BLOCK_BY_STORAGE_PAGE = {16: 4, 32: 4, 64: 4}


def _randperm_blocks(num_blocks: int, device: str) -> torch.Tensor:
    return torch.randperm(num_blocks, dtype=torch.int32, device=device)


# ── save_partial_states with derived state block sizes ──────────────────────


@pytest.mark.parametrize("state_block_size", [1, 2, 4])
def test_save_partial_states_state_block_geometry(state_block_size: int):
    device = "cuda"
    torch.manual_seed(11)
    coff = 2  # C4 overlap
    state_width = coff * HEAD_DIM  # 1024
    num_tokens = 2 * COMPRESS_RATIO * state_block_size + 3

    kv = torch.randn(num_tokens, state_width, dtype=torch.float32, device=device)
    score = torch.randn(num_tokens, state_width, dtype=torch.float32, device=device)
    ape = torch.randn(
        COMPRESS_RATIO, state_width, dtype=torch.float32, device=device
    )
    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)

    num_pages = (num_tokens + state_block_size - 1) // state_block_size
    state_cache = torch.zeros(
        num_pages, state_block_size, 2 * state_width, dtype=torch.float32, device=device
    )
    physical = _randperm_blocks(num_pages, device)
    block_table = physical.to(torch.int64)
    slot_mapping = block_table[positions // state_block_size] * state_block_size + (
        positions % state_block_size
    )

    save_partial_states(
        kv=kv,
        score=score,
        ape=ape,
        positions=positions,
        state_cache=state_cache,
        slot_mapping=slot_mapping,
        block_size=state_block_size,
        state_width=state_width,
        compress_ratio=COMPRESS_RATIO,
    )
    torch.accelerator.synchronize()

    for token_idx in range(num_tokens):
        pos = token_idx
        page = physical[pos // state_block_size].item()
        off = pos % state_block_size
        row = state_cache[page, off]
        expected_kv = kv[token_idx]
        expected_score = score[token_idx] + ape[pos % COMPRESS_RATIO]
        assert torch.equal(row[:state_width], expected_kv), (
            f"token {token_idx} kv_state mismatch at (page {page}, off {off})"
        )
        assert torch.equal(row[state_width:], expected_score), (
            f"token {token_idx} score_state mismatch at (page {page}, off {off})"
        )


# ── compressed slot mapping with storage pages 16/32/64 ─────────────────────


@pytest.mark.parametrize("storage_block_size", [16, 32, 64])
def test_compressed_slot_mapping_storage_pages(storage_block_size: int):
    """num_computed=240 + query_len=40: compressed positions 60..69.

    Every 4th original token produces one compressed slot; the mapping must
    use the storage block size for block-table translation.
    """
    device = "cuda"
    num_computed, query_len = 240, 40
    seq_len = num_computed + query_len
    num_tokens = query_len

    max_blocks = math.ceil(seq_len // COMPRESS_RATIO / storage_block_size) + 1
    block_table = _randperm_blocks(max_blocks, device).unsqueeze(0)
    query_start_loc = torch.tensor([0, query_len], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)

    slot_mapping = get_compressed_slot_mapping(
        num_tokens,
        query_start_loc,
        seq_lens,
        block_table,
        storage_block_size,
        COMPRESS_RATIO,
    )
    torch.accelerator.synchronize()

    expected = torch.full((num_tokens,), -1, dtype=torch.int64, device=device)
    for i in range(query_len):
        pos = num_computed + i
        if (pos + 1) % COMPRESS_RATIO == 0:
            compressed = pos // COMPRESS_RATIO
            block = block_table[0, compressed // storage_block_size].to(torch.int64)
            expected[i] = block * storage_block_size + compressed % storage_block_size
    assert torch.equal(slot_mapping, expected), (
        f"slot mapping mismatch for storage block {storage_block_size}"
    )


# ── local->global sparse index conversion ───────────────────────────────────


@pytest.mark.parametrize("block_size", [16, 32, 64])
def test_global_topk_indices_page_geometry(block_size: int):
    device = "cuda"
    torch.manual_seed(13)
    num_tokens, topk = 5, 37
    max_local = 3 * block_size + 5

    topk_indices = torch.randint(
        -1, max_local, (num_tokens, topk), dtype=torch.int32, device=device
    )
    # Guarantee some padding entries.
    topk_indices[:, -3:] = -1
    token_to_req = torch.tensor(
        [0, 0, 1, 1, 1], dtype=torch.int32, device=device
    )
    is_valid_token = torch.tensor(
        [True, True, False, True, True], dtype=torch.bool, device=device
    )
    max_blocks = (max_local + block_size - 1) // block_size
    block_table = torch.stack(
        [_randperm_blocks(max_blocks, device), _randperm_blocks(max_blocks, device)]
    )

    global_indices, topk_lens = compute_global_topk_indices_and_lens(
        topk_indices,
        token_to_req,
        block_table,
        block_size,
        is_valid_token,
    )
    torch.accelerator.synchronize()

    expected = torch.full_like(topk_indices, -1)
    expected_lens = torch.zeros(num_tokens, dtype=torch.int32)
    for t in range(num_tokens):
        req = token_to_req[t].item()
        count = 0
        for k in range(topk):
            local = topk_indices[t, k].item()
            if local >= 0:
                block = block_table[req, local // block_size].item()
                expected[t, k] = block * block_size + local % block_size
                count += 1
        if is_valid_token[t]:
            expected_lens[t] = count
    assert torch.equal(global_indices.cpu(), expected.cpu())
    assert torch.equal(topk_lens.cpu(), expected_lens)


# ── fused C4 paged store + gather round trip ────────────────────────────────


def _insert_c4_paged(
    state_cache: torch.Tensor,
    state_block_table: torch.Tensor,
    kv_block_table: torch.Tensor,
    num_tokens: int,
    kv_storage_block_size: int,
    rms_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the production fused C4 cutedsl paged store. Returns
    (k_cache, positions, kv_slot_mapping)."""
    from vllm.models.deepseek_v4.nvidia.ops.sparse_attn_compress_cutedsl import (
        fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl,
    )

    device = state_cache.device
    state_block_size = state_cache.shape[1]
    coff = 2
    num_kv_blocks = (num_tokens + kv_storage_block_size - 1) // kv_storage_block_size
    k_cache = torch.zeros(
        num_kv_blocks,
        kv_storage_block_size,
        HEAD_BYTES,
        dtype=torch.uint8,
        device=device,
    )

    positions = torch.arange(
        COMPRESS_RATIO - 1,
        COMPRESS_RATIO * num_tokens,
        COMPRESS_RATIO,
        dtype=torch.int64,
        device=device,
    )
    token_to_req = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    # State slots of the boundary tokens (used only for the >= 0 active check).
    state_slot_mapping = state_block_table[0, positions // state_block_size].to(
        torch.int64
    ) * state_block_size + (positions % state_block_size)
    # Global KV slot ids through the (randomized) KV block table.
    compressed_idx = torch.arange(num_tokens, dtype=torch.int64, device=device)
    kv_slot_mapping = kv_block_table[0, compressed_idx // kv_storage_block_size].to(
        torch.int64
    ) * kv_storage_block_size + (compressed_idx % kv_storage_block_size)

    fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl(
        state_cache,
        token_to_req,
        positions,
        state_slot_mapping,
        state_block_table,
        state_block_size,
        rms_weight,
        RMS_EPS,
        cos_sin_cache,
        k_cache,
        kv_slot_mapping,
        kv_storage_block_size,
        k_cache.stride(0),
        head_size=HEAD_DIM,
        state_width=coff * HEAD_DIM,
        rope_head_dim=ROPE_DIM,
        fp8_max=FP8_MAX,
        quant_block=64,
        token_stride=TOKEN_STRIDE,
        scale_dim=SCALE_DIM,
        compress_ratio=COMPRESS_RATIO,
        overlap=True,
        store_full_kv=False,
    )
    torch.accelerator.synchronize()
    return k_cache, positions, kv_slot_mapping


def _make_c4_inputs(
    num_tokens: int,
    state_block_size: int,
    kv_storage_block_size: int,
    seed: int,
):
    """Random state content + randomized state/KV block tables."""
    device = "cuda"
    torch.manual_seed(seed)
    coff = 2
    total_state = COMPRESS_RATIO * num_tokens
    num_state_pages = (total_state + state_block_size - 1) // state_block_size
    state_cache = torch.randn(
        num_state_pages,
        state_block_size,
        2 * coff * HEAD_DIM,
        dtype=torch.float32,
        device=device,
    )
    state_block_table = _randperm_blocks(num_state_pages, device).unsqueeze(0)

    num_kv_blocks = (num_tokens + kv_storage_block_size - 1) // kv_storage_block_size
    kv_block_table = _randperm_blocks(num_kv_blocks, device).unsqueeze(0)

    rms_weight = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=device)
    cos_sin_cache = torch.randn(
        total_state, ROPE_DIM, dtype=torch.float32, device=device
    )
    return state_cache, state_block_table, kv_block_table, rms_weight, cos_sin_cache


@pytest.mark.parametrize("storage_page_size", [16, 32, 64])
def test_c4_paged_insert_gather_roundtrip(storage_page_size: int):
    cutedsl = pytest.importorskip("cutlass")  # noqa: F841

    num_tokens = 3 * storage_page_size + 5  # crosses several KV pages
    state_block_size = STATE_BLOCK_BY_STORAGE_PAGE[storage_page_size]
    (
        state_cache,
        state_block_table,
        kv_block_table,
        rms_weight,
        cos_sin_cache,
    ) = _make_c4_inputs(num_tokens, state_block_size, storage_page_size, seed=17)

    k_cache, positions, _ = _insert_c4_paged(
        state_cache,
        state_block_table,
        kv_block_table,
        num_tokens,
        storage_page_size,
        rms_weight,
        cos_sin_cache,
    )

    # Reference compress->norm->rope result (bf16, 512-wide).
    reference = _reference_kv_compress_norm_rope(
        state_cache,
        state_block_table,
        positions,
        rms_weight,
        cos_sin_cache,
        COMPRESS_RATIO,
        1,
        rms_eps=RMS_EPS,
        return_full_cache=True,
    )

    # Gather back through the production gather with the same block table.
    out = torch.zeros(1, num_tokens, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    seq_lens = torch.tensor([num_tokens], dtype=torch.int32, device="cuda")
    dequantize_and_gather_k_cache(
        out,
        k_cache,
        seq_lens,
        None,
        kv_block_table,
        storage_page_size,
        offset=0,
    )
    torch.accelerator.synchronize()
    recovered = out[0]

    for t in range(num_tokens):
        # RoPE tail is stored as bf16: allow one bf16 ulp between the
        # kernel's fastmath rotation and the fp32 reference.
        rope_diff = (
            recovered[t, NOPE_DIM:].float() - reference[t, NOPE_DIM:].float()
        ).abs()
        assert rope_diff.max().item() <= 2e-3, (
            f"token {t} RoPE diff {rope_diff.max().item()} with storage "
            f"page {storage_page_size}"
        )
        # NoPE is UE8M0 FP8: worst-case error is 16 * scale.
        _, scales = _ue8m0_reference(
            reference[t, :NOPE_DIM].float(), 64, FP8_MAX
        )
        nope_diff = (
            recovered[t, :NOPE_DIM].float() - reference[t, :NOPE_DIM].float()
        ).abs()
        assert nope_diff.max().item() <= 16.0 * scales.max().item(), (
            f"token {t} NoPE diff {nope_diff.max().item()} exceeds FP8 "
            f"tolerance with storage page {storage_page_size}"
        )


@pytest.mark.parametrize("storage_page_size", [16, 32, 64])
def test_c4_paged_insert_scale_region(storage_page_size: int):
    """The per-token ue8m0 scale bytes must land at
    ``block_size * 576 + offset * 8`` inside each KV page."""
    cutedsl = pytest.importorskip("cutlass")  # noqa: F841

    num_tokens = 2 * storage_page_size + 3
    state_block_size = STATE_BLOCK_BY_STORAGE_PAGE[storage_page_size]
    (
        state_cache,
        state_block_table,
        kv_block_table,
        rms_weight,
        cos_sin_cache,
    ) = _make_c4_inputs(num_tokens, state_block_size, storage_page_size, seed=19)

    k_cache, positions, kv_slot_mapping = _insert_c4_paged(
        state_cache,
        state_block_table,
        kv_block_table,
        num_tokens,
        storage_page_size,
        rms_weight,
        cos_sin_cache,
    )
    reference = _reference_kv_compress_norm_rope(
        state_cache,
        state_block_table,
        positions,
        rms_weight,
        cos_sin_cache,
        COMPRESS_RATIO,
        1,
        rms_eps=RMS_EPS,
        return_full_cache=True,
    )

    for t in range(num_tokens):
        slot = kv_slot_mapping[t].item()
        page, off = slot // storage_page_size, slot % storage_page_size
        block = k_cache[page].view(-1)

        _, scales_ref = _ue8m0_reference(
            reference[t, :NOPE_DIM].float(), 64, FP8_MAX
        )
        # ue8m0 scale bytes: exponent + 127.
        scale_bytes = block[
            storage_page_size * TOKEN_STRIDE + off * SCALE_DIM : storage_page_size
            * TOKEN_STRIDE
            + off * SCALE_DIM
            + 7
        ]
        decoded_scales = torch.exp2(scale_bytes.float() - 127.0)
        assert torch.equal(decoded_scales, scales_ref), (
            f"token {t} scales {decoded_scales.tolist()} != "
            f"{scales_ref.tolist()} with storage page {storage_page_size}"
        )
        # FP8 values dequantized with the token's own scales match the
        # reference within FP8 tolerance (byte-exactness is not required:
        # tie rounding may differ from the PyTorch reference by one level).
        fp8_vals = (
            block[off * TOKEN_STRIDE : off * TOKEN_STRIDE + NOPE_DIM]
            .view(torch.float8_e4m3fn)
            .float()
        )
        dequant = fp8_vals * decoded_scales.repeat_interleave(64)
        nope_diff = (dequant - reference[t, :NOPE_DIM].float()).abs()
        assert nope_diff.max().item() <= 16.0 * scales_ref.max().item(), (
            f"token {t} NoPE dequant diff {nope_diff.max().item()} with "
            f"storage page {storage_page_size}"
        )
        # RoPE tail is bf16: allow one ulp of fastmath difference.
        rope_bytes = block[
            off * TOKEN_STRIDE + NOPE_DIM : off * TOKEN_STRIDE + TOKEN_STRIDE
        ]
        rope_diff = (
            rope_bytes.view(torch.bfloat16).float()
            - reference[t, NOPE_DIM:].float()
        ).abs()
        assert rope_diff.max().item() <= 2e-3, (
            f"token {t} RoPE diff {rope_diff.max().item()} with storage "
            f"page {storage_page_size}"
        )


def _layout_state_cache(
    flat_state: torch.Tensor,
    state_block_size: int,
    state_block_table: torch.Tensor,
) -> torch.Tensor:
    """Place ``flat_state[pos]`` at ``(block_table[0, pos//bs], pos%bs)``."""
    total_state, state_dim = flat_state.shape
    num_pages = state_block_table.shape[1]
    state_cache = torch.zeros(
        num_pages, state_block_size, state_dim, dtype=flat_state.dtype, device="cuda"
    )
    idx = torch.arange(total_state, device="cuda")
    pages = state_block_table[0, idx // state_block_size].to(torch.int64)
    state_cache[pages, idx % state_block_size] = flat_state
    return state_cache


def test_c4_paged_insert_page64_page16_equivalence():
    """Same logical state content inserted through the page64 and page16
    geometries must gather to byte-identical values."""
    cutedsl = pytest.importorskip("cutlass")  # noqa: F841

    num_tokens = 40  # 160 original tokens: 3 page16 KV pages, 1 page64 page
    device = "cuda"
    torch.manual_seed(23)
    total_state = COMPRESS_RATIO * num_tokens
    flat_state = torch.randn(total_state, 2 * 2 * HEAD_DIM, device=device)
    rms_weight = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=device)
    cos_sin_cache = torch.randn(total_state, ROPE_DIM, device=device)

    gathered = {}
    references = {}
    for storage_page_size in (64, 16):
        state_block_size = STATE_BLOCK_BY_STORAGE_PAGE[storage_page_size]
        num_state_pages = (total_state + state_block_size - 1) // state_block_size
        state_block_table = _randperm_blocks(num_state_pages, device).unsqueeze(0)
        state_cache = _layout_state_cache(
            flat_state, state_block_size, state_block_table
        )
        num_kv_blocks = (num_tokens + storage_page_size - 1) // storage_page_size
        kv_block_table = _randperm_blocks(num_kv_blocks, device).unsqueeze(0)

        k_cache, positions, _ = _insert_c4_paged(
            state_cache,
            state_block_table,
            kv_block_table,
            num_tokens,
            storage_page_size,
            rms_weight,
            cos_sin_cache,
        )
        out = torch.zeros(1, num_tokens, HEAD_DIM, dtype=torch.bfloat16, device=device)
        seq_lens = torch.tensor([num_tokens], dtype=torch.int32, device=device)
        dequantize_and_gather_k_cache(
            out, k_cache, seq_lens, None, kv_block_table, storage_page_size, offset=0
        )
        torch.accelerator.synchronize()
        gathered[storage_page_size] = out[0]
        references[storage_page_size] = _reference_kv_compress_norm_rope(
            state_cache,
            state_block_table,
            positions,
            rms_weight,
            cos_sin_cache,
            COMPRESS_RATIO,
            1,
            rms_eps=RMS_EPS,
            return_full_cache=True,
        )

    torch.testing.assert_close(gathered[64], gathered[16], rtol=0, atol=0)
    torch.testing.assert_close(references[64], references[16], rtol=0, atol=0)
