# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Parity tests: triton split kernels vs their eager references."""

import random

import pytest
import torch

from vllm.v1.unified_kv.miss_detection import _detect_split_core
from vllm.v1.unified_kv.split_attention import (
    UNSELECTED_SLOT,
    compact_selected_slots,
)
from vllm.v1.unified_kv.split_triton_kernels import (
    detect_split_triton,
    mask_compact_triton,
    merge_sink_triton,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

BLOCK = 16


@pytest.fixture(autouse=True)
def _device():
    torch.accelerator.set_device_index(0)


def _random_case(rng, num_tokens, width, max_pages):
    flat = torch.randint(
        -2, max_pages * BLOCK, (num_tokens, width), dtype=torch.int32
    ).clamp(max=max_pages * BLOCK - 1)
    rows = torch.randint(-1, 97, (num_tokens, max_pages), dtype=torch.int32)
    return flat.cuda(), rows.cuda()


def test_detect_split_triton_matches_eager():
    rng = random.Random(20260814)
    for _ in range(50):
        num_tokens = rng.randint(1, 16)
        width = rng.choice([1, 4, 8, 32, 100, 1024, 2048])
        max_pages = rng.randint(1, 32)
        flat, rows = _random_case(rng, num_tokens, width, max_pages)
        expected = _detect_split_core(flat, rows, BLOCK)
        actual = detect_split_triton(flat, rows, BLOCK)
        for exp, act in zip(expected, actual, strict=True):
            assert torch.equal(exp, act), f"width={width} max_pages={max_pages}"


def test_detect_split_triton_edge_cases():
    # All padding.
    flat = torch.full((3, 8), UNSELECTED_SLOT, dtype=torch.int32).cuda()
    rows = torch.zeros(3, 4, dtype=torch.int32).cuda()
    for exp, act in zip(
        _detect_split_core(flat, rows, BLOCK),
        detect_split_triton(flat, rows, BLOCK),
        strict=True,
    ):
        assert torch.equal(exp, act)
    # All remote / all local.
    for block_value in (-1, 5):
        flat = torch.arange(8, dtype=torch.int32).reshape(1, 8).cuda()
        rows = torch.full((1, 4), block_value, dtype=torch.int32).cuda()
        for exp, act in zip(
            _detect_split_core(flat, rows, BLOCK),
            detect_split_triton(flat, rows, BLOCK),
            strict=True,
        ):
            assert torch.equal(exp, act)


def _eager_mask_compact(topk, is_remote):
    masked = torch.where(is_remote, UNSELECTED_SLOT, topk)
    return compact_selected_slots(masked)


def test_mask_compact_triton_matches_eager():
    rng = random.Random(20260814)
    for _ in range(50):
        num_tokens = rng.randint(1, 16)
        width = rng.choice([1, 4, 8, 32, 100, 1024, 2048])
        topk = torch.randint(
            -1, 5000, (num_tokens, width), dtype=torch.int32
        ).cuda()
        is_remote = torch.rand(num_tokens, width).cuda() < 0.5
        expected, expected_lens = _eager_mask_compact(topk, is_remote)
        actual, actual_lens = mask_compact_triton(topk, is_remote)
        assert torch.equal(expected, actual), f"width={width}"
        assert torch.equal(expected_lens, actual_lens), f"width={width}"


def test_mask_compact_triton_edge_cases():
    for fill in (UNSELECTED_SLOT, 7):
        topk = torch.full((2, 16), fill, dtype=torch.int32).cuda()
        for mask_value in (False, True):
            is_remote = torch.full((2, 16), mask_value, dtype=torch.bool).cuda()
            expected, expected_lens = _eager_mask_compact(topk, is_remote)
            actual, actual_lens = mask_compact_triton(topk, is_remote)
            assert torch.equal(expected, actual)
            assert torch.equal(expected_lens, actual_lens)


def _eager_merge_sink(local_out, local_lse, remote_out, remote_lse, attn_sink):
    from vllm.v1.unified_kv.split_attention import (
        apply_attn_sink,
        merge_split_attention,
    )

    merged, merged_lse = merge_split_attention(
        local_out, local_lse, remote_out, remote_lse
    )
    return apply_attn_sink(merged, merged_lse, attn_sink)


def _merge_case(rng, b, s_q, h, d, both_inf_rows=()):
    local_out = torch.randn(b, s_q, h, d, dtype=torch.bfloat16)
    remote_out = torch.randn(b, s_q, h, d, dtype=torch.bfloat16)
    local_lse = torch.randn(b, h, s_q, dtype=torch.float32) * 5
    remote_lse = torch.randn(b, h, s_q, dtype=torch.float32) * 5
    for row in both_inf_rows:
        local_lse[row] = float("-inf")
        remote_lse[row] = float("-inf")
    # A few one-sided -inf entries: only one pass contributed pages.
    for _ in range(b // 2 + 1):
        i, j = rng.randrange(b), rng.randrange(h)
        (local_lse if rng.random() < 0.5 else remote_lse)[i, j] = float("-inf")
    sink = torch.randn(h, dtype=torch.float32)
    return (
        local_out.cuda(),
        local_lse.cuda(),
        remote_out.cuda(),
        remote_lse.cuda(),
        sink.cuda(),
    )


def test_merge_sink_triton_matches_eager():
    rng = random.Random(20260815)
    for _ in range(40):
        b = rng.randint(1, 8)
        s_q = rng.choice([1, 1, 1, 2])
        h = rng.choice([1, 4, 32])
        d = rng.choice([64, 512])
        both_inf = [rng.randrange(b)] if rng.random() < 0.5 and b > 0 else []
        args = _merge_case(rng, b, s_q, h, d, both_inf)
        use_sink = rng.random() < 0.8
        expected = _eager_merge_sink(*args[:4], args[4] if use_sink else None)
        actual = merge_sink_triton(*args[:4], args[4] if use_sink else None)
        assert torch.equal(expected, actual), (
            f"b={b} s_q={s_q} h={h} d={d} both_inf={both_inf} sink={use_sink}"
        )


def test_merge_sink_triton_sink_minus_inf():
    # Pre-weight-loading sink is -inf, a no-op for rows with a finite lse.
    rng = random.Random(7)
    args = _merge_case(rng, 4, 1, 8, 128)
    sink = torch.full((8,), float("-inf"), device="cuda")
    expected = _eager_merge_sink(*args[:4], sink)
    actual = merge_sink_triton(*args[:4], sink)
    # Rows with finite lse: exactly the merged values. Rows where both lse
    # are -inf go NaN in the eager path too; compare only finite rows.
    finite = torch.isfinite(expected.float()).all(dim=-1)
    assert torch.equal(expected[finite], actual[finite])


def test_merge_sink_triton_noncontiguous():
    # Production feeds unpadded buffer slices; strides must be honored.
    rng = random.Random(11)
    b, s_q, h, d = 6, 1, 8, 128
    local_out = torch.randn(b + 3, s_q, h, d, dtype=torch.bfloat16).cuda()[:b]
    remote_out = torch.randn(b + 3, s_q, h, d, dtype=torch.bfloat16).cuda()[2 : b + 2]
    local_lse = torch.randn(b + 3, h, s_q, dtype=torch.float32).cuda()[1 : b + 1]
    remote_lse = torch.randn(b + 3, h, s_q, dtype=torch.float32).cuda()[:b]
    sink = torch.randn(h, dtype=torch.float32).cuda()
    expected = _eager_merge_sink(local_out, local_lse, remote_out, remote_lse, sink)
    actual = merge_sink_triton(local_out, local_lse, remote_out, remote_lse, sink)
    assert torch.equal(expected, actual)


def test_mask_compact_global_triton_matches_chain():
    from vllm.models.deepseek_v4.common.ops import (
        compute_global_topk_indices_and_lens,
    )
    from vllm.v1.unified_kv.split_triton_kernels import mask_compact_global_triton

    rng = random.Random(20260816)
    for _ in range(50):
        num_tokens = rng.randint(1, 8)
        width = rng.choice([4, 32, 100, 512, 2048])
        max_pages = rng.randint(1, 64)
        topk = torch.randint(
            -2, max_pages * BLOCK, (num_tokens, width), dtype=torch.int32
        ).clamp(max=max_pages * BLOCK - 1)
        is_remote = torch.rand(num_tokens, width) < 0.4
        # Remote-mask only real (non-padding) selections sometimes.
        is_remote &= topk >= 0
        token_to_req = torch.randint(0, 4, (num_tokens,), dtype=torch.int32)
        block_table = torch.randint(0, 512, (4, max_pages + 2), dtype=torch.int32)
        is_valid = torch.rand(num_tokens) < 0.8
        topk, is_remote = topk.cuda(), is_remote.cuda()
        token_to_req, block_table, is_valid = (
            token_to_req.cuda(),
            block_table.cuda(),
            is_valid.cuda(),
        )

        compacted, _ = mask_compact_triton(topk, is_remote)
        exp_slots, exp_lens = compute_global_topk_indices_and_lens(
            compacted, token_to_req, block_table, BLOCK, is_valid
        )
        act_slots, act_lens = mask_compact_global_triton(
            topk, is_remote, token_to_req, block_table, BLOCK, is_valid
        )
        assert torch.equal(exp_slots, act_slots), f"width={width}"
        assert torch.equal(exp_lens, act_lens), f"width={width}"


def test_detect_compact_global_triton_matches_chain():
    from vllm.v1.unified_kv.split_triton_kernels import (
        detect_compact_global_triton,
        mask_compact_global_triton,
    )

    rng = random.Random(20260817)
    for _ in range(50):
        num_tokens = rng.randint(1, 8)
        width = rng.choice([4, 32, 100, 512, 2048])
        max_pages = rng.randint(1, 64)
        topk = torch.randint(
            -2, max_pages * BLOCK, (num_tokens, width), dtype=torch.int32
        ).clamp(max=max_pages * BLOCK - 1)
        token_to_req = torch.randint(0, 4, (num_tokens,), dtype=torch.int32)
        block_table = torch.randint(-1, 512, (4, max_pages + 2), dtype=torch.int32)
        is_valid = torch.rand(num_tokens) < 0.8
        topk = topk.cuda()
        token_to_req, block_table, is_valid = (
            token_to_req.cuda(),
            block_table.cuda(),
            is_valid.cuda(),
        )

        e_page, e_local, e_remote, e_mask = detect_split_triton(
            topk, block_table[token_to_req], BLOCK
        )
        e_slots, e_lens = mask_compact_global_triton(
            topk, e_mask, token_to_req, block_table, BLOCK, is_valid
        )
        a_page, a_local, a_remote, a_mask, a_slots, a_lens = (
            detect_compact_global_triton(
                topk, block_table, token_to_req, is_valid, BLOCK
            )
        )
        for exp, act, name in (
            (e_page, a_page, "page_ids"),
            (e_local, a_local, "local_pages"),
            (e_remote, a_remote, "remote_pages"),
            (e_mask, a_mask, "is_remote"),
            (e_slots, a_slots, "global_slots"),
            (e_lens, a_lens, "lens"),
        ):
            assert torch.equal(exp, act), f"{name} mismatch at width={width}"
