# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Parity tests: fused CUDA detect kernel vs the Triton reference.

The CUDA kernel must reproduce _detect_compact_global_kernel element-for-
element, including the padded-replay semantics the Python call site used to
provide with torch.cat/clone: stale padding rows in topk and an actual-sized
token_to_req must produce all-UNSELECTED outputs and zero lens.
"""

import pytest
import torch

from vllm.v1.unified_kv.detect_kernel import detect_kernel_module
from vllm.v1.unified_kv.split_triton_kernels import detect_compact_global_triton

UNSELECTED = -1


def _rand_case(seed, num_tokens, width, max_pages, num_reqs, page_block,
               num_actual=None, device="cuda"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    # topk token indices with holes (-1) and a tail of stale garbage rows.
    topk = torch.randint(
        -1, num_reqs * max_pages * page_block, (num_tokens, width),
        dtype=torch.int32, generator=g,
    )
    block_table = torch.randint(
        -1, 4096, (num_reqs, max_pages), dtype=torch.int32, generator=g
    )
    is_valid = torch.ones(num_tokens, dtype=torch.bool)
    if num_actual is None:
        num_actual = num_tokens
    else:
        is_valid[num_actual:] = False
    token_to_req = torch.randint(
        0, num_reqs, (num_actual,), dtype=torch.int32, generator=g
    )
    return (
        topk.to(device),
        block_table.to(device),
        token_to_req.to(device),
        is_valid.to(device),
    )


def _run_ext(ext, topk, block_table, token_to_req, is_valid, page_block):
    num_tokens, width = topk.shape
    device = topk.device
    i32 = dict(dtype=torch.int32, device=device)
    bufs = (
        torch.empty((num_tokens, width), **i32),
        torch.empty((num_tokens, width), **i32),
        torch.empty((num_tokens, width), **i32),
        torch.empty((num_tokens, width), dtype=torch.uint8, device=device),
        torch.empty((num_tokens, width), **i32),
        torch.empty(num_tokens, **i32),
    )
    ext.detect_compact_global(
        topk, block_table, token_to_req, is_valid, *bufs, page_block
    )
    return bufs


def _run_triton_padded(topk, block_table, token_to_req, is_valid, page_block,
                       num_actual):
    """The Triton reference with the legacy host-side padding preprocessing."""
    num_tokens = topk.shape[0]
    if num_actual < num_tokens:
        token_to_req = torch.cat(
            [token_to_req, token_to_req.new_zeros(num_tokens - num_actual)]
        )
        topk = topk.clone()
        topk[num_actual:] = -1
    return detect_compact_global_triton(
        topk, block_table, token_to_req, is_valid, page_block
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("num_tokens,width", [(1, 512), (16, 512), (64, 512),
                                              (8, 128), (33, 256)])
def test_detect_kernel_matches_triton(seed, num_tokens, width):
    ext = detect_kernel_module()
    if ext is None:
        pytest.skip("unified_kv_detect extension not built")
    page_block = 16
    num_reqs = 8
    max_pages = 64
    topk, block_table, token_to_req, is_valid = _rand_case(
        seed, num_tokens, width, max_pages, num_reqs, page_block
    )
    ext_out = _run_ext(
        ext, topk, block_table, token_to_req, is_valid, page_block
    )
    tri_out = detect_compact_global_triton(
        topk, block_table, token_to_req, is_valid, page_block
    )
    for name, got, want in zip(
        ("page_ids", "local", "remote", "is_remote", "global", "lens"),
        ext_out,
        tri_out,
    ):
        if name == "is_remote":
            got = got.view(torch.bool)
        torch.testing.assert_close(got, want, rtol=0, atol=0, msg=name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("num_actual", [0, 1, 7, 15])
def test_detect_kernel_padded_replay(num_actual):
    """Padding rows: stale topk garbage + actual-sized token_to_req."""
    ext = detect_kernel_module()
    if ext is None:
        pytest.skip("unified_kv_detect extension not built")
    page_block = 16
    num_tokens, width, num_reqs, max_pages = 16, 512, 8, 64
    topk, block_table, token_to_req, is_valid = _rand_case(
        7, num_tokens, width, max_pages, num_reqs, page_block,
        num_actual=num_actual,
    )
    ext_out = _run_ext(
        ext, topk, block_table, token_to_req, is_valid, page_block
    )
    tri_out = _run_triton_padded(
        topk, block_table, token_to_req, is_valid, page_block, num_actual
    )
    for name, got, want in zip(
        ("page_ids", "local", "remote", "is_remote", "global", "lens"),
        ext_out,
        tri_out,
    ):
        if name == "is_remote":
            got = got.view(torch.bool)
        torch.testing.assert_close(got, want, rtol=0, atol=0, msg=name)
    # Padding rows: no remote selection, zero lens, all-UNSELECTED globals.
    page_ids, local, remote, mask, glo, lens = ext_out
    assert (mask[num_actual:] == 0).all()
    assert (lens[num_actual:] == 0).all()
    assert (glo[num_actual:] == UNSELECTED).all()
