# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""GPU test: the remote pass needs its own FlashMLASchedMeta (plan step 9).

Uses the real DSV4 FlashMLA call contract captured from a live regression run
(docs/design/deepseek-v4-csa-page16-kernel-audit.md section 9). The values that
matter and are easy to get wrong:

  * ``q`` head_dim is **512**, not 576. Passing 576 dispatches to the V3.2
    656 B/token path and rejects the 584 B DSV4 cache.
  * SWA ``indices`` may not be zero-width; suppress a contribution by keeping
    the width and zeroing ``topk_length``.
"""

import pytest
import torch

from vllm.v1.attention.ops.flashmla import (
    _is_flashmla_available,
    flash_mla_with_kvcache,
    get_mla_metadata,
)
from vllm.v1.unified_kv.split_attention import merge_split_attention

TOKEN_BYTES = 584  # 448 B NoPE fp8 + 128 B RoPE bf16 + 8 B UE8M0 scale
HEAD_DIM_QK = 512
HEAD_DIM_V = 512

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not _is_flashmla_available()[0],
    reason="requires CUDA and a FlashMLA build",
)


def _cache(num_blocks: int, block_size: int, device: str) -> torch.Tensor:
    """Valid fp8_ds_mla cache shaped like production: [nb, bs, 1, 584].

    The NoPE bytes must stay small. They are fp8_e4m3 values scaled by
    ``2^(exponent-127)`` and summed over 448 dims, so filling them with
    arbitrary bytes (e.g. ``random_(0, 200)``, which spans magnitudes up to
    ~448) drives the logits past fp32 exp range and the kernel returns all-NaN.
    Byte values 0..15 in e4m3 are small non-negative reals, which keeps the
    logits in a sane range while still exercising real dequant paths.
    """
    t = torch.zeros(
        (num_blocks, block_size, TOKEN_BYTES), dtype=torch.uint8, device=device
    )
    t[..., :448].random_(0, 16)
    t[..., 576:584] = 127  # UE8M0 exponent 127 == 2^0
    return t.unsqueeze(-2)


def _decode(
    q,
    swa_cache,
    swa_idx,
    swa_len,
    extra_cache,
    extra_idx,
    extra_len,
    sched,
):
    return flash_mla_with_kvcache(
        q=q,
        k_cache=swa_cache,
        block_table=None,
        head_dim_v=HEAD_DIM_V,
        tile_scheduler_metadata=sched,
        cache_seqlens=None,
        is_fp8_kvcache=True,
        indices=swa_idx,
        topk_length=swa_len,
        softmax_scale=HEAD_DIM_QK**-0.5,
        attn_sink=None,  # applied once after the merge, never per pass
        extra_k_cache=extra_cache,
        extra_indices_in_kvcache=extra_idx,
        extra_topk_length=extra_len,
    )


@pytest.fixture
def env():
    torch.manual_seed(0)
    dev = "cuda"
    b, s_q, h_q = 8, 1, 64
    swa = _cache(512, 64, dev)
    c4a = _cache(512, 64, dev)
    staging = _cache(64, 64, dev)
    q = torch.randn((b, s_q, h_q, HEAD_DIM_QK), dtype=torch.bfloat16, device=dev)
    swa_idx = torch.zeros((b, s_q, 128), dtype=torch.int32, device=dev)
    swa_len = torch.full((b,), 128, dtype=torch.int32, device=dev)
    return dict(
        b=b,
        s_q=s_q,
        h_q=h_q,
        dev=dev,
        swa=swa,
        c4a=c4a,
        staging=staging,
        q=q,
        swa_idx=swa_idx,
        swa_len=swa_len,
    )


def test_shared_sched_meta_rejects_differing_extra_topk(env):
    """Reusing one plan across differently-shaped passes must fail closed.

    This is what makes a dedicated remote plan mandatory rather than an
    optimization.
    """
    b, s_q, dev = env["b"], env["s_q"], env["dev"]
    shared = get_mla_metadata()[0]

    local_idx = torch.zeros((b, s_q, 512), dtype=torch.int32, device=dev)
    local_len = torch.full((b,), 512, dtype=torch.int32, device=dev)
    _decode(
        env["q"],
        env["swa"],
        env["swa_idx"],
        env["swa_len"],
        env["c4a"],
        local_idx,
        local_len,
        shared,
    )
    torch.cuda.synchronize()

    # Remote pass: narrower padded top-k, same plan -> assert.
    remote_idx = torch.zeros((b, s_q, 64), dtype=torch.int32, device=dev)
    remote_len = torch.full((b,), 8, dtype=torch.int32, device=dev)
    zero = torch.zeros((b,), dtype=torch.int32, device=dev)
    with pytest.raises(AssertionError, match="extra_topk"):
        _decode(
            env["q"],
            env["swa"],
            env["swa_idx"],
            zero,
            env["staging"],
            remote_idx,
            remote_len,
            shared,
        )


def test_independent_sched_meta_allows_both_passes(env):
    """With its own plan, the remote pass runs and returns mergeable results."""
    b, s_q, h_q, dev = env["b"], env["s_q"], env["h_q"], env["dev"]

    local_idx = torch.zeros((b, s_q, 512), dtype=torch.int32, device=dev)
    local_len = torch.full((b,), 512, dtype=torch.int32, device=dev)
    local_out, local_lse = _decode(
        env["q"],
        env["swa"],
        env["swa_idx"],
        env["swa_len"],
        env["c4a"],
        local_idx,
        local_len,
        get_mla_metadata()[0],
    )

    # Remote pass: SWA suppressed via topk_length=0 (zero-width indices raise),
    # compressed-only, own plan.
    remote_idx = torch.zeros((b, s_q, 64), dtype=torch.int32, device=dev)
    remote_len = torch.full((b,), 8, dtype=torch.int32, device=dev)
    zero = torch.zeros((b,), dtype=torch.int32, device=dev)
    remote_out, remote_lse = _decode(
        env["q"],
        env["swa"],
        env["swa_idx"],
        zero,
        env["staging"],
        remote_idx,
        remote_len,
        get_mla_metadata()[0],
    )
    torch.cuda.synchronize()

    assert local_out.shape == (b, s_q, h_q, HEAD_DIM_V)
    assert local_lse.shape == (b, h_q, s_q)
    assert remote_out.shape == local_out.shape
    assert remote_lse.shape == local_lse.shape

    merged, merged_lse = merge_split_attention(
        local_out, local_lse, remote_out, remote_lse
    )
    assert merged.shape == local_out.shape
    assert merged_lse.shape == local_lse.shape
    assert torch.isfinite(merged).all()


def test_fixed_padded_width_survives_varying_miss_counts(env):
    """A fixed padded width must let one plan serve changing miss counts.

    Without padding, every step whose miss count changed would re-trip the
    plan's extra_topk assert.
    """
    b, s_q, dev = env["b"], env["s_q"], env["dev"]
    sched = get_mla_metadata()[0]
    zero = torch.zeros((b,), dtype=torch.int32, device=dev)
    PAD = 64

    for miss in (8, 1, 31, 17, 64):
        idx = torch.zeros((b, s_q, PAD), dtype=torch.int32, device=dev)
        length = torch.full((b,), miss, dtype=torch.int32, device=dev)
        out, lse = _decode(
            env["q"],
            env["swa"],
            env["swa_idx"],
            zero,
            env["staging"],
            idx,
            length,
            sched,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), f"miss={miss} produced non-finite out"
        assert lse.shape == (b, env["h_q"], s_q)


def test_zero_width_swa_indices_is_rejected(env):
    """Documents why the remote pass zeroes topk_length instead of the width."""
    b, s_q, dev = env["b"], env["s_q"], env["dev"]
    zero = torch.zeros((b,), dtype=torch.int32, device=dev)
    idx = torch.zeros((b, s_q, 64), dtype=torch.int32, device=dev)
    length = torch.full((b,), 8, dtype=torch.int32, device=dev)
    empty_swa = env["swa_idx"][:, :, :0].contiguous()
    with pytest.raises(RuntimeError, match="topk > 0"):
        _decode(
            env["q"],
            env["swa"],
            empty_swa,
            zero,
            env["staging"],
            idx,
            length,
            get_mla_metadata()[0],
        )
