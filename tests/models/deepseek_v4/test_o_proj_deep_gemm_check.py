# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
import torch.nn as nn

from vllm.models.deepseek_v4.nvidia.ops import o_proj

pytestmark = pytest.mark.cpu_test


def _wo_a(dtype, shape, scale=True):
    module = nn.Module()
    module.weight = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
    if scale:
        module.weight_scale_inv = nn.Parameter(
            torch.ones(shape[0], 1, dtype=torch.float32), requires_grad=False
        )
    return module


def _call(wo_a):
    return o_proj.deep_gemm_fp8_o_proj(
        torch.empty(2, 8, 16),
        torch.zeros(2, dtype=torch.long),
        torch.empty(4, 8),
        wo_a,
        nn.Identity(),
        n_groups=2,
        heads_per_group=4,
        nope_dim=8,
        rope_dim=8,
        o_lora_rank=4,
        einsum_recipe=(1, 128, 128),
        tma_aligned_scales=False,
    )


@pytest.mark.parametrize(
    "wo_a,message",
    [
        # DeepSeek V4 Flash: the checkpoint's wo_a is bf16.
        (_wo_a(torch.bfloat16, (8, 16), scale=False), "O_PROJ=0"),
        (_wo_a(torch.float8_e4m3fn, (8, 16), scale=False), "without weight_scale_inv"),
        # FP8 wo_a left in its 2-D checkpoint layout by a non-DeepGEMM backend.
        (_wo_a(torch.float8_e4m3fn, (8, 16)), "--linear-backend deep_gemm"),
    ],
)
def test_fp8_o_proj_fails_closed_before_any_kernel(monkeypatch, wo_a, message):
    monkeypatch.setattr(o_proj.envs, "VLLM_DSV4_USE_DEEP_GEMM_O_PROJ", True)

    def unexpected(*args, **kwargs):
        raise AssertionError("the O projection ran past the wo_a check")

    monkeypatch.setattr(o_proj, "fused_inv_rope_fp8_quant", unexpected)
    with pytest.raises(RuntimeError, match=message):
        _call(wo_a)


def test_deep_gemm_layout_passes_and_is_checked_once():
    wo_a = _wo_a(torch.float8_e4m3fn, (2, 4, 16))

    o_proj.check_deep_gemm_wo_a(wo_a)
    assert wo_a._dsv4_deep_gemm_wo_a_checked
    # A checked module is not re-inspected.
    wo_a.weight = nn.Parameter(torch.empty(8, 16), requires_grad=False)
    o_proj.check_deep_gemm_wo_a(wo_a)


def test_bf16_o_proj_path_skips_the_check(monkeypatch):
    monkeypatch.setattr(o_proj.envs, "VLLM_DSV4_USE_DEEP_GEMM_O_PROJ", False)
    calls = []
    monkeypatch.setattr(o_proj, "bf16_o_proj", lambda *a, **k: calls.append(a))

    _call(_wo_a(torch.bfloat16, (8, 16), scale=False))
    assert len(calls) == 1
