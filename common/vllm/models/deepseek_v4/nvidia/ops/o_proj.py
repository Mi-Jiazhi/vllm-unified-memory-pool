# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

import torch
import torch.nn as nn

from vllm import envs
from vllm.logger import init_logger
from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import (
    fused_inv_rope_fp8_quant,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import fp8_einsum

logger = init_logger(__name__)


def _o_proj_debug_enabled() -> bool:
    return os.getenv("VLLM_DSV4_O_PROJ_DEBUG", "0") == "1"


def compute_fp8_einsum_recipe() -> tuple[tuple[int, int, int], bool]:
    """fp8_einsum recipe + scale layout for the current GPU arch.

    SM90: FP32 block scales stay [g, r/128, d/128] → sfb_gran_mn=128.
    SM100: INT32 packed scales become [g, r, ...] → sfb_gran_mn=1.

    Returns ``(einsum_recipe, tma_aligned_scales)`` for ``deep_gemm_fp8_o_proj``.
    """
    cap = current_platform.get_device_capability()
    assert cap is not None, "DeepseekV4 attention requires a CUDA device"
    einsum_recipe = (1, 128, 128) if cap.major <= 9 else (1, 1, 128)
    tma_aligned_scales = cap.major >= 10
    return einsum_recipe, tma_aligned_scales


def _debug_check_tensor(name: str, tensor: torch.Tensor) -> None:
    if not _o_proj_debug_enabled():
        return
    if tensor.numel() == 0:
        logger.warning("%s: empty tensor shape=%s dtype=%s", name, tensor.shape, tensor.dtype)
        return
    tensor_for_check = tensor
    if tensor.dtype != torch.bool:
        tensor_for_check = tensor.to(torch.float32)
    if not torch.isfinite(tensor_for_check).all().item():
        raise RuntimeError(
            f"{name} has non-finite values: shape={tuple(tensor.shape)}, "
            f"dtype={tensor.dtype}, max_abs={tensor_for_check.abs().max().item()}"
        )
    logger.warning(
        "%s: shape=%s dtype=%s max_abs=%s",
        name,
        tuple(tensor.shape),
        tensor.dtype,
        tensor_for_check.abs().max().item(),
    )


def _expand_2d_block_scales(
    scale: torch.Tensor,
    rows: int,
    cols: int,
) -> torch.Tensor:
    row_blocks, col_blocks = scale.shape[-2:]
    row_block = (rows + row_blocks - 1) // row_blocks
    col_block = (cols + col_blocks - 1) // col_blocks
    scale = torch.repeat_interleave(scale, row_block, dim=-2)[..., :rows, :]
    scale = torch.repeat_interleave(scale, col_block, dim=-1)[..., :, :cols]
    return scale


def _get_cached_wo_a_bf16_for_dsv4_cuda(
    wo_a: nn.Module,
    n_groups: int,
    o_lora_rank: int,
    hidden_dim: int,
) -> torch.Tensor:
    cached = getattr(wo_a, "_dsv4_wo_a_bf16_cuda", None)
    if cached is not None:
        return cached

    weight = wo_a.weight.view(n_groups, o_lora_rank, hidden_dim).to(torch.float32)
    if hasattr(wo_a, "weight_scale_inv"):
        scale = wo_a.weight_scale_inv
        if scale.dtype in (torch.float8_e8m0fnu, torch.uint8):
            from vllm.model_executor.layers.quantization.utils.fp8_utils import (
                _upcast_e8m0_to_fp32,
            )

            scale = _upcast_e8m0_to_fp32(scale).contiguous()
        elif scale.dtype != torch.float32:
            scale = scale.to(torch.float32)
        elif scale.numel() > 0 and scale.abs().max().item() > 1e30:
            raise RuntimeError(
                "DeepSeek V4 wo_a.weight_scale_inv has implausibly large "
                "float32 values. The checkpoint likely stores E8M0 scales; "
                "set quantization_config.scale_fmt='ue8m0' so scales are "
                "loaded as torch.float8_e8m0fnu."
            )

        scale = scale.view(n_groups, -1, scale.shape[-1])
        scale = _expand_2d_block_scales(scale, o_lora_rank, hidden_dim)
        weight = weight * scale

    cached = weight.to(torch.bfloat16)
    wo_a._dsv4_wo_a_bf16_cuda = cached
    return cached


def bf16_o_proj(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    wo_a: nn.Module,
    wo_b: nn.Module,
    *,
    n_groups: int,
    rope_dim: int,
    o_lora_rank: int,
) -> torch.Tensor:
    """Reference O projection used when DeepGEMM FP8 einsum is disabled."""
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        _fused_inverse_rope_gptj,
    )

    _debug_check_tensor("dsv4_o_proj.input_o", o)
    o_ref = _fused_inverse_rope_gptj(o, positions, cos_sin_cache, rope_dim)
    o_ref = o_ref.view(o.shape[0], n_groups, -1)
    _debug_check_tensor("dsv4_o_proj.o_ref", o_ref)
    _debug_check_tensor("dsv4_o_proj.wo_a.weight", wo_a.weight)
    if hasattr(wo_a, "weight_scale_inv"):
        _debug_check_tensor(
            "dsv4_o_proj.wo_a.weight_scale_inv", wo_a.weight_scale_inv
        )
    wo_a_weight = _get_cached_wo_a_bf16_for_dsv4_cuda(
        wo_a, n_groups, o_lora_rank, o_ref.shape[-1]
    )
    _debug_check_tensor("dsv4_o_proj.wo_a_weight", wo_a_weight)
    z = torch.einsum("tgd,grd->tgr", o_ref, wo_a_weight)
    _debug_check_tensor("dsv4_o_proj.z", z)
    out = wo_b(z.flatten(1))
    _debug_check_tensor("dsv4_o_proj.wo_b_out", out)
    return out


def check_deep_gemm_wo_a(wo_a: nn.Module) -> None:
    """Fail closed on a wo_a that ``fp8_einsum`` cannot read.

    It needs an FP8 block-quantized weight that the DeepGEMM linear backend
    reshaped to (groups, rank, hidden). Checked once per module.
    """
    if getattr(wo_a, "_dsv4_deep_gemm_wo_a_checked", False):
        return
    weight = wo_a.weight
    if weight.dtype != torch.float8_e4m3fn or not hasattr(wo_a, "weight_scale_inv"):
        raise RuntimeError(
            "VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=1 needs an FP8 block-quantized "
            f"wo_a, got a {weight.dtype} weight "
            f"{'with' if hasattr(wo_a, 'weight_scale_inv') else 'without'} "
            "weight_scale_inv. This checkpoint keeps wo_a in bf16 (DeepSeek V4 "
            "Flash): set VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=0."
        )
    if weight.dim() != 3:
        raise RuntimeError(
            "VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=1 needs wo_a in the DeepGEMM "
            f"(groups, rank, hidden) layout, got shape {tuple(weight.shape)}. "
            "Run the FP8 linears on DeepGEMM: VLLM_USE_DEEP_GEMM=1 with "
            "--linear-backend deep_gemm."
        )
    wo_a._dsv4_deep_gemm_wo_a_checked = True


def deep_gemm_fp8_o_proj(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    wo_a: nn.Module,
    wo_b: nn.Module,
    *,
    n_groups: int,
    heads_per_group: int,
    nope_dim: int,
    rope_dim: int,
    o_lora_rank: int,
    einsum_recipe: tuple[int, int, int],
    tma_aligned_scales: bool,
) -> torch.Tensor:
    """O projection: inverse RoPE + FP8 quant + einsum + wo_b.

    Shared by the FlashMLA and FlashInfer CUDA backends. ``einsum_recipe`` /
    ``tma_aligned_scales`` come from ``compute_fp8_einsum_recipe``.
    """
    if not envs.VLLM_DSV4_USE_DEEP_GEMM_O_PROJ:
        return bf16_o_proj(
            o,
            positions,
            cos_sin_cache,
            wo_a,
            wo_b,
            n_groups=n_groups,
            rope_dim=rope_dim,
            o_lora_rank=o_lora_rank,
        )

    check_deep_gemm_wo_a(wo_a)
    o_fp8, o_scale = fused_inv_rope_fp8_quant(
        o,
        positions,
        cos_sin_cache,
        n_groups=n_groups,
        heads_per_group=heads_per_group,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        tma_aligned_scales=tma_aligned_scales,
    )
    z = torch.empty(
        (o.shape[0], n_groups, o_lora_rank),
        device=o.device,
        dtype=torch.bfloat16,
    )
    fp8_einsum(
        "bhr,hdr->bhd",
        (o_fp8, o_scale),
        (wo_a.weight, wo_a.weight_scale_inv),
        z,
        recipe=einsum_recipe,
    )
    return wo_b(z.flatten(1))
