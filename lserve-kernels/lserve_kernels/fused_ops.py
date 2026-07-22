"""Typed Python wrappers for LServe fused quantisation, layernorm, and activation CUDA kernels.

Wraps three compiled extensions:

- ``fused_kernels``: invoke_dequant_add_residual, invoke_dequant, invoke_quant,
  invoke_quant_fuse_sum (C++ overloaded on scalar vs per-token tensor scales).
- ``layernorm_ops``: rms_norm, rms_norm_general, rms_norm_general_fuse_sum,
  invoke_dequant_add_residual_rms_norm_quant.
- ``activation_ops``: silu_and_mul, gelu_new, gelu_fast,
  invoke_dequant_silu_and_mul_quant.

C++ overloads (scalar ``at::Half`` vs ``torch::Tensor``) are exposed as
separate Python functions with ``_scalar`` / ``_per_token`` suffixes.
"""

import torch

try:
    from omniserve_backend import fused_kernels as _fused
except ImportError as exc:
    raise ImportError(
        "Could not import 'fused_kernels'. Compile lserve-kernels first."
    ) from exc

try:
    from omniserve_backend import layernorm_ops as _ln
except ImportError as exc:
    raise ImportError(
        "Could not import 'layernorm_ops'. Compile lserve-kernels first."
    ) from exc

try:
    from omniserve_backend import activation_ops as _act
except ImportError as exc:
    raise ImportError(
        "Could not import 'activation_ops'. Compile lserve-kernels first."
    ) from exc


def dequant_add_residual_scalar(
    out: torch.Tensor,
    input: torch.Tensor,
    residual: torch.Tensor,
    scale: float,
) -> None:
    """Dequantize INT8 *input* with a scalar scale, add to *residual*, write to *out*.

    Args:
        out: Output buffer ``[..., hidden_size]`` (fp16).
        input: Quantized input ``[..., hidden_size]`` (int8).
        residual: Residual tensor ``[..., hidden_size]`` (fp16).
        scale: Per-tensor dequantization scale (fp16 value passed as float).
    """
    _fused.invoke_dequant_add_residual(out, input, residual, scale)


def dequant_add_residual_per_token(
    out: torch.Tensor,
    input: torch.Tensor,
    residual: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    """Dequantize INT8 *input* with per-token scales, add to *residual*, write to *out*.

    Args:
        out: Output buffer ``[..., hidden_size]`` (fp16).
        input: Quantized input ``[..., hidden_size]`` (int8).
        residual: Residual tensor ``[..., hidden_size]`` (fp16).
        scale: Per-token dequantization scales ``[num_tokens]``.
    """
    _fused.invoke_dequant_add_residual(out, input, residual, scale)


def dequant(
    out: torch.Tensor,
    input: torch.Tensor,
    scale: float,
) -> None:
    """Dequantize INT8 *input* with a scalar scale, write to *out*.

    Args:
        out: Output buffer ``[..., hidden_size]`` (fp16).
        input: Quantized input ``[..., hidden_size]`` (int8).
        scale: Per-tensor dequantization scale (fp16 value passed as float).
    """
    _fused.invoke_dequant(out, input, scale)


def quant_scalar(
    out: torch.Tensor,
    input: torch.Tensor,
    scale: float,
) -> None:
    """Quantize fp16 *input* to INT8 with a scalar scale, write to *out*.

    Args:
        out: Output buffer ``[..., hidden_size]`` (int8).
        input: FP16 input ``[..., hidden_size]``.
        scale: Per-tensor quantization scale (fp16 value passed as float).
    """
    _fused.invoke_quant(out, input, scale)


def quant_per_token(
    out: torch.Tensor,
    input: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    """Quantize fp16 *input* to INT8 with per-token scales, write to *out*.

    Args:
        out: Output buffer ``[..., hidden_size]`` (int8).
        input: FP16 input ``[..., hidden_size]``.
        scale: Per-token quantization scales ``[num_tokens]`` (computed by kernel).
    """
    _fused.invoke_quant(out, input, scale)


def quant_fuse_sum_scalar(
    out: torch.Tensor,
    input: torch.Tensor,
    input_sum: float,
    scale: float,
) -> None:
    """Quantize fp16 *input* to INT8 with scalar scale and fuse per-token sum.

    Args:
        out: Output buffer ``[..., hidden_size]`` (int8).
        input: FP16 input ``[..., hidden_size]``.
        input_sum: Scalar sum accumulator (fp16 value passed as float).
        scale: Per-tensor quantization scale (fp16 value passed as float).
    """
    _fused.invoke_quant_fuse_sum(out, input, input_sum, scale)


def quant_fuse_sum_per_token(
    out: torch.Tensor,
    input: torch.Tensor,
    input_sum: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    """Quantize fp16 *input* to INT8 with per-token scales and fuse per-token sum.

    Args:
        out: Output buffer ``[..., hidden_size]`` (int8).
        input: FP16 input ``[..., hidden_size]``.
        input_sum: Per-token sum output ``[num_tokens]``.
        scale: Per-token quantization scales ``[num_tokens]`` (computed by kernel).
    """
    _fused.invoke_quant_fuse_sum(out, input, input_sum, scale)


def rms_norm(
    out: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    use_quant: bool = False,
) -> None:
    """RMS normalization with optional INT8 output quantization.

    Args:
        out: Output buffer ``[num_tokens, hidden_size]`` (fp16 or int8 when *use_quant*).
        input: Input tensor ``[num_tokens, hidden_size]``.
        weight: Learned scale ``[hidden_size]``.
        epsilon: Variance epsilon.
        use_quant: If ``True``, output is INT8-quantized.
    """
    _ln.rms_norm(out, input, weight, epsilon, use_quant)


def rms_norm_general(
    out: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scaling: torch.Tensor,
    epsilon: float,
    use_per_token_quant: bool = False,
) -> None:
    """RMS normalization with per-token or per-tensor quantization scales (TRT-LLM kernel).

    Args:
        out: Output buffer ``[..., hidden_size]`` (int8).
        input: Input tensor ``[..., hidden_size]``.
        weight: Learned scale ``[hidden_size]``.
        scaling: Quantization scales ``[num_tokens]`` or ``[1]``.
        epsilon: Variance epsilon.
        use_per_token_quant: Whether to use per-token quantization.
    """
    _ln.rms_norm_general(out, input, weight, scaling, epsilon, use_per_token_quant)


def rms_norm_general_fuse_sum(
    out: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    input_sum: torch.Tensor,
    scaling: torch.Tensor,
    epsilon: float,
    use_per_token_quant: bool = False,
) -> None:
    """RMS normalization with quantization and fused per-token input sum (TRT-LLM kernel).

    Args:
        out: Output buffer ``[..., hidden_size]`` (int8).
        input: Input tensor ``[..., hidden_size]``.
        weight: Learned scale ``[hidden_size]``.
        input_sum: Per-token sum output ``[num_tokens]`` or ``[1]``.
        scaling: Quantization scales ``[num_tokens]`` or ``[1]``.
        epsilon: Variance epsilon.
        use_per_token_quant: Whether to use per-token quantization.
    """
    _ln.rms_norm_general_fuse_sum(
        out, input, weight, input_sum, scaling, epsilon, use_per_token_quant
    )


def dequant_add_residual_rms_norm_quant_scalar(
    out: torch.Tensor,
    input: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    epsilon: float,
) -> None:
    """Fused dequant → add residual → RMS norm → requant (scalar scale variant).

    Dequantizes *input* with a per-tensor scale, adds to *residual* (in-place),
    applies RMS normalization, and quantizes the result to INT8.

    Args:
        out: INT8 output ``[..., hidden_size]``.
        input: INT8 input ``[..., hidden_size]``.
        residual: FP16 residual ``[..., hidden_size]`` (modified in-place).
        gamma: Learned RMS norm weight ``[hidden_size]``.
        scale: Per-tensor dequantization scale (fp16 value passed as float).
        epsilon: Variance epsilon.
    """
    _ln.invoke_dequant_add_residual_rms_norm_quant(
        out, input, residual, gamma, scale, epsilon
    )


def dequant_add_residual_rms_norm_quant_per_token(
    out: torch.Tensor,
    input: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float,
) -> None:
    """Fused dequant → add residual → RMS norm → requant (per-token scale variant).

    Dequantizes *input* with per-token scales, adds to *residual* (in-place),
    applies RMS normalization, and quantizes the result to INT8.

    Args:
        out: INT8 output ``[..., hidden_size]``.
        input: INT8 input ``[..., hidden_size]``.
        residual: FP16 residual ``[..., hidden_size]`` (modified in-place).
        gamma: Learned RMS norm weight ``[hidden_size]``.
        scale: Per-token dequantization scales ``[num_tokens]``.
        epsilon: Variance epsilon.
    """
    _ln.invoke_dequant_add_residual_rms_norm_quant(
        out, input, residual, gamma, scale, epsilon
    )


def silu_and_mul(
    out: torch.Tensor,
    input: torch.Tensor,
) -> None:
    """SwiGLU activation: ``silu(input[..., :d]) * input[..., d:]``.

    Args:
        out: Output buffer ``[..., d]``.
        input: Input tensor ``[..., 2*d]``.
    """
    _act.silu_and_mul(out, input)


def gelu_new(
    out: torch.Tensor,
    input: torch.Tensor,
) -> None:
    """GELU activation (GPT-2 variant).

    Args:
        out: Output buffer, same shape as *input*.
        input: Input tensor.
    """
    _act.gelu_new(out, input)


def gelu_fast(
    out: torch.Tensor,
    input: torch.Tensor,
) -> None:
    """Approximate GELU activation (fast variant).

    Args:
        out: Output buffer, same shape as *input*.
        input: Input tensor.
    """
    _act.gelu_fast(out, input)


def dequant_silu_and_mul_quant_scalar(
    out: torch.Tensor,
    input: torch.Tensor,
    scale_gate: float,
    scale_up: float,
    scale_out: float,
) -> None:
    """Fused dequant → SiLU-and-mul → requant with per-tensor output scale.

    Args:
        out: INT8 output ``[..., d]``.
        input: INT8 input ``[..., 2*d]``.
        scale_gate: Dequantization scale for gate half.
        scale_up: Dequantization scale for up half.
        scale_out: Per-tensor requantization scale for output.
    """
    _act.invoke_dequant_silu_and_mul_quant(out, input, scale_gate, scale_up, scale_out)


def dequant_silu_and_mul_quant_per_token(
    out: torch.Tensor,
    input: torch.Tensor,
    scale_gate: float,
    scale_up: float,
    scale_out: torch.Tensor,
    tmp: torch.Tensor,
) -> None:
    """Fused dequant → SiLU-and-mul → requant with per-token output scales.

    Args:
        out: INT8 output ``[..., d]``.
        input: INT8 input ``[..., 2*d]``.
        scale_gate: Dequantization scale for gate half.
        scale_up: Dequantization scale for up half.
        scale_out: Per-token output scales ``[num_tokens]`` (computed by kernel).
        tmp: Temporary workspace ``[num_tokens, d]`` (fp32).
    """
    _act.invoke_dequant_silu_and_mul_quant(
        out, input, scale_gate, scale_up, scale_out, tmp
    )
