"""Typed Python wrappers for QServe quantized GEMM CUDA kernels.

Wraps the compiled ``qgemm_w4a8_per_chn``, ``qgemm_w4a8_per_group``, and
``qgemm_w8a8`` extensions.  All operations are in-place into a caller-
supplied *output_buffer*.
"""

import torch

try:
    import omniserve_backend.qgemm_w4a8_per_chn as _qgemm_w4a8_per_chn
except ImportError as exc:
    raise ImportError(
        "Could not import compiled CUDA extension 'qgemm_w4a8_per_chn'. "
        "Make sure lserve-kernels has been compiled with "
        "'cd kernels && python setup.py install'."
    ) from exc

try:
    import omniserve_backend.qgemm_w4a8_per_group as _qgemm_w4a8_per_group
except ImportError as exc:
    raise ImportError(
        "Could not import compiled CUDA extension 'qgemm_w4a8_per_group'. "
        "Make sure lserve-kernels has been compiled with "
        "'cd kernels && python setup.py install'."
    ) from exc

try:
    import omniserve_backend.qgemm_w8a8 as _qgemm_w8a8
except ImportError as exc:
    raise ImportError(
        "Could not import compiled CUDA extension 'qgemm_w8a8'. "
        "Make sure lserve-kernels has been compiled with "
        "'cd kernels && python setup.py install'."
    ) from exc


def w4a8_per_chn_gemm(
    x: torch.Tensor,
    qweight: torch.Tensor,
    s1_scales: torch.Tensor,
    input_scales: torch.Tensor,
    s1_szeros: torch.Tensor,
    input_sum: torch.Tensor,
    output_buffer: torch.Tensor,
) -> None:
    """W4A8 per-channel quantized GEMM, writing result in-place to *output_buffer*.

    Args:
        x: INT8 activations ``[tokens, in_features]``.
        qweight: INT4-packed weights ``[out_features, in_features // 2]``.
        s1_scales: FP16 per-channel weight scales ``[out_features]``.
        input_scales: FP32 per-token activation scales ``[tokens]``.
        s1_szeros: FP16 per-channel scaled zeros ``[out_features]``.
        input_sum: FP32 per-token activation sums ``[tokens]``.
        output_buffer: FP16 output ``[tokens, out_features]``.
    """
    _qgemm_w4a8_per_chn.gemm_forward_cuda(
        x, qweight, s1_scales, input_scales, s1_szeros, input_sum, output_buffer
    )


def w4a8_per_group_gemm(
    x: torch.Tensor,
    qweight: torch.Tensor,
    s2_zeros: torch.Tensor,
    s2_scales: torch.Tensor,
    s1_scales: torch.Tensor,
    input_scales: torch.Tensor,
    output_buffer: torch.Tensor,
) -> None:
    """W4A8 per-group quantized GEMM, writing result in-place to *output_buffer*.

    Two-stage dequantization: per-group INT8 scales/zeros (stage 2)
    over per-channel FP16 weight scales (stage 1).

    Args:
        x: INT8 activations ``[tokens, in_features]``.
        qweight: INT4-packed weights ``[out_features, in_features // 2]``.
        s2_zeros: INT8 per-group scaled zeros ``[groups, out_features]``.
        s2_scales: INT8 per-group scales ``[groups, out_features]``.
        s1_scales: FP16 per-channel weight scales ``[out_features]``.
        input_scales: FP32 per-token activation scales ``[tokens]``.
        output_buffer: FP16 output ``[tokens, out_features]``.
    """
    _qgemm_w4a8_per_group.gemm_forward_cuda(
        x, qweight, s2_zeros, s2_scales, s1_scales, input_scales, output_buffer
    )


def w8a8_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    dequant_scale: torch.Tensor,
    input_scale: torch.Tensor,
    output_buffer: torch.Tensor,
) -> None:
    """W8A8 quantized GEMM, writing result in-place to *output_buffer*.

    Args:
        x: INT8 activations ``[tokens, in_features]``.
        weight: INT8 weights ``[out_features, in_features]``.
        dequant_scale: FP16 per-channel dequant scales ``[out_features]``.
        input_scale: FP16 per-token activation scales ``[tokens]``.
        output_buffer: FP16 output ``[tokens, out_features]``.
    """
    _qgemm_w8a8.w8a8_gemm_forward_cuda(
        x, weight, dequant_scale.half(), input_scale.half(), output_buffer
    )
