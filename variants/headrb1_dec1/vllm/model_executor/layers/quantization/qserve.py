# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import torch
from typing_extensions import override

from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.parameter import (
    ChannelQuantScaleParameter,
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization import QuantizationMethods


QServeGemm = Callable[..., None]
WeightLoader = Callable[..., None]


_QSERVE_W4A8_PACK_FACTOR = 2


def _dynamic_per_token_int8_quant(
    input_tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if input_tensor.ndim != 2:
        raise ValueError(
            "QServe W4A8 activation quantization expects a 2D tensor of shape "
            + f"[tokens, in_features], but received {tuple(input_tensor.shape)!r}."
        )

    input_fp32 = input_tensor.to(torch.float32)
    scales = (torch.amax(input_fp32.abs(), dim=-1, keepdim=True) / 127).clamp(
        min=1e-5
    )
    quantized = torch.clamp(torch.round(input_fp32 / scales), -128, 127).to(
        torch.int8
    )
    return quantized, scales.squeeze(-1)


def _get_qserve_w4a8_gemm_kernels() -> tuple[QServeGemm, QServeGemm]:
    try:
        qgemm = importlib.import_module("lserve_kernels.qgemm")
    except ImportError as exc:
        raise RuntimeError(
            "QServe W4A8 kernels are unavailable. Build and install "
            + "lserve-kernels before using qserve quantization."
        ) from exc

    return (
        cast(QServeGemm, qgemm.w4a8_per_chn_gemm),
        cast(QServeGemm, qgemm.w4a8_per_group_gemm),
    )


def _freeze_loaded_parameter(layer: torch.nn.Module, name: str) -> None:
    param = cast(torch.nn.Parameter, getattr(layer, name))
    setattr(
        layer,
        name,
        torch.nn.Parameter(param.data.contiguous(), requires_grad=False),
    )


@register_quantization_config("qserve")
class QServeConfig(QuantizationConfig):
    """QServe W4A8 quantization config."""

    def __init__(
        self,
        quant_type: str = "w4a8",
        group_size: int | None = None,
        kv_cache_dtype: str = "int4",
    ) -> None:
        """Initialize the normalized QServe quantization settings."""
        super().__init__()
        self.quant_type: str = quant_type
        self.group_size: int | None = group_size
        self.kv_cache_dtype: str = kv_cache_dtype

        if self.quant_type != "w4a8":
            raise ValueError(
                f"QServeConfig currently supports only W4A8 weights/activations, but received quant_type={self.quant_type!r}."
            )

        if self.group_size not in (None, 128):
            raise ValueError(
                f"QServeConfig currently supports per-channel quantization (group_size=None) or per-group g128 quantization (group_size=128), but received {self.group_size!r}."
            )

        if self.kv_cache_dtype not in ("int4", "int8"):
            raise ValueError(
                f"QServeConfig currently supports only int4/int8 KV cache dtypes, but received {self.kv_cache_dtype!r}."
            )

    @override
    def __repr__(self) -> str:
        """Return a compact debug representation for the config."""
        return (
            "QServeConfig("
            f"quant_type={self.quant_type!r}, "
            f"group_size={self.group_size!r}, "
            f"kv_cache_dtype={self.kv_cache_dtype!r})"
        )

    @override
    def get_name(self) -> "QuantizationMethods":
        """Return the registered quantization method name."""
        return cast("QuantizationMethods", cast(object, "qserve"))

    @override
    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        """Return activation dtypes supported by the QServe kernels."""
        return [torch.float16, torch.bfloat16]

    @classmethod
    @override
    def get_min_capability(cls) -> int:
        """Return the minimum CUDA capability required by QServe."""
        return 80

    @staticmethod
    @override
    def get_config_filenames() -> list[str]:
        """Return quantization-config filenames commonly used by checkpoints."""
        return [
            "quant_config.json",
            "quantize_config.json",
            "hf_quant_config.json",
        ]

    @classmethod
    @override
    def from_config(cls, config: dict[str, object]) -> "QServeConfig":
        """Build a QServe config from serialized model quantization metadata."""
        precision_obj = config.get("precision")
        weight_bits_obj = config.get("w_bit", config.get("bits", 4))
        raw_group_size_obj = config.get("q_group_size", config.get("group_size", -1))
        kv_cache_dtype_obj = config.get("kv_cache_dtype")

        precision = precision_obj if isinstance(precision_obj, str) else None
        kv_cache_dtype = (
            kv_cache_dtype_obj if isinstance(kv_cache_dtype_obj, str) else None
        )

        if not isinstance(weight_bits_obj, int):
            raise ValueError(
                f"QServeConfig expected integer weight bits, but received bits={weight_bits_obj!r}."
            )
        weight_bits = weight_bits_obj

        if weight_bits != 4:
            raise ValueError(
                f"QServeConfig currently supports only 4-bit weights, but received bits={weight_bits!r}."
            )

        if precision_obj is not None and precision is None:
            raise ValueError(
                f"QServeConfig expected string precision metadata, but received precision={precision_obj!r}."
            )

        if precision is not None:
            if not precision.startswith("w4a8"):
                raise ValueError(
                    f"QServeConfig expected a QServe W4A8 precision string, but received precision={precision!r}."
                )
            if kv_cache_dtype is None:
                kv_cache_dtype = "int4" if "kv4" in precision else "int8"

        if raw_group_size_obj not in (-1, None, 128):
            raise ValueError(
                f"QServeConfig expected group_size in {{-1, None, 128}}, but received group_size={raw_group_size_obj!r}."
            )
        group_size = None if raw_group_size_obj in (-1, None) else 128

        return cls(
            quant_type="w4a8",
            group_size=group_size,
            kv_cache_dtype=kv_cache_dtype or "int4",
        )

    @override
    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> LinearMethodBase | QuantizeMethodBase | None:
        """Return the QServe linear method for supported linear layers."""
        del prefix
        if isinstance(layer, LinearBase):
            return QServeLinearMethod(self)
        return None


class QServeLinearMethod(LinearMethodBase):
    def __init__(self, quant_config: QServeConfig) -> None:
        """Store the config used to build the eventual QServe kernels."""
        self.quant_config: QuantizationConfig = quant_config
        self._quant_config: QServeConfig = quant_config

    @override
    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: object,
    ) -> None:
        del input_size, output_size, params_dtype

        if input_size_per_partition % _QSERVE_W4A8_PACK_FACTOR != 0:
            raise ValueError(
                "The input size is not aligned with QServe INT4-packed weights. "
                + "This can be caused by too large a tensor parallel size."
            )

        group_size = cast(int | None, getattr(self.quant_config, "group_size", None))
        if group_size is not None and input_size_per_partition % group_size != 0:
            raise ValueError(
                "The input size is not aligned with QServe grouped quantization. "
                + "This can be caused by too large a tensor parallel size."
            )

        weight_loader = cast(WeightLoader, extra_weight_attrs.get("weight_loader"))
        output_size_per_partition = sum(output_partition_sizes)

        qweight = PackedvLLMParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // _QSERVE_W4A8_PACK_FACTOR,
                dtype=torch.int8,
            ),
            input_dim=1,
            output_dim=0,
            packed_dim=1,
            packed_factor=_QSERVE_W4A8_PACK_FACTOR,
            weight_loader=weight_loader,
        )

        s1_scales = ChannelQuantScaleParameter(
            data=torch.empty(output_size_per_partition, dtype=torch.float16),
            output_dim=0,
            weight_loader=weight_loader,
        )

        layer.register_parameter("qweight", qweight)
        layer.register_parameter("s1_scales", s1_scales)

        if group_size is None:
            s1_szeros = ChannelQuantScaleParameter(
                data=torch.empty(output_size_per_partition, dtype=torch.float16),
                output_dim=0,
                weight_loader=weight_loader,
            )
            layer.register_parameter("s1_szeros", s1_szeros)
            return

        num_groups = input_size_per_partition // group_size
        s2_scales = GroupQuantScaleParameter(
            data=torch.empty(num_groups, output_size_per_partition, dtype=torch.int8),
            input_dim=0,
            output_dim=1,
            weight_loader=weight_loader,
        )
        s2_zeros = GroupQuantScaleParameter(
            data=torch.empty(num_groups, output_size_per_partition, dtype=torch.int8),
            input_dim=0,
            output_dim=1,
            weight_loader=weight_loader,
        )
        layer.register_parameter("s2_scales", s2_scales)
        layer.register_parameter("s2_zeros", s2_zeros)

    @override
    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not x.is_cuda:
            raise RuntimeError("QServe W4A8 linear kernels require CUDA tensors.")

        w4a8_per_chn_gemm, w4a8_per_group_gemm = _get_qserve_w4a8_gemm_kernels()
        group_size = cast(int | None, getattr(self.quant_config, "group_size", None))
        qweight = cast(torch.Tensor, getattr(layer, "qweight"))
        s1_scales = cast(torch.Tensor, getattr(layer, "s1_scales"))

        reshaped_x = x.reshape(-1, x.shape[-1])
        quantized_x, input_scales = _dynamic_per_token_int8_quant(reshaped_x)
        out_features = int(qweight.shape[0])
        out = torch.empty(
            (reshaped_x.shape[0], out_features),
            dtype=torch.float16,
            device=x.device,
        )

        if group_size is None:
            s1_szeros = cast(torch.Tensor, getattr(layer, "s1_szeros"))
            input_sum = quantized_x.to(torch.float32).sum(dim=-1)
            w4a8_per_chn_gemm(
                quantized_x,
                qweight,
                s1_scales,
                input_scales,
                s1_szeros,
                input_sum,
                out,
            )
        else:
            s2_zeros = cast(torch.Tensor, getattr(layer, "s2_zeros"))
            s2_scales = cast(torch.Tensor, getattr(layer, "s2_scales"))
            w4a8_per_group_gemm(
                quantized_x,
                qweight,
                s2_zeros,
                s2_scales,
                s1_scales,
                input_scales,
                out,
            )

        if out.dtype != x.dtype:
            out = out.to(x.dtype)
        if bias is not None:
            out = out + bias

        return out.reshape(x.shape[:-1] + (out_features,))

    @override
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        _freeze_loaded_parameter(layer, "qweight")
        _freeze_loaded_parameter(layer, "s1_scales")

        if cast(int | None, getattr(self.quant_config, "group_size", None)) is None:
            _freeze_loaded_parameter(layer, "s1_szeros")
            return

        _freeze_loaded_parameter(layer, "s2_scales")
        _freeze_loaded_parameter(layer, "s2_zeros")
