# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantization config for DeepSeek V4."""

from __future__ import annotations

import json
import os
import struct
from typing import TYPE_CHECKING

from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
)

_DEEPSEEK_V4_EXPERT_DTYPES = ("fp4", "fp8")


def _checkpoint_wo_a_dtype(model_dir: str) -> str | None:
    """Safetensors dtype of the first ``wo_a.weight`` in a local checkpoint."""
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        return None
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]
    name = next((key for key in weight_map if key.endswith(".wo_a.weight")), None)
    if name is None:
        return None
    with open(os.path.join(model_dir, weight_map[name]), "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    return header.get(name, {}).get("dtype")


if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptNvFp4Config,
    )


class DeepseekV4FP8Config(Fp8Config):
    """FP8 config for DeepSeek V4 with expert-dtype-aware MoE dispatch.

    DeepSeek V4 checkpoints always use FP8 block quantization for
    linear/attention layers. The MoE expert weights vary by checkpoint:
    - ``expert_dtype="fp4"`` (e.g. DeepSeek-V4-Flash): MXFP4 experts
      with ue8m0 (e8m0fnu) FP8 linear scales.
    - ``expert_dtype="fp8"`` (e.g. DeepSeek-V4-Flash-Base): FP8 block
      experts. Linear scales follow ``quantization_config.scale_fmt`` when
      present, and otherwise keep the legacy expert-dtype-based default.

    The dispatch and the linear scale dtype are both keyed off
    ``expert_dtype`` from the model's hf_config; missing values default
    to ``"fp4"`` so existing FP4 checkpoints stay unchanged.

    NOTE: ``expert_dtype`` is resolved lazily because this config is
    constructed during VllmConfig setup, before ``set_current_vllm_config``
    is active. Reading hf_config eagerly in ``__init__`` would always see
    the default ``"fp4"`` and silently misroute Flash-Base checkpoints.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._resolved_expert_dtype: str | None = None
        self._resolved_moe_quant_algo: str | None = None
        self._resolved_scale_fmt: str | None = None
        self._resolved_wo_a_fp8: bool | None = None
        self._nvfp4_config: ModelOptNvFp4Config | None = None
        # ``is_scale_e8m0`` is a property that resolves on first read,
        # by which time the current vllm_config has been set.

    @property
    def expert_dtype(self) -> str:
        if self._resolved_expert_dtype is None:
            try:
                hf_config = get_current_vllm_config().model_config.hf_config
            except Exception:
                # vllm_config not yet set; defer the decision until a
                # later call lands inside set_current_vllm_config.
                return "fp4"
            expert_dtype = getattr(hf_config, "expert_dtype", "fp4")
            if expert_dtype not in _DEEPSEEK_V4_EXPERT_DTYPES:
                raise ValueError(
                    f"Unsupported DeepSeek V4 expert_dtype={expert_dtype!r}; "
                    f"expected one of {_DEEPSEEK_V4_EXPERT_DTYPES}."
                )
            self._resolved_expert_dtype = expert_dtype
            from vllm.logger import init_logger

            init_logger(__name__).info_once(
                "DeepSeek V4 expert_dtype resolved to %r", expert_dtype
            )
        return self._resolved_expert_dtype

    @property
    def is_scale_e8m0(self) -> bool:
        scale_fmt = self.scale_fmt
        if scale_fmt:
            return scale_fmt in {"e8m0", "ue8m0", "float8_e8m0fnu"}
        # Legacy checkpoints did not always include scale_fmt. Preserve the old
        # default for those: FP4-expert checkpoints store FP8 linear scales as
        # E8M0, while FP8-expert checkpoints historically used float32 scales.
        return self.expert_dtype == "fp4"

    @property
    def scale_fmt(self) -> str:
        if self._resolved_scale_fmt is None:
            try:
                hf_config = get_current_vllm_config().model_config.hf_config
            except Exception:
                return ""
            quant_cfg = getattr(hf_config, "quantization_config", None) or {}
            scale_fmt = str(quant_cfg.get("scale_fmt") or "").lower()
            supported = {"", "fp32", "float32", "e8m0", "ue8m0", "float8_e8m0fnu"}
            if scale_fmt not in supported:
                raise ValueError(
                    f"Unsupported DeepSeek V4 scale_fmt={scale_fmt!r}; "
                    f"expected one of {tuple(sorted(supported))}."
                )
            self._resolved_scale_fmt = scale_fmt
            from vllm.logger import init_logger

            init_logger(__name__).info_once(
                "DeepSeek V4 FP8 linear scale_fmt resolved to %r", scale_fmt
            )
        return self._resolved_scale_fmt

    @property
    def wo_a_is_fp8(self) -> bool:
        """Whether the checkpoint stores ``wo_a`` FP8 block-quantized.

        Converted checkpoints (e.g. DeepSeek-V4-Flash-FP8) ship it bf16;
        the original ones (e.g. DeepSeek-V4-Pro) ship it FP8 with scales.
        """
        if self._resolved_wo_a_fp8 is None:
            try:
                model_dir = get_current_vllm_config().model_config.model
            except Exception:
                return False
            dtype = _checkpoint_wo_a_dtype(model_dir)
            self._resolved_wo_a_fp8 = dtype == "F8_E4M3"
            from vllm.logger import init_logger

            init_logger(__name__).info_once(
                "DeepSeek V4 wo_a checkpoint dtype %s: %s",
                dtype,
                "fp8 block quant" if self._resolved_wo_a_fp8 else "unquantized",
            )
        return self._resolved_wo_a_fp8

    def _resolve_moe_overrides(self) -> None:
        if self._resolved_moe_quant_algo is not None:
            return
        try:
            hf_config = get_current_vllm_config().model_config.hf_config
        except Exception:
            return
        quant_cfg = getattr(hf_config, "quantization_config", None) or {}
        algo = (quant_cfg.get("moe_quant_algo") or "").upper() or None
        self._resolved_moe_quant_algo = algo or ""

    @property
    def moe_quant_algo(self) -> str:
        self._resolve_moe_overrides()
        return self._resolved_moe_quant_algo or ""

    def _get_nvfp4_config(self) -> ModelOptNvFp4Config:
        if self._nvfp4_config is None:
            from vllm.model_executor.layers.quantization.modelopt import (
                ModelOptNvFp4Config,
            )

            self._nvfp4_config = ModelOptNvFp4Config(
                is_checkpoint_nvfp4_serialized=True,
                kv_cache_quant_algo=None,
                exclude_modules=[],
                group_size=16,
            )
        return self._nvfp4_config

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "deepseek_v4_fp8"

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg, user_quant, hf_config=None
    ) -> QuantizationMethods | None:
        if not (
            isinstance(hf_quant_cfg, dict)
            and hf_quant_cfg.get("quant_method") in ("fp8", "deepseek_v4_fp8")
        ):
            return None
        model_type = getattr(hf_config, "model_type", None)
        if model_type == "deepseek_v4" or user_quant == "deepseek_v4_fp8":
            return "deepseek_v4_fp8"
        return None

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts):
            if is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return UnquantizedFusedMoEMethod(layer.moe_config)
            if self.expert_dtype == "fp4":
                if self.moe_quant_algo == "NVFP4":
                    from vllm.model_executor.layers.quantization.modelopt import (
                        ModelOptNvFp4FusedMoE,
                    )

                    return ModelOptNvFp4FusedMoE(
                        quant_config=self._get_nvfp4_config(),
                        moe_config=layer.moe_config,
                    )
                return Mxfp4MoEMethod(layer.moe_config)
            # expert_dtype == "fp8": fall through to Fp8Config which
            # returns Fp8MoEMethod with block-wise float32 scales.
        elif (
            isinstance(layer, LinearBase)
            and prefix.endswith(".wo_a")
            and not self.wo_a_is_fp8
        ):
            # A bf16 ``wo_a`` (no companion scale in the checkpoint) next to
            # fp8 block-quant attention projections: forcing fp8 block quant
            # on it leaves the zero-initialized ``weight_scale_inv`` unloaded,
            # so dequant collapses the weight to all-zeros and the O
            # projection outputs garbage. Keep it in bf16 and let the o_proj
            # einsum consume it directly.
            return UnquantizedLinearMethod()
        return super().get_quant_method(layer, prefix)

    def is_mxfp4_quant(self, prefix, layer):
        if not isinstance(layer, RoutedExperts) or self.expert_dtype != "fp4":
            return False
        return self.moe_quant_algo != "NVFP4"
