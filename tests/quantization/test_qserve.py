# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import pytest
import torch

from vllm.model_executor.layers.quantization.qserve import (
    QServeConfig,
    QServeLinearMethod,
)
from vllm.model_executor.parameter import (
    ChannelQuantScaleParameter,
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)

pytestmark = pytest.mark.cpu_test


def _patch_tensor_parallel_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank",
        lambda: 0,
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size",
        lambda: 1,
    )


def _noop_weight_loader(*args: object, **kwargs: object) -> None:
    del args, kwargs


def test_qserve_create_weights_matches_per_channel_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_tensor_parallel_state(monkeypatch)
    layer = torch.nn.Module()
    method = QServeLinearMethod(
        QServeConfig.from_config({"group_size": -1, "kv_cache_dtype": "int4"})
    )

    method.create_weights(
        layer,
        input_size_per_partition=256,
        output_partition_sizes=[64, 32],
        input_size=256,
        output_size=96,
        params_dtype=torch.float16,
        weight_loader=_noop_weight_loader,
    )

    assert isinstance(layer.qweight, PackedvLLMParameter)
    assert layer.qweight.shape == (96, 128)
    assert layer.qweight.dtype == torch.int8
    assert isinstance(layer.s1_scales, ChannelQuantScaleParameter)
    assert layer.s1_scales.shape == (96,)
    assert layer.s1_scales.dtype == torch.float16
    assert isinstance(layer.s1_szeros, ChannelQuantScaleParameter)
    assert layer.s1_szeros.shape == (96,)
    assert not hasattr(layer, "s2_scales")
    assert not hasattr(layer, "s2_zeros")


def test_qserve_create_weights_matches_g128_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_tensor_parallel_state(monkeypatch)
    layer = torch.nn.Module()
    method = QServeLinearMethod(
        QServeConfig.from_config({"group_size": 128, "kv_cache_dtype": "int8"})
    )

    method.create_weights(
        layer,
        input_size_per_partition=256,
        output_partition_sizes=[96],
        input_size=256,
        output_size=96,
        params_dtype=torch.float16,
        weight_loader=_noop_weight_loader,
    )

    assert isinstance(layer.qweight, PackedvLLMParameter)
    assert layer.qweight.shape == (96, 128)
    assert isinstance(layer.s1_scales, ChannelQuantScaleParameter)
    assert layer.s1_scales.shape == (96,)
    assert isinstance(layer.s2_scales, GroupQuantScaleParameter)
    assert layer.s2_scales.shape == (2, 96)
    assert isinstance(layer.s2_zeros, GroupQuantScaleParameter)
    assert layer.s2_zeros.shape == (2, 96)
    assert not hasattr(layer, "s1_szeros")


def test_qserve_create_weights_rejects_pack_alignment_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_tensor_parallel_state(monkeypatch)
    layer = torch.nn.Module()
    method = QServeLinearMethod(
        QServeConfig.from_config({"group_size": -1, "kv_cache_dtype": "int4"})
    )

    with pytest.raises(ValueError, match="INT4-packed"):
        method.create_weights(
            layer,
            input_size_per_partition=255,
            output_partition_sizes=[32],
            input_size=255,
            output_size=32,
            params_dtype=torch.float16,
            weight_loader=_noop_weight_loader,
        )


def test_qserve_create_weights_rejects_group_alignment_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_tensor_parallel_state(monkeypatch)
    layer = torch.nn.Module()
    method = QServeLinearMethod(
        QServeConfig.from_config({"group_size": 128, "kv_cache_dtype": "int4"})
    )

    with pytest.raises(ValueError, match="grouped quantization"):
        method.create_weights(
            layer,
            input_size_per_partition=130,
            output_partition_sizes=[32],
            input_size=130,
            output_size=32,
            params_dtype=torch.float16,
            weight_loader=_noop_weight_loader,
        )
