# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from typing import cast

import pytest
import torch

from vllm.lserve.attn_config import SpAttnConfig
from vllm.v1.lserve_kv_cache import (
    LServeKVCacheGroupSpec,
    LServeKVCacheSpec,
    build_lserve_dual_group_specs,
    make_lserve_streaming_cache_key,
    build_lserve_kv_cache_group_spec,
    build_lserve_per_layer_block_tables,
    build_streaming_cyclic_block_table,
    compute_kv_block_bytes,
    translate_block_ids_to_kv_ptrs,
)

pytestmark = pytest.mark.cpu_test


def _make_sp_attn_config(rows: list[list[int]]) -> SpAttnConfig:
    return SpAttnConfig(
        num_layers=len(rows),
        num_kv_heads=len(rows[0]),
        full_attention_heads=torch.tensor(rows, dtype=torch.int32),
    )


def _reference_kv_block_bytes(
    *,
    block_size: int,
    num_heads: int,
    head_dim: int,
    kv_dtype: str,
    cache_mode: str,
    sparse_decode_enabled: bool,
    sub_chunk_per_block: int,
) -> int:
    pack_factor = 2 if kv_dtype == "int4" else 1
    packed_tensor_bytes = block_size * num_heads * head_dim // pack_factor
    quant_param_bytes_per_tensor = block_size * num_heads * 4
    minmax_stats_bytes = 0
    if cache_mode == "retrieval" and sparse_decode_enabled:
        minmax_stats_bytes = 2 * sub_chunk_per_block * num_heads * head_dim * 2
    return 2 * (packed_tensor_bytes + quant_param_bytes_per_tensor) + minmax_stats_bytes


def test_compute_kv_block_bytes_matches_omniserve_reference_formula() -> None:
    actual = compute_kv_block_bytes(
        block_size=64,
        num_heads=8,
        head_dim=128,
        kv_dtype="int4",
        kv_quant_granularity="fine_grained",
        cache_mode="retrieval",
        sparse_decode_mode="sparse",
        sub_chunk_per_block=4,
    )

    expected = _reference_kv_block_bytes(
        block_size=64,
        num_heads=8,
        head_dim=128,
        kv_dtype="int4",
        cache_mode="retrieval",
        sparse_decode_enabled=True,
        sub_chunk_per_block=4,
    )

    assert actual == expected


def test_int4_retrieval_page_size_matches_omniserve_formula() -> None:
    spec = LServeKVCacheSpec(
        block_size=64,
        num_kv_heads=32,
        head_dim=128,
        kv_dtype="int4",
        kv_quant_granularity="fine_grained",
    )

    elements_per_tensor_block = 64 * 32 * 128
    packed_tensor_bytes = elements_per_tensor_block // 2
    quant_param_bytes_per_tensor = 64 * 32 * 4
    minmax_stats_bytes = 2 * 4 * 32 * 128 * 2
    expected_page_size = 2 * (
        packed_tensor_bytes + quant_param_bytes_per_tensor
    ) + minmax_stats_bytes

    assert spec.kv_tensor_block_bytes == packed_tensor_bytes + quant_param_bytes_per_tensor
    assert spec.minmax_stats_bytes == minmax_stats_bytes
    assert spec.page_size_bytes == expected_page_size


def test_streaming_mode_omits_retrieval_minmax_stats() -> None:
    retrieval_bytes = compute_kv_block_bytes(
        block_size=64,
        num_heads=8,
        head_dim=128,
        kv_dtype="int8",
        kv_quant_granularity="per_tensor",
        cache_mode="retrieval",
        sparse_decode_mode="sparse",
        sub_chunk_per_block=4,
    )
    streaming_bytes = compute_kv_block_bytes(
        block_size=64,
        num_heads=8,
        head_dim=128,
        kv_dtype="int8",
        kv_quant_granularity="per_tensor",
        cache_mode="streaming",
        sparse_decode_mode="sparse",
        sub_chunk_per_block=4,
    )

    assert retrieval_bytes - streaming_bytes == 2 * 4 * 8 * 128 * 2


def test_dual_groups_derived_from_sp_attn_config() -> None:
    retrieval_group, streaming_group = build_lserve_dual_group_specs(
        layer_names=["layers.0", "layers.1"],
        sp_attn_config=_make_sp_attn_config([[1, 1, 0, 0], [1, 0, 0, 0]]),
        block_size=64,
        head_dim=128,
        kv_dtype="int4",
        kv_quant_granularity="fine_grained",
    )

    retrieval_layer0 = cast(LServeKVCacheSpec, retrieval_group.kv_cache_specs["layers.0"])
    streaming_layer0 = cast(LServeKVCacheSpec, streaming_group.kv_cache_specs["layers.0"])
    retrieval_layer1 = cast(LServeKVCacheSpec, retrieval_group.kv_cache_specs["layers.1"])
    streaming_layer1 = cast(LServeKVCacheSpec, streaming_group.kv_cache_specs["layers.1"])

    assert retrieval_layer0.num_kv_heads == 2
    assert streaming_layer0.num_kv_heads == 2
    assert retrieval_layer1.num_kv_heads == 1
    assert streaming_layer1.num_kv_heads == 3
    assert retrieval_layer0.cache_mode == "retrieval"
    assert streaming_layer0.cache_mode == "streaming"


def test_lserve_kv_cache_group_spec_wrapper_contains_dual_groups() -> None:
    group_spec = build_lserve_kv_cache_group_spec(
        layer_names=["layers.0", "layers.1"],
        sp_attn_config=_make_sp_attn_config([[1, 1, 0, 0], [1, 0, 0, 0]]),
        block_size=64,
        head_dim=128,
        kv_dtype="int4",
        kv_quant_granularity="fine_grained",
    )

    assert isinstance(group_spec, LServeKVCacheGroupSpec)
    assert group_spec.retrieval_group.layer_names == ["layers.0", "layers.1"]
    assert group_spec.streaming_group.layer_names == ["layers.0", "layers.1"]
    assert group_spec.retrieval_group.physical_layer_names == ["layers.0", "layers.1"]
    assert group_spec.streaming_group.physical_layer_names == [
        make_lserve_streaming_cache_key("layers.0"),
        make_lserve_streaming_cache_key("layers.1"),
    ]
    assert group_spec.streaming_group.allocate_only is True


def test_streaming_cyclic_reuse_returns_logical_alias_table() -> None:
    table = build_streaming_cyclic_block_table(
        [10, 11, 12],
        sink_block_count=1,
        local_block_count=2,
        num_logical_blocks=6,
    )

    assert table == [10, 11, 12, 11, 12, 11]


def test_per_layer_builder_uses_logical_streaming_alias_table() -> None:
    retrieval_tables, streaming_tables = build_lserve_per_layer_block_tables(
        retrieval_block_ids=[30, 31],
        streaming_block_ids=[10, 11, 12],
        sp_attn_config=_make_sp_attn_config([[1, 1, 0, 0], [0, 0, 0, 0]]),
        sink_block_count=1,
        local_block_count=2,
        num_streaming_logical_blocks=6,
    )

    assert retrieval_tables == [[30, 31], []]
    assert streaming_tables == [[10, 11, 12, 11, 12, 11], [10, 11, 12, 11, 12, 11]]
    assert streaming_tables[0] is not streaming_tables[1]


def test_per_layer_builder_copies_retrieval_tables() -> None:
    retrieval_tables, _ = build_lserve_per_layer_block_tables(
        retrieval_block_ids=[30, 31],
        streaming_block_ids=[10, 11, 12],
        sp_attn_config=_make_sp_attn_config([[1, 1, 0, 0], [1, 0, 0, 0]]),
        sink_block_count=1,
        local_block_count=2,
        num_streaming_logical_blocks=3,
    )

    assert retrieval_tables == [[30, 31], [30, 31]]
    assert retrieval_tables[0] is not retrieval_tables[1]


def test_dual_group_specs_reject_duplicate_layer_names() -> None:
    with pytest.raises(ValueError, match="layer_names must be unique"):
        _ = build_lserve_dual_group_specs(
            layer_names=["layers.0", "layers.0"],
            sp_attn_config=_make_sp_attn_config([[1, 1, 0, 0], [1, 0, 0, 0]]),
            block_size=64,
            head_dim=128,
            kv_dtype="int4",
            kv_quant_granularity="fine_grained",
        )


def test_translate_block_ids_to_kv_ptrs_matches_reference_pointer_arithmetic() -> None:
    k_ptrs, v_ptrs = translate_block_ids_to_kv_ptrs(
        [0, 2, 5],
        base_k_ptr=1000,
        base_v_ptr=2000,
        bytes_per_block_k=64,
        bytes_per_block_v=80,
    )

    assert k_ptrs == [1000, 1128, 1320]
    assert v_ptrs == [2000, 2160, 2400]


def test_translate_block_ids_to_kv_ptrs_matches_layerwise_reference_pairs() -> None:
    block_ids = [1, 3]
    k_ptrs, v_ptrs = translate_block_ids_to_kv_ptrs(
        block_ids,
        base_k_ptr=4096,
        base_v_ptr=8192,
        bytes_per_block_k=128,
        bytes_per_block_v=256,
    )
    expected_pairs = [[4224, 8448], [4480, 8960]]

    assert [[k_ptrs[idx], v_ptrs[idx]] for idx in range(len(block_ids))] == expected_pairs
