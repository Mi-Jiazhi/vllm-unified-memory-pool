# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""LServe-specific KV cache specs and Task 10 helper utilities.

This module provides:

* Task 9 INT4/INT8 KV page-size byte accounting
* Task 10 additive helpers for dual retrieval/streaming KV groups
* deterministic block-table and pointer-translation helpers
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from vllm.lserve.attn_config import SpAttnConfig
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import (KVCacheGroupSpec, KVCacheSpec,
                                        UniformTypeKVCacheSpecs)
from typing_extensions import override

LServeKVDType = Literal["int4", "int8"]
LServeKVQuantGranularity = Literal["fine_grained", "per_tensor"]
LServeCacheMode = Literal["retrieval", "streaming"]
LServeSparseDecodeMode = Literal["dense", "sparse", "pure_dense"]
LSERVE_STREAMING_CACHE_KEY_SUFFIX = ".__lserve_streaming__"


def make_lserve_streaming_cache_key(layer_name: str) -> str:
    """Return the synthetic physical cache key for one streaming region."""
    return f"{layer_name}{LSERVE_STREAMING_CACHE_KEY_SUFFIX}"


def _is_sparse_decode_enabled(
    sparse_decode_mode: LServeSparseDecodeMode | int | bool,
) -> bool:
    """Return whether sparse decode should allocate retrieval min/max stats.

    The local vLLM-side LServe config uses string modes, while OmniServe's
    original cache engine used integer flags. This helper accepts both to keep
    Task 9's sizing helper compatible with both call patterns.
    """
    if isinstance(sparse_decode_mode, bool):
        return sparse_decode_mode

    if isinstance(sparse_decode_mode, int):
        return sparse_decode_mode != 0

    if sparse_decode_mode not in {"dense", "sparse", "pure_dense"}:
        raise ValueError(
            f"sparse_decode_mode must be one of 'dense', 'sparse', or 'pure_dense', but got {sparse_decode_mode!r}."
        )
    return sparse_decode_mode == "sparse"


def compute_kv_block_bytes(
    block_size: int,
    num_heads: int,
    head_dim: int,
    kv_dtype: LServeKVDType,
    kv_quant_granularity: LServeKVQuantGranularity,
    *,
    cache_mode: LServeCacheMode = "retrieval",
    sparse_decode_mode: LServeSparseDecodeMode | int | bool = "sparse",
    sub_chunk_per_block: int = 4,
) -> int:
    """Compute the total bytes for one LServe KV page.

    The calculation follows OmniServe's ``BaseCacheEngine`` layout:

    * one packed K block plus one packed V block,
    * one ``block_size * num_heads * 4`` quant-parameter region per tensor,
    * retrieval-only FP16 min/max statistics when sparse decode is enabled.

    ``kv_quant_granularity`` is stored for interface fidelity even though the
    current OmniServe byte formula is identical for ``fine_grained`` and
    ``per_tensor`` storage.
    """
    del kv_quant_granularity

    if block_size <= 0:
        raise ValueError(f"block_size must be positive, but got {block_size}.")
    if num_heads < 0:
        raise ValueError(f"num_heads must be non-negative, but got {num_heads}.")
    if head_dim <= 0:
        raise ValueError(f"head_dim must be positive, but got {head_dim}.")
    if cache_mode not in {"retrieval", "streaming"}:
        raise ValueError(
            f"cache_mode must be 'retrieval' or 'streaming', but got {cache_mode!r}."
        )
    if kv_dtype not in {"int4", "int8"}:
        raise ValueError(f"kv_dtype must be 'int4' or 'int8', but got {kv_dtype!r}.")
    if sub_chunk_per_block <= 0:
        raise ValueError(
            f"sub_chunk_per_block must be positive, but got {sub_chunk_per_block}."
        )
    if block_size % sub_chunk_per_block != 0:
        raise ValueError(
            f"block_size must be divisible by sub_chunk_per_block, but got block_size={block_size}, sub_chunk_per_block={sub_chunk_per_block}."
        )

    elements_per_tensor_block = block_size * num_heads * head_dim
    pack_factor = 2 if kv_dtype == "int4" else 1
    if elements_per_tensor_block % pack_factor != 0:
        raise ValueError(
            f"KV block element count must be divisible by the packing factor, but got elements_per_tensor_block={elements_per_tensor_block} and pack_factor={pack_factor}."
        )

    packed_tensor_bytes = elements_per_tensor_block // pack_factor
    quant_param_bytes_per_tensor = block_size * num_heads * 4
    per_tensor_block_bytes = packed_tensor_bytes + quant_param_bytes_per_tensor

    sparse_decode_enabled = _is_sparse_decode_enabled(sparse_decode_mode)
    minmax_stats_bytes = 0
    if cache_mode == "retrieval" and sparse_decode_enabled:
        minmax_stats_bytes = 2 * sub_chunk_per_block * num_heads * head_dim * 2

    return 2 * per_tensor_block_bytes + minmax_stats_bytes


@dataclass(frozen=True, kw_only=True)
class LServeKVCacheSpec(KVCacheSpec):
    """KV cache spec for LServe INT4/INT8 decode layouts.

    The spec tracks only memory layout information for one layer. It does not
    allocate blocks or manage retrieval/streaming block tables.
    """

    num_kv_heads: int
    head_dim: int
    kv_dtype: LServeKVDType
    kv_quant_granularity: LServeKVQuantGranularity
    cache_mode: LServeCacheMode = "retrieval"
    sparse_decode_mode: LServeSparseDecodeMode | int | bool = "sparse"
    sub_chunk_per_block: int = 4
    page_size_padded: int | None = None
    streaming_window_blocks: int | None = None

    def __post_init__(self) -> None:
        if self.streaming_window_blocks is not None and self.streaming_window_blocks < 0:
            raise ValueError(
                f"streaming_window_blocks must be non-negative, but got {self.streaming_window_blocks}."
            )
        _ = compute_kv_block_bytes(
            block_size=self.block_size,
            num_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            kv_dtype=self.kv_dtype,
            kv_quant_granularity=self.kv_quant_granularity,
            cache_mode=self.cache_mode,
            sparse_decode_mode=self.sparse_decode_mode,
            sub_chunk_per_block=self.sub_chunk_per_block,
        )

    @property
    def kv_tensor_block_bytes(self) -> int:
        pack_factor = 2 if self.kv_dtype == "int4" else 1
        elements_per_tensor_block = self.block_size * self.num_kv_heads * self.head_dim
        packed_tensor_bytes = elements_per_tensor_block // pack_factor
        quant_param_bytes_per_tensor = self.block_size * self.num_kv_heads * 4
        return packed_tensor_bytes + quant_param_bytes_per_tensor

    @property
    def minmax_stats_bytes(self) -> int:
        if self.cache_mode != "retrieval":
            return 0
        if not _is_sparse_decode_enabled(self.sparse_decode_mode):
            return 0
        return 2 * self.sub_chunk_per_block * self.num_kv_heads * self.head_dim * 2

    @property
    def real_page_size_bytes(self) -> int:
        return compute_kv_block_bytes(
            block_size=self.block_size,
            num_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            kv_dtype=self.kv_dtype,
            kv_quant_granularity=self.kv_quant_granularity,
            cache_mode=self.cache_mode,
            sparse_decode_mode=self.sparse_decode_mode,
            sub_chunk_per_block=self.sub_chunk_per_block,
        )

    @property
    @override
    def page_size_bytes(self) -> int:
        real_page_size = self.real_page_size_bytes
        if self.page_size_padded is not None:
            if self.page_size_padded < real_page_size:
                raise ValueError(
                    f"page_size_padded must be greater than or equal to the real page size, but got {self.page_size_padded} < {real_page_size}."
                )
            return self.page_size_padded
        return real_page_size

    @override
    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        if self.cache_mode == "streaming" and self.streaming_window_blocks:
            return self.streaming_window_blocks * self.page_size_bytes

        max_model_len = vllm_config.model_config.max_model_len
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        pcp_world_size = vllm_config.parallel_config.prefill_context_parallel_size
        if dcp_world_size * pcp_world_size > 1:
            max_model_len = cdiv(max_model_len, dcp_world_size * pcp_world_size)
        return cdiv(max_model_len, self.block_size) * self.page_size_bytes


@dataclass(frozen=True, kw_only=True)
class LServeKVCacheGroupSpec:
    """Task 10 wrapper for retrieval/streaming KV cache groups."""

    retrieval_spec: UniformTypeKVCacheSpecs
    streaming_spec: UniformTypeKVCacheSpecs
    retrieval_group: KVCacheGroupSpec
    streaming_group: KVCacheGroupSpec


def build_lserve_dual_group_specs(
    *,
    layer_names: Sequence[str],
    sp_attn_config: SpAttnConfig,
    block_size: int,
    head_dim: int,
    kv_dtype: LServeKVDType,
    kv_quant_granularity: LServeKVQuantGranularity,
    sparse_decode_mode: LServeSparseDecodeMode | int | bool = "sparse",
    sub_chunk_per_block: int = 4,
    page_size_padded: int | None = None,
) -> tuple[UniformTypeKVCacheSpecs, UniformTypeKVCacheSpecs]:
    """Build retrieval/streaming per-layer specs from ``SpAttnConfig``."""
    if len(layer_names) != sp_attn_config.num_layers:
        raise ValueError(
            f"layer_names length must equal SpAttnConfig.num_layers, but got {len(layer_names)} and {sp_attn_config.num_layers}."
        )
    if len(set(layer_names)) != len(layer_names):
        raise ValueError("layer_names must be unique.")

    retrieval_specs: dict[str, KVCacheSpec] = {}
    streaming_specs: dict[str, KVCacheSpec] = {}
    for layer_idx, layer_name in enumerate(layer_names):
        retrieval_specs[layer_name] = LServeKVCacheSpec(
            block_size=block_size,
            num_kv_heads=sp_attn_config.get_retrieval_head_count(layer_idx),
            head_dim=head_dim,
            kv_dtype=kv_dtype,
            kv_quant_granularity=kv_quant_granularity,
            cache_mode="retrieval",
            sparse_decode_mode=sparse_decode_mode,
            sub_chunk_per_block=sub_chunk_per_block,
            page_size_padded=page_size_padded,
        )
        streaming_specs[layer_name] = LServeKVCacheSpec(
            block_size=block_size,
            num_kv_heads=sp_attn_config.get_streaming_head_count(layer_idx),
            head_dim=head_dim,
            kv_dtype=kv_dtype,
            kv_quant_granularity=kv_quant_granularity,
            cache_mode="streaming",
            sparse_decode_mode=sparse_decode_mode,
            sub_chunk_per_block=sub_chunk_per_block,
            page_size_padded=page_size_padded,
            streaming_window_blocks=(
                cdiv(sp_attn_config.dec_attn_config.dec_sink_token, block_size)
                + cdiv(sp_attn_config.dec_attn_config.dec_local_token, block_size)
            ),
        )

    retrieval_group_spec = UniformTypeKVCacheSpecs(
        block_size=block_size,
        kv_cache_specs=retrieval_specs,
    )
    streaming_group_spec = UniformTypeKVCacheSpecs(
        block_size=block_size,
        kv_cache_specs=streaming_specs,
    )
    return retrieval_group_spec, streaming_group_spec


def build_lserve_dual_kv_cache_groups(
    *,
    layer_names: Sequence[str],
    sp_attn_config: SpAttnConfig,
    block_size: int,
    head_dim: int,
    kv_dtype: LServeKVDType,
    kv_quant_granularity: LServeKVQuantGranularity,
    sparse_decode_mode: LServeSparseDecodeMode | int | bool = "sparse",
    sub_chunk_per_block: int = 4,
    page_size_padded: int | None = None,
) -> tuple[KVCacheGroupSpec, KVCacheGroupSpec]:
    """Build retrieval and streaming ``KVCacheGroupSpec`` entries."""
    retrieval_spec, streaming_spec = build_lserve_dual_group_specs(
        layer_names=layer_names,
        sp_attn_config=sp_attn_config,
        block_size=block_size,
        head_dim=head_dim,
        kv_dtype=kv_dtype,
        kv_quant_granularity=kv_quant_granularity,
        sparse_decode_mode=sparse_decode_mode,
        sub_chunk_per_block=sub_chunk_per_block,
        page_size_padded=page_size_padded,
    )
    return (
        KVCacheGroupSpec(
            layer_names=list(layer_names),
            kv_cache_spec=retrieval_spec,
            physical_layer_names=list(layer_names),
        ),
        KVCacheGroupSpec(
            layer_names=list(layer_names),
            kv_cache_spec=streaming_spec,
            physical_layer_names=[
                make_lserve_streaming_cache_key(layer_name)
                for layer_name in layer_names
            ],
            allocate_only=True,
        ),
    )


def build_lserve_kv_cache_group_spec(
    *,
    layer_names: Sequence[str],
    sp_attn_config: SpAttnConfig,
    block_size: int,
    head_dim: int,
    kv_dtype: LServeKVDType,
    kv_quant_granularity: LServeKVQuantGranularity,
    sparse_decode_mode: LServeSparseDecodeMode | int | bool = "sparse",
    sub_chunk_per_block: int = 4,
    page_size_padded: int | None = None,
) -> LServeKVCacheGroupSpec:
    """Build ``LServeKVCacheGroupSpec`` from ``SpAttnConfig``."""
    retrieval_spec, streaming_spec = build_lserve_dual_group_specs(
        layer_names=layer_names,
        sp_attn_config=sp_attn_config,
        block_size=block_size,
        head_dim=head_dim,
        kv_dtype=kv_dtype,
        kv_quant_granularity=kv_quant_granularity,
        sparse_decode_mode=sparse_decode_mode,
        sub_chunk_per_block=sub_chunk_per_block,
        page_size_padded=page_size_padded,
    )
    retrieval_group, streaming_group = build_lserve_dual_kv_cache_groups(
        layer_names=layer_names,
        sp_attn_config=sp_attn_config,
        block_size=block_size,
        head_dim=head_dim,
        kv_dtype=kv_dtype,
        kv_quant_granularity=kv_quant_granularity,
        sparse_decode_mode=sparse_decode_mode,
        sub_chunk_per_block=sub_chunk_per_block,
        page_size_padded=page_size_padded,
    )
    return LServeKVCacheGroupSpec(
        retrieval_spec=retrieval_spec,
        streaming_spec=streaming_spec,
        retrieval_group=retrieval_group,
        streaming_group=streaming_group,
    )


def build_streaming_cyclic_block_table(
    block_ids: Sequence[int],
    *,
    sink_block_count: int,
    local_block_count: int,
    num_logical_blocks: int | None = None,
) -> list[int]:
    """Build sink-pinned streaming block table with cyclic local reuse."""
    if sink_block_count < 0:
        raise ValueError(
            f"sink_block_count must be non-negative, got {sink_block_count}."
        )
    if local_block_count < 0:
        raise ValueError(
            f"local_block_count must be non-negative, got {local_block_count}."
        )
    if any(block_id < 0 for block_id in block_ids):
        raise ValueError("block_ids must be non-negative.")

    capacity = sink_block_count + local_block_count
    if num_logical_blocks is None:
        num_logical_blocks = len(block_ids)
    if num_logical_blocks < 0:
        raise ValueError(
            f"num_logical_blocks must be non-negative, got {num_logical_blocks}."
        )

    if capacity == 0 or num_logical_blocks == 0:
        return []

    if num_logical_blocks <= capacity:
        if len(block_ids) < num_logical_blocks:
            raise ValueError(
                f"block_ids must provide enough physical IDs for requested logical length {num_logical_blocks}, but got {len(block_ids)} IDs."
            )
        return list(block_ids[:num_logical_blocks])

    if len(block_ids) < capacity:
        raise ValueError(
            f"block_ids must contain at least sink_block_count + local_block_count entries when num_logical_blocks exceeds capacity; got len(block_ids)={len(block_ids)}, capacity={capacity}."
        )
    if local_block_count == 0:
        raise ValueError(
            "num_logical_blocks cannot exceed sink_block_count when local_block_count is zero."
        )

    table = list(block_ids[:capacity])
    for logical_idx in range(capacity, num_logical_blocks):
        alias_idx = sink_block_count + ((logical_idx - sink_block_count) %
                                        local_block_count)
        table.append(table[alias_idx])
    return table


def build_lserve_per_layer_block_tables(
    *,
    retrieval_block_ids: Sequence[int],
    streaming_block_ids: Sequence[int],
    sp_attn_config: SpAttnConfig,
    sink_block_count: int,
    local_block_count: int,
    num_streaming_logical_blocks: int | None = None,
) -> tuple[list[list[int]], list[list[int]]]:
    """Build per-layer retrieval and streaming block tables."""
    streaming_table = build_streaming_cyclic_block_table(
        streaming_block_ids,
        sink_block_count=sink_block_count,
        local_block_count=local_block_count,
        num_logical_blocks=num_streaming_logical_blocks,
    )
    retrieval_table = list(retrieval_block_ids)

    layer_retrieval_tables: list[list[int]] = []
    layer_streaming_tables: list[list[int]] = []
    for layer_idx in range(sp_attn_config.num_layers):
        if sp_attn_config.get_retrieval_head_count(layer_idx) > 0:
            layer_retrieval_tables.append(list(retrieval_table))
        else:
            layer_retrieval_tables.append([])

        if sp_attn_config.get_streaming_head_count(layer_idx) > 0:
            layer_streaming_tables.append(list(streaming_table))
        else:
            layer_streaming_tables.append([])

    return layer_retrieval_tables, layer_streaming_tables


def translate_block_ids_to_kv_ptrs(
    block_ids: Sequence[int],
    *,
    base_k_ptr: int,
    base_v_ptr: int,
    bytes_per_block_k: int,
    bytes_per_block_v: int,
) -> tuple[list[int], list[int]]:
    """Translate block IDs into absolute K/V memory pointers.

    ``bytes_per_block_k`` and ``bytes_per_block_v`` must already be byte-based
    strides for one physical block, not element counts.

    When ``block_ids`` is empty (e.g. a layer with 0 KV heads in one of the
    LServe groups), the byte sizes are irrelevant and may legitimately be 0.
    We return empty lists immediately in that case.
    """
    # Early return for layers with no blocks (0 KV heads in this group).
    if len(block_ids) == 0:
        return [], []

    if bytes_per_block_k <= 0:
        raise ValueError(
            f"bytes_per_block_k must be positive, got {bytes_per_block_k}."
        )
    if bytes_per_block_v <= 0:
        raise ValueError(
            f"bytes_per_block_v must be positive, got {bytes_per_block_v}."
        )
    if any(block_id < 0 for block_id in block_ids):
        raise ValueError("block_ids must be non-negative.")

    k_ptrs = [base_k_ptr + block_id * bytes_per_block_k for block_id in block_ids]
    v_ptrs = [base_v_ptr + block_id * bytes_per_block_v for block_id in block_ids]
    return k_ptrs, v_ptrs
