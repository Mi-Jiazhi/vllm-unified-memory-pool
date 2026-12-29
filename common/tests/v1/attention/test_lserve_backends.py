# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from vllm.config import VllmConfig
from vllm.v1.attention.backend import CommonAttentionMetadata
import vllm.v1.attention.backends.lserve as lserve_backend
from vllm.v1.attention.backends.lserve import (
    LServeAttentionMetadataBuilder,
    LServeDecodeAttention,
)
from vllm.v1.kv_cache_interface import AttentionSpec

pytestmark = pytest.mark.cpu_test


def _dummy_vllm_config() -> VllmConfig:
    return cast(
        VllmConfig,
        SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context={}),
            lserve_sp_attn_config=None,
        ),
    )


def _make_common_attention_metadata() -> CommonAttentionMetadata:
    query_start_loc = torch.tensor([0, 2, 4], dtype=torch.int32)
    seq_lens = torch.tensor([6, 8], dtype=torch.int32)
    return CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        seq_lens=seq_lens,
        num_reqs=2,
        num_actual_tokens=4,
        max_query_len=2,
        max_seq_len=8,
        block_table_tensor=torch.tensor([[10, 11], [20, 21]], dtype=torch.int32),
        slot_mapping=torch.arange(4, dtype=torch.int64),
        causal=True,
        lserve_retrieval_block_tables=(
            [[100, 101], [110]],
            [[200], [210, 211]],
            [[300, 301, 302], [310]],
        ),
        lserve_streaming_block_tables=(
            [[400], [410, 411]],
            [[500, 501], [510]],
            [[600], [610, 611, 612]],
        ),
        lserve_retrieval_kv_layouts=(
            (1000, 2000, 128, 128),
            (3000, 4000, 256, 256),
            (5000, 6000, 512, 512),
        ),
        lserve_streaming_kv_layouts=(
            (7000, 8000, 64, 64),
            (9000, 10000, 128, 128),
            (11000, 12000, 256, 256),
        ),
        lserve_retrieval_context_lens=torch.tensor([5, 7], dtype=torch.int32),
        lserve_streaming_context_lens=torch.tensor([3, 4], dtype=torch.int32),
        lserve_head_mask_type=torch.tensor(
            [[1, 0, 1, 0], [0, 0, 1, 1], [1, 1, 0, 0]],
            dtype=torch.int32,
        ),
        lserve_kv_page_indices=torch.tensor([9, 8, 7, 6], dtype=torch.int32),
        lserve_cu_seqlens=torch.tensor([0, 2, 4], dtype=torch.int32),
        lserve_padding_offsets=torch.tensor([0, 0, 1, 1], dtype=torch.int32),
        is_prefilling=torch.tensor([True, True]),
    )


def _make_builder(layer_names: list[str]) -> LServeAttentionMetadataBuilder:
    """Construct a CPU-side metadata builder for focused unit tests."""
    return LServeAttentionMetadataBuilder(
        kv_cache_spec=AttentionSpec(
            block_size=16,
            num_kv_heads=4,
            head_size=128,
            dtype=torch.float16,
        ),
        layer_names=layer_names,
        vllm_config=_dummy_vllm_config(),
        device=torch.device("cpu"),
    )


def _make_decode_attention(layer_idx: int = 0) -> LServeDecodeAttention:
    """Construct a decode dispatcher instance for metadata-alignment tests."""
    return LServeDecodeAttention(
        layer_idx=layer_idx,
        head_dim=128,
        memory_max_len=4096,
        tokens_per_block=16,
        rotary_embedding_dim=128,
        rotary_base=10000.0,
        kv_quant_granularity="fine_grained",
        sparse_decode_mode="sparse",
    )


def test_metadata_builder_matches_layerwise_normalization_and_ranking() -> None:
    """Verify layer-wise tables and context tensors are normalized as expected."""
    metadata = _make_builder(["layers.2.attn", "layers.0.attn"]).build(
        0,
        _make_common_attention_metadata(),
    )

    assert metadata.layer_indices == (2, 0)
    assert torch.equal(
        metadata.retrieval_block_tables[0],
        torch.tensor([[300, 301, 302], [310, -1, -1]], dtype=torch.int32),
    )
    assert torch.equal(
        metadata.streaming_block_tables[1],
        torch.tensor([[400, -1], [410, 411]], dtype=torch.int32),
    )
    assert torch.equal(
        metadata.head_rank_table[0],
        torch.tensor([0, 1, 0, 1], dtype=torch.int32),
    )
    assert torch.equal(
        metadata.head_rank_table[1],
        torch.tensor([0, 0, 1, 1], dtype=torch.int32),
    )
    assert metadata.num_retrieval_kv_heads == (2, 2)
    assert metadata.num_streaming_kv_heads == (2, 2)
    assert torch.equal(metadata.retrieval_context_lens, torch.tensor([5, 7], dtype=torch.int32))
    assert torch.equal(metadata.streaming_context_lens, torch.tensor([3, 4], dtype=torch.int32))
    assert metadata.is_prompt is True


def test_metadata_builder_uses_common_tensor_fallbacks_when_lserve_fields_absent() -> None:
    """Verify common metadata fields backfill optional LSERVE-specific tensors."""
    common_metadata = replace(
        _make_common_attention_metadata(),
        lserve_retrieval_context_lens=None,
        lserve_streaming_context_lens=None,
        lserve_cu_seqlens=None,
        lserve_padding_offsets=None,
        lserve_kv_page_indices=None,
        is_prefilling=torch.tensor([False, False]),
        max_query_len=1,
    )

    metadata = _make_builder(["layers.0.attn"]).build(0, common_metadata)

    assert torch.equal(metadata.retrieval_context_lens, common_metadata.seq_lens)
    assert torch.equal(metadata.streaming_context_lens, common_metadata.seq_lens)
    assert metadata.cu_seqlens is not None
    assert torch.equal(metadata.cu_seqlens, common_metadata.query_start_loc)
    assert metadata.padding_offsets is None
    assert metadata.kv_page_indices is None
    assert metadata.is_prompt is False


def test_metadata_builder_accepts_pointer_table_tensors() -> None:
    """Verify prebuilt pointer-table tensors pass through without densifying."""
    common_metadata = replace(
        _make_common_attention_metadata(),
        lserve_retrieval_block_tables=(
            torch.tensor(
                [
                    [[1000, 1100], [2000, 2100]],
                    [[3000, 0], [4000, 0]],
                ],
                dtype=torch.int64,
            ),
        ),
        lserve_streaming_block_tables=(
            torch.tensor(
                [
                    [[5000, 0, 0], [6000, 0, 0]],
                    [[7000, 7100, 7200], [8000, 8100, 8200]],
                ],
                dtype=torch.int64,
            ),
        ),
        lserve_head_mask_type=torch.tensor([[1, 0, 1, 0]], dtype=torch.int32),
    )

    metadata = _make_builder(["layers.0.attn"]).build(0, common_metadata)

    assert metadata.retrieval_block_tables[0].dtype == torch.int64
    assert metadata.streaming_block_tables[0].dtype == torch.int64
    assert metadata.retrieval_block_tables[0].shape == (2, 2, 2)
    assert metadata.streaming_block_tables[0].shape == (2, 2, 3)
    assert metadata.max_retrieval_block_table_len == 2
    assert metadata.max_streaming_block_table_len == 3


def test_pk_fetch_uses_global_layer_idx_not_group_local_position() -> None:
    """Verify PK request headers use the stable global layer key."""
    decode_attn = _make_decode_attention(layer_idx=7)
    metadata = _make_builder(["layers.7.attn"]).build(
        0,
        _make_common_attention_metadata(),
    )

    assert metadata.layer_indices == (7,)
    assert decode_attn._resolve_layer_position(metadata) == 0
    assert decode_attn._pk_fetch_layer_idx(metadata) == 7


def test_pk_fetch_builds_row_to_slot_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Part B request-index to producer-slot metadata construction."""
    decode_attn = _make_decode_attention()
    metadata = _make_builder(["layers.0.attn"]).build(
        0,
        _make_common_attention_metadata(),
    )
    metadata = replace(metadata, req_ids=("req-a", "req-b"))

    class _FakeConnector:
        def get_lserve_pk_slot_for_request(self, request_id: str):
            return {"req-a": (3, 11), "req-b": (5, 13)}[request_id]

    monkeypatch.setattr(
        lserve_backend, "get_kv_transfer_group", lambda: _FakeConnector(),
    )

    row_to_slot, row_to_slot_epoch, num_requests = (
        decode_attn._get_unified_kv_row_to_slot_tensors(
            metadata,
            device=torch.device("cpu"),
        )
    )

    assert num_requests == 2
    assert torch.equal(row_to_slot, torch.tensor([3, 5], dtype=torch.int32))
    assert torch.equal(row_to_slot_epoch, torch.tensor([11, 13], dtype=torch.int32))


def test_metadata_builder_requires_lserve_specific_fields() -> None:
    """Verify the builder rejects inputs missing required LSERVE tables/masks."""
    common_metadata = replace(
        _make_common_attention_metadata(),
        lserve_retrieval_block_tables=None,
        lserve_streaming_block_tables=None,
        lserve_head_mask_type=None,
    )

    with pytest.raises(ValueError, match="requires"):
        _ = _make_builder(["layers.0.attn"]).build(0, common_metadata)


def test_decode_inputs_expand_request_metadata_to_query_rows() -> None:
    """Verify packed decode rows repeat request-level metadata per query row."""
    decode_attn = _make_decode_attention()
    metadata = _make_builder(["layers.0.attn"]).build(
        0,
        _make_common_attention_metadata(),
    )

    retrieval_bt, streaming_bt, *_ = decode_attn._get_layer_decode_inputs(metadata)
    q = torch.zeros((4, 4, 128), dtype=torch.float16)

    expanded_retrieval_bt, expanded_streaming_bt, expanded_lengths = (
        decode_attn._maybe_expand_decode_inputs(
            q,
            metadata,
            retrieval_bt,
            streaming_bt,
            metadata.retrieval_context_lens,
        )
    )

    assert expanded_retrieval_bt.shape[0] == 4
    assert expanded_streaming_bt.shape[0] == 4
    assert torch.equal(expanded_lengths, torch.tensor([5, 5, 7, 7], dtype=torch.int32))
    assert torch.equal(expanded_retrieval_bt[0], retrieval_bt[0])
    assert torch.equal(expanded_retrieval_bt[1], retrieval_bt[0])
    assert torch.equal(expanded_retrieval_bt[2], retrieval_bt[1])
    assert torch.equal(expanded_retrieval_bt[3], retrieval_bt[1])


def test_decode_inputs_keep_request_metadata_when_rows_match_requests() -> None:
    """Verify request-level decode metadata is reused when no packing exists."""
    decode_attn = _make_decode_attention()
    metadata = _make_builder(["layers.0.attn"]).build(
        0,
        _make_common_attention_metadata(),
    )

    retrieval_bt, streaming_bt, *_ = decode_attn._get_layer_decode_inputs(metadata)
    q = torch.zeros((2, 4, 128), dtype=torch.float16)

    kept_retrieval_bt, kept_streaming_bt, kept_lengths = (
        decode_attn._maybe_expand_decode_inputs(
            q,
            metadata,
            retrieval_bt,
            streaming_bt,
            metadata.retrieval_context_lens,
        )
    )

    assert kept_retrieval_bt is retrieval_bt
    assert kept_streaming_bt is streaming_bt
    assert kept_lengths is metadata.retrieval_context_lens


def test_decode_inputs_keep_metadata_when_query_rows_do_not_match_cu_seqlens() -> None:
    """Verify unknown layouts do not trigger unsafe decode metadata expansion."""
    decode_attn = _make_decode_attention()
    metadata = _make_builder(["layers.0.attn"]).build(
        0,
        _make_common_attention_metadata(),
    )
    retrieval_bt, streaming_bt, *_ = decode_attn._get_layer_decode_inputs(metadata)
    q = torch.zeros((3, 4, 128), dtype=torch.float16)

    kept_retrieval_bt, kept_streaming_bt, kept_lengths = (
        decode_attn._maybe_expand_decode_inputs(
            q,
            metadata,
            retrieval_bt,
            streaming_bt,
            metadata.retrieval_context_lens,
        )
    )

    assert kept_retrieval_bt is retrieval_bt
    assert kept_streaming_bt is streaming_bt
    assert kept_lengths is metadata.retrieval_context_lens
