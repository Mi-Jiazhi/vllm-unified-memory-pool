# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock

import pytest
import torch

import vllm.models.deepseek_v4.sparse_mla as sparse_mla
from vllm.models.deepseek_v4.sparse_mla import (
    DeepseekV4FlashMLAMetadataBuilder,
)
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
)
from vllm.v1.worker.gpu.attn_utils import build_block_tables_by_layer

pytestmark = pytest.mark.cpu_test

CSA_LAYER_2 = "model.layers.2.self_attn"
CSA_LAYER_4 = "model.layers.4.self_attn"
INDEXER_LAYER = "model.layers.2.self_attn.indexer.k_cache"


def make_spec(*, compress_ratio: int = 4) -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=64 if compress_ratio == 4 else 256,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=compress_ratio,
        model_version="deepseek_v4",
    )


def make_common_metadata(
    fallback_table: torch.Tensor,
    block_table_by_layer: dict[str, torch.Tensor],
) -> CommonAttentionMetadata:
    query_start_loc = torch.tensor([0, 1], dtype=torch.int32)
    seq_lens = torch.tensor([1], dtype=torch.int32)
    return CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        num_reqs=1,
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=1,
        block_table_tensor=fallback_table,
        slot_mapping=torch.tensor([0], dtype=torch.int64),
        block_table_by_layer=block_table_by_layer,
        positions=torch.tensor([0], dtype=torch.int64),
    )


def make_csa_builder(layer_name: str) -> DeepseekV4FlashMLAMetadataBuilder:
    builder = object.__new__(DeepseekV4FlashMLAMetadataBuilder)
    builder.layer_names = [layer_name]
    builder.kv_cache_spec = make_spec()
    builder.compress_ratio = 4
    builder.topk_tokens = 1
    builder.req_id_per_token_buffer = torch.empty(1, dtype=torch.int32)
    builder.compressed_slot_mapping_buffer = torch.empty(1, dtype=torch.int64)
    builder.device = torch.device("cpu")
    return builder


def test_worker_maps_each_layer_to_its_group_block_table():
    csa_2_table = torch.tensor([[2, 3]], dtype=torch.int32)
    csa_4_table = torch.tensor([[4, 5]], dtype=torch.int32)
    indexer_table = torch.tensor([[20]], dtype=torch.int32)
    config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec([CSA_LAYER_2], make_spec()),
            KVCacheGroupSpec([CSA_LAYER_4], make_spec()),
            KVCacheGroupSpec(
                [INDEXER_LAYER],
                make_spec(compress_ratio=1),
            ),
        ],
    )

    block_table_by_layer = build_block_tables_by_layer(
        (csa_2_table, csa_4_table, indexer_table),
        config,
    )

    assert block_table_by_layer[CSA_LAYER_2] is csa_2_table
    assert block_table_by_layer[CSA_LAYER_4] is csa_4_table
    assert block_table_by_layer[INDEXER_LAYER] is indexer_table


def test_csa_metadata_builder_selects_current_layer_table(
    monkeypatch: pytest.MonkeyPatch,
):
    fallback_table = torch.tensor([[99]], dtype=torch.int32)
    csa_2_table = torch.tensor([[11]], dtype=torch.int32)
    csa_4_table = torch.tensor([[22]], dtype=torch.int32)
    common = make_common_metadata(
        fallback_table,
        {
            CSA_LAYER_2: csa_2_table,
            CSA_LAYER_4: csa_4_table,
            INDEXER_LAYER: torch.tensor([[33]], dtype=torch.int32),
        },
    )
    captured: dict[str, torch.Tensor] = {}

    def fake_compressed_slot_mapping(
        num_actual_tokens,
        query_start_loc,
        seq_lens,
        block_table,
        storage_block_size,
        compress_ratio,
        out,
    ):
        del (
            query_start_loc,
            seq_lens,
            storage_block_size,
            compress_ratio,
        )
        captured["block_table"] = block_table
        out[:num_actual_tokens].zero_()
        return out[:num_actual_tokens]

    monkeypatch.setattr(
        sparse_mla,
        "get_compressed_slot_mapping",
        fake_compressed_slot_mapping,
    )
    monkeypatch.setattr(
        sparse_mla,
        "np_to_pinned_tensor",
        torch.from_numpy,
    )

    metadata = make_csa_builder(CSA_LAYER_2).build(
        common_prefix_len=0,
        common_attn_metadata=common,
    )

    torch.testing.assert_close(captured["block_table"], csa_2_table)
    assert metadata.block_table is csa_2_table
    assert metadata.block_table is not fallback_table


def test_swapping_layer_tables_is_observable(
    monkeypatch: pytest.MonkeyPatch,
):
    expected_table = torch.tensor([[11]], dtype=torch.int32)
    wrong_table = torch.tensor([[22]], dtype=torch.int32)
    common = make_common_metadata(
        torch.tensor([[99]], dtype=torch.int32),
        {
            CSA_LAYER_2: wrong_table,
            CSA_LAYER_4: expected_table,
        },
    )
    monkeypatch.setattr(
        sparse_mla,
        "get_compressed_slot_mapping",
        lambda num_actual_tokens, *args, out, **kwargs: out[:num_actual_tokens],
    )
    monkeypatch.setattr(
        sparse_mla,
        "np_to_pinned_tensor",
        torch.from_numpy,
    )

    metadata = make_csa_builder(CSA_LAYER_2).build(
        common_prefix_len=0,
        common_attn_metadata=common,
    )

    with pytest.raises(AssertionError):
        torch.testing.assert_close(metadata.block_table, expected_table)


def test_missing_layer_table_fails_closed():
    common = make_common_metadata(
        torch.tensor([[99]], dtype=torch.int32),
        {CSA_LAYER_4: torch.tensor([[22]], dtype=torch.int32)},
    )

    with pytest.raises(KeyError, match=CSA_LAYER_2):
        common.for_layer(CSA_LAYER_2)


def test_duplicate_layer_group_mapping_is_rejected():
    table_0 = torch.tensor([[1]], dtype=torch.int32)
    table_1 = torch.tensor([[2]], dtype=torch.int32)
    config = MagicMock()
    config.kv_cache_groups = [
        MagicMock(layer_names=[CSA_LAYER_2]),
        MagicMock(layer_names=[CSA_LAYER_2]),
    ]

    with pytest.raises(ValueError, match="multiple groups"):
        build_block_tables_by_layer((table_0, table_1), config)
