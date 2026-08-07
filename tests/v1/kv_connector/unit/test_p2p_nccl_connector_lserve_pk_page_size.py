# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Part A (D1): authoritative per-layer retrieval page-size source.

Guards that the PK path derives retrieval page geometry per layer (varying with
``get_retrieval_head_count``) from the same source the host path trusts, and
never collapses to a single first-tensor scalar.
"""

import json
from pathlib import Path

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_nccl_connector import (
    P2pNcclConnector,
)
from vllm.lserve.attn_config import SpAttnConfig
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.lserve_kv_cache import build_lserve_dual_kv_cache_groups

from .utils import create_vllm_config

pytestmark = pytest.mark.cpu_test

NUM_BLOCKS = 4


def _make_local_model_dir(tmp_path: Path) -> str:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "num_hidden_layers": 3,
                "vocab_size": 32,
                "max_position_embeddings": 128,
            }
        ),
        encoding="utf-8",
    )
    return str(tmp_path)


def _make_kv_cache_config() -> KVCacheConfig:
    # 3 layers with retrieval head counts 1, 2, 4 -> 3 distinct retrieval page
    # sizes. num_kv_heads=4, head_dim must keep block divisible by sub_chunk.
    retrieval_group, streaming_group = build_lserve_dual_kv_cache_groups(
        layer_names=["model.layers.0", "model.layers.1", "model.layers.2"],
        sp_attn_config=SpAttnConfig(
            num_layers=3,
            num_kv_heads=4,
            full_attention_heads=torch.tensor(
                [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.int32
            ),
        ),
        block_size=8,
        head_dim=16,
        kv_dtype="int8",
        kv_quant_granularity="fine_grained",
        sparse_decode_mode="dense",
    )
    return KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[retrieval_group, streaming_group],
        lserve_group_pairs={0: 1},
    )


def _make_zero_retrieval_head_kv_cache_config() -> KVCacheConfig:
    retrieval_group, streaming_group = build_lserve_dual_kv_cache_groups(
        layer_names=["model.layers.0", "model.layers.1", "model.layers.2"],
        sp_attn_config=SpAttnConfig(
            num_layers=3,
            num_kv_heads=4,
            full_attention_heads=torch.tensor(
                [[1, 0, 0, 0], [0, 0, 0, 0], [1, 1, 0, 0]],
                dtype=torch.int32,
            ),
        ),
        block_size=8,
        head_dim=16,
        kv_dtype="int8",
        kv_quant_granularity="fine_grained",
        sparse_decode_mode="dense",
    )
    return KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[retrieval_group, streaming_group],
        lserve_group_pairs={0: 1},
    )


def _make_connector(tmp_path: Path, kv_cache_config: KVCacheConfig) -> P2pNcclConnector:
    cfg = create_vllm_config(
        model=_make_local_model_dir(tmp_path / "model"),
        kv_connector="P2pNcclConnector",
        kv_role="kv_producer",
    )
    return P2pNcclConnector(
        cfg,
        role=KVConnectorRole.SCHEDULER,
        kv_cache_config=kv_cache_config,
    )


def _bind_retrieval_raw_tensors(conn: P2pNcclConnector) -> dict[str, int]:
    """Bind raw tensors sized exactly spec.page_size_bytes * num_blocks per layer.

    Returns expected per-layer page bytes keyed by layer name.
    """
    raw: dict[str, torch.Tensor] = {}
    expected: dict[str, int] = {}
    for layer_name, info in conn._lserve_layer_info.items():
        retrieval_spec = info[3]
        page_bytes = retrieval_spec.page_size_bytes
        raw[layer_name] = torch.zeros(page_bytes * NUM_BLOCKS, dtype=torch.int8)
        expected[layer_name] = page_bytes
    conn._kv_cache_raw_tensors = raw
    return expected


def test_per_layer_page_table_varies_and_matches_spec(tmp_path: Path) -> None:
    conn = _make_connector(tmp_path, _make_kv_cache_config())
    expected = _bind_retrieval_raw_tensors(conn)

    page_table = conn._lserve_retrieval_page_table()
    from vllm.model_executor.models.utils import extract_layer_index

    # Keyed by global layer_idx; page bytes match each layer's spec.
    for layer_name, page_bytes in expected.items():
        li = extract_layer_index(layer_name)
        assert li in page_table
        _, got = page_table[li]
        assert got == page_bytes

    # The three layers (1,2,4 retrieval heads) have DISTINCT page sizes.
    distinct = {pb for _, pb in page_table.values()}
    assert len(distinct) == 3


def test_page_table_skips_zero_retrieval_head_layers(tmp_path: Path) -> None:
    conn = _make_connector(tmp_path, _make_zero_retrieval_head_kv_cache_config())
    expected = _bind_retrieval_raw_tensors(conn)
    from vllm.model_executor.models.utils import extract_layer_index

    page_table = conn._lserve_retrieval_page_table()
    zero_layer_idx = extract_layer_index("model.layers.1")

    assert zero_layer_idx not in page_table
    assert conn._max_retrieval_page_bytes() == max(
        page_bytes
        for layer_name, page_bytes in expected.items()
        if layer_name != "model.layers.1"
    )


def test_pk_ipc_layer_inputs_are_dense_by_global_layer(tmp_path: Path) -> None:
    conn = _make_connector(tmp_path, _make_zero_retrieval_head_kv_cache_config())
    expected = _bind_retrieval_raw_tensors(conn)

    kv_pools, page_bytes_per_layer, layer_to_group = (
        conn._build_lserve_pk_ipc_layer_inputs()
    )

    assert layer_to_group == [0, -1, 0]
    assert len(kv_pools) == 3
    assert len(page_bytes_per_layer) == 3
    assert page_bytes_per_layer[0] == expected["model.layers.0"]
    # Zero-retrieval layer is unreachable through layer_to_group=-1, but the
    # dense descriptor array still needs a valid placeholder entry.
    assert page_bytes_per_layer[1] == expected["model.layers.0"]
    assert page_bytes_per_layer[2] == expected["model.layers.2"]


def test_max_retrieval_page_bytes_is_largest(tmp_path: Path) -> None:
    conn = _make_connector(tmp_path, _make_kv_cache_config())
    expected = _bind_retrieval_raw_tensors(conn)
    assert conn._max_retrieval_page_bytes() == max(expected.values())


def test_pk_infer_page_size_uses_max_not_first_tensor(tmp_path: Path) -> None:
    conn = _make_connector(tmp_path, _make_kv_cache_config())
    expected = _bind_retrieval_raw_tensors(conn)
    max_bytes = max(expected.values())
    min_bytes = min(expected.values())
    inferred = conn._pk_infer_page_size()
    # Regression for the original bug: never returns a smaller (per-layer) scalar.
    assert inferred == max_bytes
    assert inferred != min_bytes


def test_mps_segment_payload_dedupes_segments_and_tracks_offsets() -> None:
    segments, layers = P2pNcclConnector._build_lserve_pk_segment_payload_from_ranges(
        [
            {
                "layer_idx": 0,
                "segment_base": 0x1000,
                "segment_size": 0x10000,
                "data_ptr": 0x1200,
                "tensor_num_bytes": 0x1000,
                "page_bytes": 256,
                "handle": b"segment-a",
            },
            {
                "layer_idx": 1,
                "segment_base": 0x1000,
                "segment_size": 0x10000,
                "data_ptr": 0x2200,
                "tensor_num_bytes": 0x2000,
                "page_bytes": 512,
                "handle": b"segment-a",
            },
            {
                "layer_idx": 2,
                "segment_base": 0x9000,
                "segment_size": 0x8000,
                "data_ptr": 0x9000,
                "tensor_num_bytes": 0x1000,
                "page_bytes": 1024,
                "handle": b"segment-b",
            },
        ]
    )

    assert [segment["segment_id"] for segment in segments] == [0, 1]
    assert [segment["handle"] for segment in segments] == [
        b"segment-a",
        b"segment-b",
    ]
    assert [layer["segment_id"] for layer in layers] == [0, 0, 1]
    assert [layer["tensor_offset"] for layer in layers] == [0x200, 0x1200, 0]
    assert [layer["page_bytes"] for layer in layers] == [256, 512, 1024]


def test_mps_segment_payload_rejects_out_of_range_view() -> None:
    with pytest.raises(ValueError, match="exceeds CUDA segment range"):
        P2pNcclConnector._build_lserve_pk_segment_payload_from_ranges(
            [
                {
                    "layer_idx": 0,
                    "segment_base": 0x1000,
                    "segment_size": 0x100,
                    "data_ptr": 0x1080,
                    "tensor_num_bytes": 0x100,
                    "page_bytes": 256,
                    "handle": b"segment-a",
                },
            ]
        )


def test_page_table_mismatch_hard_errors(tmp_path: Path) -> None:
    conn = _make_connector(tmp_path, _make_kv_cache_config())
    _bind_retrieval_raw_tensors(conn)
    # Corrupt one layer's raw tensor so inferred page size != spec.
    bad_layer = next(iter(conn._lserve_layer_info))
    conn._kv_cache_raw_tensors[bad_layer] = torch.zeros(
        conn._kv_cache_raw_tensors[bad_layer].numel() + NUM_BLOCKS,
        dtype=torch.int8,
    )
    with pytest.raises(ValueError, match="retrieval page size mismatch"):
        conn._lserve_retrieval_page_table()


def test_page_table_empty_without_raw_tensors(tmp_path: Path) -> None:
    conn = _make_connector(tmp_path, _make_kv_cache_config())
    # No raw tensors bound yet.
    assert conn._lserve_retrieval_page_table() == {}
    assert conn._max_retrieval_page_bytes() == 0
