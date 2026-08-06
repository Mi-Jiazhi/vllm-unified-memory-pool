# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Part 0 (D3): global ``layer_idx`` keying for the PK per-layer tables.

The PK persistent kernel must key per-layer geometry and the per-request block
table by the global ``layer_idx`` (stable across AttentionGroups), not the
group-local ``layer_position`` (which collides across groups). These tests
exercise ``_build_lserve_pk_layer_to_group_table`` directly, including a
multi-retrieval-group config where a ``layer_position``-keyed table would have
collided.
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
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec
from vllm.v1.lserve_kv_cache import (
    LServeKVCacheSpec,
    build_lserve_dual_kv_cache_groups,
    make_lserve_streaming_cache_key,
)

from .utils import create_vllm_config

pytestmark = pytest.mark.cpu_test


def _make_local_model_dir(tmp_path: Path) -> str:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "num_hidden_layers": 4,
                "vocab_size": 32,
                "max_position_embeddings": 128,
            }
        ),
        encoding="utf-8",
    )
    return str(tmp_path)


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


def _single_group_config() -> KVCacheConfig:
    """One retrieval group covering layers 0..2 (layer 3 has no retrieval head)."""
    retrieval_group, streaming_group = build_lserve_dual_kv_cache_groups(
        layer_names=["model.layers.0", "model.layers.1", "model.layers.2"],
        sp_attn_config=SpAttnConfig(
            num_layers=3,
            num_kv_heads=2,
            full_attention_heads=torch.tensor(
                [[1, 0], [1, 1], [1, 0]], dtype=torch.int32
            ),
        ),
        block_size=4,
        head_dim=2,
        kv_dtype="int8",
        kv_quant_granularity="fine_grained",
        sparse_decode_mode="dense",
    )
    return KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[retrieval_group, streaming_group],
        lserve_group_pairs={0: 1},
    )


def _retrieval_spec(num_kv_heads: int) -> LServeKVCacheSpec:
    return LServeKVCacheSpec(
        block_size=4,
        num_kv_heads=num_kv_heads,
        head_dim=2,
        kv_dtype="int8",
        kv_quant_granularity="fine_grained",
        cache_mode="retrieval",
        sparse_decode_mode="dense",
    )


def _streaming_spec(num_kv_heads: int) -> LServeKVCacheSpec:
    return LServeKVCacheSpec(
        block_size=4,
        num_kv_heads=num_kv_heads,
        head_dim=2,
        kv_dtype="int8",
        kv_quant_granularity="fine_grained",
        cache_mode="streaming",
        sparse_decode_mode="dense",
    )


def _multi_retrieval_group_config() -> KVCacheConfig:
    """Two retrieval groups, mimicking the AttentionGroup split by spec.

    Group 0 (retrieval) holds layer 0; group 2 (retrieval) holds layer 1. Each
    is paired with its own streaming group. Within their respective metadata
    builders BOTH layer 0 and layer 1 would be ``layer_position == 0`` — so a
    position-keyed global table would collide. The global ``layer_idx`` keying
    must keep them distinct.
    """
    # group 0: retrieval for layer 0
    g0 = KVCacheGroupSpec(
        layer_names=["model.layers.0"],
        kv_cache_spec=_retrieval_spec(1),
        physical_layer_names=["model.layers.0"],
    )
    # group 1: streaming for layer 0
    g1 = KVCacheGroupSpec(
        layer_names=["model.layers.0"],
        kv_cache_spec=_streaming_spec(1),
        physical_layer_names=[make_lserve_streaming_cache_key("model.layers.0")],
        allocate_only=True,
    )
    # group 2: retrieval for layer 1 (different head count -> different spec/group)
    g2 = KVCacheGroupSpec(
        layer_names=["model.layers.1"],
        kv_cache_spec=_retrieval_spec(2),
        physical_layer_names=["model.layers.1"],
    )
    # group 3: streaming for layer 1
    g3 = KVCacheGroupSpec(
        layer_names=["model.layers.1"],
        kv_cache_spec=_streaming_spec(2),
        physical_layer_names=[make_lserve_streaming_cache_key("model.layers.1")],
        allocate_only=True,
    )
    return KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[g0, g1, g2, g3],
        lserve_group_pairs={0: 1, 2: 3},
    )


def test_layer_to_group_table_single_group(tmp_path: Path) -> None:
    conn = _make_connector(tmp_path, _single_group_config())
    table = conn._build_lserve_pk_layer_to_group_table()
    # Layers 0,1,2 are retrieval group 0; index range is dense 0..2.
    assert table == [0, 0, 0]


def test_layer_to_group_table_multi_group_no_collision(tmp_path: Path) -> None:
    conn = _make_connector(tmp_path, _multi_retrieval_group_config())
    table = conn._build_lserve_pk_layer_to_group_table()
    # Global layer_idx keying keeps the two groups distinct:
    #   layer 0 -> retrieval group 0, layer 1 -> retrieval group 2.
    assert table[0] == 0
    assert table[1] == 2
    # A position-keyed table would have mapped BOTH to position 0 -> collision.
    assert table[0] != table[1]


def test_layer_to_group_table_sentinel_for_zero_retrieval_heads(
    tmp_path: Path,
) -> None:
    retrieval_group, streaming_group = build_lserve_dual_kv_cache_groups(
        layer_names=["model.layers.0", "model.layers.1", "model.layers.2"],
        sp_attn_config=SpAttnConfig(
            num_layers=3,
            num_kv_heads=2,
            full_attention_heads=torch.tensor(
                [[1, 0], [0, 0], [1, 1]], dtype=torch.int32
            ),
        ),
        block_size=4,
        head_dim=2,
        kv_dtype="int8",
        kv_quant_granularity="fine_grained",
        sparse_decode_mode="dense",
    )
    config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[retrieval_group, streaming_group],
        lserve_group_pairs={0: 1},
    )
    conn = _make_connector(tmp_path, config)

    table = conn._build_lserve_pk_layer_to_group_table()

    # Layer 1 exists in the LServe metadata but has no retrieval heads, so the
    # kernel-facing table must keep the -1 sentinel instead of mapping it to the
    # retrieval group.
    assert table == [0, -1, 0]


def test_layer_to_group_table_sentinel_for_gap(tmp_path: Path) -> None:
    # Retrieval groups only cover layers 0 and 2; layer 1 has no retrieval pages.
    g0 = KVCacheGroupSpec(
        layer_names=["model.layers.0"],
        kv_cache_spec=_retrieval_spec(1),
        physical_layer_names=["model.layers.0"],
    )
    g1 = KVCacheGroupSpec(
        layer_names=["model.layers.0"],
        kv_cache_spec=_streaming_spec(1),
        physical_layer_names=[make_lserve_streaming_cache_key("model.layers.0")],
        allocate_only=True,
    )
    g2 = KVCacheGroupSpec(
        layer_names=["model.layers.2"],
        kv_cache_spec=_retrieval_spec(2),
        physical_layer_names=["model.layers.2"],
    )
    g3 = KVCacheGroupSpec(
        layer_names=["model.layers.2"],
        kv_cache_spec=_streaming_spec(2),
        physical_layer_names=[make_lserve_streaming_cache_key("model.layers.2")],
        allocate_only=True,
    )
    config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[g0, g1, g2, g3],
        lserve_group_pairs={0: 1, 2: 3},
    )
    conn = _make_connector(tmp_path, config)
    table = conn._build_lserve_pk_layer_to_group_table()
    # Dense over 0..2; the gap (layer 1, no retrieval) is the -1 sentinel.
    assert table == [0, -1, 2]


def test_layer_to_group_table_empty_without_lserve(tmp_path: Path) -> None:
    config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[],
        lserve_group_pairs=None,
    )
    conn = _make_connector(tmp_path, config)
    assert conn._build_lserve_pk_layer_to_group_table() == []
