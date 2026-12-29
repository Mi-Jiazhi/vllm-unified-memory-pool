# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax M3 KV layout under Unified KV.

The first layers are dense GQA, the rest block-sparse GQA whose indexer picks
whole 128-token pages of the main K/V cache. Dense and sparse main caches share
one layout, so only the ``BlockSparseAttentionSpec`` type marks the sparse ones
partial-residency, each in its own group. The dense caches and the key-only
index caches stay in one full-transfer group.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlPackedLayerRegion,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.peer_fetch_negotiation import (
    PeerFetchNegotiator,
)
from vllm.v1.core.kv_cache_utils import (
    _split_unified_kv_partial_groups,
    is_partial_csa_group,
    partition_packed_regions,
    region_bytes,
)
from vllm.v1.kv_cache_interface import (
    BlockSparseAttentionSpec,
    FullAttentionSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.unified_kv.config import reset_unified_kv_config_cache
from vllm.v1.unified_kv.policy import (
    is_sparse_main_spec,
    transfer_mode_for_kv_cache_spec,
)
from vllm.v1.unified_kv.staging_registry import resolve_staging_index_topk

NUM_DENSE = 3
NUM_SPARSE = 4
PAGE = 128
KV_PAGE_BYTES = 2 * PAGE * 128 * 2  # K+V, one KV head per TP4 rank, bf16
INDEX_PAGE_BYTES = PAGE * 128 * 2


def _attn(layer: int) -> str:
    return f"language_model.model.layers.{layer}.self_attn.attn"


def _dense_spec() -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=PAGE, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )


def _sparse_spec() -> BlockSparseAttentionSpec:
    return BlockSparseAttentionSpec(
        block_size=PAGE, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )


def _index_spec() -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=PAGE, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )


def _m3_specs() -> dict[str, FullAttentionSpec]:
    specs: dict[str, FullAttentionSpec] = {}
    for layer in range(NUM_DENSE):
        specs[_attn(layer)] = _dense_spec()
    for layer in range(NUM_DENSE, NUM_DENSE + NUM_SPARSE):
        specs[_attn(layer)] = _sparse_spec()
        specs[f"{_attn(layer)}.index_cache"] = _index_spec()
    return specs


def _sparse_layers() -> list[str]:
    return [_attn(layer) for layer in range(NUM_DENSE, NUM_DENSE + NUM_SPARSE)]


@pytest.fixture
def unified_kv(monkeypatch):
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
    reset_unified_kv_config_cache()
    yield
    reset_unified_kv_config_cache()


def test_only_sparse_main_caches_are_partial():
    assert _sparse_spec().page_size_bytes == KV_PAGE_BYTES
    assert _dense_spec().page_size_bytes == KV_PAGE_BYTES
    assert _index_spec().page_size_bytes == INDEX_PAGE_BYTES
    assert _sparse_spec() != _dense_spec()
    assert is_sparse_main_spec(_sparse_spec())
    assert transfer_mode_for_kv_cache_spec(_sparse_spec()) == "partial"
    for spec in (_dense_spec(), _index_spec()):
        assert not is_sparse_main_spec(spec)
        assert transfer_mode_for_kv_cache_spec(spec) == "full"


def test_without_unified_kv_all_layers_share_one_group(monkeypatch):
    monkeypatch.setenv("UNIFIED_KV", "0")
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
    reset_unified_kv_config_cache()
    try:
        uniform = UniformTypeKVCacheSpecs.from_specs(_m3_specs())
        assert uniform is not None
        assert _split_unified_kv_partial_groups(uniform) is None
    finally:
        reset_unified_kv_config_cache()


def test_split_gives_each_sparse_cache_its_own_group(unified_kv):
    uniform = UniformTypeKVCacheSpecs.from_specs(_m3_specs())
    assert uniform is not None
    groups = _split_unified_kv_partial_groups(uniform)
    assert groups is not None
    full, *partial = groups
    sparse = set(_sparse_layers())
    assert full.layer_names == [name for name in _m3_specs() if name not in sparse]
    assert not is_partial_csa_group(full)
    assert [group.layer_names for group in partial] == [
        [name] for name in _sparse_layers()
    ]
    assert all(is_partial_csa_group(group) for group in partial)


def test_packed_regions_separate_full_and_partial(unified_kv):
    uniform = UniformTypeKVCacheSpecs.from_specs(_m3_specs())
    assert uniform is not None
    groups = _split_unified_kv_partial_groups(uniform)
    assert groups is not None
    full_region, partial_region = partition_packed_regions(groups)
    assert region_bytes(full_region) == (
        NUM_DENSE * KV_PAGE_BYTES + NUM_SPARSE * INDEX_PAGE_BYTES
    )
    # Partial layers are bundle-allocated, so none of them share a slot.
    assert partial_region == {KV_PAGE_BYTES: [[name] for name in _sparse_layers()]}


def test_staging_topk_follows_local_index_heads():
    m3 = SimpleNamespace(
        sparse_attention_config={"sparse_num_index_heads": 4, "sparse_topk_blocks": 16}
    )
    assert resolve_staging_index_topk(m3, 4) == 16
    assert resolve_staging_index_topk(m3, 2) == 32
    assert resolve_staging_index_topk(m3, 8) == 16
    assert resolve_staging_index_topk(SimpleNamespace(index_topk=2048), 4) == 2048


def test_producer_packed_layout_keeps_only_sparse_pages(unified_kv):
    specs = _m3_specs()
    sparse = _sparse_layers()
    regions = {
        name: NixlPackedLayerRegion(
            layer_name=name,
            namespace_id=0,
            region_ordinal=ordinal,
            payload_bytes=specs[name].page_size_bytes,
            slot_bytes=specs[name].page_size_bytes,
            frame_stride_bytes=NUM_SPARSE * KV_PAGE_BYTES,
            layer_offset_bytes=(
                sparse.index(name) * KV_PAGE_BYTES if name in sparse else 0
            ),
            num_blocks=8,
        )
        for ordinal, name in enumerate(specs)
    }
    worker = SimpleNamespace(
        engine_id="producer",
        tp_rank=0,
        local_packed_layer_regions=regions,
        kv_caches_base_addr={"producer": {0: [0x1000]}},
        _layer_specs=specs,
    )
    layout = PeerFetchNegotiator(worker).packed_layout()
    assert layout.storage_block_size == PAGE
    assert layout.payload_bytes == KV_PAGE_BYTES
    assert list(layout.layer_index_by_name) == _sparse_layers()


def test_sparse_attention_eager_break_is_unconditional():
    """FULL capture must not bake the ``unified_kv=None`` single-source path."""
    nvidia = Path("vllm/models/minimax_m3/nvidia/model.py").read_text()
    amd = Path("vllm/models/minimax_m3/amd/model.py").read_text()
    assert nvidia.count("@eager_break_during_capture(always=True)") == 1
    assert amd.count("@eager_break_during_capture(always=True)") == 1
    assert "@eager_break_during_capture\n" not in nvidia
    assert "@eager_break_during_capture\n" not in amd
