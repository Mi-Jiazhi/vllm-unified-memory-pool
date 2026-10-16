# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V3.2 KV layout under Unified KV.

Every decoder layer has a main MLA cache (656 B/token ``fp8_ds_mla``) that the
indexer's top-k selects from, plus the indexer K cache itself. Only the main
caches are partial-residency, each in its own group; the indexer caches share
one full-transfer group.
"""

import pytest
import torch

from vllm.v1.core.kv_cache_utils import (
    _split_unified_kv_sparse_mla_groups,
    is_partial_csa_group,
)
from vllm.v1.kv_cache_interface import MLAAttentionSpec, UniformTypeKVCacheSpecs
from vllm.v1.unified_kv.config import reset_unified_kv_config_cache
from vllm.v1.unified_kv.policy import (
    is_sparse_main_mla_spec,
    transfer_mode_for_kv_cache_spec,
)

NUM_LAYERS = 4


def _main_spec() -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        cache_dtype_str="fp8_ds_mla",
    )


def _indexer_spec() -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=132, dtype=torch.uint8
    )


def _v32_specs() -> dict[str, MLAAttentionSpec]:
    specs: dict[str, MLAAttentionSpec] = {}
    for layer in range(NUM_LAYERS):
        specs[f"model.layers.{layer}.self_attn.attn"] = _main_spec()
        specs[f"model.layers.{layer}.self_attn.indexer.k_cache"] = _indexer_spec()
    return specs


@pytest.fixture
def unified_kv(monkeypatch):
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
    reset_unified_kv_config_cache()
    yield
    reset_unified_kv_config_cache()


def test_only_main_caches_are_partial():
    assert _main_spec().page_size_bytes == 64 * 656
    assert is_sparse_main_mla_spec(_main_spec())
    assert transfer_mode_for_kv_cache_spec(_main_spec()) == "partial"
    assert not is_sparse_main_mla_spec(_indexer_spec())
    assert transfer_mode_for_kv_cache_spec(_indexer_spec()) == "full"


def test_deepseek_v4_partial_layers_unchanged():
    def v4(ratio: int) -> MLAAttentionSpec:
        return MLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            cache_dtype_str="fp8_ds_mla",
            compress_ratio=ratio,
            model_version="deepseek_v4",
        )

    assert transfer_mode_for_kv_cache_spec(v4(4)) == "partial"
    assert transfer_mode_for_kv_cache_spec(v4(128)) == "full"


def test_split_gives_each_main_cache_its_own_group(unified_kv):
    uniform = UniformTypeKVCacheSpecs.from_specs(_v32_specs())
    assert uniform is not None
    groups = _split_unified_kv_sparse_mla_groups(uniform)
    assert groups is not None
    full, *partial = groups
    assert full.layer_names == [
        f"model.layers.{layer}.self_attn.indexer.k_cache" for layer in range(NUM_LAYERS)
    ]
    assert not is_partial_csa_group(full)
    assert [group.layer_names for group in partial] == [
        [f"model.layers.{layer}.self_attn.attn"] for layer in range(NUM_LAYERS)
    ]
    assert all(is_partial_csa_group(group) for group in partial)


def test_split_is_disabled_without_unified_kv(monkeypatch):
    monkeypatch.setenv("UNIFIED_KV", "0")
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
    reset_unified_kv_config_cache()
    try:
        uniform = UniformTypeKVCacheSpecs.from_specs(_v32_specs())
        assert _split_unified_kv_sparse_mla_groups(uniform) is None
    finally:
        reset_unified_kv_config_cache()
