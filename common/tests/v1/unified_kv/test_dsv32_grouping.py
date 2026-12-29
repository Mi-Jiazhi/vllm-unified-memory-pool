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
    _split_unified_kv_partial_groups,
    check_conserve_pool_groups,
    check_token_buffer_groups,
    is_partial_csa_group,
)
from vllm.v1.kv_cache_interface import (
    KVCacheGroupSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.unified_kv.config import reset_unified_kv_config_cache
from vllm.v1.unified_kv.policy import (
    is_sparse_main_spec,
    transfer_mode_for_kv_cache_spec,
)
from vllm.v1.unified_kv.token_buffer import (
    SCALE_BYTES,
    VALUE_BYTES,
    token_buffer_row_layout,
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
    assert is_sparse_main_spec(_main_spec())
    assert transfer_mode_for_kv_cache_spec(_main_spec()) == "partial"
    assert not is_sparse_main_spec(_indexer_spec())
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
    groups = _split_unified_kv_partial_groups(uniform)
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


@pytest.fixture
def conserve_pool(monkeypatch):
    for name, value in {
        "UNIFIED_KV": "1",
        "UNIFIED_KV_ROLE": "consumer",
        "UNIFIED_KV_PEER_FETCH": "1",
        "UNIFIED_KV_PAGE_PLACEMENT": "worker",
        "UNIFIED_KV_CONSERVE_POOL": "1",
    }.items():
        monkeypatch.setenv(name, value)
    reset_unified_kv_config_cache()
    yield
    reset_unified_kv_config_cache()


def test_conserve_pool_accepts_per_layer_main_groups(conserve_pool):
    uniform = UniformTypeKVCacheSpecs.from_specs(_v32_specs())
    assert uniform is not None
    groups = _split_unified_kv_partial_groups(uniform)
    assert groups is not None
    check_conserve_pool_groups(groups)


def test_conserve_pool_rejects_shared_partial_group(conserve_pool):
    main = {
        f"model.layers.{layer}.self_attn.attn": _main_spec()
        for layer in range(NUM_LAYERS)
    }
    shared = UniformTypeKVCacheSpecs.from_specs(main)
    assert shared is not None
    group = KVCacheGroupSpec(layer_names=list(main), kv_cache_spec=shared)
    with pytest.raises(ValueError, match="one KV cache group per"):
        check_conserve_pool_groups([group])


def _token_buffer_env(monkeypatch, page: int | None = None):
    for name, value in {
        "UNIFIED_KV": "1",
        "UNIFIED_KV_ROLE": "consumer",
        "UNIFIED_KV_PEER_FETCH": "1",
        "UNIFIED_KV_PAGE_PLACEMENT": "worker",
        "UNIFIED_KV_WARM_POLICY": "score_topk",
        "UNIFIED_KV_CONSERVE_POOL": "0",
        "UNIFIED_KV_TOKEN_BUFFER_SLOTS": "256",
    }.items():
        monkeypatch.setenv(name, value)
    if page is not None:
        monkeypatch.setenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", str(page))
    reset_unified_kv_config_cache()


@pytest.fixture
def token_buffer(monkeypatch):
    _token_buffer_env(monkeypatch)
    yield
    reset_unified_kv_config_cache()


def _v32_groups() -> list[KVCacheGroupSpec]:
    uniform = UniformTypeKVCacheSpecs.from_specs(_v32_specs())
    assert uniform is not None
    groups = _split_unified_kv_partial_groups(uniform)
    assert groups is not None
    return groups


def _own_groups(specs: dict[str, MLAAttentionSpec]) -> list[KVCacheGroupSpec]:
    return [
        KVCacheGroupSpec(
            layer_names=[name],
            kv_cache_spec=UniformTypeKVCacheSpecs.from_specs({name: spec}),
        )
        for name, spec in specs.items()
    ]


def _v4_c4a(cache_dtype_str: str | None = "fp8_ds_mla") -> MLAAttentionSpec:
    # 16-token storage pages (UNIFIED_KV_CSA_STORAGE_PAGE_SIZE=16).
    return MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        cache_dtype_str=cache_dtype_str,
        compress_ratio=4,
        model_version="deepseek_v4",
    )


def test_token_buffer_accepts_per_layer_main_groups(token_buffer):
    groups = _v32_groups()
    check_token_buffer_groups(groups)
    # Contiguous 656-byte token rows: no separate scale region.
    assert token_buffer_row_layout(groups) == (656, 0)


def test_token_buffer_rejects_shared_partial_group(token_buffer):
    main = {
        f"model.layers.{layer}.self_attn.attn": _main_spec()
        for layer in range(NUM_LAYERS)
    }
    shared = UniformTypeKVCacheSpecs.from_specs(main)
    assert shared is not None
    group = KVCacheGroupSpec(layer_names=list(main), kv_cache_spec=shared)
    with pytest.raises(ValueError, match="one KV cache group per"):
        check_token_buffer_groups([group])


def test_token_buffer_rejects_another_storage_page(monkeypatch):
    # V3.2 main caches keep 64-token blocks whatever the CSA page says.
    _token_buffer_env(monkeypatch, page=16)
    try:
        with pytest.raises(ValueError, match="tokens per block"):
            check_token_buffer_groups(_v32_groups())
    finally:
        reset_unified_kv_config_cache()


def test_token_buffer_accepts_deepseek_v4_split_layout(monkeypatch):
    _token_buffer_env(monkeypatch, page=16)
    try:
        groups = _own_groups({f"model.layers.{i}.attn": _v4_c4a() for i in range(3)})
        check_token_buffer_groups(groups)
        assert token_buffer_row_layout(groups) == (VALUE_BYTES, SCALE_BYTES)
    finally:
        reset_unified_kv_config_cache()


def test_token_buffer_rejects_a_layout_the_fill_cannot_copy(monkeypatch):
    _token_buffer_env(monkeypatch, page=16)
    try:
        bf16_c4a = {"model.layers.0.attn": _v4_c4a(cache_dtype_str=None)}
        with pytest.raises(ValueError, match="cannot copy"):
            check_token_buffer_groups(_own_groups(bf16_c4a))
    finally:
        reset_unified_kv_config_cache()


def test_token_buffer_check_is_inert_when_disabled(unified_kv):
    main = {
        f"model.layers.{layer}.self_attn.attn": _main_spec()
        for layer in range(NUM_LAYERS)
    }
    shared = UniformTypeKVCacheSpecs.from_specs(main)
    check_token_buffer_groups(
        [KVCacheGroupSpec(layer_names=list(main), kv_cache_spec=shared)]
    )


def test_split_is_disabled_without_unified_kv(monkeypatch):
    monkeypatch.setenv("UNIFIED_KV", "0")
    monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
    reset_unified_kv_config_cache()
    try:
        uniform = UniformTypeKVCacheSpecs.from_specs(_v32_specs())
        assert _split_unified_kv_partial_groups(uniform) is None
    finally:
        reset_unified_kv_config_cache()
