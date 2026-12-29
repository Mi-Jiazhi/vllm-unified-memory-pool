# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import pytest
import torch

from vllm.models.deepseek_v4.attention import (
    DeepseekV4Attention,
    DeepseekV4IndexerCache,
)
from vllm.models.deepseek_v4.compressor import c4_state_block_size
from vllm.v1.core.kv_cache_utils import (
    _get_kv_cache_config_packed,
    _get_kv_cache_groups_uniform_groups,
    generate_scheduler_kv_cache_config,
    group_and_unify_kv_cache_specs,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.unified_kv.config import (
    UnifiedKVConfig,
    get_unified_kv_config,
    reset_unified_kv_config_cache,
)
from vllm.v1.unified_kv.policy import (
    UnifiedKVPolicyMap,
    transfer_mode_for_kv_cache_spec,
)

MAIN_ATTN = "model.layers.0.self_attn"
INDEXER_CACHE = "model.layers.0.self_attn.indexer.k_cache"
SWA_CACHE = "model.layers.0.self_attn.swa_cache"
C128A_CACHE = "model.layers.0.self_attn.indexer.c128a_cache"
C4A_MAIN = "model.layers.1.self_attn"
C4I_CACHE = "model.layers.1.self_attn.indexer.k_cache"
C128A_MAIN = "model.layers.2.self_attn"
C4_STATE = "model.layers.1.self_attn.compressor.state_cache"
C128_STATE = "model.layers.2.self_attn.compressor.state_cache"
C128_IDX_STATE = "model.layers.2.self_attn.indexer.compressor.state_cache"

# DeepSeek V4 fp8_ds_mla page geometry: 584B per stored token, 576B alignment.
PS_C4A_PAGE64 = 37440  # 64 * 584
PS_C4A_PAGE32 = 19008  # round_up(32 * 584, 576)
PS_C4A_PAGE16 = 9792  # round_up(16 * 584, 576)
PS_C4I = 8640  # round_up(64 * 132, 576)
PS_C128A = 1728  # round_up(2 * 584, 576)
PS_SWA = 37440  # 64 * 584; the C4 state page (raw 32832) also pads to this


def make_deepseek_v4_specs() -> dict[str, KVCacheSpec]:
    return {
        MAIN_ATTN: MLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            cache_dtype_str="fp8_ds_mla",
            alignment=576,
            compress_ratio=128,
            model_version="deepseek_v4",
        ),
        INDEXER_CACHE: MLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.uint8,
            alignment=576,
            compress_ratio=128,
        ),
        SWA_CACHE: SlidingWindowMLASpec(
            block_size=64,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.bfloat16,
            sliding_window=4096,
            compress_ratio=1,
            model_version="deepseek_v4",
        ),
        C128A_CACHE: SlidingWindowMLASpec(
            block_size=8,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.bfloat16,
            sliding_window=4096,
            compress_ratio=1,
            model_version="deepseek_v4",
        ),
    }


def make_mixed_csa_hca_specs() -> dict[str, KVCacheSpec]:
    return {
        C4A_MAIN: MLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            cache_dtype_str="fp8_ds_mla",
            alignment=576,
            compress_ratio=4,
            model_version="deepseek_v4",
        ),
        C4I_CACHE: MLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=132,
            dtype=torch.uint8,
            alignment=576,
            compress_ratio=4,
        ),
        C128A_MAIN: MLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            cache_dtype_str="fp8_ds_mla",
            alignment=576,
            compress_ratio=128,
            model_version="deepseek_v4",
        ),
        SWA_CACHE: SlidingWindowMLASpec(
            block_size=64,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            sliding_window=4096,
            model_version="deepseek_v4",
        ),
    }


def test_unified_kv_splits_csa_partial_from_full_transfer_mla():
    specs = make_mixed_csa_hca_specs()

    grouped_specs = group_and_unify_kv_cache_specs(
        specs,
        split_unified_kv_transfer_modes=True,
    )

    assert grouped_specs is not None
    groups = _get_kv_cache_groups_uniform_groups(grouped_specs)
    mla_groups = [
        group
        for group in groups
        if all(
            isinstance(spec, MLAAttentionSpec)
            for spec in group.kv_cache_spec.kv_cache_specs.values()
        )
    ]
    assert len(mla_groups) == 2

    layers_by_transfer_mode = {
        transfer_mode_for_kv_cache_spec(group.kv_cache_spec): set(group.layer_names)
        for group in mla_groups
    }
    assert layers_by_transfer_mode["partial"] == {C4A_MAIN}
    assert layers_by_transfer_mode["full"] == {C4I_CACHE, C128A_MAIN}

    scheduler_config = generate_scheduler_kv_cache_config(
        [
            KVCacheConfig(
                num_blocks=10,
                kv_cache_tensors=[],
                kv_cache_groups=groups,
            )
        ]
    )
    scheduler_mla_groups = [
        group
        for group in scheduler_config.kv_cache_groups
        if isinstance(group.kv_cache_spec, MLAAttentionSpec)
    ]
    assert {
        transfer_mode_for_kv_cache_spec(group.kv_cache_spec)
        for group in scheduler_mla_groups
    } == {"partial", "full"}


@pytest.mark.parametrize("enabled", [False, True])
def test_unified_kv_policy_preserves_deepseek_v4_grouping(enabled):
    specs = make_deepseek_v4_specs()
    original_specs = specs.copy()
    original_ids = {name: id(spec) for name, spec in specs.items()}
    baseline_grouped = group_and_unify_kv_cache_specs(specs)
    assert baseline_grouped is not None

    policy_map = UnifiedKVPolicyMap.from_config(
        UnifiedKVConfig(
            enabled=enabled,
            warm_policy="recent",
            warm_page_budget=2,
            dry_run=True,
        ),
        layer_names=specs,
        enabled_layer_names={MAIN_ATTN},
        excluded_layer_names={INDEXER_CACHE, SWA_CACHE, C128A_CACHE},
    )

    assert policy_map.policy_for_layer(MAIN_ATTN).enabled is enabled
    assert not policy_map.policy_for_layer(INDEXER_CACHE).enabled
    assert specs == original_specs
    assert {name: id(spec) for name, spec in specs.items()} == original_ids
    assert {name: type(spec) for name, spec in specs.items()} == {
        name: type(spec) for name, spec in original_specs.items()
    }

    mla_uniform_spec = UniformTypeKVCacheSpecs.from_specs(
        {
            MAIN_ATTN: specs[MAIN_ATTN],
            INDEXER_CACHE: specs[INDEXER_CACHE],
        }
    )
    assert mla_uniform_spec is not None
    assert group_and_unify_kv_cache_specs(specs) == baseline_grouped


@pytest.mark.parametrize("enabled", [False, True])
def test_deepseek_v4_layers_return_plain_mla_specs(enabled):
    config = SimpleNamespace(cache_config=SimpleNamespace(block_size=256))
    attention = SimpleNamespace(
        compress_ratio=128,
        kv_cache_dtype="fp8_ds_mla",
        kv_cache_torch_dtype=torch.bfloat16,
        head_dim=512,
    )
    indexer_cache = SimpleNamespace(
        cache_config=config.cache_config,
        head_dim=576,
        dtype=torch.uint8,
        compress_ratio=128,
    )

    policy_map = UnifiedKVPolicyMap.from_config(
        UnifiedKVConfig(enabled=enabled, dry_run=True),
        layer_names=[MAIN_ATTN, INDEXER_CACHE],
        enabled_layer_names={MAIN_ATTN},
        excluded_layer_names={INDEXER_CACHE},
    )
    attention_spec = DeepseekV4Attention.get_kv_cache_spec(attention, config)
    indexer_spec = DeepseekV4IndexerCache.get_kv_cache_spec(indexer_cache, config)

    assert policy_map.policy_for_layer(MAIN_ATTN).enabled is enabled
    assert type(attention_spec) is MLAAttentionSpec
    assert type(indexer_spec) is MLAAttentionSpec
    assert attention_spec.compress_ratio == 128
    assert attention_spec.storage_block_size == 2
    assert attention_spec.model_version == "deepseek_v4"
    assert indexer_spec.compress_ratio == 128
    assert indexer_spec.storage_block_size == 2


@pytest.mark.parametrize(
    ("storage_page_size", "expected_block_size"),
    [(16, 64), (32, 128), (64, 256)],
)
def test_c4a_main_spec_uses_configured_storage_page_size(
    monkeypatch: pytest.MonkeyPatch,
    storage_page_size: int,
    expected_block_size: int,
):
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv(
        "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE",
        str(storage_page_size),
    )
    config = SimpleNamespace(cache_config=SimpleNamespace(block_size=256))
    attention = SimpleNamespace(
        compress_ratio=4,
        kv_cache_dtype="fp8_ds_mla",
        kv_cache_torch_dtype=torch.bfloat16,
        head_dim=512,
    )

    spec = DeepseekV4Attention.get_kv_cache_spec(attention, config)

    assert isinstance(spec, MLAAttentionSpec)
    assert type(spec) is MLAAttentionSpec
    assert spec.block_size == expected_block_size
    assert spec.storage_block_size == storage_page_size
    assert spec.real_page_size_bytes == storage_page_size * 584
    assert spec.page_size_bytes >= spec.real_page_size_bytes
    assert spec.page_size_bytes % 576 == 0


def test_page16_does_not_change_indexer_or_hca_specs(
    monkeypatch: pytest.MonkeyPatch,
):
    config = SimpleNamespace(cache_config=SimpleNamespace(block_size=256))
    hca_attention = SimpleNamespace(
        compress_ratio=128,
        kv_cache_dtype="fp8_ds_mla",
        kv_cache_torch_dtype=torch.bfloat16,
        head_dim=512,
    )
    indexer_cache = SimpleNamespace(
        cache_config=config.cache_config,
        head_dim=132,
        dtype=torch.uint8,
        compress_ratio=4,
    )

    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", "64")
    hca_page64 = DeepseekV4Attention.get_kv_cache_spec(hca_attention, config)
    indexer_page64 = DeepseekV4IndexerCache.get_kv_cache_spec(
        indexer_cache,
        config,
    )

    monkeypatch.setenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", "16")
    hca_page16 = DeepseekV4Attention.get_kv_cache_spec(hca_attention, config)
    indexer_page16 = DeepseekV4IndexerCache.get_kv_cache_spec(
        indexer_cache,
        config,
    )

    assert hca_page16 == hca_page64
    assert indexer_page16 == indexer_page64
    assert isinstance(hca_page16, MLAAttentionSpec)
    assert isinstance(indexer_page16, MLAAttentionSpec)
    assert hca_page16.block_size == 256
    assert hca_page16.storage_block_size == 2
    assert indexer_page16.block_size == 256
    assert indexer_page16.storage_block_size == 64


def test_default_page64_spec_and_grouping_are_unchanged(
    monkeypatch: pytest.MonkeyPatch,
):
    config = SimpleNamespace(cache_config=SimpleNamespace(block_size=256))
    c4_attention = SimpleNamespace(
        compress_ratio=4,
        kv_cache_dtype="fp8_ds_mla",
        kv_cache_torch_dtype=torch.bfloat16,
        head_dim=512,
    )
    hca_attention = SimpleNamespace(
        compress_ratio=128,
        kv_cache_dtype="fp8_ds_mla",
        kv_cache_torch_dtype=torch.bfloat16,
        head_dim=512,
    )
    indexer_cache = SimpleNamespace(
        cache_config=config.cache_config,
        head_dim=132,
        dtype=torch.uint8,
        compress_ratio=4,
    )

    def build_specs() -> dict[str, KVCacheSpec]:
        c4_spec = DeepseekV4Attention.get_kv_cache_spec(c4_attention, config)
        hca_spec = DeepseekV4Attention.get_kv_cache_spec(hca_attention, config)
        assert c4_spec is not None
        assert hca_spec is not None
        return {
            C4A_MAIN: c4_spec,
            C4I_CACHE: DeepseekV4IndexerCache.get_kv_cache_spec(
                indexer_cache,
                config,
            ),
            C128A_MAIN: hca_spec,
        }

    monkeypatch.setenv("UNIFIED_KV", "0")
    monkeypatch.delenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", raising=False)
    baseline_specs = build_specs()
    baseline_grouping = group_and_unify_kv_cache_specs(baseline_specs)

    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.delenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", raising=False)
    unified_default_specs = build_specs()
    unified_default_grouping = group_and_unify_kv_cache_specs(unified_default_specs)

    assert unified_default_specs == baseline_specs
    assert unified_default_grouping == baseline_grouping


def test_deepseek_v4_swa_attention_still_has_no_main_kv_spec():
    config = SimpleNamespace(cache_config=SimpleNamespace(block_size=256))
    attention = SimpleNamespace(
        compress_ratio=1,
        kv_cache_dtype="bfloat16",
        kv_cache_torch_dtype=torch.bfloat16,
        head_dim=512,
    )

    assert DeepseekV4Attention.get_kv_cache_spec(attention, config) is None


@dataclass(frozen=True, kw_only=True)
class PartialResidencyMLAAttentionSpec(MLAAttentionSpec):
    """Test-only example of the wrapper approach that Step 03 avoids."""

    local_page_budget: int = 0


@pytest.mark.parametrize(
    ("storage_page_size", "expected_state_block_size"),
    [(16, 4), (32, 4), (64, 4)],
)
def test_c4_state_block_size_follows_c4a_main_page(
    storage_page_size: int,
    expected_state_block_size: int,
):
    config = UnifiedKVConfig(
        enabled=storage_page_size != 64,
        csa_storage_page_size=storage_page_size,
    )

    block_size = c4_state_block_size(
        cache_block_size=256,
        fp8_ds_mla_layout=True,
        state_dim=2048,
        unified_kv_config=config,
    )

    # The legacy granularity of 4 is the floor: smaller state blocks make one
    # prefill chunk pin more global block ids than the shared BlockPool
    # sustains, so 16/32 keep 4 and the oversized state page packs into its
    # own bucket via the grouping fallback.
    assert block_size == expected_state_block_size
    state_page = block_size * 2048 * torch.float32.itemsize
    main_page = storage_page_size * 584
    if storage_page_size == 64:
        # At page64 the raw state page fits the C4A main page bucket.
        assert state_page <= (main_page + 575) // 576 * 576
    else:
        assert state_page > (main_page + 575) // 576 * 576


def test_c4_state_block_size_unified_kv_disabled_uses_default_page():
    block_size = c4_state_block_size(
        cache_block_size=256,
        fp8_ds_mla_layout=True,
        state_dim=2048,
        unified_kv_config=UnifiedKVConfig(enabled=False),
    )

    assert block_size == 4


def test_c4_state_block_size_plain_layout_stays_legacy():
    # The contiguous bf16/fp8 layout has no 584B paged main page; it keeps the
    # legacy state block size regardless of the Unified KV storage page.
    block_size = c4_state_block_size(
        cache_block_size=256,
        fp8_ds_mla_layout=False,
        state_dim=2048,
        unified_kv_config=UnifiedKVConfig(enabled=True, csa_storage_page_size=16),
    )

    assert block_size == 4


def _make_compressor_state_cache(
    monkeypatch: pytest.MonkeyPatch,
    *,
    state_dim: int,
    compress_ratio: int,
    derive_from_c4a_main_page: bool,
    cache_dtype: str = "fp8_ds_mla",
):
    import vllm.models.deepseek_v4.compressor as compressor_mod

    fake_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        cache_config=SimpleNamespace(block_size=256, cache_dtype=cache_dtype),
    )
    monkeypatch.setattr(
        compressor_mod,
        "get_current_vllm_config",
        lambda: fake_config,
    )
    return compressor_mod.CompressorStateCache(
        state_dim=state_dim,
        dtype=torch.float32,
        compress_ratio=compress_ratio,
        prefix="test.state_cache",
        derive_from_c4a_main_page=derive_from_c4a_main_page,
    )


def _set_storage_page_env(monkeypatch: pytest.MonkeyPatch, storage_page_size: int):
    monkeypatch.setenv("UNIFIED_KV", "1" if storage_page_size != 64 else "0")
    monkeypatch.delenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", raising=False)
    if storage_page_size != 64:
        monkeypatch.setenv(
            "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE",
            str(storage_page_size),
        )


@pytest.mark.parametrize(
    ("storage_page_size", "expected_block_size"),
    [(16, 4), (32, 4), (64, 4)],
)
def test_c4a_main_state_cache_derives_block_size(
    monkeypatch: pytest.MonkeyPatch,
    storage_page_size: int,
    expected_block_size: int,
):
    _set_storage_page_env(monkeypatch, storage_page_size)

    cache = _make_compressor_state_cache(
        monkeypatch,
        state_dim=2048,
        compress_ratio=4,
        derive_from_c4a_main_page=True,
    )
    # Emulate spec-collection time: the platform has settled block_size=256.
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=256, cache_dtype="fp8_ds_mla")
    )
    spec = cache.get_kv_cache_spec(config)

    assert spec.block_size == expected_block_size


@pytest.mark.parametrize("storage_page_size", [16, 32, 64])
def test_indexer_state_cache_keeps_legacy_block_size(
    monkeypatch: pytest.MonkeyPatch,
    storage_page_size: int,
):
    # The head_dim=128 indexer compressor (state_dim 1024) must not follow the
    # C4A main page; its geometry stays at the legacy block size of 4.
    _set_storage_page_env(monkeypatch, storage_page_size)

    cache = _make_compressor_state_cache(
        monkeypatch,
        state_dim=1024,
        compress_ratio=4,
        derive_from_c4a_main_page=False,
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=256, cache_dtype="fp8_ds_mla")
    )
    spec = cache.get_kv_cache_spec(config)

    assert spec.block_size == 4


@pytest.mark.parametrize("storage_page_size", [16, 64])
def test_c128_state_cache_keeps_block_size_8(
    monkeypatch: pytest.MonkeyPatch,
    storage_page_size: int,
):
    _set_storage_page_env(monkeypatch, storage_page_size)

    cache = _make_compressor_state_cache(
        monkeypatch,
        state_dim=256,
        compress_ratio=128,
        derive_from_c4a_main_page=False,
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=256, cache_dtype="fp8_ds_mla")
    )
    spec = cache.get_kv_cache_spec(config)

    assert spec.block_size == 8


def _make_packed_layout_specs() -> dict[str, KVCacheSpec]:
    """One-C4A-layer + one-C128A-layer spec set with state/SWA caches.

    Mains/indexer come from the real ``get_kv_cache_spec`` implementations;
    state/SWA specs mirror ``CompressorStateCache`` / ``DeepseekV4SWACache``.
    """
    config = SimpleNamespace(cache_config=SimpleNamespace(block_size=256))
    c4_attention = SimpleNamespace(
        compress_ratio=4,
        kv_cache_dtype="fp8_ds_mla",
        kv_cache_torch_dtype=torch.bfloat16,
        head_dim=512,
    )
    hca_attention = SimpleNamespace(
        compress_ratio=128,
        kv_cache_dtype="fp8_ds_mla",
        kv_cache_torch_dtype=torch.bfloat16,
        head_dim=512,
    )
    indexer_cache = SimpleNamespace(
        cache_config=config.cache_config,
        head_dim=132,
        dtype=torch.uint8,
        compress_ratio=4,
    )
    state_block_size = c4_state_block_size(
        cache_block_size=256,
        fp8_ds_mla_layout=True,
        state_dim=2048,
        unified_kv_config=get_unified_kv_config(),
    )
    return {
        C4A_MAIN: DeepseekV4Attention.get_kv_cache_spec(c4_attention, config),
        C4I_CACHE: DeepseekV4IndexerCache.get_kv_cache_spec(indexer_cache, config),
        C128A_MAIN: DeepseekV4Attention.get_kv_cache_spec(hca_attention, config),
        SWA_CACHE: SlidingWindowMLASpec(
            block_size=64,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            sliding_window=4096,
            cache_dtype_str="fp8_ds_mla",
            alignment=576,
            model_version="deepseek_v4",
        ),
        C4_STATE: SlidingWindowMLASpec(
            block_size=state_block_size,
            num_kv_heads=1,
            head_size=2048,
            dtype=torch.float32,
            sliding_window=8,
            alignment=576,
        ),
        # C128A main compressor state (state_dim 1024, block 8): raw 32768B,
        # same page size as the C4A main state before padding.
        C128_STATE: SlidingWindowMLASpec(
            block_size=8,
            num_kv_heads=1,
            head_size=1024,
            dtype=torch.float32,
            sliding_window=128,
            alignment=576,
        ),
        # C128A indexer compressor state (state_dim 256, block 8): raw 8192B.
        C128_IDX_STATE: SlidingWindowMLASpec(
            block_size=8,
            num_kv_heads=1,
            head_size=256,
            dtype=torch.float32,
            sliding_window=128,
            alignment=576,
        ),
    }


def _mock_packed_vllm_config():
    config = MagicMock()
    config.cache_config.num_gpu_blocks_override = None
    config.kv_transfer_config = None
    return config


def _packed_layout(specs: dict[str, KVCacheSpec], available_memory: int):
    grouped = group_and_unify_kv_cache_specs(
        specs,
        split_unified_kv_transfer_modes=True,
    )
    assert grouped is not None
    groups = _get_kv_cache_groups_uniform_groups(grouped)
    return _get_kv_cache_config_packed(
        _mock_packed_vllm_config(), groups, available_memory
    )


def _tensor_page_sizes(tensors, specs):
    by_offset = sorted(tensors, key=lambda t: t.offset)
    pages = []
    for i, tensor in enumerate(by_offset):
        if i + 1 < len(by_offset):
            pages.append(by_offset[i + 1].offset - tensor.offset)
        else:
            pages.append(tensor.block_stride - tensor.offset)
    return pages


def test_default_page64_packed_layout_unchanged(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("UNIFIED_KV", "0")
    monkeypatch.delenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", raising=False)
    specs = _make_packed_layout_specs()

    assert specs[C4A_MAIN].page_size_bytes == PS_C4A_PAGE64
    assert specs[C4_STATE].block_size == 4
    assert specs[SWA_CACHE].page_size_bytes == PS_SWA

    num_blocks, tensors = _packed_layout(specs, 100 * 1024 * 1024)

    # At page64 the C4A main, SWA, and (padded) C4 state pages are all 37440B
    # and share one packed slot; indexer+C128 state share another; C128A main
    # forms the third.
    assert len(tensors) == 3
    stride = PS_C4A_PAGE64 + PS_C4I + PS_C128A
    assert all(t.block_stride == stride for t in tensors)
    assert _tensor_page_sizes(tensors, specs) == [PS_C4A_PAGE64, PS_C4I, PS_C128A]
    shared = sorted(name for t in tensors for name in t.shared_by)
    assert shared == sorted(specs)
    assert num_blocks == 100 * 1024 * 1024 // stride


def test_page16_grouping_and_packed_layout(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", "16")
    specs = _make_packed_layout_specs()

    # Plan layout table: C4A main block 64, indexer/C128A block 256,
    # SWA block 64, C4 state block 4 (granularity floor), C128 state block 8.
    assert specs[C4A_MAIN].block_size == 64
    assert specs[C4A_MAIN].page_size_bytes == PS_C4A_PAGE16
    assert specs[C4I_CACHE].block_size == 256
    assert specs[C128A_MAIN].block_size == 256
    assert specs[SWA_CACHE].block_size == 64
    assert specs[C4_STATE].block_size == 4
    assert specs[C128_STATE].block_size == 8

    num_blocks, tensors = _packed_layout(specs, 100 * 1024 * 1024)

    # The C4 state page (32832B raw) and the C128A main state page (32768B
    # raw) both pad up to the SWA page (37440B) and share the SWA bucket,
    # exactly like page64 where they padded to the C4A main page; the SWA
    # page itself exceeds every MLA page at page16, so it forms its own
    # packed bucket instead of crashing the grouping.
    assert specs[C4_STATE].page_size_bytes == PS_SWA
    assert specs[C4_STATE].page_size_padded == PS_SWA
    assert specs[C128_STATE].page_size_bytes == PS_SWA
    assert specs[C128_STATE].page_size_padded == PS_SWA
    assert specs[SWA_CACHE].page_size_bytes == PS_SWA

    # No role is set here, so the region split (consumer-only) is off and the
    # slots tile one block exactly once, as they did before the universal
    # block layout. Bounded-window group splitting is role-independent and
    # does apply, but sibling sub-groups alias each other's slots, so the
    # slot count per page size is unchanged.
    stride = tensors[0].block_stride
    assert all(t.block_stride == stride for t in tensors)
    assert len(_regions_from_tensors(tensors)) == 1
    assert stride == PS_C4A_PAGE16 + PS_SWA + PS_C4I + PS_C128A
    assert _tensor_page_sizes(tensors, specs) == [
        PS_C4A_PAGE16,
        PS_C4I,
        PS_C128A,
        PS_SWA,
    ]
    shared = sorted(name for t in tensors for name in t.shared_by)
    assert shared == sorted(specs)
    assert num_blocks == 100 * 1024 * 1024 // stride


def test_page16_combined_grouping_fails_closed(monkeypatch: pytest.MonkeyPatch):
    # Without the Unified KV transfer-mode split, C4A main (block 64) and
    # indexer/C128A (block 256) would land in one combined MLA group whose
    # layers no longer share a token-slot count; grouping must fail closed.
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", "16")
    specs = _make_packed_layout_specs()

    with pytest.raises(AssertionError):
        group_and_unify_kv_cache_specs(
            specs,
            split_unified_kv_transfer_modes=False,
        )


def test_wrapper_spec_exposes_mixed_mla_grouping_risk():
    specs = make_deepseek_v4_specs()
    main_spec = specs[MAIN_ATTN]
    assert isinstance(main_spec, MLAAttentionSpec)
    specs[MAIN_ATTN] = PartialResidencyMLAAttentionSpec(
        block_size=main_spec.block_size,
        num_kv_heads=main_spec.num_kv_heads,
        head_size=main_spec.head_size,
        dtype=main_spec.dtype,
        cache_dtype_str=main_spec.cache_dtype_str,
        alignment=main_spec.alignment,
        compress_ratio=main_spec.compress_ratio,
        model_version=main_spec.model_version,
        local_page_budget=2,
    )

    mla_specs = [
        cast(MLAAttentionSpec, specs[MAIN_ATTN]),
        cast(MLAAttentionSpec, specs[INDEXER_CACHE]),
    ]
    assert {type(spec) for spec in mla_specs} == {
        PartialResidencyMLAAttentionSpec,
        MLAAttentionSpec,
    }

    # Registry grouping accepts the subclass through its MLAAttentionSpec MRO,
    # while merge drops the wrapper-only policy field. External policy metadata
    # avoids both mixed exact types and silent metadata loss.
    assert (
        UniformTypeKVCacheSpecs.from_specs(
            {
                MAIN_ATTN: specs[MAIN_ATTN],
                INDEXER_CACHE: specs[INDEXER_CACHE],
            }
        )
        is not None
    )
    plain_main_spec = MLAAttentionSpec(
        block_size=main_spec.block_size,
        num_kv_heads=main_spec.num_kv_heads,
        head_size=main_spec.head_size,
        dtype=main_spec.dtype,
        cache_dtype_str=main_spec.cache_dtype_str,
        alignment=main_spec.alignment,
        compress_ratio=main_spec.compress_ratio,
        model_version=main_spec.model_version,
    )
    merged = MLAAttentionSpec.merge([mla_specs[0], plain_main_spec])
    assert type(merged) is MLAAttentionSpec
    assert not hasattr(merged, "local_page_budget")


# ── Milestone 2.1: per-layer CSA grouping ────────────────────────────────────

C4A_LAYER_NAMES = [f"model.layers.{i}.self_attn" for i in (2, 4, 6)]
MULTI_C128A_MAIN = "model.layers.3.self_attn"
MTP_LAYER_NAME = "model.layers.42.self_attn"


def _make_multi_c4a_specs(num_c4a: int = 3, with_mtp: bool = False):
    """Spec set with several C4A layers plus one C128A layer."""
    specs: dict[str, KVCacheSpec] = {}
    config = SimpleNamespace(cache_config=SimpleNamespace(block_size=256))
    c4_attention = SimpleNamespace(
        compress_ratio=4,
        kv_cache_dtype="fp8_ds_mla",
        kv_cache_torch_dtype=torch.bfloat16,
        head_dim=512,
    )
    hca_attention = SimpleNamespace(
        compress_ratio=128,
        kv_cache_dtype="fp8_ds_mla",
        kv_cache_torch_dtype=torch.bfloat16,
        head_dim=512,
    )
    indexer_cache = SimpleNamespace(
        cache_config=config.cache_config,
        head_dim=132,
        dtype=torch.uint8,
        compress_ratio=4,
    )
    state_block_size = c4_state_block_size(
        cache_block_size=256,
        fp8_ds_mla_layout=True,
        state_dim=2048,
        unified_kv_config=get_unified_kv_config(),
    )

    for name in C4A_LAYER_NAMES[:num_c4a]:
        layer_idx = name.split(".")[2]
        specs[name] = DeepseekV4Attention.get_kv_cache_spec(c4_attention, config)
        specs[f"model.layers.{layer_idx}.self_attn.indexer.k_cache"] = (
            DeepseekV4IndexerCache.get_kv_cache_spec(indexer_cache, config)
        )
        specs[f"model.layers.{layer_idx}.self_attn.swa_cache"] = SlidingWindowMLASpec(
            block_size=64,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            sliding_window=4096,
            cache_dtype_str="fp8_ds_mla",
            alignment=576,
            model_version="deepseek_v4",
        )
        specs[f"model.layers.{layer_idx}.self_attn.compressor.state_cache"] = (
            SlidingWindowMLASpec(
                block_size=state_block_size,
                num_kv_heads=1,
                head_size=2048,
                dtype=torch.float32,
                sliding_window=8,
                alignment=576,
            )
        )
    specs[MULTI_C128A_MAIN] = DeepseekV4Attention.get_kv_cache_spec(
        hca_attention, config
    )
    if with_mtp:
        # The MTP attention layer is always the last layer; keep it last in
        # the spec dict so the eagle annotation finds it.
        specs[MTP_LAYER_NAME] = DeepseekV4Attention.get_kv_cache_spec(
            c4_attention, config
        )
    return specs


def _per_layer_groups(monkeypatch: pytest.MonkeyPatch, num_c4a: int = 3):
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", "16")
    specs = _make_multi_c4a_specs(num_c4a)
    grouped = group_and_unify_kv_cache_specs(
        specs, split_unified_kv_transfer_modes=True
    )
    return _get_kv_cache_groups_uniform_groups(grouped)


def test_per_layer_csa_grouping_splits_partial_group(
    monkeypatch: pytest.MonkeyPatch,
):
    groups = _per_layer_groups(monkeypatch)

    csa_groups = [
        group
        for group in groups
        if any(name in C4A_LAYER_NAMES for name in group.layer_names)
    ]
    # One residency group per C4A layer; group identity is the layer name.
    assert len(csa_groups) == len(C4A_LAYER_NAMES)
    for name in C4A_LAYER_NAMES:
        matching = [group for group in csa_groups if group.layer_names == [name]]
        assert len(matching) == 1, f"{name} must own exactly one group"
        spec = matching[0].kv_cache_spec
        assert isinstance(spec, UniformTypeKVCacheSpecs)
        assert transfer_mode_for_kv_cache_spec(spec) == "partial"

    # HCA/C128A and indexer layers stay in the combined full group.
    full_groups = [
        group
        for group in groups
        if MULTI_C128A_MAIN in group.layer_names
        or any("indexer.k_cache" in name for name in group.layer_names)
    ]
    assert len(full_groups) == 1
    assert MULTI_C128A_MAIN in full_groups[0].layer_names
    assert transfer_mode_for_kv_cache_spec(full_groups[0].kv_cache_spec) == "full"


def test_per_layer_csa_group_mapping_is_deterministic(
    monkeypatch: pytest.MonkeyPatch,
):
    first = _per_layer_groups(monkeypatch)
    second = _per_layer_groups(monkeypatch)

    def mapping(groups):
        return {
            name: idx for idx, group in enumerate(groups) for name in group.layer_names
        }

    assert mapping(first) == mapping(second)


def test_per_layer_csa_grouping_not_applied_at_page64(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", "64")
    specs = _make_multi_c4a_specs()
    grouped = group_and_unify_kv_cache_specs(
        specs, split_unified_kv_transfer_modes=True
    )
    groups = _get_kv_cache_groups_uniform_groups(grouped)

    csa_groups = [
        group
        for group in groups
        if any(name in C4A_LAYER_NAMES for name in group.layer_names)
    ]
    # page64 keeps the shared CSA group (per-layer isolation is only needed
    # for the small-page layouts where namespace pools are introduced).
    assert len(csa_groups) == 1
    assert sorted(csa_groups[0].layer_names) == sorted(C4A_LAYER_NAMES)


def test_per_layer_csa_mtp_layer_gets_own_eagle_group(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("UNIFIED_KV", "1")
    monkeypatch.setenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", "16")
    specs = _make_multi_c4a_specs(with_mtp=True)
    grouped = group_and_unify_kv_cache_specs(
        specs, split_unified_kv_transfer_modes=True
    )
    groups = _get_kv_cache_groups_uniform_groups(grouped)

    mtp_groups = [group for group in groups if MTP_LAYER_NAME in group.layer_names]
    assert len(mtp_groups) == 1
    assert mtp_groups[0].layer_names == [MTP_LAYER_NAME]

    # The eagle annotation flags exactly the MTP layer's own group.
    from vllm.v1.core.kv_cache_utils import _annotate_eagle_groups_deepseek_v4

    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(use_eagle=lambda: True)
    )
    _annotate_eagle_groups_deepseek_v4(vllm_config, specs, groups)
    eagle_flags = {tuple(group.layer_names): group.is_eagle_group for group in groups}
    assert eagle_flags[(MTP_LAYER_NAME,)] is True
    for name in C4A_LAYER_NAMES:
        assert eagle_flags.get((name,)) is False


def _multi_c4a_packed_layout(
    monkeypatch: pytest.MonkeyPatch,
    *,
    role: str | None,
    unified_kv: str = "1",
    bundle: str | None = None,
    producer_region_split: str | None = None,
    num_c4a: int = 3,
    available_memory: int = 512 * 1024 * 1024,
):
    monkeypatch.setenv("UNIFIED_KV", unified_kv)
    if unified_kv == "1":
        monkeypatch.setenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", "16")
    else:
        # A non-default storage page requires UNIFIED_KV=1 (config fails closed).
        monkeypatch.delenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", raising=False)
    if role is None:
        monkeypatch.delenv("UNIFIED_KV_ROLE", raising=False)
    else:
        monkeypatch.setenv("UNIFIED_KV_ROLE", role)
    if bundle is None:
        monkeypatch.delenv("UNIFIED_KV_C4A_BUNDLE_LAYOUT", raising=False)
    else:
        monkeypatch.setenv("UNIFIED_KV_C4A_BUNDLE_LAYOUT", bundle)
    if producer_region_split is None:
        monkeypatch.delenv("UNIFIED_KV_PRODUCER_REGION_SPLIT", raising=False)
    else:
        monkeypatch.setenv(
            "UNIFIED_KV_PRODUCER_REGION_SPLIT", producer_region_split
        )
    reset_unified_kv_config_cache()
    specs = _make_multi_c4a_specs(num_c4a)
    grouped = group_and_unify_kv_cache_specs(
        specs, split_unified_kv_transfer_modes=True
    )
    groups = _get_kv_cache_groups_uniform_groups(grouped)
    num_blocks, tensors = _get_kv_cache_config_packed(
        _mock_packed_vllm_config(), groups, available_memory
    )
    return groups, num_blocks, tensors


def _csa_tensors(tensors, num_c4a: int = 3):
    names = set(C4A_LAYER_NAMES[:num_c4a])
    return [t for t in tensors if names & set(t.shared_by)]


def _regions_from_tensors(tensors):
    """Recover the emitted regions: each one restarts its offsets at zero."""
    regions: list[list] = []
    for tensor in tensors:
        if tensor.offset == 0:
            regions.append([])
        regions[-1].append(tensor)
    return regions


def test_universal_block_is_the_widest_region_not_their_sum(
    monkeypatch: pytest.MonkeyPatch,
):
    """Regions share the block's bytes, so the stride stops accumulating."""
    _, _, legacy = _multi_c4a_packed_layout(monkeypatch, role="consumer", bundle="0")
    _, _, bundled = _multi_c4a_packed_layout(monkeypatch, role="consumer")

    legacy_stride = legacy[0].block_stride
    bundled_stride = bundled[0].block_stride
    assert all(t.block_stride == bundled_stride for t in bundled)

    regions = _regions_from_tensors(bundled)
    assert len(regions) >= 3, "indexer, CSA and bounded-window regions at least"

    def region_bytes(region):
        return sum(
            (
                region[i + 1].offset - region[i].offset
                if i + 1 < len(region)
                else bundled_stride - region[i].offset
            )
            for i in range(len(region))
        )

    # Every region fits, and the widest one sets the stride.
    sizes = [region_bytes(region) for region in regions]
    assert max(sizes) == bundled_stride
    assert bundled_stride < legacy_stride
    # The legacy block carried every region at once.
    assert legacy_stride == sum(
        (
            legacy[i + 1].offset - legacy[i].offset
            if i + 1 < len(legacy)
            else legacy_stride - legacy[i].offset
        )
        for i in range(len(legacy))
    )

    # No layer is dropped or duplicated by the repartition.
    assert sorted(name for t in bundled for name in t.shared_by) == sorted(
        name for t in legacy for name in t.shared_by
    )


def test_csa_layers_form_their_own_region(monkeypatch: pytest.MonkeyPatch):
    """The bundle-allocated layers must be alone in their region."""
    _, _, tensors = _multi_c4a_packed_layout(monkeypatch, role="consumer")

    csa = _csa_tensors(tensors)
    assert len(csa) == 3, "one slot per C4A layer"
    csa_regions = [
        region
        for region in _regions_from_tensors(tensors)
        if any(t in csa for t in region)
    ]
    assert len(csa_regions) == 1
    assert sorted(csa_regions[0], key=lambda t: t.offset) == sorted(
        csa, key=lambda t: t.offset
    )
    assert min(t.offset for t in csa) == 0


def test_regions_overlap_and_tile_internally(monkeypatch: pytest.MonkeyPatch):
    """Every region starts at byte 0; within a region slots never collide."""
    _, _, tensors = _multi_c4a_packed_layout(monkeypatch, role="consumer")
    stride = tensors[0].block_stride

    regions = _regions_from_tensors(tensors)
    for region in regions:
        assert region[0].offset == 0
        offsets = [t.offset for t in region]
        assert offsets == sorted(offsets)
        assert len(set(offsets)) == len(offsets)
    assert all(t.offset < stride for t in tensors)


def test_bundle_layout_raises_the_block_count(monkeypatch: pytest.MonkeyPatch):
    """A narrower block means more blocks out of the same memory."""
    available = 512 * 1024 * 1024
    _, legacy_blocks, legacy = _multi_c4a_packed_layout(
        monkeypatch, role="consumer", bundle="0", available_memory=available
    )
    _, bundled_blocks, bundled = _multi_c4a_packed_layout(
        monkeypatch, role="consumer", available_memory=available
    )

    assert legacy_blocks == available // legacy[0].block_stride
    assert bundled_blocks == available // bundled[0].block_stride
    assert bundled_blocks > legacy_blocks


@pytest.mark.parametrize("bundle", ["1", "0"])
def test_grouping_is_identical_across_roles(
    monkeypatch: pytest.MonkeyPatch, bundle: str
):
    """P and D must agree on the group structure, whatever the byte layout.

    The handoff carries one block-id list per KV cache group, so a producer
    and a consumer that disagree on grouping cannot map those lists onto each
    other. Only the region layout is allowed to differ by role.
    """
    consumer_groups, _, _ = _multi_c4a_packed_layout(
        monkeypatch, role="consumer", bundle=bundle
    )
    producer_groups, _, _ = _multi_c4a_packed_layout(
        monkeypatch, role="producer", bundle=bundle
    )

    assert [list(g.layer_names) for g in consumer_groups] == [
        list(g.layer_names) for g in producer_groups
    ]


def test_producer_region_split_is_enabled_by_default(
    monkeypatch: pytest.MonkeyPatch,
):
    """Producer and consumer share the full universal block geometry."""
    _, _, producer = _multi_c4a_packed_layout(monkeypatch, role="producer")
    _, _, consumer = _multi_c4a_packed_layout(monkeypatch, role="consumer")

    assert len(_regions_from_tensors(producer)) >= 3
    assert len(_regions_from_tensors(consumer)) >= 3
    assert consumer[0].block_stride == producer[0].block_stride


def test_producer_region_split_can_be_disabled_for_diagnosis(
    monkeypatch: pytest.MonkeyPatch,
):
    """The conservative producer geometry remains available for diagnosis."""
    _, _, producer = _multi_c4a_packed_layout(
        monkeypatch,
        role="producer",
        producer_region_split="0",
    )
    _, _, consumer = _multi_c4a_packed_layout(monkeypatch, role="consumer")

    assert len(_regions_from_tensors(producer)) == 1
    assert consumer[0].block_stride < producer[0].block_stride


@pytest.mark.parametrize(
    "unified_kv,role",
    [
        ("0", None),  # baseline
        ("0", "consumer"),  # baseline even if a role leaks in
    ],
)
def test_baseline_layout_keeps_one_region(
    monkeypatch: pytest.MonkeyPatch,
    unified_kv: str,
    role: str | None,
):
    """With Unified KV off, nothing splits and slots tile the block once."""
    _, _, tensors = _multi_c4a_packed_layout(
        monkeypatch, role=role, unified_kv=unified_kv
    )

    offsets = sorted(t.offset for t in tensors)
    assert len(set(offsets)) == len(offsets)
    stride = tensors[0].block_stride
    assert (
        sum(
            (
                (offsets[i + 1] - offsets[i])
                if i + 1 < len(offsets)
                else stride - offsets[i]
            )
            for i in range(len(offsets))
        )
        == stride
    )
