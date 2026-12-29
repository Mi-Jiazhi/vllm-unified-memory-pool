# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Window groups split stage by stage (UNIFIED_KV_PP_BALANCED_WINDOW_GROUPS)."""

from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.models.deepseek_v4.attention import (
    DeepseekV4Attention,
    DeepseekV4IndexerCache,
)
from vllm.models.deepseek_v4.compressor import CompressorStateCache
from vllm.v1.core.kv_cache_utils import (
    _get_kv_cache_groups_uniform_groups,
    _is_bounded_window_group,
    _project_kv_cache_groups_to_worker,
    generate_scheduler_kv_cache_config,
    get_kv_cache_configs,
    group_and_unify_kv_cache_specs,
    packed_block_bytes,
)
from vllm.v1.kv_cache_interface import KVCacheSpec, SlidingWindowMLASpec
from vllm.v1.unified_kv.config import reset_unified_kv_config_cache

# DeepSeek V4: 61 layers + one MTP layer, PP2 as deployed (31 / 31).
NUM_HIDDEN_LAYERS = 61
STAGE_LAYERS = (range(0, 31), range(31, 62))
CACHE_CONFIG = SimpleNamespace(block_size=256, cache_dtype="fp8_ds_mla")
SPEC_CONFIG = SimpleNamespace(cache_config=CACHE_CONFIG)

# Prompt-scaled region of each stage: C128A main (1,728 B) + C4 indexer K
# (8,640 B) pages; the C4A bundle (15 x 9,792 B) is narrower on both.
STAGE_BLOCK_BYTES = (16 * 1728 + 15 * 8640, 15 * 1728 + 15 * 8640)
DEFAULT_BLOCK_BYTES = 8 * 37440


def _compress_ratio(layer: int) -> int:
    if layer >= NUM_HIDDEN_LAYERS:
        return 1
    if layer < 2:
        return 128
    return 4 if layer % 2 == 0 else 128


def _state_spec(state_dim: int, compress_ratio: int, derive: bool) -> KVCacheSpec:
    cache = SimpleNamespace(
        state_dim=state_dim,
        dtype=torch.float32,
        compress_ratio=compress_ratio,
        derive_from_c4a_main_page=derive,
        sliding_window=(1 + (compress_ratio == 4)) * compress_ratio,
    )
    return CompressorStateCache.get_kv_cache_spec(cache, SPEC_CONFIG)


def _layer_specs(layer: int) -> dict[str, KVCacheSpec]:
    """One layer's KV cache specs, in the model's registration order."""
    prefix = f"model.layers.{layer}.attn"
    ratio = _compress_ratio(layer)
    specs: dict[str, KVCacheSpec] = {}
    if ratio == 4:
        specs[f"{prefix}.indexer.k_cache"] = DeepseekV4IndexerCache.get_kv_cache_spec(
            SimpleNamespace(
                cache_config=CACHE_CONFIG,
                head_dim=132,
                dtype=torch.uint8,
                compress_ratio=4,
            ),
            SPEC_CONFIG,
        )
        specs[f"{prefix}.indexer.compressor.state_cache"] = _state_spec(512, 4, False)
    specs[f"{prefix}.swa_cache"] = SlidingWindowMLASpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        sliding_window=128,
        cache_dtype_str="fp8_ds_mla",
        alignment=576,
        model_version="deepseek_v4",
    )
    if ratio > 1:
        main = DeepseekV4Attention.get_kv_cache_spec(
            SimpleNamespace(
                compress_ratio=ratio,
                kv_cache_dtype="fp8_ds_mla",
                kv_cache_torch_dtype=torch.bfloat16,
                head_dim=512,
            ),
            SPEC_CONFIG,
        )
        assert main is not None
        specs[prefix] = main
        coff = 1 + (ratio == 4)
        specs[f"{prefix}.compressor.state_cache"] = _state_spec(
            2 * coff * 512, ratio, ratio == 4
        )
    return specs


def _stage_specs() -> list[dict[str, KVCacheSpec]]:
    return [
        {name: spec for layer in layers for name, spec in _layer_specs(layer).items()}
        for layers in STAGE_LAYERS
    ]


@pytest.fixture
def ukv_env(monkeypatch: pytest.MonkeyPatch):
    def apply(*, balanced: bool, role: str = "producer") -> None:
        monkeypatch.setenv("UNIFIED_KV", "1")
        monkeypatch.setenv("UNIFIED_KV_ROLE", role)
        monkeypatch.setenv("UNIFIED_KV_CONSERVE_POOL", "0")
        monkeypatch.setenv("UNIFIED_KV_CSA_STORAGE_PAGE_SIZE", "16")
        monkeypatch.setenv(
            "UNIFIED_KV_PP_BALANCED_WINDOW_GROUPS", "1" if balanced else "0"
        )
        reset_unified_kv_config_cache()

    yield apply
    reset_unified_kv_config_cache()


def _groups(*, with_pp_ranks: bool = True):
    stage_specs = _stage_specs()
    merged = {name: spec for specs in stage_specs for name, spec in specs.items()}
    layer_pp_ranks = {
        name: stage for stage, specs in enumerate(stage_specs) for name in specs
    }
    grouped = group_and_unify_kv_cache_specs(
        merged, split_unified_kv_transfer_modes=True
    )
    assert grouped is not None
    groups = _get_kv_cache_groups_uniform_groups(
        grouped, layer_pp_ranks if with_pp_ranks else None
    )
    return groups, stage_specs, layer_pp_ranks


def _stage_block_bytes(groups, stage_specs) -> list[int]:
    return [
        packed_block_bytes(_project_kv_cache_groups_to_worker(groups, specs))
        for specs in stage_specs
    ]


def _layout(groups) -> list[list[str]]:
    return [list(group.layer_names) for group in groups]


def test_default_grouping_leaves_window_groups_on_one_stage(ukv_env):
    ukv_env(balanced=False)
    groups, stage_specs, layer_pp_ranks = _groups()

    assert _layout(groups) == _layout(_groups(with_pp_ranks=False)[0])
    assert _stage_block_bytes(groups, stage_specs) == [DEFAULT_BLOCK_BYTES] * 2
    single_stage = [
        group
        for group in groups
        if _is_bounded_window_group(group)
        and len({layer_pp_ranks[name] for name in group.layer_names}) == 1
    ]
    assert single_stage


def test_balanced_grouping_halves_the_block(ukv_env):
    ukv_env(balanced=False)
    default_groups, _, _ = _groups()
    ukv_env(balanced=True)
    groups, stage_specs, layer_pp_ranks = _groups()

    assert _stage_block_bytes(groups, stage_specs) == list(STAGE_BLOCK_BYTES)
    # Same number of groups, prompt-scaled groups untouched, every layer once.
    assert len(groups) == len(default_groups)
    window = [g for g in groups if _is_bounded_window_group(g)]
    assert len(window) == 17
    assert _layout([g for g in groups if not _is_bounded_window_group(g)]) == _layout(
        [g for g in default_groups if not _is_bounded_window_group(g)]
    )
    names = [name for group in groups for name in group.layer_names]
    assert sorted(names) == sorted(layer_pp_ranks)

    # Each window group holds an even share of both stages.
    for group in window:
        per_stage = Counter(layer_pp_ranks[name] for name in group.layer_names)
        assert set(per_stage) == {0, 1}
        assert abs(per_stage[0] - per_stage[1]) <= 2, group.layer_names
    swa = [g for g in window if g.layer_names[0].endswith("swa_cache")]
    assert len(swa) == 8
    assert all(len(g.layer_names) in (7, 8) for g in swa)


def test_balanced_grouping_is_identical_across_roles(ukv_env):
    ukv_env(balanced=True, role="producer")
    producer, _, _ = _groups()
    ukv_env(balanced=True, role="consumer")
    consumer, _, _ = _groups()

    assert _layout(producer) == _layout(consumer)


def test_balanced_grouping_without_pipeline_stages_is_unchanged(ukv_env):
    ukv_env(balanced=False)
    default_groups, _, _ = _groups(with_pp_ranks=False)
    ukv_env(balanced=True)
    groups, _, _ = _groups(with_pp_ranks=False)

    assert _layout(groups) == _layout(default_groups)


def _vllm_config() -> MagicMock:
    config = MagicMock()
    config.parallel_config.pipeline_parallel_size = 2
    config.parallel_config.decode_context_parallel_size = 1
    config.parallel_config.prefill_context_parallel_size = 1
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.scheduler_config.max_num_batched_tokens = 8192
    config.speculative_config = None
    config.kv_transfer_config = None
    config.cache_config.num_gpu_blocks_override = None
    config.model_config.max_model_len = 131072
    config.model_config.original_max_model_len = 131072
    return config


def _kv_cache_configs():
    stage_specs = _stage_specs()
    # PP2 x TP2, workers in rank order.
    worker_specs = [stage_specs[rank // 2] for rank in range(4)]
    return get_kv_cache_configs(_vllm_config(), worker_specs, [20 * 2**30] * 4)


def test_kv_cache_configs_use_each_stage_block_width(ukv_env):
    ukv_env(balanced=False)
    default = _kv_cache_configs()
    ukv_env(balanced=True)
    configs = _kv_cache_configs()

    strides = [{t.block_stride for t in c.kv_cache_tensors} for c in configs]
    assert strides == [{STAGE_BLOCK_BYTES[rank // 2]} for rank in range(4)]
    assert {c.num_blocks for c in configs} == {20 * 2**30 // STAGE_BLOCK_BYTES[0]}
    for config in configs:
        stride = config.kv_cache_tensors[0].block_stride
        assert all(
            t.size == stride * config.num_blocks for t in config.kv_cache_tensors
        )
    assert configs[0].num_blocks > 1.8 * default[0].num_blocks

    scheduler = generate_scheduler_kv_cache_config(configs)
    for group_id, group in enumerate(scheduler.kv_cache_groups):
        if _is_bounded_window_group(group):
            assert scheduler.group_pp_ranks(group_id) == (0, 1)

    # Peers and store keys built with the other grouping must not match.
    assert configs[0].kv_cache_group_layout
    assert default[0].kv_cache_group_layout == ""
    assert configs[0].pp_layer_split != default[0].pp_layer_split
    assert len({c.pp_layer_split for c in configs}) == 1
