# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy

import pytest
import torch

from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
)
from vllm.v1.unified_kv.config import UnifiedKVConfig
from vllm.v1.unified_kv.policy import (
    UnifiedKVGroupPolicy,
    UnifiedKVLayerPolicy,
    UnifiedKVPolicyMap,
    policy_for_group,
    policy_for_layer,
    transfer_mode_for_kv_cache_spec,
)

MAIN_ATTN = "model.layers.0.self_attn"
INDEXER_CACHE = "model.layers.0.self_attn.indexer.k_cache"


def test_default_policy_is_disabled():
    policy_map = UnifiedKVPolicyMap()

    assert not policy_for_layer(policy_map, MAIN_ATTN).enabled
    assert not policy_for_layer(None, MAIN_ATTN).enabled
    assert not policy_for_group(policy_map, 0).enabled
    assert not policy_for_group(None, 0).enabled


def test_global_config_generates_per_layer_and_group_policy():
    config = UnifiedKVConfig(
        enabled=True,
        warm_policy="recent",
        warm_page_budget=2,
        stride=3,
        dry_run=True,
    )

    policy_map = UnifiedKVPolicyMap.from_config(
        config,
        layer_names=[MAIN_ATTN, INDEXER_CACHE],
        group_layer_names={0: [MAIN_ATTN, INDEXER_CACHE]},
        supports_remote_fetch={MAIN_ATTN: True, INDEXER_CACHE: True},
    )

    layer_policy = policy_for_layer(policy_map, MAIN_ATTN)
    group_policy = policy_for_group(policy_map, 0)
    assert layer_policy.enabled
    assert layer_policy.warm_policy == "recent"
    assert layer_policy.local_page_budget == 2
    assert layer_policy.local_page_ratio == 0.4
    assert layer_policy.stride == 3
    assert layer_policy.dry_run
    assert layer_policy.supports_remote_fetch
    assert group_policy.enabled
    assert group_policy.enabled_layer_names == (MAIN_ATTN, INDEXER_CACHE)
    assert group_policy.supports_remote_fetch


def test_legacy_ratio_config_propagates_none():
    policy_map = UnifiedKVPolicyMap.from_config(
        UnifiedKVConfig(
            enabled=True,
            resident_page_ratio=-1,
            warm_policy="recent",
            dry_run=True,
        ),
        layer_names=[MAIN_ATTN],
    )

    assert policy_for_layer(policy_map, MAIN_ATTN).local_page_ratio is None


def test_invalid_layer_policy_ratio_raises():
    with pytest.raises(ValueError, match="local_page_ratio"):
        UnifiedKVLayerPolicy(
            layer_name=MAIN_ATTN,
            enabled=True,
            local_page_ratio=1.5,
        )


def test_group_policy_rejects_mismatched_ratios():
    policies = {
        MAIN_ATTN: UnifiedKVLayerPolicy(
            layer_name=MAIN_ATTN,
            enabled=True,
            local_page_ratio=0.4,
        ),
        INDEXER_CACHE: UnifiedKVLayerPolicy(
            layer_name=INDEXER_CACHE,
            enabled=True,
            local_page_ratio=0.5,
        ),
    }

    with pytest.raises(ValueError, match="compatible policies"):
        UnifiedKVGroupPolicy.from_layer_policies(
            0,
            [MAIN_ATTN, INDEXER_CACHE],
            policies,
        )


def test_policy_selects_main_attention_and_excludes_indexer_cache():
    config = UnifiedKVConfig(
        enabled=True,
        warm_policy="recent",
        warm_page_budget=2,
        dry_run=True,
    )

    policy_map = UnifiedKVPolicyMap.from_config(
        config,
        layer_names=[MAIN_ATTN, INDEXER_CACHE],
        group_layer_names={0: [MAIN_ATTN, INDEXER_CACHE]},
        enabled_layer_names={MAIN_ATTN},
        excluded_layer_names={INDEXER_CACHE},
        supports_remote_fetch={MAIN_ATTN: True},
    )

    assert policy_for_layer(policy_map, MAIN_ATTN).enabled
    assert not policy_for_layer(policy_map, INDEXER_CACHE).enabled
    group_policy = policy_for_group(policy_map, 0)
    assert group_policy.enabled
    assert group_policy.layer_names == (MAIN_ATTN, INDEXER_CACHE)
    assert group_policy.enabled_layer_names == (MAIN_ATTN,)
    assert group_policy.supports_remote_fetch


def test_policy_does_not_modify_or_replace_kv_cache_specs():
    specs = {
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
    }
    original_ids = {name: id(spec) for name, spec in specs.items()}
    original_specs = specs.copy()

    UnifiedKVPolicyMap.from_config(
        UnifiedKVConfig(enabled=True, dry_run=True),
        layer_names=specs,
        enabled_layer_names={MAIN_ATTN},
        excluded_layer_names={INDEXER_CACHE},
    )

    assert specs == original_specs
    assert {name: id(spec) for name, spec in specs.items()} == original_ids
    assert all(type(spec) is MLAAttentionSpec for spec in specs.values())


def test_policy_map_is_copyable_external_metadata():
    policy_map = UnifiedKVPolicyMap.from_config(
        UnifiedKVConfig(
            enabled=True,
            warm_policy="recent",
            warm_page_budget=2,
            dry_run=True,
        ),
        layer_names=[MAIN_ATTN, INDEXER_CACHE],
        group_layer_names={0: [MAIN_ATTN, INDEXER_CACHE]},
        enabled_layer_names={MAIN_ATTN},
    )

    assert copy.deepcopy(policy_map) == policy_map


def test_group_policy_can_be_derived_from_concrete_group_layers():
    policy_map = UnifiedKVPolicyMap.from_config(
        UnifiedKVConfig(
            enabled=True,
            warm_policy="recent",
            warm_page_budget=2,
            dry_run=True,
        ),
        layer_names=[MAIN_ATTN, INDEXER_CACHE],
        enabled_layer_names={MAIN_ATTN},
        excluded_layer_names={INDEXER_CACHE},
    )

    main_group = policy_for_group(policy_map, 0, [MAIN_ATTN])
    indexer_group = policy_for_group(policy_map, 1, [INDEXER_CACHE])

    assert main_group.enabled
    assert main_group.enabled_layer_names == (MAIN_ATTN,)
    assert not indexer_group.enabled


def test_deepseek_v4_transfer_mode_distinguishes_csa_hca_and_indexer():
    csa_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=4,
        model_version="deepseek_v4",
    )
    indexer_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        compress_ratio=4,
    )
    hca_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=128,
        model_version="deepseek_v4",
    )

    assert transfer_mode_for_kv_cache_spec(csa_spec) == "partial"
    assert transfer_mode_for_kv_cache_spec(indexer_spec) == "full"
    assert transfer_mode_for_kv_cache_spec(hca_spec) == "full"


def test_policy_map_from_cache_config_assigns_transfer_modes():
    csa_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=4,
        model_version="deepseek_v4",
    )
    hca_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=128,
        model_version="deepseek_v4",
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec([MAIN_ATTN], csa_spec),
            KVCacheGroupSpec([INDEXER_CACHE], hca_spec),
        ],
    )

    policy_map = UnifiedKVPolicyMap.from_kv_cache_config(
        UnifiedKVConfig(
            enabled=True,
            role="consumer",
            warm_policy="recent",
            dry_run=True,
        ),
        kv_cache_config,
    )

    consumer_csa = policy_for_group(policy_map, 0)
    consumer_hca = policy_for_group(policy_map, 1)
    assert consumer_csa.transfer_mode == "partial"
    assert consumer_csa.allocator_mode == "namespace"
    assert consumer_csa.supports_remote_fetch
    assert consumer_hca.transfer_mode == "full"
    assert consumer_hca.allocator_mode == "shared"
    assert not consumer_hca.supports_remote_fetch

    producer_policy_map = UnifiedKVPolicyMap.from_kv_cache_config(
        UnifiedKVConfig(
            enabled=True,
            role="producer",
            warm_policy="recent",
            dry_run=True,
        ),
        kv_cache_config,
    )
    producer_csa = policy_for_group(producer_policy_map, 0)
    producer_hca = policy_for_group(producer_policy_map, 1)
    assert producer_csa.transfer_mode == "full"
    assert producer_csa.allocator_mode == "namespace"
    assert not producer_csa.supports_remote_fetch
    assert producer_hca.transfer_mode == "full"
    assert producer_hca.allocator_mode == "shared"

    auto_policy_map = UnifiedKVPolicyMap.from_kv_cache_config(
        UnifiedKVConfig(enabled=True, role="auto", dry_run=True),
        kv_cache_config,
    )
    auto_csa = policy_for_group(auto_policy_map, 0)
    assert auto_csa.transfer_mode == "full"
    assert auto_csa.allocator_mode == "namespace"
    assert not auto_csa.supports_remote_fetch
