# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""External per-layer and per-group policy metadata for Unified KV."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from vllm.v1.unified_kv.config import UnifiedKVConfig
from vllm.v1.unified_kv.warm_pages import UnifiedKVWarmPolicy

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

UnifiedKVTransferMode = Literal["full", "partial"]
UnifiedKVAllocatorMode = Literal["shared", "namespace"]


def transfer_mode_for_kv_cache_spec(
    kv_cache_spec: KVCacheSpec,
) -> UnifiedKVTransferMode:
    """Choose full or partial transfer from the layer's cache semantics."""
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        transfer_modes = {
            transfer_mode_for_kv_cache_spec(spec)
            for spec in kv_cache_spec.kv_cache_specs.values()
        }
        if len(transfer_modes) != 1:
            raise ValueError(
                "A KV cache group cannot mix full-transfer and "
                "partial-transfer layer specs."
            )
        return transfer_modes.pop()

    return "partial" if is_sparse_main_spec(kv_cache_spec) else "full"


def is_sparse_main_spec(kv_cache_spec: KVCacheSpec) -> bool:
    """Whether the spec is a top-k-selected main attention cache.

    DeepSeek V4 C4A is compressed sparse attention: its main compressed KV
    cache can use partial residency, while the C4 indexer cache (model_version
    unset) and C128A/HCA stay full-transfer. DeepSeek V3.2 (and GLM-5) select
    raw tokens from an uncompressed main cache stored in the 656-byte
    ``fp8_ds_mla`` layout; their indexer K caches carry no cache dtype string
    and stay full-transfer. Block-sparse GQA (MiniMax M3) selects whole pages
    of its main K/V cache; its dense layers and indexer caches stay
    full-transfer.
    """
    from vllm.v1.kv_cache_interface import BlockSparseAttentionSpec, MLAAttentionSpec

    if isinstance(kv_cache_spec, BlockSparseAttentionSpec):
        return True
    if not isinstance(kv_cache_spec, MLAAttentionSpec):
        return False
    if kv_cache_spec.is_draft_layer:
        return False
    if kv_cache_spec.model_version == "deepseek_v4":
        return kv_cache_spec.compress_ratio == 4
    return (
        kv_cache_spec.model_version is None
        and kv_cache_spec.compress_ratio == 1
        and kv_cache_spec.cache_dtype_str == "fp8_ds_mla"
    )


def is_token_sparse_mla_spec(kv_cache_spec: KVCacheSpec) -> bool:
    """Whether the spec is a token-level sparse MLA main cache.

    These are the DeepSeek V3.2 / GLM-5 layers the sparse MLA split decoder
    serves, as opposed to DeepSeek V4 C4A and block-sparse GQA main caches.
    """
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    return (
        isinstance(kv_cache_spec, MLAAttentionSpec)
        and kv_cache_spec.model_version is None
        and is_sparse_main_spec(kv_cache_spec)
    )


@dataclass(frozen=True, kw_only=True)
class UnifiedKVLayerPolicy:
    """Unified KV policy for one layer, kept separate from its KVCacheSpec."""

    layer_name: str
    enabled: bool = False
    transfer_mode: UnifiedKVTransferMode = "partial"
    allocator_mode: UnifiedKVAllocatorMode = "shared"
    warm_policy: UnifiedKVWarmPolicy = "all"
    local_page_budget: int = 0
    local_page_ratio: float | None = None
    stride: int = 1
    dry_run: bool = False
    allow_remote_blocks: bool = False
    supports_remote_fetch: bool = False
    # Blocks per request backing the token-granular miss buffer.
    token_buffer_blocks: int = 0

    def __post_init__(self) -> None:
        if self.local_page_budget < 0:
            raise ValueError("local_page_budget must be non-negative.")
        if self.local_page_ratio is not None and not (
            0.0 < self.local_page_ratio <= 1.0
        ):
            raise ValueError(
                "local_page_ratio must be in (0, 1] or None, got "
                f"{self.local_page_ratio}."
            )
        if self.stride <= 0:
            raise ValueError("stride must be positive.")
        if self.token_buffer_blocks < 0:
            raise ValueError("token_buffer_blocks must be non-negative.")

    @classmethod
    def from_config(
        cls,
        layer_name: str,
        config: UnifiedKVConfig,
        *,
        enabled: bool | None = None,
        transfer_mode: UnifiedKVTransferMode = "partial",
        allocator_mode: UnifiedKVAllocatorMode | None = None,
        supports_remote_fetch: bool = False,
    ) -> UnifiedKVLayerPolicy:
        """Create per-layer metadata from the global Unified KV defaults."""
        return cls(
            layer_name=layer_name,
            enabled=config.enabled if enabled is None else enabled,
            transfer_mode=transfer_mode,
            allocator_mode=(
                allocator_mode
                if allocator_mode is not None
                else "namespace"
                if transfer_mode == "partial"
                else "shared"
            ),
            warm_policy=config.warm_policy,
            local_page_budget=config.warm_page_budget,
            local_page_ratio=(
                None if config.resident_page_ratio == -1 else config.resident_page_ratio
            ),
            stride=config.stride,
            dry_run=config.dry_run,
            allow_remote_blocks=config.allow_remote_blocks,
            supports_remote_fetch=supports_remote_fetch,
            token_buffer_blocks=(
                config.token_buffer_blocks_per_request
                if transfer_mode == "partial"
                else 0
            ),
        )


@dataclass(frozen=True, kw_only=True)
class UnifiedKVGroupPolicy:
    """Unified KV policy for the selected layers in one KV cache group."""

    group_id: int
    layer_names: tuple[str, ...] = ()
    enabled_layer_names: tuple[str, ...] = ()
    transfer_mode: UnifiedKVTransferMode = "partial"
    allocator_mode: UnifiedKVAllocatorMode = "shared"
    warm_policy: UnifiedKVWarmPolicy = "all"
    local_page_budget: int = 0
    local_page_ratio: float | None = None
    stride: int = 1
    dry_run: bool = False
    allow_remote_blocks: bool = False
    supports_remote_fetch: bool = False
    token_buffer_blocks: int = 0

    def __post_init__(self) -> None:
        if self.local_page_budget < 0:
            raise ValueError("local_page_budget must be non-negative.")
        if self.local_page_ratio is not None and not (
            0.0 < self.local_page_ratio <= 1.0
        ):
            raise ValueError(
                "local_page_ratio must be in (0, 1] or None, got "
                f"{self.local_page_ratio}."
            )
        if self.stride <= 0:
            raise ValueError("stride must be positive.")
        if self.token_buffer_blocks < 0:
            raise ValueError("token_buffer_blocks must be non-negative.")
        if not set(self.enabled_layer_names).issubset(self.layer_names):
            raise ValueError("enabled_layer_names must belong to layer_names.")

    @property
    def enabled(self) -> bool:
        return bool(self.enabled_layer_names)

    @classmethod
    def from_layer_policies(
        cls,
        group_id: int,
        layer_names: Iterable[str],
        layer_policies: Mapping[str, UnifiedKVLayerPolicy],
    ) -> UnifiedKVGroupPolicy:
        """Aggregate compatible layer policies without touching cache specs."""
        names = tuple(layer_names)
        policies = tuple(layer_policies[name] for name in names)
        enabled_policies = tuple(policy for policy in policies if policy.enabled)
        if not enabled_policies:
            return cls(group_id=group_id, layer_names=names)

        first = enabled_policies[0]
        comparable_fields = (
            "transfer_mode",
            "allocator_mode",
            "warm_policy",
            "local_page_budget",
            "local_page_ratio",
            "stride",
            "dry_run",
            "allow_remote_blocks",
            "token_buffer_blocks",
        )
        if any(
            any(
                getattr(policy, field_name) != getattr(first, field_name)
                for field_name in comparable_fields
            )
            for policy in enabled_policies[1:]
        ):
            raise ValueError(
                "Enabled layers in a Unified KV group must use compatible policies."
            )

        return cls(
            group_id=group_id,
            layer_names=names,
            enabled_layer_names=tuple(policy.layer_name for policy in enabled_policies),
            transfer_mode=first.transfer_mode,
            allocator_mode=first.allocator_mode,
            warm_policy=first.warm_policy,
            local_page_budget=first.local_page_budget,
            local_page_ratio=first.local_page_ratio,
            stride=first.stride,
            dry_run=first.dry_run,
            allow_remote_blocks=first.allow_remote_blocks,
            supports_remote_fetch=all(
                policy.supports_remote_fetch for policy in enabled_policies
            ),
            token_buffer_blocks=first.token_buffer_blocks,
        )


@dataclass(frozen=True, kw_only=True)
class UnifiedKVPolicyMap:
    """External Unified KV policies indexed independently of KVCacheSpec."""

    layer_policies: Mapping[str, UnifiedKVLayerPolicy] = field(default_factory=dict)
    group_policies: Mapping[int, UnifiedKVGroupPolicy] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "layer_policies", dict(self.layer_policies))
        object.__setattr__(self, "group_policies", dict(self.group_policies))

    @classmethod
    def from_config(
        cls,
        config: UnifiedKVConfig,
        *,
        layer_names: Iterable[str],
        group_layer_names: Mapping[int, Iterable[str]] | None = None,
        enabled_layer_names: Collection[str] | None = None,
        excluded_layer_names: Collection[str] = (),
        transfer_modes: Mapping[str, UnifiedKVTransferMode] | None = None,
        allocator_modes: Mapping[str, UnifiedKVAllocatorMode] | None = None,
        supports_remote_fetch: bool | Mapping[str, bool] = False,
    ) -> UnifiedKVPolicyMap:
        """Apply global defaults to concrete layers and optional cache groups."""
        names = tuple(dict.fromkeys(layer_names))
        known_names = set(names)
        selected_names = (
            known_names if enabled_layer_names is None else set(enabled_layer_names)
        )
        excluded_names = set(excluded_layer_names)
        unknown_selected = selected_names - known_names
        if unknown_selected:
            raise ValueError(
                "Unified KV policy selects unknown layers: "
                f"{sorted(unknown_selected)!r}."
            )

        def layer_supports_remote_fetch(layer_name: str) -> bool:
            if isinstance(supports_remote_fetch, bool):
                return supports_remote_fetch
            return supports_remote_fetch.get(layer_name, False)

        layer_policies = {
            layer_name: UnifiedKVLayerPolicy.from_config(
                layer_name,
                config,
                enabled=(
                    config.enabled
                    and layer_name in selected_names
                    and layer_name not in excluded_names
                ),
                transfer_mode=(
                    transfer_modes.get(layer_name, "partial")
                    if transfer_modes is not None
                    else "partial"
                ),
                allocator_mode=(
                    allocator_modes.get(layer_name)
                    if allocator_modes is not None
                    else None
                ),
                supports_remote_fetch=layer_supports_remote_fetch(layer_name),
            )
            for layer_name in names
        }

        group_policies: dict[int, UnifiedKVGroupPolicy] = {}
        if group_layer_names is not None:
            for group_id, group_layers in group_layer_names.items():
                group_names = tuple(group_layers)
                unknown_group_layers = set(group_names) - known_names
                if unknown_group_layers:
                    raise ValueError(
                        f"Unified KV group {group_id} contains unknown layers: "
                        f"{sorted(unknown_group_layers)!r}."
                    )
                group_policies[group_id] = UnifiedKVGroupPolicy.from_layer_policies(
                    group_id,
                    group_names,
                    layer_policies,
                )

        return cls(
            layer_policies=layer_policies,
            group_policies=group_policies,
        )

    @classmethod
    def from_kv_cache_config(
        cls,
        config: UnifiedKVConfig,
        kv_cache_config: KVCacheConfig,
    ) -> UnifiedKVPolicyMap:
        """Build policies from concrete cache groups and layer semantics."""
        layer_names: list[str] = []
        group_layer_names: dict[int, tuple[str, ...]] = {}
        transfer_modes: dict[str, UnifiedKVTransferMode] = {}
        allocator_modes: dict[str, UnifiedKVAllocatorMode] = {}
        supports_remote_fetch: dict[str, bool] = {}
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
            group_names = tuple(group.layer_names)
            group_layer_names[group_id] = group_names
            layer_names.extend(group_names)
            semantic_mode = transfer_mode_for_kv_cache_spec(group.kv_cache_spec)
            transfer_mode: UnifiedKVTransferMode = (
                semantic_mode if config.role == "consumer" else "full"
            )
            allocator_mode: UnifiedKVAllocatorMode = (
                "namespace" if semantic_mode == "partial" else "shared"
            )
            transfer_modes.update(dict.fromkeys(group_names, transfer_mode))
            allocator_modes.update(dict.fromkeys(group_names, allocator_mode))
            supports_remote_fetch.update(
                dict.fromkeys(
                    group_names,
                    config.role == "consumer" and transfer_mode == "partial",
                )
            )

        return cls.from_config(
            config,
            layer_names=layer_names,
            group_layer_names=group_layer_names,
            transfer_modes=transfer_modes,
            allocator_modes=allocator_modes,
            supports_remote_fetch=supports_remote_fetch,
        )

    def policy_for_layer(self, layer_name: str) -> UnifiedKVLayerPolicy:
        return self.layer_policies.get(
            layer_name,
            UnifiedKVLayerPolicy(layer_name=layer_name),
        )

    def policy_for_group(
        self,
        group_id: int,
        layer_names: Iterable[str] | None = None,
    ) -> UnifiedKVGroupPolicy:
        if group_policy := self.group_policies.get(group_id):
            return group_policy
        if layer_names is None:
            return UnifiedKVGroupPolicy(group_id=group_id)

        names = tuple(layer_names)
        layer_policies = {
            layer_name: self.policy_for_layer(layer_name) for layer_name in names
        }
        return UnifiedKVGroupPolicy.from_layer_policies(
            group_id,
            names,
            layer_policies,
        )


def policy_for_layer(
    policy_map: UnifiedKVPolicyMap | None,
    layer_name: str,
) -> UnifiedKVLayerPolicy:
    """Return a layer policy, failing closed to disabled metadata."""
    if policy_map is None:
        return UnifiedKVLayerPolicy(layer_name=layer_name)
    return policy_map.policy_for_layer(layer_name)


def policy_for_group(
    policy_map: UnifiedKVPolicyMap | None,
    group_id: int,
    layer_names: Iterable[str] | None = None,
) -> UnifiedKVGroupPolicy:
    """Return a group policy, failing closed to disabled metadata."""
    if policy_map is None:
        return UnifiedKVGroupPolicy(
            group_id=group_id,
            layer_names=tuple(layer_names or ()),
        )
    return policy_map.policy_for_group(group_id, layer_names)
