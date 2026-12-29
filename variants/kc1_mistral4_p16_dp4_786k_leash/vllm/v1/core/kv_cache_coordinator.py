# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import operator
import os
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from itertools import compress
from typing import TYPE_CHECKING, Any, NamedTuple

from vllm import envs
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool, BlockPoolNamespace
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashList,
    BlockHashListWithBlockSize,
    BlockHashWithGroupId,
    KVCacheBlock,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CarryWindowManager,
    CrossAttentionManager,
    FullAttentionManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
    get_manager_for_kv_cache_spec,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.request import Request
from vllm.v1.unified_kv.bundle_allocator import C4ABundleAllocator
from vllm.v1.unified_kv.config import (
    STORE_EXPORT_TAIL_INTERVAL,
    default_prefix_cache_retention_interval,
    get_unified_kv_config,
    use_c4a_bundle_allocator,
    use_packed_region_split,
    use_producer_c4a_permutation,
    use_producer_prefill_window_recycling,
)
from vllm.v1.unified_kv.policy import (
    UnifiedKVPolicyMap,
    policy_for_group,
)

if TYPE_CHECKING:
    from vllm.v1.unified_kv.c4a_permutation import C4APermutationPlan

logger = init_logger(__name__)

# UNIFIED_KV_ALLOC_TRACE=1 dumps the per-KV-cache-group block requirement of the
# first few requests. Comparing the breakdown between a baseline and a unified
# run is the only direct way to see which group is responsible for a difference
# in per-request decode footprint: the aggregate pool usage gauge cannot.
#
# The bound is configurable because a P/D decode engine admits several tiny
# warmup requests (peer-fetch negotiation, connector handshake) before the first
# real one, and a bound of 3 spends the whole budget on 8-token requests whose
# footprint says nothing.
_ALLOC_TRACE = os.environ.get("UNIFIED_KV_ALLOC_TRACE") == "1"
_ASSERT_NO_ALIAS = os.environ.get("UNIFIED_KV_ASSERT_NO_ALIAS") == "1"
_ALLOC_TRACE_MAX_REQS = int(os.environ.get("UNIFIED_KV_ALLOC_TRACE_MAX_REQS", "3"))
_alloc_traced_reqs: set[str] = set()
# Recount every block an eviction touches against BlockPool.key_groups_by_block.
_KEY_INDEX_CHECK = os.environ.get("UNIFIED_KV_KEY_INDEX_CHECK") == "1"
_key_index_check_stats = {"calls": 0, "blocks": 0, "mismatched_calls": 0}


def _check_key_index(pools: list[BlockPool], slots: list[tuple[int, int]]) -> bool:
    """Recount the key index of each in-range slot's block; repair and log
    any entry that drifted.

    Returns:
        True if every entry matched.
    """
    stats = _key_index_check_stats
    checked: set[tuple[int, int]] = set()
    mismatches = []
    for group_id, block_id in slots:
        if not 0 <= group_id < len(pools):
            break
        pool = pools[group_id]
        if not 0 <= block_id < len(pool.blocks):
            break
        if (id(pool), block_id) in checked:
            continue
        checked.add((id(pool), block_id))
        indexed = pool.indexed_block_key_groups(block_id)
        if indexed != pool.recount_block_key_groups(block_id):
            mismatches.append((pool, block_id, indexed))
    stats["calls"] += 1
    stats["blocks"] += len(checked)
    if stats["calls"] == 1 or stats["calls"] % 500 == 0:
        logger.info("Unified KV key index check: %s", stats)
    if not mismatches:
        return True
    stats["mismatched_calls"] += 1
    pool, block_id, indexed = mismatches[0]
    logger.error(
        "Unified KV key index mismatch on %d of %d blocks (first: namespace=%s "
        "block=%d index=%s keys=%s); evicting this batch without the index",
        len(mismatches),
        len(checked),
        pool.namespace_id,
        block_id,
        indexed,
        pool.recount_block_key_groups(block_id),
    )
    for pool, block_id, _ in mismatches:
        pool.reindex_block_keys(block_id)
    return False


def _validate_prefix_cache_retention_interval(
    retention_interval: int | None,
    scheduler_block_size: int,
    kv_cache_config: KVCacheConfig,
) -> None:
    if retention_interval is None:
        return

    # Retention sparsifies sliding-window and Mamba (linear-attention)
    # checkpoints; full-attention and chunked-local groups cache densely and
    # ignore it (their hit granularity must stay fine).
    def _has_window_or_mamba(spec) -> bool:
        if isinstance(spec, UniformTypeKVCacheSpecs):
            return any(
                isinstance(s, (SlidingWindowSpec, MambaSpec))
                for s in spec.kv_cache_specs.values()
            )
        return isinstance(spec, (SlidingWindowSpec, MambaSpec))

    if not any(
        _has_window_or_mamba(g.kv_cache_spec)
        for g in kv_cache_config.kv_cache_groups
    ):
        raise ValueError(
            "VLLM_PREFIX_CACHE_RETENTION_INTERVAL is set but this model has "
            "no sliding-window or Mamba KV cache group, so retention has no "
            "effect. Unset it (it only applies to sliding-window and Mamba "
            "attention)."
        )

    if retention_interval < 0 or retention_interval % scheduler_block_size != 0:
        raise ValueError(
            f"VLLM_PREFIX_CACHE_RETENTION_INTERVAL ({retention_interval}) "
            "must be non-negative and a multiple of scheduler_block_size "
            f"({scheduler_block_size})."
        )


class CheckpointPin(NamedTuple):
    """The window and state tails of one prompt checkpoint, pinned in the step
    whose forward computes them."""

    request: Request
    # The checkpoint boundary, in tokens.
    segment: int
    # Per group, the block id of each pinned page (empty for other groups).
    block_ids: tuple[dict[int, int], ...]
    pins: list[tuple[BlockPool, KVCacheBlock]]
    # Selected pages that had no block to pin.
    missing_pages: int


class KVCacheCoordinator(ABC):
    """
    Coordinate the KV cache of different KV cache groups.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_num_batched_tokens: int,
        use_eagle: bool,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        unified_kv_policy_map: UnifiedKVPolicyMap | None = None,
    ):
        self.kv_cache_config = kv_cache_config
        self.max_model_len = max_model_len
        self.enable_caching = enable_caching
        # References held on blocks by in-flight prefix exports, by block object.
        self._export_pins: Counter[int] = Counter()
        # The scheduling granularity (LCM of all group block sizes), must be a multiple
        # of the hash_block_size and the block size of each group.
        assert scheduler_block_size % hash_block_size == 0 and all(
            scheduler_block_size % g.kv_cache_spec.block_size == 0
            for g in kv_cache_config.kv_cache_groups
        )
        self.scheduler_block_size = scheduler_block_size

        unified_kv_config = get_unified_kv_config()
        self.block_pool = BlockPool(
            num_gpu_blocks=kv_cache_config.num_blocks,
            enable_caching=enable_caching,
            hash_block_size=hash_block_size,
            enable_kv_cache_events=enable_kv_cache_events,
            metrics_collector=metrics_collector,
            prefix_cache_ratio=(
                unified_kv_config.prefix_cache_ratio
                if unified_kv_policy_map is not None
                else 0.0
            ),
            require_free_cache_hits=(
                unified_kv_policy_map is not None
                and enable_caching
                and unified_kv_config.enabled
                and unified_kv_config.role == "producer"
                and unified_kv_config.producer_apc
                and unified_kv_config.conserve_pool
            ),
        )

        # KV cache group indices that get the EAGLE last-block drop.
        self.eagle_group_ids: set[int] = {
            i for i, g in enumerate(kv_cache_config.kv_cache_groups) if g.is_eagle_group
        }
        # Conservatively fall back to flag all groups when no group is flagged.
        if use_eagle and not self.eagle_group_ids:
            self.eagle_group_ids = set(range(len(kv_cache_config.kv_cache_groups)))

        group_policies = tuple(
            policy_for_group(
                unified_kv_policy_map,
                i,
                kv_cache_group.layer_names,
            )
            for i, kv_cache_group in enumerate(self.kv_cache_config.kv_cache_groups)
        )
        for kv_cache_group, group_policy in zip(
            self.kv_cache_config.kv_cache_groups,
            group_policies,
        ):
            if not group_policy.enabled or group_policy.allocator_mode == "shared":
                continue
            physical_layer_names = set(kv_cache_group.layer_names)
            if (
                set(group_policy.layer_names) != physical_layer_names
                or set(group_policy.enabled_layer_names) != physical_layer_names
            ):
                raise ValueError(
                    "Unified KV namespace allocation must align with a complete "
                    "physical KV cache group; mixed enabled and disabled layers "
                    f"are not supported for group {group_policy.group_id}."
                )

        # Bundle-allocated CSA layers share one block id space (and therefore
        # the shared pool) so their overlapping block region cannot alias the
        # main region's bytes. See C4ABundleAllocator. The predicate is
        # ``allocator_mode``, not ``transfer_mode``: both derive from the same
        # spec property, but the producer pins transfer_mode to "full"
        # (policy.py), which would make this set empty there regardless of the
        # switch.
        bundle_alloc = use_c4a_bundle_allocator(unified_kv_config)
        producer_prefill_window_recycling = use_producer_prefill_window_recycling(
            unified_kv_config
        )
        bundled_group_ids = {
            group_policy.group_id
            for group_policy in group_policies
            if bundle_alloc
            and group_policy.enabled
            and group_policy.allocator_mode == "namespace"
        }
        self.bundle_allocator = (
            C4ABundleAllocator(
                self.block_pool,
                external_hits=use_producer_c4a_permutation(unified_kv_config),
            )
            if bundled_group_ids
            else None
        )
        if bundled_group_ids:
            self.block_pool.set_tracked_group_ids(bundled_group_ids)
        if (
            self.bundle_allocator is not None
            and not self.bundle_allocator.external_hits
        ):
            # install_hit_blocks requires every sibling's hit at a position to
            # be the same block; with external hits each layer keeps its own.
            self.block_pool.set_bundle_group_ids(bundled_group_ids)
        manager_block_pools = tuple(
            self.block_pool.get_or_create_namespace(
                group_policy.group_id,
                enable_caching=(
                    enable_caching and group_policy.transfer_mode == "full"
                ),
            )
            if (
                group_policy.enabled
                and group_policy.allocator_mode == "namespace"
                and group_policy.group_id not in bundled_group_ids
            )
            else self.block_pool
            for group_policy in group_policies
        )
        # The region split and the shared id space must be decided together:
        # an overlapping CSA region served by a namespace pool would hand out
        # the same bytes from two free lists. Fail closed rather than corrupt.
        if use_packed_region_split(unified_kv_config):
            for group_policy, pool in zip(
                group_policies, manager_block_pools, strict=True
            ):
                if group_policy.allocator_mode == "namespace" and isinstance(
                    pool, BlockPoolNamespace
                ):
                    raise ValueError(
                        "Unified KV bundle layout puts partial CSA blocks in "
                        "an overlapping region, but group "
                        f"{group_policy.group_id} still uses a namespace pool."
                    )
        self.single_type_managers = tuple(
            get_manager_for_kv_cache_spec(
                kv_cache_spec=kv_cache_group.kv_cache_spec,
                max_num_batched_tokens=max_num_batched_tokens,
                max_model_len=max_model_len,
                unified_kv_policy=group_policies[i],
                block_pool=manager_block_pools[i],
                bundle_allocator=(
                    self.bundle_allocator
                    if group_policies[i].group_id in bundled_group_ids
                    else None
                ),
                producer_prefill_window_recycling=(producer_prefill_window_recycling),
                enable_caching=(
                    enable_caching
                    and (
                        not group_policies[i].enabled
                        or group_policies[i].transfer_mode == "full"
                    )
                ),
                kv_cache_group_id=i,
                dcp_world_size=dcp_world_size,
                pcp_world_size=pcp_world_size,
                scheduler_block_size=self.scheduler_block_size,
            )
            for i, kv_cache_group in enumerate(self.kv_cache_config.kv_cache_groups)
        )
        if unified_kv_config.store_export and unified_kv_config.role == "consumer":
            for manager in self.single_type_managers:
                if isinstance(manager, SlidingWindowManager):
                    manager.export_tail_alignment = self.scheduler_block_size

        # A positive retention interval must be a multiple of the base hit granularity
        # (``scheduler_block_size``) to land on real cache-hit boundaries.
        # 0 = keep only the latest replay boundary; None = dense;
        self.retention_interval = envs.VLLM_PREFIX_CACHE_RETENTION_INTERVAL
        _validate_prefix_cache_retention_interval(
            self.retention_interval, self.scheduler_block_size, kv_cache_config
        )
        if self.retention_interval is None:
            self.retention_interval = default_prefix_cache_retention_interval(
                unified_kv_config, self.scheduler_block_size
            )

        # References held by checkpoint pins (a subset of _export_pins).
        self._checkpoint_pins: Counter[int] = Counter()
        # Checkpoint tails a store-exporting producer pins as it computes them,
        # until the store copy of each finished reading (see
        # pin_checkpoint_tails); 0 disables.
        self.checkpoint_interval = 0
        self._checkpoint_group_ids = tuple(
            group_id
            for group_id, manager in enumerate(self.single_type_managers)
            if isinstance(manager, SlidingWindowManager)
        )
        if (
            enable_caching
            and unified_kv_config.store_checkpoint_step_write
            and unified_kv_config.role == "producer"
            and self._checkpoint_group_ids
        ):
            if STORE_EXPORT_TAIL_INTERVAL % self.scheduler_block_size:
                logger.warning(
                    "UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE disabled: the "
                    "checkpoint interval %d is not a multiple of the "
                    "scheduler block size %d",
                    STORE_EXPORT_TAIL_INTERVAL,
                    self.scheduler_block_size,
                )
            else:
                self.checkpoint_interval = STORE_EXPORT_TAIL_INTERVAL
                # Nothing writes a window or state block once computed (the
                # consumer's writebacks only land on C4A pages), so a block
                # held only by checkpoint pins may serve a local hit.
                # Otherwise a follow-up turn arriving while its prompt's
                # tails are still pinned loads the same prefix from the store
                # into fresh blocks. Other export pins keep blocking hits: a
                # hit on a C4A page lets the hitting request's consumer
                # rewrite it under the export.
                self.block_pool.reader_pins = self._checkpoint_pins
        # Per request, the last checkpoint considered and the pins not yet
        # taken by take_checkpoint_pins.
        self._checkpoint_cursor: dict[str, int] = {}
        self._pending_checkpoint_pins: dict[str, list[CheckpointPin]] = {}
        self._carry_managers = tuple(
            manager
            for manager in self.single_type_managers
            if isinstance(manager, CarryWindowManager)
        )
        for manager in self._carry_managers:
            manager.configure_carry(
                self.retention_interval,
                self.checkpoint_interval,
                max_num_batched_tokens,
            )

        # Packed regions reuse one block's byte range and rely on block
        # ownership to keep them apart, so an aliasing bug shows up as two
        # layers at the same in-block offset holding one block id. Nothing
        # checks that, and the symptom is silently wrong KV rather than a
        # fault, so keep an opt-in probe (UNIFIED_KV_ASSERT_NO_ALIAS=1).
        self._alias_probe_offsets: dict[int, tuple[tuple[str, int], ...]] | None = None
        if _ASSERT_NO_ALIAS:
            offset_by_layer: dict[str, int] = {}
            for tensor in kv_cache_config.kv_cache_tensors:
                if tensor.block_stride <= 0:
                    continue
                for layer_name in tensor.shared_by:
                    offset_by_layer[layer_name] = tensor.offset
            self._alias_probe_offsets = {
                group_id: tuple(
                    (layer_name, offset_by_layer[layer_name])
                    for layer_name in group.layer_names
                    if layer_name in offset_by_layer
                )
                for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            }

    def _assert_no_block_aliasing(self, request_id: str) -> None:
        """Fail closed if one block id is claimed at one offset by two layers.

        Two layers may share an in-block offset (packed regions restart their
        offsets, and one region's slots are shared across groups), and two
        layers may share a block id (a namespace pool numbers independently).
        What must never happen is both at once: that is the same bytes handed
        to two layers, which decodes into plausible-looking garbage.

        The null block is exempt: a sliding-window group pads the positions it
        has dropped with it, so every such group holds it at once by design.
        """
        if self._alias_probe_offsets is None:
            return
        seen: dict[tuple[int, int], str] = {}
        for group_id, manager in enumerate(self.single_type_managers):
            layers = self._alias_probe_offsets.get(group_id, ())
            if not layers:
                continue
            blocks = manager.req_to_blocks.get(request_id)
            if not blocks:
                continue
            for block in blocks:
                if block.is_null:
                    continue
                block_id = block.block_id
                for layer_name, offset in layers:
                    key = (block_id, offset)
                    owner = seen.get(key)
                    if owner is None:
                        seen[key] = layer_name
                    elif owner != layer_name:
                        raise RuntimeError(
                            "Unified KV packed block aliasing for request "
                            f"{request_id!r}: block {block_id} at in-block "
                            f"offset {offset} is claimed by both {owner!r} and "
                            f"{layer_name!r} (group {group_id})."
                        )

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
    ) -> int:
        """
        Get the number of blocks needed to be allocated for the request.

        Args:
            request_id: The request ID.
            num_tokens: The total number of tokens that need a slot (including
                tokens that are already allocated).
            new_computed_blocks: The new computed blocks just hitting the
                prefix caching.
            num_encoder_tokens: The number of encoder tokens for allocating
                blocks for cross-attention.
            total_computed_tokens: Include both local and external tokens.
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.
            apply_admission_cap: If True, apply the recycling-aware
                per-request admission cap (SWA / chunked-local). Set only by
                the full-sequence admission gate; per-step allocation must
                leave it False so the predictor matches `allocate_new_blocks`.

        Returns:
            The number of blocks to allocate.
        """
        return sum(
            self.get_num_blocks_to_allocate_by_pool(
                request_id=request_id,
                num_tokens=num_tokens,
                new_computed_blocks=new_computed_blocks,
                num_encoder_tokens=num_encoder_tokens,
                total_computed_tokens=total_computed_tokens,
                num_tokens_main_model=num_tokens_main_model,
                apply_admission_cap=apply_admission_cap,
            ).values()
        )

    def get_num_blocks_to_allocate_by_pool(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
    ) -> dict[int | None, int]:
        """Return allocation requirements keyed by pool namespace.

        ``None`` identifies the legacy root pool. Each integer key identifies
        one independent partial-residency allocator.
        """
        requirements: dict[int | None, int] = {}
        bundled_demand = 0
        # External hits differ per layer, so the free blocks they pull out of
        # the queue are a union across layers rather than one shared set.
        external_hits = (
            self.bundle_allocator is not None and self.bundle_allocator.external_hits
        )
        evictable_hits: set[int] = set()
        trace = (
            _ALLOC_TRACE
            and request_id not in _alloc_traced_reqs
            and len(_alloc_traced_reqs) < _ALLOC_TRACE_MAX_REQS
        )
        if trace:
            _alloc_traced_reqs.add(request_id)
        for i, manager in enumerate(self.single_type_managers):
            if isinstance(manager, CrossAttentionManager):
                # For cross-attention, we issue a single static allocation
                # of blocks based on the number of encoder input tokens.
                num_blocks = manager.get_num_blocks_to_allocate(
                    request_id,
                    num_encoder_tokens,
                    [],
                    0,
                    num_encoder_tokens,
                    apply_admission_cap=apply_admission_cap,
                )
            else:
                num_blocks = manager.get_num_blocks_to_allocate(
                    request_id,
                    num_tokens,
                    new_computed_blocks[i],
                    total_computed_tokens,
                    num_tokens_main_model,
                    apply_admission_cap=apply_admission_cap,
                )
            namespace_id = (
                manager.block_pool.namespace_id
                if isinstance(manager.block_pool, BlockPoolNamespace)
                else None
            )
            if trace:
                spec = self.kv_cache_config.kv_cache_groups[i].kv_cache_spec
                logger.info(
                    "ukv-alloc: req=%s group=%d mgr=%s spec=%s block_size=%d "
                    "layers=%d ns=%s num_tokens=%d total_computed=%d "
                    "-> blocks=%d",
                    request_id,
                    i,
                    type(manager).__name__,
                    type(spec).__name__,
                    spec.block_size,
                    len(self.kv_cache_config.kv_cache_groups[i].layer_names),
                    namespace_id,
                    num_tokens,
                    total_computed_tokens,
                    num_blocks,
                )
            if getattr(manager, "bundle_allocator", None) is not None:
                # Bundle-allocated layers share their blocks: the k-th block
                # serves every layer at that layer's own offset, so the group
                # of them needs max(demand), not the sum. Summing would
                # overstate the request by the layer count and make the
                # scheduler refuse or preempt requests that in fact fit.
                if external_hits and new_computed_blocks[i]:
                    evictable = {
                        block.block_id
                        for block in new_computed_blocks[i]
                        if block.ref_cnt == 0 and not block.is_null
                    }
                    evictable_hits |= evictable
                    num_blocks -= len(evictable)
                bundled_demand = max(bundled_demand, num_blocks)
                continue
            if num_blocks > 0:
                requirements[namespace_id] = (
                    requirements.get(namespace_id, 0) + num_blocks
                )
        bundled_demand += len(evictable_hits)
        if bundled_demand > 0:
            requirements[None] = requirements.get(None, 0) + bundled_demand
        return requirements

    def is_allocation_temporarily_blocked(
        self,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
    ) -> bool:
        """Return whether any group requires deferral to a later step."""
        return any(
            manager.is_allocation_temporarily_blocked(group_blocks)
            for manager, group_blocks in zip(
                self.single_type_managers,
                new_computed_blocks,
                strict=True,
            )
        )

    def get_num_held_blocks_by_pool(
        self,
        request_id: str,
    ) -> dict[int | None, int]:
        """Return physical blocks already held by a request per allocator."""
        held: dict[int | None, int] = {}
        bundled_held = 0
        for manager in self.single_type_managers:
            num_blocks = sum(
                not block.is_null for block in manager.req_to_blocks.get(request_id, ())
            ) + len(getattr(manager, "req_to_tokbuf_blocks", {}).get(request_id, ()))
            if num_blocks == 0:
                continue
            if getattr(manager, "bundle_allocator", None) is not None:
                # Shared blocks are held once, not once per layer (see
                # get_num_blocks_to_allocate_by_pool).
                bundled_held = max(bundled_held, num_blocks)
                continue
            namespace_id = (
                manager.block_pool.namespace_id
                if isinstance(manager.block_pool, BlockPoolNamespace)
                else None
            )
            held[namespace_id] = held.get(namespace_id, 0) + num_blocks
        if bundled_held > 0:
            held[None] = held.get(None, 0) + bundled_held
        return held

    def can_allocate(
        self,
        requirements: dict[int | None, int],
        *,
        reserved_blocks: int | dict[int | None, int] = 0,
        watermark_blocks: int = 0,
    ) -> bool:
        """Check admission independently for every allocator."""
        for namespace_id, required_blocks in requirements.items():
            pool = (
                self.block_pool
                if namespace_id is None
                else self.block_pool.get_namespace(namespace_id)
            )
            namespace_reserved = (
                reserved_blocks.get(namespace_id, 0)
                if isinstance(reserved_blocks, dict)
                else reserved_blocks
            )
            available_blocks = pool.get_num_free_blocks() - namespace_reserved
            if required_blocks + watermark_blocks > available_blocks:
                return False
        return True

    def get_empty_pool_capacities(
        self,
        requirements: dict[int | None, int],
    ) -> dict[int | None, int]:
        """Return usable capacities with every allocator otherwise empty."""
        return {
            namespace_id: (
                self.block_pool
                if namespace_id is None
                else self.block_pool.get_namespace(namespace_id)
            ).num_gpu_blocks
            - 1
            for namespace_id in requirements
        }

    def can_allocate_from_empty(
        self,
        requirements: dict[int | None, int],
    ) -> bool:
        """Check whether requirements can ever fit without transient pressure."""
        capacities = self.get_empty_pool_capacities(requirements)
        return all(
            required_blocks <= capacities[namespace_id]
            for namespace_id, required_blocks in requirements.items()
        )

    def allocate_new_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        """
        Add the new computed blocks to the request. Optionally allocate new
            blocks for external computed tokens (if any).

        Args:
            request_id: The request ID.
            new_computed_blocks: The new computed blocks just hitting the
                prefix cache.
            num_local_computed_tokens: The number of local computed tokens.
            num_external_computed_tokens: The number of external computed tokens.
        """
        # A running request is already tracked in num_cached_block and won't
        # have new prefix-cache hits, so this is a no-op for it.
        if any(
            request_id in manager.num_cached_block
            for manager in self.single_type_managers
        ):
            assert all(len(blocks) == 0 for blocks in new_computed_blocks)
            return

        # Two-phase allocation (issue #33775): first touch every group's local
        # cache-hit blocks, then allocate external blocks for every group. This
        # ensures an earlier group's external `get_new_blocks` cannot evict a
        # later group's not-yet-touched cache-hit blocks.
        for i, manager in enumerate(self.single_type_managers):
            manager.add_local_computed_blocks(
                request_id,
                new_computed_blocks[i],
                num_local_computed_tokens,
                num_external_computed_tokens,
            )
        if num_external_computed_tokens > 0:
            for manager in self.single_type_managers:
                manager.allocate_external_computed_blocks(
                    request_id,
                    num_local_computed_tokens,
                    num_external_computed_tokens,
                )

    def allocate_new_blocks(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
        num_encoder_tokens: int = 0,
    ) -> tuple[list[KVCacheBlock], ...]:
        """
        Allocate new blocks for the request to give it at least `num_tokens`
        token slots.

        Args:
            request_id: The request ID.
            num_tokens: The total number of tokens that need a slot (including
                tokens that are already allocated).
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.
            num_encoder_tokens: The number of encoder tokens for allocating
                blocks for cross-attention.

        Returns:
            The new allocated blocks.
        """
        new_blocks_per_group: list[list[KVCacheBlock]] = [
            [] for _ in range(len(self.single_type_managers))
        ]
        bulk_done: set[int] = set()
        ba = self.bundle_allocator
        if ba is not None:
            b_ids = self.block_pool.bundle_group_ids
            if len(b_ids) > 1:
                m0 = self.single_type_managers[b_ids[0]]
                if (
                    type(m0) is FullAttentionManager
                    and m0.bundle_allocator is ba
                    and m0.block_pool is self.block_pool
                ):
                    bsize = m0.block_size
                    req_blks0 = m0.req_to_blocks[request_id]
                    prev_len = len(req_blks0)
                    num_new = cdiv(num_tokens, bsize) - prev_len
                    if num_new >= 32 and not m0._local_recycled_blocks.get(request_id):
                        can_bulk = True
                        ns_ids: list[int] = [m0.namespace_id]
                        for gid in b_ids[1:]:
                            mg = self.single_type_managers[gid]
                            if (
                                type(mg) is not FullAttentionManager
                                or mg.bundle_allocator is not ba
                                or mg.block_pool is not self.block_pool
                                or mg.block_size != bsize
                                or len(mg.req_to_blocks[request_id]) != prev_len
                                or mg._local_recycled_blocks.get(request_id)
                            ):
                                can_bulk = False
                                break
                            ns_ids.append(mg.namespace_id)
                        if can_bulk:
                            acquired = ba.acquire_bundle(request_id, ns_ids, num_new)
                            if acquired is not None:
                                spec_cls = type(m0.kv_cache_spec)
                                track_ids = spec_cls.__name__ in (
                                    "FullAttentionSpec",
                                    "TQFullAttentionSpec",
                                    "MLAAttentionSpec",
                                    "HiddenStateCacheSpec",
                                )
                                new_ids = (
                                    [b.block_id for b in acquired]
                                    if track_ids
                                    else None
                                )
                                for gid in b_ids:
                                    mg = self.single_type_managers[gid]
                                    mg.req_to_blocks[request_id].extend(acquired)
                                    if new_ids is not None:
                                        mg.new_block_ids.extend(new_ids)
                                    new_blocks_per_group[gid] = acquired
                                bulk_done = set(b_ids)
        for gid, manager in enumerate(self.single_type_managers):
            if gid in bulk_done:
                continue
            new_blocks = manager.allocate_new_blocks(
                request_id,
                num_encoder_tokens
                if isinstance(manager, CrossAttentionManager)
                else num_tokens,
                num_tokens_main_model,
            )
            new_blocks_per_group[gid] = new_blocks
        self._assert_no_block_aliasing(request_id)
        return tuple(new_blocks_per_group)

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """
        Cache the blocks for the request.

        Args:
            request: The request.
            num_computed_tokens: The total number of tokens
                that need to be cached
                (including tokens that are already cached).
        """
        for manager in self.single_type_managers:
            manager.cache_blocks(
                request,
                num_computed_tokens,
                retention_interval=self.retention_interval,
            )

    def free(self, request_id: str) -> None:
        """
        Free the blocks for the request.

        Args:
            request_id: The request ID.
        """
        self._drop_checkpoint_pins(request_id)
        bulk_done: set[int] = set()
        ba = self.bundle_allocator
        if ba is not None:
            b_ids = self.block_pool.bundle_group_ids
            if len(b_ids) > 1:
                m0 = self.single_type_managers[b_ids[0]]
                if (
                    type(m0) is FullAttentionManager
                    and m0.bundle_allocator is ba
                    and m0.block_pool is self.block_pool
                ):
                    blks0 = m0.req_to_blocks.get(request_id)
                    if (
                        blks0
                        and len(blks0) >= 32
                        and not m0._local_recycled_blocks.get(request_id)
                    ):
                        can_struct = True
                        all_identical = True
                        ns_ids: list[int] = [m0.namespace_id]
                        for gid in b_ids[1:]:
                            mg = self.single_type_managers[gid]
                            blksg = mg.req_to_blocks.get(request_id)
                            if (
                                type(mg) is not FullAttentionManager
                                or mg.bundle_allocator is not ba
                                or mg.block_pool is not self.block_pool
                                or mg._local_recycled_blocks.get(request_id)
                                or blksg is None
                                or len(blksg) != len(blks0)
                            ):
                                can_struct = False
                                break
                            if all_identical and (
                                blksg[0] is not blks0[0]
                                or blksg[-1] is not blks0[-1]
                                or blksg != blks0
                            ):
                                all_identical = False
                            ns_ids.append(mg.namespace_id)
                        if can_struct:
                            if all_identical and ba.free_bundle(request_id, ns_ids):
                                for gid in b_ids:
                                    mg = self.single_type_managers[gid]
                                    mg.req_to_blocks.pop(request_id, None)
                                    mg._local_recycled_blocks.pop(request_id, None)
                                    mg.num_cached_block.pop(request_id, None)
                                self.block_pool.free_blocks_multi(
                                    reversed(blks0), len(b_ids)
                                )
                                bulk_done = set(b_ids)
                            elif not all_identical:
                                rem = ba.free_bundle_remaining(
                                    request_id, ns_ids, len(blks0)
                                )
                                if rem is not None:
                                    blocks_rev, decs_rev = rem
                                    for gid in b_ids:
                                        mg = self.single_type_managers[gid]
                                        mg.req_to_blocks.pop(request_id, None)
                                        mg._local_recycled_blocks.pop(
                                            request_id, None
                                        )
                                        mg.num_cached_block.pop(request_id, None)
                                    self.block_pool.free_blocks_weighted(
                                        blocks_rev, decs_rev
                                    )
                                    bulk_done = set(b_ids)
        for gid, manager in enumerate(self.single_type_managers):
            if gid in bulk_done:
                continue
            manager.free(request_id)

    def note_num_prompt_tokens(self, request: Request) -> None:
        """Let window-carry groups place the request's replay-boundary tails."""
        for manager in self._carry_managers:
            manager.note_num_prompt_tokens(
                request.request_id, request.num_prompt_tokens
            )

    def pin_checkpoint_tails(
        self, request: Request, num_computed_tokens: int, num_cached_tokens: int
    ) -> None:
        """Pin the window tails of the prompt checkpoints this step computes.

        A checkpoint every ``checkpoint_interval`` tokens keeps the window and
        state groups' tail below it so a prompt sharing only that prefix can
        hit. Nothing rewrites a tail once computed, but the window frees its
        blocks a chunk later, and any allocation may then take them; the pin
        keeps them until a store copy finished reading. Only checkpoints in
        ``(num_computed_tokens, num_cached_tokens]``, the tokens this step's
        forward writes, are pinned: tokens a connector loads are not
        necessarily in every tail block.
        """
        interval = self.checkpoint_interval
        if not interval:
            return
        request_id = request.request_id
        done = self._checkpoint_cursor.get(request_id)
        if done is None:
            done = num_computed_tokens // interval * interval
        lookahead = max(
            self.single_type_managers[group_id].block_size
            if self.single_type_managers[group_id].use_eagle
            else 0
            for group_id in self._checkpoint_group_ids
        )
        last = (
            min(num_cached_tokens - lookahead, request.num_prompt_tokens)
            // interval
            * interval
        )
        self._checkpoint_cursor[request_id] = max(done, last)
        if last <= done:
            return
        pending = self._pending_checkpoint_pins.setdefault(request_id, [])
        for segment in range(done + interval, last + 1, interval):
            pending.append(self._pin_checkpoint(request, segment))

    def _pin_checkpoint(self, request: Request, segment: int) -> CheckpointPin:
        interval = self.checkpoint_interval
        chosen: dict[int, tuple[BlockPool, KVCacheBlock]] = {}
        block_ids: list[dict[int, int]] = []
        missing = 0
        for group_id, manager in enumerate(self.single_type_managers):
            ids: dict[int, int] = {}
            block_ids.append(ids)
            if group_id not in self._checkpoint_group_ids:
                continue
            block_size = manager.block_size
            end = segment // block_size + (1 if manager.use_eagle else 0)
            start = max(0, end - interval // block_size)
            mask = manager.reachable_block_mask(
                start_block=start,
                end_block=end,
                alignment_tokens=self.scheduler_block_size,
                kv_cache_spec=manager.kv_cache_spec,
                use_eagle=manager.use_eagle,
                retention_interval=interval,
            )
            row = manager.req_to_blocks.get(request.request_id, ())
            for page in range(start, end):
                if mask is not None and not mask[page - start]:
                    continue
                block = row[page] if page < len(row) else None
                if block is None or block.is_null:
                    missing += 1
                    continue
                ids[page] = block.block_id
                chosen.setdefault(id(block), (manager.block_pool, block))
        pins = list(chosen.values())
        for pool, block in pins:
            pool.touch([block])
            self._export_pins[id(block)] += 1
            self._checkpoint_pins[id(block)] += 1
        return CheckpointPin(request, segment, tuple(block_ids), pins, missing)

    def take_checkpoint_pins(self) -> list[CheckpointPin]:
        """Hand over every checkpoint pin taken since the last call.

        The caller owns them and must eventually pass their ``pins`` to
        :meth:`release_checkpoint_blocks`.
        """
        if not self._pending_checkpoint_pins:
            return []
        pins = [
            pin for pending in self._pending_checkpoint_pins.values() for pin in pending
        ]
        self._pending_checkpoint_pins.clear()
        return pins

    def probe_cache_hit(
        self, request: Request, num_local_hit: int
    ) -> tuple[int, Counter[str]] | None:
        """Diagnostics (UNIFIED_KV_HIT_PROBE): how far a local hit would
        reach if held blocks could serve it, and who holds those in between.

        Returns:
            None without ``require_free_cache_hits``; else the reach, and
            per holder ("request", "export", "checkpoint") the held blocks
            between ``num_local_hit`` and it.
        """
        pools = [self.block_pool, *self.block_pool.namespace_pools.values()]
        saved = [pool.require_free_cache_hits for pool in pools]
        if not any(saved):
            return None
        for pool in pools:
            pool.require_free_cache_hits = False
        try:
            blocks, reach = self.find_longest_cache_hit(
                request.block_hashes, request.num_tokens - 1
            )
        finally:
            for pool, value in zip(pools, saved, strict=True):
                pool.require_free_cache_hits = value
        holders: Counter[str] = Counter()
        for manager, row in zip(self.single_type_managers, blocks, strict=True):
            first = num_local_hit // manager.block_size
            for block in row[first : reach // manager.block_size]:
                if block.is_null or block.ref_cnt == 0:
                    continue
                checkpoint = self._checkpoint_pins[id(block)]
                export = self._export_pins[id(block)] - checkpoint
                if block.ref_cnt > checkpoint + export:
                    holders["request"] += 1
                elif export:
                    holders["export"] += 1
                else:
                    holders["checkpoint"] += 1
        return reach, holders

    def _drop_checkpoint_pins(self, request_id: str) -> None:
        # A request freed before its pins were taken (preempted in the step
        # that scheduled it) never computes them.
        self._checkpoint_cursor.pop(request_id, None)
        for pin in self._pending_checkpoint_pins.pop(request_id, ()):
            self.release_checkpoint_blocks(pin.pins)

    def release_checkpoint_blocks(
        self, pins: Iterable[tuple[BlockPool, KVCacheBlock]]
    ) -> None:
        """Drop the references :meth:`pin_checkpoint_tails` took."""
        pins = list(pins)
        for _, block in pins:
            remaining = self._checkpoint_pins[id(block)] - 1
            if remaining:
                self._checkpoint_pins[id(block)] = remaining
            else:
                del self._checkpoint_pins[id(block)]
        self.release_export_blocks(pins)

    def release_unified_kv_pages(
        self,
        request_id: str,
        logical_page_ids_by_group: dict[int, Sequence[int]],
    ) -> dict[int, list[KVCacheBlock]]:
        """Scatter-release selected pages from the requested KV groups."""
        normalized: dict[int, tuple[int, ...]] = {}
        for group_id, page_ids in logical_page_ids_by_group.items():
            if group_id < 0 or group_id >= len(self.single_type_managers):
                raise IndexError(f"unknown KV cache group {group_id}")
            normalized[group_id] = tuple(page_ids)

        # Validate every group before mutating any one manager. Validation
        # filters out pages that are already free (null entries), so the
        # release below uses the filtered list.
        for group_id, page_ids in normalized.items():
            if not page_ids:
                continue
            manager = self.single_type_managers[group_id]
            validate = getattr(manager, "validate_logical_page_release", None)
            if validate is None:
                raise TypeError(
                    f"KV cache group {group_id} does not support logical page release"
                )
            normalized[group_id] = validate(request_id, page_ids)

        released: dict[int, list[KVCacheBlock]] = {}
        for group_id, page_ids in normalized.items():
            if not page_ids:
                continue
            manager = self.single_type_managers[group_id]
            released[group_id] = manager.release_logical_pages(request_id, page_ids)
        return released

    def release_producer_prefill_recycled_blocks(
        self, request_id: str
    ) -> dict[int, list[KVCacheBlock]]:
        """Release every request-private prefill recycle queue after handoff."""
        released: dict[int, list[KVCacheBlock]] = {}
        for group_id, manager in enumerate(self.single_type_managers):
            blocks = manager.release_recycled_blocks(request_id)
            if blocks:
                released[group_id] = blocks
        return released

    def _bundled_managers(self) -> list[SingleTypeKVCacheManager]:
        return [
            manager
            for manager in self.single_type_managers
            if manager.bundle_allocator is not None
        ]

    def _private_bundle(
        self, request_id: str, first_page: int, end_page: int
    ) -> list[KVCacheBlock] | None:
        """Return the bundle blocks of ``[first_page, end_page)`` if private.

        Private means every bundled group maps each position to the same block
        and nothing but those groups references it.
        """
        managers = self._bundled_managers()
        if not managers or any(
            len(manager.req_to_blocks.get(request_id, ())) < end_page
            for manager in managers
        ):
            return None
        rows = [manager.req_to_blocks[request_id] for manager in managers]
        reference = rows[0][first_page:end_page]
        for row in rows[1:]:
            if any(map(operator.is_not, row[first_page:end_page], reference)):
                return None
        pending = self.block_pool.pending_free_refs
        if any(
            block.is_null or block.ref_cnt - pending.get(id(block), 0) != len(managers)
            for block in reference
        ):
            return None
        return reference

    def get_unified_kv_c4a_layout(
        self, request_id: str, num_prompt_tokens: int
    ) -> tuple[int, int, tuple[int, ...]] | None:
        """Return ``(h, n, block_ids)`` of a request's private C4A bundle.

        ``h`` is the external cache-hit prefix and ``n`` the prompt page count;
        ``block_ids`` covers ``[h, n)``. None when the bundle is not private
        or not uniform, in which case it must not be regrouped.
        """
        managers = self._bundled_managers()
        if self.bundle_allocator is None or not managers:
            return None
        block_sizes = {manager.block_size for manager in managers}
        if len(block_sizes) != 1:
            return None
        num_pages = cdiv(num_prompt_tokens, block_sizes.pop())
        first_page = self.bundle_allocator.hit_prefix(request_id)
        if first_page >= num_pages:
            return None
        blocks = self._private_bundle(request_id, first_page, num_pages)
        if blocks is None:
            return None
        return first_page, num_pages, tuple(block.block_id for block in blocks)

    def permute_unified_kv_pages(
        self,
        request: Request,
        plan: "C4APermutationPlan",
        *,
        key_mode: str = "swap",
        defer_keys: bool = False,
    ) -> Callable[[], None] | None:
        """Apply a producer C4A permutation to the block tables and hash keys.

        The worker already moved the bytes, so after this every group's row
        (and every prefix-cache key when ``key_mode == "swap"``) again names
        the block holding its page. When ``defer_keys`` is True, returns the
        prefix-cache key maintenance callable instead of running it inline.
        """
        request_id = request.request_id
        h, n = plan.first_private_page, plan.num_pages
        group_by_layer = {
            layer_name: group_id
            for group_id, group in enumerate(self.kv_cache_config.kv_cache_groups)
            for layer_name in group.layer_names
        }
        managers = self._bundled_managers()
        targets = [
            self.single_type_managers[group_by_layer[layer_name]]
            for layer_name in plan.swap_a
        ]
        if {id(manager) for manager in targets} != {id(m) for m in managers}:
            raise ValueError("C4A permutation must cover exactly the bundled groups")
        private_blocks = self._private_bundle(request_id, h, n)
        if private_blocks is None:
            raise ValueError(
                f"C4A bundle of request {request_id!r} is not private over [{h}, {n})"
            )
        evict_keys = key_mode == "evict"
        key_swaps: list[
            tuple[
                BlockHashWithGroupId | None,
                KVCacheBlock,
                BlockHashWithGroupId | None,
                KVCacheBlock,
            ]
        ] = []
        row_swaps: list[tuple[list[KVCacheBlock], list[int], list[int]]] = []
        # Groups of one block size share their page hashes.
        hashes_by_size: dict[int, list[BlockHash]] = {}
        for layer_name, manager in zip(plan.swap_a, targets):
            row = manager.req_to_blocks[request_id]
            swap_a = plan.swap_a[layer_name].tolist()
            swap_b = plan.swap_b[layer_name].tolist()
            row_swaps.append((row, swap_a, swap_b))
            if evict_keys:
                continue
            num_cached = manager.num_cached_block.get(request_id, 0)
            if not manager.enable_caching or not num_cached:
                continue
            block_hashes = hashes_by_size.get(manager.block_size)
            if block_hashes is None:
                block_hashes = hashes_by_size[manager.block_size] = (
                    request.block_hashes
                    if manager.block_size == self.block_pool.hash_block_size
                    else BlockHashListWithBlockSize(
                        request.block_hashes,
                        self.block_pool.hash_block_size,
                        manager.block_size,
                    )[:]
                )
            # A key is its page hash followed by the group id.
            suffix = make_block_hash_with_group_id(
                BlockHash(b""), manager.kv_cache_group_id
            )
            # A page's key moves with its bytes; the partial tail has none.
            key_swaps.extend(
                (
                    block_hashes[a] + suffix if a < num_cached else None,
                    row[a],
                    block_hashes[b] + suffix if b < num_cached else None,
                    row[b],
                )
                for a, b in zip(swap_a, swap_b)
            )
        for row, swap_a, swap_b in row_swaps:
            for a, b in zip(swap_a, swap_b):
                row[a], row[b] = row[b], row[a]

        key_work: Callable[[], None] | None = None
        if evict_keys:
            if any(manager.enable_caching for manager in targets):
                private_block_ids = {
                    block.block_id for block in private_blocks if not block.is_null
                }
                if private_block_ids:
                    pool = self.block_pool

                    def _deferred_evict() -> None:
                        if request_id in targets[0].req_to_blocks:
                            pool.evict_blocks(private_block_ids)

                    key_work = _deferred_evict
        elif key_swaps:
            pool = self.block_pool
            snap_epoch = pool.eviction_epoch
            private_block_ids = {
                block.block_id for block in private_blocks if not block.is_null
            }

            def _deferred_swap() -> None:
                if (
                    pool.eviction_epoch != snap_epoch
                    or request_id not in targets[0].req_to_blocks
                ):
                    if private_block_ids and request_id in targets[0].req_to_blocks:
                        pool.evict_blocks(private_block_ids)
                    return
                pool.swap_block_keys(key_swaps)

            key_work = _deferred_swap

        if key_work is not None and not defer_keys:
            key_work()
            key_work = None
        self._assert_no_block_aliasing(request_id)
        return key_work

    def evict_unified_kv_c4a_keys(
        self, request_id: str, first_page: int, end_page: int
    ) -> int:
        """Drop every prefix-cache key on a request's C4A bundle positions.

        Used when the workers may have regrouped the bytes but the scheduler
        never applied the matching plan. Returns the number of blocks touched.
        """
        block_ids = {
            block.block_id
            for manager in self._bundled_managers()
            for block in manager.req_to_blocks.get(request_id, ())[first_page:end_page]
            if not block.is_null
        }
        if block_ids:
            self.block_pool.evict_blocks(block_ids)
        return len(block_ids)

    def evict_block_keys(self, slots: Iterable[tuple[int, int]]) -> int:
        """Evict the key of each overwritten ``(group_id, block_id)`` slot.

        Returns the number of slots that had a live key evicted.

        Raises:
            IndexError: On a slot outside every pool, after evicting the slots
                before it.
        """
        pools = [manager.block_pool for manager in self.single_type_managers]
        num_groups = len(pools)
        num_blocks = [len(pool.blocks) for pool in pools]
        use_index = True
        if _KEY_INDEX_CHECK:
            slots = list(slots)
            use_index = _check_key_index(pools, slots)
        # A slot whose group has no key on its block evicts nothing.
        indexes = [pool.key_groups_by_block for pool in pools]
        # A key ends with its group id as 4 big-endian bytes.
        suffixes = [group_id.to_bytes(4, "big") for group_id in range(num_groups)]
        # Bundle groups share one pool, so their slots on a block are evicted
        # in one pass over its keys.
        groups_by_pool: dict[int, tuple[BlockPool, dict[int, set[bytes]]]] = {}
        for pool in pools:
            groups_by_pool.setdefault(id(pool), (pool, {}))
        groups_by_block = [groups_by_pool[id(pool)][1] for pool in pools]
        error: IndexError | None = None
        for group_id, block_id in slots:
            if not 0 <= group_id < num_groups:
                error = IndexError(f"unknown KV cache group {group_id}")
                break
            if not 0 <= block_id < num_blocks[group_id]:
                error = IndexError(
                    f"block {block_id} is outside KV cache group {group_id}'s pool"
                )
                break
            suffix = suffixes[group_id]
            if use_index:
                key_groups = indexes[group_id].get(block_id)
                if key_groups is None or suffix not in key_groups:
                    pool_g = pools[group_id]
                    if not (
                        block_id in pool_g._compact_bundle_blocks
                        and suffix in pool_g._bundle_group_suffixes
                    ):
                        continue
            block_groups = groups_by_block[group_id]
            block_suffixes = block_groups.get(block_id)
            if block_suffixes is None:
                block_groups[block_id] = {suffix}
            else:
                block_suffixes.add(suffix)
        evicted = 0
        scan = not use_index
        for pool, block_groups in groups_by_pool.values():
            evict = pool.evict_block_suffix_keys
            for block_id, block_suffixes in block_groups.items():
                evicted += evict(block_id, block_suffixes, scan)
        if error is not None:
            raise error
        return evicted

    def restore_block_keys(self, request: Request, group_ids: Sequence[int]) -> int:
        """Re-register missing keys of a request's held full prompt blocks.

        The caller guarantees every such block again holds its page's bytes;
        keys still present are left alone.

        Returns the number of keys registered.
        """
        restored = 0
        for group_id in group_ids:
            manager = self.single_type_managers[group_id]
            pool = manager.block_pool
            blocks = manager.req_to_blocks.get(request.request_id, [])
            num_full = min(len(blocks), request.num_prompt_tokens // manager.block_size)
            if num_full == 0:
                continue
            hashes = (
                request.block_hashes
                if manager.block_size == pool.hash_block_size
                else BlockHashListWithBlockSize(
                    request.block_hashes, pool.hash_block_size, manager.block_size
                )
            )
            # A key is its page hash followed by the group id.
            suffix = make_block_hash_with_group_id(BlockHash(b""), group_id)
            contain = pool.cached_block_hash_to_block.contain
            compact_map = pool._compact_bundle_blocks
            in_compact_bundle = suffix in pool._bundle_group_suffixes
            mask = [
                not block.is_null
                and block.block_id > 0
                and not (
                    contain(BlockHashWithGroupId(page_hash + suffix), block.block_id)
                    or (in_compact_bundle and compact_map.get(block.block_id) == page_hash)
                )
                for block, page_hash in zip(
                    blocks[:num_full], hashes[:num_full], strict=True
                )
            ]
            if any(mask):
                pool.cache_full_blocks(
                    request,
                    blocks,
                    0,
                    num_full,
                    manager.block_size,
                    group_id,
                    block_mask=mask,
                )
                restored += sum(mask)
        return restored

    def pin_export_blocks(
        self,
        request: Request,
        num_tokens: int,
        page_masks: Sequence[Sequence[bool] | None],
        allow_missing: bool = False,
        co_owner: Request | None = None,
        trust_own_table: bool = False,
    ) -> tuple[tuple[list[int], ...], list[tuple[BlockPool, KVCacheBlock]], int]:
        """Pin the blocks holding a finished request's prefix for an export.

        ``page_masks[g][i]`` selects page ``i`` of group ``g`` below
        ``num_tokens`` (``None`` selects every page). A page resolves to the
        request's own block when it carries the page's key; otherwise (e.g. a
        warm page released to the consumer) to any block keyed for the page
        whose bytes nothing can change: referenced only by this request (a
        bundle block whose sibling layers it still holds), by ``co_owner``
        (the finished request whose prompt a synthetic request shares) and by
        other exports. Each physical block is pinned once.

        Returns:
            Per group the block id of every page (0 where unselected, or
            unresolved with ``allow_missing``), the pins to pass to
            :meth:`release_export_blocks`, and how many selected pages
            resolved to a block outside the request's table.

        Raises:
            ValueError: If a selected page has no such block and not
                ``allow_missing``; nothing is pinned.
        """
        rows = [
            manager.req_to_blocks.get(request.request_id, [])
            for manager in self.single_type_managers
        ]
        if not any(rows):
            raise ValueError("request_released")
        own: Counter[int] = Counter()
        # Fast-path identical bundle rows (e.g. 61-63 MLA layers sharing the
        # same physical block table) so we count blocks once instead of 63x.
        unique_rows: list[list[Any]] = []
        for row in rows:
            if not row:
                continue
            matched = False
            for entry in unique_rows:
                prev = entry[0]
                if (
                    len(row) == len(prev)
                    and row[0] is prev[0]
                    and row[-1] is prev[-1]
                    and row == prev
                ):
                    entry[1] += 1
                    matched = True
                    break
            if not matched:
                unique_rows.append([row, 1])
        for row, mult in unique_rows:
            if mult == 1:
                for block in row:
                    if not block.is_null:
                        own[id(block)] += 1
            else:
                for block in row:
                    if not block.is_null:
                        own[id(block)] += mult
        if co_owner is not None:
            own.update(
                id(block)
                for manager in self.single_type_managers
                for block in manager.req_to_blocks.get(co_owner.request_id, ())
                if not block.is_null
            )
        export_pins = self._export_pins
        pending = self.block_pool.pending_free_refs
        # Nothing below changes a reference count, so stability is per block.
        stability: dict[int, bool] = {}

        def stable(block: KVCacheBlock) -> bool:
            block_key = id(block)
            known = stability.get(block_key)
            if known is None:
                known = stability[block_key] = not block.is_null and (
                    block.ref_cnt
                    == own.get(block_key, 0)
                    + export_pins.get(block_key, 0)
                    + pending.get(block_key, 0)
                )
            return known

        chosen: dict[int, tuple[BlockPool, KVCacheBlock]] = {}
        block_ids: list[list[int]] = []
        relocated = 0
        # Groups of one block size share their page hashes.
        hashes_by_size: dict[tuple[int, int], list[BlockHash]] = {}
        bundle_set = getattr(self.block_pool, "_bundle_group_set", frozenset())
        bundle_complete = getattr(self.block_pool, "_bundle_complete", {})
        prev_bundle: tuple[int, list[KVCacheBlock], Sequence[bool] | None, list[int]] | None = None
        for group_id, (manager, row, mask) in enumerate(
            zip(self.single_type_managers, rows, page_masks, strict=True)
        ):
            pool = manager.block_pool
            num_pages = num_tokens // manager.block_size
            in_bundle = bool(bundle_set) and pool is self.block_pool and group_id in bundle_set
            if (
                in_bundle
                and prev_bundle is not None
                and manager.block_size == prev_bundle[0]
                and len(row) == len(prev_bundle[1])
                and (
                    not row
                    or (
                        row[0] is prev_bundle[1][0]
                        and row[-1] is prev_bundle[1][-1]
                        and row == prev_bundle[1]
                    )
                )
                and (mask is prev_bundle[2] or mask == prev_bundle[2])
            ):
                block_ids.append(prev_bundle[3].copy())
                continue
            size_key = (manager.block_size, pool.hash_block_size)
            hashes = hashes_by_size.get(size_key)
            if hashes is None:
                hashes = hashes_by_size[size_key] = (
                    request.block_hashes
                    if manager.block_size == pool.hash_block_size
                    else BlockHashListWithBlockSize(
                        request.block_hashes, pool.hash_block_size, manager.block_size
                    )[:]
                )
            if len(hashes) < num_pages and not allow_missing:
                raise ValueError("incomplete_hash_chain")
            ids = [0] * num_pages
            num_selectable = min(num_pages, len(hashes))
            pages: Iterable[int] = range(num_selectable)
            if mask is not None:
                pages = compress(range(min(num_selectable, len(mask))), mask)
            # A key is its page hash followed by the group id.
            suffix = make_block_hash_with_group_id(BlockHash(b""), group_id)
            cache = pool.cached_block_hash_to_block
            compact_map = pool._compact_bundle_blocks
            num_row = len(row)
            all_bundle_ok = in_bundle
            for page in pages:
                bh = hashes[page]
                key = BlockHashWithGroupId(bh + suffix)
                block = row[page] if page < num_row else None
                if not (
                    block is not None
                    and stable(block)
                    and (
                        trust_own_table
                        or cache.contain(key, block.block_id)
                        or (in_bundle and compact_map.get(block.block_id) == bh)
                    )
                ):
                    all_bundle_ok = False
                    block = next(
                        (
                            candidate
                            for candidate in cache.get_all_blocks(key)
                            if stable(candidate)
                        ),
                        None,
                    )
                    if block is None:
                        if allow_missing:
                            continue
                        raise ValueError(f"unpinnable_page:group={group_id}")
                    relocated += 1
                elif all_bundle_ok and not trust_own_table:
                    cur = bundle_complete.get(block.block_id)
                    if cur != bh and not (isinstance(cur, set) and bh in cur):
                        all_bundle_ok = False
                ids[page] = block.block_id
                if id(block) not in chosen:
                    chosen[id(block)] = (pool, block)
            if mask is not None and len(mask) < num_selectable:
                raise IndexError(f"page mask of group {group_id} is too short")
            block_ids.append(ids)
            if all_bundle_ok:
                prev_bundle = (manager.block_size, row, mask, ids)
        pins = list(chosen.values())
        if pins:
            by_pool: dict[int, tuple[BlockPool, list[KVCacheBlock]]] = {}
            for pool, block in pins:
                self._export_pins[id(block)] += 1
                entry = by_pool.get(id(pool))
                if entry is None:
                    by_pool[id(pool)] = (pool, [block])
                else:
                    entry[1].append(block)
            for pool, pool_blocks in by_pool.values():
                pool.touch(pool_blocks)
        return tuple(block_ids), pins, relocated

    def release_export_blocks(
        self, pins: Iterable[tuple[BlockPool, KVCacheBlock]]
    ) -> None:
        """Drop the references :meth:`pin_export_blocks` took."""
        for pool, block in pins:
            remaining = self._export_pins[id(block)] - 1
            if remaining:
                self._export_pins[id(block)] = remaining
            else:
                del self._export_pins[id(block)]
            pool.free_blocks([block])

    def uncache_duplicate_blocks(self, request_id: str) -> int:
        """Uncache the request's blocks whose every key another block holds.

        A copy of a prefix that is cached elsewhere would otherwise take a
        second share of the evictable cache once freed.

        Returns:
            How many blocks were uncached.
        """
        seen: set[int] = set()
        uncached = 0
        for manager in self.single_type_managers:
            for block in manager.req_to_blocks.get(request_id, ()):
                if block.is_null or id(block) in seen:
                    continue
                seen.add(id(block))
                uncached += manager.block_pool.uncache_if_duplicate(block)
        return uncached

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        """
        Pop the request's bookkeeping from all single-type managers and
        return its blocks without returning them to the block pool. The
        caller must eventually pass the returned blocks to
        `block_pool.free_blocks`, freeing them in reverse order (so that
        tail blocks are evicted first).

        Args:
            request_id: The request ID.

        Returns:
            The request's blocks in allocation order.
        """
        self._drop_checkpoint_pins(request_id)
        blocks: list[KVCacheBlock] = []
        for manager in self.single_type_managers:
            blocks.extend(manager.pop_blocks_for_free(request_id))
        return blocks

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        """
        Get the number of common prefix blocks for all requests with allocated
        KV cache for each kv cache group.

        Args:
            running_request_id: The request ID of any running request, used to
                identify the common prefix blocks.

        Returns:
            list[int]: The number of common prefix blocks for each kv cache group.
        """
        return [
            manager.get_num_common_prefix_blocks(running_request_id)
            for manager in self.single_type_managers
        ]

    def remove_skipped_blocks(
        self,
        request_id: str,
        total_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        """
        Remove the blocks that are no longer needed from `blocks` and replace
        the removed blocks with null_block.

        Args:
            request_id: The request ID.
            total_computed_tokens: The total number of computed tokens, including
                local computed tokens and external computed tokens.
            num_prompt_tokens: Optional prompt length. R-SWA managers use this to
                free gap blocks between the prefill tail and decode window; other
                manager types ignore it.
        """
        for manager in self.single_type_managers:
            manager.remove_skipped_blocks(
                request_id, total_computed_tokens, num_prompt_tokens
            )

    def get_blocks(self, request_id: str) -> tuple[list[KVCacheBlock], ...]:
        """
        Get the blocks for the request.
        """
        return tuple(
            manager.req_to_blocks.get(request_id) or []
            for manager in self.single_type_managers
        )

    @abstractmethod
    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        pass

    def find_longest_cache_hit_length(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> int:
        """Return only the longest L1 prefix-cache hit length in tokens."""
        _, hit_len = self.find_longest_cache_hit(block_hashes, max_cache_hit_length)
        return hit_len

    def new_step_starts(self) -> None:
        """Called when a new step is started."""
        for manager in self.single_type_managers:
            manager.new_step_starts()


class KVCacheCoordinatorNoPrefixCache(KVCacheCoordinator):
    """
    KV cache coordinator to use if prefix caching is disabled or unsupported.
    In contrast to UnitaryKVCacheCoordinator and HybridKVCacheCoordinator,
    supports arbitrary numbers of KV cache groups (including 0 groups).
    Does not implement any features related to prefix caching.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_num_batched_tokens: int,
        use_eagle: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        unified_kv_policy_map: UnifiedKVPolicyMap | None = None,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_num_batched_tokens,
            use_eagle,
            False,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            unified_kv_policy_map=unified_kv_policy_map,
        )
        self.num_single_type_manager = len(self.single_type_managers)

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        return [0] * self.num_single_type_manager

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        blocks: tuple[list[KVCacheBlock], ...] = tuple(
            [] for _ in range(self.num_single_type_manager)
        )
        return blocks, 0


class UnitaryKVCacheCoordinator(KVCacheCoordinator):
    """
    KV cache coordinator for models with only one KV cache group. This is the
    case for models with only one KV cache type, e.g., all attention layers use
    full attention or all attention layers use sliding window attention.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_num_batched_tokens: int,
        use_eagle: bool,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        unified_kv_policy_map: UnifiedKVPolicyMap | None = None,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_num_batched_tokens,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            unified_kv_policy_map=unified_kv_policy_map,
        )
        self.kv_cache_spec = self.kv_cache_config.kv_cache_groups[0].kv_cache_spec
        self.block_size = self.kv_cache_spec.block_size
        self.dcp_world_size = dcp_world_size
        self.pcp_world_size = pcp_world_size
        if dcp_world_size > 1:
            self.block_size *= dcp_world_size
        if pcp_world_size > 1:
            self.block_size *= pcp_world_size
        # For models using only Mamba, block_size is set to max_model_len when
        # prefix caching is disabled, and hash_block_size validation is skipped.
        assert not enable_caching or (hash_block_size == self.block_size), (
            "UnitaryKVCacheCoordinator assumes hash_block_size == block_size"
        )
        assert len(self.kv_cache_config.kv_cache_groups) == 1, (
            "UnitaryKVCacheCoordinator assumes only one kv cache group"
        )
        # Single group; useless but just set ``use_eagle`` for consistency regardless.
        self.single_type_managers[0].use_eagle = 0 in self.eagle_group_ids

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        hit_blocks = self.single_type_managers[0].find_longest_cache_hit(
            block_hashes=block_hashes,
            max_length=max_cache_hit_length,
            kv_cache_group_ids=[0],
            block_pool=self.block_pool,
            kv_cache_spec=self.kv_cache_spec,
            drop_eagle_block=0 in self.eagle_group_ids,
            alignment_tokens=self.block_size,
            dcp_world_size=self.dcp_world_size,
            pcp_world_size=self.pcp_world_size,
        )
        return hit_blocks, len(hit_blocks[0]) * self.block_size


class SpecGroup(NamedTuple):
    """KV cache groups that share one spec, batched together for a single
    cache-hit lookup.

    ``use_eagle`` is True iff any member group is an EAGLE/MTP group. Members
    sharing a spec are cached and looked up jointly, so the EAGLE last-block drop
    is necessarily decided for the whole spec group.
    """

    spec: KVCacheSpec
    group_ids: list[int]
    manager_cls: type[SingleTypeKVCacheManager]
    use_eagle: bool


class HybridKVCacheCoordinator(KVCacheCoordinator):
    """
    KV cache coordinator for hybrid models with multiple KV cache types, and
    thus multiple kv cache groups.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_num_batched_tokens: int,
        use_eagle: bool,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        unified_kv_policy_map: UnifiedKVPolicyMap | None = None,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_num_batched_tokens,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            unified_kv_policy_map=unified_kv_policy_map,
        )
        # hash_block_size: the block size used to compute block hashes.
        # The actual block size usually equals hash_block_size, but in cases where
        # different KV cache groups have different block sizes, the actual block size
        # can be a multiple of hash_block_size.
        self.hash_block_size = hash_block_size
        assert all(
            g.kv_cache_spec.block_size % hash_block_size == 0
            for g in kv_cache_config.kv_cache_groups
        ), "block_size must be divisible by hash_block_size"
        assert dcp_world_size == 1, "DCP not support hybrid attn now."
        assert pcp_world_size == 1, "PCP not support hybrid attn now."
        self.verify_and_split_kv_cache_groups()

    def verify_and_split_kv_cache_groups(self) -> None:
        """
        Groups KV cache groups by their spec type for efficient batch processing
        during cache hit lookup.
        """
        self.attention_groups: list[SpecGroup] = []
        for i, g in enumerate(self.kv_cache_config.kv_cache_groups):
            manager_cls = self.single_type_managers[i].__class__
            spec = g.kv_cache_spec
            use_eagle = i in self.eagle_group_ids

            # Try to find an existing group with the same spec
            for idx, group in enumerate(self.attention_groups):
                if group.spec == spec:
                    assert manager_cls is group.manager_cls, (
                        "Expected same manager class for identical KV cache specs."
                    )
                    group.group_ids.append(i)
                    if use_eagle and not group.use_eagle:
                        self.attention_groups[idx] = group._replace(use_eagle=True)
                    break
            else:
                self.attention_groups.append(
                    SpecGroup(spec, [i], manager_cls, use_eagle)
                )

        assert len(self.attention_groups) > 1, (
            "HybridKVCacheCoordinator requires at least two attention groups."
        )

        # Put full attention first: its efficient left-to-right scan provides
        # a tighter initial bound, reducing work for subsequent groups.
        self.attention_groups.sort(
            key=lambda g: not isinstance(g.spec, FullAttentionSpec)
        )

        # Propagate the eagle bit to each manager (default to ``use_eagle=False``).
        for group in self.attention_groups:
            if group.use_eagle:
                for gid in group.group_ids:
                    self.single_type_managers[gid].use_eagle = True

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        # Cache hits in this coordinator are always a multiple of
        # ``scheduler_block_size`` tokens (see ``find_longest_cache_hit``).
        # Within an aligned region, SWA groups may only consult a subset of blocks
        # per ``scheduler_block_size``-segment so the unused blocks also stay
        # out of the prefix-cache hash map.
        aligned_num_computed_tokens = (
            num_computed_tokens // self.scheduler_block_size * self.scheduler_block_size
        )
        # Fast bulk path for multi-layer FullAttentionManager bundles sharing
        # the root block_pool (e.g. 61-63 MLA layers after an L3 load).
        bulk_done: set[int] = set()
        tracked_ids = getattr(self.block_pool, "_tracked_group_ids", ())
        if (
            len(tracked_ids) > 1
            and not self.block_pool.enable_kv_cache_events
            and self.block_pool.enable_caching
        ):
            rid = request.request_id
            m0 = self.single_type_managers[tracked_ids[0]]
            if (
                type(m0) is FullAttentionManager
                and m0.block_pool is self.block_pool
            ):
                num_tok = (
                    min(
                        num_computed_tokens,
                        aligned_num_computed_tokens + m0.block_size,
                    )
                    if m0.use_eagle and aligned_num_computed_tokens > 0
                    else aligned_num_computed_tokens
                )
                num_cached = m0.num_cached_block.get(rid, 0)
                num_full = num_tok // m0.block_size
                if num_full - num_cached >= 64:
                    blks0 = m0.req_to_blocks.get(rid)
                    if blks0 is not None and len(blks0) >= num_full:
                        slice0 = blks0[num_cached:num_full]
                        can_bulk = True
                        for gid in tracked_ids[1:]:
                            mg = self.single_type_managers[gid]
                            if (
                                type(mg) is not FullAttentionManager
                                or mg.block_pool is not self.block_pool
                                or mg.block_size != m0.block_size
                                or mg.use_eagle != m0.use_eagle
                                or mg.num_cached_block.get(rid, 0) != num_cached
                            ):
                                can_bulk = False
                                break
                            blksg = mg.req_to_blocks.get(rid)
                            if (
                                blksg is None
                                or len(blksg) < num_full
                                or blksg[num_cached:num_full] != slice0
                            ):
                                can_bulk = False
                                break
                        if can_bulk:
                            self.block_pool.cache_full_blocks_bundle(
                                request=request,
                                blocks=blks0,
                                num_cached_blocks=num_cached,
                                num_full_blocks=num_full,
                                block_size=m0.block_size,
                                kv_cache_group_ids=tracked_ids,
                            )
                            for gid in tracked_ids:
                                self.single_type_managers[gid].num_cached_block[
                                    rid
                                ] = num_full
                            bulk_done = set(tracked_ids)

        for gid, manager in enumerate(self.single_type_managers):
            if gid in bulk_done:
                continue
            num_tokens_to_cache = aligned_num_computed_tokens
            # EAGLE groups match one block past each aligned boundary and drop
            # it, so make that lookahead block eligible to be cached.
            if manager.use_eagle and aligned_num_computed_tokens > 0:
                num_tokens_to_cache = min(
                    num_computed_tokens,
                    aligned_num_computed_tokens + manager.block_size,
                )
            # The manager already knows the fine hit granularity
            # (``scheduler_block_size``); retention is passed separately so it
            # can keep both the coarse segment tails and the fine replay
            # boundary (which needs the fine value).
            manager.cache_blocks(
                request,
                num_tokens_to_cache,
                retention_interval=self.retention_interval,
            )

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        """
        Find the longest cache hit using an iterative fixed-point algorithm.

        Each attention type either accepts the current candidate length or
        reduces it. If any type reduces the length, restart checks over all
        types. This converges because length monotonically decreases and is
        bounded below by 0.

        Args:
            block_hashes: The block hashes of the request.
            max_cache_hit_length: The maximum length of the cache hit.

        Returns:
            A tuple containing:
                - A tuple of the cache hit blocks for each single type manager.
                - The number of tokens of the longest cache hit.
        """

        def _get_block_hashes(kv_cache_spec: KVCacheSpec) -> BlockHashList:
            if kv_cache_spec.block_size == self.hash_block_size:
                return block_hashes
            return BlockHashListWithBlockSize(
                block_hashes, self.hash_block_size, kv_cache_spec.block_size
            )

        num_groups = len(self.kv_cache_config.kv_cache_groups)
        hit_length = max_cache_hit_length
        longest_hit_length = 0
        hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * num_groups

        # Simple hybrid (1 full attn + 1 other): one iteration suffices.
        # Full attn is always first if it exists.
        is_simple_hybrid = len(self.attention_groups) == 2 and isinstance(
            self.attention_groups[0].spec, FullAttentionSpec
        )

        # Attention-group indices whose EAGLE drop is verified at the current
        # ``curr_hit_length``. Each eagle group applies the drop at most once
        # per candidate length (see issue #32802).
        eagle_verified: set[int] = set()

        while True:
            curr_hit_length = hit_length

            for idx, (spec, group_ids, manager_cls, use_eagle) in enumerate(
                self.attention_groups
            ):
                cached_blocks = hit_blocks_by_group[group_ids[0]]
                if isinstance(spec, FullAttentionSpec) and cached_blocks is not None:
                    # Full attention is downward-closed: we only need to look
                    # up cached blocks once; on subsequent iterations just trim
                    # to the (reduced) current hit length.
                    curr_hit_length = (
                        curr_hit_length // spec.block_size * spec.block_size
                    )
                    continue

                drop_eagle_block = use_eagle and idx not in eagle_verified

                _max_length = curr_hit_length
                if drop_eagle_block:
                    # Eagle needs to match one more block and then pop the last.
                    _max_length = min(
                        curr_hit_length + spec.block_size, max_cache_hit_length
                    )
                hit_blocks = manager_cls.find_longest_cache_hit(
                    block_hashes=_get_block_hashes(spec),
                    max_length=_max_length,
                    kv_cache_group_ids=group_ids,
                    block_pool=self.block_pool,
                    kv_cache_spec=spec,
                    drop_eagle_block=drop_eagle_block,
                    alignment_tokens=self.scheduler_block_size,
                )
                _new_hit_length = len(hit_blocks[0]) * spec.block_size
                if drop_eagle_block:
                    eagle_verified.add(idx)
                elif _new_hit_length < curr_hit_length:
                    # length shrunk; invalidate previous eagle verifications
                    eagle_verified.clear()
                curr_hit_length = _new_hit_length
                for group_id, blocks in zip(group_ids, hit_blocks):
                    hit_blocks_by_group[group_id] = blocks

                longest_hit_length = max(longest_hit_length, curr_hit_length)

            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length
            if is_simple_hybrid:
                break

        # Truncate full attention blocks to final hit_length (if present)
        for group in self.attention_groups:
            if isinstance(group.spec, FullAttentionSpec):
                num_blocks = hit_length // group.spec.block_size
                for group_id in group.group_ids:
                    if (blks := hit_blocks_by_group[group_id]) is not None:
                        del blks[num_blocks:]

        # Uncached shared prefix detection: If any attn. group cached a longer prefix
        # than the current prefix, it is an uncached common prefix across requests:
        self.num_uncached_common_prefix_tokens = longest_hit_length - hit_length
        return tuple(
            blocks if blocks is not None else [] for blocks in hit_blocks_by_group
        ), hit_length

    def find_longest_cache_hit_length(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> int:
        """Fast length-only prefix hit query for SJF priority ranking.

        Avoids building 61-63 per-layer KVCacheBlock lists and uses the
        O(1)-per-block ``_prefix_counts`` / ``_bundle_complete`` index for
        tracked per-layer FullAttention groups, while handling hybrid
        non-full-attention groups (e.g. DSpark SlidingWindow draft layers)
        with the same fixed-point convergence loop as ``find_longest_cache_hit``.
        """
        tracked_set = getattr(self.block_pool, "_tracked_group_set", frozenset())
        if not tracked_set:
            _, hit_len = self.find_longest_cache_hit(block_hashes, max_cache_hit_length)
            return hit_len

        cache_map = self.block_pool.cached_block_hash_to_block
        cache = cache_map._cache
        prefix_counts = cache_map._prefix_counts
        num_tracked = len(tracked_set)
        bundle_set = getattr(self.block_pool, "_bundle_group_set", frozenset())
        get_bundle = self.block_pool._get_bundle_block
        req_free = self.block_pool.require_free_cache_hits
        readers = self.block_pool.reader_pins
        pending = self.block_pool.pending_free_refs
        align = self.scheduler_block_size

        hit_length = max_cache_hit_length
        is_simple_hybrid = len(self.attention_groups) == 2 and isinstance(
            self.attention_groups[0].spec, FullAttentionSpec
        )
        eagle_verified: set[int] = set()
        full_computed: set[int] = set()

        while True:
            curr_hit_length = hit_length
            for idx, (spec, group_ids, manager_cls, use_eagle) in enumerate(
                self.attention_groups
            ):
                if curr_hit_length <= 0:
                    return 0
                if isinstance(spec, FullAttentionSpec) and idx in full_computed:
                    curr_hit_length = (
                        curr_hit_length // spec.block_size * spec.block_size
                    )
                    continue

                drop_eagle_block = use_eagle and idx not in eagle_verified
                block_size = spec.block_size
                bh_list: BlockHashList = (
                    block_hashes
                    if block_size == self.hash_block_size
                    else BlockHashListWithBlockSize(
                        block_hashes, self.hash_block_size, block_size
                    )
                )
                max_len = (
                    min(curr_hit_length + block_size, max_cache_hit_length)
                    if drop_eagle_block
                    else curr_hit_length
                )

                if isinstance(spec, FullAttentionSpec):
                    max_blocks = max_len // block_size
                    matched = 0
                    if (
                        len(group_ids) == num_tracked
                        and all(gid in tracked_set for gid in group_ids)
                        and not any(
                            gid in self.block_pool.namespace_pools
                            for gid in group_ids
                        )
                    ):
                        is_bundled = (
                            bool(bundle_set)
                            and len(group_ids) == len(bundle_set)
                            and all(gid in bundle_set for gid in group_ids)
                        )
                        if is_bundled:
                            first_suffix = self.block_pool._bundle_first_suffix
                            complete = self.block_pool._bundle_complete
                            for i in range(min(max_blocks, len(bh_list))):
                                bh = bh_list[i]
                                if prefix_counts.get(bh) != num_tracked:
                                    break
                                val = cache.get(bh + first_suffix)
                                if val is None:
                                    break
                                if isinstance(val, KVCacheBlock):
                                    cur = complete.get(val.block_id)
                                    if cur != bh and not (
                                        isinstance(cur, set) and bh in cur
                                    ):
                                        break
                                    if req_free and val.ref_cnt != (
                                        (readers.get(id(val), 0) if readers else 0)
                                        + (pending.get(id(val), 0) if pending else 0)
                                    ):
                                        break
                                elif get_bundle(bh) is None:
                                    break
                                matched += 1
                        else:
                            first_suffix = group_ids[0].to_bytes(
                                4, "big", signed=False
                            )
                            for i in range(min(max_blocks, len(bh_list))):
                                bh = bh_list[i]
                                if prefix_counts.get(bh) != num_tracked:
                                    break
                                if req_free:
                                    blk = cache.get(bh + first_suffix)
                                    if blk is None:
                                        break
                                    if isinstance(blk, KVCacheBlock):
                                        if blk.ref_cnt != (
                                            (readers.get(id(blk), 0) if readers else 0)
                                            + (
                                                pending.get(id(blk), 0)
                                                if pending
                                                else 0
                                            )
                                        ):
                                            break
                                matched += 1
                    elif len(group_ids) == 1:
                        gid = group_ids[0]
                        gpool = self.block_pool.namespace_pools.get(
                            gid, self.block_pool
                        )
                        gcache = gpool.cached_block_hash_to_block._cache
                        g_req_free = gpool.require_free_cache_hits
                        suffix = gid.to_bytes(4, "big", signed=False)
                        for i in range(min(max_blocks, len(bh_list))):
                            blk = gcache.get(bh_list[i] + suffix)
                            if blk is None:
                                break
                            if g_req_free and isinstance(blk, KVCacheBlock):
                                if blk.ref_cnt != (
                                    (readers.get(id(blk), 0) if readers else 0)
                                    + (pending.get(id(blk), 0) if pending else 0)
                                ):
                                    break
                            matched += 1
                    else:
                        hit_blocks = manager_cls.find_longest_cache_hit(
                            block_hashes=bh_list,
                            max_length=max_len,
                            kv_cache_group_ids=group_ids,
                            block_pool=self.block_pool,
                            kv_cache_spec=spec,
                            drop_eagle_block=drop_eagle_block,
                            alignment_tokens=align,
                        )
                        matched = len(hit_blocks[0])
                        _new_hit_length = matched * block_size
                        full_computed.add(idx)
                        if drop_eagle_block:
                            eagle_verified.add(idx)
                        elif _new_hit_length < curr_hit_length:
                            eagle_verified.clear()
                        curr_hit_length = _new_hit_length
                        continue

                    if drop_eagle_block and matched > 0:
                        matched -= 1
                    tok = matched * block_size
                    if block_size != align:
                        tok = (tok // align) * align
                    _new_hit_length = tok
                    full_computed.add(idx)
                else:
                    hit_blocks = manager_cls.find_longest_cache_hit(
                        block_hashes=bh_list,
                        max_length=max_len,
                        kv_cache_group_ids=group_ids,
                        block_pool=self.block_pool,
                        kv_cache_spec=spec,
                        drop_eagle_block=drop_eagle_block,
                        alignment_tokens=align,
                    )
                    _new_hit_length = len(hit_blocks[0]) * block_size

                if drop_eagle_block:
                    eagle_verified.add(idx)
                elif _new_hit_length < curr_hit_length:
                    eagle_verified.clear()
                curr_hit_length = _new_hit_length

            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length
            if is_simple_hybrid:
                break

        return hit_length

    def find_longest_cache_hit_per_group(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], tuple[int, ...]]:
        """Like find_longest_cache_hit but evaluates each group independently.

        Returns:
            (blocks_per_group, hit_lengths_per_group)
        """

        def _get_block_hashes(kv_cache_spec: KVCacheSpec) -> BlockHashList:
            if kv_cache_spec.block_size == self.hash_block_size:
                return block_hashes
            return BlockHashListWithBlockSize(
                block_hashes, self.hash_block_size, kv_cache_spec.block_size
            )

        num_groups = len(self.kv_cache_config.kv_cache_groups)
        hit_blocks: list[list[KVCacheBlock]] = [[] for _ in range(num_groups)]
        hit_lengths: list[int] = [0] * num_groups

        for spec, group_ids, manager_cls, use_eagle in self.attention_groups:
            blocks = manager_cls.find_longest_cache_hit(
                block_hashes=_get_block_hashes(spec),
                max_length=max_cache_hit_length,
                kv_cache_group_ids=group_ids,
                block_pool=self.block_pool,
                kv_cache_spec=spec,
                drop_eagle_block=use_eagle,
                alignment_tokens=self.scheduler_block_size,
            )
            group_hit = len(blocks[0]) * spec.block_size
            for gid, blks in zip(group_ids, blocks):
                hit_blocks[gid] = blks
                hit_lengths[gid] = group_hit

        return tuple(hit_blocks), tuple(hit_lengths)


def get_kv_cache_coordinator(
    kv_cache_config: KVCacheConfig,
    max_model_len: int,
    max_num_batched_tokens: int,
    use_eagle: bool,
    enable_caching: bool,
    enable_kv_cache_events: bool,
    dcp_world_size: int,
    pcp_world_size: int,
    scheduler_block_size: int,
    hash_block_size: int,
    metrics_collector: KVCacheMetricsCollector | None = None,
    unified_kv_policy_map: UnifiedKVPolicyMap | None = None,
) -> KVCacheCoordinator:
    if not enable_caching:
        return KVCacheCoordinatorNoPrefixCache(
            kv_cache_config,
            max_model_len,
            max_num_batched_tokens,
            use_eagle,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            unified_kv_policy_map=unified_kv_policy_map,
        )
    if len(kv_cache_config.kv_cache_groups) == 1:
        return UnitaryKVCacheCoordinator(
            kv_cache_config,
            max_model_len,
            max_num_batched_tokens,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            unified_kv_policy_map=unified_kv_policy_map,
        )
    return HybridKVCacheCoordinator(
        kv_cache_config,
        max_model_len,
        max_num_batched_tokens,
        use_eagle,
        enable_caching,
        enable_kv_cache_events,
        dcp_world_size=dcp_world_size,
        pcp_world_size=pcp_world_size,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        metrics_collector=metrics_collector,
        unified_kv_policy_map=unified_kv_policy_map,
    )
