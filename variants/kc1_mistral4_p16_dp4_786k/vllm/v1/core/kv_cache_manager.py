# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, overload

import vllm.envs as envs
from vllm.distributed.kv_events import BlockStored, KVCacheEvent
from vllm.logger import init_logger
from vllm.v1.core.block_pool_types import QualifiedBlockId
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    get_kv_cache_spec_kind,
    get_kv_cache_spec_sliding_window,
)
from vllm.v1.metrics.stats import PrefixCacheStats
from vllm.v1.request import Request, RequestStatus
from vllm.v1.unified_kv.handoff import UnifiedKVRequestHandoff
from vllm.v1.unified_kv.policy import UnifiedKVPolicyMap

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.unified_kv.c4a_permutation import C4APermutationPlan
    from vllm.v1.unified_kv.finalize import UnifiedKVCheckpointTail

logger = init_logger(__name__)


@dataclass
class KVCacheBlocks:
    """
    The allocation result of KVCacheManager, work as the interface between
    Scheduler and KVCacheManager, to hide KVCacheManager's internal data
    structure from the Scheduler.
    """

    blocks: tuple[Sequence[KVCacheBlock], ...]
    """
    `blocks[i][j]` refers to the i-th kv_cache_group
    and the j-th block of tokens.We don't use block of
    tokens as the outer dimension because it assumes all
    kv_cache_groups have the same number of blocks, which is true for now but
    will be broken if we want to give different block_size to different
    kv_cache_groups in the future.

    Each single type KVCacheBlocks could be represented as:
    - list[KVCacheBlock] for more than one KVCacheBlock
    - an empty tuple for requests without KVCacheBlock
      (a precomputed KVCacheBlocks is in KVCacheManager to avoid GC overhead)
    """
    block_ids_np: tuple[Any, ...] | None = None

    def __add__(self, other: "KVCacheBlocks") -> "KVCacheBlocks":
        """Adds two KVCacheBlocks instances."""
        return KVCacheBlocks(
            tuple(
                list(itertools.chain(blk1, blk2))
                for blk1, blk2 in zip(self.blocks, other.blocks)
            )
        )

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[False] = False,
    ) -> tuple[list[int], ...]: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[True] = True,
    ) -> tuple[list[int], ...] | None: ...

    def get_block_ids(
        self,
        allow_none: bool = False,
    ) -> tuple[list[int], ...] | None:
        """
        Converts the KVCacheBlocks instance to block_ids.

        Returns:
            tuple[list[int], ...]: A tuple of lists where:
                - the outer tuple corresponds to KV cache groups
                - each inner list contains the block_ids of the blocks in that
                  group
        """
        if allow_none and all(len(group) == 0 for group in self.blocks):
            return None
        use_np = (
            self.block_ids_np is not None
            and not allow_none
            and len(self.block_ids_np) == len(self.blocks)
        )
        if use_np:
            from vllm.v1.unified_kv.handoff import vectorize_warm_meta_enabled

            use_np = vectorize_warm_meta_enabled()
        out: list[Any] = []
        prev_grp: list[KVCacheBlock] | None = None
        prev_ids: list[int] | None = None
        for idx_g, group in enumerate(self.blocks):
            if use_np:
                arr = self.block_ids_np[idx_g]  # type: ignore[index]
                if arr is not None and arr.size == len(group) and arr.size >= 32:
                    out.append(arr)
                    continue
            if (
                prev_grp is not None
                and prev_ids is not None
                and len(group) == len(prev_grp)
                and (
                    not group
                    or (
                        group[0] is prev_grp[0]
                        and group[-1] is prev_grp[-1]
                        and group == prev_grp
                    )
                )
            ):
                out.append(prev_ids.copy())
            else:
                ids = [blk.block_id for blk in group]
                out.append(ids)
                prev_grp = group
                prev_ids = ids
        return tuple(out)

    def get_unhashed_block_ids(self) -> list[int]:
        """Get block_ids of unhashed blocks from KVCacheBlocks instance."""
        assert len(self.blocks) == 1, "Only one group is supported"
        return [block.block_id for block in self.blocks[0] if block.block_hash is None]

    def get_unhashed_block_ids_all_groups(self) -> list[list[int]]:
        """Get block_ids of unhashed blocks from KVCacheBlocks instance."""
        # Skip padding blocks.
        return [
            [
                block.block_id
                for block in group
                if block.block_hash is None and not block.is_null
            ]
            for group in self.blocks
        ]

    def new_empty(self) -> "KVCacheBlocks":
        """
        Creates a new KVCacheBlocks instance with no blocks.
        """
        return KVCacheBlocks(tuple(() for _ in range(len(self.blocks))))


class KVCacheRequestUnschedulableError(RuntimeError):
    """A request's KV requirements exceed an otherwise empty allocator."""

    def __init__(
        self,
        request_id: str,
        requirements: dict[int | None, int],
        capacities: dict[int | None, int],
    ) -> None:
        self.request_id = request_id
        self.requirements = requirements
        self.capacities = capacities
        super().__init__(
            f"Request {request_id!r} can never fit in the KV cache: "
            f"requirements={requirements}, capacities={capacities}."
        )


class KVCacheManager:
    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        scheduler_block_size: int,
        hash_block_size: int,
        max_num_batched_tokens: int | None = None,
        enable_caching: bool = True,
        use_eagle: bool = False,
        log_stats: bool = False,
        enable_kv_cache_events: bool = False,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
        metrics_collector: KVCacheMetricsCollector | None = None,
        watermark: float = 0.0,
        unified_kv_policy_map: UnifiedKVPolicyMap | None = None,
    ) -> None:
        self.max_model_len = max_model_len
        # When unset, fall back to `max_model_len` so the recycling-aware cap
        # collapses to the prior (uncapped) admission behavior. The scheduler
        # always supplies the real value at runtime.
        if max_num_batched_tokens is None:
            max_num_batched_tokens = max_model_len

        self.enable_caching = enable_caching
        self.skip_gpu_prefix_hits = envs.VLLM_PREFIX_CACHE_SKIP_GPU_HITS
        self.use_eagle = use_eagle
        self.log_stats = log_stats
        self.metrics_collector = metrics_collector
        # FIXME: make prefix cache stats conditional on log_stats. We still need
        # this comment because when the log stats is enabled there are still
        # potential configs we could expose in the future.
        self.prefix_cache_stats = PrefixCacheStats() if log_stats else None

        self.coordinator = get_kv_cache_coordinator(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            use_eagle=self.use_eagle,
            enable_caching=self.enable_caching,
            enable_kv_cache_events=enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=self.metrics_collector,
            unified_kv_policy_map=unified_kv_policy_map,
        )
        self.num_kv_cache_groups = len(kv_cache_config.kv_cache_groups)
        self.block_pool = self.coordinator.block_pool
        self.kv_cache_config = kv_cache_config
        # While set, restore_block_keys() calls are queued here for the
        # scheduler to apply after dispatch.
        self.deferred_key_restores: list[tuple[Request, tuple[int, ...]]] | None = None

        # Watermark: minimum number of KV cache blocks to keep free when
        # admitting waiting/preempted requests, to avoid frequent preemptions.
        assert watermark >= 0.0, "watermark must be non-negative"
        self.watermark_blocks = int(watermark * kv_cache_config.num_blocks)
        self.kv_cache_event_metadata = tuple(
            (
                get_kv_cache_spec_kind(group.kv_cache_spec).value,
                get_kv_cache_spec_sliding_window(group.kv_cache_spec),
            )
            for group in kv_cache_config.kv_cache_groups
        )

        # Pre-constructed KVCacheBlocks with no blocks, callers should use this
        # via create_kv_cache_blocks instead of creating new ones to avoid GC
        # overhead.
        #
        # We use nested tuples to ensure the empty KVCacheBlocks is immutable.
        self.empty_kv_cache_blocks = KVCacheBlocks(
            tuple(() for _ in range(self.num_kv_cache_groups))
        )

    @property
    def usage(self) -> float:
        """Get the KV cache usage.

        Returns:
            The KV cache usage (between 0.0 and 1.0).
        """
        return self.block_pool.get_usage()

    def make_prefix_cache_stats(self) -> PrefixCacheStats | None:
        """Get (and reset) the prefix cache stats.

        Returns:
            The current prefix caching stats, or None if logging is disabled.
        """
        if not self.log_stats:
            return None
        stats = self.prefix_cache_stats
        self.prefix_cache_stats = PrefixCacheStats()
        return stats

    def get_computed_blocks(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int]:
        """Get the computed (cached) blocks for the request.
        Note that the computed blocks must be full.

        Args:
            request: The request to get the computed blocks.
            max_cache_hit_length: Optional cap on cached tokens (defaults to
                ``request.num_tokens - 1``).

        Returns:
            A tuple containing:
                - A list of blocks that are computed for the request.
                - The number of computed tokens.
        """
        # We skip finding the prefix cache hit when prefix caching is
        # disabled or the request is marked as skipping kv cache read
        # (which happens when the request requires prompt logprobs
        # or calls a pooling model with all pooling).
        if not self.enable_caching or request.skip_reading_prefix_cache:
            return self.empty_kv_cache_blocks, 0
        if self.skip_gpu_prefix_hits:
            if self.log_stats:
                assert self.prefix_cache_stats is not None
                self.prefix_cache_stats.record(
                    num_tokens=request.num_tokens,
                    num_hits=0,
                    preempted=request.num_preemptions > 0,
                )
            return self.empty_kv_cache_blocks, 0

        # NOTE: When all tokens hit the cache, we must recompute the last token
        # to obtain logits. Thus, set max_cache_hit_length to prompt_length - 1.
        # This can trigger recomputation of an entire block, rather than just
        # the single last token, because allocate_slots() requires
        # num_computed_tokens to be block-size aligned. Removing this limitation
        # could slightly improve performance in the future.
        if max_cache_hit_length is None:
            max_cache_hit_length = request.num_tokens - 1
        max_cache_hit_length = max(0, max_cache_hit_length)
        computed_blocks, num_new_computed_tokens = (
            self.coordinator.find_longest_cache_hit(
                request.block_hashes, max_cache_hit_length
            )
        )

        if self.log_stats:
            assert self.prefix_cache_stats is not None
            self.prefix_cache_stats.record(
                num_tokens=request.num_tokens,
                num_hits=num_new_computed_tokens,
                preempted=request.num_preemptions > 0,
            )

        return self.create_kv_cache_blocks(computed_blocks), num_new_computed_tokens

    def _raise_if_permanently_unschedulable(
        self,
        request_id: str,
        requirements: dict[int | None, int],
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
    ) -> None:
        if self.coordinator.is_allocation_temporarily_blocked(new_computed_blocks):
            return
        total_requirements = requirements.copy()
        for namespace_id, held_blocks in self.coordinator.get_num_held_blocks_by_pool(
            request_id
        ).items():
            total_requirements[namespace_id] = (
                total_requirements.get(namespace_id, 0) + held_blocks
            )
        if self.coordinator.can_allocate_from_empty(total_requirements):
            return
        raise KVCacheRequestUnschedulableError(
            request_id,
            total_requirements,
            self.coordinator.get_empty_pool_capacities(total_requirements),
        )

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int | dict[int | None, int] = 0,
        has_scheduled_reqs: bool = True,
        raise_on_permanent_failure: bool = False,
    ) -> KVCacheBlocks | None:
        """Add slots for a request with new tokens to append.

        Args:
            request: The request to allocate slots.
            num_new_tokens: The number of new tokens to be allocated and computed.
            num_new_computed_tokens: The number of new computed tokens just
                hitting the prefix caching, excluding external tokens.
            new_computed_blocks: The cached blocks for the above new computed
                tokens, grouped as a tuple by kv cache groups.
            num_lookahead_tokens: The number of speculative tokens to allocate.
                This is used by spec decode proposers with kv-cache such
                as eagle.
            num_external_computed_tokens: The number of tokens that their
                KV caches are not cached by vLLM but cached by the connector.
            delay_cache_blocks: Whether to skip caching the blocks. This is
                used by P/D when allocating blocks used in a KV transfer
                which will complete in a future step.
            num_encoder_tokens: The number of encoder tokens to allocate for
                cross-attention in encoder-decoder models(e.g., Whisper).
                For decoder-only models, this should be 0.
            full_sequence_must_fit: Only allocate blocks if the KV cache has enough
                free blocks to hold the full sequence, accounting for prefix cache hits
                and sliding window. Used as an admission gate to prevent over-admitting
                requests when chunked prefill would otherwise only check the first chunk
            reserved_blocks: Free blocks that must be left available for other
                in-flight sequences to complete. A mapping reserves blocks per
                namespace; an integer applies the same reservation to every
                allocator for backward compatibility. Used to gate async
                KV-connector loads.
            has_scheduled_reqs: Whether any requests are already scheduled to run
                this step, controls whether watermark is applied.
            raise_on_permanent_failure: Raise a request-scoped error when the
                requirements cannot fit even with every allocator empty.

        Blocks layout:
        ```
        ----------------------------------------------------------------------
        | < comp > | < new_comp > | < ext_comp >  | < new >  | < lookahead > |
        ----------------------------------------------------------------------
                                                  |   < to be computed >     |
        ----------------------------------------------------------------------
                                  |            < to be allocated >           |
        ----------------------------------------------------------------------
                                  | < to be cached (roughly, |
                                  | details below)>          |
        ----------------------------------------------------------------------
        | Prefix-cached tokens from either vLLM   |
        | or connector. Can be safely removed if  |
        | they are outside sliding window.        |
        ----------------------------------------------------------------------
        |   < cached by vLLM >    | not cached by |
                                  | vLLM, but     |
        | ref_cnt  | ref_cnt not  | cached by     |
        | increased| increased yet| connector     |
        ----------------------------------------------------------------------
        ```

        Abbrivations:

        ```
        comp      = request.num_computed_tokens
        new_comp  = num_new_computed_tokens
                  = len(new_computed_blocks) * block_size
        ext_comp  = num_external_computed_tokens, cached by the connector
        new       = num_new_tokens, including unverified draft tokens
        lookahead = num_lookahead_tokens
        ```

        NOTE: for new tokens which include both verified and unverified draft
        tokens, we only cache the verified tokens (by capping the number at
        `request.num_tokens`).

        The allocation has three stages:
        - Free unnecessary blocks in `comp` and check
           if we have sufficient free blocks (return None if not).
        - Handle prefix tokens (`comp + new_comp + ext_comp`):
            - Free unnecessary blocks (e.g. outside sliding window)
            - Allocate new blocks for `ext_comp` tokens inside
              sliding window
        - Allocate new blocks for tokens to be computed (`new + lookahead`)

        Returns:
            A list of new allocated blocks.
        """
        # When loading KV data asynchronously, we may have zero new tokens to
        # compute while still allocating slots for externally computed tokens.
        if num_new_tokens == 0 and num_external_computed_tokens == 0:
            raise ValueError(
                "num_new_tokens must be greater than 0 when there are no "
                "external computed tokens"
            )

        if new_computed_blocks is not None:
            new_computed_block_list = new_computed_blocks.blocks
        else:
            new_computed_block_list = self.empty_kv_cache_blocks.blocks
        self.coordinator.note_num_prompt_tokens(request)

        # The number of computed tokens is the number of computed tokens plus
        # the new prefix caching hits
        num_local_computed_tokens = (
            request.num_computed_tokens + num_new_computed_tokens
        )
        total_computed_tokens = min(
            num_local_computed_tokens + num_external_computed_tokens,
            self.max_model_len,
        )

        watermark_blocks = 0
        # The watermark is applied to waiting/preempted requests only, and only
        # when there's at least one request already scheduled.
        if has_scheduled_reqs and request.status in (
            RequestStatus.WAITING,
            RequestStatus.PREEMPTED,
        ):
            watermark_blocks = self.watermark_blocks

        if full_sequence_must_fit:
            # First check and fail if the full request sequence won't fit.
            full_num_tokens = min(request.num_tokens, self.max_model_len)

            requirements = self.coordinator.get_num_blocks_to_allocate_by_pool(
                request_id=request.request_id,
                num_tokens=full_num_tokens,
                new_computed_blocks=new_computed_block_list,
                num_encoder_tokens=num_encoder_tokens,
                total_computed_tokens=total_computed_tokens,
                num_tokens_main_model=full_num_tokens,
                apply_admission_cap=True,
            )
            if not self.coordinator.can_allocate(
                requirements,
                watermark_blocks=watermark_blocks,
            ):
                if raise_on_permanent_failure:
                    self._raise_if_permanently_unschedulable(
                        request.request_id,
                        requirements,
                        new_computed_block_list,
                    )
                return None

        num_tokens_main_model = total_computed_tokens + num_new_tokens
        num_tokens_need_slot = min(
            num_tokens_main_model + num_lookahead_tokens, self.max_model_len
        )

        # Free the blocks that are skipped during the attention computation
        # (e.g., tokens outside the sliding window).
        # We can do this even if we cannot schedule this request due to
        # insufficient free blocks.
        # Should call this function before allocating new blocks to reduce
        # the number of evicted blocks.
        self.coordinator.remove_skipped_blocks(
            request.request_id,
            total_computed_tokens,
            num_prompt_tokens=request.num_prompt_tokens,
        )

        requirements = self.coordinator.get_num_blocks_to_allocate_by_pool(
            request_id=request.request_id,
            num_tokens=num_tokens_need_slot,
            new_computed_blocks=new_computed_block_list,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=num_local_computed_tokens
            + num_external_computed_tokens,
            num_tokens_main_model=num_tokens_main_model,
        )

        # Keep `reserved_blocks` free for other in-flight sequences, and an
        # additional watermark of headroom for waiting/preempted admissions.
        if not self.coordinator.can_allocate(
            requirements,
            reserved_blocks=reserved_blocks,
            watermark_blocks=watermark_blocks,
        ):
            if raise_on_permanent_failure:
                self._raise_if_permanently_unschedulable(
                    request.request_id,
                    requirements,
                    new_computed_block_list,
                )
            return None

        if (
            new_computed_block_list is not self.empty_kv_cache_blocks.blocks
            or num_external_computed_tokens > 0
        ):
            # Append the new computed blocks to the request blocks until now to
            # avoid the case where the new blocks cannot be allocated.
            self.coordinator.allocate_new_computed_blocks(
                request_id=request.request_id,
                new_computed_blocks=new_computed_block_list,
                num_local_computed_tokens=num_local_computed_tokens,
                num_external_computed_tokens=num_external_computed_tokens,
            )

        new_blocks = self.coordinator.allocate_new_blocks(
            request.request_id,
            num_tokens_need_slot,
            num_tokens_main_model,
            num_encoder_tokens,
        )

        # P/D: delay caching blocks if we have to recv from
        # remote. Update state for locally cached blocks.
        if not self.enable_caching or delay_cache_blocks:
            return self.create_kv_cache_blocks(new_blocks)

        # NOTE(woosuk): We want to commit (cache) up to num_local_computed_tokens
        # + num_external_computed_tokens + num_new_tokens, but must exclude
        # "non-committable" tokens (e.g., draft tokens that could be rejected).
        # Therefore, we cap the number at `request.num_tokens`, ensuring only
        # "finalized" tokens are cached.
        num_tokens_to_cache = min(
            total_computed_tokens + num_new_tokens,
            request.num_tokens,
        )
        self.coordinator.cache_blocks(request, num_tokens_to_cache)
        self.coordinator.pin_checkpoint_tails(
            request, total_computed_tokens, num_tokens_to_cache
        )

        return self.create_kv_cache_blocks(new_blocks)

    def free(self, request: Request) -> None:
        """Free the blocks allocated for the request.
        We free the blocks in reverse order so that the tail blocks are evicted
        first when caching is enabled.

        Args:
            request: The request to free the blocks.
        """
        self.coordinator.free(request.request_id)

    def remove_skipped_blocks(
        self,
        request_id: str,
        total_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        """Remove the blocks that are no longer needed from `blocks` and replace
        the removed blocks with null_block.

        Args:
            request_id: The request ID.
            total_computed_tokens: The total number of computed tokens, including
                local computed tokens and external computed tokens.
            num_prompt_tokens: Optional prompt length for R-SWA gap eviction.
        """
        self.coordinator.remove_skipped_blocks(
            request_id, total_computed_tokens, num_prompt_tokens
        )

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        """Pop the request's bookkeeping and return its blocks without
        returning them to the block pool. The caller must eventually free
        them in reverse order (so that tail blocks are evicted first).

        Args:
            request: The request to pop the blocks for.

        Returns:
            The request's blocks in allocation order.
        """
        return self.coordinator.pop_blocks_for_free(request.request_id)

    def evict_blocks(self, block_ids: set[int]) -> None:
        """evict blocks from the prefix cache by their block IDs.

        Args:
            block_ids: Set of block IDs to evict from cache.
        """
        self.block_pool.evict_blocks(block_ids)

    def evict_block_keys(self, slots: Iterable[tuple[int, int]]) -> int:
        """Evict one KV cache group's key per overwritten ``(group, block)``."""
        return self.coordinator.evict_block_keys(slots)

    def restore_block_keys(self, request: Request, group_ids: Sequence[int]) -> int:
        """Re-register keys of a request's held full prompt blocks once the
        caller has proven every such block holds its page again.

        Returns the number of keys registered (0 when queued in
        ``deferred_key_restores``).
        """
        if self.deferred_key_restores is not None:
            self.deferred_key_restores.append((request, tuple(group_ids)))
            return 0
        return self.coordinator.restore_block_keys(request, group_ids)

    def pin_export_blocks(
        self,
        request: Request,
        num_tokens: int,
        page_masks: Sequence[Sequence[bool] | None],
        allow_missing: bool = False,
        co_owner: Request | None = None,
        trust_own_table: bool = False,
    ) -> tuple[tuple[list[int], ...], list[tuple["BlockPool", KVCacheBlock]], int]:
        """Pin a finished request's prefix blocks for an external export."""
        return self.coordinator.pin_export_blocks(
            request,
            num_tokens,
            page_masks,
            allow_missing,
            co_owner,
            trust_own_table=trust_own_table,
        )

    def release_export_blocks(
        self, pins: Iterable[tuple["BlockPool", KVCacheBlock]]
    ) -> None:
        """Release blocks pinned by :meth:`pin_export_blocks`."""
        self.coordinator.release_export_blocks(pins)

    @property
    def checkpoint_step_write_enabled(self) -> bool:
        return self.coordinator.checkpoint_interval > 0

    def take_checkpoint_tails(self) -> list["UnifiedKVCheckpointTail"]:
        """Hand over the checkpoint tails pinned since the last call.

        Each holds its pins in its lease until released.
        """
        from vllm.v1.unified_kv.finalize import (
            UnifiedKVCheckpointTail,
            UnifiedKVExportLease,
        )

        return [
            UnifiedKVCheckpointTail(
                pin.request,
                pin.segment,
                UnifiedKVExportLease(pin.block_ids, 0, self, pin.pins, checkpoint=True),
                pin.missing_pages,
            )
            for pin in self.coordinator.take_checkpoint_pins()
        ]

    def release_checkpoint_blocks(
        self, pins: Iterable[tuple["BlockPool", KVCacheBlock]]
    ) -> None:
        """Release blocks pinned for a checkpoint tail."""
        self.coordinator.release_checkpoint_blocks(pins)

    def uncache_duplicate_blocks(self, request_id: str) -> int:
        """Uncache the request's blocks that duplicate other cached blocks."""
        return self.coordinator.uncache_duplicate_blocks(request_id)

    def reset_prefix_cache(self) -> bool:
        """Reset prefix cache. This function may be used in RLHF
        flows to invalidate prefix caching after the weights are updated,
        or used for resetting prefix caching status for benchmarking.

        Returns:
            bool: True if the prefix cache is successfully reset,
            False otherwise.
        """
        if not self.block_pool.reset_prefix_cache():
            return False
        if self.log_stats:
            assert self.prefix_cache_stats is not None
            self.prefix_cache_stats.reset = True
        return True

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        """Calculate the number of common prefix blocks for each kv cache group.

        The function selects a running request and iterates through its blocks.
        A block is considered a common prefix block if ALL requests with
        allocated KV cache share it (i.e., ref_cnt equals the number of entries
        in req_to_blocks).

        NOTE(woosuk): The number of requests with allocated KV cache is **greater
        than or equal to** the number of requests scheduled in the current step.
        This is because having allocated KV cache only indicates that:
        1. The request has not yet finished, and
        2. The request holds its blocks unfreed.

        While all scheduled requests must have allocated KV cache, the inverse
        is not necessarily true. There may be requests with allocated KV cache
        that are not scheduled in the current step.

        This can result in an edge case where the number of common prefix blocks
        is 0, even though all scheduled requests share a common prefix. This
        occurs because there may be unscheduled requests that do not share the
        common prefix. Currently, this case cannot be easily detected, so the
        function returns 0 in such cases.

        Args:
            running_request_id: The request ID of any running request, used to
                identify the common prefix blocks.

        Returns:
            list[int]: The number of common prefix blocks for each kv cache
            group.
        """
        return self.coordinator.get_num_common_prefix_blocks(running_request_id)

    def take_events(self) -> list[KVCacheEvent]:
        """Take the KV cache events from the block pool.

        Returns:
            A list of KV cache events.
        """
        events = self.block_pool.take_events()
        for event in events:
            if not isinstance(event, BlockStored):
                continue
            if event.group_idx is None:
                continue
            if event.group_idx < 0 or event.group_idx >= len(
                self.kv_cache_event_metadata
            ):
                logger.warning(
                    "Group index `%s` not in KV cache metadata", event.group_idx
                )
                continue
            # Annotate here so BlockPool can keep emitting structural cache
            # events without owning semantic KV cache spec metadata.
            kind, sliding_window = self.kv_cache_event_metadata[event.group_idx]
            event.kv_cache_spec_kind = kind
            event.kv_cache_spec_sliding_window = sliding_window
        return events

    def get_blocks(self, request_id: str) -> KVCacheBlocks:
        """Get the blocks of a request."""
        blocks = self.coordinator.get_blocks(request_id)
        if not any(blocks):
            return self.empty_kv_cache_blocks
        get_np = getattr(self.coordinator, "get_block_ids_np", None)
        block_ids_np = get_np(request_id) if get_np is not None else None
        return KVCacheBlocks(blocks, block_ids_np=block_ids_np)

    def apply_unified_kv_handoff(
        self,
        handoff: UnifiedKVRequestHandoff,
    ) -> None:
        """Install per-layer static warm sets before consumer allocation."""
        from vllm.v1.core.single_type_kv_cache_manager import (
            PartialResidencyManager,
        )
        from vllm.v1.unified_kv.handoff import (
            get_handoff_warm_pages_np,
            vectorize_warm_meta_enabled,
        )

        if not any(
            isinstance(manager, PartialResidencyManager)
            for manager in self.coordinator.single_type_managers
        ):
            raise ValueError(
                "Unified KV handoff requires a consumer partial-residency manager."
            )

        known_layers = {
            layer_name
            for group in self.kv_cache_config.kv_cache_groups
            for layer_name in group.layer_names
        }
        handoff_layers = set(handoff.warm_pages_by_layer)
        if handoff_layers != known_layers:
            missing = known_layers - handoff_layers
            extra = handoff_layers - known_layers
            raise ValueError(
                "Unified KV handoff layers do not match the KV cache layout: "
                f"missing={sorted(missing)!r}, extra={sorted(extra)!r}."
            )

        warm_np_map = (
            get_handoff_warm_pages_np(handoff)
            if vectorize_warm_meta_enabled()
            else None
        )
        for group, manager in zip(
            self.kv_cache_config.kv_cache_groups,
            self.coordinator.single_type_managers,
            strict=True,
        ):
            if not isinstance(manager, PartialResidencyManager):
                continue
            if len(group.layer_names) != 1:
                raise ValueError(
                    "Partial Unified KV allocation requires per-layer groups."
                )
            layer_name = group.layer_names[0]
            if handoff.transfer_mode_by_layer[layer_name] != "partial":
                raise ValueError(
                    f"Partial manager layer {layer_name!r} has a full handoff."
                )
            storage_page_size = handoff.storage_page_size_by_layer[layer_name]
            compress_ratio = getattr(manager.kv_cache_spec, "compress_ratio", 1)
            if manager.block_size != storage_page_size * compress_ratio:
                raise ValueError(
                    f"Storage page size mismatch for {layer_name!r}: manager "
                    f"block size {manager.block_size}, handoff compressed page "
                    f"size {storage_page_size}, ratio {compress_ratio}."
                )
            manager.set_static_warm_pages(
                handoff.request_id,
                handoff.warm_pages_by_layer[layer_name],
                logical_page_count=handoff.logical_page_count_by_layer[layer_name],
                warm_page_ids_np=(
                    warm_np_map.get(layer_name)
                    if warm_np_map is not None
                    else None
                ),
            )

    def release_unified_kv_pages(
        self,
        request_id: str,
        logical_page_ids_by_group: dict[int, Sequence[int]],
    ) -> dict[int, list[KVCacheBlock]]:
        """Release selected producer pages without finishing the request."""
        return self.coordinator.release_unified_kv_pages(
            request_id,
            logical_page_ids_by_group,
        )

    def release_producer_prefill_recycled_blocks(
        self, request_id: str
    ) -> dict[int, list[KVCacheBlock]]:
        """Release request-private window history after initial handoff."""
        return self.coordinator.release_producer_prefill_recycled_blocks(request_id)

    def get_unified_kv_c4a_layout(
        self, request_id: str, num_prompt_tokens: int
    ) -> tuple[int, int, tuple[int, ...]] | None:
        """Return ``(h, n, block_ids)`` of a request's private C4A bundle."""
        return self.coordinator.get_unified_kv_c4a_layout(request_id, num_prompt_tokens)

    def permute_unified_kv_pages(
        self,
        request: Request,
        plan: "C4APermutationPlan",
        *,
        key_mode: str = "swap",
        defer_keys: bool = False,
    ) -> Callable[[], None] | None:
        """Mirror a worker-applied C4A permutation in tables and hash keys."""
        return self.coordinator.permute_unified_kv_pages(
            request,
            plan,
            key_mode=key_mode,
            defer_keys=defer_keys,
        )

    def evict_unified_kv_c4a_keys(
        self, request_id: str, first_page: int, end_page: int
    ) -> int:
        """Drop prefix-cache keys of C4A bundle positions whose bytes moved."""
        return self.coordinator.evict_unified_kv_c4a_keys(
            request_id, first_page, end_page
        )

    def get_block_ids(self, request_id: str) -> tuple[list[int], ...]:
        """Get the block ids of a request."""
        return self.get_blocks(request_id).get_block_ids()

    def get_unified_kv_tokbuf_block_ids(self, request_id: str) -> list[int] | None:
        """Return the token-buffer blocks shared by every partial CSA layer.

        Raises:
            RuntimeError: If the layers do not hold the same blocks, so one
                block list cannot address the buffer in every layer.
        """
        from vllm.v1.core.single_type_kv_cache_manager import (
            PartialResidencyManager,
        )

        block_ids: list[list[int] | None] = [
            manager.get_tokbuf_block_ids(request_id)
            for manager in self.coordinator.single_type_managers
            if isinstance(manager, PartialResidencyManager)
            and manager.tokbuf_blocks_per_request > 0
        ]
        if not block_ids or all(ids is None for ids in block_ids):
            return None
        if any(ids != block_ids[0] for ids in block_ids):
            raise RuntimeError(
                "Unified KV token-buffer blocks of request "
                f"{request_id!r} differ across CSA layers: {block_ids!r}."
            )
        return block_ids[0]

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """Cache the blocks for the request, if enabled.

        Args:
            request: The request to cache the blocks.
            num_computed_tokens: The number of computed tokens, including tokens
                that are already cached and tokens to be cached.
        """
        if self.enable_caching:
            self.coordinator.cache_blocks(request, num_computed_tokens)

    def create_kv_cache_blocks(
        self, blocks: tuple[list[KVCacheBlock], ...]
    ) -> KVCacheBlocks:
        # Only create new KVCacheBlocks for non-empty blocks
        return KVCacheBlocks(blocks) if any(blocks) else self.empty_kv_cache_blocks

    def take_new_block_ids(self) -> list[int | QualifiedBlockId]:
        """Drain and return new attention block IDs for zeroing."""
        has_namespaces = bool(self.block_pool.namespace_pools)
        ids: list[int | QualifiedBlockId] = []
        for mgr in self.coordinator.single_type_managers:
            manager_ids = mgr.take_new_block_ids()
            if has_namespaces:
                ids.extend(
                    QualifiedBlockId(mgr.kv_cache_group_id, block_id)
                    for block_id in manager_ids
                )
            else:
                ids.extend(manager_ids)
        return ids

    def new_step_starts(self) -> None:
        """Called when a new step is started."""
        self.coordinator.new_step_starts()
