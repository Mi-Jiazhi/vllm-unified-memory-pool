# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
import math
import os
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from collections.abc import Sequence

import numpy as np

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool, BlockPoolNamespace
from vllm.v1.core.kv_cache_utils import (
    BlockHashList,
    BlockHashWithGroupId,
    KVCacheBlock,
)
from vllm.v1.kv_cache_interface import (
    ChunkedLocalAttentionSpec,
    CrossAttentionSpec,
    FullAttentionSpec,
    HiddenStateCacheSpec,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    RSWASpec,
    SinkFullAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
    TQFullAttentionSpec,
)
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry
from vllm.v1.request import Request
from vllm.v1.unified_kv.admission import AdmissionResult
from vllm.v1.unified_kv.bundle_allocator import C4ABundleAllocator
from vllm.v1.unified_kv.decode_cache import (
    AdmissionCandidate,
    AdmissionPlan,
    plan_admission,
    validate_admission_plan,
)
from vllm.v1.unified_kv.policy import UnifiedKVGroupPolicy
from vllm.v1.unified_kv.replacement import (
    ReplacementCommitResult,
    ReplacementPhase,
    ReplacementStateSnapshot,
    ReplacementTransaction,
    validate_replacement_cas,
)
from vllm.v1.unified_kv.residency import (
    REMOTE_PAGE_BLOCK_ID,
    LogicalPageEntry,
    PageResidencyState,
    ResidencyKey,
    ResidencyRecord,
    ResidencyStateStore,
    ResidencyTransitionError,
)
from vllm.v1.unified_kv.warm_pages import select_warm_pages

# Debug switch restoring the pre-incremental projection behavior: every
# allocation re-projects the request's whole block table into the residency
# store, which doubles as a continuous invariant check at ~100x the steady
# state cost. Enable to hunt for store/table divergence in tests or repros.
_VERIFY_FULL_PROJECTION = (
    os.environ.get("UNIFIED_KV_RESIDENCY_VERIFY_FULL_SYNC", "0") == "1"
)

_LEAK_WINDOW_BLOCKS = os.environ.get("UNIFIED_KV_LEAK_WINDOW_BLOCKS") == "1"
_FREE_TRACE = os.environ.get("UNIFIED_KV_FREE_TRACE") == "1"
_ALLOC_ID_TRACE = os.environ.get("UNIFIED_KV_ALLOC_ID_TRACE") == "1"
_RECYCLE_POOL_ORDER = os.environ.get("UNIFIED_KV_RECYCLE_POOL_ORDER") == "1"
# Per-page residency history (ResidencyStateStore.trace) on the scheduler.
# Only debugging reads it, and it costs a hashed insert per page per change.
_RESIDENCY_HISTORY = os.environ.get("UNIFIED_KV_RESIDENCY_HISTORY", "0") == "1"
_IN_FLIGHT_STATES = (PageResidencyState.FETCHING, PageResidencyState.STAGED)

logger = init_logger(__name__)


class _PageMetadataMap:
    """``(request_id, logical_page_id) -> int`` stored per request.

    Behaves like the flat dict it replaces for single-key access, but a
    request's pages are created and dropped as one bucket, so admitting or
    freeing a request does not touch other requests' pages.
    """

    __slots__ = ("_by_request",)

    def __init__(self) -> None:
        self._by_request: dict[str, dict[int, int]] = {}

    def get(self, key: tuple[str, int], default: int | None = None) -> int | None:
        pages = self._by_request.get(key[0])
        return default if pages is None else pages.get(key[1], default)

    def __getitem__(self, key: tuple[str, int]) -> int:
        return self._by_request[key[0]][key[1]]

    def __setitem__(self, key: tuple[str, int], value: int) -> None:
        pages = self._by_request.get(key[0])
        if pages is None:
            pages = self._by_request[key[0]] = {}
        pages[key[1]] = value

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, tuple) or len(key) != 2:
            return False
        pages = self._by_request.get(key[0])
        return pages is not None and key[1] in pages

    def __len__(self) -> int:
        return sum(len(pages) for pages in self._by_request.values())

    def __iter__(self):
        for request_id, pages in self._by_request.items():
            for page in pages:
                yield (request_id, page)

    def setdefault(self, key: tuple[str, int], default: int) -> int:
        pages = self._by_request.get(key[0])
        if pages is None:
            pages = self._by_request[key[0]] = {}
        return pages.setdefault(key[1], default)

    def pop(self, key: tuple[str, int], default: int | None = None) -> int | None:
        pages = self._by_request.get(key[0])
        if pages is None:
            return default
        value = pages.pop(key[1], default)
        if not pages:
            del self._by_request[key[0]]
        return value

    def init_pages(self, request_id: str, pages: range, value: int) -> None:
        """``setdefault(value)`` for every page in ``pages``."""
        current = self._by_request.get(request_id)
        if current is None:
            self._by_request[request_id] = dict.fromkeys(pages, value)
            return
        for page in pages:
            current.setdefault(page, value)

    def drop_request(self, request_id: str) -> None:
        self._by_request.pop(request_id, None)


class SingleTypeKVCacheManager(ABC):
    """
    An abstract base class for a manager that handle the kv cache management
    logic of one specific type of attention layer.
    """

    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        block_pool: BlockPool | BlockPoolNamespace,
        enable_caching: bool,
        kv_cache_group_id: int,
        scheduler_block_size: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
        max_admission_blocks_per_request: int | None = None,
        bundle_allocator: "C4ABundleAllocator | None" = None,
        producer_prefill_window_recycling: bool = False,
    ) -> None:
        """
        Initializes the SingleTypeKVCacheManager.
        Args:
            kv_cache_spec: The kv_cache_spec for this manager.
            block_pool: The block pool.
            kv_cache_group_id: The id of the kv cache group of this manager.
            scheduler_block_size: The scheduling granularity (LCM of all group
                block sizes); a multiple of this manager's ``block_size``.
            max_admission_blocks_per_request: Recycling-aware per-request
                block cap used by `get_num_blocks_to_allocate`. Only set for
                spec types that recycle blocks across chunks (SWA,
                chunked-local); `None` (the default) means no cap, which is
                correct for full-attention-style specs that hold every
                block until the request finishes.
            producer_prefill_window_recycling: Keep skipped producer-prefill
                blocks in a per-request, manager-local free list. Decode must
                leave this false and use normal global-pool recycling.
        """
        self.scheduler_block_size = scheduler_block_size
        # The block size for this manager; used for actual block allocation.
        self.block_size = kv_cache_spec.block_size
        self.dcp_world_size = dcp_world_size
        self.pcp_world_size = pcp_world_size
        if dcp_world_size * pcp_world_size > 1:
            self.block_size *= dcp_world_size * pcp_world_size
        self.kv_cache_spec = kv_cache_spec
        self.block_pool = block_pool
        self.enable_caching = enable_caching
        # When set, this group's blocks are shared with its sibling groups:
        # the k-th block a request takes serves every one of them at that
        # group's own byte offset inside it. See C4ABundleAllocator.
        self.bundle_allocator = bundle_allocator
        # Groups that share their blocks address the pool through one stable
        # id, so the residency key stays the group id even when the physical
        # pool is shared.
        self.namespace_id = kv_cache_group_id
        self._max_admission_blocks_per_request = max_admission_blocks_per_request
        self.producer_prefill_window_recycling = producer_prefill_window_recycling
        if self.producer_prefill_window_recycling and self.enable_caching:
            raise ValueError(
                "Region-local sliding-window recycling requires prefix caching "
                "to be disabled."
            )
        self._local_recycled_blocks: defaultdict[str, list[KVCacheBlock]] = defaultdict(
            list
        )
        self.new_block_ids: list[int] = []

        # Mapping from request ID to blocks to track the blocks allocated
        # for each request, so that we can free the blocks when the request
        # is finished.
        self.req_to_blocks: defaultdict[str, list[KVCacheBlock]] = defaultdict(list)

        # {req_id: The number of cached blocks for this given request}
        # This is used to track the number of cached blocks for each request.
        # This is only used to track the RUNNING requests, we do not track the
        # data for preempted ones.
        self.num_cached_block: dict[str, int] = {}

        self.kv_cache_group_id = kv_cache_group_id
        self._null_block = block_pool.null_block

        # Whether this group's prefix-cache hits drop the EAGLE/MTP lookahead
        # block. Only consulted by managers whose hit logic is sparse within an
        # aligned segment (SWA). Initialized lazily by the coordinator after
        # determining the attention groups.
        self.use_eagle = False

    @classmethod
    def _get_num_evictable_blocks(cls, blocks: Sequence[KVCacheBlock]):
        return sum(blk.ref_cnt == 0 and not blk.is_null for blk in blocks)

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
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
            total_computed_tokens: Include both local and external computed
                tokens.
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.
            apply_admission_cap: If True, clamp by `num_required_blocks` by
                `_max_admission_blocks_per_request`for recycling-aware specs
                (SWA, chunked-local).

        Returns:
            The number of blocks to allocate.
        """

        num_required_blocks = cdiv(num_tokens, self.block_size)
        if apply_admission_cap and self._max_admission_blocks_per_request is not None:
            # Recycling-aware specs (SWA, chunked-local) cap the per-request
            # reservation here so admission matches the startup pool sizer
            # (`SlidingWindowSpec.max_admission_blocks_per_request` / its
            # chunked-local counterpart). `remove_skipped_blocks` runs from
            # `allocate_slots` before each chunk's `get_num_blocks_to_allocate`,
            # so per-request peak real-held blocks <= this cap, which keeps
            # `sum(reservations) <= pool` <=> `sum(peak_real_held) <= pool`.
            # Drift between the two would re-introduce the deadlock from
            # issue #39734 or, worse, mid-prefill OOM.
            num_required_blocks = min(
                num_required_blocks, self._max_admission_blocks_per_request
            )
        num_req_blocks = len(self.req_to_blocks.get(request_id, ()))

        if request_id in self.num_cached_block:
            # Fast-path: a running request won't have any new prefix-cache hits.
            assert len(new_computed_blocks) == 0
            # NOTE: With speculative decoding, request's blocks may be allocated
            # for draft tokens which are later rejected. In this case,
            # num_required_blocks may be smaller than num_req_blocks.
            num_new_blocks = max(num_required_blocks - num_req_blocks, 0)
            locally_reusable = len(self._local_recycled_blocks.get(request_id, ()))
            return max(num_new_blocks - locally_reusable, 0)

        num_skipped_tokens = self.get_num_skipped_tokens(total_computed_tokens)
        num_local_computed_blocks = len(new_computed_blocks) + num_req_blocks
        # Number of whole blocks that are skipped by the attention window.
        # If nothing is skipped, this is 0.
        num_skipped_blocks = num_skipped_tokens // self.block_size
        # We need blocks for the non-skipped suffix. If there are still
        # local-computed blocks inside the window, they contribute to the
        # required capacity; otherwise, skipped blocks dominate.
        num_new_blocks = max(
            num_required_blocks - max(num_skipped_blocks, num_local_computed_blocks),
            0,
        )

        # Among the `new_computed_blocks`, the first `num_skipped_blocks` worth
        # of blocks are skipped; `num_req_blocks` of those may already be in
        # `req_to_blocks`, so only skip the remainder from `new_computed_blocks`.
        num_skipped_new_computed_blocks = max(0, num_skipped_blocks - num_req_blocks)

        # If a computed block is an eviction candidate (in the free queue and
        # ref_cnt == 0), it will be removed from the free queue when touched by
        # the allocated request, so we must count it in the free-capacity check.
        num_evictable_blocks = self._get_num_evictable_blocks(
            new_computed_blocks[num_skipped_new_computed_blocks:]
        )
        locally_reusable = min(
            num_new_blocks, len(self._local_recycled_blocks.get(request_id, ()))
        )
        return num_new_blocks - locally_reusable + num_evictable_blocks

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        """
        Add the locally cached (prefix-hit) blocks to the request:
        1. Touch the computed blocks (paired with adding them to `req_blocks`)
           so their ref_cnt exactly tracks the referencing requests.
        1.5. (Optional) For sliding window, skipped blocks are padded with nulls.
        2. Add the remaining computed blocks.

        Args:
            request_id: The request ID.
            new_computed_blocks: The new computed blocks just hitting the
                prefix cache.
            num_local_computed_tokens: The number of local computed tokens.
            num_external_computed_tokens: The number of external computed tokens.
        """
        # The coordinator only calls this for first-time allocations (running
        # requests are short-circuited there), so the request has no blocks yet.
        req_blocks = self.req_to_blocks[request_id]
        assert len(req_blocks) == 0
        num_total_computed_tokens = (
            num_local_computed_tokens + num_external_computed_tokens
        )
        num_skipped_tokens = self.get_num_skipped_tokens(num_total_computed_tokens)
        num_skipped_blocks = num_skipped_tokens // self.block_size
        if num_skipped_blocks > 0:
            # It is possible that all new computed blocks are skipped when
            # num_skipped_blocks > len(new_computed_blocks).
            new_computed_blocks = new_computed_blocks[num_skipped_blocks:]

        # Touch the computed blocks to make sure they won't be evicted.
        if self.bundle_allocator is not None:
            # Bundle groups pair pages positionally, so hit blocks must enter
            # the bundle (advancing the layer's cursor) rather than only
            # bumping the pool refcount: a later acquire would otherwise
            # re-allocate fresh blocks at those indices and break the
            # producer/consumer warm-set pairing.
            self.bundle_allocator.install_hit_blocks(
                request_id, self.namespace_id, new_computed_blocks
            )
        elif self.enable_caching:
            self.block_pool.touch(new_computed_blocks)
        else:
            assert not any(new_computed_blocks), (
                "Computed blocks should be empty when prefix caching is disabled"
            )

        # Skip blocks are padded with null blocks.
        req_blocks.extend([self._null_block] * num_skipped_blocks)
        # Add the remaining computed blocks.
        req_blocks.extend(new_computed_blocks)
        # All cached hits (including skipped nulls) are already cached; mark
        # them so cache_blocks() will not try to re-cache blocks that already
        # have a block_hash set.
        self.num_cached_block[request_id] = len(req_blocks)

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        """
        Allocate new blocks for external (KV-connector) computed tokens.

        Must run only after every group's local blocks have been touched via
        `add_local_computed_blocks`, so this group's `get_new_blocks` cannot
        evict another group's cache-hit blocks (issue #33775).

        Args:
            request_id: The request ID.
            num_local_computed_tokens: The number of local computed tokens.
            num_external_computed_tokens: The number of external computed tokens.
        """
        num_total_computed_tokens = (
            num_local_computed_tokens + num_external_computed_tokens
        )
        num_skipped_tokens = self.get_num_skipped_tokens(num_total_computed_tokens)
        if num_skipped_tokens > 0:
            # Some external computed tokens may be skipped too.
            num_external_computed_tokens = min(
                num_total_computed_tokens - num_skipped_tokens,
                num_external_computed_tokens,
            )
        if num_external_computed_tokens <= 0:
            return

        req_blocks = self.req_to_blocks[request_id]
        allocated_blocks = self._acquire_blocks(
            request_id,
            cdiv(num_total_computed_tokens, self.block_size) - len(req_blocks),
        )
        req_blocks.extend(allocated_blocks)
        if type(self.kv_cache_spec) in (
            FullAttentionSpec,
            TQFullAttentionSpec,
            MLAAttentionSpec,
            HiddenStateCacheSpec,
        ):
            self.new_block_ids.extend(b.block_id for b in allocated_blocks)

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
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
        Returns:
            The new allocated blocks.
        """
        req_blocks = self.req_to_blocks[request_id]
        num_required_blocks = cdiv(num_tokens, self.block_size)
        num_new_blocks = num_required_blocks - len(req_blocks)
        if num_new_blocks <= 0:
            return []
        else:
            new_blocks = self._acquire_blocks(request_id, num_new_blocks)
            req_blocks.extend(new_blocks)
            if type(self.kv_cache_spec) in (
                FullAttentionSpec,
                TQFullAttentionSpec,
                MLAAttentionSpec,
                HiddenStateCacheSpec,
            ):
                self.new_block_ids.extend(b.block_id for b in new_blocks)
            return new_blocks

    def take_new_block_ids(self) -> list[int]:
        """Drain and return block IDs allocated since the last call."""
        ids = self.new_block_ids
        self.new_block_ids = []
        return ids

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
    ) -> None:
        """
        Cache the blocks for the request.

        Args:
            request: The request.
            num_tokens: The total number of tokens that need to be cached
                (including tokens that are already cached).
            retention_interval: Sparse local-checkpoint granularity. ``None``
                keeps dense checkpointing; ``0`` keeps only the latest replay
                boundary; a positive multiple of ``scheduler_block_size`` keeps
                a tail once per that-sized segment. Only SWA acts on it.
        """
        num_cached_blocks = self.num_cached_block.get(request.request_id, 0)
        num_full_blocks = num_tokens // self.block_size

        if num_cached_blocks >= num_full_blocks:
            return

        block_mask = self.reachable_block_mask(
            start_block=num_cached_blocks,
            end_block=num_full_blocks,
            alignment_tokens=self.scheduler_block_size,
            kv_cache_spec=self.kv_cache_spec,
            use_eagle=self.use_eagle,
            retention_interval=retention_interval,
            num_prompt_tokens=request.num_prompt_tokens,
        )
        self.block_pool.cache_full_blocks(
            request=request,
            blocks=self.req_to_blocks[request.request_id],
            num_cached_blocks=num_cached_blocks,
            num_full_blocks=num_full_blocks,
            block_size=self.block_size,
            kv_cache_group_id=self.kv_cache_group_id,
            block_mask=block_mask,
        )

        self.num_cached_block[request.request_id] = num_full_blocks

    @classmethod
    def reachable_block_mask(
        cls,
        start_block: int,
        end_block: int,
        alignment_tokens: int | None,
        kv_cache_spec: KVCacheSpec,
        use_eagle: bool,
        retention_interval: int | None = None,
        num_prompt_tokens: int | None = None,
    ) -> list[bool] | None:
        """Per-block mask for ``cache_full_blocks``. ``None`` means cache
        every (non-null) block — the default for full attention.

        Subclasses with sparse hit semantics (SWA) override this to skip
        blocks that can never serve a hit at any alignment-aligned prefix
        length.
        """
        return None

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        """
        Pop the request's bookkeeping and return its blocks without yet
        returning them to the block pool. The caller is responsible for
        eventually passing the returned blocks to `block_pool.free_blocks`,
        freeing them in reverse order (so that tail blocks are evicted first).

        Args:
            request_id: The request ID.

        Returns:
            The request's blocks in allocation order.
        """
        # Default to [] in case a request is freed (aborted) before alloc.
        req_blocks = self.req_to_blocks.pop(request_id, [])
        req_blocks.extend(self._local_recycled_blocks.pop(request_id, ()))
        self.num_cached_block.pop(request_id, None)
        return req_blocks

    def _acquire_blocks(self, request_id: str, count: int) -> list[KVCacheBlock]:
        """Take ``count`` blocks, bundle-aligned with the sibling groups.

        Every allocation path goes through here, not just the partial-residency
        one: a bundled group has had its namespace pool taken away, so reaching
        for the shared pool directly would both scale its footprint with the
        layer count and put blocks of an overlapping region on the wrong side
        of the bundle's id space.
        """
        recycled = self._local_recycled_blocks[request_id]
        recycled_count = min(count, len(recycled))
        if _RECYCLE_POOL_ORDER:
            # Match the global pool's LIFO: free_blocks() prepends each batch
            # so the highest table index comes out first. The local list does
            # the same when new frees are prepended and pops read the front.
            blocks = [recycled.pop(0) for _ in range(recycled_count)]
        else:
            blocks = [recycled.pop() for _ in range(recycled_count)]
        if not recycled:
            self._local_recycled_blocks.pop(request_id, None)
        remaining = count - recycled_count
        if self.bundle_allocator is None:
            blocks.extend(self.block_pool.get_new_blocks(remaining))
        else:
            blocks.extend(
                self.bundle_allocator.acquire(request_id, self.namespace_id, remaining)
            )
        if _ALLOC_ID_TRACE and blocks:
            logger.info(
                "ukvalloc: req=%s mgr=%s ns=%s ids=%s",
                request_id,
                type(self).__name__,
                self.namespace_id,
                [b.block_id for b in blocks],
            )
        return blocks

    def _release_blocks(self, request_id: str, blocks: Sequence[KVCacheBlock]) -> None:
        """Return blocks to the pool and drop this group's bundle claim."""
        if self.bundle_allocator is not None:
            self.bundle_allocator.release(request_id, self.namespace_id, blocks)
        self.block_pool.free_blocks(reversed(blocks))

    def free(self, request_id: str) -> None:
        """
        Free the blocks for the request.

        Args:
            request_id: The request ID.
        """
        # Free blocks in reverse order so that the tail blocks are freed first.
        blocks = self.pop_blocks_for_free(request_id)
        if self.bundle_allocator is not None:
            self.bundle_allocator.free_request(request_id, self.namespace_id)
        self.block_pool.free_blocks(reversed(blocks))

    def release_recycled_blocks(self, request_id: str) -> list[KVCacheBlock]:
        """Release request-private prefill blocks without ending the request."""
        blocks = self._local_recycled_blocks.pop(request_id, [])
        if blocks:
            self._release_blocks(request_id, blocks)
        return blocks

    def release_logical_pages(
        self,
        request_id: str,
        logical_page_ids: Sequence[int],
    ) -> list[KVCacheBlock]:
        """Release selected physical blocks while retaining the request.

        This operation is intentionally separate from ``free``: the scheduler
        still owns the request and every unreleased logical page, but selected
        pages are no longer part of this manager's physical lease.
        """
        page_ids = self.validate_logical_page_release(request_id, logical_page_ids)
        blocks = self.req_to_blocks[request_id]

        released: list[KVCacheBlock] = []
        for page_id in page_ids:
            block = blocks[page_id]
            released.append(block)
            blocks[page_id] = self._null_block
        self._release_blocks(request_id, released)
        return released

    def validate_logical_page_release(
        self,
        request_id: str,
        logical_page_ids: Sequence[int],
    ) -> tuple[int, ...]:
        """Validate a logical-page release without changing manager state."""
        if request_id not in self.req_to_blocks:
            raise KeyError(f"unknown request {request_id!r}")
        page_ids = (
            logical_page_ids
            if type(logical_page_ids) is tuple
            and all(type(x) is int for x in logical_page_ids[:4])
            else tuple(int(page_id) for page_id in logical_page_ids)
        )
        if len(page_ids) >= 64:
            p_arr = np.asarray(page_ids, dtype=np.int64)
            if not bool((p_arr[1:] > p_arr[:-1]).all()) and len(set(page_ids)) != len(
                page_ids
            ):
                raise ValueError("logical page ids must be unique")
            blocks = self.req_to_blocks[request_id]
            if (int(p_arr[0]) < 0 or int(p_arr[-1]) >= len(blocks)) and any(
                page_id < 0 or page_id >= len(blocks) for page_id in page_ids
            ):
                raise IndexError("logical page id is outside the request block table")
        else:
            if len(set(page_ids)) != len(page_ids):
                raise ValueError("logical page ids must be unique")
            blocks = self.req_to_blocks[request_id]
            if any(page_id < 0 or page_id >= len(blocks) for page_id in page_ids):
                raise IndexError("logical page id is outside the request block table")
        # A null entry is already free: sliding-window recycling nulls
        # out-of-window positions, and re-releasing one of those is the same
        # end state. Warm releases race that recycling, so they must skip
        # rather than fail on nulls.
        return tuple(page_id for page_id in page_ids if not blocks[page_id].is_null)

    @abstractmethod
    def get_num_common_prefix_blocks(self, running_request_id: str) -> int:
        """
        Get the number of common prefix blocks for all requests with allocated
        KV cache.

        Args:
            running_request_id: The request ID.

        Returns:
            The number of common prefix blocks for all requests with allocated
            KV cache.
        """

        raise NotImplementedError

    @classmethod
    @abstractmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: BlockPool,
        kv_cache_spec: KVCacheSpec,
        drop_eagle_block: bool,
        alignment_tokens: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
    ) -> tuple[list[KVCacheBlock], ...]:
        """
        Get the longest cache hit prefix of the blocks that is not longer than
        `max_length`. The prefix should be a common prefix hit for all the
        kv cache groups in `kv_cache_group_ids`. If no cache hit is found,
        return an empty list.
        If eagle is enabled, drop the last matched block to force recompute the
        last block to get the required hidden states for eagle drafting head.
        Need to be customized for each attention type.

        Args:
            block_hashes: The block hashes of the request.
            max_length: The maximum length of the cache hit prefix.
            kv_cache_group_ids: The ids of the kv cache groups.
            block_pool: The block pool.
            kv_cache_spec: The kv cache spec.
            drop_eagle_block: Whether to drop the last matched block for EAGLE/MTP.
                Always False for non-EAGLE/MTP groups, but can be False for EAGLE/MTP
                groups too if the last block is already dropped (e.g., in a
                convergence loop in `find_longest_cache_hit`).
            alignment_tokens: The returned cache hit length (in tokens) should
                be a multiple of this value (in tokens). By default, it should
                be set to the block_size.
            dcp_world_size: The world size of decode context parallelism.
            pcp_world_size: The world size of prefill context parallelism.

        Returns:
            A list of cached blocks with skipped blocks replaced by null block
            for each kv cache group in `kv_cache_group_ids`.
            Return a list of length `len(kv_cache_group_ids)`, where the i-th
            element is a list of cached blocks for the i-th kv cache group
            in `kv_cache_group_ids`.
            For example, sliding window manager should return a list like
            ([NULL, NULL, KVCacheBlock(7), KVCacheBlock(8)]) for block size 4
            and sliding window 8 and len(kv_cache_group_ids) = 1.
        """

        raise NotImplementedError

    def _remove_blocks_in_range(
        self,
        request_id: str,
        first_block: int,
        last_block: int,
    ) -> None:
        """Free blocks in ``[first_block, last_block)`` and replace with null_block.

        Iterates backward so newly-evictable tail blocks are reached even after
        earlier blocks in the range were nulled in a prior call.
        """
        if request_id not in self.req_to_blocks:
            return
        if first_block >= last_block:
            return
        blocks = self.req_to_blocks[request_id]
        last_block = min(last_block, len(blocks))

        freed: list[KVCacheBlock] = []
        for i in range(last_block - 1, first_block - 1, -1):
            if blocks[i] == self._null_block:
                break
            freed.append(blocks[i])
            blocks[i] = self._null_block
        self._free_skipped_blocks(request_id, freed)

    def _free_skipped_blocks(self, request_id: str, freed: list[KVCacheBlock]) -> None:
        """Return blocks that left the attention window (already nulled)."""
        if freed:
            if _FREE_TRACE:
                logger.info(
                    "ukvfree: req=%s mgr=%s ns=%s freed=%s",
                    request_id,
                    type(self).__name__,
                    self.namespace_id,
                    [b.block_id for b in freed],
                )
            if _LEAK_WINDOW_BLOCKS:
                # Diagnostic: intentionally retain forever to distinguish a
                # stale read from null-block aliasing.
                return
            if self.producer_prefill_window_recycling:
                if _RECYCLE_POOL_ORDER:
                    self._local_recycled_blocks[request_id][:0] = freed
                else:
                    self._local_recycled_blocks[request_id].extend(freed)
            else:
                self.block_pool.free_blocks(freed)

    def remove_skipped_blocks(
        self,
        request_id: str,
        total_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        """
        Remove and free the blocks that are no longer needed for attention computation.
        The removed blocks should be replaced by null_block.

        This function depends on `get_num_skipped_tokens`, which need to be implemented
        differently for each attention type.

        Args:
            request_id: The request ID.
            total_computed_tokens: The total number of computed tokens, including
                local computed tokens and external computed tokens.
            num_prompt_tokens: Optional prompt length for attention types (e.g.
                R-SWA) that evict a middle gap rather than a head prefix. Ignored
                by the default implementation.
        """
        del num_prompt_tokens
        # Remove the blocks that will be skipped during attention computation.
        num_skipped_tokens = self.get_num_skipped_tokens(total_computed_tokens)
        if num_skipped_tokens <= 0:
            # This indicates that ALL tokens are inside attention window.
            # Thus we do not need to free any blocks outside attention window.
            # A typical case is full attention that we never free any token
            # before the request is finished.
            return
        blocks = self.req_to_blocks[request_id]
        num_skipped_blocks = num_skipped_tokens // self.block_size
        # `num_skipped_tokens` may include tokens that haven't been allocated yet
        # (e.g., when the attention window moves into the external computed tokens
        # range), so we must cap to the number of blocks that currently exist for
        # this request.
        num_skipped_blocks = min(num_skipped_blocks, len(blocks))
        self._remove_blocks_in_range(request_id, 0, num_skipped_blocks)

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        """
        Get the number of tokens that will be skipped for attention computation.

        Args:
            num_computed_tokens: The number of tokens that have been computed.

        Returns:
            The number of tokens that will be skipped for attention computation.
        """
        # The default behavior is to not skip any tokens.
        return 0

    def is_allocation_temporarily_blocked(
        self,
        new_computed_blocks: Sequence[KVCacheBlock],
    ) -> bool:
        """Return whether allocation must be deferred for this scheduler step."""
        return False

    def new_step_starts(self) -> None:
        # do nothing by default
        return None


class FullAttentionManager(SingleTypeKVCacheManager):
    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: BlockPool,
        kv_cache_spec: KVCacheSpec,
        drop_eagle_block: bool,
        alignment_tokens: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
    ) -> tuple[list[KVCacheBlock], ...]:
        assert isinstance(
            kv_cache_spec, FullAttentionSpec | ChunkedLocalAttentionSpec
        ), (
            "FullAttentionManager can only be used for full attention "
            "and chunked local attention groups"
        )
        computed_blocks: tuple[list[KVCacheBlock], ...] = tuple(
            [] for _ in range(len(kv_cache_group_ids))
        )
        block_size = kv_cache_spec.block_size
        if dcp_world_size * pcp_world_size > 1:
            block_size *= dcp_world_size * pcp_world_size
        max_num_blocks = max_length // block_size
        # Fast path when all requested groups belong to a single shared bundle:
        # resolve the bundle block once per hash instead of repeating across
        # every layer group, then shallow-copy the shared list in C.
        bundle_set = getattr(block_pool, "_bundle_group_set", frozenset())
        if (
            len(kv_cache_group_ids) > 1
            and bundle_set
            and len(kv_cache_group_ids) == len(bundle_set)
            and all(gid in bundle_set for gid in kv_cache_group_ids)
        ):
            shared: list[KVCacheBlock] = []
            get_bundle = block_pool._get_bundle_block
            for block_hash in itertools.islice(block_hashes, max_num_blocks):
                cached = get_bundle(block_hash)
                if cached is not None:
                    shared.append(cached)
                else:
                    break
            if drop_eagle_block and shared:
                shared.pop()
            while (
                block_size != alignment_tokens
                and len(shared) * block_size % alignment_tokens != 0
            ):
                shared.pop()
            return tuple(shared.copy() for _ in kv_cache_group_ids)

        # Fast path when all requested groups live in the root block_pool and
        # are tracked in _prefix_counts (e.g. per-layer C4A external_hits=True):
        # O(1) miss exit via _prefix_counts + precomputed 4-byte group suffixes
        # + inlined _cache lookups (no to_bytes/namespace_pools/zip overhead).
        tracked_set = getattr(block_pool, "_tracked_group_set", frozenset())
        if (
            len(kv_cache_group_ids) > 1
            and tracked_set
            and len(kv_cache_group_ids) == len(tracked_set)
            and all(gid in tracked_set for gid in kv_cache_group_ids)
            and not any(gid in block_pool.namespace_pools for gid in kv_cache_group_ids)
        ):
            cache_map = block_pool.cached_block_hash_to_block
            cache = cache_map._cache
            prefix_counts = cache_map._prefix_counts
            num_groups = len(kv_cache_group_ids)
            suffixes = tuple(
                gid.to_bytes(4, "big", signed=False) for gid in kv_cache_group_ids
            )
            req_free = block_pool.require_free_cache_hits
            readers = block_pool.reader_pins
            pending = block_pool.pending_free_refs
            for block_hash in itertools.islice(block_hashes, max_num_blocks):
                if prefix_counts.get(block_hash) != num_groups:
                    break
                row: list[KVCacheBlock] = []
                ok = True
                for suffix in suffixes:
                    blocks = cache.get(block_hash + suffix)
                    if blocks is None:
                        ok = False
                        break
                    if isinstance(blocks, KVCacheBlock):
                        if req_free and blocks.ref_cnt != (
                            (readers.get(id(blocks), 0) if readers else 0)
                            + (pending.get(id(blocks), 0) if pending else 0)
                        ):
                            ok = False
                            break
                        row.append(blocks)
                    else:
                        picked = None
                        if req_free:
                            for b in blocks.values():
                                if b.ref_cnt == (
                                    (readers.get(id(b), 0) if readers else 0)
                                    + (pending.get(id(b), 0) if pending else 0)
                                ):
                                    picked = b
                                    break
                        else:
                            picked = next(iter(blocks.values()))
                        if picked is None:
                            ok = False
                            break
                        row.append(picked)
                if not ok:
                    break
                for i in range(num_groups):
                    computed_blocks[i].append(row[i])
            if drop_eagle_block and computed_blocks[0]:
                for computed in computed_blocks:
                    computed.pop()
            while (
                block_size != alignment_tokens
                and len(computed_blocks[0]) * block_size % alignment_tokens != 0
            ):
                for computed in computed_blocks:
                    computed.pop()
            return computed_blocks

        for block_hash in itertools.islice(block_hashes, max_num_blocks):
            # block_hashes is a chain of block hashes. If a block hash is not
            # in the cached_block_hash_to_id, the following block hashes are
            # not computed yet for sure.
            if cached_block := block_pool.get_cached_block(
                block_hash, kv_cache_group_ids
            ):
                for computed, cached in zip(computed_blocks, cached_block):
                    computed.append(cached)
            else:
                break
        if drop_eagle_block and computed_blocks[0]:
            # Need to drop the last matched block if eagle is enabled.
            for computed in computed_blocks:
                computed.pop()
        while (
            block_size != alignment_tokens  # Faster for common case.
            and len(computed_blocks[0]) * block_size % alignment_tokens != 0
        ):
            for computed in computed_blocks:
                computed.pop()
        return computed_blocks

    def get_num_common_prefix_blocks(self, running_request_id: str) -> int:
        blocks = self.req_to_blocks[running_request_id]
        num_common_blocks = 0
        for block in blocks:
            if block.ref_cnt == len(self.req_to_blocks):
                num_common_blocks += 1
            else:
                break
        return num_common_blocks


class PartialResidencyManager(FullAttentionManager):
    """Full-attention manager with a partially resident logical block table.

    ``req_to_blocks`` remains the only mutable residency source: real
    ``KVCacheBlock`` objects denote local pages and a block with id
    ``REMOTE_PAGE_BLOCK_ID`` denotes a remote page. Rich residency metadata is
    derived from that table on demand.
    """

    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        *,
        unified_kv_policy: UnifiedKVGroupPolicy,
        residency_store: ResidencyStateStore | None = None,
        bundle_allocator: C4ABundleAllocator | None = None,
        **kwargs,
    ) -> None:
        if not isinstance(kv_cache_spec, FullAttentionSpec):
            raise ValueError(
                "PartialResidencyManager requires a FullAttentionSpec-compatible "
                f"cache spec, got {type(kv_cache_spec).__name__}."
            )
        if not unified_kv_policy.enabled:
            raise ValueError("PartialResidencyManager requires an enabled policy.")
        if unified_kv_policy.transfer_mode != "partial":
            raise ValueError(
                "PartialResidencyManager requires transfer_mode='partial'."
            )
        if (
            unified_kv_policy.warm_policy != "all"
            and not unified_kv_policy.dry_run
            and not unified_kv_policy.allow_remote_blocks
            and not unified_kv_policy.supports_remote_fetch
        ):
            raise RuntimeError(
                "Unified KV partial residency requires dry-run mode, remote "
                "block allowance, or remote-fetch capability."
            )

        super().__init__(kv_cache_spec, bundle_allocator=bundle_allocator, **kwargs)
        self.unified_kv_policy = unified_kv_policy
        from vllm.v1.unified_kv.config import get_unified_kv_config

        self._use_lazy_scheduler_residency = (
            residency_store is None
            and not _RESIDENCY_HISTORY
            and not _VERIFY_FULL_PROJECTION
            and get_unified_kv_config().page_placement == "worker"
        )
        self._lazy_residency_reqs: set[str] = set()
        self.residency_store = residency_store or ResidencyStateStore(
            record_history=_RESIDENCY_HISTORY
        )
        if bundle_allocator is None:
            if not isinstance(self.block_pool, BlockPoolNamespace):
                raise ValueError(
                    "PartialResidencyManager requires a namespace-local block pool."
                )
            if self.block_pool.namespace_id != unified_kv_policy.group_id:
                raise ValueError(
                    "PartialResidencyManager namespace must match its stable "
                    f"group id: {self.block_pool.namespace_id} != "
                    f"{unified_kv_policy.group_id}."
                )
        elif isinstance(self.block_pool, BlockPoolNamespace):
            # Bundle blocks must come from the one id space that the CSA
            # region shares with the main region; a namespace pool has its
            # own free list over the same ids and would alias their bytes.
            raise ValueError(
                "Bundle-allocated PartialResidencyManager requires the shared "
                "block pool, not a namespace-local pool."
            )
        # The namespace id stays the layer's stable group id even when the
        # physical pool is shared: it is the residency store's layer key.
        self.namespace_id = unified_kv_policy.group_id
        # Prefix caching is unsafe while the logical table can contain remote
        # sentinels. The namespace pool has no hash cache.
        self.enable_caching = False
        self._remote_block = KVCacheBlock(
            block_id=REMOTE_PAGE_BLOCK_ID,
            is_null=True,
        )
        self.req_to_prompt_logical_pages: dict[str, int] = {}
        self.req_to_static_warm_pages: dict[str, tuple[int, ...]] = {}
        self._req_static_warm_pages_np: dict[str, np.ndarray] = {}
        self._req_resident_blocks: dict[str, list[KVCacheBlock]] = {}
        self._req_block_ids_np: dict[str, np.ndarray] = {}
        self.req_to_protected_pages: dict[str, set[int]] = {}
        # Token-buffer blocks back no logical page, so they stay outside the
        # logical table. They are acquired right after the warm pages, which
        # gives every bundled CSA layer the same physical blocks.
        self.req_to_tokbuf_blocks: dict[str, list[KVCacheBlock]] = {}
        self.tokbuf_blocks_per_request = (
            unified_kv_policy.token_buffer_blocks if bundle_allocator is not None else 0
        )
        # Admission metadata is deliberately manager-local.  It is a CPU
        # projection only; block tables and the residency store remain the
        # source of truth for physical ownership and state transitions.
        self.req_to_probationary_pages: dict[str, set[int]] = {}
        self.page_frequency = _PageMetadataMap()
        self.page_last_access_step = _PageMetadataMap()
        self._pending_admission_results: deque[object] = deque()
        # Pending results per request id, so freeing a request with none skips
        # rebuilding the deque.
        self._pending_admission_counts: dict[object, int] = {}
        self._admission_results_by_identity: dict[tuple, AdmissionResult] = {}
        self._admission_identities_by_request: dict[str, list[tuple]] = {}
        self._committed_admission_results: set[AdmissionResult] = set()
        self._committed_admission_by_request: dict[str, set[AdmissionResult]] = {}
        self._admission_reconcile_rejections: dict[str, int] = {}

    def _materialize_lazy_residency(self, request_id: str | None = None) -> None:
        if not self._lazy_residency_reqs:
            return
        targets = (
            (request_id,)
            if request_id is not None and request_id in self._lazy_residency_reqs
            else tuple(self._lazy_residency_reqs)
            if request_id is None
            else ()
        )
        for rid in targets:
            self._lazy_residency_reqs.discard(rid)
            self._req_resident_blocks.pop(rid, None)
            self._req_block_ids_np.pop(rid, None)
            blocks = self.req_to_blocks.get(rid)
            if blocks is None:
                continue
            num_pages = len(blocks)
            self.req_to_protected_pages[rid] = {
                i for i, b in enumerate(blocks) if b.block_id != REMOTE_PAGE_BLOCK_ID
            }
            self.req_to_probationary_pages.setdefault(rid, set())
            self.page_frequency.init_pages(rid, range(num_pages), 0)
            self.page_last_access_step.init_pages(rid, range(num_pages), 0)
            self._sync_residency_projection(rid, blocks)

    def _record_admission_reconcile_rejection(self, reason: str) -> bool:
        self._admission_reconcile_rejections[reason] = (
            self._admission_reconcile_rejections.get(reason, 0) + 1
        )
        return False

    @property
    def admission_reconcile_rejections(self) -> dict[str, int]:
        return dict(self._admission_reconcile_rejections)

    @property
    def pending_admission_results(self) -> tuple[object, ...]:
        """Return validated worker admission results for diagnostics."""
        return tuple(self._pending_admission_results)

    def cache_admission_result(self, result: object) -> None:
        """Cache metadata without changing residency or block ownership."""
        if isinstance(result, AdmissionResult):
            existing = self._admission_results_by_identity.get(result.identity)
            if existing is not None:
                if existing != result:
                    return
                return
            self._admission_results_by_identity[result.identity] = result
            self._admission_identities_by_request.setdefault(
                result.identity[0], []
            ).append(result.identity)
        self._pending_admission_results.append(result)
        owner = getattr(result, "request_id", None)
        self._pending_admission_counts[owner] = (
            self._pending_admission_counts.get(owner, 0) + 1
        )

    def reconcile_staged_candidate(self, result: AdmissionResult) -> bool:
        """Reconcile one worker-retained page into scheduler-side STAGED state.

        The logical block table stays remote until a later install result is
        committed. Reconciliation is compare-and-swap based so duplicate
        metadata is harmless while conflicting or stale metadata is rejected.
        """
        if not isinstance(result, AdmissionResult):
            return self._record_admission_reconcile_rejection("invalid_result")
        if (
            result.action != "staging_only"
            or result.copy_completed
            or result.target_block_id is not None
            or result.namespace_id != self.namespace_id
            or any(
                value is not None
                for value in (
                    result.victim_logical_page_id,
                    result.victim_version,
                    result.victim_fetch_epoch,
                    result.victim_score,
                )
            )
        ):
            return self._record_admission_reconcile_rejection("invalid_shape")
        if result.staged_score is not None:
            try:
                if not math.isfinite(float(result.staged_score)):
                    return self._record_admission_reconcile_rejection("invalid_score")
            except (TypeError, ValueError, OverflowError):
                return self._record_admission_reconcile_rejection("invalid_score")

        blocks = self.req_to_blocks.get(result.request_id)
        if blocks is None or result.logical_page_id >= len(blocks):
            return self._record_admission_reconcile_rejection("missing_page")
        if blocks[result.logical_page_id].block_id != REMOTE_PAGE_BLOCK_ID:
            return self._record_admission_reconcile_rejection("page_not_remote")

        key = self._residency_key(
            result.request_id,
            result.logical_page_id,
            result.request_generation,
        )
        self._materialize_lazy_residency(result.request_id)
        record = self.residency_store.snapshot(key)
        if record is None:
            return self._record_admission_reconcile_rejection("missing_record")
        cached = self._admission_results_by_identity.get(result.identity)
        if cached is not None and cached != result:
            return self._record_admission_reconcile_rejection("cached_conflict")

        try:
            if record.state == PageResidencyState.STAGED:
                valid = (
                    record.version == result.staged_version
                    and record.fetch_epoch == result.fetch_epoch
                )
            elif record.state == PageResidencyState.FETCHING:
                valid = (
                    record.fetch_epoch == result.fetch_epoch
                    and record.version + 1 == result.staged_version
                )
                if valid:
                    self.residency_store.transition(
                        key,
                        PageResidencyState.FETCHING,
                        PageResidencyState.STAGED,
                        expected_epoch=result.fetch_epoch,
                        reason="admission_reconcile",
                    )
            elif record.state == PageResidencyState.REMOTE:
                valid = record.version + 2 == result.staged_version
                if valid:
                    # The scheduler does not own the worker arena slot. A
                    # stable placeholder is sufficient for the scheduler-side
                    # residency record; the worker command resolves the real
                    # retained slot by request/page/epoch.
                    self.residency_store.transition(
                        key,
                        PageResidencyState.REMOTE,
                        PageResidencyState.FETCHING,
                        staging_slot=result.logical_page_id,
                        fetch_epoch=result.fetch_epoch,
                        reason="admission_reconcile",
                    )
                    self.residency_store.transition(
                        key,
                        PageResidencyState.FETCHING,
                        PageResidencyState.STAGED,
                        expected_epoch=result.fetch_epoch,
                        reason="admission_reconcile",
                    )
            else:
                valid = False
        except (ResidencyTransitionError, TypeError, ValueError):
            return self._record_admission_reconcile_rejection("transition_error")

        if not valid:
            return self._record_admission_reconcile_rejection("version_epoch_mismatch")
        self.cache_admission_result(result)
        return True

    def cleanup_staged_admission(
        self, request_id: str, request_generation: int | None = None
    ) -> None:
        """Return scheduler-side in-flight staging records before request free."""
        if request_id in self._lazy_residency_reqs:
            return
        for record in self.residency_store.snapshot_request_in_states(
            self.namespace_id, request_id, _IN_FLIGHT_STATES
        ):
            if (
                request_generation is not None
                and record.key.request_generation != request_generation
            ):
                continue
            try:
                self.residency_store.transition(
                    record.key,
                    record.state,
                    PageResidencyState.REMOTE,
                    expected_epoch=record.fetch_epoch,
                    reason="admission_cleanup",
                )
            except (ResidencyTransitionError, TypeError, ValueError):
                continue

    # Compatibility spellings for callers that refer to the operation as
    # releasing or cleaning up retained staging.
    release_staged_admission = cleanup_staged_admission
    cleanup_staged_candidates = cleanup_staged_admission

    def commit_admission_result(self, result: AdmissionResult) -> bool:
        """Commit one scheduler-authoritative completed page admission.

        Staging-only results are retained for diagnostics but never alter the
        block table.  Free-target installation validates the staged record and
        target reservation before touching either the block pool or residency
        store. Victim replacement remains disabled until scratch-backed
        transaction rollback is available.
        """
        if not isinstance(result, AdmissionResult):
            return False
        if result.action == "staging_only":
            self.cache_admission_result(result)
            return False
        if result in self._committed_admission_results:
            return True
        cached = self._admission_results_by_identity.get(result.identity)
        if (
            cached is not None
            and cached != result
            and not (cached.action == "staging_only" and result.action == "install")
        ):
            return False
        if result.namespace_id != self.namespace_id or not result.copy_completed:
            return False
        if (
            result.victim_logical_page_id is not None
            or result.victim_version is not None
            or result.victim_fetch_epoch is not None
            or result.victim_score is not None
        ):
            return False
        target_id = result.target_block_id
        if target_id is None or target_id < 0:
            return False
        if result.staged_score is not None:
            try:
                if not math.isfinite(float(result.staged_score)):
                    return False
            except (TypeError, ValueError, OverflowError):
                return False

        plan = AdmissionPlan(
            staged_key=self._residency_key(
                result.request_id,
                result.logical_page_id,
                result.request_generation,
            ),
            action="install",
            target_block_id=target_id,
            expected_staged_version=result.staged_version,
            expected_staged_epoch=result.fetch_epoch,
            staged_score=result.staged_score,
        )
        try:
            if not self.validate_admission_plan(plan):
                return False
        except (ResidencyTransitionError, TypeError, ValueError, KeyError):
            return False

        key = plan.staged_key
        self._materialize_lazy_residency(result.request_id)
        blocks = self.req_to_blocks.get(result.request_id)
        if blocks is None or result.logical_page_id >= len(blocks):
            return False
        record = self.residency_store.snapshot(key)
        if record is None or record.state != PageResidencyState.STAGED:
            return False
        if record.version != result.staged_version:
            return False
        if record.fetch_epoch != result.fetch_epoch:
            return False
        if blocks[result.logical_page_id].block_id != REMOTE_PAGE_BLOCK_ID:
            return False
        if result.logical_page_id in self.req_to_protected_pages.get(
            result.request_id, ()
        ):
            return False
        if target_id >= len(self.block_pool.blocks):
            return False
        target_block = self.block_pool.blocks[target_id]
        if target_block.block_id != target_id:
            return False
        if target_block.is_null or target_block.ref_cnt != 0:
            return False

        try:
            # ``touch`` is the normal BlockPool reservation path.  Keeping the
            # block object (rather than writing an integer ID) preserves pool
            # ownership and free-queue accounting.
            self.block_pool.touch([target_block])
            try:
                self.residency_store.transition(
                    key,
                    PageResidencyState.STAGED,
                    PageResidencyState.LOCAL_READY,
                    expected_epoch=result.fetch_epoch,
                    local_block_id=target_id,
                    reason="admission_commit",
                )
            except Exception:
                self.block_pool.free_blocks([target_block])
                return False
            blocks[result.logical_page_id] = target_block
            self.req_to_probationary_pages.setdefault(result.request_id, set()).add(
                result.logical_page_id
            )
            metadata_key = (result.request_id, result.logical_page_id)
            self.page_frequency[metadata_key] = (
                self.page_frequency.get(metadata_key, 0) + 1
            )
            self.page_last_access_step[metadata_key] = result.worker_step
        except (TypeError, ValueError, ResidencyTransitionError):
            return False

        self.cache_admission_result(result)
        self._committed_admission_results.add(result)
        self._committed_admission_by_request.setdefault(result.request_id, set()).add(
            result
        )
        return True

    def _residency_key(
        self,
        request_id: str,
        logical_page_id: int,
        request_generation: int = 0,
    ) -> ResidencyKey:
        return ResidencyKey(
            self.namespace_id,
            request_id,
            logical_page_id,
            request_generation,
        )

    def _record_remote_page(self, request_id: str, logical_page_id: int) -> None:
        key = self._residency_key(request_id, logical_page_id)
        try:
            # Covers both "absent" and "already REMOTE" in one locked store
            # call; only other states fall through to the explicit check.
            self.residency_store.ensure_remote(key, reason="manager_remote")
            return
        except ResidencyTransitionError:
            record = self.residency_store.snapshot(key)
            if record is None:
                # ensure_remote cannot lose a race under the store lock.
                raise
        if record.state not in (
            PageResidencyState.REMOTE,
            PageResidencyState.FETCHING,
            PageResidencyState.STAGED,
        ):
            raise ResidencyTransitionError(
                f"Residency state for remote page {key!r} is {record.state.name}"
            )

    def _record_local_page(
        self, request_id: str, logical_page_id: int, block_id: int
    ) -> None:
        if block_id == REMOTE_PAGE_BLOCK_ID:
            raise ValueError("local residency cannot use the remote sentinel")
        key = self._residency_key(request_id, logical_page_id)
        try:
            # Absent pages are the steady-state decode case: create the
            # LOCAL_READY record without a prior snapshot round trip.
            self.residency_store.initialize_local(key, block_id, reason="manager_local")
            return
        except ResidencyTransitionError:
            record = self.residency_store.snapshot(key)
            if record is None:
                raise
        if record.local_block_id is not None and record.local_block_id != block_id:
            raise ResidencyTransitionError(
                f"Residency block mismatch for {key!r}: "
                f"store={record.local_block_id}, table={block_id}"
            )
        if record.state == PageResidencyState.REMOTE:
            self.residency_store.transition(
                key,
                PageResidencyState.REMOTE,
                PageResidencyState.LOCAL_READY,
                local_block_id=block_id,
                reason="manager_local",
            )
        elif record.state == PageResidencyState.EVICTING:
            self.residency_store.transition(
                key,
                PageResidencyState.EVICTING,
                PageResidencyState.LOCAL_READY,
                local_block_id=block_id,
                reason="manager_local",
            )
        elif record.state != PageResidencyState.LOCAL_READY:
            raise ResidencyTransitionError(
                f"Cannot make {key!r} local from {record.state.name}"
            )

    def _sync_residency_projection(
        self,
        request_id: str,
        blocks: Sequence[KVCacheBlock],
        *,
        start_page: int = 0,
    ) -> None:
        """Project block-table pages into the residency store.

        Every other mutation path (warm install/release, staged admission,
        replacement commit/rollback, request free) maintains the store
        directly, so callers pass ``start_page`` to project only the segment
        they changed; a decode step then costs one or two pages per request
        instead of a full re-projection. ``_VERIFY_FULL_PROJECTION`` restores
        the legacy whole-table re-projection as a continuous invariant check.
        """
        if _VERIFY_FULL_PROJECTION:
            start_page = 0
        if start_page >= len(blocks):
            return
        # Pages without a record (a new request, or a grown table) are created
        # in one store call; pages that already have one are reconciled below.
        existing = self.residency_store.initialize_absent_pages(
            self.namespace_id,
            request_id,
            [block.block_id for block in blocks[start_page:]],
            start_page=start_page,
            remote_reason="manager_remote",
            local_reason="manager_local",
        )
        for logical_page_id in existing:
            block = blocks[logical_page_id]
            if block.block_id == REMOTE_PAGE_BLOCK_ID:
                self._record_remote_page(request_id, logical_page_id)
            else:
                self._record_local_page(request_id, logical_page_id, block.block_id)

    def set_static_warm_pages(
        self,
        request_id: str,
        warm_page_ids: Sequence[int],
        *,
        logical_page_count: int,
        warm_page_ids_np: np.ndarray | None = None,
    ) -> None:
        """Install the producer-selected warm set before request allocation."""
        if warm_page_ids_np is not None:
            p_arr = warm_page_ids_np
            if p_arr.size > 1 and bool((p_arr[1:] <= p_arr[:-1]).any()):
                raise ValueError("Static warm pages must be unique and sorted.")
            if p_arr.size > 0 and (
                int(p_arr[0]) < 0 or int(p_arr[-1]) >= logical_page_count
            ):
                raise ValueError("Static warm page exceeds the logical page range.")
            existing_np = self._req_static_warm_pages_np.get(request_id)
            if existing_np is not None:
                if not np.array_equal(existing_np, p_arr):
                    raise ValueError(
                        f"Request {request_id!r} already has a different warm set."
                    )
                self.req_to_prompt_logical_pages[request_id] = logical_page_count
                return
            self._req_static_warm_pages_np[request_id] = p_arr
            pages = (
                warm_page_ids
                if type(warm_page_ids) is tuple
                else warm_page_ids
                if type(warm_page_ids) is list
                else tuple(warm_page_ids)
            )
            existing = self.req_to_static_warm_pages.get(request_id)
            if existing is not None and len(existing) != len(pages):
                raise ValueError(
                    f"Request {request_id!r} already has a different warm set."
                )
            self.req_to_static_warm_pages[request_id] = pages  # type: ignore[assignment]
            self.req_to_prompt_logical_pages[request_id] = logical_page_count
            return

        pages = warm_page_ids if type(warm_page_ids) is tuple else tuple(warm_page_ids)
        if len(pages) >= 64:
            p_arr = np.asarray(pages, dtype=np.int64)
            if bool((p_arr[1:] <= p_arr[:-1]).any()):
                raise ValueError("Static warm pages must be unique and sorted.")
        elif len(pages) > 1 and any(a >= b for a, b in itertools.pairwise(pages)):
            raise ValueError("Static warm pages must be unique and sorted.")
        if pages and (pages[0] < 0 or pages[-1] >= logical_page_count):
            raise ValueError("Static warm page exceeds the logical page range.")
        existing = self.req_to_static_warm_pages.get(request_id)
        if existing is not None and existing != pages:
            raise ValueError(
                f"Request {request_id!r} already has a different warm set."
            )
        self.req_to_static_warm_pages[request_id] = pages
        self.req_to_prompt_logical_pages[request_id] = logical_page_count

    def _select_warm_pages(
        self,
        request_id: str,
        num_pages: int,
    ) -> list[int]:
        if request_id in self.req_to_static_warm_pages:
            pages = self.req_to_static_warm_pages[request_id]
            expected_pages = self.req_to_prompt_logical_pages[request_id]
            if expected_pages != num_pages:
                # num_pages comes from the scheduler's computed-token count,
                # which preemption resets to 0 while this static handoff
                # contract survives. Log the contract before failing so the
                # trace shows which request lost its pages and how many.
                logger.error(
                    "ukv-preempt warm_mismatch: req=%s expected_pages=%d "
                    "num_pages=%d warm_set_size=%d",
                    request_id,
                    expected_pages,
                    num_pages,
                    len(pages),
                )
                raise ValueError(
                    "Static warm handoff logical page count mismatch for "
                    f"{request_id!r}: {expected_pages} != {num_pages}."
                )
            return list(pages)
        return select_warm_pages(
            num_pages,
            policy=self.unified_kv_policy.warm_policy,
            page_budget=self.unified_kv_policy.local_page_budget,
            page_ratio=self.unified_kv_policy.local_page_ratio,
            stride=self.unified_kv_policy.stride,
        )

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
    ) -> int:
        del num_tokens_main_model, apply_admission_cap
        if new_computed_blocks:
            raise ValueError(
                "Prefix-cache hits are disabled for partial Unified KV groups."
            )

        num_required_pages = cdiv(num_tokens, self.block_size)
        if request_id in self.req_to_blocks:
            return max(
                num_required_pages - len(self.req_to_blocks[request_id]),
                0,
            )

        num_computed_pages = min(
            cdiv(total_computed_tokens, self.block_size),
            num_required_pages,
        )
        num_warm_pages = len(self._select_warm_pages(request_id, num_computed_pages))
        num_tokbuf_blocks = (
            self.tokbuf_blocks_per_request if num_computed_pages > 0 else 0
        )
        return (
            num_warm_pages
            + num_tokbuf_blocks
            + max(num_required_pages - num_computed_pages, 0)
        )

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        if new_computed_blocks:
            raise ValueError(
                "Prefix-cache hits are disabled for partial Unified KV groups."
            )
        req_blocks = self.req_to_blocks[request_id]
        assert not req_blocks
        total_computed_tokens = num_local_computed_tokens + num_external_computed_tokens
        logical_page_count = cdiv(
            total_computed_tokens,
            self.block_size,
        )
        expected_page_count = self.req_to_prompt_logical_pages.get(request_id)
        if (
            expected_page_count is not None
            and expected_page_count != logical_page_count
        ):
            raise ValueError(
                "Static warm handoff logical page count mismatch for "
                f"{request_id!r}: {expected_page_count} != "
                f"{logical_page_count}."
            )
        self.req_to_prompt_logical_pages[request_id] = logical_page_count
        self.num_cached_block[request_id] = 0

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        total_computed_tokens = num_local_computed_tokens + num_external_computed_tokens
        num_logical_pages = cdiv(total_computed_tokens, self.block_size)
        if num_logical_pages <= 0:
            return

        req_blocks = self.req_to_blocks[request_id]
        assert not req_blocks
        warm_page_ids = self._select_warm_pages(request_id, num_logical_pages)
        allocated_blocks = self._acquire_blocks(request_id, len(warm_page_ids))
        req_blocks.extend([self._remote_block] * num_logical_pages)
        for logical_page_id, block in zip(warm_page_ids, allocated_blocks):
            req_blocks[logical_page_id] = block
        if self.tokbuf_blocks_per_request > 0:
            self.req_to_tokbuf_blocks[request_id] = self._acquire_blocks(
                request_id, self.tokbuf_blocks_per_request
            )

        self.req_to_prompt_logical_pages[request_id] = num_logical_pages
        if self._use_lazy_scheduler_residency:
            self._lazy_residency_reqs.add(request_id)
            self._req_resident_blocks[request_id] = list(allocated_blocks)
            if num_logical_pages >= 32:
                wp_np = self._req_static_warm_pages_np.get(request_id)
                if wp_np is None or wp_np.size != len(warm_page_ids):
                    wp_np = np.asarray(warm_page_ids, dtype=np.int32)
                arr = np.full(
                    num_logical_pages, REMOTE_PAGE_BLOCK_ID, dtype=np.int32
                )
                arr[wp_np] = np.fromiter(
                    (b.block_id for b in allocated_blocks),
                    dtype=np.int32,
                    count=len(allocated_blocks),
                )
                arr.setflags(write=False)
                self._req_block_ids_np[request_id] = arr
        else:
            self.req_to_protected_pages[request_id] = set(warm_page_ids)
            self.req_to_probationary_pages.setdefault(request_id, set())
            self.page_frequency.init_pages(request_id, range(num_logical_pages), 0)
            self.page_last_access_step.init_pages(
                request_id, range(num_logical_pages), 0
            )
            self._sync_residency_projection(request_id, req_blocks)
        self.new_block_ids.extend(block.block_id for block in allocated_blocks)

    def install_bulk_external_blocks(
        self,
        request_id: str,
        num_logical_pages: int,
        allocated_blocks: list[KVCacheBlock],
        tokbuf_blocks: list[KVCacheBlock] | None,
        alloc_ids_np: np.ndarray,
        alloc_ids_list: list[int],
    ) -> None:
        """Install pre-acquired bulk bundle blocks for one lazy partial layer."""
        req_blocks = self.req_to_blocks[request_id]
        assert not req_blocks
        warm_page_ids = self.req_to_static_warm_pages[request_id]
        new_table = [self._remote_block] * num_logical_pages
        for logical_page_id, block in zip(warm_page_ids, allocated_blocks):
            new_table[logical_page_id] = block
        self.req_to_blocks[request_id] = new_table
        if tokbuf_blocks:
            self.req_to_tokbuf_blocks[request_id] = list(tokbuf_blocks)
        self.req_to_prompt_logical_pages[request_id] = num_logical_pages
        self._lazy_residency_reqs.add(request_id)
        self._req_resident_blocks[request_id] = list(allocated_blocks)
        if num_logical_pages >= 32:
            wp_np = self._req_static_warm_pages_np.get(request_id)
            if wp_np is None or wp_np.size != len(warm_page_ids):
                wp_np = np.asarray(warm_page_ids, dtype=np.int32)
            arr = np.full(
                num_logical_pages, REMOTE_PAGE_BLOCK_ID, dtype=np.int32
            )
            arr[wp_np] = alloc_ids_np
            arr.setflags(write=False)
            self._req_block_ids_np[request_id] = arr
        self.new_block_ids.extend(alloc_ids_list)

    def allocate_new_blocks(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
    ) -> list[KVCacheBlock]:
        del num_tokens_main_model
        req_blocks = self.req_to_blocks[request_id]
        self.req_to_prompt_logical_pages.setdefault(request_id, 0)
        self.num_cached_block.setdefault(request_id, 0)
        num_required_pages = cdiv(num_tokens, self.block_size)
        num_new_pages = num_required_pages - len(req_blocks)
        if num_new_pages <= 0:
            # Steady-state decode: the block table did not grow, and every
            # other mutation path maintains the residency store directly, so
            # there is nothing to project. Verification mode re-projects the
            # whole table as a continuous invariant check.
            if _VERIFY_FULL_PROJECTION:
                self._sync_residency_projection(request_id, req_blocks)
            return []

        first_new_page = len(req_blocks)
        new_blocks = self._acquire_blocks(request_id, num_new_pages)
        req_blocks.extend(new_blocks)
        resident = self._req_resident_blocks.get(request_id)
        if resident is not None:
            resident.extend(new_blocks)
        prev_np = self._req_block_ids_np.get(request_id)
        if prev_np is not None:
            if prev_np.size == first_new_page:
                new_ids = np.fromiter(
                    (b.block_id for b in new_blocks),
                    dtype=np.int32,
                    count=len(new_blocks),
                )
                merged = np.concatenate((prev_np, new_ids))
                merged.setflags(write=False)
                self._req_block_ids_np[request_id] = merged
            else:
                self._req_block_ids_np.pop(request_id, None)
        if self._use_lazy_scheduler_residency and (
            first_new_page == 0 or request_id in self._lazy_residency_reqs
        ):
            self._lazy_residency_reqs.add(request_id)
        else:
            self._req_resident_blocks.pop(request_id, None)
            self._req_block_ids_np.pop(request_id, None)
            self.req_to_protected_pages.setdefault(request_id, set()).update(
                range(first_new_page, first_new_page + num_new_pages)
            )
            self.req_to_probationary_pages.setdefault(request_id, set())
            new_pages = range(first_new_page, first_new_page + num_new_pages)
            self.page_frequency.init_pages(request_id, new_pages, 0)
            self.page_last_access_step.init_pages(request_id, new_pages, 0)
            # Only the appended segment is new; earlier pages were already
            # projected (or are maintained directly by their mutation paths).
            self._sync_residency_projection(
                request_id, req_blocks, start_page=first_new_page
            )
        self.new_block_ids.extend(block.block_id for block in new_blocks)
        return new_blocks

    def get_tokbuf_block_ids(self, request_id: str) -> list[int] | None:
        """Return the request's token-buffer block ids, if it holds any."""
        blocks = self.req_to_tokbuf_blocks.get(request_id)
        return None if not blocks else [block.block_id for block in blocks]

    def get_local_blocks_by_logical_page(
        self,
        request_id: str,
    ) -> dict[int, int]:
        """Return the local physical mapping without exposing sentinels."""
        return {
            logical_page_id: block.block_id
            for logical_page_id, block in enumerate(
                self.req_to_blocks.get(request_id, ())
            )
            if block.block_id != REMOTE_PAGE_BLOCK_ID
        }

    def release_logical_pages(
        self,
        request_id: str,
        logical_page_ids: Sequence[int],
    ) -> list[KVCacheBlock]:
        """Release producer-owned warm pages and keep remote sentinels valid."""
        self._materialize_lazy_residency(request_id)
        page_ids = self.validate_logical_page_release(request_id, logical_page_ids)
        blocks = self.req_to_blocks[request_id]

        released: list[KVCacheBlock] = []
        for page_id in page_ids:
            block = blocks[page_id]
            released.append(block)
            blocks[page_id] = self._remote_block
            self.req_to_protected_pages.get(request_id, set()).discard(page_id)
            self.req_to_probationary_pages.get(request_id, set()).discard(page_id)
            key = self._residency_key(request_id, page_id)
            self.residency_store.transition(
                key,
                PageResidencyState.LOCAL_READY,
                PageResidencyState.EVICTING,
                local_block_id=block.block_id,
                reason="warm_release_prepare",
            )
            self.residency_store.transition(
                key,
                PageResidencyState.EVICTING,
                PageResidencyState.REMOTE,
                reason="warm_release",
            )
        self._release_blocks(request_id, released)
        return released

    def validate_logical_page_release(
        self,
        request_id: str,
        logical_page_ids: Sequence[int],
    ) -> tuple[int, ...]:
        """Validate a producer warm-page release without changing state."""
        page_ids = super().validate_logical_page_release(request_id, logical_page_ids)
        blocks = self.req_to_blocks[request_id]
        if any(
            blocks[page_id].block_id == REMOTE_PAGE_BLOCK_ID for page_id in page_ids
        ):
            raise ValueError("logical page is already released or null")
        return page_ids

    def get_protected_pages(self, request_id: str) -> frozenset[int]:
        """Return pages that static allocation must not evict."""
        self._materialize_lazy_residency(request_id)
        return frozenset(self.req_to_protected_pages.get(request_id, ()))

    def mark_probationary_pages(
        self, request_id: str, logical_page_ids: Sequence[int]
    ) -> None:
        """Record runtime pages eligible for CPU-only admission eviction."""
        self._materialize_lazy_residency(request_id)
        blocks = self.req_to_blocks.get(request_id, ())
        protected = self.req_to_protected_pages.get(request_id, set())
        pages = self.req_to_probationary_pages.setdefault(request_id, set())
        for logical_page_id in logical_page_ids:
            page_id = int(logical_page_id)
            if page_id < 0 or page_id >= len(blocks):
                raise ValueError(f"logical page {page_id} is outside the block table")
            if page_id in protected:
                raise ValueError(f"protected page {page_id} cannot be probationary")
            if blocks[page_id].block_id == REMOTE_PAGE_BLOCK_ID:
                raise ValueError(f"remote page {page_id} cannot be probationary")
            pages.add(page_id)

    def promote_probationary_page(
        self,
        request_id: str,
        logical_page_id: int,
        *,
        protected_budget: int | None = None,
    ) -> None:
        """Promote a local probationary page and demote excess protected pages."""
        self._materialize_lazy_residency(request_id)
        blocks = self.req_to_blocks.get(request_id)
        if blocks is None or logical_page_id < 0 or logical_page_id >= len(blocks):
            raise ValueError(
                f"logical page {logical_page_id} is outside the block table"
            )
        if blocks[logical_page_id].block_id == REMOTE_PAGE_BLOCK_ID:
            raise ValueError(f"remote page {logical_page_id} cannot be promoted")
        probationary = self.req_to_probationary_pages.setdefault(request_id, set())
        if logical_page_id not in probationary:
            return
        protected = self.req_to_protected_pages.setdefault(request_id, set())
        protected.add(logical_page_id)
        probationary.discard(logical_page_id)
        budget = len(protected) if protected_budget is None else int(protected_budget)
        if budget < 0:
            raise ValueError(f"protected_budget must be non-negative, got {budget}.")
        while len(protected) > budget:
            victim = min(
                protected,
                key=lambda page_id: (
                    self.page_last_access_step.get((request_id, page_id), 0),
                    page_id,
                ),
            )
            protected.remove(victim)
            if victim != logical_page_id:
                probationary.add(victim)

    def demote_protected_page(self, request_id: str, logical_page_id: int) -> None:
        """Demote one local protected page into probationary state."""
        self._materialize_lazy_residency(request_id)
        protected = self.req_to_protected_pages.get(request_id, set())
        if logical_page_id not in protected:
            return
        protected.remove(logical_page_id)
        if (
            request_id in self.req_to_blocks
            and self.req_to_blocks[request_id][logical_page_id].block_id
            != REMOTE_PAGE_BLOCK_ID
        ):
            self.req_to_probationary_pages.setdefault(request_id, set()).add(
                logical_page_id
            )

    def commit_replacement_transaction(
        self,
        transaction: ReplacementTransaction,
        *,
        pinned_pages: Sequence[ResidencyKey] = (),
        selected_pages: Sequence[ResidencyKey] = (),
    ) -> ReplacementCommitResult:
        """Commit a copied victim replacement on the scheduler side.

        The worker owns byte movement and scratch.  This method owns only the
        block-table and residency commit, and returns a snapshot that can be
        passed to :meth:`rollback_replacement_transaction` if a later
        scheduler-side operation rejects the transaction.
        """
        if transaction.phase != ReplacementPhase.COPIED:
            raise ResidencyTransitionError(
                "replacement commit requires a COPIED transaction"
            )
        key = transaction.key
        self._materialize_lazy_residency(key.staged_key.request_id)
        self._materialize_lazy_residency(key.victim_key.request_id)
        staged = self.residency_store.snapshot(key.staged_key)
        victim = self.residency_store.snapshot(key.victim_key)
        if staged is None or victim is None:
            raise ResidencyTransitionError("replacement residency record missing")
        if not validate_replacement_cas(
            key,
            staged,
            victim,
            victim_probationary=key.victim_key.logical_page_id
            in self.req_to_probationary_pages.get(key.victim_key.request_id, ()),
            victim_protected=key.victim_key.logical_page_id
            in self.req_to_protected_pages.get(key.victim_key.request_id, ()),
            victim_pinned=key.victim_key in set(pinned_pages),
            victim_selected=key.victim_key in set(selected_pages),
        ):
            raise ResidencyTransitionError("replacement CAS validation failed")

        staged_blocks = self.req_to_blocks.get(key.staged_key.request_id)
        victim_blocks = self.req_to_blocks.get(key.victim_key.request_id)
        if staged_blocks is None or victim_blocks is None:
            raise ResidencyTransitionError("replacement block table is missing")
        staged_block = staged_blocks[key.staged_key.logical_page_id]
        victim_block = victim_blocks[key.victim_key.logical_page_id]
        if staged_block.block_id != REMOTE_PAGE_BLOCK_ID:
            raise ResidencyTransitionError("staged page is not remote")
        if victim_block.block_id != key.target_block_id:
            raise ResidencyTransitionError("victim block table changed")

        staged_protected = (
            key.staged_key.logical_page_id
            in self.req_to_protected_pages.get(key.staged_key.request_id, ())
        )
        staged_probationary = (
            key.staged_key.logical_page_id
            in self.req_to_probationary_pages.get(key.staged_key.request_id, ())
        )
        victim_protected = (
            key.victim_key.logical_page_id
            in self.req_to_protected_pages.get(key.victim_key.request_id, ())
        )
        victim_probationary = (
            key.victim_key.logical_page_id
            in self.req_to_probationary_pages.get(key.victim_key.request_id, ())
        )
        snapshot = ReplacementStateSnapshot(
            staged_record=staged,
            victim_record=victim,
            staged_block=staged_block,
            victim_block=victim_block,
            staged_protected=staged_protected,
            staged_probationary=staged_probationary,
            victim_protected=victim_protected,
            victim_probationary=victim_probationary,
        )
        try:
            self.residency_store.transition(
                key.victim_key,
                PageResidencyState.LOCAL_READY,
                PageResidencyState.EVICTING,
                expected_epoch=key.victim_fetch_epoch,
                local_block_id=key.target_block_id,
                reason="replacement_prepare_commit",
            )
            self.residency_store.transition(
                key.staged_key,
                PageResidencyState.STAGED,
                PageResidencyState.LOCAL_READY,
                expected_epoch=key.staged_fetch_epoch,
                local_block_id=key.target_block_id,
                reason="replacement_commit",
            )
            staged_blocks[key.staged_key.logical_page_id] = victim_block
            victim_blocks[key.victim_key.logical_page_id] = self._remote_block
            self.residency_store.transition(
                key.victim_key,
                PageResidencyState.EVICTING,
                PageResidencyState.REMOTE,
                reason="replacement_commit",
            )
            self.req_to_probationary_pages.setdefault(
                key.staged_key.request_id, set()
            ).add(key.staged_key.logical_page_id)
            self.req_to_probationary_pages.setdefault(
                key.victim_key.request_id, set()
            ).discard(key.victim_key.logical_page_id)
        except Exception:
            self.rollback_replacement_transaction(transaction, snapshot)
            raise
        return ReplacementCommitResult(key, snapshot)

    def rollback_replacement_transaction(
        self,
        transaction: ReplacementTransaction,
        snapshot: ReplacementStateSnapshot,
    ) -> bool:
        """Restore scheduler mappings and residency after replacement failure."""
        if transaction.phase != ReplacementPhase.ABORTED:
            transaction.abort("scheduler rollback")
        staged_blocks = self.req_to_blocks.get(snapshot.staged_record.key.request_id)
        victim_blocks = self.req_to_blocks.get(snapshot.victim_record.key.request_id)
        if staged_blocks is None or victim_blocks is None:
            return False
        staged_blocks[snapshot.staged_record.key.logical_page_id] = (
            snapshot.staged_block
        )
        victim_blocks[snapshot.victim_record.key.logical_page_id] = (
            snapshot.victim_block
        )
        self.residency_store.restore_snapshot(
            {
                snapshot.staged_record.key: snapshot.staged_record,
                snapshot.victim_record.key: snapshot.victim_record,
            },
            reason="replacement_rollback",
        )
        for request_id, page_id, protected, probationary in (
            (
                snapshot.staged_record.key.request_id,
                snapshot.staged_record.key.logical_page_id,
                snapshot.staged_protected,
                snapshot.staged_probationary,
            ),
            (
                snapshot.victim_record.key.request_id,
                snapshot.victim_record.key.logical_page_id,
                snapshot.victim_protected,
                snapshot.victim_probationary,
            ),
        ):
            self.req_to_protected_pages.setdefault(request_id, set()).discard(page_id)
            self.req_to_probationary_pages.setdefault(request_id, set()).discard(
                page_id
            )
            if protected:
                self.req_to_protected_pages[request_id].add(page_id)
            if probationary:
                self.req_to_probationary_pages[request_id].add(page_id)
        return True

    @staticmethod
    def finalize_replacement_transaction(
        transaction: ReplacementTransaction,
    ) -> bool:
        """Mark a scheduler-committed transaction terminal."""
        return transaction.finalize()

    def record_page_access(
        self,
        request_id: str,
        logical_page_ids: Sequence[int],
        *,
        access_step: int,
    ) -> None:
        """Update manager-local frequency and recency metadata only."""
        for logical_page_id in logical_page_ids:
            key = (request_id, int(logical_page_id))
            self.page_frequency[key] = self.page_frequency.get(key, 0) + 1
            self.page_last_access_step[key] = int(access_step)

    def _validate_admission_projection(
        self, request_generation: int | None = None
    ) -> dict[ResidencyKey, ResidencyRecord]:
        """Validate records for one generation against the manager block table."""
        self._materialize_lazy_residency()
        records = self.residency_store.snapshot()
        if not isinstance(records, dict):
            raise ResidencyTransitionError("invalid residency snapshot")
        namespace_records = {
            key: record
            for key, record in records.items()
            if key.namespace_id == self.namespace_id
        }
        request_ids = set(self.req_to_blocks)
        request_ids.update(key.request_id for key in namespace_records)
        by_key: dict[ResidencyKey, ResidencyRecord] = {}
        for request_id in request_ids:
            blocks = self.req_to_blocks.get(request_id, ())
            request_records = self.residency_store.snapshot_request(
                self.namespace_id, request_id
            )
            if request_generation is not None:
                request_records = tuple(
                    record
                    for record in request_records
                    if record.key.request_generation == request_generation
                )
            if len(request_records) != len(blocks):
                raise ResidencyTransitionError(
                    f"Residency snapshot length mismatch for {request_id!r}: "
                    f"{len(request_records)} != {len(blocks)}"
                )
            for record in request_records:
                page_id = record.key.logical_page_id
                if page_id < 0 or page_id >= len(blocks):
                    raise ResidencyTransitionError(
                        f"Residency page {record.key!r} is outside the block table"
                    )
                table_block_id = blocks[page_id].block_id
                local_state = record.state in (
                    PageResidencyState.LOCAL_READY,
                    PageResidencyState.EVICTING,
                )
                if local_state:
                    matches = record.local_block_id == table_block_id
                else:
                    matches = (
                        record.local_block_id is None
                        and table_block_id == REMOTE_PAGE_BLOCK_ID
                    )
                if not matches:
                    raise ResidencyTransitionError(
                        f"Residency block mismatch for {record.key!r}: "
                        f"store={record.local_block_id}, table={table_block_id}"
                    )
                by_key[record.key] = record
        return by_key

    def _admission_candidate(
        self,
        record,
        *,
        pinned: bool,
        score: float | None = None,
    ) -> AdmissionCandidate:
        request_id = record.key.request_id
        page_id = record.key.logical_page_id
        return AdmissionCandidate(
            key=record.key,
            state=record.state,
            local_block_id=record.local_block_id,
            score=(
                float(score)
                if score is not None
                else float(self.page_frequency.get((request_id, page_id), 0))
            ),
            frequency=self.page_frequency.get((request_id, page_id), 0),
            last_access_step=self.page_last_access_step.get((request_id, page_id), 0),
            protected=page_id in self.req_to_protected_pages.get(request_id, ()),
            pinned=pinned,
            probationary=page_id in self.req_to_probationary_pages.get(request_id, ()),
            version=record.version,
            fetch_epoch=record.fetch_epoch,
        )

    def plan_staged_admission(
        self,
        request_id: str,
        logical_page_id: int,
        *,
        score: float = 0.0,
        selected_pages: Sequence[int | ResidencyKey] = (),
        pinned_pages: Sequence[int | ResidencyKey] = (),
        selected_keys: Sequence[ResidencyKey] = (),
        expected_version: int | None = None,
        expected_epoch: int | None = None,
        excluded_block_ids: Sequence[int] = (),
        request_generation: int = 0,
    ) -> AdmissionPlan:
        """Plan staged-page admission without mutating manager or GPU state."""
        by_key = self._validate_admission_projection(request_generation)
        staged_key = self._residency_key(
            request_id, int(logical_page_id), request_generation
        )
        staged_record = by_key.get(staged_key)
        if staged_record is None:
            raise ResidencyTransitionError(f"no residency record for {staged_key!r}")
        if staged_record.state != PageResidencyState.STAGED:
            raise ResidencyTransitionError(
                f"admission source {staged_key!r} is {staged_record.state.name}"
            )
        if expected_version is not None and staged_record.version != expected_version:
            raise ResidencyTransitionError("staged residency version mismatch")
        if expected_epoch is not None and staged_record.fetch_epoch != expected_epoch:
            raise ResidencyTransitionError("staged residency epoch mismatch")

        selected = set(selected_keys)
        selected.update(
            page_id
            if isinstance(page_id, ResidencyKey)
            else self._residency_key(request_id, int(page_id), request_generation)
            for page_id in selected_pages
        )
        pinned = {
            page_id
            if isinstance(page_id, ResidencyKey)
            else self._residency_key(request_id, int(page_id), request_generation)
            for page_id in pinned_pages
        }
        staged = self._admission_candidate(
            staged_record, pinned=staged_key in pinned, score=score
        )
        residents = [
            self._admission_candidate(record, pinned=record.key in pinned)
            for key, record in by_key.items()
            if key != staged_key
        ]
        excluded = set(excluded_block_ids)
        free_block_ids = [
            block.block_id
            for block in self.block_pool.blocks
            if (
                block.ref_cnt == 0
                and not block.is_null
                and block.block_id not in excluded
            )
        ]
        return plan_admission(
            staged,
            residents,
            free_block_ids,
            selected,
        )

    def validate_admission_plan(
        self,
        plan: AdmissionPlan,
        *,
        score: float | None = None,
        selected_pages: Sequence[int | ResidencyKey] = (),
        pinned_pages: Sequence[int | ResidencyKey] = (),
    ) -> bool:
        """Validate a plan against a fresh store/table snapshot (fail closed)."""
        try:
            request_generation = plan.staged_key.request_generation
            by_key = self._validate_admission_projection(request_generation)
            staged_record = by_key.get(plan.staged_key)
            if staged_record is None:
                return False
            pinned = {
                page_id
                if isinstance(page_id, ResidencyKey)
                else self._residency_key(
                    plan.staged_key.request_id,
                    int(page_id),
                    request_generation,
                )
                for page_id in (*selected_pages, *pinned_pages)
            }
            staged = self._admission_candidate(
                staged_record,
                pinned=plan.staged_key in pinned,
                score=score if score is not None else plan.staged_score,
            )
            victim = None
            if plan.victim_key is not None:
                victim_record = by_key.get(plan.victim_key)
                if victim_record is None:
                    return False
                victim = self._admission_candidate(
                    victim_record,
                    pinned=plan.victim_key in pinned,
                    score=plan.victim_score,
                )
            if not validate_admission_plan(plan, staged, victim):
                return False
            if plan.victim_key is None and plan.action == "install":
                free_ids = {
                    block.block_id
                    for block in self.block_pool.blocks
                    if block.ref_cnt == 0 and not block.is_null
                }
                if plan.target_block_id not in free_ids:
                    return False
            return True
        except (ResidencyTransitionError, ValueError, TypeError):
            return False

    # Keep the staged spelling as the primary manager API; the shorter name is
    # retained as a compatibility alias for callers already using the planner.
    plan_admission = plan_staged_admission
    plan_decode_admission = plan_staged_admission
    validate_decode_admission_plan = validate_admission_plan
    plan_page_admission = plan_staged_admission
    validate_page_admission_plan = validate_admission_plan

    def get_page_residency(self, request_id: str) -> list[LogicalPageEntry]:
        """Return the store snapshot after validating the block-table projection."""
        self._materialize_lazy_residency(request_id)
        req_blocks = self.req_to_blocks.get(request_id, ())
        records = self.residency_store.snapshot_request(self.namespace_id, request_id)
        if len(records) != len(req_blocks):
            raise ResidencyTransitionError(
                f"Residency snapshot length mismatch for {request_id!r}: "
                f"{len(records)} != {len(req_blocks)}"
            )
        for record in records:
            table_block_id = req_blocks[record.key.logical_page_id].block_id
            expected_block_id = (
                None if table_block_id == REMOTE_PAGE_BLOCK_ID else table_block_id
            )
            if record.local_block_id != expected_block_id:
                raise ResidencyTransitionError(
                    f"Residency block mismatch for {record.key!r}: "
                    f"store={record.local_block_id}, table={table_block_id}"
                )
        return [
            LogicalPageEntry(
                logical_page_id=record.key.logical_page_id,
                state=record.state,
                local_block_id=record.local_block_id,
            )
            for record in records
        ]

    def get_remote_page_count(self) -> int:
        """Return the number of unresolved logical pages across requests."""
        self._materialize_lazy_residency()
        records = self.residency_store.snapshot()
        assert isinstance(records, dict)
        return sum(
            record.state == PageResidencyState.REMOTE for record in records.values()
        )

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._req_block_ids_np.pop(request_id, None)
        self._req_static_warm_pages_np.pop(request_id, None)
        resident = self._req_resident_blocks.pop(request_id, None)
        if request_id in self._lazy_residency_reqs:
            self._lazy_residency_reqs.discard(request_id)
            blocks = super().pop_blocks_for_free(request_id)
            tokbuf = self.req_to_tokbuf_blocks.pop(request_id, ())
            self.req_to_prompt_logical_pages.pop(request_id, None)
            self.req_to_static_warm_pages.pop(request_id, None)
            if resident is not None:
                if tokbuf:
                    resident.extend(tokbuf)
                return resident
            blocks.extend(tokbuf)
            return [
                block
                for block in blocks
                if block.block_id != REMOTE_PAGE_BLOCK_ID and not block.is_null
            ]

        in_flight = self.residency_store.snapshot_request_in_states(
            self.namespace_id, request_id, _IN_FLIGHT_STATES
        )
        if in_flight:
            raise ResidencyTransitionError(
                f"Cannot free in-flight residency {in_flight[0].key!r}"
            )

        blocks = super().pop_blocks_for_free(request_id)
        blocks.extend(self.req_to_tokbuf_blocks.pop(request_id, ()))
        # Every record is discarded with the request; LOCAL_READY pages need no
        # LOCAL_READY -> EVICTING -> REMOTE walk whose result nobody reads.
        self.residency_store.discard_request(self.namespace_id, request_id)
        self.req_to_prompt_logical_pages.pop(request_id, None)
        self.req_to_static_warm_pages.pop(request_id, None)
        self.req_to_protected_pages.pop(request_id, None)
        self.req_to_probationary_pages.pop(request_id, None)
        for identity in self._admission_identities_by_request.pop(request_id, ()):
            self._admission_results_by_identity.pop(identity, None)
        for result in self._committed_admission_by_request.pop(request_id, ()):
            self._committed_admission_results.discard(result)
        if self._pending_admission_counts.pop(request_id, 0):
            self._pending_admission_results = deque(
                result
                for result in self._pending_admission_results
                if getattr(result, "request_id", None) != request_id
            )
        self.page_frequency.drop_request(request_id)
        self.page_last_access_step.drop_request(request_id)
        return [
            block
            for block in blocks
            if block.block_id != REMOTE_PAGE_BLOCK_ID and not block.is_null
        ]

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
    ) -> None:
        del request, num_tokens, retention_interval

    def get_num_common_prefix_blocks(self, running_request_id: str) -> int:
        del running_request_id
        return 0

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: BlockPool,
        kv_cache_spec: KVCacheSpec,
        drop_eagle_block: bool,
        alignment_tokens: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
    ) -> tuple[list[KVCacheBlock], ...]:
        del (
            block_hashes,
            max_length,
            block_pool,
            kv_cache_spec,
            drop_eagle_block,
            alignment_tokens,
            dcp_world_size,
            pcp_world_size,
        )
        return tuple([] for _ in kv_cache_group_ids)


class RSWAManager(FullAttentionManager):
    """KV cache manager for Reference Sliding Window Attention (R-SWA).

    When ``num_prompt_tokens`` is supplied to ``remove_skipped_blocks``, frees
    gap blocks between the prefill tail and the current decode window.  This
    bounds per-request KV memory at O(prefix_len + rswa_window) instead of
    growing linearly with decode length.
    """

    def __init__(self, kv_cache_spec: RSWASpec, **kwargs) -> None:
        super().__init__(kv_cache_spec, **kwargs)
        self.rswa_window: int = kv_cache_spec.rswa_window

    def remove_skipped_blocks(
        self,
        request_id: str,
        total_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        """Free gap blocks that are no longer needed for attention.

        Gap = blocks entirely within
            [ceil(prefix_len / block_size) * block_size,
             max(prefix_len, total_computed_tokens - rswa_window))

        Freed blocks are replaced with null_block in req_to_blocks so the
        block_table passed to FA4 is valid (null_block KV is all-zero;
        rswa_mask_mod marks gap positions as non-visible so FA4 skips them).
        """
        if num_prompt_tokens is None:
            super().remove_skipped_blocks(
                request_id, total_computed_tokens, num_prompt_tokens
            )
            return

        bs = self.block_size
        # First block fully after the prefill boundary.
        first_gap_block = cdiv(num_prompt_tokens, bs)
        # Decode window start position; blocks before this are evictable.
        window_start = max(num_prompt_tokens, total_computed_tokens - self.rswa_window)
        last_gap_block = window_start // bs  # exclusive upper bound
        self._remove_blocks_in_range(request_id, first_gap_block, last_gap_block)


class SlidingWindowManager(SingleTypeKVCacheManager):
    def __init__(self, kv_cache_spec: SlidingWindowSpec, **kwargs) -> None:
        super().__init__(kv_cache_spec, **kwargs)
        self.sliding_window = kv_cache_spec.sliding_window
        # When set (a consumer exporting generated prefixes), each request keeps
        # the window tail ending at its latest boundary past the prompt that is
        # a multiple of this many tokens, so a prefix up to that boundary can
        # still be exported when the request finishes.
        self.export_tail_alignment = 0
        self._export_tails: dict[str, tuple[int, int]] = {}

    def remove_skipped_blocks(
        self,
        request_id: str,
        total_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        alignment = self.export_tail_alignment
        if not alignment or num_prompt_tokens is None:
            super().remove_skipped_blocks(
                request_id, total_computed_tokens, num_prompt_tokens
            )
            return
        blocks = self.req_to_blocks.get(request_id)
        num_skipped_tokens = self.get_num_skipped_tokens(total_computed_tokens)
        if not blocks or num_skipped_tokens <= 0:
            return
        end = min(num_skipped_tokens // self.block_size, len(blocks))
        boundary = total_computed_tokens // alignment * alignment
        tail = (0, 0)
        if boundary > num_prompt_tokens:
            tail_end = boundary // self.block_size
            need = self._contiguous_blocks_for_hit(
                self.sliding_window, self.block_size, False
            )
            tail = (max(0, tail_end - need), tail_end)
        previous = self._export_tails.get(request_id)
        if previous is not None and previous != tail:
            # A superseded tail sits between freed blocks, where the backward
            # range walk below would stop before reaching it.
            stale = [
                index
                for index in range(previous[0], min(previous[1], end))
                if not tail[0] <= index < tail[1] and blocks[index] != self._null_block
            ]
            for index in reversed(stale):
                self._remove_blocks_in_range(request_id, index, index + 1)
        if tail[1] > tail[0]:
            self._export_tails[request_id] = tail
            self._remove_blocks_in_range(request_id, 0, min(end, tail[0]))
            self._remove_blocks_in_range(request_id, tail[1], end)
        else:
            self._export_tails.pop(request_id, None)
            self._remove_blocks_in_range(request_id, 0, end)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._export_tails.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)

    @classmethod
    def _contiguous_blocks_for_hit(
        cls, window_size: int, block_size: int, use_eagle: bool
    ) -> int:
        blocks = cdiv(window_size - 1, block_size)
        if use_eagle:
            # Need to drop the last matched block if eagle is enabled. For
            # sliding window layer, we achieve this by increasing the number of
            # contiguous blocks needed for prefix cache hit by one and dropping
            # the last matched block.
            blocks += 1
        return blocks

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: BlockPool,
        kv_cache_spec: KVCacheSpec,
        drop_eagle_block: bool,
        alignment_tokens: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
    ) -> tuple[list[KVCacheBlock], ...]:
        assert isinstance(kv_cache_spec, SlidingWindowSpec), (
            "SlidingWindowManager can only be used for sliding window groups"
        )
        assert dcp_world_size == 1, "DCP not support sliding window attn now."
        assert pcp_world_size == 1, "PCP not support sliding window attn now."

        # The number of contiguous blocks needed for a prefix cache hit.
        sliding_window_contiguous_blocks = cls._contiguous_blocks_for_hit(
            kv_cache_spec.sliding_window, kv_cache_spec.block_size, drop_eagle_block
        )

        # TODO: reduce i by sliding_window_contiguous_blocks when cache miss, to
        # optimize the time complexity from O(max_num_blocks) to
        # O(max_num_blocks / sliding_window_contiguous_blocks +
        # sliding_window_contiguous_blocks),
        # which is good for low cache hit rate scenarios.
        max_num_blocks = max_length // kv_cache_spec.block_size
        computed_blocks = tuple(
            [block_pool.null_block] * max_num_blocks
            for _ in range(len(kv_cache_group_ids))
        )
        block_size = kv_cache_spec.block_size
        num_contiguous_blocks = 0
        match_found = False
        # Search from right to left and early stop when a match is found.
        for i in range(max_num_blocks - 1, -1, -1):
            if cached_block := block_pool.get_cached_block(
                block_hashes[i], kv_cache_group_ids
            ):
                # Skip prefix matching check if the block is not aligned with
                # `alignment_tokens`.
                if num_contiguous_blocks == 0 and block_size != alignment_tokens:
                    post_pop_blocks = i if drop_eagle_block else i + 1
                    if (post_pop_blocks * block_size) % alignment_tokens != 0:
                        continue
                # Add the cached block to the computed blocks.
                for computed, cached in zip(computed_blocks, cached_block):
                    computed[i] = cached
                num_contiguous_blocks += 1
                if num_contiguous_blocks >= sliding_window_contiguous_blocks:
                    # Trim the trailing blocks.
                    # E.g., [NULL, NULL, 8, 3, NULL, 9] -> [NULL, NULL, 8, 3]
                    # when sliding_window_contiguous_blocks=2.
                    for computed in computed_blocks:
                        del computed[i + num_contiguous_blocks :]
                    match_found = True
                    break
            else:
                num_contiguous_blocks = 0
        if not match_found:
            # The first `num_contiguous_blocks` is a cache hit even if
            # `num_contiguous_blocks < sliding_window_contiguous_blocks`.
            for computed in computed_blocks:
                del computed[num_contiguous_blocks:]
            while (
                block_size != alignment_tokens  # Faster for common case.
                and len(computed_blocks[0]) * block_size % alignment_tokens != 0
            ):
                for computed in computed_blocks:
                    computed.pop()
        if drop_eagle_block and computed_blocks[0]:
            for computed in computed_blocks:
                computed.pop()
            # Re-align after eagle pop: the pop may break the alignment
            # when block_size != alignment_tokens (hybrid models with
            # different page sizes, e.g. Gemma4).
            while (
                block_size != alignment_tokens
                and len(computed_blocks[0]) * block_size % alignment_tokens != 0
            ):
                for computed in computed_blocks:
                    computed.pop()
        return computed_blocks

    @classmethod
    def reachable_block_mask(
        cls,
        start_block: int,
        end_block: int,
        alignment_tokens: int | None,
        kv_cache_spec: KVCacheSpec,
        use_eagle: bool,
        retention_interval: int | None = None,
        num_prompt_tokens: int | None = None,
    ) -> list[bool] | None:
        assert isinstance(kv_cache_spec, SlidingWindowSpec)
        if alignment_tokens is None:
            # Fast path: when the coordinator imposes no alignment constraint.
            return None
        assert alignment_tokens % kv_cache_spec.block_size == 0

        block_size = kv_cache_spec.block_size
        # Contiguous blocks a hit needs at a boundary (incl. the EAGLE peek).
        need = cls._contiguous_blocks_for_hit(
            window_size=kv_cache_spec.sliding_window,
            block_size=block_size,
            use_eagle=use_eagle,
        )
        # The matched run's right edge sits on the aligned boundary block when
        # EAGLE peeks one block past it (shift=1), otherwise on the last block
        # before the boundary (shift=0).
        shift = 1 if use_eagle else 0

        mask = [False] * (end_block - start_block)

        # (1) Segment-boundary tails. ``retention_interval``:
        #   None -> dense (a tail at every ``alignment_tokens`` boundary);
        #   0    -> no dense tails (only the replay boundary below);
        #   >0   -> a tail once per ``retention_interval``-sized segment.
        segment_tokens = (
            alignment_tokens
            if retention_interval is None
            else (None if retention_interval == 0 else retention_interval)
        )
        if segment_tokens is not None:
            per_segment = segment_tokens // block_size
            if need >= per_segment:
                # Every block is reachable; cache them all.
                return None
            # Block i is a tail iff i >= shift and i - shift is among the last
            # ``need`` blocks of its segment.
            first_segment = max(start_block - shift, 0) // per_segment * per_segment
            for segment_start in range(first_segment + shift, end_block, per_segment):
                lo = max(segment_start + per_segment - need, start_block)
                hi = min(segment_start + per_segment, end_block)
                if lo < hi:
                    mask[lo - start_block : hi - start_block] = [True] * (hi - lo)

        # (2) Replay-boundary tails. ``get_computed_blocks`` caps hits at
        # ``num_prompt - 1`` (to recompute the last token's logits), so an exact
        # prompt replay can only land on the latest *fine*-aligned boundary. A
        # prompt that ends on a boundary also keeps the tail there, where a
        # longer prompt extending it (the next turn) hits. Sparse retention
        # would otherwise skip both, so keep them explicitly.
        if retention_interval is not None and num_prompt_tokens is not None:
            latest = (num_prompt_tokens - 1) // alignment_tokens * alignment_tokens
            prompt_end = num_prompt_tokens // alignment_tokens * alignment_tokens
            for boundary in {latest, prompt_end}:
                prompt_end_block = boundary // block_size + shift
                for i in range(
                    max(start_block, prompt_end_block - need),
                    min(end_block, prompt_end_block),
                ):
                    mask[i - start_block] = True

        return mask

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        """
        Get the number of tokens that will be skipped for attention computation.

        For sliding window, this corresponds to the tokens that are prior to
        the current sliding window.

        Example:
        sliding_window=4, num_computed_tokens=7

        Tokens:   [ 0  1  2  3  4  5  6  7 ]
                  | ---- computed -----|
                                         ^ next token to be computed
                               |-----------| sliding window for next token
                  |--skipped---|

        The current window contains tokens 4~7. Tokens 0~3 will be skipped for
        attention computation since they are outside the sliding window.
        Thus, get_num_skipped_tokens(7) == 4.

        Args:
            num_computed_tokens: The number of tokens that have been computed.

        Returns:
            The number of tokens that will be skipped for attention computation.
        """
        return max(0, num_computed_tokens - self.sliding_window + 1)

    def get_num_common_prefix_blocks(self, running_request_id: str) -> int:
        """
        NOTE(Chen): The prefix blocks are null blocks for sliding window layers.
        So it's not correct to count ref_cnt like FullAttentionManager. Return
        0 here for correctness. Need to support cascade attention + sliding
        window in the future.
        """
        return 0


class CarryWindowManager(SlidingWindowManager):
    """Window state that a step reads from the cache only before its first
    new token (``SlidingWindowMLASpec.carry_window_only``).

    A chunk's own rows come from activations, so of the blocks the chunk
    spans only those that outlive it get a physical block: the window tail it
    leaves behind (read by the next chunk, a decode step, and the handoff
    window) and the prefix-cache / store checkpoint tails it crosses. The
    other blocks stay null and the kernels skip their writes. Freeing walks
    the live blocks, since the backward walk of the dense window stops at the
    first null.
    """

    def __init__(self, kv_cache_spec: SlidingWindowSpec, **kwargs) -> None:
        super().__init__(kv_cache_spec, **kwargs)
        self.retention_interval: int | None = None
        self.checkpoint_interval = 0
        # Ascending indices of each request's non-null blocks.
        self._live: dict[str, deque[int]] = {}
        self._num_prompt_tokens: dict[str, int] = {}

    def configure_carry(
        self,
        retention_interval: int | None,
        checkpoint_interval: int,
        max_num_batched_tokens: int,
    ) -> None:
        """Adopt the coordinator's checkpoint settings and the admission cap.

        The cap bounds what a request holds at once: the tail kept from its
        previous chunk, the new tail, and the checkpoint tails inside one
        chunk (each at most one window of blocks, with the EAGLE peek block).
        """
        self.retention_interval = retention_interval
        self.checkpoint_interval = checkpoint_interval
        window_blocks = cdiv(self.sliding_window - 1, self.block_size) + 1
        num_tails = 2
        if self.enable_caching:
            interval = retention_interval or self.scheduler_block_size
            # +2: the replay boundaries at the prompt end.
            num_tails += cdiv(max_num_batched_tokens, interval) + 1 + 2
        if checkpoint_interval:
            num_tails += cdiv(max_num_batched_tokens, checkpoint_interval) + 1
        cap = num_tails * window_blocks
        if self._max_admission_blocks_per_request is not None:
            cap = min(cap, self._max_admission_blocks_per_request)
        self._max_admission_blocks_per_request = cap

    def note_num_prompt_tokens(self, request_id: str, num_prompt_tokens: int) -> None:
        self._num_prompt_tokens[request_id] = num_prompt_tokens

    def _materialized(
        self, request_id: str, first: int, end: int, num_tokens_main_model: int
    ) -> list[int]:
        """Block indices in ``[first, end)`` that get a physical block."""
        if first >= end:
            return []
        tail_first = max(
            first,
            max(0, num_tokens_main_model - self.sliding_window + 1) // self.block_size,
        )
        masks: list[list[bool] | None] = []
        if self.enable_caching:
            masks.append(
                self.reachable_block_mask(
                    start_block=first,
                    end_block=end,
                    alignment_tokens=self.scheduler_block_size,
                    kv_cache_spec=self.kv_cache_spec,
                    use_eagle=self.use_eagle,
                    retention_interval=self.retention_interval,
                    num_prompt_tokens=self._num_prompt_tokens.get(request_id),
                )
            )
        if self.checkpoint_interval and (
            not self.enable_caching
            or self.checkpoint_interval != self.retention_interval
        ):
            masks.append(
                self.reachable_block_mask(
                    start_block=first,
                    end_block=end,
                    alignment_tokens=self.scheduler_block_size,
                    kv_cache_spec=self.kv_cache_spec,
                    use_eagle=self.use_eagle,
                    retention_interval=self.checkpoint_interval,
                )
            )
        if not masks:
            return list(range(tail_first, end))
        if any(mask is None for mask in masks):
            return list(range(first, end))
        mask = masks[0]
        for other in masks[1:]:
            mask = [a or b for a, b in zip(mask, other)]  # type: ignore[arg-type]
        assert mask is not None
        mask[tail_first - first :] = [True] * (end - tail_first)
        return list(itertools.compress(range(first, end), mask))

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
    ) -> int:
        if self.export_tail_alignment:
            return super().get_num_blocks_to_allocate(
                request_id,
                num_tokens,
                new_computed_blocks,
                total_computed_tokens,
                num_tokens_main_model,
                apply_admission_cap=apply_admission_cap,
            )
        num_req_blocks = len(self.req_to_blocks.get(request_id, ()))
        if request_id in self.num_cached_block:
            assert len(new_computed_blocks) == 0
            first = num_req_blocks
            num_external_blocks = 0
            num_evictable_blocks = 0
        else:
            num_skipped_blocks = (
                self.get_num_skipped_tokens(total_computed_tokens) // self.block_size
            )
            hit_end = max(num_skipped_blocks, len(new_computed_blocks) + num_req_blocks)
            # allocate_external_computed_blocks fills the in-window blocks of
            # connector-loaded tokens densely.
            first = max(hit_end, cdiv(total_computed_tokens, self.block_size))
            num_external_blocks = first - hit_end
            num_skipped_hits = max(0, num_skipped_blocks - num_req_blocks)
            num_evictable_blocks = self._get_num_evictable_blocks(
                new_computed_blocks[num_skipped_hits:]
            )
        num_new_blocks = num_external_blocks + len(
            self._materialized(
                request_id,
                first,
                cdiv(num_tokens, self.block_size),
                num_tokens_main_model,
            )
        )
        if apply_admission_cap and self._max_admission_blocks_per_request is not None:
            num_new_blocks = max(
                min(num_new_blocks, self._max_admission_blocks_per_request)
                - len(self._live.get(request_id, ())),
                0,
            )
        locally_reusable = min(
            num_new_blocks, len(self._local_recycled_blocks.get(request_id, ()))
        )
        return num_new_blocks - locally_reusable + num_evictable_blocks

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        super().add_local_computed_blocks(
            request_id,
            new_computed_blocks,
            num_local_computed_tokens,
            num_external_computed_tokens,
        )
        # A hit is a contiguous run of cached blocks at the end of the row.
        row = self.req_to_blocks[request_id]
        first = len(row)
        while first > 0 and not row[first - 1].is_null:
            first -= 1
        self._live[request_id] = deque(range(first, len(row)))

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        num_blocks = len(self.req_to_blocks[request_id])
        super().allocate_external_computed_blocks(
            request_id, num_local_computed_tokens, num_external_computed_tokens
        )
        self._live.setdefault(request_id, deque()).extend(
            range(num_blocks, len(self.req_to_blocks[request_id]))
        )

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        if self.export_tail_alignment:
            return super().allocate_new_blocks(
                request_id, num_tokens, num_tokens_main_model
            )
        req_blocks = self.req_to_blocks[request_id]
        first = len(req_blocks)
        end = cdiv(num_tokens, self.block_size)
        if end <= first:
            return []
        indices = self._materialized(request_id, first, end, num_tokens_main_model)
        row = [self._null_block] * (end - first)
        for index, block in zip(
            indices, self._acquire_blocks(request_id, len(indices)), strict=True
        ):
            row[index - first] = block
        req_blocks.extend(row)
        self._live.setdefault(request_id, deque()).extend(indices)
        # Null entries keep the worker's block table aligned with positions.
        return row

    def remove_skipped_blocks(
        self,
        request_id: str,
        total_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        if self.export_tail_alignment:
            super().remove_skipped_blocks(
                request_id, total_computed_tokens, num_prompt_tokens
            )
            return
        live = self._live.get(request_id)
        if not live:
            return
        end = self.get_num_skipped_tokens(total_computed_tokens) // self.block_size
        blocks = self.req_to_blocks[request_id]
        freed: list[KVCacheBlock] = []
        while live and live[0] < end:
            index = live.popleft()
            block = blocks[index]
            if not block.is_null:
                freed.append(block)
                blocks[index] = self._null_block
        # Tail first, as the dense window frees them.
        freed.reverse()
        self._free_skipped_blocks(request_id, freed)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._live.pop(request_id, None)
        self._num_prompt_tokens.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)


class ChunkedLocalAttentionManager(SingleTypeKVCacheManager):
    def __init__(self, kv_cache_spec: ChunkedLocalAttentionSpec, **kwargs) -> None:
        super().__init__(kv_cache_spec, **kwargs)
        self.attention_chunk_size = kv_cache_spec.attention_chunk_size

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: BlockPool,
        kv_cache_spec: KVCacheSpec,
        drop_eagle_block: bool,
        alignment_tokens: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
    ) -> tuple[list[KVCacheBlock], ...]:
        """
        For chunked local attention, we need to find the longest cache hit
        prefix of the blocks that is not longer than `max_length`. The prefix
        should be a common prefix hit for all the kv cache groups in
        `kv_cache_group_ids`. If no cache hit is found, return an empty list.
        note we mark as computed if the whole block is outside of the local
        window, and set the block as null. Examples:

        1. Attention chunk size of 8, block size of 4, max length of 15
        for next token at 15th (zero-indexed), 8th - 14th tokens are in
        the window(needs lookup), 0th - 7th are not in the window,
        so they are already marked as computed. We check the complete
        block3 (8th - 11th tokens), Assume block 3 is hit, we will return
        [null, null, block 3], otherwise, we return [null, null]

        2. Attention chunk size of 8, block size of 4, max length of 16
        for next token at 16th (zero-indexed), 0th - 15th tokens are not
        in the window, so they are already marked as computed.
        we return 4 blocks[null, null, null, null]

        Args:
            block_hashes: The block hashes of the request.
            max_length: The maximum length of the cache hit prefix.
            kv_cache_group_ids: The ids of the kv cache groups.
            block_pool: The block pool.
            kv_cache_spec: The kv cache spec.
            drop_eagle_block: Whether to drop the last matched block for EAGLE/MTP.
            dcp_world_size: The world size of decode context parallelism.
            pcp_world_size: The world size of prefill context parallelism.
            alignment_tokens: The returned cache hit length (in tokens) should
                be a multiple of this value (in tokens).

        Returns:
            A list of cached blocks
        """
        assert isinstance(kv_cache_spec, ChunkedLocalAttentionSpec), (
            "ChunkedLocalAttentionManager can only be used for "
            "chunked local attention groups"
        )
        assert drop_eagle_block is False, (
            "Hybrid KV cache is not supported for " + "eagle + chunked local attention."
        )
        assert dcp_world_size == 1, "DCP not support chunked local attn now."
        assert pcp_world_size == 1, "PCP not support chunked local attn now."
        assert kv_cache_spec.block_size == alignment_tokens, (
            "KV cache groups with different block sizes are not compatible with "
            "chunked local attention now"
        )
        max_num_blocks = max_length // kv_cache_spec.block_size
        if max_length > 0:
            local_attention_start_idx = (
                max_length
                // kv_cache_spec.attention_chunk_size
                * kv_cache_spec.attention_chunk_size
            )
        else:
            local_attention_start_idx = 0
        # we marked blocks out of window as computed
        # with null blocks, and blocks inside window based on cache lookup
        # result [null] [null] ... [null] [hit block 1 (1st block contain
        # last window)] [hit block 2] ... [hit block x]
        local_attention_start_block_idx = (
            local_attention_start_idx // kv_cache_spec.block_size
        )
        computed_blocks: tuple[list[KVCacheBlock], ...] = tuple(
            [block_pool.null_block] * local_attention_start_block_idx
            for _ in range(len(kv_cache_group_ids))
        )
        for i in range(local_attention_start_block_idx, max_num_blocks):
            block_hash = block_hashes[i]
            if cached_block := block_pool.get_cached_block(
                block_hash, kv_cache_group_ids
            ):
                for computed, cached in zip(computed_blocks, cached_block):
                    computed.append(cached)
            else:
                break
        return computed_blocks

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        """
        Get the number of tokens that will be skipped for attention computation.

        For chunked local attention, this corresponds to the tokens that are on
        the left side of the current chunk.

        Example 1:
        chunk size = 8, num_computed_tokens = 13
        Tokens:  [ 0 1 2 3 4 5 6 7 | 8 9 10 11 12 13 14 15 ] ...
                 | ----- computed ---------------|
                                                  ^^ next token to be computed
                                   |----------------| <-- attention window for
                                                          next token
                 |--- skipped -----|
        Output: get_num_skipped_tokens(13) == 8

        Example 2:
        chunk size = 8, num_computed_tokens = 8
        Tokens:  [ 0 1 2 3 4 5 6 7 | 8 9 10 11 12 13 14 15 ] ...
                 | --- computed ---|
                                     ^ next token to be computed
                                   |--| <-- attention window for next token
                 | --- skipped ----|
        Output: get_num_skipped_tokens(8) == 8

        Example 3:
        chunk size = 8, num_computed_tokens = 7
        Tokens:  [ 0 1 2 3 4 5 6 7 | 8 9 10 11 12 13 14 15 ] ...
                 |---computed---|
                                 ^ next token to be computed
                 |-----------------| <-- attention window for next token
                 no token should be skipped.
        Output: get_num_skipped_tokens(7) == 0

        Args:
            num_computed_tokens: The number of tokens that have been computed.

        Returns:
            The number of tokens that will be skipped for attention computation.
        """
        num_skipped_tokens = (
            num_computed_tokens // self.attention_chunk_size
        ) * self.attention_chunk_size
        return num_skipped_tokens

    def get_num_common_prefix_blocks(self, running_request_id: str) -> int:
        """
        cascade attention is not supported by chunked local attention.
        """
        return 0


class MambaManager(SingleTypeKVCacheManager):
    def __init__(
        self, kv_cache_spec: MambaSpec, block_pool: BlockPool, **kwargs
    ) -> None:
        super().__init__(kv_cache_spec, block_pool, **kwargs)
        self.cached_blocks_this_step: set[BlockHashWithGroupId] = set()
        self.mamba_cache_mode = kv_cache_spec.mamba_cache_mode
        self.num_speculative_blocks: int = kv_cache_spec.num_speculative_blocks
        if self.mamba_cache_mode == "align":
            # Mapping from request ID to the index of the block
            # allocated in the previous step
            self.last_state_block_idx: dict[str, int] = {}
            # The set of the requests that have been allocated blocks
            self._allocated_block_reqs: set[str] = set()

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: BlockPool,
        kv_cache_spec: KVCacheSpec,
        drop_eagle_block: bool,
        alignment_tokens: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
    ) -> tuple[list[KVCacheBlock], ...]:
        assert isinstance(kv_cache_spec, MambaSpec), (
            "MambaManager can only be used for mamba groups"
        )
        assert dcp_world_size == 1, "DCP not support mamba now."
        assert pcp_world_size == 1, "PCP not support mamba now."
        computed_blocks: tuple[list[KVCacheBlock], ...] = tuple(
            [] for _ in range(len(kv_cache_group_ids))
        )

        block_size = kv_cache_spec.block_size
        max_num_blocks = max_length // block_size
        # Search from right to left and early stop when a match is found.
        for i in range(max_num_blocks - 1, -1, -1):
            if cached_block := block_pool.get_cached_block(
                block_hashes[i], kv_cache_group_ids
            ):
                # When enable Mamba prefix caching, `block_size` will be aligned
                # across full attention layers and Mamba layers to ensure the
                # prefix hit length aligned at block
                if (
                    block_size != alignment_tokens  # Faster for common case.
                    and (i + 1) * block_size % alignment_tokens != 0
                ):
                    continue
                for computed, cached in zip(computed_blocks, cached_block):
                    # the hit length logic later assumes:
                    #  hit_length = len(hit_blocks_other_attn[0])
                    #               * self.other_block_size
                    # so we insert dummy blocks at the beginning:
                    computed.extend([block_pool.null_block] * i)
                    computed.append(cached)
                break  # we just need the last match - early stopping

        return computed_blocks

    @classmethod
    def reachable_block_mask(
        cls,
        start_block: int,
        end_block: int,
        alignment_tokens: int | None,
        kv_cache_spec: KVCacheSpec,
        use_eagle: bool,
        retention_interval: int | None = None,
        num_prompt_tokens: int | None = None,
    ) -> list[bool] | None:
        """Sparse Mamba state-snapshot retention.

        ``retention_interval``:

          ``None`` -> dense (cache every block; default, unchanged behavior)
          ``0``    -> keep only the latest replay boundary
          ``> 0``  -> keep one state per ``retention_interval``-sized segment
        """
        if retention_interval is None or alignment_tokens is None:
            # Dense caching (default) or no alignment constraint imposed.
            return None
        assert isinstance(kv_cache_spec, MambaSpec)
        block_size = kv_cache_spec.block_size
        mask = [False] * (end_block - start_block)

        # (1) Segment-boundary states. A Mamba hit needs exactly the single
        # state block ending on the boundary (no window, and draft models have
        # no mamba layers, so no eagle shift). Block ``i`` ends at token
        # ``(i + 1) * block_size``.
        segment_tokens = None if retention_interval == 0 else retention_interval
        if segment_tokens is not None:
            per_segment = segment_tokens // block_size
            if per_segment <= 1:
                # Interval at/below the block size: every block is a boundary.
                return None
            first_boundary = (
                start_block + per_segment
            ) // per_segment * per_segment - 1
            for i in range(first_boundary - start_block, len(mask), per_segment):
                mask[i] = True

        # (2) Replay boundaries. ``get_computed_blocks`` caps hits at
        # ``num_prompt - 1``, so an exact prompt replay lands on the latest
        # fine-aligned boundary; a prompt ending on a boundary also keeps the
        # state there for a longer prompt extending it. Sparse retention would
        # otherwise skip both, so keep them explicitly.
        if num_prompt_tokens is not None:
            latest = (num_prompt_tokens - 1) // alignment_tokens * alignment_tokens
            prompt_end = num_prompt_tokens // alignment_tokens * alignment_tokens
            for boundary in {latest, prompt_end}:
                boundary_block = boundary // block_size - 1
                if start_block <= boundary_block < end_block:
                    mask[boundary_block - start_block] = True

        return mask

    def remove_skipped_blocks(
        self,
        request_id: str,
        num_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        assert isinstance(self.kv_cache_spec, MambaSpec)

        # NOTE (tdoublep) with async scheduling, the num_computed_tokens can contain
        # draft tokens from the previous step that may or may not be rejected later.
        # This can make us think we are further ahead in the sequence than we actually
        # are, so let's assume that all tokens are rejected so we don't free blocks
        # that we might actually need.
        num_computed_tokens = max(0, num_computed_tokens - self.num_speculative_blocks)

        super().remove_skipped_blocks(
            request_id, num_computed_tokens, num_prompt_tokens
        )
        if self.mamba_cache_mode == "align":
            # `last_state_block_idx` refers to the block index allocated two steps ago.
            # The block allocated in the previous step is used to copy Mamba states
            # into the block allocated in the current step; the earlier block is
            # no longer needed and should be freed here.
            last_state_block_idx = self.last_state_block_idx.get(request_id)
            # Blocks allocated during prefill may be non-contiguous. Use
            # `last_state_block_idx` to free the appropriate block and replace it
            # with a null block.
            if (
                last_state_block_idx is not None
                and last_state_block_idx
                < cdiv(num_computed_tokens, self.block_size) - 1
            ):
                blocks = self.req_to_blocks[request_id]
                if blocks[last_state_block_idx] != self._null_block:
                    self.block_pool.free_blocks([blocks[last_state_block_idx]])
                    blocks[last_state_block_idx] = self._null_block

    def get_num_common_prefix_blocks(self, running_request_id: str) -> int:
        """
        cascade attention is not supported by mamba
        """
        return 0

    def is_allocation_temporarily_blocked(
        self,
        new_computed_blocks: Sequence[KVCacheBlock],
    ) -> bool:
        return bool(
            new_computed_blocks
            and new_computed_blocks[-1].block_hash in self.cached_blocks_this_step
        )

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
    ) -> int:
        assert isinstance(self.kv_cache_spec, MambaSpec)
        if self.is_allocation_temporarily_blocked(new_computed_blocks):
            # Mamba can't rely on blocks generated by other requests in the current step
            # To put it in the next step, we return num_gpu_blocks + 1 so
            # that kv_cache_manager will think there is no enough blocks to allocate now
            # and don't schedule it in the current step.
            return self.block_pool.num_gpu_blocks + 1
        if self.mamba_cache_mode != "align":
            # Allocate extra `num_speculative_blocks` blocks for
            # speculative decoding (MTP/EAGLE) with linear attention.
            if self.num_speculative_blocks > 0:
                num_tokens += (
                    self.kv_cache_spec.block_size * self.num_speculative_blocks
                )
            return super().get_num_blocks_to_allocate(
                request_id,
                num_tokens,
                new_computed_blocks,
                total_computed_tokens,
                num_tokens_main_model,
                apply_admission_cap=apply_admission_cap,
            )
        else:
            # We don't allocate blocks for lookahead tokens in align mode, because if
            # x * block_size tokens are scheduled, num_tokens is
            # x * block_size + num_lookahead_tokens and breaks the alignment.
            # We can ignore lookahead tokens because current draft models don't have
            # mamba layers.
            num_tokens = num_tokens_main_model

            # NOTE(tdouble): this is an over-estimate of how many blocks we need because
            # num_tokens can include draft tokens that will later be rejected.
            num_required_blocks = (
                cdiv(num_tokens, self.block_size) + self.num_speculative_blocks
            )
            num_new_blocks = (
                num_required_blocks
                - len(new_computed_blocks)
                - len(self.req_to_blocks[request_id])
            )
            if num_new_blocks > 0:
                if request_id in self._allocated_block_reqs:
                    # Old request. Needs at most 1 more blocks as we can reuse the
                    # speculative blocks in previous step.
                    num_new_blocks = 1
                else:
                    # First prefill. Allocate 1 block for running state and the
                    # speculative blocks.
                    num_new_blocks = 1 + self.num_speculative_blocks

            num_evictable_computed_blocks = self._get_num_evictable_blocks(
                new_computed_blocks
            )
            return num_new_blocks + num_evictable_computed_blocks

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        assert isinstance(self.kv_cache_spec, MambaSpec)
        if self.mamba_cache_mode != "align":
            # Allocate extra `num_speculative_blocks` blocks for
            # speculative decoding (MTP/EAGLE) with linear attention.
            if self.num_speculative_blocks > 0:
                num_tokens += self.block_size * self.num_speculative_blocks
            return super().allocate_new_blocks(
                request_id, num_tokens, num_tokens_main_model
            )
        else:
            # We don't allocate blocks for lookahead tokens in align mode, because if
            # x * block_size tokens are scheduled, num_tokens is
            # x * block_size + num_lookahead_tokens and breaks the alignment.
            # We can ignore lookahead tokens because current draft models don't have
            # mamba layers.
            num_tokens = num_tokens_main_model
            req_blocks: list[KVCacheBlock] = self.req_to_blocks[request_id]
            # NOTE(tdouble): this is an over-estimate of how many blocks we need because
            # num_tokens can include draft tokens that will later be rejected.
            num_required_blocks = (
                cdiv(num_tokens, self.block_size) + self.num_speculative_blocks
            )
            # `num_required_blocks` might be less than `len(req_blocks)` if blocks are
            # over-allocated at last round.
            if num_required_blocks <= len(req_blocks):
                return []
            else:
                prev_block_len = len(req_blocks)
                blocks_allocated = request_id in self._allocated_block_reqs
                # Record the last state block
                if blocks_allocated:
                    # We always save the running state at the last
                    # (1 + num_speculative_blocks) block
                    self.last_state_block_idx[request_id] = (
                        prev_block_len - 1 - self.num_speculative_blocks
                    )
                elif prev_block_len > 0:
                    # When a new request hits the prefix cache, the last block
                    # saves the hit state.
                    self.last_state_block_idx[request_id] = prev_block_len - 1

                num_skipped_blocks = (
                    num_required_blocks - self.num_speculative_blocks - 1
                )
                # null blocks
                if prev_block_len < num_skipped_blocks:
                    req_blocks.extend(
                        [
                            self._null_block
                            for _ in range(prev_block_len, num_skipped_blocks)
                        ]
                    )

                if blocks_allocated:
                    # reuse previous speculative blocks in this step
                    for block_idx in range(
                        prev_block_len - self.num_speculative_blocks, prev_block_len
                    ):
                        if block_idx < num_skipped_blocks:
                            req_blocks.append(req_blocks[block_idx])
                            req_blocks[block_idx] = self._null_block
                        else:
                            break
                num_new_blocks = num_required_blocks - len(req_blocks)
                if blocks_allocated:
                    assert num_new_blocks <= 1
                else:
                    assert num_new_blocks <= self.num_speculative_blocks + 1
                new_blocks = self.block_pool.get_new_blocks(num_new_blocks)
                req_blocks.extend(new_blocks)
                self._allocated_block_reqs.add(request_id)
                return req_blocks[prev_block_len:]

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        if self.mamba_cache_mode == "align":
            self._allocated_block_reqs.discard(request_id)
            self.last_state_block_idx.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        """
        Get the number of tokens whose mamba state are not needed anymore. Mamba only
        need to keep the state of the last computed token, so we return
        num_computed_tokens - 1.
        """
        return num_computed_tokens - 1

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
    ) -> None:
        num_cached_blocks_before = self.num_cached_block.get(request.request_id, 0)
        super().cache_blocks(request, num_tokens, retention_interval=retention_interval)
        num_cached_blocks_after = self.num_cached_block.get(request.request_id, 0)
        if num_cached_blocks_after > num_cached_blocks_before:
            for block in self.req_to_blocks[request.request_id][
                num_cached_blocks_before:num_cached_blocks_after
            ]:
                # Skip null blocks (align-mode skipped states) and blocks that
                # were not cached this step — with sparse retention
                # (reachable_block_mask) the intermediate state snapshots carry
                # no hash and must not be recorded as cached-this-step.
                if block.is_null or block.block_hash is None:
                    continue
                self.cached_blocks_this_step.add(block.block_hash)

    def new_step_starts(self) -> None:
        self.cached_blocks_this_step.clear()


class CrossAttentionManager(SingleTypeKVCacheManager):
    """Manager for cross-attention KV cache in encoder-decoder models."""

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        # We do not cache blocks for cross-attention to be shared between
        # requests, so  `new_computed_blocks` should always be empty.
        assert len(new_computed_blocks) == 0

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        # Cross-attention does not use prefix caching / external KV loads.
        return

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
    ) -> None:
        # We do not cache blocks for cross-attention to be shared between
        # requests, so this method is not relevant.
        raise ValueError("Should not be called as prefix caching is disabled.")

    def get_num_common_prefix_blocks(self, running_request_id: str) -> int:
        # Cross-attention blocks contain request-specific encoder states
        # and are not shared between different requests
        return 0

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: BlockPool,
        kv_cache_spec: KVCacheSpec,
        drop_eagle_block: bool,
        alignment_tokens: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
    ) -> tuple[list[KVCacheBlock], ...]:
        assert isinstance(kv_cache_spec, CrossAttentionSpec), (
            "CrossAttentionManager can only be used for cross-attention groups"
        )
        # Cross-attention does not benefit from prefix caching since:
        # 1. Encoder states are unique per request (different audio/image
        #    inputs)
        # 2. Encoder states are computed once per request, not incrementally
        # 3. No reusable prefix exists between different multimodal inputs
        # Return empty blocks to indicate no cache hits
        raise NotImplementedError("CrossAttentionManager does not support caching")


class SinkFullAttentionManager(FullAttentionManager):
    def __init__(
        self,
        kv_cache_spec: SinkFullAttentionSpec,
        block_pool: BlockPool,
        enable_caching: bool,
        kv_cache_group_id: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
    ):
        super().__init__(
            kv_cache_spec,
            block_pool,
            enable_caching,
            kv_cache_group_id,
            dcp_world_size,
            pcp_world_size,
        )
        sink_len = kv_cache_spec.sink_len
        assert sink_len is not None and sink_len > 0 and sink_len % self.block_size == 0
        num_sink_block = sink_len // self.block_size
        self.sink_blocks = self.block_pool.free_block_queue.popleft_n(num_sink_block)


def get_manager_for_kv_cache_spec(
    kv_cache_spec: KVCacheSpec,
    max_num_batched_tokens: int,
    max_model_len: int,
    unified_kv_policy: UnifiedKVGroupPolicy | None = None,
    bundle_allocator: C4ABundleAllocator | None = None,
    producer_prefill_window_recycling: bool = False,
    **kwargs,
) -> SingleTypeKVCacheManager:
    """
    Get the appropriate manager for a given KVCacheSpec.

    Uses the KVCacheSpecRegistry to look up the manager class, supporting
    both built-in and custom specs registered via @register_kv_cache_spec
    and KVCacheSpecRegistry.register.

    Args:
        kv_cache_spec: The KVCacheSpec instance
        max_num_batched_tokens: The maximum number of tokens in a batch
        max_model_len: The maximum context length the model could serve
        unified_kv_policy: Optional external policy used to select a partial
            residency manager without changing the KVCacheSpec type.
        bundle_allocator: Shared block supply for bundle-allocated partial
            CSA layers. Ignored by every other manager type.
        producer_prefill_window_recycling: Reuse skipped producer-prefill
            blocks only within the same request and packed region. Decode must
            keep this disabled.

    Returns:
        An instance of the appropriate SingleTypeKVCacheManager subclass
    """
    manager_class = KVCacheSpecRegistry.get_manager_class(kv_cache_spec)
    assert manager_class is not None, (
        f"No manager registered for KVCacheSpec {type(kv_cache_spec)}"
    )
    if (
        manager_class is SlidingWindowManager
        and isinstance(kv_cache_spec, SlidingWindowMLASpec)
        and kv_cache_spec.carry_window_only
    ):
        manager_class = CarryWindowManager
    if (
        unified_kv_policy is not None
        and unified_kv_policy.enabled
        and unified_kv_policy.transfer_mode == "partial"
    ):
        if manager_class is not FullAttentionManager:
            raise ValueError(
                "Unified KV partial residency currently supports only KV cache "
                "specs managed by FullAttentionManager, got "
                f"{type(kv_cache_spec).__name__}."
            )
        return PartialResidencyManager(
            kv_cache_spec,
            unified_kv_policy=unified_kv_policy,
            bundle_allocator=bundle_allocator,
            **kwargs,
        )
    if bundle_allocator is not None:
        kwargs["bundle_allocator"] = bundle_allocator

    # SlidingWindow / ChunkedLocalAttention managers recycle blocks;
    # the runtime admission cap must match the recycling-aware bound the
    # startup pool sizer uses (single source of truth: the spec method).
    # R-SWA also recycles gap blocks but peak physical KV still fits the
    # full-attention bound (prefix + window <= max_model_len), so it inherits
    # FullAttentionSpec sizing without a separate admission cap.
    if isinstance(
        kv_cache_spec,
        (SlidingWindowSpec, ChunkedLocalAttentionSpec),
    ):
        kwargs["producer_prefill_window_recycling"] = producer_prefill_window_recycling
        kwargs["max_admission_blocks_per_request"] = (
            kv_cache_spec.max_admission_blocks_per_request(
                max_num_batched_tokens=max_num_batched_tokens,
                max_model_len=max_model_len,
            )
        )
    manager = manager_class(kv_cache_spec, **kwargs)
    return manager


def register_all_kvcache_specs(vllm_config):
    """Built-in spec registration"""
    KVCacheSpecRegistry.register(
        FullAttentionSpec,
        FullAttentionManager,
        uniform_type_base_spec=FullAttentionSpec,
    )

    KVCacheSpecRegistry.register(
        SlidingWindowSpec,
        SlidingWindowManager,
        uniform_type_base_spec=SlidingWindowSpec,
    )
    KVCacheSpecRegistry.register(
        SlidingWindowMLASpec,
        SlidingWindowManager,
        uniform_type_base_spec=SlidingWindowMLASpec,
    )

    KVCacheSpecRegistry.register(
        MambaSpec, MambaManager, uniform_type_base_spec=MambaSpec
    )
    KVCacheSpecRegistry.register(
        ChunkedLocalAttentionSpec,
        ChunkedLocalAttentionManager,
        uniform_type_base_spec=ChunkedLocalAttentionSpec,
    )
    KVCacheSpecRegistry.register(
        CrossAttentionSpec,
        CrossAttentionManager,
        uniform_type_base_spec=CrossAttentionSpec,
    )

    # FullAttentionSpec subclasses — grouped with FullAttentionSpec
    KVCacheSpecRegistry.register(
        TQFullAttentionSpec,
        FullAttentionManager,
        uniform_type_base_spec=FullAttentionSpec,
    )
    KVCacheSpecRegistry.register(
        MLAAttentionSpec, FullAttentionManager, uniform_type_base_spec=FullAttentionSpec
    )
    KVCacheSpecRegistry.register(
        RSWASpec, RSWAManager, uniform_type_base_spec=FullAttentionSpec
    )
    # NOTE(Mengqing): HiddenStateCacheSpec won't take part in
    # grouping, thus the uniform_type_base_spec is just a
    # placeholder.
    KVCacheSpecRegistry.register(
        HiddenStateCacheSpec,
        FullAttentionManager,
        uniform_type_base_spec=FullAttentionSpec,
    )
    KVCacheSpecRegistry.register(
        SinkFullAttentionSpec,
        SinkFullAttentionManager,
        uniform_type_base_spec=FullAttentionSpec,
    )

    from vllm.platforms import current_platform

    current_platform.register_custom_kv_cache_specs(vllm_config)
