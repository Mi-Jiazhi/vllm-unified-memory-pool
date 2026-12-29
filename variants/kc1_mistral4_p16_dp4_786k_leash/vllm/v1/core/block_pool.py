# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block pool for KV cache blocks with optional prefix-cache quota."""

import os
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from vllm.distributed.kv_events import (
    MEDIUM_GPU,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVCacheEvent,
)
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashList,
    BlockHashListWithBlockSize,
    BlockHashWithGroupId,
    ExternalBlockHash,
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    generate_block_hash_extra_keys,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
)
from vllm.v1.request import Request

logger = init_logger(__name__)

_POOL_TRACE = os.environ.get("UNIFIED_KV_POOL_TRACE") == "1"


def _held_only_by(
    block: KVCacheBlock,
    readers: Mapping[int, int] | None,
    pending: Mapping[int, int] | None = None,
) -> bool:
    return block.ref_cnt == (readers.get(id(block), 0) if readers else 0) + (
        pending.get(id(block), 0) if pending else 0
    )


class BlockHashToBlockMap:
    """
    Cache of blocks that are used for prefix caching. It caches blocks
    from hash directly to a block or multiple blocks
    (i.e. {block_hash: KVCacheBlocks})
    - Mostly block_hash maps to a single KVCacheBlock, and KVCacheBlocks
        would simply be a KVCacheBlock.
    - Otherwise, KVCacheBlocks is a dict from {block_id: KVCacheBlock}

    A cached block is a full block with a block hash that can be used
    for prefix caching.
    The cached block may be used by running requests or in the
    free_block_queue that could potentially be evicted.

    NOTE #1: We currently don't de-duplicate the blocks in the cache,
    meaning that if a block becomes full and is cached, we don't check
    if there is already an identical block in the cache. This is because
    we want to make sure the allocated block IDs won't change so that
    block tables are append-only.
    NOTE #2: The union type is introduced in order to reduce GC costs
    from the inner dict.
    """

    def __init__(self):
        self._cache: dict[
            BlockHashWithGroupId, KVCacheBlock | dict[int, KVCacheBlock]
        ] = {}
        self._tracked_suffixes: frozenset[bytes] = frozenset()
        self._prefix_counts: dict[bytes, int] = {}

    def set_tracked_suffixes(self, suffixes: frozenset[bytes]) -> None:
        self._tracked_suffixes = suffixes
        self._prefix_counts.clear()
        if suffixes:
            counts = self._prefix_counts
            for key in self._cache:
                if key[-4:] in suffixes:
                    prefix = key[:-4]
                    counts[prefix] = counts.get(prefix, 0) + 1

    def get_one_block(
        self,
        key: BlockHashWithGroupId,
        *,
        require_free: bool = False,
        readers: Mapping[int, int] | None = None,
        pending: Mapping[int, int] | None = None,
    ) -> KVCacheBlock | None:
        """Get the first eligible block with the given block hash key.

        With ``require_free``, a block is eligible only if nothing but the
        references counted in ``readers`` and ``pending`` (by block object)
        holds it.
        """
        blocks = self._cache.get(key)
        if blocks is not None:
            if isinstance(blocks, KVCacheBlock):
                return (
                    blocks
                    if not require_free or _held_only_by(blocks, readers, pending)
                    else None
                )
            if isinstance(blocks, dict):
                if require_free:
                    return next(
                        (
                            b
                            for b in blocks.values()
                            if _held_only_by(b, readers, pending)
                        ),
                        None,
                    )
                return next(iter(blocks.values()))
            self._unexpected_blocks_type(blocks)
        return None

    def get_all_blocks(self, key: BlockHashWithGroupId) -> list[KVCacheBlock]:
        """Get every block cached under the given block hash key."""
        blocks = self._cache.get(key)
        if blocks is None:
            return []
        if isinstance(blocks, KVCacheBlock):
            return [blocks]
        if isinstance(blocks, dict):
            return list(blocks.values())
        self._unexpected_blocks_type(blocks)
        return []

    def contain(self, key: BlockHashWithGroupId, block_id: int) -> bool:
        """
        Checks whether the key maps to the given block ID.
        """
        blocks = self._cache.get(key)
        if blocks is None:
            return False
        if isinstance(blocks, KVCacheBlock):
            return blocks.block_id == block_id
        if isinstance(blocks, dict):
            return block_id in blocks
        self._unexpected_blocks_type(blocks)
        return False

    def insert(self, key: BlockHashWithGroupId, block: KVCacheBlock) -> None:
        """
        Inserts the KVCacheBlock to the cache
        """
        blocks = self._cache.get(key)
        if blocks is None:
            # When key is not found, attach a single block to the key
            self._cache[key] = block
            if self._tracked_suffixes and key[-4:] in self._tracked_suffixes:
                prefix = key[:-4]
                self._prefix_counts[prefix] = self._prefix_counts.get(prefix, 0) + 1
        elif isinstance(blocks, KVCacheBlock):
            # If there's a block with the same key, merge the original block
            # and the new block into a dict
            self._cache[key] = {blocks.block_id: blocks, block.block_id: block}
        elif isinstance(blocks, dict):
            # If it's already a dict, simply insert the block
            blocks[block.block_id] = block
        else:
            self._unexpected_blocks_type(blocks)

    def pop(self, key: BlockHashWithGroupId, block_id: int) -> KVCacheBlock | None:
        """
        Checks if block_hash exists and pop block_id from the cache
        """
        blocks = self._cache.pop(key, None)
        if blocks is None:
            # block_hash not found in the cache
            return None
        # TODO(Jialin): If key is found, block_id should always present
        # in blocks. We currently keep the original behaviour for safety.
        #
        # Will add block_id == blocks.block_id assertion and
        # use del blocks[block_id] instead as followup.
        if isinstance(blocks, KVCacheBlock):
            if blocks.block_id == block_id:
                if self._tracked_suffixes and key[-4:] in self._tracked_suffixes:
                    prefix = key[:-4]
                    cnt = self._prefix_counts.get(prefix, 0)
                    if cnt <= 1:
                        self._prefix_counts.pop(prefix, None)
                    else:
                        self._prefix_counts[prefix] = cnt - 1
                return blocks
            # If the single block ID doesn't match, we should put the
            # block back (it should happen rarely)
            self._cache[key] = blocks
            return None
        if isinstance(blocks, dict):
            # Try to pop block_id from the block dict, and if dict still
            # contain blocks, put back to the cache.
            block = blocks.pop(block_id, None)
            if len(blocks) > 0:
                self._cache[key] = blocks
            elif self._tracked_suffixes and key[-4:] in self._tracked_suffixes:
                prefix = key[:-4]
                cnt = self._prefix_counts.get(prefix, 0)
                if cnt <= 1:
                    self._prefix_counts.pop(prefix, None)
                else:
                    self._prefix_counts[prefix] = cnt - 1
            return block
        self._unexpected_blocks_type(blocks)
        return None

    def __len__(self) -> int:
        return len(self._cache)

    def blocks(self) -> list[KVCacheBlock]:
        """All cached blocks, deduplicated across hash keys."""
        unique: dict[int, KVCacheBlock] = {}
        for blocks in self._cache.values():
            if isinstance(blocks, KVCacheBlock):
                unique[blocks.block_id] = blocks
            elif isinstance(blocks, dict):
                unique.update(blocks)
            else:
                self._unexpected_blocks_type(blocks)
        return list(unique.values())

    def _unexpected_blocks_type(self, blocks: Any) -> None:
        raise AssertionError(f"Invalid KV cache block type {type(blocks)}")


class BlockPool:
    """BlockPool that manages KVCacheBlocks.
    It provides methods to allocate, free and cache the kv cache blocks. The
    free_block_queue stores the free blocks in eviction order to enable
    allocation, free, and cache eviction. The cached_block_hash_to_block
    maps between block hash and cached block to support finding cached blocks
    by their block hash.

    Args:
        num_gpu_blocks: The number of blocks in the pool.
        enable_caching: Whether to enable prefix caching.
        hash_block_size: The block size of which the block hashes are computed.
            The actual block size usually equals hash_block_size, but in cases
            where different KV cache groups have different block sizes, the
            actual block size can be a multiple of hash_block_size.
        enable_kv_cache_events: Whether to enable kv cache events.
        metrics_collector: Optional metrics collector for tracking block residency.
        prefix_cache_ratio: Soft cap on cached-block residency as a fraction
            of ``num_gpu_blocks``; registrations beyond the cap evict the
            oldest cached free blocks first. 0 disables the cap (native APC
            behavior). Allocation pressure is unaffected.
        require_free_cache_hits: Only reuse unreferenced cached blocks when an
            active request may overwrite its physical KV through writeback.
    """

    def __init__(
        self,
        num_gpu_blocks: int,
        enable_caching: bool,
        hash_block_size: int,
        enable_kv_cache_events: bool = False,
        metrics_collector: KVCacheMetricsCollector | None = None,
        namespace_id: int | None = None,
        prefix_cache_ratio: float = 0.0,
        require_free_cache_hits: bool = False,
    ):
        assert isinstance(num_gpu_blocks, int) and num_gpu_blocks > 0
        if namespace_id is not None and namespace_id < 0:
            raise ValueError("namespace_id must be non-negative")
        if not 0.0 <= prefix_cache_ratio <= 1.0:
            raise ValueError(
                f"prefix_cache_ratio must be in [0, 1], got {prefix_cache_ratio}."
            )
        self.namespace_id = namespace_id
        self.num_gpu_blocks = num_gpu_blocks
        self.enable_caching = enable_caching
        self.require_free_cache_hits = require_free_cache_hits
        # References that only read a block (export pins), by block object.
        # With require_free_cache_hits, a block nothing else holds has no
        # writer either, so it may still serve a hit.
        self.reader_pins: Mapping[int, int] | None = None
        # While set, free_blocks() calls are queued here instead of applied
        # (see capture_frees); shared with the namespaces.
        self.free_sink: list[tuple[BlockPool, list[KVCacheBlock]]] | None = None
        # References that queued free_blocks() calls will drop, by block
        # object: their holders are done with the block, so like reader_pins
        # they neither block a hit nor make a block unstable.
        self.pending_free_refs: Counter[int] = Counter()
        self.hash_block_size = hash_block_size
        self._prefix_cache_ratio = prefix_cache_ratio
        # Blocks whose bytes back live prefix-cache entries, counted once per
        # physical block (bundle siblings register several group keys on one
        # block but share it).
        self.cached_block_count = 0
        self.prefix_cache_quota_evictions = 0
        self.eviction_epoch = 0
        # Namespace pools account into the root pool's quota.
        self._quota_root: BlockPool | None = None
        # All kv-cache blocks.
        self.blocks: list[KVCacheBlock] = [
            KVCacheBlock(idx) for idx in range(num_gpu_blocks)
        ]
        # Free block queue that constructs and manipulates a doubly linked
        # list of free blocks (including eviction candidates when caching is
        # enabled).
        self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)

        # Cache for block lookup
        self.cached_block_hash_to_block: BlockHashToBlockMap = BlockHashToBlockMap()
        self.cached_block_hashes_by_block: dict[int, set[BlockHashWithGroupId]] = {}
        # Block id -> {group suffix (a key's last 4 bytes): the block's
        # recorded key (primary or extra) with that suffix, or a set of them
        # when there are several}. The union keeps the common single-key case
        # free of per-entry containers.
        self.key_groups_by_block: dict[
            int, dict[bytes, BlockHashWithGroupId | set[BlockHashWithGroupId]]
        ] = {}

        # To represent a placeholder block with block_id=0.
        # The ref_cnt of null_block is not maintained, needs special care to
        # avoid freeing it.
        self.null_block = self.free_block_queue.popleft()
        self.null_block.is_null = True

        self.enable_kv_cache_events = enable_kv_cache_events
        self.kv_event_queue: list[KVCacheEvent] = []

        self.metrics_collector = metrics_collector
        self.namespace_pools: dict[int, BlockPoolNamespace] = {}
        self._namespace_owner_by_block_object: dict[int, BlockPoolNamespace] = {}
        # Groups whose pages at one position live in one physical block, so a
        # hit must resolve all of them to that block (see set_bundle_group_ids).
        self.bundle_group_ids: tuple[int, ...] = ()
        self._bundle_group_set: frozenset[int] = frozenset()
        self._bundle_group_suffixes: frozenset[bytes] = frozenset()
        self._bundle_ordered_suffixes: tuple[bytes, ...] = ()
        self._bundle_first_suffix: bytes = b""
        self._bundle_counts_by_block: dict[int, dict[bytes, int]] = {}
        self._bundle_complete: dict[int, bytes | set[bytes]] = {}
        self._compact_bundle_blocks: dict[int, BlockHash] = {}
        # Groups tracked for O(1) all-group prefix-hit checks (works for both
        # bundled and external-hit per-layer C4A layouts).
        self._tracked_group_ids: tuple[int, ...] = ()
        self._tracked_group_set: frozenset[int] = frozenset()
        self._tracked_group_suffixes: frozenset[bytes] = frozenset()

    def set_tracked_group_ids(self, group_ids: Iterable[int]) -> None:
        """Track per-prefix live group counts in ``cached_block_hash_to_block``."""
        self._tracked_group_ids = tuple(sorted(group_ids))
        self._tracked_group_set = frozenset(self._tracked_group_ids)
        self._tracked_group_suffixes = frozenset(
            gid.to_bytes(4, "big", signed=False) for gid in self._tracked_group_ids
        )
        self.cached_block_hash_to_block.set_tracked_suffixes(
            self._tracked_group_suffixes
        )

    def set_bundle_group_ids(self, group_ids: Iterable[int]) -> None:
        """Make prefix hits resolve these groups to one shared block.

        Each group registers its own ``(hash, group_id)`` key on the shared
        block, and a key can have duplicate copies (the same prefix computed
        by concurrent requests). A slot overwrite drops one group's key and a
        restore re-registers it, so the groups' copies can differ in set and
        order; resolving each key on its own may then pick different blocks.
        """
        self.bundle_group_ids = tuple(sorted(group_ids))
        self._bundle_group_set = frozenset(self.bundle_group_ids)
        self._bundle_ordered_suffixes = tuple(
            gid.to_bytes(4, "big", signed=False) for gid in self.bundle_group_ids
        )
        self._bundle_group_suffixes = frozenset(self._bundle_ordered_suffixes)
        self._bundle_first_suffix = (
            self._bundle_ordered_suffixes[0]
            if self._bundle_ordered_suffixes
            else b""
        )
        self._compact_bundle_blocks.clear()
        self._bundle_counts_by_block.clear()
        self._bundle_complete.clear()
        if self._bundle_group_suffixes:
            for block_id, groups in self.key_groups_by_block.items():
                for suffix, held in groups.items():
                    if suffix not in self._bundle_group_suffixes:
                        continue
                    if isinstance(held, set):
                        for key in held:
                            self._bundle_add_key(block_id, key)
                    else:
                        self._bundle_add_key(block_id, held)

    def _bundle_add_key(self, block_id: int, key: BlockHashWithGroupId) -> None:
        if (
            not self._bundle_group_suffixes
            or key[-4:] not in self._bundle_group_suffixes
        ):
            return
        prefix = key[:-4]
        counts = self._bundle_counts_by_block.get(block_id)
        if counts is None:
            self._bundle_counts_by_block[block_id] = {prefix: 1}
            cnt = 1
        else:
            cnt = counts.get(prefix, 0) + 1
            counts[prefix] = cnt
        if cnt == len(self.bundle_group_ids):
            cur = self._bundle_complete.get(block_id)
            if cur is None:
                self._bundle_complete[block_id] = prefix
            elif isinstance(cur, set):
                cur.add(prefix)
            elif cur != prefix:
                self._bundle_complete[block_id] = {cur, prefix}

    def _bundle_remove_key(self, block_id: int, key: BlockHashWithGroupId) -> None:
        if (
            not self._bundle_group_suffixes
            or key[-4:] not in self._bundle_group_suffixes
        ):
            return
        counts = self._bundle_counts_by_block.get(block_id)
        if counts is None:
            return
        prefix = key[:-4]
        cnt = counts.get(prefix, 0)
        if cnt <= 1:
            counts.pop(prefix, None)
            if not counts:
                self._bundle_counts_by_block.pop(block_id, None)
        else:
            counts[prefix] = cnt - 1
        if cnt == len(self.bundle_group_ids):
            cur = self._bundle_complete.get(block_id)
            if cur == prefix:
                del self._bundle_complete[block_id]
            elif isinstance(cur, set):
                cur.discard(prefix)
                if not cur:
                    del self._bundle_complete[block_id]
                elif len(cur) == 1:
                    self._bundle_complete[block_id] = next(iter(cur))

    def get_or_create_namespace(
        self,
        namespace_id: int,
        *,
        enable_caching: bool = False,
    ) -> "BlockPoolNamespace":
        """Get the independent allocator for one packed tensor slot."""
        namespace = self.namespace_pools.get(namespace_id)
        if namespace is not None:
            if namespace.enable_caching != enable_caching:
                raise ValueError(
                    f"Namespace {namespace_id} already exists with "
                    f"enable_caching={namespace.enable_caching}."
                )
            return namespace
        namespace = BlockPoolNamespace(
            namespace_id=namespace_id,
            num_gpu_blocks=self.num_gpu_blocks,
            enable_caching=enable_caching,
            hash_block_size=self.hash_block_size,
            enable_kv_cache_events=self.enable_kv_cache_events,
            metrics_collector=self.metrics_collector,
            require_free_cache_hits=self.require_free_cache_hits,
        )
        namespace._quota_root = self
        namespace.pending_free_refs = self.pending_free_refs
        namespace.free_sink = self.free_sink
        self.namespace_pools[namespace_id] = namespace
        self._namespace_owner_by_block_object.update(
            (id(block), namespace) for block in namespace.blocks
        )
        return namespace

    def get_namespace(self, namespace_id: int) -> "BlockPoolNamespace":
        """Return an existing namespace allocator."""
        try:
            return self.namespace_pools[namespace_id]
        except KeyError as exc:
            raise KeyError(f"Unknown block-pool namespace {namespace_id}") from exc

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        """Get the cached block by the block hash for each group in
        `kv_cache_group_ids`, or None if cache miss for any group.
        If there are duplicates, return the first eligible physical copy.

        Args:
            block_hash: The hash value of the block.
            kv_cache_group_ids: The ids of the KV cache groups.

        Returns:
            The cached blocks if exists, or None.
        """
        cached_blocks = []
        bundle_block: KVCacheBlock | None = None
        for group_id in kv_cache_group_ids:
            if group_id in self._bundle_group_set:
                if bundle_block is None:
                    bundle_block = self._get_bundle_block(block_hash)
                    if bundle_block is None:
                        return None
                cached_blocks.append(bundle_block)
                continue
            block_hash_with_group_id = make_block_hash_with_group_id(
                block_hash, group_id
            )
            group_pool = self.namespace_pools.get(group_id, self)
            # A live writer can swap this block's bytes after another request
            # installs a hit. Hash eviction cannot revoke that installed reference.
            block = group_pool.cached_block_hash_to_block.get_one_block(
                block_hash_with_group_id,
                require_free=group_pool.require_free_cache_hits,
                readers=self.reader_pins,
                pending=self.pending_free_refs,
            )
            if not block:
                return None
            cached_blocks.append(block)
        return cached_blocks

    def _get_bundle_block(self, block_hash: BlockHash) -> KVCacheBlock | None:
        """Return the first eligible block keyed for every bundle group."""
        cache = self.cached_block_hash_to_block
        first_key = BlockHashWithGroupId(block_hash + self._bundle_first_suffix)
        complete = self._bundle_complete
        req_free = self.require_free_cache_hits
        for block in cache.get_all_blocks(first_key):
            cur = complete.get(block.block_id)
            if cur is None or (
                cur != block_hash
                and not (isinstance(cur, set) and block_hash in cur)
            ):
                continue
            if req_free and not _held_only_by(
                block, self.reader_pins, self.pending_free_refs
            ):
                continue
            return block
        return None

    def cache_full_blocks(
        self,
        request: Request,
        blocks: list[KVCacheBlock],
        num_cached_blocks: int,
        num_full_blocks: int,
        block_size: int,
        kv_cache_group_id: int,
        block_mask: list[bool] | None = None,
    ) -> None:
        """Cache a list of full blocks for prefix caching.
        This function takes a list of blocks that will have their block hash
        metadata to be updated and cached. Given a request, it updates the
        metadata for each block and caching it in the
        `cached_block_hash_to_block`.
        The block hashes values are computed by the Request object immediately
        when it is created and when new tokens are appended.

        Args:
            request: The request to cache the blocks.
            blocks: All blocks in the request.
            num_cached_blocks: The number of blocks that are already cached.
            num_full_blocks: The number of blocks that are full and should
                be cached after this function.
            block_size: Number of tokens in each block.
            kv_cache_group_id: The id of the KV cache group.
            block_mask: Optional mask aligned with
                ``blocks[num_cached_blocks:num_full_blocks]``. When provided,
                blocks where the mask is False are skipped (treated like null
                blocks). Used by groups whose ``find_longest_cache_hit`` only
                consults a subset of blocks (e.g. SWA tail-window), so blocks
                that can never serve a hit stay out of the prefix-cache hash
                map.
        """
        if num_cached_blocks >= num_full_blocks:
            return
        new_full_blocks = blocks[num_cached_blocks:num_full_blocks]
        assert block_mask is None or len(block_mask) == len(new_full_blocks)
        if (self._quota_root or self)._prefix_cache_ratio > 0.0:
            self._enforce_cache_quota(
                len(
                    {
                        id(blk)
                        for i, blk in enumerate(new_full_blocks)
                        if not blk.is_null
                        and blk.block_hash is None
                        and (block_mask is None or block_mask[i])
                    }
                )
            )
        if block_size == self.hash_block_size:
            # Common case.
            block_hashes: BlockHashList = request.block_hashes
        else:
            # block_size is a multiple of hash_block_size. This happens when
            # different KV cache groups have different block sizes.
            assert block_size % self.hash_block_size == 0
            block_hashes = BlockHashListWithBlockSize(
                request.block_hashes, self.hash_block_size, block_size
            )
        assert len(block_hashes) >= num_full_blocks

        new_block_hashes = block_hashes[num_cached_blocks:num_full_blocks]
        new_hashes: list[ExternalBlockHash] | None = (
            [] if self.enable_kv_cache_events else None
        )
        # A key is its block hash followed by this suffix.
        group_suffix = make_block_hash_with_group_id(BlockHash(b""), kv_cache_group_id)
        for i, blk in enumerate(new_full_blocks):
            # Some blocks may be null or masked out when enabling sparse attention
            # like sliding window attention, or Mamba models with prefix-caching
            # in align mode. We skip null blocks here.
            if blk.is_null or (block_mask is not None and not block_mask[i]):
                continue
            block_hash = new_block_hashes[i]
            num_hash_tokens = (num_cached_blocks + i + 1) * block_size

            # Update and added the full block to the cache.
            block_hash_with_group_id = BlockHashWithGroupId(block_hash + group_suffix)
            if blk.block_hash is not None:
                if blk.block_hash == block_hash_with_group_id:
                    # Idempotent re-registration for this group: nothing to do.
                    continue
                if blk.block_hash[-4:] != group_suffix:
                    # Bundle sibling group: one physical block serves several
                    # KV cache groups (C4ABundleAllocator), each registering
                    # its own (hash, group_id) key for the same bytes. Keep
                    # every sibling's entry and only add this one — removing
                    # them here would evict the earlier siblings' keys and
                    # make the block permanently un-hittable for them.
                    pass
                else:
                    # Same group: normally only partial->full promotion of the
                    # same cache block has a prior hash, but under C4A swap +
                    # high KV pressure a stale full-block hash can remain on a
                    # reused block. Evict the stale entry cleanly instead of
                    # crashing the engine.
                    if not (
                        blk.block_hash_num_tokens is not None
                        and blk.block_hash_num_tokens < num_hash_tokens
                    ):
                        logger.warning(
                            "cache_full_blocks: replacing stale same-group hash "
                            "on block_id=%d (prev_num_tokens=%s, new=%d)",
                            blk.block_id,
                            blk.block_hash_num_tokens,
                            num_hash_tokens,
                        )
                    removed_hashes = self._remove_cached_block_hashes(blk)
                    self._emit_block_removed_events(removed_hashes)
            self._insert_block_hash(
                block_hash_with_group_id,
                blk,
                num_tokens=num_hash_tokens,
            )
            if new_hashes is not None:
                new_hashes.append(maybe_convert_block_hash(block_hash))

        if self.enable_kv_cache_events:
            if num_cached_blocks == 0:
                parent_block_hash: ExternalBlockHash | None = None
            else:
                parent_block_hash = maybe_convert_block_hash(
                    block_hashes[num_cached_blocks - 1]
                )

            # Calculate token range for the blocks being cached
            start_token_idx = num_cached_blocks * block_size
            end_token_idx = num_full_blocks * block_size

            # Generate extra keys for each block individually.
            # Each block may have different extra_keys (e.g., different MM
            # features, or cache_salt only for the first block).
            # Skip null/masked-out blocks to match the length of new_hashes.
            extra_keys_list: list[tuple[Any, ...] | None] = []
            curr_mm_idx = 0
            for i in range(num_cached_blocks, num_full_blocks):
                if blocks[i].is_null:
                    continue
                if block_mask is not None and not block_mask[i - num_cached_blocks]:
                    continue
                block_start = i * block_size
                block_end = block_start + block_size
                extra_keys, curr_mm_idx = generate_block_hash_extra_keys(
                    request, block_start, block_end, curr_mm_idx
                )
                extra_keys_list.append(extra_keys)

            self.kv_event_queue.append(
                BlockStored(
                    block_hashes=new_hashes,
                    parent_block_hash=parent_block_hash,
                    token_ids=request.all_token_ids[start_token_idx:end_token_idx],
                    block_size=block_size,
                    lora_id=request.lora_request.adapter_id
                    if request.lora_request
                    else None,
                    medium=MEDIUM_GPU,
                    lora_name=request.lora_request.name
                    if request.lora_request
                    else None,
                    extra_keys=extra_keys_list if extra_keys_list else None,
                    group_idx=kv_cache_group_id,
                )
            )

    def cache_full_blocks_bundle(
        self,
        request: Request,
        blocks: list[KVCacheBlock],
        num_cached_blocks: int,
        num_full_blocks: int,
        block_size: int,
        kv_cache_group_ids: Sequence[int],
    ) -> None:
        """Bulk-register ``kv_cache_group_ids`` on shared physical blocks."""
        if num_cached_blocks >= num_full_blocks or not kv_cache_group_ids:
            return
        new_full_blocks = blocks[num_cached_blocks:num_full_blocks]
        if (self._quota_root or self)._prefix_cache_ratio > 0.0:
            self._enforce_cache_quota(
                len(
                    {
                        id(blk)
                        for blk in new_full_blocks
                        if not blk.is_null and blk.block_hash is None
                    }
                )
            )
        if block_size == self.hash_block_size:
            block_hashes: BlockHashList = request.block_hashes
        else:
            assert block_size % self.hash_block_size == 0
            block_hashes = BlockHashListWithBlockSize(
                request.block_hashes, self.hash_block_size, block_size
            )
        assert len(block_hashes) >= num_full_blocks
        new_block_hashes = block_hashes[num_cached_blocks:num_full_blocks]

        suffixes = tuple(
            gid.to_bytes(4, "big", signed=False) for gid in kv_cache_group_ids
        )
        cache_map = self.cached_block_hash_to_block
        cache = cache_map._cache
        tracked = cache_map._tracked_suffixes
        prefix_counts = cache_map._prefix_counts
        all_tracked = bool(tracked) and all(s in tracked for s in suffixes)
        extras_by_block = self.cached_block_hashes_by_block
        key_groups = self.key_groups_by_block
        bundle_suffixes = self._bundle_group_suffixes
        all_bundle = (
            bool(bundle_suffixes)
            and len(suffixes) == len(bundle_suffixes)
            and all(s in bundle_suffixes for s in suffixes)
        )
        bundle_counts = self._bundle_counts_by_block
        bundle_complete = self._bundle_complete
        num_groups = len(suffixes)
        num_cached_added = 0

        if (
            all_bundle
            and all_tracked
            and not self.enable_kv_cache_events
            and num_groups > 1
        ):
            first_suffix = self._bundle_first_suffix
            compact = self._compact_bundle_blocks
            for i, blk in enumerate(new_full_blocks):
                if blk.is_null:
                    continue
                bh = new_block_hashes[i]
                num_hash_tokens = (num_cached_blocks + i + 1) * block_size
                if blk.block_hash is None:
                    first_key = BlockHashWithGroupId(bh + first_suffix)
                    blk.set_block_hash(first_key, num_tokens=num_hash_tokens)
                    bid = blk.block_id
                    num_cached_added += 1
                    compact[bid] = bh
                    bundle_complete[bid] = bh
                    existing = cache.get(first_key)
                    if existing is None:
                        cache[first_key] = blk
                        prefix_counts[bh] = prefix_counts.get(bh, 0) + num_groups
                    elif isinstance(existing, KVCacheBlock):
                        cache[first_key] = {existing.block_id: existing, bid: blk}
                        if existing.block_id not in compact:
                            self._materialize_compact_bundle(bid)
                    else:
                        existing[bid] = blk
                        if any(ebid not in compact for ebid in existing):
                            self._materialize_compact_bundle(bid)
                else:
                    if blk.block_id in compact:
                        if compact[blk.block_id] == bh:
                            continue
                        self._materialize_compact_bundle(blk.block_id)
                    for s in suffixes:
                        key = BlockHashWithGroupId(bh + s)
                        if blk.block_hash is not None:
                            if blk.block_hash == key:
                                continue
                            if blk.block_hash[-4:] == s:
                                removed = self._remove_cached_block_hashes(blk)
                                self._emit_block_removed_events(removed)
                        self._insert_block_hash(key, blk, num_tokens=num_hash_tokens)
            self.cached_block_count += num_cached_added
            return

        for i, blk in enumerate(new_full_blocks):
            if blk.is_null:
                continue
            bh = new_block_hashes[i]
            num_hash_tokens = (num_cached_blocks + i + 1) * block_size
            if blk.block_hash is None:
                keys = [BlockHashWithGroupId(bh + s) for s in suffixes]
                blk.set_block_hash(keys[0], num_tokens=num_hash_tokens)
                bid = blk.block_id
                num_cached_added += 1
                if num_groups > 1:
                    extras_by_block[bid] = set(keys[1:])
                key_groups[bid] = dict(zip(suffixes, keys))
                added_new = 0
                for k in keys:
                    existing = cache.get(k)
                    if existing is None:
                        cache[k] = blk
                        added_new += 1
                    elif isinstance(existing, KVCacheBlock):
                        cache[k] = {existing.block_id: existing, bid: blk}
                    else:
                        existing[bid] = blk
                if all_tracked:
                    if added_new:
                        prefix_counts[bh] = prefix_counts.get(bh, 0) + added_new
                elif tracked and added_new:
                    for s, k in zip(suffixes, keys):
                        if s in tracked and cache.get(k) is blk:
                            prefix_counts[bh] = prefix_counts.get(bh, 0) + 1
                if all_bundle:
                    bundle_counts[bid] = {bh: num_groups}
                    bundle_complete[bid] = bh
                elif bundle_suffixes:
                    for k in keys:
                        self._bundle_add_key(bid, k)
            else:
                for s in suffixes:
                    key = BlockHashWithGroupId(bh + s)
                    if blk.block_hash is not None:
                        if blk.block_hash == key:
                            continue
                        if blk.block_hash[-4:] == s:
                            removed = self._remove_cached_block_hashes(blk)
                            self._emit_block_removed_events(removed)
                    self._insert_block_hash(key, blk, num_tokens=num_hash_tokens)
        self.cached_block_count += num_cached_added

    def cache_partial_block(
        self,
        request: Request,
        block: KVCacheBlock,
        num_tokens: int,
        kv_cache_group_id: int,
        block_size: int,
    ) -> BlockHashWithGroupId | None:
        """Register a partial prefix-cache entry for an existing block.

        Prefix-cache keys normally identify full cache blocks. A partial entry
        makes an existing cache block reachable from a fine-grained prefix
        boundary inside that block without allocating or copying a new
        ``KVCacheBlock``.

        The partial entry is lookup metadata owned by ``block``. If ``block``
        has no primary hash, the key becomes its primary hash. If the block
        already has a primary hash, the partial entry is tracked in
        ``cached_block_hashes_by_block`` so eviction, reset, and promotion can
        remove every hash key that points to the block.

        Args:
            request: Request whose token IDs and block hashes define the
                partial entry.
            block: Existing cache block to make reachable from the partial
                prefix boundary.
            num_tokens: Prefix length represented by the partial entry. It
                must be a positive multiple of ``self.hash_block_size`` and
                cannot exceed the request's computed block hashes.
            kv_cache_group_id: KV cache group that owns the partial entry.
            block_size: Cache block size for the owning group. The partial
                entry hash itself is always the prefix-chain hash at
                ``num_tokens``; ``block_size`` is used to assert that the
                entry is partial within the owning cache block.

        Returns:
            The hash key with group ID if a partial entry can be registered;
            otherwise ``None`` for null blocks.
        """
        if block.is_null:
            return None

        if (self._quota_root or self)._prefix_cache_ratio > 0.0:
            self._enforce_cache_quota(int(block.block_hash is None))

        assert block_size > self.hash_block_size
        assert block_size % self.hash_block_size == 0
        assert num_tokens % block_size != 0
        block_hash = self._get_partial_block_hash(request, num_tokens)
        num_hash_blocks = num_tokens // self.hash_block_size
        block_hash_with_group_id = make_block_hash_with_group_id(
            block_hash, kv_cache_group_id
        )
        already_cached = block.block_hash == block_hash_with_group_id or (
            self.cached_block_hash_to_block.contain(
                block_hash_with_group_id, block.block_id
            )
        )
        if (
            not already_cached
            and block.block_hash is not None
            and block.block_hash_num_tokens is not None
            and block.block_hash_num_tokens < num_hash_blocks * self.hash_block_size
        ):
            removed_hashes = self._remove_cached_block_hashes(block)
            self._emit_block_removed_events(removed_hashes)
        self._insert_block_hash(
            block_hash_with_group_id,
            block,
            num_tokens=num_hash_blocks * self.hash_block_size,
        )
        if self.enable_kv_cache_events and not already_cached:
            parent_hash, block_start = self._get_partial_block_parent_hash_and_start(
                request, num_tokens
            )
            parent_block_hash = (
                maybe_convert_block_hash(parent_hash)
                if parent_hash is not None
                else None
            )
            block_end = num_tokens
            curr_mm_idx = -1 if block_start > 0 else 0
            extra_keys, _ = generate_block_hash_extra_keys(
                request, block_start, block_end, curr_mm_idx
            )
            self.kv_event_queue.append(
                BlockStored(
                    block_hashes=[maybe_convert_block_hash(block_hash)],
                    parent_block_hash=parent_block_hash,
                    token_ids=request.all_token_ids[block_start:block_end],
                    block_size=block_end - block_start,
                    lora_id=request.lora_request.adapter_id
                    if request.lora_request
                    else None,
                    medium=MEDIUM_GPU,
                    lora_name=request.lora_request.name
                    if request.lora_request
                    else None,
                    extra_keys=[extra_keys],
                    group_idx=kv_cache_group_id,
                )
            )
        return block_hash_with_group_id

    def _get_partial_block_hash(
        self,
        request: Request,
        num_tokens: int,
    ) -> BlockHash:
        assert num_tokens % self.hash_block_size == 0
        num_hash_blocks = num_tokens // self.hash_block_size
        assert 0 < num_hash_blocks <= len(request.block_hashes)

        # Each hash_block_size hash chains over its full prefix, so the partial
        # entry for any group block size is the hash at that prefix boundary.
        return request.block_hashes[num_hash_blocks - 1]

    def _get_partial_block_parent_hash_and_start(
        self,
        request: Request,
        num_tokens: int,
    ) -> tuple[BlockHash | None, int]:
        num_hash_blocks = num_tokens // self.hash_block_size
        parent_hash = (
            request.block_hashes[num_hash_blocks - 2] if num_hash_blocks > 1 else None
        )
        block_start = (num_hash_blocks - 1) * self.hash_block_size
        return parent_hash, block_start

    def _materialize_compact_bundle(self, block_id: int) -> None:
        """Expand a compact bundle entry (and any duplicate blocks sharing its
        prefix) into explicit per-group entries for partial eviction/relocation."""
        bh = self._compact_bundle_blocks.get(block_id)
        if bh is None:
            return
        cache = self.cached_block_hash_to_block._cache
        ordered = self._bundle_ordered_suffixes
        first_key = BlockHashWithGroupId(bh + ordered[0])
        existing = cache.get(first_key)
        if isinstance(existing, dict):
            bids = [b for b in existing if self._compact_bundle_blocks.get(b) == bh]
        else:
            bids = [block_id]
        keys = [BlockHashWithGroupId(bh + s) for s in ordered]
        tail_keys = keys[1:]
        num_groups = len(ordered)
        extras_by_block = self.cached_block_hashes_by_block
        key_groups = self.key_groups_by_block
        bundle_counts = self._bundle_counts_by_block
        for bid in bids:
            if self._compact_bundle_blocks.pop(bid, None) is None:
                continue
            blk = self.blocks[bid]
            if tail_keys:
                extras_by_block[bid] = set(tail_keys)
            key_groups[bid] = dict(zip(ordered, keys))
            bundle_counts[bid] = {bh: num_groups}
            for k in tail_keys:
                cur = cache.get(k)
                if cur is None:
                    cache[k] = blk
                elif isinstance(cur, KVCacheBlock):
                    if cur is not blk:
                        cache[k] = {cur.block_id: cur, bid: blk}
                else:
                    cur[bid] = blk

    def _remove_cached_block_hashes(
        self,
        block: KVCacheBlock,
    ) -> list[BlockHashWithGroupId]:
        bid = block.block_id
        compact_bh = self._compact_bundle_blocks.pop(bid, None)
        if compact_bh is not None:
            primary = block.block_hash
            self._bundle_complete.pop(bid, None)
            cache_map = self.cached_block_hash_to_block
            cache = cache_map._cache
            if primary is not None:
                val = cache.pop(primary, None)
                if val is block:
                    num_groups = len(self._bundle_ordered_suffixes)
                    pc = cache_map._prefix_counts
                    cnt = pc.get(compact_bh, 0)
                    if cnt <= num_groups:
                        pc.pop(compact_bh, None)
                    else:
                        pc[compact_bh] = cnt - num_groups
                elif val is not None:
                    if isinstance(val, KVCacheBlock):
                        cache[primary] = val
                    else:
                        val.pop(bid, None)
                        if val:
                            cache[primary] = val
                        else:
                            num_groups = len(self._bundle_ordered_suffixes)
                            pc = cache_map._prefix_counts
                            cnt = pc.get(compact_bh, 0)
                            if cnt <= num_groups:
                                pc.pop(compact_bh, None)
                            else:
                                pc[compact_bh] = cnt - num_groups
            block.reset_hash()
            self.cached_block_count -= 1
            self.eviction_epoch += 1
            return []
        primary = block.block_hash
        extras = self.cached_block_hashes_by_block.pop(bid, None)
        if primary is None and not extras:
            return []
        self.key_groups_by_block.pop(bid, None)
        if self._bundle_group_suffixes:
            self._bundle_counts_by_block.pop(bid, None)
            self._bundle_complete.pop(bid, None)

        if not self.enable_kv_cache_events:
            cache_map = self.cached_block_hash_to_block
            cache = cache_map._cache
            tracked = cache_map._tracked_suffixes
            prefix_counts = cache_map._prefix_counts
            p0 = primary[:-4] if primary is not None else None
            p0_dec = 0
            if primary is not None:
                val = cache.pop(primary, None)
                if val is block:
                    if tracked and primary[-4:] in tracked:
                        p0_dec += 1
                elif val is not None:
                    if isinstance(val, KVCacheBlock):
                        cache[primary] = val
                    else:
                        val.pop(bid, None)
                        if val:
                            cache[primary] = val
                        elif tracked and primary[-4:] in tracked:
                            p0_dec += 1
            if extras:
                for k in extras:
                    val = cache.pop(k, None)
                    if val is block:
                        if tracked and k[-4:] in tracked:
                            p = k[:-4]
                            if p == p0:
                                p0_dec += 1
                            else:
                                cnt = prefix_counts.get(p, 0)
                                if cnt <= 1:
                                    prefix_counts.pop(p, None)
                                else:
                                    prefix_counts[p] = cnt - 1
                    elif val is not None:
                        if isinstance(val, KVCacheBlock):
                            cache[k] = val
                        else:
                            val.pop(bid, None)
                            if val:
                                cache[k] = val
                            elif tracked and k[-4:] in tracked:
                                p = k[:-4]
                                if p == p0:
                                    p0_dec += 1
                                else:
                                    cnt = prefix_counts.get(p, 0)
                                    if cnt <= 1:
                                        prefix_counts.pop(p, None)
                                    else:
                                        prefix_counts[p] = cnt - 1
            if p0_dec and p0 is not None:
                cnt = prefix_counts.get(p0, 0)
                if cnt <= p0_dec:
                    prefix_counts.pop(p0, None)
                else:
                    prefix_counts[p0] = cnt - p0_dec
            block.reset_hash()
            self.cached_block_count -= 1
            self.eviction_epoch += 1
            return []

        block_hashes: list[BlockHashWithGroupId] = []
        if primary is not None:
            block_hashes.append(primary)
        if extras:
            block_hashes.extend(extras)
        removed_hashes: list[BlockHashWithGroupId] = []
        for block_hash in block_hashes:
            if (
                self.cached_block_hash_to_block.pop(block_hash, bid)
                is not None
            ):
                removed_hashes.append(block_hash)
        block.reset_hash()
        self.cached_block_count -= 1
        self.eviction_epoch += 1
        return removed_hashes

    def _emit_block_removed_events(
        self,
        block_hashes: list[BlockHashWithGroupId],
    ) -> None:
        if not self.enable_kv_cache_events:
            return
        for block_hash in block_hashes:
            self.kv_event_queue.append(
                BlockRemoved(
                    block_hashes=[maybe_convert_block_hash(get_block_hash(block_hash))],
                    medium=MEDIUM_GPU,
                    group_idx=get_group_id(block_hash),
                )
            )

    def _insert_block_hash(
        self,
        block_hash_with_group_id: BlockHashWithGroupId,
        block: KVCacheBlock,
        num_tokens: int | None,
    ) -> None:
        if block.block_id in self._compact_bundle_blocks:
            bh = self._compact_bundle_blocks[block.block_id]
            if (
                block_hash_with_group_id[:-4] == bh
                and block_hash_with_group_id[-4:] in self._bundle_group_suffixes
            ):
                return
            self._materialize_compact_bundle(block.block_id)
        if block.block_hash == block_hash_with_group_id:
            return

        if self.cached_block_hash_to_block.contain(
            block_hash_with_group_id, block.block_id
        ):
            return

        if block.block_hash is None:
            block.set_block_hash(block_hash_with_group_id, num_tokens=num_tokens)
            self.cached_block_count += 1
            recorded = True
        else:
            extras = self.cached_block_hashes_by_block.setdefault(block.block_id, set())
            num_extras = len(extras)
            extras.add(block_hash_with_group_id)
            recorded = len(extras) != num_extras
        self.cached_block_hash_to_block.insert(block_hash_with_group_id, block)
        if recorded:
            suffix = block_hash_with_group_id[-4:]
            groups = self.key_groups_by_block.get(block.block_id)
            if groups is None:
                self.key_groups_by_block[block.block_id] = {
                    suffix: block_hash_with_group_id
                }
            elif suffix not in groups:
                groups[suffix] = block_hash_with_group_id
            else:
                self._index_block_key(block.block_id, block_hash_with_group_id)
            if suffix in self._bundle_group_suffixes:
                self._bundle_add_key(block.block_id, block_hash_with_group_id)

    def _index_block_key(self, block_id: int, key: BlockHashWithGroupId) -> None:
        suffix = key[-4:]
        groups = self.key_groups_by_block.get(block_id)
        if groups is None:
            self.key_groups_by_block[block_id] = {suffix: key}
            return
        held = groups.get(suffix)
        if held is None:
            groups[suffix] = key
        elif isinstance(held, set):
            held.add(key)
        else:
            groups[suffix] = {held, key}

    def _unindex_block_key(self, block_id: int, key: BlockHashWithGroupId) -> None:
        groups = self.key_groups_by_block[block_id]
        suffix = key[-4:]
        held = groups[suffix]
        if isinstance(held, set):
            held.remove(key)
            if len(held) == 1:
                groups[suffix] = next(iter(held))
            return
        assert held == key
        del groups[suffix]
        if not groups:
            del self.key_groups_by_block[block_id]

    def _reindex_block_key(
        self, block_id: int, old: BlockHashWithGroupId, new: BlockHashWithGroupId
    ) -> None:
        groups = self.key_groups_by_block[block_id]
        suffix = old[-4:]
        if new[-4:] == suffix and not isinstance(groups[suffix], set):
            groups[suffix] = new
            return
        self._unindex_block_key(block_id, old)
        self._index_block_key(block_id, new)

    def reindex_block_keys(self, block_id: int) -> None:
        """Rebuild ``key_groups_by_block[block_id]`` from the block's keys."""
        groups = {
            suffix: next(iter(keys)) if len(keys) == 1 else set(keys)
            for suffix, keys in self.recount_block_key_groups(block_id).items()
        }
        if groups:
            self.key_groups_by_block[block_id] = groups
        else:
            self.key_groups_by_block.pop(block_id, None)

    def recount_block_key_groups(
        self, block_id: int
    ) -> dict[bytes, frozenset[BlockHashWithGroupId]]:
        """The block's recorded keys by group suffix, from its keys."""
        if block_id in self._compact_bundle_blocks:
            self._materialize_compact_bundle(block_id)
        keys: dict[bytes, set[BlockHashWithGroupId]] = {}
        primary = self.blocks[block_id].block_hash
        extras = self.cached_block_hashes_by_block.get(block_id, ())
        for key in (primary, *extras) if primary is not None else extras:
            keys.setdefault(key[-4:], set()).add(key)
        return {suffix: frozenset(group) for suffix, group in keys.items()}

    def indexed_block_key_groups(
        self, block_id: int
    ) -> dict[bytes, frozenset[BlockHashWithGroupId]]:
        """``key_groups_by_block[block_id]`` in the form of
        :meth:`recount_block_key_groups`."""
        if block_id in self._compact_bundle_blocks:
            self._materialize_compact_bundle(block_id)
        return {
            suffix: frozenset(held) if isinstance(held, set) else frozenset((held,))
            for suffix, held in self.key_groups_by_block.get(block_id, {}).items()
        }

    def relocate_block_keys(
        self,
        moves: Sequence[tuple[BlockHashWithGroupId, KVCacheBlock, KVCacheBlock]],
    ) -> int:
        """Move prefix-cache keys to the blocks that now hold their bytes.

        Each move ``(key, src, dst)`` re-points ``key`` from ``src`` to
        ``dst``; a key no longer on ``src`` (evicted meanwhile) is skipped.
        All keys are detached before any is attached, so a move list may swap
        keys between two blocks. The set of cached hashes is unchanged, so no
        KV cache event is emitted.

        Returns:
            The number of keys moved.
        """
        if self._compact_bundle_blocks:
            for _, src, dst in moves:
                if src.block_id in self._compact_bundle_blocks:
                    self._materialize_compact_bundle(src.block_id)
                if dst.block_id in self._compact_bundle_blocks:
                    self._materialize_compact_bundle(dst.block_id)
        detached: list[tuple[BlockHashWithGroupId, KVCacheBlock, int | None]] = []
        for key, src, dst in moves:
            if not self.cached_block_hash_to_block.contain(key, src.block_id):
                continue
            detached.append((key, dst, self._detach_block_key(key, src)))
        for key, dst, num_tokens in detached:
            self._insert_block_hash(key, dst, num_tokens=num_tokens)
        return len(detached)

    def _detach_block_key(
        self, key: BlockHashWithGroupId, block: KVCacheBlock
    ) -> int | None:
        """Unlink one recorded key from a block, keeping its other keys.

        Returns:
            The key's token count if it was the block's primary key.
        """
        self.cached_block_hash_to_block.pop(key, block.block_id)
        if block.block_hash != key:
            extras = self.cached_block_hashes_by_block[block.block_id]
            if key in extras:
                extras.remove(key)
                self._unindex_block_key(block.block_id, key)
                self._bundle_remove_key(block.block_id, key)
            if not extras:
                del self.cached_block_hashes_by_block[block.block_id]
            return None
        num_tokens = block.block_hash_num_tokens
        block.reset_hash()
        self._unindex_block_key(block.block_id, key)
        self._bundle_remove_key(block.block_id, key)
        extras = self.cached_block_hashes_by_block.get(block.block_id)
        if extras:
            promoted = extras.pop()
            if not extras:
                del self.cached_block_hashes_by_block[block.block_id]
            block.set_block_hash(promoted)
        else:
            self.cached_block_count -= 1
        return num_tokens

    def evict_block_group_keys(self, block_id: int, group_id: int) -> bool:
        """Evict the prefix-cache keys one KV cache group registered on a block.

        Bundle siblings register one key per group on a shared block, so a
        write into one group's slot invalidates only that group's key.

        Returns:
            True if a live key was evicted.
        """
        return bool(self.evict_block_groups_keys(block_id, (group_id,)))

    def evict_block_groups_keys(self, block_id: int, group_ids: Iterable[int]) -> int:
        """Evict the prefix-cache keys several KV cache groups registered on
        a block, as :meth:`evict_block_group_keys` would one group at a time.

        Returns:
            How many of the groups had a live key evicted.
        """
        if block_id in self._compact_bundle_blocks:
            self._materialize_compact_bundle(block_id)
        if block_id not in self.key_groups_by_block:
            return 0
        # A key ends with its group id as 4 big-endian bytes.
        return self.evict_block_suffix_keys(
            block_id, {group_id.to_bytes(4, "big") for group_id in group_ids}
        )

    def evict_block_suffix_keys(
        self, block_id: int, suffixes: set[bytes], scan: bool = False
    ) -> int:
        """:meth:`evict_block_groups_keys` for groups given as key suffixes.

        The keys to evict come from ``key_groups_by_block``, or with ``scan``
        from the block's own keys.

        Returns:
            How many of the groups had a live key evicted.
        """
        if block_id in self._compact_bundle_blocks:
            if self._bundle_group_suffixes.issubset(suffixes):
                self._remove_cached_block_hashes(self.blocks[block_id])
                return len(self._bundle_group_suffixes)
            self._materialize_compact_bundle(block_id)
        block = self.blocks[block_id]
        primary = block.block_hash
        extras = self.cached_block_hashes_by_block.get(block_id)
        groups = self.key_groups_by_block.get(block_id)
        if scan:
            doomed = [key for key in extras if key[-4:] in suffixes] if extras else []
            if primary is not None and primary[-4:] in suffixes:
                doomed.append(primary)
            if not doomed:
                return 0
            if groups is not None:
                for suffix in suffixes:
                    groups.pop(suffix, None)
        else:
            if groups is None:
                return 0
            doomed = []
            for suffix in suffixes:
                held = groups.pop(suffix, None)
                if held is None:
                    continue
                if isinstance(held, set):
                    doomed.extend(held)
                else:
                    doomed.append(held)
            if not doomed:
                return 0
        if groups is not None and not groups:
            del self.key_groups_by_block[block_id]
        if self._bundle_group_suffixes:
            for key in doomed:
                if key[-4:] in self._bundle_group_suffixes:
                    self._bundle_remove_key(block_id, key)
        self.eviction_epoch += 1
        drop_primary = primary is not None and primary[-4:] in suffixes
        cache = self.cached_block_hash_to_block
        live = [key for key in doomed if cache.pop(key, block_id) is not None]
        if extras is not None:
            num_extras_doomed = len(doomed) - drop_primary
            if num_extras_doomed == len(extras):
                del self.cached_block_hashes_by_block[block_id]
                extras = None
            elif num_extras_doomed:
                extras.difference_update(doomed)
        if drop_primary:
            block.reset_hash()
            if extras:
                promoted = extras.pop()
                if not extras:
                    del self.cached_block_hashes_by_block[block_id]
                block.set_block_hash(promoted)
            else:
                self.cached_block_count -= 1
        if block.block_hash is None and self.metrics_collector:
            self.metrics_collector.on_block_evicted(block, self.namespace_id)
        self._emit_block_removed_events(live)
        return len({key[-4:] for key in live})

    def swap_block_keys(
        self,
        swaps: Sequence[
            tuple[
                BlockHashWithGroupId | None,
                KVCacheBlock,
                BlockHashWithGroupId | None,
                KVCacheBlock,
            ]
        ],
    ) -> int:
        """Exchange keys between block pairs whose bytes were swapped.

        For each ``(key_a, a, key_b, b)``, ``key_a`` moves from ``a`` to ``b``
        and ``key_b`` from ``b`` to ``a``; either key may be None. Pairs whose
        keys each map to a single block and play the same role on both
        blocks are exchanged in place; the rest go through
        ``relocate_block_keys``.

        Returns:
            The number of keys moved.
        """
        if self._compact_bundle_blocks:
            for _, a, _, b in swaps:
                if a.block_id in self._compact_bundle_blocks:
                    self._materialize_compact_bundle(a.block_id)
                if b.block_id in self._compact_bundle_blocks:
                    self._materialize_compact_bundle(b.block_id)
        cache = self.cached_block_hash_to_block._cache
        extras_by_block = self.cached_block_hashes_by_block
        index = self.key_groups_by_block
        fallback: list[tuple[BlockHashWithGroupId, KVCacheBlock, KVCacheBlock]] = []
        moved = 0
        for key_a, a, key_b, b in swaps:
            if (
                key_a is not None
                and key_b is not None
                and cache.get(key_a) is a
                and cache.get(key_b) is b
            ):
                a_primary = a._block_hash == key_a
                if a_primary == (b._block_hash == key_b):
                    cache[key_a] = b
                    cache[key_b] = a
                    if a_primary:
                        a._block_hash, b._block_hash = key_b, key_a
                        a._block_hash_num_tokens, b._block_hash_num_tokens = (
                            b._block_hash_num_tokens,
                            a._block_hash_num_tokens,
                        )
                    else:
                        extras_a = extras_by_block[a.block_id]
                        extras_b = extras_by_block[b.block_id]
                        extras_a.remove(key_a)
                        extras_a.add(key_b)
                        extras_b.remove(key_b)
                        extras_b.add(key_a)
                    suffix = key_a[-4:]
                    groups_a = index[a.block_id]
                    groups_b = index[b.block_id]
                    if (
                        key_b[-4:] == suffix
                        and not isinstance(groups_a[suffix], set)
                        and not isinstance(groups_b[suffix], set)
                    ):
                        groups_a[suffix] = key_b
                        groups_b[suffix] = key_a
                    else:
                        self._reindex_block_key(a.block_id, key_a, key_b)
                        self._reindex_block_key(b.block_id, key_b, key_a)
                    if self._bundle_group_suffixes:
                        self._bundle_remove_key(a.block_id, key_a)
                        self._bundle_add_key(a.block_id, key_b)
                        self._bundle_remove_key(b.block_id, key_b)
                        self._bundle_add_key(b.block_id, key_a)
                    moved += 2
                    continue
            if key_a is not None:
                fallback.append((key_a, a, b))
            if key_b is not None:
                fallback.append((key_b, b, a))
        return moved + self.relocate_block_keys(fallback)

    def _cached_block_count_total(self) -> int:
        """Cached residency across this pool and its namespaces."""
        root = self._quota_root or self
        if root is not self:
            return root._cached_block_count_total()
        return self.cached_block_count + sum(
            pool.cached_block_count for pool in self.namespace_pools.values()
        )

    def _enforce_cache_quota(self, num_new: int) -> None:
        """Evict oldest cached free blocks until ``num_new`` more fit the cap.

        Only registration is bounded: this runs before a cache write, never
        on the allocation path, so allocation pressure can still reclaim any
        cached block through the normal free queue. Blocks currently pinned
        (ref_cnt > 0) are not evictable here; they count against the quota
        but are left alone.
        """
        root = self._quota_root or self
        if root is not self:
            root._enforce_cache_quota(num_new)
            return
        if self._prefix_cache_ratio <= 0.0 or num_new <= 0:
            return
        quota = int(self.num_gpu_blocks * self._prefix_cache_ratio)
        excess = self._cached_block_count_total() + num_new - quota
        if excess <= 0:
            return
        for pool in (self, *self.namespace_pools.values()):
            # Follow the allocator's current LRU without changing the free queue.
            queue = pool.free_block_queue
            block = queue.fake_free_list_head.next_free_block
            while excess > 0 and block is not queue.fake_free_list_tail:
                assert block is not None
                if block.ref_cnt == 0 and block.block_hash is not None:
                    pool._maybe_evict_cached_block(block)
                    self.prefix_cache_quota_evictions += 1
                    excess -= 1
                block = block.next_free_block
            if excess <= 0:
                break
        if excess > 0:
            # Only pinned cached blocks remain beyond the cap; registration
            # proceeds anyway — the soft cap never blocks computation.
            logger.debug(
                "prefix-cache quota overshoot: %d blocks over cap with only "
                "pinned entries left",
                excess,
            )

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """Get new blocks from the free block pool.

        Note that we do not check block cache in this function.

        Args:
            num_blocks: The number of blocks to allocate.

        Returns:
            A list of new block.
        """
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)

        # In order to only iterate the list once, we duplicated code a bit
        if self.enable_caching:
            for block in ret:
                self._maybe_evict_cached_block(block)
                assert block.ref_cnt == 0
                block.ref_cnt += 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block, self.namespace_id)
        else:
            for block in ret:
                assert block.ref_cnt == 0
                block.ref_cnt += 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block, self.namespace_id)
        if _POOL_TRACE and self.namespace_id is None:
            logger.info("ukvpop: ids=%s", [block.block_id for block in ret])
        return ret

    def _maybe_evict_cached_block(self, block: KVCacheBlock) -> bool:
        """
        If a block is cached in `cached_block_hash_to_block`, we reset its hash
        metadata and evict it from the cache.

        Args:
            block: The block to evict.

        Returns:
            True if the block is evicted, False otherwise.
        """
        # Clean up metrics tracking first to prevent leaks
        if self.metrics_collector:
            self.metrics_collector.on_block_evicted(block, self.namespace_id)

        evicted_hashes = self._remove_cached_block_hashes(block)
        if not evicted_hashes:
            # The block doesn't have hash, eviction is not needed
            return False

        self._emit_block_removed_events(evicted_hashes)
        return True

    def uncache_if_duplicate(self, block: KVCacheBlock) -> bool:
        """Uncache ``block`` if another block is cached under each of its keys.

        Its hashes stay cached, so no removal events are emitted.

        Returns:
            True if the block was uncached.
        """
        if block.block_id in self._compact_bundle_blocks:
            if block.block_hash is None or (
                len(self.cached_block_hash_to_block.get_all_blocks(block.block_hash))
                < 2
            ):
                return False
            if self.metrics_collector:
                self.metrics_collector.on_block_evicted(block, self.namespace_id)
            self._remove_cached_block_hashes(block)
            return True
        keys = [
            *((block.block_hash,) if block.block_hash is not None else ()),
            *self.cached_block_hashes_by_block.get(block.block_id, ()),
        ]
        if not keys or any(
            len(self.cached_block_hash_to_block.get_all_blocks(key)) < 2 for key in keys
        ):
            return False
        if self.metrics_collector:
            self.metrics_collector.on_block_evicted(block, self.namespace_id)
        self._remove_cached_block_hashes(block)
        return True

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        """Touch a block increases its reference count by 1, and may remove
        the block from the free queue. This is used when a block is hit by
        another request with the same prefix.

        Args:
            blocks: A list of blocks to touch.
        """
        for block in blocks:
            # ref_cnt=0 means this block is in the free list (i.e. eviction
            # candidate), so remove it.
            if block.ref_cnt == 0 and not block.is_null:
                self.free_block_queue.remove(block)
            block.ref_cnt += 1
            if self.metrics_collector:
                self.metrics_collector.on_block_accessed(block, self.namespace_id)

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        """Free a list of blocks. The blocks should be ordered by their
        eviction priority, where the first block will be evicted first.

        Args:
            ordered_blocks: A list of blocks to free ordered by their eviction
                priority.
        """
        if self.free_sink is not None:
            blocks = list(ordered_blocks)
            pending = self.pending_free_refs
            for block in blocks:
                if not block.is_null:
                    pending[id(block)] += 1
            self.free_sink.append((self, blocks))
            return
        local_blocks: list[KVCacheBlock] = []
        namespaced_blocks: dict[BlockPoolNamespace, list[KVCacheBlock]] = {}
        owners = self._namespace_owner_by_block_object
        if self.namespace_id is not None:
            # A namespace owns exactly the block objects of its own table, and
            # those belong to none of its sub-namespaces.
            own = self.blocks
            num_blocks = len(own)
            for block in ordered_blocks:
                block_id = block.block_id
                if not (0 <= block_id < num_blocks and own[block_id] is block):
                    raise ValueError(
                        f"Block {block_id} does not belong to namespace "
                        f"{self.namespace_id}"
                    )
                local_blocks.append(block)
        elif not owners:
            local_blocks.extend(ordered_blocks)
        else:
            for block in ordered_blocks:
                namespace = owners.get(id(block))
                if namespace is None:
                    local_blocks.append(block)
                else:
                    namespaced_blocks.setdefault(namespace, []).append(block)
        for namespace, blocks in namespaced_blocks.items():
            namespace.free_blocks(blocks)

        # Identify blocks with hash (LRU cache) and without it (will never match in APC)
        blocks_with_hash = []
        blocks_without_hash = []
        for block in local_blocks:
            block.ref_cnt -= 1
            if block.ref_cnt == 0 and not block.is_null:
                if block.block_hash is None:
                    blocks_without_hash.append(block)
                else:
                    blocks_with_hash.append(block)
        if _POOL_TRACE and self.namespace_id is None:
            returned = blocks_without_hash + blocks_with_hash
            if returned:
                logger.info("ukvret: ids=%s", [block.block_id for block in returned])

        # Blocks without hash always get evicted first - prepend them last to the tail
        self.free_block_queue.prepend_n(blocks_without_hash)
        self.free_block_queue.append_n(blocks_with_hash)

    def free_blocks_multi(
        self, ordered_blocks: Iterable[KVCacheBlock], ref_dec: int
    ) -> None:
        """Free ``ordered_blocks`` releasing ``ref_dec`` references per block."""
        if ref_dec <= 1:
            self.free_blocks(ordered_blocks)
            return
        if self.free_sink is not None:
            blocks = list(ordered_blocks)
            pending = self.pending_free_refs
            for block in blocks:
                if not block.is_null:
                    pending[id(block)] += ref_dec
            self.free_sink.append((self, blocks, ref_dec))  # type: ignore[arg-type]
            return
        if self.namespace_id is not None or self._namespace_owner_by_block_object:
            blocks = list(ordered_blocks)
            for _ in range(ref_dec):
                self.free_blocks(blocks)
            return
        blocks_with_hash = []
        blocks_without_hash = []
        for block in ordered_blocks:
            block.ref_cnt -= ref_dec
            if block.ref_cnt == 0 and not block.is_null:
                if block.block_hash is None:
                    blocks_without_hash.append(block)
                else:
                    blocks_with_hash.append(block)
        self.free_block_queue.prepend_n(blocks_without_hash)
        self.free_block_queue.append_n(blocks_with_hash)

    def free_blocks_weighted(
        self,
        ordered_blocks: Sequence[KVCacheBlock],
        ref_decs: Sequence[int],
    ) -> None:
        """Free ``ordered_blocks`` releasing ``ref_decs[i]`` references per block."""
        if not ordered_blocks:
            return
        if self.free_sink is not None:
            blocks = list(ordered_blocks)
            decs = list(ref_decs)
            pending = self.pending_free_refs
            for block, dec in zip(blocks, decs):
                if not block.is_null:
                    pending[id(block)] += dec
            self.free_sink.append((self, blocks, decs))  # type: ignore[arg-type]
            return
        if self.namespace_id is not None or self._namespace_owner_by_block_object:
            for block, dec in zip(ordered_blocks, ref_decs):
                for _ in range(dec):
                    self.free_blocks((block,))
            return
        blocks_with_hash = []
        blocks_without_hash = []
        for block, dec in zip(ordered_blocks, ref_decs):
            block.ref_cnt -= dec
            if block.ref_cnt == 0 and not block.is_null:
                if block.block_hash is None:
                    blocks_without_hash.append(block)
                else:
                    blocks_with_hash.append(block)
        self.free_block_queue.prepend_n(blocks_without_hash)
        self.free_block_queue.append_n(blocks_with_hash)

    def capture_frees(
        self, sink: list[tuple["BlockPool", list[KVCacheBlock]]] | None
    ) -> None:
        """Queue :meth:`free_blocks` calls on this pool and its namespaces in
        ``sink`` until called again with ``None``.

        A queued call only drops references whose holders are done with the
        blocks; :meth:`release_captured_frees` applies it later.
        """
        for pool in (self, *self.namespace_pools.values()):
            pool.free_sink = sink

    def release_captured_frees(
        self, captured: Iterable[tuple[Any, ...]]
    ) -> None:
        """Apply queued :meth:`free_blocks` calls in the order they were made."""
        assert self.free_sink is None
        pending = self.pending_free_refs
        for entry in captured:
            if len(entry) == 3:
                pool, blocks, ref_dec = entry
            else:
                pool, blocks = entry
                ref_dec = 1
            if isinstance(ref_dec, list):
                for block, dec in zip(blocks, ref_dec):
                    if not block.is_null:
                        count = pending[id(block)] - dec
                        if count:
                            pending[id(block)] = count
                        else:
                            del pending[id(block)]
                pool.free_blocks_weighted(blocks, ref_dec)
            else:
                for block in blocks:
                    if not block.is_null:
                        count = pending[id(block)] - ref_dec
                        if count:
                            pending[id(block)] = count
                        else:
                            del pending[id(block)]
                if ref_dec > 1:
                    pool.free_blocks_multi(blocks, ref_dec)
                else:
                    pool.free_blocks(blocks)

    def evict_blocks(self, block_ids: set[int]) -> None:
        """evict blocks from the prefix cache by their block IDs.

        only evicts blocks that are currently cached (have a hash). blocks
        with ref_cnt > 0 are not freed from the block pool, only evicted
        from the prefix cache hash table.

        Args:
            block_ids: Set of block IDs to evict from cache.
        """
        for block_id in block_ids:
            assert block_id < len(self.blocks), (
                f"Invalid block_id {block_id} >= {len(self.blocks)}. "
                f"This indicates a bug in the KV connector - workers should "
                f"only report block IDs that were allocated by the scheduler."
            )
            block = self.blocks[block_id]
            self._maybe_evict_cached_block(block)
            if self.namespace_id is None:
                for namespace in self.namespace_pools.values():
                    if namespace.enable_caching:
                        namespace._maybe_evict_cached_block(namespace.blocks[block_id])

    def evict_all_cached_blocks(self) -> int:
        """Evict every prefix-cache entry without touching block ownership.

        This is the fail-safe for unrecoverable cache-invalidation loss
        (e.g. the producer-APC eviction ring overflowed): unlike
        ``reset_prefix_cache`` it does not require the pool to be idle.

        Returns the number of blocks whose entries were evicted.
        """
        evicted = 0
        for pool in (self, *self.namespace_pools.values()):
            for block in pool.cached_block_hash_to_block.blocks():
                if pool._maybe_evict_cached_block(block):
                    evicted += 1
        return evicted

    def reset_prefix_cache(self) -> bool:
        """Reset prefix cache. This function may be used in RLHF
        flows to invalid prefix caching after the weights are updated,
        or used for resetting prefix caching status for benchmarking.

        Returns:
            bool: True if the prefix cache is successfully reset,
            False otherwise.
        """
        pools = (self, *self.namespace_pools.values())
        for pool in pools:
            num_used_blocks = pool.num_gpu_blocks - pool.get_num_free_blocks()
            if num_used_blocks != 1:  # The null block is always marked as used
                logger.warning(
                    "Failed to reset prefix cache because namespace %s has "
                    "%d blocks that are not freed yet",
                    pool.namespace_id,
                    num_used_blocks - 1,
                )
                return False

        for pool in pools:
            pool.cached_block_hash_to_block = BlockHashToBlockMap()
            if pool._tracked_group_suffixes:
                pool.cached_block_hash_to_block.set_tracked_suffixes(
                    pool._tracked_group_suffixes
                )
            pool.cached_block_hashes_by_block.clear()
            pool.key_groups_by_block.clear()
            pool._bundle_counts_by_block.clear()
            pool._bundle_complete.clear()
            pool._compact_bundle_blocks.clear()
            pool.cached_block_count = 0
            for block in pool.blocks:
                block.reset_hash()

        if self.metrics_collector:
            self.metrics_collector.reset()

        logger.info("Successfully reset prefix cache")

        if self.enable_kv_cache_events:
            self.kv_event_queue.append(AllBlocksCleared())

        return True

    def get_num_free_blocks(self) -> int:
        """Get the number of free blocks in the pool.

        Returns:
            The number of free blocks.
        """
        return self.free_block_queue.num_free_blocks

    def get_usage(self) -> float:
        """Get the KV cache usage.

        Returns:
            The KV cache usage (between 0.0 and 1.0).
        """

        # Subtract 1 to account for null block.
        total_gpu_blocks = self.num_gpu_blocks - 1
        root_usage = (
            0
            if not total_gpu_blocks
            else 1.0 - (self.get_num_free_blocks() / total_gpu_blocks)
        )
        return max(
            (root_usage, *(pool.get_usage() for pool in self.namespace_pools.values()))
        )

    def take_events(self) -> list[KVCacheEvent]:
        """Atomically takes all events and clears the queue.

        Returns:
            A list of KV cache events.
        """
        if not self.enable_kv_cache_events:
            return []
        events = self.kv_event_queue
        self.kv_event_queue = []
        for namespace in self.namespace_pools.values():
            events.extend(namespace.take_events())
        return events


class BlockPoolNamespace(BlockPool):
    """Independent allocator for one packed KV-cache tensor slot."""

    def __init__(
        self,
        *,
        namespace_id: int,
        num_gpu_blocks: int,
        enable_caching: bool,
        hash_block_size: int,
        enable_kv_cache_events: bool,
        metrics_collector: KVCacheMetricsCollector | None,
        require_free_cache_hits: bool = False,
    ) -> None:
        super().__init__(
            num_gpu_blocks=num_gpu_blocks,
            enable_caching=enable_caching,
            hash_block_size=hash_block_size,
            enable_kv_cache_events=enable_kv_cache_events,
            metrics_collector=metrics_collector,
            namespace_id=namespace_id,
            require_free_cache_hits=require_free_cache_hits,
        )

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(
                f"Cannot get {num_blocks} free blocks from namespace "
                f"{self.namespace_id}"
            )
        if self.enable_caching:
            return super().get_new_blocks(num_blocks)

        blocks = self.free_block_queue.popleft_n(num_blocks)
        for block in blocks:
            assert block.ref_cnt == 0
            block.ref_cnt = 1
            if self.metrics_collector:
                self.metrics_collector.on_block_evicted(block, self.namespace_id)
                self.metrics_collector.on_block_allocated(block, self.namespace_id)
        return blocks

    def get_cached_block(
        self,
        block_hash: BlockHash,
        kv_cache_group_ids: list[int],
    ) -> list[KVCacheBlock] | None:
        if not self.enable_caching:
            return None
        return super().get_cached_block(block_hash, kv_cache_group_ids)

    def cache_full_blocks(self, *args: Any, **kwargs: Any) -> None:
        if not self.enable_caching:
            raise RuntimeError(
                "Prefix caching is disabled for partial Unified KV namespaces."
            )
        super().cache_full_blocks(*args, **kwargs)

    def cache_partial_block(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> BlockHashWithGroupId | None:
        if not self.enable_caching:
            raise RuntimeError(
                "Prefix caching is disabled for partial Unified KV namespaces."
            )
        return super().cache_partial_block(*args, **kwargs)
