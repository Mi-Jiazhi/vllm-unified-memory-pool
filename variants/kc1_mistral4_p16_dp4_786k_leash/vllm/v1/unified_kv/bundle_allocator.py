# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Shared block supply for the partial-residency CSA layers.

The layers of one compressed-attention family each keep an independent
logical page table, but their resident pages are the same size and are
selected in the same quantity. Storing them in per-layer containers forces
every container to be sized for the worst case, so the aggregate footprint
grows with the layer count. Interleaving them instead — one container holding
the k-th element of every layer at a fixed per-layer byte offset — makes the
footprint grow with the *page* count only, and turns the container's
reference count into a natural occupancy counter.

That is what this allocator provides: the k-th block a request acquires is
the same physical block for every layer, so block k holds layer ``L``'s k-th
resident page at offset ``L * page_size`` inside the CSA block region (see
``partition_packed_regions``). Blocks come from one shared pool, which is
also what makes the CSA region safe to overlap the main region's bytes: two
independent free lists would otherwise hand out the same address twice.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import KVCacheBlock


class BundleConsistencyError(RuntimeError):
    """Raised when bundle bookkeeping disagrees with pool reference counts."""


@dataclass
class _RequestBundle:
    """One request's ordered block bundle.

    ``blocks[k]`` is the physical block behind bundle index ``k``; it is
    ``None`` once no layer holds it (the block went back to the pool and a
    later acquire must allocate a fresh one rather than resurrect it).
    ``holders[k]`` is the set of layer namespace ids currently occupying a
    slot of that block, i.e. the block's occupancy. ``cursors[ns]`` is the
    next bundle index layer ``ns`` will take.
    """

    blocks: list[KVCacheBlock | None] = field(default_factory=list)
    holders: list[int] = field(default_factory=list)
    cursors: dict[int, int] = field(default_factory=dict)
    index_by_block_id: dict[int, int] = field(default_factory=dict)
    # External-hit mode: the leading indices every layer filled with its own
    # cache-hit blocks, which the bundle neither pairs nor tracks.
    hit_prefix: int | None = None

    def __len__(self) -> int:
        return len(self.blocks)


class C4ABundleAllocator:
    """Hand out bundle-aligned blocks to the partial CSA layers of a request.

    With ``external_hits`` a prefix-cache hit is installed per layer instead of
    into the bundle. The producer's C4A permutation leaves a retired request's
    blocks holding different pages for different layers, so a later hit on
    that prefix resolves page k to a different block in every layer; only the
    request's own suffix keeps the positional pairing.
    """

    def __init__(self, block_pool: BlockPool, *, external_hits: bool = False) -> None:
        self.block_pool = block_pool
        self.external_hits = external_hits
        self._bundles: dict[str, _RequestBundle] = {}

    def hit_prefix(self, request_id: str) -> int:
        """Return how many leading indices hold external cache-hit blocks."""
        bundle = self._bundles.get(request_id)
        if bundle is None or bundle.hit_prefix is None:
            return 0
        return bundle.hit_prefix

    def bundle_size(self, request_id: str) -> int:
        """Return how many bundle indices the request currently spans."""
        bundle = self._bundles.get(request_id)
        return 0 if bundle is None else len(bundle)

    def occupancy(self, request_id: str, index: int) -> int:
        """Return how many layers occupy a slot of bundle block ``index``."""
        bundle = self._bundles.get(request_id)
        if bundle is None or index >= len(bundle):
            return 0
        return bundle.holders[index].bit_count()

    def blocks_for(
        self, namespace_id: int, request_id: str = "req"
    ) -> list[int | None]:
        """Return one layer's block ids in bundle order (diagnostics/tests)."""
        bundle = self._bundles.get(request_id)
        if bundle is None:
            return []
        bit = 1 << namespace_id
        return [
            block.block_id if block is not None else None
            for index, block in enumerate(bundle.blocks)
            if bundle.holders[index] & bit
        ]

    def acquire_bundle(
        self,
        request_id: str,
        namespace_ids: tuple[int, ...] | list[int],
        count: int,
    ) -> list[KVCacheBlock] | None:
        """Fast bulk acquire for all sibling layers sharing a contiguous suffix.

        Returns ``None`` if the layers are not aligned at ``len(bundle.blocks)``,
        in which case the caller falls back to per-layer :meth:`acquire`.
        """
        if count <= 0:
            return []
        bundle = self._bundles.setdefault(request_id, _RequestBundle())
        start = len(bundle.blocks)
        cursors = bundle.cursors
        for ns in namespace_ids:
            if cursors.get(ns, 0) != start:
                return None
        end = start + count
        acquired = self.block_pool.get_new_blocks(count)
        mask = 0
        for ns in namespace_ids:
            mask |= 1 << ns
            cursors[ns] = end
        extra_refs = len(namespace_ids) - 1
        bundle.blocks.extend(acquired)
        bundle.holders.extend([mask] * count)
        idx_map = bundle.index_by_block_id
        if extra_refs > 0:
            for offset, block in enumerate(acquired):
                block.ref_cnt += extra_refs
                idx_map[block.block_id] = start + offset
        else:
            for offset, block in enumerate(acquired):
                idx_map[block.block_id] = start + offset
        return acquired

    def free_bundle(
        self,
        request_id: str,
        namespace_ids: tuple[int, ...] | list[int],
    ) -> bool:
        """Fast O(1) bulk free when ``namespace_ids`` covers all active layers."""
        bundle = self._bundles.get(request_id)
        if bundle is None:
            return True
        ns_set = set(namespace_ids)
        if all(ns in ns_set for ns in bundle.cursors):
            del self._bundles[request_id]
            return True
        return False

    def free_bundle_remaining(
        self,
        request_id: str,
        namespace_ids: tuple[int, ...] | list[int],
        expected_len: int,
    ) -> tuple[list[KVCacheBlock], list[int]] | None:
        """Fast O(N) bulk free after partial per-layer logical page releases.

        Returns ``(blocks_rev, ref_decs_rev)`` in reverse bundle order so tail
        blocks are freed first, or ``None`` if the bundle cannot be bulk-freed
        safely (caller falls back to per-layer ``free``).
        """
        bundle = self._bundles.get(request_id)
        if bundle is None:
            return None
        if bundle.hit_prefix:
            return None
        if len(bundle.blocks) != expected_len:
            return None
        ns_set = set(namespace_ids)
        if not all(ns in ns_set for ns in bundle.cursors):
            return None
        del self._bundles[request_id]
        blocks_out: list[KVCacheBlock] = []
        decs_out: list[int] = []
        b_list = bundle.blocks
        h_list = bundle.holders
        for i in range(len(b_list) - 1, -1, -1):
            blk = b_list[i]
            if blk is not None:
                mask = h_list[i]
                if mask:
                    blocks_out.append(blk)
                    decs_out.append(mask.bit_count())
        return blocks_out, decs_out

    def acquire(
        self,
        request_id: str,
        namespace_id: int,
        count: int,
    ) -> list[KVCacheBlock]:
        """Return ``count`` blocks for one layer, aligned with its siblings.

        The pairing is positional and monotonic: a layer's n-th acquisition is
        always bundle index n, so layer L's k-th resident page lands in block
        k for every L regardless of the order in which the layers happen to
        allocate. Choosing "lowest index this layer does not already hold"
        instead would let a layer that fell behind fill a sibling's gap, which
        makes the page-to-block pairing depend on arrival order -- and the
        consumer's pairing must match the order the producer's warm set was
        built in, or a page reads another page's bytes.
        """
        if count <= 0:
            return []
        bundle = self._bundles.setdefault(request_id, _RequestBundle())
        start = bundle.cursors.get(namespace_id, 0)
        end = start + count
        bundle.cursors[namespace_id] = end
        bit = 1 << namespace_id
        # Fast path 1: first sibling allocating a fresh contiguous suffix.
        if start == len(bundle.blocks):
            acquired = self.block_pool.get_new_blocks(count)
            bundle.blocks.extend(acquired)
            bundle.holders.extend([bit] * count)
            idx_map = bundle.index_by_block_id
            for offset, block in enumerate(acquired):
                idx_map[block.block_id] = start + offset
            return acquired
        # Fast path 2: sibling acquiring an already-populated contiguous range.
        if end <= len(bundle.blocks):
            slice_blocks = bundle.blocks[start:end]
            if None not in slice_blocks:
                holders_list = bundle.holders
                for offset in range(count):
                    idx = start + offset
                    block = slice_blocks[offset]
                    hmask = holders_list[idx]
                    if hmask & bit:
                        raise BundleConsistencyError(
                            f"Bundle index {idx} of request "
                            f"{request_id!r} is already held by layer "
                            f"{namespace_id}."
                        )
                    if hmask.bit_count() != block.ref_cnt:  # type: ignore[union-attr]
                        raise BundleConsistencyError(
                            f"Bundle occupancy for request {request_id!r} index "
                            f"{idx} (block {block.block_id}) is "  # type: ignore[union-attr]
                            f"{hmask.bit_count()} but the pool reference count is "
                            f"{block.ref_cnt}."  # type: ignore[union-attr]
                        )
                    holders_list[idx] = hmask | bit
                    block.ref_cnt += 1  # type: ignore[union-attr]
                return slice_blocks  # type: ignore[return-value]

        acquired = []
        for index in range(start, end):
            while index >= len(bundle):
                bundle.blocks.append(None)
                bundle.holders.append(0)
            if bundle.holders[index] & bit:
                raise BundleConsistencyError(
                    f"Bundle index {index} of request {request_id!r} is "
                    f"already held by layer {namespace_id}."
                )
            block = bundle.blocks[index]
            if block is None:
                block = self.block_pool.get_new_blocks(1)[0]
                bundle.blocks[index] = block
                bundle.index_by_block_id[block.block_id] = index
            else:
                self._check_occupancy(request_id, index, block)
                self.block_pool.touch([block])
            bundle.holders[index] |= bit
            acquired.append(block)
        return acquired

    def install_hit_blocks(
        self,
        request_id: str,
        namespace_id: int,
        blocks: Iterable[KVCacheBlock],
    ) -> list[KVCacheBlock]:
        """Install prefix-cache hit blocks as the request's leading pages.

        A cache hit hands the request physical blocks that already carry its
        prefix bytes, so those pages ARE the request's first bundle indices:
        ``cursors`` advance past them and every later ``acquire`` continues
        from there, preserving the positional pairing with the consumer's
        warm-set construction order.

        The first sibling group to install creates the bundle entries; every
        other sibling must resolve to the same physical blocks, because their
        ``(hash, group_id)`` keys were registered on one shared block (the
        sibling branch of ``BlockPool.cache_full_blocks``). A different block
        at the same position means the hash chains diverged, which would pair
        two layers' pages onto different bytes — fail closed instead.

        Unlike ``acquire``, this must not call ``_check_occupancy``: a shared
        cache-hit block's pool reference count counts every request's layers,
        while this bundle's occupancy counts only this request's, so the two
        legitimately diverge for concurrent hits on the same prefix.
        """
        if self.external_hits:
            return self._install_external_hit_blocks(request_id, namespace_id, blocks)
        bundle = self._bundles.setdefault(request_id, _RequestBundle())
        index = bundle.cursors.get(namespace_id, 0)
        bit = 1 << namespace_id
        installed: list[KVCacheBlock] = []
        for block in blocks:
            if block.is_null:
                # A null holds no physical page and consumes no bundle index.
                continue
            while index >= len(bundle):
                bundle.blocks.append(None)
                bundle.holders.append(0)
            if bundle.holders[index] & bit:
                raise BundleConsistencyError(
                    f"Bundle index {index} of request {request_id!r} is "
                    f"already held by layer {namespace_id}."
                )
            existing = bundle.blocks[index]
            if existing is None:
                if block.block_id in bundle.index_by_block_id:
                    raise BundleConsistencyError(
                        f"Block {block.block_id} would occupy two bundle "
                        f"indices of request {request_id!r}."
                    )
                bundle.blocks[index] = block
                bundle.index_by_block_id[block.block_id] = index
            elif existing is not block:
                raise BundleConsistencyError(
                    f"Sibling group {namespace_id} hit block {block.block_id} "
                    f"at bundle index {index} of request {request_id!r}, but "
                    f"an earlier sibling installed block {existing.block_id}. "
                    "The per-group hash chains diverged."
                )
            self.block_pool.touch([block])
            bundle.holders[index] |= bit
            installed.append(block)
            index += 1
        if index != bundle.cursors.get(namespace_id, 0):
            bundle.cursors[namespace_id] = index
        return installed

    def _install_external_hit_blocks(
        self,
        request_id: str,
        namespace_id: int,
        blocks: Iterable[KVCacheBlock],
    ) -> list[KVCacheBlock]:
        """Take one layer's own hit blocks and start its cursor after them.

        Every sibling must report the same hit length: the joint prefix lookup
        guarantees it, and the suffix pairing depends on it.
        """
        bundle = self._bundles.setdefault(request_id, _RequestBundle())
        if namespace_id in bundle.cursors:
            raise BundleConsistencyError(
                f"Layer {namespace_id} of request {request_id!r} installed "
                "cache hits after it had already allocated."
            )
        installed = [block for block in blocks if not block.is_null]
        if bundle.hit_prefix is None:
            bundle.hit_prefix = len(installed)
        elif bundle.hit_prefix != len(installed):
            raise BundleConsistencyError(
                f"Layer {namespace_id} of request {request_id!r} hit "
                f"{len(installed)} pages but a sibling hit {bundle.hit_prefix}."
            )
        self.block_pool.touch(installed)
        while len(bundle) < bundle.hit_prefix:
            bundle.blocks.append(None)
            bundle.holders.append(0)
        bundle.cursors[namespace_id] = bundle.hit_prefix
        return installed

    def release(
        self,
        request_id: str,
        namespace_id: int,
        blocks: Iterable[KVCacheBlock],
    ) -> None:
        """Drop one layer's claim on ``blocks``.

        The caller still returns the blocks to the pool; this only updates
        occupancy so a block whose last slot was released is not resurrected
        by a later acquire. Blocks the bundle never handed out (an admission
        install picks its own free target) are ignored.
        """
        bundle = self._bundles.get(request_id)
        if bundle is None:
            return
        bit = 1 << namespace_id
        inv = ~bit
        holders_list = bundle.holders
        for block in blocks:
            index = bundle.index_by_block_id.get(block.block_id)
            if index is None or bundle.blocks[index] is not block:
                continue
            hmask = holders_list[index]
            if not (hmask & bit):
                continue
            hmask &= inv
            holders_list[index] = hmask
            if not hmask:
                bundle.blocks[index] = None
                del bundle.index_by_block_id[block.block_id]

    def free_request(self, request_id: str, namespace_id: int) -> None:
        """Release every block one layer holds for ``request_id``."""
        bundle = self._bundles.get(request_id)
        if bundle is None:
            return
        bundle.cursors.pop(namespace_id, None)
        bit = 1 << namespace_id
        inv = ~bit
        holders_list = bundle.holders
        any_left = False
        for index, hmask in enumerate(holders_list):
            if hmask & bit:
                hmask &= inv
                holders_list[index] = hmask
                if not hmask:
                    block = bundle.blocks[index]
                    if block is not None:
                        bundle.index_by_block_id.pop(block.block_id, None)
                    bundle.blocks[index] = None
            if hmask:
                any_left = True
        if not any_left:
            del self._bundles[request_id]

    def _check_occupancy(
        self,
        request_id: str,
        index: int,
        block: KVCacheBlock,
    ) -> None:
        """Fail closed if a sibling freed a block behind the bundle's back.

        Occupancy must equal the pool reference count, because every layer
        that occupies a slot holds exactly one reference. A mismatch means a
        release path bypassed ``release``/``free_request``, and touching the
        block would hand out bytes the pool believes are free.
        """
        bundle = self._bundles[request_id]
        occupancy = bundle.holders[index].bit_count()
        if occupancy != block.ref_cnt:
            raise BundleConsistencyError(
                f"Bundle occupancy for request {request_id!r} index {index} "
                f"(block {block.block_id}) is {occupancy} but the pool "
                f"reference count is {block.ref_cnt}."
            )
