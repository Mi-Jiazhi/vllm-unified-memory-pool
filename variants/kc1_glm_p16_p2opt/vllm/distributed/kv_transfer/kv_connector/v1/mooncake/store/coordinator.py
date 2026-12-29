# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""External-store cache-hit coordinator for MooncakeStoreConnector."""

import dataclasses
import operator
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import vllm.envs as envs
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (
    chunk_hashes_for_block_size,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    SingleTypeKVCacheManager,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry
from vllm.v1.unified_kv.config import (
    default_prefix_cache_retention_interval,
    get_unified_kv_config,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class ExternalCachedBlockPool:
    """Duck-typed BlockPool backed by a ``(group_id, hash)`` exists set."""

    def __init__(self, exists: set[tuple[int, bytes]] | None = None) -> None:
        # ``exists=None`` is used on the recv side where hit_length is already
        # determined and we just want each spec's manager to apply its own mask.
        self._exists = exists
        self.null_block = KVCacheBlock(block_id=0)
        # Dummy ID 1 for present block for duck-typing.
        self._present_block = KVCacheBlock(block_id=1)

    def get_cached_block(
        self,
        block_hash: BlockHash,
        group_ids: list[int],
    ) -> list[KVCacheBlock] | None:
        # Mirrors BlockPool.get_cached_block: hit only when every group_id
        # (groups sharing a spec) has the hash cached.
        if self._exists is None:
            return [self._present_block] * len(group_ids)
        h = bytes(block_hash)
        if all((g, h) in self._exists for g in group_ids):
            return [self._present_block] * len(group_ids)
        return None


class MooncakeStoreCoordinator:
    """Mirror of ``HybridKVCacheCoordinator.find_longest_cache_hit`` over an
    ``ExternalCachedBlockPool``."""

    def __init__(
        self,
        kv_cache_groups: list[KVCacheGroupSpec],
        scheduler_block_size: int,
        hash_block_size: int,
        use_eagle: bool = False,
        retention_interval: int | None = None,
    ) -> None:
        assert all(
            g.kv_cache_spec.block_size % hash_block_size == 0 for g in kv_cache_groups
        ), "block_size must be divisible by hash_block_size"
        assert scheduler_block_size % hash_block_size == 0, (
            f"scheduler_block_size ({scheduler_block_size}) must be a multiple of "
            f"hash_block_size ({hash_block_size})"
        )
        assert all(
            scheduler_block_size % g.kv_cache_spec.block_size == 0
            for g in kv_cache_groups
        ), "scheduler_block_size must be a multiple of each group's block_size"
        self.kv_cache_groups = kv_cache_groups
        self.hash_block_size = hash_block_size
        self.lcm_block_size = scheduler_block_size
        self.use_eagle = use_eagle
        # Mirror vLLM core's KVCacheCoordinator.retention_interval.
        self.retention_interval = retention_interval
        self.eagle_group_ids = {
            i for i, g in enumerate(kv_cache_groups) if g.is_eagle_group and use_eagle
        }
        if use_eagle and not self.eagle_group_ids:
            self.eagle_group_ids = set(range(len(kv_cache_groups)))
        self._verify_and_split_kv_cache_groups()

    def _verify_and_split_kv_cache_groups(self) -> None:
        """Mirrors KVCacheCoordinator.verify_and_split_kv_cache_groups but
        dispatches via spec_manager_map (we don't allocate managers).
        """
        attention_groups: list[
            tuple[KVCacheSpec, list[int], type[SingleTypeKVCacheManager]]
        ] = []
        for i, g in enumerate(self.kv_cache_groups):
            spec = _unwrap_spec(g.kv_cache_spec)
            manager_cls = KVCacheSpecRegistry.get_manager_class(spec)
            assert manager_cls is not None, (
                f"No manager registered for KVCacheSpec {spec}"
            )
            for existing_spec, group_ids, existing_cls in attention_groups:
                if existing_spec == spec:
                    assert manager_cls is existing_cls
                    group_ids.append(i)
                    break
            else:
                attention_groups.append((spec, [i], manager_cls))
        # Full attention first (matches upstream convergence ordering).
        self.attention_groups = sorted(
            attention_groups,
            key=lambda x: not isinstance(x[0], FullAttentionSpec),
        )
        self.eagle_attn_group_indices: set[int] = {
            i
            for i, (_, group_ids, _) in enumerate(self.attention_groups)
            if self.use_eagle
            and any(self.kv_cache_groups[gid].is_eagle_group for gid in group_ids)
        }
        if self.use_eagle and not self.eagle_attn_group_indices:
            self.eagle_attn_group_indices = set(range(len(self.attention_groups)))
        # Groups whose every hit includes chunk 0 (full attention hits are
        # contiguous prefixes); a missing chunk-0 key there means no hit.
        self.prefix_group_ids: tuple[int, ...] = tuple(
            gid
            for spec, group_ids, _ in self.attention_groups
            if isinstance(spec, FullAttentionSpec)
            for gid in group_ids
        )

    def find_longest_cache_hit(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        cached_block_pool: ExternalCachedBlockPool,
        *,
        apply_eagle: bool = True,
    ) -> tuple[tuple[list[bool], ...], int]:
        """Returns ``(load_mask_per_group, hit_length)``. ``mask[g][i]`` is True iff
        group ``g`` populates chunk ``i`` locally (e.g. SWA and Mamba tail-only);
        recv-side callers skip False slots.

        ``apply_eagle`` controls whether the per-spec ``use_eagle`` last-block
        pop is applied. Lookup callers want it (the drafter requires recomputing
        the last block); per-chunk mask callers must not, because ``token_len``
        already reflects the eagle-pruned hit length and a second pop would
        leave the trailing block unloaded.
        """
        blocks_per_group, hit_length = self._find_hit_blocks(
            block_hashes, max_length, cached_block_pool, apply_eagle=apply_eagle
        )
        masks = tuple(
            [blk is not cached_block_pool.null_block for blk in blocks]
            for blocks in blocks_per_group
        )
        return masks, hit_length

    def find_longest_cache_hit_length(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        cached_block_pool: ExternalCachedBlockPool,
    ) -> int:
        """``find_longest_cache_hit``'s hit length, without the masks."""
        return self._find_hit_blocks(block_hashes, max_length, cached_block_pool)[1]

    def load_mask(
        self,
        block_hashes: Sequence[BlockHash],
        token_len: int,
    ) -> tuple[list[bool], ...]:
        """Per-group load masks: ``mask[g][i]`` is True iff group ``g``'s
        spec would populate chunk ``i`` locally at length ``token_len``
        (e.g. SWA / Mamba tail-only).
        """
        # ``apply_eagle=False`` because ``token_len`` is already the
        # eagle-pruned hit length returned by ``client.lookup``. Re-applying
        # the pop here would shorten the mask by one extra block; the recv
        # thread would then silently skip the trailing chunk yielded by
        # ``db.process_tokens`` and leave that block uninitialized in the
        # local KV pool.
        masks, _ = self.find_longest_cache_hit(
            block_hashes,
            token_len,
            ExternalCachedBlockPool(),
            apply_eagle=False,
        )
        return masks

    def store_mask(
        self,
        aligned_token_len: int,
        start_token: int = 0,
        num_prompt_tokens: int | None = None,
    ) -> tuple[list[bool] | None, ...]:
        """Per-group store masks for the suffix starting at ``start_token``.

        ``mask[g][i]`` is True iff the i-th chunk of group ``g`` *after*
        ``start_token`` should be written to the store so a future cache hit
        can consume it. ``None`` is the all-True sentinel for the suffix.

        Reuses the engine's ``SingleTypeKVCacheManager.reachable_block_mask``
        so the store retains exactly the blocks the local prefix cache would.
        """
        return self._reachable_masks(
            aligned_token_len,
            start_token,
            retention_interval=self.retention_interval,
            num_prompt_tokens=num_prompt_tokens,
        )

    def replay_mask(
        self,
        aligned_token_len: int,
        num_prompt_tokens: int,
    ) -> tuple[list[bool] | None, ...]:
        """Per-group masks of the chunks a hit at the prompt's replay boundary
        needs: windowed groups keep only that boundary's tail."""
        return self._reachable_masks(
            aligned_token_len,
            0,
            retention_interval=0,
            num_prompt_tokens=num_prompt_tokens,
        )

    def tail_mask(
        self,
        aligned_token_len: int,
        num_prompt_tokens: int,
        last_segments: int,
    ) -> tuple[list[bool] | None, ...]:
        """Store mask trimmed to the replay boundary plus the trailing
        ``last_segments`` checkpoint tails.

        Export pins hold blocks until the store copy finishes, so exporting
        every checkpoint tail costs pool residency proportional to the prompt
        length; under load that evicts the very tails the pins wait for (the
        all-or-nothing pin then amplifies per-page evictions into whole-export
        failures, and even best-effort pins push occupancy into the fail
        region). Turns that diverge mid-prompt overwhelmingly fork within a
        couple of retention segments of the previous prompt's end, so the
        trailing tails carry almost all of the recoverable reuse.

        ``last_segments`` < 0 keeps every checkpoint tail.
        """
        masks: list[list[bool] | None] = list(
            self.store_mask(aligned_token_len, num_prompt_tokens=num_prompt_tokens)
        )
        if (
            last_segments < 0
            or self.retention_interval is None
            or self.retention_interval == 0
        ):
            return tuple(masks)
        replay = self.replay_mask(aligned_token_len, num_prompt_tokens)
        keep_from = max(0, num_prompt_tokens - last_segments * self.retention_interval)
        out: list[list[bool] | None] = []
        for g_idx, (mask, replay_mask) in enumerate(zip(masks, replay)):
            if mask is None:
                out.append(None)
                continue
            # A group that retains sparse tails keeps a sparse replay mask.
            assert replay_mask is not None
            spec = _unwrap_spec(self.kv_cache_groups[g_idx].kv_cache_spec)
            num_pages = min(len(mask), len(replay_mask))
            first_kept = min(keep_from // spec.block_size, num_pages)
            # Below first_kept only the replay tail; from it, any kept tail.
            out.append(
                replay_mask[:first_kept]
                + list(
                    map(
                        operator.or_,
                        replay_mask[first_kept:num_pages],
                        mask[first_kept:num_pages],
                    )
                )
            )
        return tuple(out)

    def lookup_mask(
        self,
        aligned_token_len: int,
    ) -> tuple[list[bool] | None, ...]:
        """Per-group lookup masks.

        ``mask[g][i]`` is True iff chunk ``i`` of group ``g`` should be
        looked up as an aligned hit boundary. ``None`` is the all-True
        sentinel.
        """
        return self._reachable_masks(
            aligned_token_len,
            0,
            retention_interval=None,
            num_prompt_tokens=None,
        )

    def lookup_mask_range(
        self,
        start_token: int,
        aligned_end_token: int,
        group_ids: Sequence[int],
    ) -> dict[int, list[bool] | None]:
        """``lookup_mask`` of ``group_ids`` for the chunks from
        ``start_token`` to ``aligned_end_token``: ``mask[g][j]`` is that of
        chunk ``cdiv(start_token, block_size) + j``."""
        return {
            g_idx: self._reachable_mask(
                g_idx,
                aligned_end_token,
                start_token,
                retention_interval=None,
                num_prompt_tokens=None,
            )
            for g_idx in group_ids
        }

    def _reachable_masks(
        self,
        aligned_token_len: int,
        start_token: int,
        *,
        retention_interval: int | None,
        num_prompt_tokens: int | None,
    ) -> tuple[list[bool] | None, ...]:
        return tuple(
            self._reachable_mask(
                g_idx,
                aligned_token_len,
                start_token,
                retention_interval=retention_interval,
                num_prompt_tokens=num_prompt_tokens,
            )
            for g_idx in range(len(self.kv_cache_groups))
        )

    def _reachable_mask(
        self,
        g_idx: int,
        aligned_token_len: int,
        start_token: int,
        *,
        retention_interval: int | None,
        num_prompt_tokens: int | None,
    ) -> list[bool] | None:
        assert aligned_token_len % self.lcm_block_size == 0, (
            f"aligned_token_len ({aligned_token_len}) must be a multiple of "
            f"lcm_block_size ({self.lcm_block_size})"
        )
        spec = _unwrap_spec(self.kv_cache_groups[g_idx].kv_cache_spec)
        end_chunk = aligned_token_len // spec.block_size
        start_chunk = min(end_chunk, max(0, cdiv(start_token, spec.block_size)))
        manager_cls = KVCacheSpecRegistry.get_manager_class(spec)
        assert manager_cls is not None
        mask = manager_cls.reachable_block_mask(
            start_block=start_chunk,
            end_block=end_chunk,
            alignment_tokens=self.lcm_block_size,
            kv_cache_spec=spec,
            use_eagle=g_idx in self.eagle_group_ids,
            retention_interval=retention_interval,
            num_prompt_tokens=num_prompt_tokens,
        )
        if mask is not None:
            assert len(mask) == end_chunk - start_chunk
        return mask

    def block_hashes_for_spec(
        self, block_hashes: Sequence[BlockHash], spec: KVCacheSpec
    ) -> Sequence[BlockHash]:
        return chunk_hashes_for_block_size(
            block_hashes, self.hash_block_size, spec.block_size
        )

    def _find_hit_blocks(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        cached_block_pool: ExternalCachedBlockPool,
        *,
        apply_eagle: bool = True,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        """Mirrors HybridKVCacheCoordinator.find_longest_cache_hit but
        dispatches via spec_manager_map (we don't allocate managers).

        When ``apply_eagle`` is False, ignore ``eagle_attn_group_indices`` —
        used by ``load_mask`` to avoid popping a second block on top of the
        one already removed by the lookup.
        """
        eagle_indices = self.eagle_attn_group_indices if apply_eagle else set()
        if len(self.attention_groups) == 1:
            spec, group_ids, manager_cls = self.attention_groups[0]
            hashes = self.block_hashes_for_spec(block_hashes, spec)
            hit_blocks = manager_cls.find_longest_cache_hit(
                block_hashes=hashes,  # type: ignore[arg-type]
                max_length=max_length,
                kv_cache_group_ids=group_ids,
                block_pool=cast(BlockPool, cached_block_pool),
                kv_cache_spec=spec,
                drop_eagle_block=(0 in eagle_indices),
                alignment_tokens=spec.block_size,
            )
            num_groups = len(self.kv_cache_groups)
            blocks_by_group: list[list[KVCacheBlock]] = [[] for _ in range(num_groups)]
            for gid, blks in zip(group_ids, hit_blocks, strict=True):
                blocks_by_group[gid] = blks
            return tuple(blocks_by_group), len(hit_blocks[0]) * spec.block_size

        num_groups = len(self.kv_cache_groups)
        hit_length = max_length
        hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * num_groups

        is_simple_hybrid = len(self.attention_groups) == 2 and isinstance(
            self.attention_groups[0][0], FullAttentionSpec
        )
        eagle_verified: set[int] = set()

        while True:
            curr_hit_length = hit_length

            for idx, (spec, group_ids, manager_cls) in enumerate(self.attention_groups):
                cached = hit_blocks_by_group[group_ids[0]]
                if isinstance(spec, FullAttentionSpec) and cached is not None:
                    curr_hit_length = (
                        curr_hit_length // spec.block_size * spec.block_size
                    )
                    continue

                drop_eagle_block = idx in eagle_indices and idx not in eagle_verified
                _max_length = curr_hit_length
                if drop_eagle_block:
                    _max_length = min(curr_hit_length + spec.block_size, max_length)
                hashes = self.block_hashes_for_spec(block_hashes, spec)
                hit_blocks = manager_cls.find_longest_cache_hit(
                    block_hashes=hashes,  # type: ignore[arg-type]
                    max_length=_max_length,
                    kv_cache_group_ids=group_ids,
                    block_pool=cast(BlockPool, cached_block_pool),
                    kv_cache_spec=spec,
                    drop_eagle_block=drop_eagle_block,
                    alignment_tokens=self.lcm_block_size,
                )
                _new_hit_length = len(hit_blocks[0]) * spec.block_size
                if drop_eagle_block:
                    eagle_verified.add(idx)
                elif _new_hit_length < curr_hit_length:
                    eagle_verified.clear()
                curr_hit_length = _new_hit_length
                for gid, blocks in zip(group_ids, hit_blocks, strict=True):
                    hit_blocks_by_group[gid] = blocks

            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length
            if is_simple_hybrid:
                break

        # Truncate full-attention hit_blocks to final converged length;
        # other specs already trim themselves inside their hit logic.
        for spec_i, group_ids_i, _ in self.attention_groups:
            if isinstance(spec_i, FullAttentionSpec):
                num_blocks = hit_length // spec_i.block_size
                for gid in group_ids_i:
                    full_blks = hit_blocks_by_group[gid]
                    assert full_blks is not None
                    del full_blks[num_blocks:]

        return (
            tuple(blks if blks is not None else [] for blks in hit_blocks_by_group),
            hit_length,
        )


def make_store_coordinator(
    vllm_config: "VllmConfig",
    kv_cache_config: KVCacheConfig,
    scheduler_block_size: int,
    hash_block_size: int,
) -> MooncakeStoreCoordinator:
    """The coordinator both connector roles derive store/load masks from."""
    # Single-group + PCP/DCP > 1: scale the lone group's spec.block_size to
    # the scheduler block size so the coordinator's
    # ``block_size % hash_block_size == 0`` invariant holds.
    groups = list(kv_cache_config.kv_cache_groups)
    if len(groups) == 1 and groups[0].kv_cache_spec.block_size != scheduler_block_size:
        group = groups[0]
        groups = [
            dataclasses.replace(
                group,
                kv_cache_spec=dataclasses.replace(
                    group.kv_cache_spec, block_size=scheduler_block_size
                ),
            )
        ]
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    # VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1: the drafter's layers share a window
    # group whose last-block pop moves the hit search off the retention
    # checkpoints, so nothing hits. Ignoring it can leave the draft KV of the
    # last hit block stale by one position, which only costs acceptance.
    use_eagle = (
        bool(
            spec_cfg.use_eagle()
            if spec_cfg is not None and callable(getattr(spec_cfg, "use_eagle", None))
            else False
        )
        and os.environ.get("VLLM_MOONCAKE_STORE_IGNORE_EAGLE", "0") != "1"
    )
    retention_interval = envs.VLLM_PREFIX_CACHE_RETENTION_INTERVAL
    if retention_interval is None:
        retention_interval = default_prefix_cache_retention_interval(
            get_unified_kv_config(), scheduler_block_size
        )
    return MooncakeStoreCoordinator(
        groups,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        use_eagle=use_eagle,
        retention_interval=retention_interval,
    )


def _unwrap_spec(spec: KVCacheSpec) -> KVCacheSpec:
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return next(iter(spec.kv_cache_specs.values()))
    return spec
