# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Producer-side regrouping of C4A pages before their block ids are published.

A bundle block holds the k-th page of every C4A layer, so it returns to the
pool only once every layer has released its slot. Each layer hands an
independent ~40% of its pages to the consumer, so the slots a warm release
empties are scattered and almost no block ends up fully empty. The release
time of every page is known when prefill ends, though, and nothing outside
the producer has seen the request yet. Swapping, per layer, each warm page
in the leading positions with a cold page in the trailing positions puts all
of the layer's cold pages first and warm pages last; the trailing blocks then
empty in every layer at once.

Both sides derive the same plan from the same inputs: the worker moves the
bytes, the scheduler moves block-table entries and prefix-cache keys, and a
digest proves they agree before anything is published.
"""

from __future__ import annotations

import contextlib
import hashlib
import mmap
import os
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.unified_kv.warm_pages import (
    proportional_page_budget,
    ranked_page_score_array,
    select_warm_pages,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.unified_kv.config import UnifiedKVConfig
    from vllm.v1.unified_kv.policy import UnifiedKVLayerPolicy

logger = init_logger(__name__)

# Debug-only: check on every rank that the swap moved exactly the planned
# slots. Costs a clone of every swapped slot, so tests only.
PERMUTE_VERIFY = os.environ.get("UNIFIED_KV_PERMUTE_VERIFY") == "1"
_STATS_LOG_INTERVAL = int(os.environ.get("UNIFIED_KV_PERMUTE_LOG_INTERVAL", "64"))
_DIGEST_VERSION = b"ukv-c4a-permute-v1"
_LAYER_INDEX = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def producer_c4a_permutation_active(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig | None = None
) -> bool:
    """Return whether this engine regroups producer C4A pages.

    Beyond the config predicate, every TP rank must see the whole sequence:
    each stage's workers rebuild the scheduler's rank-concatenated top-k of
    their own layers with a TP all-gather, which context parallelism would
    split. And no forward after the final prefill chunk may address a
    regrouped KV cache group.
    """
    from vllm.v1.unified_kv.config import (
        get_unified_kv_config,
        producer_c4a_permutation_disabled_reason,
    )

    config = get_unified_kv_config()
    reason = producer_c4a_permutation_disabled_reason(config)
    parallel = vllm_config.parallel_config
    if reason is None and (
        parallel.decode_context_parallel_size > 1
        or parallel.prefill_context_parallel_size > 1
    ):
        reason = "context parallelism is enabled"
    if reason is None and getattr(vllm_config, "speculative_config", None):
        reason = _drafter_conflict(vllm_config, config, kv_cache_config)
    if config.producer_c4a_permute:
        if reason is None:
            logger.info_once("Unified KV producer C4A permutation is enabled.")
        else:
            logger.warning_once(
                "UNIFIED_KV_PRODUCER_C4A_PERMUTE=1 has no effect: %s.", reason
            )
    return reason is None


def _drafter_conflict(
    vllm_config: VllmConfig,
    config: UnifiedKVConfig,
    kv_cache_config: KVCacheConfig | None,
) -> str | None:
    """Return why the drafter forward could see regrouped pages, or None.

    The drafter runs after the final prefill's bytes moved, through the
    worker's pre-permutation block table, so none of its layers may share a
    KV cache group with a C4A layer. MTP names its layers from the target's
    ``num_hidden_layers`` on. A worker checks only its stage's layers, a subset
    of the scheduler's, so it never refuses what its scheduler accepts.
    """
    method = vllm_config.speculative_config.method
    if method != "mtp":
        return f"speculative method {method!r} is not MTP"
    if kv_cache_config is None:
        return "speculative decoding is enabled"
    num_target_layers = vllm_config.model_config.hf_text_config.num_hidden_layers
    geometry = build_producer_layer_geometry(config, kv_cache_config)
    group_ids = {geometry.group_id_by_layer[name] for name in geometry.partial_layers}
    for group_id in sorted(group_ids):
        for layer_name in kv_cache_config.kv_cache_groups[group_id].layer_names:
            match = _LAYER_INDEX.search(layer_name)
            if match is None or int(match.group(1)) >= num_target_layers:
                return f"drafter layer {layer_name} is in C4A KV cache group {group_id}"
    return None


class C4APermutationMismatch(RuntimeError):
    """The worker and scheduler layouts cannot be proven identical."""

    def __init__(self, reason: str, spec: C4APermuteSpec) -> None:
        super().__init__(f"{reason} (request {spec.request_id!r} epoch {spec.epoch})")
        self.reason = reason
        self.spec = spec


@dataclass(frozen=True)
class C4APermuteSpec:
    """Scheduler-to-worker description of one request's private bundle.

    ``block_ids[i]`` is the physical block at bundle position
    ``first_private_page + i``; before the permutation every C4A layer's
    page at that position lives in it. A positive ``prefill_request_id``
    names page-table rows installed with the same step, which the workers
    regroup together with the bytes.
    """

    request_id: str
    epoch: int
    num_prompt_tokens: int
    first_private_page: int
    num_pages: int
    block_ids: tuple[int, ...]
    prefill_request_id: int = 0
    defer_swap: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.first_private_page <= self.num_pages:
            raise ValueError("private range must satisfy 0 <= h <= n")
        if len(self.block_ids) != self.num_pages - self.first_private_page:
            raise ValueError("block_ids must cover the private range exactly")


@dataclass(frozen=True, eq=False)
class C4APermutationPlan:
    """Per-layer disjoint transpositions over the private range ``[h, n)``.

    Layer ``L`` swaps ``swap_a[L][i]`` (a warm page among its first ``C_L``
    private positions) with ``swap_b[L][i]`` (a cold page after them), where
    ``C_L`` is its private cold count. Afterwards every position at or past
    ``freed_from`` holds a warm page in every layer.
    """

    first_private_page: int
    num_pages: int
    warm_pages_by_layer: Mapping[str, np.ndarray]
    swap_a: Mapping[str, np.ndarray]
    swap_b: Mapping[str, np.ndarray]
    freed_from: int
    _digest_cache: dict[tuple, int] = field(
        default_factory=dict, compare=False, repr=False
    )

    @property
    def num_private_pages(self) -> int:
        return self.num_pages - self.first_private_page

    @property
    def num_swapped_slots(self) -> int:
        """Moved (layer, page) slots; each transposition moves two."""
        return 2 * sum(len(pairs) for pairs in self.swap_a.values())

    def swaps_by_group(
        self, group_id_by_layer: Mapping[str, int]
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Each layer's transpositions keyed by its KV cache group.

        Raises:
            ValueError: If two layers share a group, whose single row could
                not follow both.
        """
        swaps: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for layer_name, swap_a in self.swap_a.items():
            group_id = group_id_by_layer[layer_name]
            if group_id in swaps:
                raise ValueError(f"C4A layers share KV cache group {group_id}")
            swaps[group_id] = (swap_a, self.swap_b[layer_name])
        return swaps

    def digest(
        self, block_ids: Sequence[int], layers: Collection[str] | None = None
    ) -> int:
        """Stable 64-bit digest of the inputs and the resulting swaps.

        ``layers`` restricts it to a subset (one pipeline stage's), so a plan
        over only those layers yields the same value.
        """
        names = tuple(sorted(self.warm_pages_by_layer if layers is None else layers))
        key = (tuple(block_ids), names)
        cached = self._digest_cache.get(key)
        if cached is not None:
            return cached
        hasher = hashlib.sha256(_DIGEST_VERSION)
        hasher.update(
            np.array(
                [self.first_private_page, self.num_pages], dtype=np.int64
            ).tobytes()
        )
        hasher.update(np.asarray(key[0], dtype=np.int64).tobytes())
        for layer_name in names:
            hasher.update(layer_name.encode())
            hasher.update(b"\0")
            hasher.update(self.warm_pages_by_layer[layer_name].tobytes())
            hasher.update(self.swap_a[layer_name].tobytes())
            hasher.update(self.swap_b[layer_name].tobytes())
        value = int.from_bytes(hasher.digest()[:8], "big")
        self._digest_cache[key] = value
        return value


def plan_c4a_permutation(
    warm_pages_by_layer: Mapping[str, Sequence[int]],
    num_pages: int,
    first_private_page: int,
) -> C4APermutationPlan:
    """Pair each layer's warm head pages with its cold tail pages.

    Args:
        warm_pages_by_layer: Sorted, unique warm logical pages per layer.
        num_pages: Prompt logical page count ``n``.
        first_private_page: ``h``; pages below it are shared prefix hits and
            are never moved.

    Returns:
        The plan; layers whose warm pages already sit in their tail get no
        swaps.
    """
    h, n = first_private_page, num_pages
    if not 0 <= h <= n:
        raise ValueError(f"invalid private range [{h}, {n})")
    names = sorted(warm_pages_by_layer)
    if not names:
        return C4APermutationPlan(
            first_private_page=h,
            num_pages=n,
            warm_pages_by_layer={},
            swap_a={},
            swap_b={},
            freed_from=n,
        )
    warm = [np.asarray(warm_pages_by_layer[name], dtype=np.int64) for name in names]
    lengths = np.array([pages.size for pages in warm])
    pages = np.concatenate(warm)
    rows = np.repeat(np.arange(len(names)), lengths)
    # Successive pages of one layer must strictly increase; a step down is
    # allowed only where the next layer begins.
    steps = np.diff(pages) <= 0
    starts = np.cumsum(lengths)[:-1]
    steps[starts[(starts > 0) & (starts < pages.size)] - 1] = False
    if pages.size and (pages.min() < 0 or pages.max() >= n or steps.any()):
        raise ValueError(f"warm pages must be sorted, unique and in [0, {n})")
    # One row per layer: which private positions hold a warm page.
    private_warm = np.zeros((len(names), n - h), dtype=bool)
    private = pages >= h
    private_warm[rows[private], pages[private] - h] = True
    cold = (n - h) - private_warm.sum(axis=1)
    head = np.arange(n - h)[None, :] < cold[:, None]
    layer_a, pos_a = np.nonzero(private_warm & head)
    layer_b, pos_b = np.nonzero(~private_warm & ~head)
    split_a = np.cumsum(np.bincount(layer_a, minlength=len(names)))[:-1]
    split_b = np.cumsum(np.bincount(layer_b, minlength=len(names)))[:-1]
    if not np.array_equal(split_a, split_b):
        raise AssertionError("head warm and tail cold counts must match")
    swaps_a = np.split(pos_a + h, split_a)
    swaps_b = np.split(pos_b + h, split_b)
    return C4APermutationPlan(
        first_private_page=h,
        num_pages=n,
        warm_pages_by_layer=dict(zip(names, warm)),
        swap_a=dict(zip(names, swaps_a)),
        swap_b=dict(zip(names, swaps_b)),
        freed_from=h + int(cold.max()),
    )


def _score_topk_batch(
    topks: Sequence[np.ndarray],
    num_pages: int,
    storage_page_size: int,
    *,
    page_budget: int,
    page_ratio: float | None,
    tail_warm: bool,
) -> list[np.ndarray]:
    """``select_warm_pages(policy="score_topk")`` for layers of one geometry.

    Pages rank by (score desc, page asc) among positive scores and a short
    list is topped up with the highest remaining page ids. Scores accumulate
    in the scalar loop's order, so ties resolve identically.
    """
    num_layers = len(topks)
    if num_pages <= 0:
        return [np.zeros(0, dtype=np.int64) for _ in topks]
    ratio_budget = proportional_page_budget(num_pages, page_ratio)
    budget = max(0, page_budget if ratio_budget is None else ratio_budget)
    sizes = [topk.size for topk in topks]
    indices = np.concatenate(topks)
    if len(set(sizes)) == 1:
        weights = np.tile(
            1.0 / np.arange(1, sizes[0] + 1, dtype=np.float64), num_layers
        )
    else:
        weights = np.concatenate(
            [1.0 / np.arange(1, size + 1, dtype=np.float64) for size in sizes]
        )
    page_ids = indices // storage_page_size
    bins = np.repeat(np.arange(num_layers) * num_pages, sizes) + page_ids
    valid = (indices >= 0) & (page_ids < num_pages)
    if not valid.all():
        bins, weights = bins[valid], weights[valid]
    scores = np.bincount(
        bins, weights=weights, minlength=num_layers * num_pages
    ).reshape(num_layers, num_pages)
    if budget == 0:
        selected = np.ones((num_layers, num_pages), dtype=bool)
    else:
        # The first ``take`` pages in (score desc, page asc) order are those
        # above the take-th largest score plus the lowest-numbered ties.
        take = min(budget, num_pages)
        positive = scores > 0
        threshold = -np.partition(-scores, take - 1, axis=1)[:, take - 1 : take]
        selected = scores > threshold
        ties = (scores == threshold) & positive
        room = take - selected.sum(axis=1, keepdims=True)
        selected |= ties & (np.cumsum(ties, axis=1) <= room)
        # Top up short layers with their highest unselected pages.
        short = take - selected.sum(axis=1, keepdims=True)
        free_from_end = ~selected[:, ::-1]
        fill = free_from_end & (np.cumsum(free_from_end, axis=1) <= short)
        selected |= fill[:, ::-1]
    if tail_warm:
        # Protecting the partial tail page from eviction cannot repair an
        # initial hole, so it must start warm.
        tail = num_pages - 1
        for layer in np.flatnonzero(~selected[:, tail]):
            pages = np.flatnonzero(selected[layer])
            if pages.size:
                # The lowest score goes first; among equals, the highest page.
                victim = pages[np.lexsort((-pages, scores[layer, pages]))[0]]
                selected[layer, victim] = False
            selected[layer, tail] = True
    return [np.flatnonzero(row) for row in selected]


def finalize_warm_pages(
    topk_by_layer: Mapping[str, np.ndarray | Sequence[int] | torch.Tensor],
    layer_policies: Mapping[str, UnifiedKVLayerPolicy],
    logical_page_count_by_layer: Mapping[str, int],
    storage_page_size_by_layer: Mapping[str, int],
    *,
    num_prompt_tokens: int,
    block_size_by_layer: Mapping[str, int],
) -> dict[str, np.ndarray]:
    """Return the producer's final warm pages for every layer in the policies.

    This is the single definition of the warm set: the scheduler's handoff and
    the worker's permutation both call it. A partial last prompt page is always
    warm: decode appends to it, and the consumer drops writes to a cold page,
    so a later read of those positions would fetch the producer's stale bytes.

    Args:
        topk_by_layer: Final-prompt-token compressed top-k indices per layer,
            concatenated across TP ranks in rank order.
        layer_policies: Consumer-view policies of the partial layers.
        logical_page_count_by_layer: Prompt logical pages per layer.
        storage_page_size_by_layer: Compressed tokens per storage page.
        num_prompt_tokens: Prompt length in tokens.
        block_size_by_layer: Original-token block size per layer.

    Returns:
        Sorted int64 warm pages per layer.
    """
    result: dict[str, np.ndarray] = {}
    batches: dict[tuple, list[str]] = {}
    for layer_name, policy in layer_policies.items():
        num_pages = logical_page_count_by_layer[layer_name]
        tail_warm = (
            num_pages > 0 and num_prompt_tokens % block_size_by_layer[layer_name] != 0
        )
        if policy.warm_policy == "score_topk":
            batch_key = (
                num_pages,
                storage_page_size_by_layer[layer_name],
                policy.local_page_budget,
                policy.local_page_ratio,
                tail_warm,
            )
            batches.setdefault(batch_key, []).append(layer_name)
            continue
        topk = _as_int64(topk_by_layer[layer_name])
        scores = ranked_page_score_array(
            topk,
            storage_page_size=storage_page_size_by_layer[layer_name],
            num_pages=num_pages,
        ).tolist()
        pages = select_warm_pages(
            num_pages,
            policy=policy.warm_policy,
            page_budget=policy.local_page_budget,
            page_ratio=policy.local_page_ratio,
            stride=policy.stride,
            scores=scores,
        )
        if tail_warm and num_pages - 1 not in pages:
            if pages:
                pages.remove(min(pages, key=lambda page: (scores[page], -page)))
            pages.append(num_pages - 1)
            pages.sort()
        result[layer_name] = np.asarray(pages, dtype=np.int64)
    for (num_pages, page_size, budget, ratio, tail_warm), names in batches.items():
        selections = _score_topk_batch(
            [_as_int64(topk_by_layer[name]) for name in names],
            num_pages,
            page_size,
            page_budget=budget,
            page_ratio=ratio,
            tail_warm=tail_warm,
        )
        result.update(zip(names, selections))
    return {layer_name: result[layer_name] for layer_name in layer_policies}


def _as_int64(topk: np.ndarray | Sequence[int] | torch.Tensor) -> np.ndarray:
    if isinstance(topk, torch.Tensor):
        topk = topk.detach().cpu().numpy()
    return np.asarray(topk, dtype=np.int64).reshape(-1)


@dataclass(frozen=True)
class ProducerLayerGeometry:
    """Static per-layer facts both producer sides need to finalize warm sets."""

    policies: Mapping[str, UnifiedKVLayerPolicy]
    partial_layers: frozenset[str]
    group_id_by_layer: Mapping[str, int]
    block_size_by_layer: Mapping[str, int]
    storage_page_size_by_layer: Mapping[str, int]

    def logical_page_count_by_layer(self, num_prompt_tokens: int) -> dict[str, int]:
        return {
            layer_name: cdiv(num_prompt_tokens, block_size)
            for layer_name, block_size in self.block_size_by_layer.items()
        }

    def finalize_partial_warm_pages(
        self,
        topk_by_layer: Mapping[str, np.ndarray | Sequence[int] | torch.Tensor],
        *,
        num_prompt_tokens: int,
    ) -> dict[str, np.ndarray]:
        missing = self.partial_layers - set(topk_by_layer)
        if missing:
            raise KeyError(f"missing warm candidates for {sorted(missing)!r}")
        return finalize_warm_pages(
            topk_by_layer,
            {name: self.policies[name] for name in sorted(self.partial_layers)},
            self.logical_page_count_by_layer(num_prompt_tokens),
            self.storage_page_size_by_layer,
            num_prompt_tokens=num_prompt_tokens,
            block_size_by_layer=self.block_size_by_layer,
        )


def build_producer_layer_geometry(
    config: UnifiedKVConfig, kv_cache_config: KVCacheConfig
) -> ProducerLayerGeometry:
    """Derive handoff policies (consumer view) and page geometry per layer."""
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
    from vllm.v1.unified_kv.policy import UnifiedKVPolicyMap

    # Handoff policies describe the destination, not the producer. The
    # consumer view must also carry the placement conservation validates
    # for, which is a property of the real consumer's own config.
    target_config = replace(config, role="consumer", page_placement="worker")
    policy_map = UnifiedKVPolicyMap.from_kv_cache_config(target_config, kv_cache_config)
    policies: dict[str, UnifiedKVLayerPolicy] = {}
    group_id_by_layer: dict[str, int] = {}
    block_size_by_layer: dict[str, int] = {}
    storage_page_size_by_layer: dict[str, int] = {}
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        group_spec = group.kv_cache_spec
        for layer_name in group.layer_names:
            layer_spec = group_spec
            if isinstance(group_spec, UniformTypeKVCacheSpecs):
                layer_spec = group_spec.kv_cache_specs[layer_name]
            policies[layer_name] = policy_map.policy_for_layer(layer_name)
            group_id_by_layer[layer_name] = group_id
            block_size_by_layer[layer_name] = layer_spec.block_size
            storage_page_size_by_layer[layer_name] = getattr(
                layer_spec, "storage_block_size", layer_spec.block_size
            )
    return ProducerLayerGeometry(
        policies=policies,
        partial_layers=frozenset(
            name
            for name, policy in policies.items()
            if policy.transfer_mode == "partial"
        ),
        group_id_by_layer=group_id_by_layer,
        block_size_by_layer=block_size_by_layer,
        storage_page_size_by_layer=storage_page_size_by_layer,
    )


@dataclass
class C4APermutationStats:
    """Process-wide counters for the producer C4A permutation."""

    requests: int = 0
    private_pages: int = 0
    swapped_slots: int = 0
    freeable_blocks: int = 0
    mismatches: int = 0
    discarded: int = 0
    released_blocks: int = 0
    export_before_swap: int = 0
    swap_keys_sync: int = 0
    swap_keys_deferred: int = 0
    swap_keys_aborted_to_evict: int = 0
    evict_keys_sync: int = 0
    evict_keys_deferred: int = 0

    def record_plan(self, plan: C4APermutationPlan) -> None:
        self.requests += 1
        self.private_pages += plan.num_private_pages
        self.swapped_slots += plan.num_swapped_slots
        self.freeable_blocks += plan.num_pages - plan.freed_from
        if _STATS_LOG_INTERVAL > 0 and self.requests % _STATS_LOG_INTERVAL == 0:
            logger.info(
                "Unified KV C4A permutation: requests=%d private_pages=%d "
                "swapped_slots=%d freeable_blocks=%d released_blocks=%d "
                "export_before_swap=%d swap_keys_sync=%d swap_keys_deferred=%d "
                "swap_keys_aborted=%d evict_keys_sync=%d evict_keys_deferred=%d "
                "mismatches=%d discarded=%d",
                self.requests,
                self.private_pages,
                self.swapped_slots,
                self.freeable_blocks,
                self.released_blocks,
                self.export_before_swap,
                self.swap_keys_sync,
                self.swap_keys_deferred,
                self.swap_keys_aborted_to_evict,
                self.evict_keys_sync,
                self.evict_keys_deferred,
                self.mismatches,
                self.discarded,
            )


C4A_PERMUTATION_STATS = C4APermutationStats()


@dataclass(frozen=True)
class PackedSlotRegion:
    """Byte geometry of one layer's slot in every packed block."""

    layer_offset_bytes: int
    slot_bytes: int
    frame_stride_bytes: int


def build_slot_swap_offsets(
    plan: C4APermutationPlan,
    spec: C4APermuteSpec,
    regions: Mapping[str, PackedSlotRegion],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Translate a plan into byte offsets of the slots each swap exchanges.

    Returns:
        ``(offsets_a, offsets_b, slot_bytes)``; every pair is one slot swap.
    """
    block_ids = np.asarray(spec.block_ids, dtype=np.int64)
    offsets_a: list[np.ndarray] = []
    offsets_b: list[np.ndarray] = []
    slot_bytes: int | None = None
    for layer_name, positions_a in plan.swap_a.items():
        if positions_a.size == 0:
            continue
        region = regions.get(layer_name)
        if region is None:
            raise KeyError(f"no packed slot region for {layer_name!r}")
        if slot_bytes is None:
            slot_bytes = region.slot_bytes
        elif region.slot_bytes != slot_bytes:
            raise ValueError("C4A layers must share one slot size")
        base = plan.first_private_page
        blocks_a = block_ids[positions_a - base]
        blocks_b = block_ids[plan.swap_b[layer_name] - base]
        offsets_a.append(
            blocks_a * region.frame_stride_bytes + region.layer_offset_bytes
        )
        offsets_b.append(
            blocks_b * region.frame_stride_bytes + region.layer_offset_bytes
        )
    if slot_bytes is None:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, 0
    return np.concatenate(offsets_a), np.concatenate(offsets_b), slot_bytes


def _word_dtype(alignment: int) -> torch.dtype:
    for size, dtype in ((8, torch.int64), (4, torch.int32), (2, torch.int16)):
        if alignment % size == 0:
            return dtype
    return torch.uint8


def _slot_words(
    storage_bytes: torch.Tensor,
    offsets_a: np.ndarray,
    offsets_b: np.ndarray,
    slot_bytes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """View the storage in the widest word every slot is aligned to.

    Returns ``(words, word_offsets_a, word_offsets_b, words_per_slot)``.
    """
    if storage_bytes.dtype != torch.uint8 or storage_bytes.dim() != 1:
        raise ValueError("storage_bytes must be a flat uint8 tensor")
    end = int(max(offsets_a.max(), offsets_b.max())) + slot_bytes
    if int(min(offsets_a.min(), offsets_b.min())) < 0 or end > storage_bytes.numel():
        raise IndexError("slot offsets exceed the packed storage")
    alignment = int(
        np.gcd.reduce(
            np.concatenate(
                [
                    offsets_a,
                    offsets_b,
                    np.array([slot_bytes, storage_bytes.data_ptr()], dtype=np.int64),
                ]
            )
        )
    )
    dtype = _word_dtype(alignment)
    word = torch.empty((), dtype=dtype).element_size()
    usable = storage_bytes.numel() - storage_bytes.numel() % word
    words = storage_bytes[:usable].view(dtype)
    device = storage_bytes.device
    a_cpu = torch.from_numpy(offsets_a // word)
    b_cpu = torch.from_numpy(offsets_b // word)
    if device.type == "cuda":
        a_cpu = a_cpu.pin_memory()
        b_cpu = b_cpu.pin_memory()
    word_a = a_cpu.to(device, non_blocking=True)
    word_b = b_cpu.to(device, non_blocking=True)
    return words, word_a, word_b, slot_bytes // word


def swap_packed_slots(
    storage_bytes: torch.Tensor,
    offsets_a: np.ndarray,
    offsets_b: np.ndarray,
    slot_bytes: int,
) -> None:
    """Exchange ``slot_bytes`` at each pair of byte offsets, in place.

    The pairs must be disjoint, which the plan guarantees: transpositions of
    one layer never share a position and different layers own different
    in-block offsets. Runs on the current stream.
    """
    if offsets_a.size == 0:
        return
    words, word_a, word_b, num_words = _slot_words(
        storage_bytes, offsets_a, offsets_b, slot_bytes
    )
    device = storage_bytes.device
    if device.type == "cuda" and _swap_kernel is not None:
        block = 512
        grid = (int(offsets_a.size), cdiv(num_words, block))
        _swap_kernel[grid](words, word_a, word_b, num_words, BLOCK=block)
        return
    columns = torch.arange(num_words, device=device)
    index_a = (word_a[:, None] + columns).reshape(-1)
    index_b = (word_b[:, None] + columns).reshape(-1)
    values_a = words[index_a]
    words[index_a] = words[index_b]
    words[index_b] = values_a


def move_packed_slots(
    storage_bytes: torch.Tensor,
    sources: np.ndarray,
    destinations: np.ndarray,
    slot_bytes: int,
) -> None:
    """Copy ``slot_bytes`` from each source byte offset to its destination.

    Every source is read before any destination is written, so a destination
    may be another pair's source (re-homing a swap cycle). Destinations must
    be disjoint. Runs on the current stream.
    """
    if sources.size == 0:
        return
    device = storage_bytes.device
    src_set = {int(s) for s in sources.tolist()}
    dst_set = {int(d) for d in destinations.tolist()}
    if (
        device.type == "cuda"
        and storage_bytes.nbytes % slot_bytes == 0
        and src_set.isdisjoint(dst_set)
        and int(sources.min()) >= 0
        and int(destinations.min()) >= 0
        and (sources % slot_bytes == 0).all()
        and (destinations % slot_bytes == 0).all()
    ):
        num_frames = storage_bytes.nbytes // slot_bytes
        frames_2d = storage_bytes.view(num_frames, slot_bytes)
        src_idx = torch.as_tensor(sources // slot_bytes, dtype=torch.int64, device=device)
        dst_idx = torch.as_tensor(destinations // slot_bytes, dtype=torch.int64, device=device)
        frames_2d.index_copy_(0, dst_idx, torch.index_select(frames_2d, 0, src_idx))
        return
    words, word_src, word_dst, num_words = _slot_words(
        storage_bytes, sources, destinations, slot_bytes
    )
    if device.type == "cuda" and _copy_kernel is not None:
        staged = torch.empty(sources.size * num_words, dtype=words.dtype, device=device)
        rows = torch.arange(sources.size, device=device) * num_words
        block = 512
        grid = (int(sources.size), cdiv(num_words, block))
        _copy_kernel[grid](words, word_src, staged, rows, num_words, BLOCK=block)
        _copy_kernel[grid](staged, rows, words, word_dst, num_words, BLOCK=block)
        return
    columns = torch.arange(num_words, device=device)
    staged = words[(word_src[:, None] + columns).reshape(-1)]
    words[(word_dst[:, None] + columns).reshape(-1)] = staged


def snapshot_slots(
    storage_bytes: torch.Tensor, offsets: np.ndarray, slot_bytes: int
) -> torch.Tensor:
    """Copy out ``slot_bytes`` at each byte offset, one row per offset."""
    device = storage_bytes.device
    if offsets.size == 0:
        return torch.empty((0, slot_bytes), dtype=torch.uint8, device=device)
    rows = [storage_bytes[int(offset) : int(offset) + slot_bytes] for offset in offsets]
    return torch.stack(rows)


def _build_swap_kernel():
    from vllm.triton_utils import HAS_TRITON, tl, triton

    if not HAS_TRITON:
        return None

    @triton.jit
    def _kernel(words_ptr, word_a_ptr, word_b_ptr, num_words, BLOCK: tl.constexpr):
        pair = tl.program_id(0)
        columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = columns < num_words
        a = tl.load(word_a_ptr + pair)
        b = tl.load(word_b_ptr + pair)
        values_a = tl.load(words_ptr + a + columns, mask=mask)
        values_b = tl.load(words_ptr + b + columns, mask=mask)
        tl.store(words_ptr + a + columns, values_b, mask=mask)
        tl.store(words_ptr + b + columns, values_a, mask=mask)

    return _kernel


def _build_copy_kernel():
    from vllm.triton_utils import HAS_TRITON, tl, triton

    if not HAS_TRITON:
        return None

    @triton.jit
    def _kernel(
        src_ptr, src_off_ptr, dst_ptr, dst_off_ptr, num_words, BLOCK: tl.constexpr
    ):
        pair = tl.program_id(0)
        columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = columns < num_words
        src = tl.load(src_off_ptr + pair)
        dst = tl.load(dst_off_ptr + pair)
        values = tl.load(src_ptr + src + columns, mask=mask)
        tl.store(dst_ptr + dst + columns, values, mask=mask)

    return _kernel


_swap_kernel = _build_swap_kernel()
_copy_kernel = _build_copy_kernel()


def packed_storage_bytes(storage: torch.UntypedStorage) -> torch.Tensor:
    """Return a flat uint8 view of a packed KV allocation."""
    return torch.empty(0, dtype=torch.uint8, device=storage.device).set_(
        storage, 0, (storage.nbytes(),), (1,)
    )


_SWAP_READY_SLOTS = 65536
_SWAP_READY_DIR = "/dev/shm" if os.path.isdir("/dev/shm") else "/tmp"


def c4a_swap_shm_path(engine_id: str, pp_rank: int, tp_rank: int) -> str:
    """Shared-memory path for one producer ``(engine_id, pp_rank, tp_rank)``."""
    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", str(engine_id))
    return os.path.join(
        _SWAP_READY_DIR,
        f"ukv_c4a_swap_{safe_id}_s{int(pp_rank)}_r{int(tp_rank)}.shm",
    )


class C4ASwapReadyTable:
    """Lock-free shared-memory table signaling per-rank C4A GPU swap completion.

    Producer worker ``(pp_rank, tp_rank)`` writes monotonic ``prefill_request_id``
    into ``slots[pfid & 0xFFFF]`` after ``swap_packed_slots`` finishes on its
    GPU; the co-located consumer worker ``(pp_rank, tp_rank)`` polls ``is_ready``
    in O(1) (~50 ns) before posting NIXL READs of C4A ``partial`` warm pages,
    removing ``EngineCore`` from the GPU swap synchronization path.
    """

    def __init__(self, path: str, *, create: bool) -> None:
        self.path = path
        self._owner = create
        nbytes = _SWAP_READY_SLOTS * 8
        if create:
            tmp_path = f"{path}.tmp.{os.getpid()}"
            fd = os.open(tmp_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            try:
                os.ftruncate(fd, nbytes)
                mm = mmap.mmap(fd, nbytes, access=mmap.ACCESS_WRITE)
            finally:
                os.close(fd)
            os.replace(tmp_path, path)
        else:
            fd = os.open(path, os.O_RDONLY)
            try:
                mm = mmap.mmap(fd, nbytes, access=mmap.ACCESS_READ)
            finally:
                os.close(fd)
        self._mm = mm
        self._array = np.ndarray((_SWAP_READY_SLOTS,), dtype=np.uint64, buffer=mm)

    def mark_ready(self, prefill_request_id: int) -> None:
        pfid = int(prefill_request_id)
        if pfid > 0:
            self._array[pfid & (_SWAP_READY_SLOTS - 1)] = np.uint64(pfid)

    def is_ready(self, prefill_request_id: int) -> bool:
        pfid = int(prefill_request_id)
        if pfid <= 0:
            return True
        return int(self._array[pfid & (_SWAP_READY_SLOTS - 1)]) == pfid

    def unlink(self) -> None:
        if self._owner:
            with contextlib.suppress(OSError):
                os.unlink(self.path)
