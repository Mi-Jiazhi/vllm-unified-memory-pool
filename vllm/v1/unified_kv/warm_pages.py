# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Warm-page selection policies for generic Unified KV."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from vllm.v1.unified_kv.policy import UnifiedKVLayerPolicy
    from vllm.v1.unified_kv.warm_metadata import UnifiedKVWarmPageCandidate

UnifiedKVWarmPolicy = Literal["all", "stride", "recent", "score_topk"]


def _dedupe_sorted(page_ids: Sequence[int], num_pages: int) -> list[int]:
    return sorted({page_id for page_id in page_ids if 0 <= page_id < num_pages})


def _positive_stride(stride: int | None) -> int:
    if stride is None:
        return 1
    return max(1, stride)


def proportional_page_budget(
    num_pages: int,
    page_ratio: float | None,
) -> int | None:
    """Return the ratio-derived warm budget, or None in legacy budget mode.

    ``page_ratio is None`` means legacy mode: the caller falls back to the
    fixed ``page_budget``. Otherwise the budget is proportional to the
    request's logical page count, clamped to [1, num_pages].
    """
    if page_ratio is None:
        return None
    return max(1, min(num_pages, math.ceil(num_pages * page_ratio)))


def _recent_pages(num_pages: int, page_budget: int) -> list[int]:
    if page_budget <= 0:
        return list(range(num_pages))
    start = max(0, num_pages - page_budget)
    return list(range(start, num_pages))


def aggregate_ranked_page_scores(
    compressed_topk_indices: Sequence[int],
    *,
    storage_page_size: int,
    num_pages: int,
) -> list[float]:
    """Aggregate reciprocal-rank scores into logical storage pages."""
    if storage_page_size <= 0:
        raise ValueError("storage_page_size must be positive.")
    scores = [0.0] * max(0, num_pages)
    for rank, token_index in enumerate(compressed_topk_indices):
        if token_index < 0:
            continue
        page_id = token_index // storage_page_size
        if page_id >= len(scores):
            continue
        scores[page_id] += 1.0 / (rank + 1)
    return scores


def ranked_page_score_array(
    compressed_topk_indices: np.ndarray | Sequence[int],
    *,
    storage_page_size: int,
    num_pages: int,
) -> np.ndarray:
    """Vectorized ``aggregate_ranked_page_scores`` with identical float64 bits.

    ``np.bincount`` accumulates its weights in input order, which is the
    summation order of the scalar loop, so ties resolve the same way.
    """
    if storage_page_size <= 0:
        raise ValueError("storage_page_size must be positive.")
    num_pages = max(0, num_pages)
    indices = np.asarray(compressed_topk_indices, dtype=np.int64).reshape(-1)
    weights = 1.0 / np.arange(1, indices.size + 1, dtype=np.float64)
    page_ids = indices // storage_page_size
    valid = (indices >= 0) & (page_ids < num_pages)
    return np.bincount(page_ids[valid], weights=weights[valid], minlength=num_pages)


def convert_equal_byte_page_budget(
    page_budget: int,
    *,
    source_page_size: int,
    target_page_size: int,
) -> int:
    """Convert a page budget while preserving compressed-token bytes."""
    if page_budget < 0:
        raise ValueError("page_budget must be non-negative.")
    if source_page_size <= 0 or target_page_size <= 0:
        raise ValueError("page sizes must be positive.")
    if page_budget == 0:
        return 0
    return math.ceil(page_budget * source_page_size / target_page_size)


def select_candidate_warm_pages(
    candidate: UnifiedKVWarmPageCandidate,
    *,
    policy: UnifiedKVLayerPolicy,
) -> list[int]:
    """Select pages for one layer using its own policy and budget."""
    scores = aggregate_ranked_page_scores(
        candidate.compressed_topk_indices.tolist(),
        storage_page_size=candidate.storage_page_size,
        num_pages=candidate.prompt_logical_pages,
    )
    return select_warm_pages(
        candidate.prompt_logical_pages,
        policy=policy.warm_policy,
        page_budget=policy.local_page_budget,
        page_ratio=policy.local_page_ratio,
        stride=policy.stride,
        scores=scores,
    )


def select_warm_pages_by_layer(
    candidates: Mapping[str, UnifiedKVWarmPageCandidate],
    layer_policies: Mapping[str, UnifiedKVLayerPolicy],
) -> dict[str, list[int]]:
    """Apply per-layer budgets without sharing a global page quota."""
    result: dict[str, list[int]] = {}
    for layer_name, candidate in candidates.items():
        policy = layer_policies[layer_name]
        result[layer_name] = select_candidate_warm_pages(
            candidate,
            policy=policy,
        )
    return result


def select_warm_pages(
    num_pages: int,
    *,
    policy: UnifiedKVWarmPolicy = "all",
    page_budget: int = 0,
    stride: int | None = None,
    scores: Sequence[float] | None = None,
    page_ratio: float | None = None,
) -> list[int]:
    """Select logical KV pages that should be local after initial handoff.

    The selector is deterministic so producer and consumer can independently
    derive the same warm set from the request length and policy inputs.

    When ``page_ratio`` is set (a float in (0, 1]) the warm budget is
    proportional to the request's page count —
    ``clamp(ceil(num_pages * page_ratio), 1, num_pages)`` — and ``page_budget``
    is ignored. ``page_ratio=None`` keeps the legacy fixed budget, where a
    ``page_budget`` of 0 under ``score_topk`` selects every page.
    """
    if num_pages <= 0:
        return []

    if policy == "all":
        return list(range(num_pages))

    ratio_budget = proportional_page_budget(num_pages, page_ratio)
    page_budget = max(0, page_budget if ratio_budget is None else ratio_budget)

    if policy == "recent":
        return _recent_pages(num_pages, page_budget)

    if policy == "stride":
        selected = list(range(0, num_pages, _positive_stride(stride)))
        last_page = num_pages - 1
        if last_page not in selected:
            selected.append(last_page)
        if page_budget > 0 and len(selected) > page_budget:
            if page_budget == 1:
                selected = [last_page]
            else:
                selected = selected[: page_budget - 1] + [last_page]
        return _dedupe_sorted(selected, num_pages)

    if policy == "score_topk":
        if page_budget == 0:
            return list(range(num_pages))
        if not scores:
            return _recent_pages(num_pages, page_budget)
        score_count = min(num_pages, len(scores))
        scored_candidates = [
            page_id for page_id in range(score_count) if scores[page_id] > 0
        ]
        selected = sorted(
            scored_candidates,
            key=lambda idx: (scores[idx], -idx),
            reverse=True,
        )[:page_budget]
        if len(selected) < page_budget:
            for page_id in range(num_pages - 1, -1, -1):
                if page_id not in selected:
                    selected.append(page_id)
                if len(selected) == page_budget:
                    break
        return _dedupe_sorted(selected, num_pages)

    raise ValueError(
        f"Invalid Unified KV warm policy {policy!r}. Expected one of: "
        "all, stride, recent, score_topk."
    )
