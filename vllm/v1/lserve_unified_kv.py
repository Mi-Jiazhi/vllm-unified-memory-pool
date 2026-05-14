# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Helpers for LServe P/D Unified KV page residency and warm selection."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

LServeUnifiedKVWarmPolicy = Literal["all", "stride", "recent", "score_topk"]
LSERVE_REMOTE_BLOCK_ID = -1


class LServeRetrievalPageState(IntEnum):
    """State values tracked for decode-side retrieval logical pages."""

    REMOTE = 0
    FETCHING = 1
    LOCAL_READY = 2
    EVICTING = 3


@dataclass(frozen=True, kw_only=True)
class LServeRetrievalPageEntry:
    """Metadata for one retrieval logical page under Unified KV."""

    logical_page_id: int
    state: LServeRetrievalPageState
    local_block_id: int | None
    remote_owner_rank: int | None = None
    score: float | None = None
    last_access_step: int = 0


def env_flag_enabled(name: str) -> bool:
    """Return whether a boolean-like environment variable is enabled."""
    return os.getenv(name, "0").lower() in {"1", "true", "yes", "on"}


def env_nonnegative_int(name: str, default: int) -> int:
    """Read a non-negative integer environment variable with fallback."""
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return max(0, value)


def env_positive_int(name: str, default: int) -> int:
    """Read a positive integer environment variable with fallback."""
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return max(1, value)


def get_unified_kv_warm_policy() -> LServeUnifiedKVWarmPolicy:
    """Return the configured Unified KV warm-page selection policy."""
    policy = os.getenv("LSERVE_UNIFIED_KV_WARM_POLICY", "all").lower()
    if policy in {"all", "stride", "recent", "score_topk"}:
        return policy  # type: ignore[return-value]
    return "all"


def get_unified_kv_warm_page_budget() -> int:
    """Return the maximum warm retrieval pages, where 0 means unlimited."""
    return env_nonnegative_int("LSERVE_UNIFIED_KV_WARM_PAGE_BUDGET", 0)


def get_unified_kv_stride() -> int:
    """Return the deterministic page stride used by the stride policy."""
    return env_positive_int("LSERVE_UNIFIED_KV_STRIDE", 3)


def is_lserve_unified_kv_enabled() -> bool:
    """Return whether real LServe Unified KV metadata is enabled."""
    return env_flag_enabled("LSERVE_UNIFIED_KV")


def is_lserve_unified_kv_decode_residency_enabled() -> bool:
    """Return whether decode should allocate only warm retrieval pages."""
    return (
        is_lserve_unified_kv_enabled()
        and env_flag_enabled("LSERVE_UNIFIED_KV_DECODE_RESIDENCY")
    )


def select_lserve_unified_kv_warm_pages(
    num_logical_pages: int,
    *,
    policy: LServeUnifiedKVWarmPolicy | None = None,
    page_budget: int | None = None,
    stride: int | None = None,
    scores: list[float] | None = None,
) -> list[int]:
    """Select retrieval logical pages that should be resident on decode.

    The function is deterministic when scores are absent so producer and
    consumer can independently derive the same initial warm set from request
    length and environment configuration.
    """
    if num_logical_pages <= 0:
        return []

    policy = get_unified_kv_warm_policy() if policy is None else policy
    page_budget = (
        get_unified_kv_warm_page_budget()
        if page_budget is None
        else max(0, page_budget)
    )
    stride = get_unified_kv_stride() if stride is None else max(1, stride)

    if policy == "all":
        selected = list(range(num_logical_pages))
    elif policy == "stride":
        selected = [idx for idx in range(num_logical_pages) if idx % stride == 0]
        if num_logical_pages - 1 not in selected:
            selected.append(num_logical_pages - 1)
    elif policy == "score_topk" and scores:
        score_count = min(num_logical_pages, len(scores))
        selected = sorted(
            range(score_count),
            key=lambda idx: scores[idx],
            reverse=True,
        )
    else:
        selected = list(range(num_logical_pages))

    if policy in {"recent", "score_topk"} and (not scores or policy == "recent"):
        if page_budget > 0:
            start = max(0, num_logical_pages - page_budget)
            selected = list(range(start, num_logical_pages))
        else:
            selected = list(range(num_logical_pages))

    last_page = num_logical_pages - 1
    if last_page not in selected:
        selected.append(last_page)

    if page_budget > 0 and len(selected) > page_budget:
        selected = selected[:page_budget]
        if last_page not in selected:
            selected[-1] = last_page

    if num_logical_pages > 0 and not selected:
        selected = [last_page]

    return sorted(set(idx for idx in selected if 0 <= idx < num_logical_pages))


def build_lserve_retrieval_residency(
    num_logical_pages: int,
    local_block_ids_by_logical_page: dict[int, int],
    *,
    remote_owner_rank: int | None = None,
) -> list[LServeRetrievalPageEntry]:
    """Build explicit residency metadata for retrieval logical pages."""
    entries: list[LServeRetrievalPageEntry] = []
    for logical_page_id in range(max(0, num_logical_pages)):
        local_block_id = local_block_ids_by_logical_page.get(logical_page_id)
        state = (
            LServeRetrievalPageState.LOCAL_READY
            if local_block_id is not None
            else LServeRetrievalPageState.REMOTE
        )
        entries.append(
            LServeRetrievalPageEntry(
                logical_page_id=logical_page_id,
                state=state,
                local_block_id=local_block_id,
                remote_owner_rank=remote_owner_rank,
            )
        )
    return entries
