# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Helpers for LServe P/D Unified KV page residency and warm selection."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

LServeUnifiedKVWarmPolicy = Literal["all", "stride", "recent", "score_topk"]
LSERVE_REMOTE_BLOCK_ID = -1
LSERVE_UNIFIED_KV_WARM_SINK_PAGES = 10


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
    """Return the maximum warm retrieval pages, where 0 means policy default."""
    return env_nonnegative_int("LSERVE_UNIFIED_KV_WARM_PAGE_BUDGET", 0)


def get_unified_kv_warm_topk_tokens(prompt_len: int) -> int:
    """Return score-topk token budget, defaulting to one third of prompt len."""
    value = os.getenv("LSERVE_UNIFIED_KV_WARM_TOPK_TOKENS")
    if value:
        try:
            return max(1, int(value))
        except ValueError:
            pass
    return max(1, math.ceil(max(1, prompt_len) / 3))


def get_unified_kv_score_topk_file() -> str:
    """Return the JSONL file used to share score-topk warm pages."""
    return os.path.abspath(
        os.path.expanduser(
            os.getenv(
                "LSERVE_UNIFIED_KV_SCORE_TOPK_FILE",
                "lserve_unified_kv_score_topk_pages.jsonl",
            )
        )
    )


def is_lserve_unified_kv_record_metrics_enabled() -> bool:
    """Return whether Unified KV metric sidecar files should be written."""
    return env_flag_enabled("LSERVE_UNIFIED_KV_RECORD_METRICS")


def is_lserve_pk_fire_and_wait_record_metrics_enabled() -> bool:
    """Return whether PK fire_and_wait diagnostics should be written."""
    return env_flag_enabled("LSERVE_PK_FIRE_AND_WAIT_RECORD_METRICS")


def _read_score_topk_records() -> list[dict[str, object]]:
    if not is_lserve_pk_fire_and_wait_record_metrics_enabled():
        return []
    path = get_unified_kv_score_topk_file()
    if not os.path.exists(path):
        return []
    records: list[dict[str, object]] = []
    try:
        with open(path, encoding="utf-8") as score_file:
            for line in score_file:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict):
                    records.append(record)
    except OSError:
        return []
    return records


def _sanitize_page_ids(
    values: object,
    num_logical_pages: int,
) -> list[int] | None:
    if not isinstance(values, list):
        return None
    return sorted({
        int(page_id)
        for page_id in values
        if isinstance(page_id, int | float)
        and 0 <= int(page_id) < num_logical_pages
    })


def read_lserve_score_topk_warm_pages(
    request_id: str,
    group_idx: int,
    num_logical_pages: int,
) -> list[int] | None:
    """Read the latest score-topk union pages for one request/group."""
    selected: list[int] | None = None
    for record in _read_score_topk_records():
        if record.get("request_id") != request_id:
            continue
        groups = record.get("groups")
        if not isinstance(groups, dict):
            continue
        pages = _sanitize_page_ids(groups.get(str(group_idx)), num_logical_pages)
        if pages is not None:
            selected = pages
    return selected


def read_lserve_layer_score_topk_warm_pages(
    request_id: str,
    layer_name: str,
    group_idx: int,
    num_logical_pages: int,
) -> list[int] | None:
    """Read latest score-topk pages for one request/layer/group."""
    selected: list[int] | None = None
    for record in _read_score_topk_records():
        if record.get("request_id") != request_id:
            continue
        layers = record.get("layers")
        if not isinstance(layers, dict):
            continue
        layer_entry = layers.get(layer_name)
        if not isinstance(layer_entry, dict):
            continue
        groups = layer_entry.get("groups")
        if not isinstance(groups, dict):
            continue
        pages = _sanitize_page_ids(groups.get(str(group_idx)), num_logical_pages)
        if pages is not None:
            selected = pages
    return selected


def read_lserve_score_topk_reserve_pages(
    request_id: str,
    group_idx: int,
    num_logical_pages: int,
) -> list[int] | None:
    """Return stable reservation slots sized for per-layer score-topk pages."""
    max_pages = 0
    for record in _read_score_topk_records():
        if record.get("request_id") != request_id:
            continue
        layers = record.get("layers")
        if not isinstance(layers, dict):
            continue
        for layer_entry in layers.values():
            if not isinstance(layer_entry, dict):
                continue
            groups = layer_entry.get("groups")
            if not isinstance(groups, dict):
                continue
            pages = _sanitize_page_ids(groups.get(str(group_idx)), num_logical_pages)
            if pages is not None:
                max_pages = max(max_pages, len(pages))
    if max_pages <= 0:
        return None
    return list(range(min(max_pages, num_logical_pages)))


def append_lserve_score_topk_warm_pages(
    request_id: str,
    groups: dict[int, list[int]],
    *,
    layers: dict[str, dict[int, list[int]]] | None = None,
    layer_head_groups: (
        dict[str, dict[int, dict[int, list[int]]]] | None
    ) = None,
) -> None:
    """Append score-topk selected pages for cross-process decode allocation."""
    if not is_lserve_pk_fire_and_wait_record_metrics_enabled():
        return
    if not groups and not layers and not layer_head_groups:
        return
    path = get_unified_kv_score_topk_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    record: dict[str, object] = {"request_id": request_id}
    if groups:
        record["groups"] = {
            str(group_idx): pages for group_idx, pages in groups.items()
        }
    if layers or layer_head_groups:
        serialized_layers: dict[str, dict[str, object]] = {}
        if layers:
            serialized_layers = {
                layer_name: {
                    "groups": {
                        str(group_idx): pages
                        for group_idx, pages in layer_groups.items()
                    }
                }
                for layer_name, layer_groups in layers.items()
            }
        for layer_name, layer_groups in (layer_head_groups or {}).items():
            layer_entry = serialized_layers.setdefault(layer_name, {})
            layer_entry["head_groups"] = {
                str(group_idx): {
                    str(head_idx): pages
                    for head_idx, pages in head_groups.items()
                }
                for group_idx, head_groups in layer_groups.items()
            }
        record["layers"] = serialized_layers
    with open(path, "a", encoding="utf-8") as score_file:
        score_file.write(json.dumps(record, sort_keys=True) + "\n")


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
    if policy == "score_topk" and page_budget <= 0:
        page_budget = max(1, math.ceil(num_logical_pages / 3))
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
            key=lambda idx: (scores[idx], idx),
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
    sink_pages = list(range(min(LSERVE_UNIFIED_KV_WARM_SINK_PAGES,
                                num_logical_pages)))
    protected_pages = sink_pages.copy()
    if last_page not in protected_pages:
        protected_pages.append(last_page)

    if policy != "all":
        protected_set = set(protected_pages)
        selected = protected_pages + [
            page_id for page_id in selected if page_id not in protected_set
        ]

    if page_budget > 0 and len(selected) > page_budget:
        effective_budget = max(page_budget, len(protected_pages))
        selected = selected[:effective_budget]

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
