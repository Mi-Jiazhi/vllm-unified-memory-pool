# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Helpers for LServe P/D Unified KV page residency and warm selection."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass
from enum import IntEnum
from collections.abc import Sequence
from typing import Literal

LServeUnifiedKVWarmPolicy = Literal["all", "stride", "recent", "score_topk"]
LServeUnifiedKVEvictionPolicy = Literal["none", "lru"]
LSERVE_REMOTE_BLOCK_ID = -1
LSERVE_UNIFIED_KV_WARM_SINK_PAGES = 10
_DECODE_LRU_LOCK = threading.Lock()
_DECODE_LRU_METRIC_LOCK = threading.Lock()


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


@dataclass(frozen=True, kw_only=True)
class LServeDecodeLRUInstall:
    """One planned decode-side retrieval page cache replacement."""

    logical_page_id: int
    target_block_id: int
    victim_logical_page_id: int


@dataclass(kw_only=True)
class LServeDecodeLRUResidency:
    """Mutable decode-side per-layer retrieval page cache state."""

    request_id: str
    layer_name: str
    group_idx: int
    logical_to_block: dict[int, int]
    block_to_logical: dict[int, int]
    last_access_step: dict[int, int]
    protected_pages: set[int]
    reserved_block_ids: tuple[int, ...]
    prompt_logical_pages: int
    logical_page_count: int
    local_page_budget: int
    version: int = 0


_DECODE_LRU_RESIDENCY: dict[
    tuple[str, str, int],
    LServeDecodeLRUResidency,
] = {}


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


def get_unified_kv_local_page_budget() -> int:
    """Return the decode-side retrieval page cache capacity, 0 for warm size."""
    return env_nonnegative_int("LSERVE_UNIFIED_KV_LOCAL_PAGE_BUDGET", 0)


def get_unified_kv_eviction_policy() -> LServeUnifiedKVEvictionPolicy:
    """Return the configured Unified KV decode cache eviction policy."""
    policy = os.getenv("LSERVE_UNIFIED_KV_EVICTION_POLICY", "none").lower()
    if policy in {"none", "lru"}:
        return policy  # type: ignore[return-value]
    return "none"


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


def get_lserve_pk_lru_metrics_file() -> str:
    """Return the JSONL file used for PK/TMA LRU diagnostics."""
    configured_path = os.getenv("LSERVE_PK_LRU_METRICS_FILE")
    if configured_path:
        return configured_path
    fire_wait_path = (
        os.getenv("LSERVE_PK_FIRE_AND_WAIT_METRICS_FILE")
        or os.getenv("LSERVE_PK_FIRE_AND_WAIT_TIMINGS_FILE")
        or "lserve_pk_fire_and_wait_metrics.jsonl"
    )
    fire_wait_dir = os.path.dirname(os.path.expanduser(fire_wait_path))
    if fire_wait_dir:
        return os.path.join(fire_wait_dir, "lserve_pk_lru_metrics.jsonl")
    return "lserve_pk_lru_metrics.jsonl"


def append_lserve_pk_lru_metric(record: dict[str, object]) -> None:
    """Append one PK/TMA LRU metric when fire/wait metrics are enabled."""
    if not is_lserve_pk_fire_and_wait_record_metrics_enabled():
        return
    path = get_lserve_pk_lru_metrics_file()
    try:
        expanded_path = os.path.abspath(os.path.expanduser(path))
        metric_dir = os.path.dirname(expanded_path)
        if metric_dir:
            os.makedirs(metric_dir, exist_ok=True)
        record.setdefault("schema_version", 1)
        record.setdefault("pid", os.getpid())
        record.setdefault("timestamp", time.time())
        line = json.dumps(record, sort_keys=True, separators=(",", ":"))
        with _DECODE_LRU_METRIC_LOCK:
            with open(expanded_path, "a", encoding="utf-8") as metric_file:
                metric_file.write(line + "\n")
    except OSError:
        return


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


_LSERVE_UNIFIED_KV_ENABLED_CACHE: bool | None = None


def is_lserve_unified_kv_enabled() -> bool:
    """Return whether real LServe Unified KV metadata is enabled.

    Memoized: LSERVE_UNIFIED_KV is process-constant and this is on the per-layer
    decode path, so the repeated os.getenv lookups showed up in traces.
    """
    global _LSERVE_UNIFIED_KV_ENABLED_CACHE
    if _LSERVE_UNIFIED_KV_ENABLED_CACHE is None:
        _LSERVE_UNIFIED_KV_ENABLED_CACHE = env_flag_enabled("LSERVE_UNIFIED_KV")
    return _LSERVE_UNIFIED_KV_ENABLED_CACHE


def is_lserve_unified_kv_decode_residency_enabled() -> bool:
    """Return whether decode should allocate only warm retrieval pages."""
    return (
        is_lserve_unified_kv_enabled()
        and env_flag_enabled("LSERVE_UNIFIED_KV_DECODE_RESIDENCY")
    )


def is_lserve_unified_kv_lru_enabled() -> bool:
    """Return whether decode-side Unified KV LRU installation is enabled."""
    return (
        is_lserve_unified_kv_enabled()
        and get_unified_kv_eviction_policy() == "lru"
        and get_unified_kv_warm_policy() != "all"
    )


def _ceil_div(value: int, divisor: int) -> int:
    if value <= 0:
        return 0
    return (value + divisor - 1) // divisor


def _decode_lru_key(
    request_id: str,
    layer_name: str,
    group_idx: int,
) -> tuple[str, str, int]:
    return request_id, layer_name, int(group_idx)


def _protected_lru_prompt_pages(prompt_logical_pages: int) -> set[int]:
    protected = set(range(min(LSERVE_UNIFIED_KV_WARM_SINK_PAGES,
                              max(0, prompt_logical_pages))))
    if prompt_logical_pages > 0:
        protected.add(prompt_logical_pages - 1)
    return protected


def _sanitize_lru_row(block_row: Sequence[int]) -> list[int]:
    return [int(block_id) for block_id in block_row]


def _build_lru_initial_state(
    *,
    request_id: str,
    layer_name: str,
    group_idx: int,
    block_row: Sequence[int],
    prompt_len: int,
    tokens_per_block: int,
    access_step: int,
) -> LServeDecodeLRUResidency:
    row = _sanitize_lru_row(block_row)
    logical_page_count = len(row)
    prompt_logical_pages = min(
        logical_page_count,
        _ceil_div(prompt_len, max(1, tokens_per_block)),
    )
    protected_pages = _protected_lru_prompt_pages(prompt_logical_pages)
    local_prompt_pages = [
        (page_id, block_id)
        for page_id, block_id in enumerate(row[:prompt_logical_pages])
        if block_id >= 0
    ]
    local_page_budget = get_unified_kv_local_page_budget()
    if local_page_budget > 0:
        protected_local = [
            item for item in local_prompt_pages if item[0] in protected_pages
        ]
        remaining_budget = max(0, local_page_budget - len(protected_local))
        unprotected_local = [
            item for item in local_prompt_pages if item[0] not in protected_pages
        ]
        local_prompt_pages = protected_local + unprotected_local[:remaining_budget]

    logical_to_block: dict[int, int] = {}
    block_to_logical: dict[int, int] = {}
    reserved_block_ids: list[int] = []
    for page_id, block_id in local_prompt_pages:
        if block_id in block_to_logical:
            continue
        logical_to_block[page_id] = block_id
        block_to_logical[block_id] = page_id
        reserved_block_ids.append(block_id)

    return LServeDecodeLRUResidency(
        request_id=request_id,
        layer_name=layer_name,
        group_idx=int(group_idx),
        logical_to_block=logical_to_block,
        block_to_logical=block_to_logical,
        last_access_step={
            page_id: int(access_step) for page_id in logical_to_block
        },
        protected_pages=protected_pages,
        reserved_block_ids=tuple(reserved_block_ids),
        prompt_logical_pages=prompt_logical_pages,
        logical_page_count=logical_page_count,
        local_page_budget=local_page_budget,
    )


def _lru_state_matches_base_row(
    state: LServeDecodeLRUResidency,
    block_row: Sequence[int],
    prompt_len: int,
    tokens_per_block: int,
) -> bool:
    row = _sanitize_lru_row(block_row)
    prompt_logical_pages = min(
        len(row),
        _ceil_div(prompt_len, max(1, tokens_per_block)),
    )
    if (
        state.prompt_logical_pages != prompt_logical_pages
        or state.local_page_budget != get_unified_kv_local_page_budget()
    ):
        return False
    base_prompt_blocks = {
        block_id for block_id in row[:prompt_logical_pages] if block_id >= 0
    }
    return set(state.reserved_block_ids).issubset(base_prompt_blocks)


def _lru_row_from_state(
    state: LServeDecodeLRUResidency,
    block_row: Sequence[int],
) -> list[int]:
    row = _sanitize_lru_row(block_row)
    prompt_pages = min(state.prompt_logical_pages, len(row))
    for page_id in range(prompt_pages):
        row[page_id] = LSERVE_REMOTE_BLOCK_ID
    for page_id, block_id in state.logical_to_block.items():
        if 0 <= page_id < len(row):
            row[page_id] = block_id
    return row


def get_lserve_decode_lru_block_row(
    *,
    request_id: str,
    layer_name: str,
    group_idx: int,
    block_row: Sequence[int],
    prompt_len: int,
    tokens_per_block: int,
    access_step: int,
) -> tuple[list[int], int]:
    """Return the per-layer dynamic LRU row for a request.

    The base row remains scheduler-owned. This overlays only prompt retrieval
    pages that can be restored from prefill; decode-generated pages are kept
    from the base row and are never part of the LRU victim pool.
    """
    key = _decode_lru_key(request_id, layer_name, group_idx)
    with _DECODE_LRU_LOCK:
        state = _DECODE_LRU_RESIDENCY.get(key)
        if state is None or not _lru_state_matches_base_row(
            state,
            block_row,
            prompt_len,
            tokens_per_block,
        ):
            state = _build_lru_initial_state(
                request_id=request_id,
                layer_name=layer_name,
                group_idx=group_idx,
                block_row=block_row,
                prompt_len=prompt_len,
                tokens_per_block=tokens_per_block,
                access_step=access_step,
            )
            _DECODE_LRU_RESIDENCY[key] = state
        else:
            state.logical_page_count = len(block_row)
        return _lru_row_from_state(state, block_row), state.version


def record_lserve_decode_lru_residency_snapshot(
    *,
    request_id: str,
    layer_name: str,
    group_idx: int,
    base_block_row: Sequence[int],
    lru_block_row: Sequence[int],
    prompt_len: int,
    tokens_per_block: int,
    access_step: int,
    version: int,
) -> None:
    """Record the dynamic LRU block row observed during metadata construction."""
    if (
        not is_lserve_pk_fire_and_wait_record_metrics_enabled()
        or not is_lserve_unified_kv_lru_enabled()
    ):
        return
    base_row = _sanitize_lru_row(base_block_row)
    lru_row = _sanitize_lru_row(lru_block_row)
    if len(base_row) != len(lru_row):
        return
    prompt_logical_pages = min(
        len(base_row),
        _ceil_div(prompt_len, max(1, tokens_per_block)),
    )
    base_remote_now_local: list[int] = []
    base_local_now_remote: list[int] = []
    lru_resident_pages: list[int] = []
    lru_resident_blocks: dict[int, int] = {}
    for page_id in range(prompt_logical_pages):
        base_block_id = int(base_row[page_id])
        lru_block_id = int(lru_row[page_id])
        if lru_block_id >= 0:
            lru_resident_pages.append(page_id)
            lru_resident_blocks[page_id] = lru_block_id
        if base_block_id == LSERVE_REMOTE_BLOCK_ID and lru_block_id >= 0:
            base_remote_now_local.append(page_id)
        elif base_block_id >= 0 and lru_block_id == LSERVE_REMOTE_BLOCK_ID:
            base_local_now_remote.append(page_id)

    # Avoid duplicating the static warm table before any install has changed it.
    if version <= 0 and not base_remote_now_local and not base_local_now_remote:
        return

    append_lserve_pk_lru_metric({
        "event": "lserve_pk_lru_residency_snapshot",
        "request_id": request_id,
        "layer": layer_name,
        "group_idx": int(group_idx),
        "access_step": int(access_step),
        "prompt_len": int(prompt_len),
        "prompt_logical_pages": prompt_logical_pages,
        "version": int(version),
        "resident_pages": lru_resident_pages,
        "resident_page_count": len(lru_resident_pages),
        "resident_blocks": lru_resident_blocks,
        "base_remote_now_local_pages": base_remote_now_local,
        "base_remote_now_local_blocks": {
            page_id: int(lru_row[page_id])
            for page_id in base_remote_now_local
        },
        "base_local_now_remote_pages": base_local_now_remote,
    })


def touch_lserve_decode_lru_pages(
    *,
    request_id: str,
    layer_name: str,
    group_idx: int,
    logical_page_ids: Sequence[int],
    access_step: int,
) -> None:
    """Update LRU access timestamps for pages that are currently resident."""
    key = _decode_lru_key(request_id, layer_name, group_idx)
    with _DECODE_LRU_LOCK:
        state = _DECODE_LRU_RESIDENCY.get(key)
        if state is None:
            return
        step = int(access_step)
        for page_id in logical_page_ids:
            page_id = int(page_id)
            if page_id in state.logical_to_block:
                state.last_access_step[page_id] = step


def plan_lserve_decode_lru_installs(
    *,
    request_id: str,
    layer_name: str,
    group_idx: int,
    miss_page_ids: Sequence[int],
    selected_page_ids: Sequence[int],
    access_step: int,
) -> tuple[list[LServeDecodeLRUInstall], list[int]]:
    """Choose LRU victims for selected miss pages without mutating state."""
    key = _decode_lru_key(request_id, layer_name, group_idx)
    selected = {int(page_id) for page_id in selected_page_ids}
    with _DECODE_LRU_LOCK:
        state = _DECODE_LRU_RESIDENCY.get(key)
        if state is None:
            return [], [int(page_id) for page_id in miss_page_ids]
        logical_to_block = dict(state.logical_to_block)
        last_access_step = dict(state.last_access_step)
        installs: list[LServeDecodeLRUInstall] = []
        fallback_pages: list[int] = []
        for raw_page_id in miss_page_ids:
            page_id = int(raw_page_id)
            if page_id in logical_to_block:
                last_access_step[page_id] = int(access_step)
                continue
            if (
                page_id < 0
                or page_id >= state.prompt_logical_pages
                or page_id in state.protected_pages
            ):
                fallback_pages.append(page_id)
                continue
            victim_candidates = [
                (
                    last_access_step.get(victim_page, 0),
                    victim_page,
                    block_id,
                )
                for victim_page, block_id in logical_to_block.items()
                if (
                    victim_page not in selected
                    and victim_page not in state.protected_pages
                )
            ]
            if not victim_candidates:
                fallback_pages.append(page_id)
                continue
            _, victim_page, target_block_id = min(victim_candidates)
            installs.append(
                LServeDecodeLRUInstall(
                    logical_page_id=page_id,
                    target_block_id=target_block_id,
                    victim_logical_page_id=victim_page,
                )
            )
            logical_to_block.pop(victim_page, None)
            last_access_step.pop(victim_page, None)
            logical_to_block[page_id] = target_block_id
            last_access_step[page_id] = int(access_step)
            selected.add(page_id)
        return installs, fallback_pages


def commit_lserve_decode_lru_installs(
    *,
    request_id: str,
    layer_name: str,
    group_idx: int,
    installs: Sequence[LServeDecodeLRUInstall],
    access_step: int,
) -> None:
    """Commit successful fetch/scatter installs into the residency state."""
    if not installs:
        return
    key = _decode_lru_key(request_id, layer_name, group_idx)
    with _DECODE_LRU_LOCK:
        state = _DECODE_LRU_RESIDENCY.get(key)
        if state is None:
            return
        step = int(access_step)
        for install in installs:
            current_page = state.block_to_logical.get(install.target_block_id)
            if current_page is not None:
                state.logical_to_block.pop(current_page, None)
                state.last_access_step.pop(current_page, None)
            state.logical_to_block.pop(install.victim_logical_page_id, None)
            state.last_access_step.pop(install.victim_logical_page_id, None)
            state.logical_to_block[install.logical_page_id] = install.target_block_id
            state.block_to_logical[install.target_block_id] = install.logical_page_id
            state.last_access_step[install.logical_page_id] = step
        state.version += 1


def clear_lserve_decode_lru_residency(request_id: str | None = None) -> None:
    """Clear decode-side LRU state for one request or all requests."""
    with _DECODE_LRU_LOCK:
        if request_id is None:
            _DECODE_LRU_RESIDENCY.clear()
            return
        request_id = str(request_id)
        stale_keys = [
            key for key in _DECODE_LRU_RESIDENCY if key[0] == request_id
        ]
        for key in stale_keys:
            _DECODE_LRU_RESIDENCY.pop(key, None)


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
