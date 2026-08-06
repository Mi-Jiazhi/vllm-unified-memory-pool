# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""In-memory per-layer prefill metadata for Unified KV warm-page selection."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorWorkerMetadata,
)


@dataclass(frozen=True)
class UnifiedKVPrefillChunkMetadata:
    """Request-level prefill ranges aligned with attention metadata rows."""

    request_ids: tuple[str | None, ...]
    prompt_lens: tuple[int, ...]
    computed_starts: tuple[int, ...]
    computed_ends: tuple[int, ...]
    is_final_prefill_chunk: tuple[bool, ...]
    final_prompt_token_rows: tuple[int, ...]

    def slice(
        self,
        request_slice: slice,
        token_slice: slice,
    ) -> UnifiedKVPrefillChunkMetadata:
        """Slice request metadata and rebase final-token rows."""
        token_start = token_slice.start
        token_stop = token_slice.stop
        original_final_rows = self.final_prompt_token_rows[request_slice]
        final_rows = tuple(
            row - token_start if token_start <= row < token_stop else -1
            for row in original_final_rows
        )
        is_final = tuple(
            was_final and row >= 0
            for was_final, row in zip(
                self.is_final_prefill_chunk[request_slice],
                final_rows,
            )
        )
        return UnifiedKVPrefillChunkMetadata(
            request_ids=self.request_ids[request_slice],
            prompt_lens=self.prompt_lens[request_slice],
            computed_starts=self.computed_starts[request_slice],
            computed_ends=self.computed_ends[request_slice],
            is_final_prefill_chunk=is_final,
            final_prompt_token_rows=final_rows,
        )


@dataclass(frozen=True)
class UnifiedKVWarmPageCandidate:
    """Final-prompt-token top-k indices captured for one request and layer."""

    request_id: str
    layer_name: str
    compressed_topk_indices: torch.Tensor
    storage_page_size: int
    prompt_logical_pages: int


@dataclass(frozen=True)
class UnifiedKVWarmPageCandidateWire:
    """CPU-only representation sent from a worker to the scheduler."""

    request_id: str
    layer_name: str
    compressed_topk_indices: list[int]
    storage_page_size: int
    prompt_logical_pages: int

    @classmethod
    def from_candidate(
        cls, candidate: UnifiedKVWarmPageCandidate
    ) -> "UnifiedKVWarmPageCandidateWire":
        return cls(
            request_id=candidate.request_id,
            layer_name=candidate.layer_name,
            compressed_topk_indices=(
                candidate.compressed_topk_indices.detach().cpu().tolist()
            ),
            storage_page_size=candidate.storage_page_size,
            prompt_logical_pages=candidate.prompt_logical_pages,
        )

    def to_candidate(self) -> UnifiedKVWarmPageCandidate:
        return UnifiedKVWarmPageCandidate(
            request_id=self.request_id,
            layer_name=self.layer_name,
            compressed_topk_indices=torch.tensor(
                self.compressed_topk_indices, dtype=torch.int64
            ),
            storage_page_size=self.storage_page_size,
            prompt_logical_pages=self.prompt_logical_pages,
        )


@dataclass(frozen=True)
class UnifiedKVWarmPageWorkerMetadata(KVConnectorWorkerMetadata):
    """Worker metadata carrying final-prefill candidates across TP workers."""

    candidates: dict[str, dict[str, UnifiedKVWarmPageCandidateWire]]

    @classmethod
    def from_candidates(
        cls,
        candidates: dict[str, dict[str, UnifiedKVWarmPageCandidate]],
    ) -> "UnifiedKVWarmPageWorkerMetadata":
        return cls(
            candidates={
                request_id: {
                    layer_name: UnifiedKVWarmPageCandidateWire.from_candidate(
                        candidate
                    )
                    for layer_name, candidate in request_candidates.items()
                }
                for request_id, request_candidates in candidates.items()
            }
        )

    def aggregate(
        self, other: KVConnectorWorkerMetadata
    ) -> "UnifiedKVWarmPageWorkerMetadata":
        if not isinstance(other, UnifiedKVWarmPageWorkerMetadata):
            raise TypeError(
                "Cannot aggregate Unified KV metadata with "
                f"{type(other).__name__}."
            )
        merged = {
            request_id: dict(request_candidates)
            for request_id, request_candidates in self.candidates.items()
        }
        for request_id, request_candidates in other.candidates.items():
            target = merged.setdefault(request_id, {})
            for layer_name, candidate in request_candidates.items():
                existing = target.get(layer_name)
                if existing is None:
                    target[layer_name] = candidate
                    continue
                if (
                    existing.request_id != candidate.request_id
                    or existing.layer_name != candidate.layer_name
                    or existing.storage_page_size != candidate.storage_page_size
                    or existing.prompt_logical_pages != candidate.prompt_logical_pages
                ):
                    raise ValueError(
                        "Conflicting Unified KV warm candidate geometry for "
                        f"{request_id!r}/{layer_name!r}."
                    )
                target[layer_name] = UnifiedKVWarmPageCandidateWire(
                    request_id=existing.request_id,
                    layer_name=existing.layer_name,
                    compressed_topk_indices=(
                        existing.compressed_topk_indices
                        + candidate.compressed_topk_indices
                    ),
                    storage_page_size=existing.storage_page_size,
                    prompt_logical_pages=existing.prompt_logical_pages,
                )
        return UnifiedKVWarmPageWorkerMetadata(merged)

    def to_candidates(
        self,
    ) -> dict[str, dict[str, UnifiedKVWarmPageCandidate]]:
        return {
            request_id: {
                layer_name: candidate.to_candidate()
                for layer_name, candidate in request_candidates.items()
            }
            for request_id, request_candidates in self.candidates.items()
        }


def build_prefill_chunk_metadata(
    *,
    request_ids: tuple[str | None, ...],
    prompt_lens: tuple[int, ...],
    computed_starts: tuple[int, ...],
    query_start_locs: tuple[int, ...],
    num_decodes: int,
    num_prefills: int,
) -> UnifiedKVPrefillChunkMetadata:
    """Build explicit final-prefill markers without inspecting trace records."""
    num_reqs = len(request_ids)
    if not (
        len(prompt_lens) == num_reqs
        and len(computed_starts) == num_reqs
        and len(query_start_locs) == num_reqs + 1
    ):
        raise ValueError("Prefill capture metadata has inconsistent lengths.")

    computed_ends: list[int] = []
    is_final: list[bool] = []
    final_rows: list[int] = []
    prefill_end = num_decodes + num_prefills
    for req_idx in range(num_reqs):
        query_start = query_start_locs[req_idx]
        query_end = query_start_locs[req_idx + 1]
        computed_start = computed_starts[req_idx]
        computed_end = computed_start + query_end - query_start
        prompt_len = prompt_lens[req_idx]
        final = (
            num_decodes <= req_idx < prefill_end
            and computed_start < prompt_len <= computed_end
        )
        final_row = query_start + prompt_len - computed_start - 1 if final else -1
        computed_ends.append(computed_end)
        is_final.append(final)
        final_rows.append(final_row)

    return UnifiedKVPrefillChunkMetadata(
        request_ids=request_ids,
        prompt_lens=prompt_lens,
        computed_starts=computed_starts,
        computed_ends=tuple(computed_ends),
        is_final_prefill_chunk=tuple(is_final),
        final_prompt_token_rows=tuple(final_rows),
    )


class UnifiedKVWarmPageCollector:
    """Collect final-prompt top-k tensors without synchronous device copies."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._candidates: dict[tuple[str, str], UnifiedKVWarmPageCandidate] = {}
        self._observed_ranges: dict[tuple[str, str], tuple[int, int]] = {}

    def observe(
        self,
        *,
        layer_name: str,
        chunk_metadata: UnifiedKVPrefillChunkMetadata,
        topk_indices: torch.Tensor,
        storage_page_size: int,
    ) -> None:
        """Record chunk progress and commit only final-prompt-token rows."""
        if storage_page_size <= 0:
            raise ValueError("storage_page_size must be positive.")
        with self._lock:
            for req_idx, request_id in enumerate(chunk_metadata.request_ids):
                if request_id is None:
                    continue
                key = (request_id, layer_name)
                self._observed_ranges[key] = (
                    chunk_metadata.computed_starts[req_idx],
                    chunk_metadata.computed_ends[req_idx],
                )
                if not chunk_metadata.is_final_prefill_chunk[req_idx]:
                    continue
                row = chunk_metadata.final_prompt_token_rows[req_idx]
                if row < 0 or row >= topk_indices.shape[0]:
                    raise ValueError(
                        f"Invalid final prompt row {row} for "
                        f"{request_id!r}/{layer_name!r}."
                    )
                if key in self._candidates:
                    continue
                prompt_len = chunk_metadata.prompt_lens[req_idx]
                prompt_compressed_tokens = (prompt_len + 4 - 1) // 4
                prompt_logical_pages = (
                    prompt_compressed_tokens + storage_page_size - 1
                ) // storage_page_size
                self._candidates[key] = UnifiedKVWarmPageCandidate(
                    request_id=request_id,
                    layer_name=layer_name,
                    compressed_topk_indices=topk_indices[row].detach().clone(),
                    storage_page_size=storage_page_size,
                    prompt_logical_pages=prompt_logical_pages,
                )

    def get(
        self,
        request_id: str,
        layer_name: str,
    ) -> UnifiedKVWarmPageCandidate | None:
        with self._lock:
            return self._candidates.get((request_id, layer_name))

    def get_request(
        self,
        request_id: str,
    ) -> dict[str, UnifiedKVWarmPageCandidate]:
        with self._lock:
            return {
                layer_name: candidate
                for (candidate_request_id, layer_name), candidate in (
                    self._candidates.items()
                )
                if candidate_request_id == request_id
            }

    def take_request(
        self,
        request_id: str,
    ) -> dict[str, UnifiedKVWarmPageCandidate]:
        with self._lock:
            result: dict[str, UnifiedKVWarmPageCandidate] = {}
            for key in list(self._candidates):
                candidate_request_id, layer_name = key
                if candidate_request_id == request_id:
                    result[layer_name] = self._candidates.pop(key)
                    self._observed_ranges.pop(key, None)
            return result

    def take_all(self) -> dict[str, dict[str, UnifiedKVWarmPageCandidate]]:
        """Atomically remove and return all candidates grouped by request."""
        with self._lock:
            result: dict[str, dict[str, UnifiedKVWarmPageCandidate]] = {}
            for (request_id, layer_name), candidate in self._candidates.items():
                result.setdefault(request_id, {})[layer_name] = candidate
            self._candidates.clear()
            self._observed_ranges.clear()
            return result

    def clear(self) -> None:
        with self._lock:
            self._candidates.clear()
            self._observed_ranges.clear()


_WARM_PAGE_COLLECTOR = UnifiedKVWarmPageCollector()


def get_unified_kv_warm_page_collector() -> UnifiedKVWarmPageCollector:
    """Return the worker-process collector."""
    return _WARM_PAGE_COLLECTOR
