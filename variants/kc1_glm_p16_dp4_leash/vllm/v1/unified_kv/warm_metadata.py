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
    ) -> UnifiedKVWarmPageCandidateWire:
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
    releases: tuple[UnifiedKVWarmRelease, ...] = ()
    worker_ranks: tuple[int, ...] = (0,)
    expected_workers: int = 1
    # Parallel to ``releases``: the worker ranks that reported each release.
    # The ``worker_ranks`` union cannot answer this — a rank whose metadata
    # carried only candidates still joins the union, so counting it would
    # record a release that rank never validated.
    release_ranks: tuple[tuple[int, ...], ...] = ()
    # Producer APC: ``(group_id, block_id)`` slots whose bytes a completed
    # conservation writeback replaced on this worker's engine; the scheduler
    # evicts their stale prefix-cache keys. Union semantics across ranks (any
    # rank's report poisons the shared logical slot); aggregation concatenates,
    # so slots repeat across ranks and their order is unspecified.
    swapped_blocks: tuple[tuple[int, int], ...] = ()
    # A ring overflow means some swapped ids were lost; the scheduler must
    # then conservatively clear the producer-side prefix cache instead of
    # evicting individual blocks.
    swapped_ring_overflowed: bool = False
    # Each event carries its reporting rank; concatenation cannot manufacture
    # completion for a rank that only reported another archive's event.
    archive_events: tuple[dict, ...] = ()
    # Producer C4A permutations applied this step, one
    # ``(request_id, epoch, rank, digest)`` per request and rank.
    c4a_permutations: tuple[tuple[str, int, int, int], ...] = ()

    @classmethod
    def from_candidates(
        cls,
        candidates: dict[str, dict[str, UnifiedKVWarmPageCandidate]],
        *,
        releases: tuple[UnifiedKVWarmRelease, ...] = (),
        worker_ranks: tuple[int, ...] = (0,),
        expected_workers: int = 1,
        swapped_blocks: tuple[tuple[int, int], ...] = (),
        swapped_ring_overflowed: bool = False,
        archive_events: tuple[dict, ...] = (),
        c4a_permutations: tuple[tuple[str, int, int, int], ...] = (),
    ) -> UnifiedKVWarmPageWorkerMetadata:
        return cls(
            candidates={
                request_id: {
                    layer_name: UnifiedKVWarmPageCandidateWire.from_candidate(candidate)
                    for layer_name, candidate in request_candidates.items()
                }
                for request_id, request_candidates in candidates.items()
            },
            releases=releases,
            worker_ranks=worker_ranks,
            expected_workers=expected_workers,
            release_ranks=tuple(tuple(worker_ranks) for _ in releases),
            swapped_blocks=swapped_blocks,
            swapped_ring_overflowed=swapped_ring_overflowed,
            archive_events=archive_events,
            c4a_permutations=c4a_permutations,
        )

    def release_rank_sets(self) -> dict[tuple, frozenset[int]]:
        """Map each release identity to the ranks that reported it."""
        if not self.release_ranks:
            return {
                release.identity: frozenset(self.worker_ranks)
                for release in self.releases
            }
        return {
            release.identity: frozenset(ranks)
            for release, ranks in zip(
                self.releases, self.release_ranks, strict=True
            )
        }

    def aggregate(
        self, other: KVConnectorWorkerMetadata
    ) -> UnifiedKVWarmPageWorkerMetadata:
        if not isinstance(other, UnifiedKVWarmPageWorkerMetadata):
            raise TypeError(
                f"Cannot aggregate Unified KV metadata with {type(other).__name__}."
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
        release_map: dict[tuple, UnifiedKVWarmRelease] = {}
        rank_map: dict[tuple, set[int]] = {}
        for source in (self, other):
            source_ranks = source.release_rank_sets()
            for release in source.releases:
                existing = release_map.get(release.identity)
                if existing is not None:
                    if (
                        existing.request_id != release.request_id
                        or existing.prefill_request_id != release.prefill_request_id
                        or existing.request_generation != release.request_generation
                        or existing.handoff_epoch != release.handoff_epoch
                        or existing.consumer_engine_id != release.consumer_engine_id
                        or existing.expected_tp_size != release.expected_tp_size
                        or existing.expected_world_size != release.expected_world_size
                        or existing.pages_by_group != release.pages_by_group
                        or existing.decode_owned_pages_by_group
                        != release.decode_owned_pages_by_group
                    ):
                        raise ValueError(
                            "Conflicting Unified KV warm release for "
                            f"{release.identity!r}."
                        )
                else:
                    release_map[release.identity] = release
                rank_map.setdefault(release.identity, set()).update(
                    source_ranks.get(release.identity, source.worker_ranks)
                )
        ordered = sorted(release_map.values(), key=lambda item: item.identity)
        return UnifiedKVWarmPageWorkerMetadata(
            merged,
            releases=tuple(ordered),
            worker_ranks=tuple(
                sorted(set(self.worker_ranks) | set(other.worker_ranks))
            ),
            expected_workers=max(self.expected_workers, other.expected_workers),
            release_ranks=tuple(
                tuple(sorted(rank_map[release.identity])) for release in ordered
            ),
            swapped_blocks=self.swapped_blocks + other.swapped_blocks,
            swapped_ring_overflowed=(
                self.swapped_ring_overflowed or other.swapped_ring_overflowed
            ),
            archive_events=self.archive_events + other.archive_events,
            c4a_permutations=tuple(
                sorted(set(self.c4a_permutations) | set(other.c4a_permutations))
            ),
        )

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


@dataclass(frozen=True)
class UnifiedKVWarmRelease:
    """One validated initial-handoff completion reported by a worker."""

    request_id: str
    prefill_request_id: int
    request_generation: int
    handoff_epoch: int
    consumer_engine_id: str
    consumer_tp_rank: int
    expected_tp_size: int
    pages_by_group: dict[int, tuple[int, ...]]
    decode_owned_pages_by_group: dict[int, tuple[int, ...]] | None = None
    # Producer workers that must all report the release: every (pp, tp)
    # worker, since one block id spans every pipeline stage. 0 = TP size.
    expected_world_size: int = 0

    def __post_init__(self) -> None:
        if self.expected_world_size == 0:
            object.__setattr__(self, "expected_world_size", self.expected_tp_size)
        if self.expected_world_size < self.expected_tp_size:
            raise ValueError("expected_world_size must cover every TP rank")
        if not self.request_id:
            raise ValueError("request_id must be non-empty")
        if self.prefill_request_id <= 0:
            raise ValueError("prefill_request_id must be positive")
        if self.request_generation < 0 or self.handoff_epoch < 0:
            raise ValueError("generation and epoch must be non-negative")
        if not self.consumer_engine_id:
            raise ValueError("consumer_engine_id must be non-empty")
        if self.consumer_tp_rank < -1 or self.expected_tp_size <= 0:
            raise ValueError("invalid consumer TP identity")
        for group_id, page_ids in self.pages_by_group.items():
            if group_id < 0:
                raise ValueError("group ids must be non-negative")
            if tuple(sorted(set(page_ids))) != tuple(page_ids):
                raise ValueError("warm page ids must be sorted and unique")
            if any(page_id < 0 for page_id in page_ids):
                raise ValueError("warm page ids must be non-negative")
        owned = self.decode_owned_pages_by_group
        if owned is None:
            object.__setattr__(
                self, "decode_owned_pages_by_group", self.pages_by_group
            )
            owned = self.pages_by_group
        for group_id, page_ids in owned.items():
            if group_id not in self.pages_by_group:
                raise ValueError("decode-owned group must also be released")
            if tuple(sorted(set(page_ids))) != tuple(page_ids):
                raise ValueError("decode-owned page ids must be sorted and unique")
            if not set(page_ids) <= set(self.pages_by_group[group_id]):
                raise ValueError("decode-owned pages must be a subset of released pages")

    @classmethod
    def from_validated(
        cls,
        *,
        request_id: str,
        prefill_request_id: int,
        request_generation: int,
        handoff_epoch: int,
        consumer_engine_id: str,
        consumer_tp_rank: int,
        expected_tp_size: int,
        pages_by_group: dict[int, tuple[int, ...]],
        decode_owned_pages_by_group: dict[int, tuple[int, ...]] | None = None,
        expected_world_size: int = 0,
    ) -> "UnifiedKVWarmRelease":
        """Construct a release whose page tuples were already normalized and validated."""
        if expected_world_size == 0:
            expected_world_size = expected_tp_size
        if expected_world_size < expected_tp_size:
            raise ValueError("expected_world_size must cover every TP rank")
        if not request_id:
            raise ValueError("request_id must be non-empty")
        if prefill_request_id <= 0:
            raise ValueError("prefill_request_id must be positive")
        if request_generation < 0 or handoff_epoch < 0:
            raise ValueError("generation and epoch must be non-negative")
        if not consumer_engine_id:
            raise ValueError("consumer_engine_id must be non-empty")
        if consumer_tp_rank < -1 or expected_tp_size <= 0:
            raise ValueError("invalid consumer TP identity")
        owned = (
            pages_by_group
            if decode_owned_pages_by_group is None
            else decode_owned_pages_by_group
        )
        obj = object.__new__(cls)
        object.__setattr__(obj, "request_id", request_id)
        object.__setattr__(obj, "prefill_request_id", prefill_request_id)
        object.__setattr__(obj, "request_generation", request_generation)
        object.__setattr__(obj, "handoff_epoch", handoff_epoch)
        object.__setattr__(obj, "consumer_engine_id", consumer_engine_id)
        object.__setattr__(obj, "consumer_tp_rank", consumer_tp_rank)
        object.__setattr__(obj, "expected_tp_size", expected_tp_size)
        object.__setattr__(obj, "pages_by_group", pages_by_group)
        object.__setattr__(obj, "decode_owned_pages_by_group", owned)
        object.__setattr__(obj, "expected_world_size", expected_world_size)
        return obj

    @property
    def identity(self) -> tuple[str, int, int, int]:
        return (
            self.request_id,
            self.prefill_request_id,
            self.request_generation,
            self.handoff_epoch,
        )


@dataclass(frozen=True)
class UnifiedKVWarmReleaseWorkerMetadata(KVConnectorWorkerMetadata):
    """TP-aggregated acknowledgements that warm pages are decode-owned."""

    releases: tuple[UnifiedKVWarmRelease, ...]
    worker_ranks: tuple[int, ...] = (0,)
    expected_workers: int = 1

    def __post_init__(self) -> None:
        if self.expected_workers <= 0:
            raise ValueError("expected_workers must be positive")
        if len(set(self.worker_ranks)) != len(self.worker_ranks):
            raise ValueError("worker_ranks must be unique")
        if any(rank < 0 for rank in self.worker_ranks):
            raise ValueError("worker_ranks must be non-negative")

    def aggregate(
        self, other: KVConnectorWorkerMetadata
    ) -> UnifiedKVWarmReleaseWorkerMetadata:
        if not isinstance(other, UnifiedKVWarmReleaseWorkerMetadata):
            raise TypeError(
                "Cannot aggregate Unified KV warm release metadata with "
                f"{type(other).__name__}."
            )
        merged: dict[tuple[str, int, int, int], UnifiedKVWarmRelease] = {
            release.identity: release for release in self.releases
        }
        for release in other.releases:
            existing = merged.get(release.identity)
            if existing is not None and existing != release:
                raise ValueError(
                    f"Conflicting Unified KV warm release for {release.identity!r}."
                )
            merged[release.identity] = release
        return UnifiedKVWarmReleaseWorkerMetadata(
            releases=tuple(sorted(merged.values(), key=lambda item: item.identity)),
            worker_ranks=tuple(
                sorted(set(self.worker_ranks) | set(other.worker_ranks))
            ),
            expected_workers=max(self.expected_workers, other.expected_workers),
        )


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
