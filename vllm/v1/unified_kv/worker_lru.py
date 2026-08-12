# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Worker-local LRU state for Unified KV page replacement.

The scheduler owns allocation, but a worker owns the page-access signal.  This
module keeps the replacement decision on the worker side and exposes a small
CPU metadata protocol that the attention implementation can use after remote
attention has consumed staging bytes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from threading import RLock

REMOTE_PAGE_BLOCK_ID = -1


@dataclass(frozen=True, slots=True)
class WorkerLRUKey:
    """Identity of one request/layer residency namespace."""

    request_id: str
    request_generation: int
    layer_name: str
    group_idx: int


@dataclass(frozen=True, slots=True)
class WorkerLRURemap:
    """One worker-side replacement of a logical page."""

    request_id: str
    request_generation: int
    layer_name: str
    group_idx: int
    victim_logical_page_id: int
    logical_page_id: int
    target_block_id: int


@dataclass
class WorkerLRUState:
    """Mutable resident-page state for one request/layer namespace."""

    key: WorkerLRUKey
    logical_to_block: dict[int, int] = field(default_factory=dict)
    last_access_step: dict[int, int] = field(default_factory=dict)
    frequency: dict[int, int] = field(default_factory=dict)
    protected_pages: set[int] = field(default_factory=set)
    prompt_logical_pages: int = 0
    logical_page_count: int = 0
    version: int = 0

    def resident_pages(self) -> frozenset[int]:
        """Return logical pages currently backed by a local block."""
        return frozenset(self.logical_to_block)


class WorkerKVLRU:
    """Thread-safe worker-local per-layer LRU state."""

    def __init__(
        self,
        *,
        protected_sink_pages: int = 10,
    ) -> None:
        if protected_sink_pages < 0:
            raise ValueError("protected_sink_pages must be non-negative")
        self._protected_sink_pages = protected_sink_pages
        self._states: dict[WorkerLRUKey, WorkerLRUState] = {}
        self._lock = RLock()

    def _key(
        self,
        request_id: str,
        request_generation: int,
        layer_name: str,
        group_idx: int,
    ) -> WorkerLRUKey:
        return WorkerLRUKey(
            request_id=str(request_id),
            request_generation=int(request_generation),
            layer_name=str(layer_name),
            group_idx=int(group_idx),
        )

    def _protected_pages(self, prompt_pages: int) -> set[int]:
        protected = set(range(min(self._protected_sink_pages, prompt_pages)))
        if prompt_pages > 0:
            protected.add(prompt_pages - 1)
        return protected

    def sync_row(
        self,
        *,
        request_id: str,
        request_generation: int,
        layer_name: str,
        group_idx: int,
        block_row: Sequence[int],
        prompt_len: int,
        tokens_per_page: int,
        access_step: int,
    ) -> WorkerLRUState:
        """Synchronize resident mappings from the worker's Python row mirror."""
        if tokens_per_page <= 0:
            raise ValueError("tokens_per_page must be positive")
        key = self._key(request_id, request_generation, layer_name, group_idx)
        row = [int(block_id) for block_id in block_row]
        prompt_pages = min(
            len(row),
            (max(0, int(prompt_len)) + tokens_per_page - 1) // tokens_per_page,
        )
        with self._lock:
            state = self._states.get(key)
            if state is None:
                state = WorkerLRUState(key=key)
                self._states[key] = state

            state.prompt_logical_pages = prompt_pages
            state.logical_page_count = len(row)
            state.protected_pages = self._protected_pages(prompt_pages)

            current = {
                page_id: block_id
                for page_id, block_id in enumerate(row)
                if block_id >= 0
            }
            for page_id in tuple(state.logical_to_block):
                if page_id not in current:
                    state.logical_to_block.pop(page_id, None)
                    state.last_access_step.pop(page_id, None)
                    state.frequency.pop(page_id, None)
            for page_id, block_id in current.items():
                previous = state.logical_to_block.get(page_id)
                state.logical_to_block[page_id] = block_id
                if previous != block_id:
                    state.last_access_step.setdefault(page_id, int(access_step))
                    state.frequency.setdefault(page_id, 0)
            return state

    def touch(
        self,
        *,
        request_id: str,
        request_generation: int,
        layer_name: str,
        group_idx: int,
        logical_page_ids: Sequence[int],
        access_step: int,
    ) -> None:
        """Update recency and frequency for pages that are resident."""
        key = self._key(request_id, request_generation, layer_name, group_idx)
        with self._lock:
            state = self._states.get(key)
            if state is None:
                return
            step = int(access_step)
            for raw_page_id in logical_page_ids:
                page_id = int(raw_page_id)
                if page_id not in state.logical_to_block:
                    continue
                state.last_access_step[page_id] = step
                state.frequency[page_id] = state.frequency.get(page_id, 0) + 1

    def plan(
        self,
        *,
        request_id: str,
        request_generation: int,
        layer_name: str,
        group_idx: int,
        miss_page_ids: Sequence[int],
        selected_page_ids: Sequence[int],
        access_step: int,
        pinned_page_ids: Sequence[int] = (),
    ) -> tuple[list[WorkerLRURemap], list[int]]:
        """Choose victims without mutating the committed state.

        Returns:
            A list of replacements and pages that must remain transient.
        """
        key = self._key(request_id, request_generation, layer_name, group_idx)
        selected = {int(page_id) for page_id in selected_page_ids}
        pinned = {int(page_id) for page_id in pinned_page_ids}
        with self._lock:
            state = self._states.get(key)
            if state is None:
                return [], [int(page_id) for page_id in miss_page_ids]

            logical_to_block = dict(state.logical_to_block)
            last_access = dict(state.last_access_step)
            frequency = dict(state.frequency)
            protected = set(state.protected_pages)
            remaps: list[WorkerLRURemap] = []
            fallback: list[int] = []
            used_victims: set[int] = set()
            for raw_page_id in miss_page_ids:
                page_id = int(raw_page_id)
                if page_id in logical_to_block:
                    last_access[page_id] = int(access_step)
                    frequency[page_id] = frequency.get(page_id, 0) + 1
                    continue
                if (
                    page_id < 0
                    or page_id >= state.prompt_logical_pages
                    or page_id in protected
                ):
                    fallback.append(page_id)
                    continue
                candidates = [
                    victim_page
                    for victim_page in logical_to_block
                    if victim_page not in selected
                    and victim_page not in protected
                    and victim_page not in pinned
                    and victim_page not in used_victims
                ]
                if not candidates:
                    fallback.append(page_id)
                    continue
                victim_page = min(
                    candidates,
                    key=lambda candidate: (
                        last_access.get(candidate, 0),
                        frequency.get(candidate, 0),
                        candidate,
                        logical_to_block[candidate],
                    ),
                )
                target_block_id = logical_to_block[victim_page]
                remaps.append(
                    WorkerLRURemap(
                        request_id=key.request_id,
                        request_generation=key.request_generation,
                        layer_name=key.layer_name,
                        group_idx=key.group_idx,
                        victim_logical_page_id=victim_page,
                        logical_page_id=page_id,
                        target_block_id=target_block_id,
                    )
                )
                used_victims.add(victim_page)
                logical_to_block.pop(victim_page)
                logical_to_block[page_id] = target_block_id
                selected.add(page_id)
                last_access.pop(victim_page, None)
                frequency.pop(victim_page, None)
                last_access[page_id] = int(access_step)
                frequency[page_id] = 1
            return remaps, fallback

    def commit(self, remaps: Sequence[WorkerLRURemap], *, access_step: int) -> None:
        """Commit successful copies and advance the namespace version."""
        with self._lock:
            for remap in remaps:
                key = self._key(
                    remap.request_id,
                    remap.request_generation,
                    remap.layer_name,
                    remap.group_idx,
                )
                state = self._states.get(key)
                if state is None:
                    continue
                state.logical_to_block.pop(remap.victim_logical_page_id, None)
                state.last_access_step.pop(remap.victim_logical_page_id, None)
                state.frequency.pop(remap.victim_logical_page_id, None)
                state.logical_to_block[remap.logical_page_id] = remap.target_block_id
                state.last_access_step[remap.logical_page_id] = int(access_step)
                state.frequency[remap.logical_page_id] = (
                    state.frequency.get(remap.logical_page_id, 0) + 1
                )
                state.version += 1

    def clear_request(
        self,
        request_id: str,
        request_generation: int | None = None,
    ) -> None:
        """Drop all state for a finished or superseded request."""
        request_id = str(request_id)
        with self._lock:
            stale = [
                key
                for key in self._states
                if key.request_id == request_id
                and (
                    request_generation is None
                    or key.request_generation == int(request_generation)
                )
            ]
            for key in stale:
                self._states.pop(key, None)

    def clear(self) -> None:
        """Drop all worker-local residency state."""
        with self._lock:
            self._states.clear()

    def state(
        self,
        *,
        request_id: str,
        request_generation: int,
        layer_name: str,
        group_idx: int,
    ) -> WorkerLRUState | None:
        """Return a namespace state for diagnostics or an integration adapter."""
        key = self._key(request_id, request_generation, layer_name, group_idx)
        with self._lock:
            return self._states.get(key)


class WorkerKVLRUContext:
    """Attention-facing adapter for worker LRU and block-table patching."""

    def __init__(
        self,
        lru: WorkerKVLRU,
        *,
        group_idx: int,
        block_row: Callable[[str, int, int], Sequence[int]],
        patch_entries: Callable[[WorkerLRURemap], None],
    ) -> None:
        self.lru = lru
        self.group_idx = int(group_idx)
        self._block_row = block_row
        self._patch_entries = patch_entries

    def sync_and_touch(
        self,
        *,
        request_id: str,
        request_generation: int,
        layer_name: str,
        prompt_len: int,
        tokens_per_page: int,
        selected_page_ids: Sequence[int],
        access_step: int,
    ) -> None:
        self.lru.sync_row(
            request_id=request_id,
            request_generation=request_generation,
            layer_name=layer_name,
            group_idx=self.group_idx,
            block_row=self._block_row(
                request_id,
                int(request_generation),
                self.group_idx,
            ),
            prompt_len=prompt_len,
            tokens_per_page=tokens_per_page,
            access_step=access_step,
        )
        self.lru.touch(
            request_id=request_id,
            request_generation=request_generation,
            layer_name=layer_name,
            group_idx=self.group_idx,
            logical_page_ids=selected_page_ids,
            access_step=access_step,
        )

    def apply_patches(self, remaps: Sequence[WorkerLRURemap]) -> None:
        """Apply the persistent Python/GPU block-table patches."""
        for remap in remaps:
            self._patch_entries(remap)

    def row(self, request_id: str, request_generation: int) -> Sequence[int]:
        """Return the current block row for the bound namespace."""
        return self._block_row(
            request_id,
            int(request_generation),
            self.group_idx,
        )
