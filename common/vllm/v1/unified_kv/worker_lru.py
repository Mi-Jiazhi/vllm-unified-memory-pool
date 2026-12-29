# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Worker-local LRU state for Unified KV page replacement.

The scheduler owns allocation, but a worker owns the page-access signal.  This
module keeps the replacement decision on the worker side and exposes a small
CPU metadata protocol that the attention implementation can use after remote
attention has consumed staging bytes.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock

REMOTE_PAGE_BLOCK_ID = -1
# Lazy heat decay reads decay**age from a table built by repeated
# multiplication, so the C++ planner reproduces every score bit for bit; ages
# past the table decay to zero.
HOT_DECAY_TABLE_SIZE = 256
_EVICTION_POLICIES = ("lru", "hot")
_HOT_THRESHOLD_MODES = ("none", "relative", "absolute")


def _load_cpp_worker_lru():
    """Load the host C++ worker-LRU extension, or None when unavailable.

    Set ``UNIFIED_KV_PLACEMENT_CPP=0`` to force the Python reference.
    """
    if os.environ.get("UNIFIED_KV_PLACEMENT_CPP", "1") == "0":
        return None
    for name in ("vllm._unified_kv_lru", "unified_kv_lru"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    # In-place build inside the source tree (csrc/unified_kv_lru).
    repo_root = Path(__file__).resolve().parents[3]
    for so_path in sorted(
        (repo_root / "csrc" / "unified_kv_lru").glob("unified_kv_lru*.so")
    ):
        try:
            spec = importlib.util.spec_from_file_location("unified_kv_lru", so_path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
        except (ImportError, OSError):
            continue
    return None


_CPP_WORKER_LRU = _load_cpp_worker_lru()


def cpp_worker_lru_module():
    """The loaded C++ worker-LRU module, or None (tests/diagnostics)."""
    return _CPP_WORKER_LRU


def make_worker_kv_lru(*, protected_sink_pages: int = 10, **policy):
    """Create the worker-local LRU, preferring the C++ implementation.

    Both implementations expose the same duck-typed surface (sync_row /
    touch / plan / commit / clear_request / clear), so callers never branch.
    ``policy`` takes the replacement-policy keywords of
    :meth:`UnifiedKVConfig.worker_lru_kwargs`.
    """
    if _CPP_WORKER_LRU is not None:
        return _CPP_WORKER_LRU.WorkerLru(
            protected_sink_pages=protected_sink_pages, **policy
        )
    return WorkerKVLRU(protected_sink_pages=protected_sink_pages, **policy)


@dataclass(frozen=True, slots=True)
class HotPolicy:
    """Parameters of the heat-score replacement policy."""

    decay: float = 0.7
    max_swaps: int = 4
    threshold_mode: str = "relative"
    threshold: float = 1.5
    evict_selected: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < self.decay < 1.0:
            raise ValueError(f"hot_decay must be in (0, 1), got {self.decay}")
        if self.max_swaps < 0:
            raise ValueError(
                f"hot_max_swaps must be non-negative, got {self.max_swaps}"
            )
        if self.threshold_mode not in _HOT_THRESHOLD_MODES:
            raise ValueError(
                "hot_threshold_mode must be none, relative or absolute, got "
                f"{self.threshold_mode!r}"
            )
        if self.threshold_mode == "relative" and not self.threshold >= 1.0:
            raise ValueError(
                f"relative hot_threshold must be >= 1, got {self.threshold}"
            )
        if self.threshold_mode == "absolute" and not self.threshold > 0.0:
            raise ValueError(
                f"absolute hot_threshold must be positive, got {self.threshold}"
            )

    def decay_table(self) -> list[float]:
        table = [1.0]
        for _ in range(1, HOT_DECAY_TABLE_SIZE):
            table.append(table[-1] * self.decay)
        return table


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
    # The victim is read by the current step, so its block may only be
    # overwritten after that step's attention for the layer.
    victim_selected: bool = False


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
    # Snapshot of the sync_row inputs the resident mapping was derived from.
    # ``row_snapshot`` is owned by this state (never the caller's list) and is
    # maintained incrementally by ``commit`` so an unchanged row can skip the
    # full reconciliation. None forces the next sync_row to rebuild.
    row_snapshot: list[int] | None = None
    synced_prompt_len: int = -1
    synced_tokens_per_page: int = 0
    # Hot policy. ``heat`` holds each prompt page's score as of the clock tick
    # in ``heat_clock``; the live score is heat * decay**(clock - heat_clock).
    # Keyed by logical page, independent of residency. ``clock`` advances once
    # per distinct access step, so a re-planned step is not counted twice.
    heat: dict[int, float] = field(default_factory=dict)
    heat_clock: dict[int, int] = field(default_factory=dict)
    clock: int = 0
    heat_last_step: int | None = None

    def resident_pages(self) -> frozenset[int]:
        """Return logical pages currently backed by a local block."""
        return frozenset(self.logical_to_block)


class WorkerKVLRU:
    """Thread-safe worker-local per-layer LRU state."""

    def __init__(
        self,
        *,
        protected_sink_pages: int = 10,
        eviction_policy: str = "lru",
        hot_decay: float = 0.7,
        hot_max_swaps: int = 4,
        hot_threshold_mode: str = "relative",
        hot_threshold: float = 1.5,
        hot_evict_selected: bool = True,
        token_staging: bool = False,
    ) -> None:
        if protected_sink_pages < 0:
            raise ValueError("protected_sink_pages must be non-negative")
        if token_staging:
            # Only the native planner resolves a whole page's staging slot
            # from the whole-page flags (WorkerLru.admit_plan).
            raise ValueError(
                "token-addressed staging needs the native WorkerLru from the "
                "unified_kv_lru extension"
            )
        if eviction_policy not in _EVICTION_POLICIES:
            raise ValueError(
                f"eviction_policy must be lru or hot, got {eviction_policy!r}"
            )
        self._protected_sink_pages = protected_sink_pages
        self._hot: HotPolicy | None = None
        self._decay_table: list[float] = []
        if eviction_policy == "hot":
            self._hot = HotPolicy(
                decay=float(hot_decay),
                max_swaps=int(hot_max_swaps),
                threshold_mode=str(hot_threshold_mode),
                threshold=float(hot_threshold),
                evict_selected=bool(hot_evict_selected),
            )
            self._decay_table = self._hot.decay_table()
        self._states: dict[WorkerLRUKey, WorkerLRUState] = {}
        self._lock = RLock()

    def wants_token_counts(self) -> bool:
        """Whether ``plan`` consumes per-page selected-token counts."""
        return self._hot is not None

    @property
    def token_staging(self) -> bool:
        return False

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
        prompt_len = int(prompt_len)
        tokens_per_page = int(tokens_per_page)
        prompt_pages = min(
            len(row),
            (max(0, prompt_len) + tokens_per_page - 1) // tokens_per_page,
        )
        with self._lock:
            state = self._states.get(key)
            if state is None:
                state = WorkerLRUState(key=key)
                self._states[key] = state
            elif (
                state.row_snapshot is not None
                and state.row_snapshot == row
                and state.synced_prompt_len == prompt_len
                and state.synced_tokens_per_page == tokens_per_page
            ):
                # The row is a pure input to the resident mapping below; an
                # identical snapshot means the mapping is already up to date.
                return state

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
            state.row_snapshot = row
            state.synced_prompt_len = prompt_len
            state.synced_tokens_per_page = tokens_per_page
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
        selected_token_counts: Sequence[int] | None = None,
    ) -> tuple[list[WorkerLRURemap], list[int]]:
        """Choose victims without installing replacements.

        Under the hot policy ``selected_token_counts`` gives, per entry of
        ``selected_page_ids``, how many top-k tokens landed in that page (1
        each when omitted); the LRU policy ignores it.

        Already-resident miss pages get their recency/frequency refreshed in
        the committed state; non-resident misses are only *planned*, with the
        installation deferred to :meth:`commit`.

        Victim selection sorts the eligible resident pages once and pops from
        the front per miss. The exclusion set (selected/protected/pinned) is
        fixed at entry and freshly installed pages join ``selected`` right
        away, so the candidate pool only shrinks over the call and a single
        O(R log R) sort replaces the former O(M·R) per-miss rescans. The sort
        key is the previous ``min`` key verbatim, so tie-breaking stays
        deterministic and identical.

        Returns:
            A list of replacements and pages that must remain transient.
        """
        key = self._key(request_id, request_generation, layer_name, group_idx)
        selected = {int(page_id) for page_id in selected_page_ids}
        pinned = {int(page_id) for page_id in pinned_page_ids}
        step = int(access_step)
        with self._lock:
            state = self._states.get(key)
            if state is None:
                return [], [int(page_id) for page_id in miss_page_ids]
            if self._hot is not None:
                return self._plan_hot(
                    state,
                    [int(page_id) for page_id in miss_page_ids],
                    [int(page_id) for page_id in selected_page_ids],
                    selected_token_counts,
                    pinned,
                    step,
                )

            logical_to_block = state.logical_to_block
            last_access = state.last_access_step
            frequency = state.frequency
            protected = state.protected_pages

            def _victim_key(candidate: int) -> tuple[int, int, int, int]:
                return (
                    last_access.get(candidate, 0),
                    frequency.get(candidate, 0),
                    candidate,
                    logical_to_block[candidate],
                )

            candidates: list[int] | None = None
            candidate_idx = 0
            candidates_dirty = False
            installed: set[int] = set()
            evicted: set[int] = set()
            remaps: list[WorkerLRURemap] = []
            fallback: list[int] = []
            for raw_page_id in miss_page_ids:
                page_id = int(raw_page_id)
                if page_id in installed:
                    # A duplicate of a miss already planned above.
                    continue
                if page_id in logical_to_block and page_id not in evicted:
                    last_access[page_id] = step
                    frequency[page_id] = frequency.get(page_id, 0) + 1
                    # The refreshed recency feeds later victim picks.
                    candidates_dirty = candidates is not None
                    continue
                if page_id in pinned:
                    # Non-resident page with an uncommitted transaction: it may
                    # be planned neither as an incoming page (a second
                    # descriptor would fail the producer's expected-old check)
                    # nor as a victim. It stays transient until the pending
                    # transaction resolves.
                    fallback.append(page_id)
                    installed.add(page_id)
                    continue
                if (
                    page_id < 0
                    or page_id >= state.prompt_logical_pages
                    or page_id in protected
                ):
                    fallback.append(page_id)
                    continue
                if candidates is None:
                    candidates = sorted(
                        (
                            victim_page
                            for victim_page in logical_to_block
                            if victim_page not in selected
                            and victim_page not in protected
                            and victim_page not in pinned
                            # Decode-growth pages live only on the decode side:
                            # the producer's row table covers prompt pages
                            # only, so evicting one could never be written
                            # back (and its data would be unrecoverable).
                            and victim_page < state.prompt_logical_pages
                        ),
                        key=_victim_key,
                    )
                elif candidates_dirty:
                    # Remaining candidates are still all eligible: exclusions
                    # are static and consumed victims sit below candidate_idx.
                    candidates[candidate_idx:] = sorted(
                        candidates[candidate_idx:], key=_victim_key
                    )
                    candidates_dirty = False
                if candidate_idx >= len(candidates):
                    fallback.append(page_id)
                    continue
                victim_page = candidates[candidate_idx]
                candidate_idx += 1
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
                evicted.add(victim_page)
                installed.add(page_id)
                selected.add(page_id)
            return remaps, fallback

    def _heat(self, state: WorkerLRUState, page_id: int) -> float:
        stored = state.heat.get(page_id)
        if stored is None:
            return 0.0
        age = state.clock - state.heat_clock[page_id]
        if age >= HOT_DECAY_TABLE_SIZE:
            return 0.0
        return stored * self._decay_table[age]

    def _update_heat(
        self,
        state: WorkerLRUState,
        selected: list[int],
        counts: Sequence[int] | None,
        step: int,
    ) -> None:
        if state.heat_last_step == step:
            return
        if counts is not None and len(counts) != len(selected):
            raise ValueError(
                "selected_token_counts must match selected_page_ids length"
            )
        state.heat_last_step = step
        state.clock += 1
        prompt_pages = state.prompt_logical_pages
        for idx, page_id in enumerate(selected):
            count = 1 if counts is None else int(counts[idx])
            if page_id < 0 or page_id >= prompt_pages or count <= 0:
                continue
            state.heat[page_id] = self._heat(state, page_id) + float(count)
            state.heat_clock[page_id] = state.clock

    def _plan_hot(
        self,
        state: WorkerLRUState,
        miss: list[int],
        selected: list[int],
        counts: Sequence[int] | None,
        pinned: set[int],
        step: int,
    ) -> tuple[list[WorkerLRURemap], list[int]]:
        """Swap the hottest staged misses against the coldest resident pages.

        Incoming candidates are this step's non-resident misses (only their
        bytes are staged); victims are resident prompt pages, including pages
        the step reads when ``evict_selected`` is set. Pairing runs down both
        orders and stops at the first pair the rule rejects: incoming scores
        only fall and victim scores only rise, so no later pair can pass.
        """
        hot = self._hot
        assert hot is not None
        self._update_heat(state, selected, counts, step)
        key = state.key
        logical_to_block = state.logical_to_block
        protected = state.protected_pages
        prompt_pages = state.prompt_logical_pages
        selected_set = set(selected)

        incoming: list[int] = []
        seen: set[int] = set()
        for page_id in miss:
            if page_id in seen:
                continue
            seen.add(page_id)
            if (
                page_id in logical_to_block
                or page_id in pinned
                or page_id < 0
                or page_id >= prompt_pages
                or page_id in protected
            ):
                continue
            incoming.append(page_id)
        heat_in = {page_id: self._heat(state, page_id) for page_id in incoming}
        incoming.sort(key=lambda page_id: (-heat_in[page_id], page_id))

        victims = [
            page_id
            for page_id in logical_to_block
            if page_id < prompt_pages
            and page_id not in protected
            and page_id not in pinned
            and (hot.evict_selected or page_id not in selected_set)
        ]
        heat_out = {page_id: self._heat(state, page_id) for page_id in victims}
        victims.sort(
            key=lambda page_id: (
                heat_out[page_id],
                state.heat_clock.get(page_id, 0),
                page_id,
            )
        )

        limit = min(len(incoming), len(victims))
        if hot.max_swaps > 0:
            limit = min(limit, hot.max_swaps)
        remaps: list[WorkerLRURemap] = []
        installed: set[int] = set()
        evicted: set[int] = set()
        for idx in range(limit):
            page_id = incoming[idx]
            victim_page = victims[idx]
            s_in = heat_in[page_id]
            s_out = heat_out[victim_page]
            if not s_in > s_out:
                break
            if hot.threshold_mode == "relative" and s_in < hot.threshold * s_out:
                break
            if hot.threshold_mode == "absolute" and s_in < hot.threshold:
                break
            remaps.append(
                WorkerLRURemap(
                    request_id=key.request_id,
                    request_generation=key.request_generation,
                    layer_name=key.layer_name,
                    group_idx=key.group_idx,
                    victim_logical_page_id=victim_page,
                    logical_page_id=page_id,
                    target_block_id=logical_to_block[victim_page],
                    victim_selected=victim_page in selected_set,
                )
            )
            installed.add(page_id)
            evicted.add(victim_page)

        # Same tail as the LRU plan: resident misses refresh recency, every
        # other miss that was not installed stays transient.
        fallback: list[int] = []
        for page_id in miss:
            if page_id in installed:
                continue
            if page_id in logical_to_block and page_id not in evicted:
                state.last_access_step[page_id] = step
                state.frequency[page_id] = state.frequency.get(page_id, 0) + 1
                continue
            fallback.append(page_id)
            if page_id in pinned:
                installed.add(page_id)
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
                snapshot = state.row_snapshot
                if snapshot is not None:
                    # Mirror the block-table patch into the snapshot so the
                    # next sync_row can still skip the full reconciliation.
                    if 0 <= remap.victim_logical_page_id < len(
                        snapshot
                    ) and 0 <= remap.logical_page_id < len(snapshot):
                        snapshot[remap.victim_logical_page_id] = REMOTE_PAGE_BLOCK_ID
                        snapshot[remap.logical_page_id] = remap.target_block_id
                    else:
                        state.row_snapshot = None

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
