# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import random

import pytest
import torch

from vllm.v1.unified_kv.staging_provider import (
    _python_unified_kv_staging_plan,
    copy_staging_slots_to_persistent,
)
from vllm.v1.unified_kv.worker_lru import (
    WorkerKVLRU,
    WorkerLRUKey,
    WorkerLRURemap,
)
from vllm.v1.unified_kv.worker_placement import (
    accept_worker_remaps,
    admit_worker_pages,
    group_pages_by_request,
)

pytestmark = pytest.mark.cpu_test


def test_group_pages_by_request_dedupes_filters_and_excludes_padding():
    # 3 requests, 5 tokens; token 1 is padding, token 4 maps out of range.
    token_to_req = torch.tensor([0, 0, 1, 2, 7], dtype=torch.int32)
    is_valid = torch.tensor([1, 0, 1, 1, 1], dtype=torch.bool)
    page_ids = torch.tensor(
        [
            [3, 1, -1, 3],
            [9, 9, 9, 9],  # padding token: must be excluded
            [2, -1, 2, 0],
            [-1, -1, -1, -1],
            [5, 5, 5, 5],  # out-of-range request: must be excluded
        ],
        dtype=torch.int32,
    )
    remote_pages = torch.tensor(
        [
            [4, -1, 4, -1],
            [8, 8, 8, 8],
            [-1, -1, -1, -1],
            [6, 1, -1, 6],
            [2, 2, 2, 2],
        ],
        dtype=torch.int32,
    )

    selected, missed = group_pages_by_request(
        page_ids=page_ids,
        remote_pages=remote_pages,
        token_to_req=token_to_req,
        is_valid=is_valid,
        num_requests=3,
    )

    assert selected == [[1, 3], [0, 2], []]
    assert missed == [[4], [], [1, 6]]


def test_group_pages_by_request_handles_3d_selector_layout():
    token_to_req = torch.tensor([0, 1], dtype=torch.int32)
    is_valid = torch.tensor([1, 1], dtype=torch.bool)
    page_ids = torch.tensor([[[5, -1]], [[-1, 2]]], dtype=torch.int32)
    remote_pages = torch.tensor([[[-1, -1]], [[7, -1]]], dtype=torch.int32)

    selected, missed = group_pages_by_request(
        page_ids=page_ids,
        remote_pages=remote_pages,
        token_to_req=token_to_req,
        is_valid=is_valid,
        num_requests=2,
    )

    assert selected == [[5], [2]]
    assert missed == [[], [7]]


class _RecordingHooks:
    """Mock staging/block-table environment for the admission driver."""

    def __init__(
        self,
        rows: dict[tuple[str, int, int], list[int]],
        page_keys: dict[tuple[str, int], object],
    ) -> None:
        self.rows = rows
        self.page_keys = page_keys
        self.resolve_calls = 0
        self.copies: list[tuple[object, int]] = []
        self.patch_calls: list[list[tuple[int, int, int]]] = []

    def worker_row(self, request_id: str, generation: int, group_idx: int):
        return self.rows.get((request_id, generation, group_idx), ())

    def resolve_page_keys(self):
        self.resolve_calls += 1
        return self.page_keys

    def copy_staged_page(self, page_key, target_block_id: int) -> None:
        self.copies.append((page_key, target_block_id))

    def worker_patch(self, remap) -> None:
        row = self.rows[(remap.request_id, remap.request_generation, 0)]
        row[remap.victim_logical_page_id] = -1
        row[remap.logical_page_id] = remap.target_block_id
        self.patch_calls.append(
            [
                (
                    remap.victim_logical_page_id,
                    remap.logical_page_id,
                    remap.target_block_id,
                )
            ]
        )

    def worker_patch_batch(self, remaps) -> None:
        batch = []
        for remap in remaps:
            row = self.rows[(remap.request_id, remap.request_generation, 0)]
            row[remap.victim_logical_page_id] = -1
            row[remap.logical_page_id] = remap.target_block_id
            batch.append(
                (
                    remap.victim_logical_page_id,
                    remap.logical_page_id,
                    remap.target_block_id,
                )
            )
        self.patch_calls.append(batch)


def _run_admission(
    hooks: _RecordingHooks,
    lru: WorkerKVLRU,
    *,
    batch_patch: bool = True,
    compact: bool = False,
    prompt_lens=(64,),
    page_ids=None,
    remote_pages=None,
    request_ids=("req-a",),
    request_generations=(0,),
    access_steps=(100,),
    token_to_req=None,
    is_valid=None,
):
    num_tokens = page_ids.shape[0] if page_ids is not None else 1
    if token_to_req is None:
        token_to_req = torch.zeros(num_tokens, dtype=torch.int32)
    if is_valid is None:
        is_valid = torch.ones(num_tokens, dtype=torch.bool)
    if page_ids is None:
        page_ids = torch.tensor([[0, 3, -1, -1]], dtype=torch.int32)
    if remote_pages is None:
        remote_pages = torch.tensor([[-1, 1, -1, -1]], dtype=torch.int32)

    admit_worker_pages(
        layer_name="layer.0",
        num_requests=len(request_ids),
        request_ids=request_ids,
        request_generations=request_generations,
        prompt_lens=prompt_lens,
        access_steps=access_steps,
        page_ids=page_ids,
        remote_pages=remote_pages,
        token_to_req=token_to_req,
        is_valid=is_valid,
        tokens_per_page=16,
        worker_lru=lru,
        worker_row=hooks.worker_row,
        worker_patch=hooks.worker_patch,
        worker_patch_batch=hooks.worker_patch_batch if batch_patch else None,
        group_idx=0,
        resolve_page_keys=hooks.resolve_page_keys,
        copy_staged_page=hooks.copy_staged_page,
        compact_slot_copy=hooks.compact_slot_copy if compact else None,
    )


def test_admit_worker_pages_installs_and_commits_coherently():
    rows = {("req-a", 0, 0): [10, -1, 12, 13]}
    hooks = _RecordingHooks(rows, {("req-a", 1): "key-a1"})
    lru = WorkerKVLRU(protected_sink_pages=1)

    _run_admission(hooks, lru)

    # Protected pages are {0, 3}; the only eligible victim is page 2.
    assert hooks.copies == [("key-a1", 12)]
    assert hooks.patch_calls == [[(2, 1, 12)]]
    assert hooks.resolve_calls == 1
    state = lru._states[WorkerLRUKey("req-a", 0, "layer.0", 0)]
    assert state.logical_to_block == {0: 10, 1: 12, 3: 13}
    assert state.version == 1
    # The commit kept the snapshot coherent with the patched row, so a
    # follow-up sync for the same namespace can skip the full rebuild.
    assert state.row_snapshot == [10, 12, -1, 13]
    assert rows[("req-a", 0, 0)] == [10, 12, -1, 13]


def test_admit_worker_pages_skips_remap_with_missing_page_key():
    rows = {("req-a", 0, 0): [10, -1, 12, 13]}
    hooks = _RecordingHooks(rows, {})
    lru = WorkerKVLRU(protected_sink_pages=1)

    _run_admission(hooks, lru)

    assert hooks.copies == []
    assert hooks.patch_calls == []
    state = lru._states[WorkerLRUKey("req-a", 0, "layer.0", 0)]
    # The skipped remap is not committed: LRU state stays consistent with
    # the untouched block row instead of recording a phantom install.
    assert state.logical_to_block == {0: 10, 2: 12, 3: 13}
    assert state.version == 0


@pytest.mark.parametrize("layout", ["sync-compact", "native-compact", "host"])
def test_accept_worker_remaps_preserves_slots_and_continues_after_refusal(layout):
    from types import SimpleNamespace

    remaps = [
        SimpleNamespace(
            request_id="req-a",
            request_generation=3,
            layer_name="layer.0",
            group_idx=0,
            logical_page_id=page,
            victim_logical_page_id=victim,
            target_block_id=10 + victim,
            compact_slot=slot,
        )
        for page, victim, slot in [(1, 0, 6), (4, 2, 8), (7, 3, -1)]
    ]
    handled = []

    def handler(remap, slot, step):
        handled.append((remap.logical_page_id, slot, step))
        return len(handled) != 1

    compact = layout != "host"
    accept_worker_remaps(
        remaps=remaps,
        access_step=100,
        pending_remap_handler=handler,
        compact_slot_base=6 if compact else None,
        miss_pages=[1, 2, 4] if layout == "sync-compact" else None,
        page_key_map={("req-a", 1): object(), ("req-a", 4): object()},
        page_slot_map={("req-a", 1): 10, ("req-a", 4): 12, ("req-a", 7): 15},
    )
    # Native slots already span preceding requests; never add that base twice.
    slots = (6, 8) if compact else (10, 12)
    assert handled == [(1, slots[0], 100), (4, slots[1], 100)]


def test_admit_worker_pages_host_path_routes_remaps_to_pending_handler():
    """Non-compact (host-mediated) admissions must still publish writebacks.

    A direct copy+patch on the fallback fetch path would drop a decode-owned
    victim without returning its ownership to the producer.
    """
    rows = {("req-a", 0, 0): [10, -1, 12, 13]}
    hooks = _RecordingHooks(rows, {("req-a", 1): "key-a1"})
    lru = WorkerKVLRU(protected_sink_pages=1)
    handled: list[tuple[object, int, int]] = []

    def pending_remap_handler(remap, source_slot, access_step) -> bool:
        handled.append((remap, source_slot, access_step))
        return True

    def resolve_page_slot_map():
        return {("req-a", 1): 7}

    num_tokens = 1
    admit_worker_pages(
        layer_name="layer.0",
        num_requests=1,
        request_ids=("req-a",),
        request_generations=(0,),
        prompt_lens=(64,),
        access_steps=(100,),
        page_ids=torch.tensor([[0, 3, -1, -1]], dtype=torch.int32),
        remote_pages=torch.tensor([[-1, 1, -1, -1]], dtype=torch.int32),
        token_to_req=torch.zeros(num_tokens, dtype=torch.int32),
        is_valid=torch.ones(num_tokens, dtype=torch.bool),
        tokens_per_page=16,
        worker_lru=lru,
        worker_row=hooks.worker_row,
        worker_patch=hooks.worker_patch,
        worker_patch_batch=hooks.worker_patch_batch,
        group_idx=0,
        resolve_page_keys=hooks.resolve_page_keys,
        copy_staged_page=hooks.copy_staged_page,
        compact_slot_copy=None,
        pending_remap_handler=pending_remap_handler,
        resolve_page_slot_map=resolve_page_slot_map,
    )

    # The remap went to the handler with the resolved arena slot; nothing was
    # copied or patched directly.
    assert len(handled) == 1
    remap, slot, step = handled[0]
    assert (remap.victim_logical_page_id, remap.logical_page_id) == (2, 1)
    assert remap.target_block_id == 12
    assert (slot, step) == (7, 100)
    assert hooks.copies == []
    assert hooks.patch_calls == []
    assert rows[("req-a", 0, 0)] == [10, -1, 12, 13]


def test_admit_worker_pages_pins_pending_victims():
    rows = {("req-a", 0, 0): [10, -1, 12, 13]}
    hooks = _RecordingHooks(rows, {("req-a", 1): "key-a1"})
    lru = WorkerKVLRU(protected_sink_pages=1)

    _run_admission(
        hooks,
        lru,
        remote_pages=torch.tensor([[-1, -1, -1, -1]], dtype=torch.int32),
    )
    hooks.copies.clear()
    hooks.patch_calls.clear()

    _run_admission(
        hooks,
        lru,
        # Page 2 is the only otherwise eligible victim. A pending remap must
        # reserve it, so this miss remains transient and emits no copy/patch.
        remote_pages=torch.tensor([[1, -1, -1, -1]], dtype=torch.int32),
        # The helper's default path has no pending set; use the explicit call
        # below to exercise the reservation.
    )
    assert hooks.copies == [("key-a1", 12)]
    assert hooks.patch_calls == [[(2, 1, 12)]]
    rows[("req-a", 0, 0)] = [10, -1, 12, 13]
    hooks.copies.clear()
    hooks.patch_calls.clear()
    admit_worker_pages(
        layer_name="layer.0",
        num_requests=1,
        request_ids=("req-a",),
        request_generations=(0,),
        prompt_lens=(64,),
        access_steps=(100,),
        page_ids=torch.tensor([[0, 3, -1, -1]], dtype=torch.int32),
        remote_pages=torch.tensor([[1, -1, -1, -1]], dtype=torch.int32),
        token_to_req=torch.zeros(1, dtype=torch.int32),
        is_valid=torch.ones(1, dtype=torch.bool),
        tokens_per_page=16,
        worker_lru=lru,
        worker_row=hooks.worker_row,
        worker_patch=hooks.worker_patch,
        worker_patch_batch=hooks.worker_patch_batch,
        group_idx=0,
        resolve_page_keys=hooks.resolve_page_keys,
        copy_staged_page=hooks.copy_staged_page,
        pending_remap_keys={("req-a", 0, "layer.0", 0, 2)},
    )
    assert hooks.copies == []
    assert hooks.patch_calls == []


def test_admit_worker_pages_resolves_page_slots_lazily():
    rows = {("req-a", 0, 0): [10, -1, 12, 13]}
    hooks = _RecordingHooks(rows, {})
    lru = WorkerKVLRU(protected_sink_pages=1)

    # No remote pages at all: the page-slot table must never materialize.
    _run_admission(
        hooks,
        lru,
        remote_pages=torch.tensor([[-1, -1, -1, -1]], dtype=torch.int32),
    )

    assert hooks.resolve_calls == 0
    state = lru._states[WorkerLRUKey("req-a", 0, "layer.0", 0)]
    # Selected resident pages were still touched.
    assert state.last_access_step[0] == 100
    assert state.frequency[0] == 1


def test_admit_worker_pages_batches_multiple_remaps_per_request():
    rows = {("req-a", 0, 0): [10, -1, -1, 12, 13, 14]}
    hooks = _RecordingHooks(rows, {("req-a", 1): "key-a1", ("req-a", 2): "key-a2"})
    lru = WorkerKVLRU(protected_sink_pages=0)

    _run_admission(
        hooks,
        lru,
        prompt_lens=(96,),
        page_ids=torch.tensor([[3, 5, -1, -1]], dtype=torch.int32),
        remote_pages=torch.tensor([[1, 2, -1, -1]], dtype=torch.int32),
    )

    # Protected = {5} (last prompt page); selected = {3, 5}; eligible victims
    # are pages 0 and 4, coldest (never touched) first.
    assert hooks.copies == [("key-a1", 10), ("key-a2", 13)]
    assert hooks.patch_calls == [[(0, 1, 10), (4, 2, 13)]]
    state = lru._states[WorkerLRUKey("req-a", 0, "layer.0", 0)]
    assert state.logical_to_block == {1: 10, 2: 13, 3: 12, 5: 14}


def test_admit_worker_pages_falls_back_to_per_remap_patch():
    rows = {("req-a", 0, 0): [10, -1, -1, 12, 13, 14]}
    hooks = _RecordingHooks(rows, {("req-a", 1): "key-a1", ("req-a", 2): "key-a2"})
    lru = WorkerKVLRU(protected_sink_pages=0)

    _run_admission(
        hooks,
        lru,
        batch_patch=False,
        prompt_lens=(96,),
        page_ids=torch.tensor([[3, 5, -1, -1]], dtype=torch.int32),
        remote_pages=torch.tensor([[1, 2, -1, -1]], dtype=torch.int32),
    )

    assert hooks.copies == [("key-a1", 10), ("key-a2", 13)]
    assert hooks.patch_calls == [[(0, 1, 10)], [(4, 2, 13)]]


def test_admit_worker_pages_skips_slots_without_request_id():
    rows = {("req-a", 0, 0): [10, -1, 12, 13]}
    hooks = _RecordingHooks(rows, {("req-a", 1): "key-a1"})
    lru = WorkerKVLRU(protected_sink_pages=1)

    _run_admission(
        hooks,
        lru,
        request_ids=(None, "req-a"),
        request_generations=(0, 0),
        prompt_lens=(64, 64),
        access_steps=(50, 100),
        page_ids=torch.tensor([[0, -1, -1, -1], [0, 3, -1, -1]], dtype=torch.int32),
        remote_pages=torch.tensor(
            [[1, -1, -1, -1], [-1, 1, -1, -1]], dtype=torch.int32
        ),
        token_to_req=torch.tensor([0, 1], dtype=torch.int32),
        is_valid=torch.tensor([1, 1], dtype=torch.bool),
    )

    # The id-less slot is skipped entirely; only req-a installs page 1.
    state = lru._states[WorkerLRUKey("req-a", 0, "layer.0", 0)]
    assert state.logical_to_block == {0: 10, 1: 12, 3: 13}
    assert hooks.copies == [("key-a1", 12)]
    assert len(hooks.patch_calls) == 1


def test_admit_worker_pages_derives_prompt_len_from_row_when_absent():
    rows = {("req-a", 0, 0): [10, -1, 12, 13]}
    hooks = _RecordingHooks(rows, {("req-a", 1): "key-a1"})
    lru = WorkerKVLRU(protected_sink_pages=1)

    _run_admission(hooks, lru, prompt_lens=None)

    state = lru._states[WorkerLRUKey("req-a", 0, "layer.0", 0)]
    assert state.prompt_logical_pages == 4
    assert state.logical_to_block == {0: 10, 1: 12, 3: 13}


class _CompactRecordingHooks(_RecordingHooks):
    """Records the compact path: one batched slot copy plus patched remaps."""

    def __init__(self, rows: dict[tuple[str, int, int], list[int]]) -> None:
        super().__init__(rows, {})
        self.slot_copy_calls: list[tuple[list[int], list[int]]] = []
        self.patched_remaps: list[WorkerLRURemap] = []

    def compact_slot_copy(self, source_slots, target_block_ids) -> None:
        self.slot_copy_calls.append((list(source_slots), list(target_block_ids)))

    def worker_patch_batch(self, remaps) -> None:
        self.patched_remaps.extend(remaps)
        super().worker_patch_batch(remaps)


def test_admit_worker_pages_compact_resolves_slots_by_position():
    # Two requests; the compact layout is req-a's sorted miss pages followed
    # by req-b's, and position i is arena slot i.
    rows = {
        ("req-a", 0, 0): [10, -1, -1, 12, 13, 14],
        ("req-b", 0, 0): [20, 21, -1, 23],
    }
    hooks = _CompactRecordingHooks(rows)
    lru = WorkerKVLRU(protected_sink_pages=0)

    _run_admission(
        hooks,
        lru,
        compact=True,
        request_ids=("req-a", "req-b"),
        request_generations=(0, 0),
        prompt_lens=(96, 64),
        access_steps=(100, 50),
        page_ids=torch.tensor([[1, 2, 3, 5], [0, 2, -1, -1]], dtype=torch.int32),
        remote_pages=torch.tensor([[1, 2, -1, -1], [2, -1, -1, -1]], dtype=torch.int32),
        token_to_req=torch.tensor([0, 1], dtype=torch.int32),
        is_valid=torch.tensor([1, 1], dtype=torch.bool),
    )

    # req-a misses [1, 2] (slots 0, 1), req-b misses [2] (slot 2). Victims
    # are the coldest eligible residents: pages 0/4 for req-a, page 1 for
    # req-b (protected last prompt page 5/3, selected excluded).
    assert hooks.slot_copy_calls == [([0, 1, 2], [10, 13, 21])]
    # The page-key map and the per-page copy are never touched.
    assert hooks.resolve_calls == 0
    assert hooks.copies == []
    assert hooks.patch_calls == [[(0, 1, 10), (4, 2, 13)], [(1, 2, 21)]]
    state_a = lru._states[WorkerLRUKey("req-a", 0, "layer.0", 0)]
    state_b = lru._states[WorkerLRUKey("req-b", 0, "layer.0", 0)]
    assert state_a.logical_to_block == {1: 10, 2: 13, 3: 12, 5: 14}
    assert state_b.logical_to_block == {0: 20, 2: 21, 3: 23}
    assert rows[("req-a", 0, 0)] == [-1, 10, 13, 12, -1, 14]
    assert rows[("req-b", 0, 0)] == [20, -1, 21, 23]


def test_admit_worker_pages_compact_positions_match_host_planner():
    # The compact slot arithmetic must agree with the CSR layout the host
    # planner reference produces for the same inputs, remap by remap.
    rng = random.Random(20260813)
    for _ in range(50):
        num_requests = rng.randint(1, 5)
        num_tokens = rng.randint(num_requests, 3 * num_requests)
        width = rng.choice([4, 8])
        context_pages = rng.randint(4, 24)
        token_to_req = torch.tensor(
            [rng.randrange(num_requests) for _ in range(num_tokens)],
            dtype=torch.int32,
        )
        is_valid = torch.tensor(
            [rng.random() < 0.85 for _ in range(num_tokens)], dtype=torch.bool
        )
        page_ids = torch.full((num_tokens, width), -1, dtype=torch.int32)
        remote_pages = torch.full((num_tokens, width), -1, dtype=torch.int32)
        for token in range(num_tokens):
            for col in range(width):
                if rng.random() < 0.5:
                    page = rng.randrange(context_pages)
                    page_ids[token, col] = page
                    if rng.random() < 0.5:
                        remote_pages[token, col] = page

        request_ids = tuple(f"req-{idx}" for idx in range(num_requests))
        rows = {}
        next_block = 0
        for request_id in request_ids:
            row = []
            for _ in range(context_pages):
                if rng.random() < 0.4:
                    row.append(next_block)
                    next_block += 1
                else:
                    row.append(-1)
            rows[(request_id, 0, 0)] = row

        # The independent anchor: the host planner's CSR layout for the same
        # remote selections the driver sees.
        pairs = [
            (token, int(page))
            for token in range(num_tokens)
            for page in remote_pages[token].tolist()
            if bool(is_valid[token]) and int(page) >= 0
        ]
        offsets, compact_pages, _ = _python_unified_kv_staging_plan(
            torch.tensor(pairs, dtype=torch.int64).reshape(-1, 2),
            token_to_req.to(torch.int64),
            num_requests,
        )
        offsets = offsets.tolist()
        compact_pages = compact_pages.tolist()
        _, miss_by_req = group_pages_by_request(
            page_ids=page_ids,
            remote_pages=remote_pages,
            token_to_req=token_to_req,
            is_valid=is_valid,
            num_requests=num_requests,
        )
        for req_idx in range(num_requests):
            assert (
                miss_by_req[req_idx]
                == compact_pages[offsets[req_idx] : offsets[req_idx + 1]]
            )

        hooks = _CompactRecordingHooks(rows)
        lru = WorkerKVLRU(protected_sink_pages=rng.choice([0, 1, 3]))
        _run_admission(
            hooks,
            lru,
            compact=True,
            request_ids=request_ids,
            request_generations=(0,) * num_requests,
            prompt_lens=(context_pages * 16,) * num_requests,
            access_steps=tuple(rng.randint(1, 500) for _ in range(num_requests)),
            page_ids=page_ids,
            remote_pages=remote_pages,
            token_to_req=token_to_req,
            is_valid=is_valid,
        )

        # Copies batch into at most one call, never touch the key map, and
        # every copied (slot, block) matches the CSR position of its page.
        assert len(hooks.slot_copy_calls) <= 1
        assert hooks.resolve_calls == 0
        assert hooks.copies == []
        flat_slots = [s for call in hooks.slot_copy_calls for s in call[0]]
        flat_blocks = [b for call in hooks.slot_copy_calls for b in call[1]]
        expected = []
        for remap in hooks.patched_remaps:
            req_idx = request_ids.index(remap.request_id)
            window = compact_pages[offsets[req_idx] : offsets[req_idx + 1]]
            expected.append(
                (
                    offsets[req_idx] + window.index(remap.logical_page_id),
                    remap.target_block_id,
                )
            )
        assert list(zip(flat_slots, flat_blocks, strict=True)) == expected


class _StubLRU:
    """Minimal stand-in letting a test dictate the plan output."""

    def __init__(self, remaps):
        self._remaps = remaps
        self.committed = []

    def sync_row(self, **kwargs):
        pass

    def touch(self, **kwargs):
        pass

    def plan(self, **kwargs):
        return list(self._remaps), []

    def commit(self, remaps, *, access_step):
        self.committed.append(list(remaps))


def test_admit_worker_pages_compact_skips_unlisted_page():
    # Defensive: a remap whose page is not in the miss list cannot resolve to
    # a slot, so it is skipped rather than committed, mirroring the tolerant
    # page-key-miss semantics of the dict path.
    rows = {("req-a", 0, 0): [10, -1, 12, 13]}
    hooks = _CompactRecordingHooks(rows)
    lru = _StubLRU(
        [
            WorkerLRURemap(
                request_id="req-a",
                request_generation=0,
                layer_name="layer.0",
                group_idx=0,
                victim_logical_page_id=0,
                logical_page_id=99,
                target_block_id=10,
            )
        ]
    )

    _run_admission(hooks, lru, compact=True)

    assert hooks.slot_copy_calls == []
    assert hooks.patch_calls == []
    assert lru.committed == []
    assert rows[("req-a", 0, 0)] == [10, -1, 12, 13]


def test_copy_staging_slots_to_persistent_copies_indexed_pages():
    staging = torch.arange(4 * 2 * 584, dtype=torch.float32).reshape(4, 2, 584)
    target = torch.zeros(6, 2, 584)

    copy_staging_slots_to_persistent(staging, target, [3, 0, 3], [5, 2, 1])

    assert torch.equal(target[5], staging[3])
    assert torch.equal(target[2], staging[0])
    assert torch.equal(target[1], staging[3])
    assert torch.count_nonzero(target[[0, 3, 4]]) == 0

    with pytest.raises(ValueError, match="equal lengths"):
        copy_staging_slots_to_persistent(staging, target, [1], [1, 2])
    with pytest.raises(ValueError, match="out-of-range staging slot"):
        copy_staging_slots_to_persistent(staging, target, [4], [1])
    with pytest.raises(ValueError, match="out-of-range cache block"):
        copy_staging_slots_to_persistent(staging, target, [1], [6])


@pytest.mark.parametrize(
    "disabled", ["UNIFIED_KV_ADMISSION_ASYNC", "UNIFIED_KV_PLACEMENT_CPP"]
)
def test_conserve_plan_explicit_sync_does_not_require_native(monkeypatch, disabled):
    from vllm.v1.unified_kv import worker_placement as wp

    monkeypatch.setenv("UNIFIED_KV_ADMISSION_ASYNC", "1")
    monkeypatch.setenv("UNIFIED_KV_PLACEMENT_CPP", "1")
    monkeypatch.setenv(disabled, "0")
    monkeypatch.setattr(
        wp, "cpp_worker_lru_module", lambda: pytest.fail("loaded native")
    )
    assert wp.get_conserve_admission_pipeline(object()) is None


@pytest.mark.parametrize("missing_module", [False, True])
def test_conserve_plan_missing_capabilities_fails_closed(monkeypatch, missing_module):
    from types import SimpleNamespace

    from vllm.v1.unified_kv import worker_placement as wp

    monkeypatch.setenv("UNIFIED_KV_ADMISSION_ASYNC", "1")
    monkeypatch.setenv("UNIFIED_KV_PLACEMENT_CPP", "1")
    module = (
        None
        if missing_module
        else SimpleNamespace(
            __file__="/old/unified_kv_lru.so",
            AdmissionWorker=object,
        )
    )
    monkeypatch.setattr(wp, "cpp_worker_lru_module", lambda: module)
    with pytest.raises(
        RuntimeError, match="missing AdmissionWorker capabilities"
    ) as error:
        wp.get_conserve_admission_pipeline(object())
    assert "submit_plan" in str(error.value)
    assert ("<not loaded>" if missing_module else module.__file__) in str(error.value)
    # The old nonconserved policy still safely declines an absent extension.
    if missing_module:
        assert wp.get_admission_pipeline(object()) is None


class _PlanWorkerStub:
    plan_completed_count = 0
    plan_worker_tid = 123

    def __init__(self, *args):
        self.pending = set()
        self.calls = []
        self.mode = "ok"
        self.prepared = None

    def submit_plan(self, *args):
        assert self.prepared.admission_plan_discard is not None
        self.calls.append(("submit", args[0]))
        self.args = args
        if self.mode == "submit-error":
            raise RuntimeError("submit failed")
        self.pending.add(args[0])

    def has_plan(self, tag):
        return tag in self.pending

    def wait_plan(self, tag):
        self.calls.append(("wait", tag))
        if self.mode == "unretired":
            raise RuntimeError("native reads not retired")
        self.pending.remove(tag)
        if self.mode == "worker-error":
            raise RuntimeError("worker failed")
        return ["plan result"]

    def discard_plan(self, tag):
        self.calls.append(("discard", tag))
        if self.mode == "unretired":
            raise RuntimeError("native reads not retired")
        self.pending.remove(tag)

    def shutdown(self):
        self.calls.append(("shutdown",))
        if self.mode == "unretired":
            raise RuntimeError("native reads not retired")


def _plan_pipeline_case(monkeypatch):
    from types import SimpleNamespace

    from vllm.v1.unified_kv import worker_placement as wp

    class NativeLru:
        pass

    module = SimpleNamespace(
        __file__="/new/unified_kv_lru.so",
        WorkerLru=NativeLru,
        AdmissionWorker=_PlanWorkerStub,
    )
    monkeypatch.setenv("UNIFIED_KV_ADMISSION_ASYNC", "1")
    monkeypatch.setenv("UNIFIED_KV_PLACEMENT_CPP", "1")
    monkeypatch.setattr(wp, "cpp_worker_lru_module", lambda: module)
    monkeypatch.setattr(wp, "_ADMISSION_PIPELINE", None)
    monkeypatch.setattr(wp, "_ADMISSION_PIPELINE_LRU", None)
    monkeypatch.setattr(wp, "_configure_admission_pin", lambda: None)
    monkeypatch.setattr(wp, "_fetch_landed_waiter_address", lambda: 0)
    monkeypatch.setattr(wp, "_group_pages_launcher_address", lambda: 0)
    pipeline = wp.get_conserve_admission_pipeline(NativeLru())
    prepared = SimpleNamespace(staging_partition=1, admission_plan_discard=None)
    pipeline._worker.prepared = prepared
    tensor = torch.zeros((3, 2), dtype=torch.int32)
    kwargs = dict(
        prepared=prepared,
        page_ids=tensor,
        remote_pages=tensor,
        token_to_req=torch.arange(3, dtype=torch.int32),
        is_valid=torch.ones(3, dtype=torch.bool),
        layer_name="layer.0",
        group_idx=2,
        request_ids=("a", None, "b"),
        request_generations=(7, 0, 9),
        prompt_lens=(32, 0, 48),
        access_steps=(100, 0, 110),
        tokens_per_page=16,
        num_requests=3,
        block_table_cpu=tensor,
        block_table_row_lens=torch.tensor([2, 2, 2], dtype=torch.int32),
        row_index_map={"a": 0, "b": 2},
        pending_remap_keys={
            ("a", 7, "layer.0", 2, 3),
            ("a", 7, "layer.0", 2, 5),
            ("a", 7, "layer.0", 2, 8),
            ("a", 6, "layer.0", 2, 9),
            ("a", 7, "layer.1", 2, 10),
            ("a", 7, "layer.0", 3, 11),
            ("b", 9, "layer.0", 2, 4),
        },
    )
    return wp, pipeline, prepared, kwargs


def test_plan_ticket_owns_inputs_pins_and_same_layer_receive(monkeypatch, capsys):
    wp, pipeline, prepared, kwargs = _plan_pipeline_case(monkeypatch)
    ticket = pipeline.submit_plan(**kwargs)
    assert pipeline.has_pending
    assert pipeline._worker.args[-4] is kwargs["block_table_cpu"]
    assert [sorted(p) for p in pipeline._worker.args[-1]] == [[3, 5, 8], [], [4]]
    assert ticket.request_ids == ("a", None, "b")
    with pytest.raises(RuntimeError, match="unreceived task"):
        pipeline.submit_plan(**kwargs)
    with pytest.raises(RuntimeError, match="unreceived admission plan"):
        ticket.finish()
    assert ticket.wait() == ["plan result"]
    ticket.finish()
    ticket.discard()
    ticket.discard()
    assert prepared.admission_plan_discard is None
    assert not pipeline.has_pending
    assert pipeline._worker.calls == [("submit", 1), ("wait", 1)]
    wp.get_conserve_admission_pipeline(pipeline.worker_lru)
    assert capsys.readouterr().out.count("conserve plan-only") == 1


@pytest.mark.parametrize("failure", ["submit-error", "worker-error", "unretired"])
def test_plan_ticket_failure_retirement_is_fail_closed(monkeypatch, failure):
    _, pipeline, prepared, kwargs = _plan_pipeline_case(monkeypatch)
    worker = pipeline._worker
    worker.mode = failure
    if failure == "submit-error":
        with pytest.raises(RuntimeError, match="submit failed"):
            pipeline.submit_plan(**kwargs)
        assert prepared.admission_plan_discard is None
        assert not pipeline.has_pending
        return
    ticket = pipeline.submit_plan(**kwargs)
    with pytest.raises(RuntimeError):
        ticket.wait()
    if failure == "unretired":
        with pytest.raises(RuntimeError, match="not retired"):
            ticket.discard()
        assert prepared.admission_plan_discard is not None
        assert pipeline.has_pending
        assert worker.has_plan(ticket.tag)
        worker.mode = "ok"
    ticket.discard()
    ticket.discard()
    assert not pipeline.has_pending
    assert not worker.pending
    assert prepared.admission_plan_discard is None
    if failure == "worker-error":
        assert worker.calls == [("submit", 1), ("wait", 1)]


@pytest.mark.parametrize(
    "mutation",
    [
        None,
        "generation",
        "row-index",
        "row-length",
        "layer",
        "group",
        "result-generation",
        "victim",
        "incoming",
        "replaced-request",
    ],
)
def test_plan_accept_validates_live_identity_and_target(monkeypatch, mutation):
    from types import SimpleNamespace

    _, pipeline, _, kwargs = _plan_pipeline_case(monkeypatch)
    ticket = pipeline.submit_plan(**kwargs)
    ticket.wait()
    requests = {
        "a": SimpleNamespace(request_generation=7, block_ids=[[], [], [4, -1]]),
        "b": SimpleNamespace(request_generation=9, block_ids=[[], [], [8, -1]]),
    }
    results = [
        SimpleNamespace(
            request_id=rid,
            request_generation=gen,
            access_step=step,
            row_index=row,
            row_length=length,
            remaps=[],
        )
        for rid, gen, step, row, length in [
            ("a", 7, 100, 0, 2),
            ("", 0, 0, -1, 0),
            ("b", 9, 110, 2, 2),
        ]
    ]
    remap = SimpleNamespace(
        request_id="a",
        request_generation=7,
        layer_name="layer.0",
        group_idx=2,
        victim_logical_page_id=0,
        logical_page_id=1,
        target_block_id=4,
    )
    if mutation == "generation":
        requests["a"].request_generation += 1
    elif mutation == "row-index":
        kwargs["row_index_map"]["a"] = 1
    elif mutation == "row-length":
        requests["a"].block_ids[2].append(-1)
    elif mutation == "result-generation":
        results[0].request_generation += 1

    def validate():
        ticket.validate_results(
            results,
            requests=requests,
            row_index_map=kwargs["row_index_map"],
            row_lens=kwargs["block_table_row_lens"],
        )
        if mutation == "layer":
            remap.layer_name = "layer.1"
        elif mutation == "group":
            remap.group_idx = 1
        elif mutation == "victim":
            requests["a"].block_ids[2][0] = 5
        elif mutation == "incoming":
            requests["a"].block_ids[2][1] = 6
        elif mutation == "replaced-request":
            requests["a"] = SimpleNamespace(
                request_generation=7, block_ids=[[], [], [4, -1]]
            )
        ticket.validate_remap(remap)

    try:
        if mutation is None:
            validate()
        else:
            with pytest.raises(RuntimeError, match="admission"):
                validate()
        assert pipeline._worker.calls == [("submit", 1), ("wait", 1)]
    finally:
        ticket.discard()


def test_plan_submission_freezes_only_the_decode_prefix(monkeypatch):
    _, pipeline, _, kwargs = _plan_pipeline_case(monkeypatch)
    kwargs.update(
        request_ids=("a", None, "b", "prefill"),
        request_generations=(7, 0, 9, 100),
        prompt_lens=(32, 0, 48, 200),
        access_steps=(100, 0, 110, 200),
    )
    ticket = pipeline.submit_plan(**kwargs)
    try:
        assert ticket.request_ids == ("a", None, "b")
        assert ticket.request_generations == (7, 0, 9)
        assert ticket.prompt_lens == (32, 0, 48)
        assert ticket.access_steps == (100, 0, 110)
        assert pipeline._worker.args[7:11] == (
            ticket.request_ids,
            ticket.request_generations,
            ticket.prompt_lens,
            ticket.access_steps,
        )
        assert len(pipeline._worker.args[-1]) == 3
    finally:
        ticket.discard()


def test_plan_guard_refuses_a_background_python_consumer(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    _, pipeline, prepared, kwargs = _plan_pipeline_case(monkeypatch)
    ticket = pipeline.submit_plan(**kwargs)
    with (
        ThreadPoolExecutor(max_workers=1) as executor,
        pytest.raises(RuntimeError, match="model thread"),
    ):
        executor.submit(ticket.discard).result()
    assert pipeline.has_pending
    assert prepared.admission_plan_discard is not None
    ticket.discard()
    assert not pipeline.has_pending


@pytest.mark.parametrize("retired", [False, True])
def test_runner_shutdown_retires_plan_before_freeing_model(monkeypatch, retired):
    from types import SimpleNamespace

    from vllm.v1.unified_kv import writeback_worker
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    wp, pipeline, prepared, kwargs = _plan_pipeline_case(monkeypatch)
    pipeline.submit_plan(**kwargs)
    if not retired:
        pipeline._worker.mode = "unretired"
    events = []
    monkeypatch.setattr(
        writeback_worker,
        "get_bg_copy_worker",
        lambda: SimpleNamespace(drain=lambda: events.append("copy-drain")),
    )

    def cleanup():
        events.append("model-cleanup")
        raise RuntimeError("cleanup reached")

    runner = SimpleNamespace(_cleanup_profiling_kv_cache=cleanup)
    with pytest.raises(
        RuntimeError, match="cleanup reached" if retired else "not retired"
    ):
        GPUModelRunner.shutdown(runner)
    if retired:
        assert events == ["copy-drain", "model-cleanup"]
        assert prepared.admission_plan_discard is None
        assert wp._ADMISSION_PIPELINE is None
        assert pipeline._worker.calls == [("submit", 1), ("shutdown",), ("discard", 1)]
    else:
        assert events == []
        assert prepared.admission_plan_discard is not None
        assert wp._ADMISSION_PIPELINE is pipeline
        pipeline._worker.mode = "ok"
        wp.shutdown_conserve_admission_pipeline()
