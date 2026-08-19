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
