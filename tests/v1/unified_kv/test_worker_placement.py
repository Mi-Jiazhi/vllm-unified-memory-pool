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
    monkeypatch.setattr(wp, "_group_pages_launcher_address", lambda *_: 0)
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


@pytest.fixture
def writeback_metadata_inputs(monkeypatch):
    from types import SimpleNamespace

    import vllm.forward_context as fc
    from vllm.v1.unified_kv import worker_placement as wp

    class Requests(dict):
        reads = 0

        def get(self, key, default=None):
            self.reads += 1
            return super().get(key, default)

    contexts = [SimpleNamespace(additional_kwargs={})]
    for module in (fc, wp):
        monkeypatch.setattr(module, "is_forward_context_available", lambda: True)
        monkeypatch.setattr(module, "get_forward_context", lambda: contexts[0])
    requests = Requests({
        "host-a": SimpleNamespace(
            request_generation=1, block_ids=[[10, 11, 12], [10, 11, 12]]
        ),
        "host-b": SimpleNamespace(
            request_generation=2, block_ids=[[20, 21], [20, 21]]
        ),
    })
    table = torch.zeros((3, 3), dtype=torch.int32)
    lengths = torch.tensor([3, 900, 2], dtype=torch.int32)
    row_map = {"host-a": 0, "host-b": 2}
    metadata = SimpleNamespace(
        unified_kv_mirror_requests=requests,
        unified_kv_row_index_map=row_map,
        unified_kv_block_table_cpu=table,
        unified_kv_block_table_gpu=table.clone(),
        unified_kv_block_table_row_lens=lengths,
    )
    lookups = []

    def producer_id(rid):
        lookups.append(rid)
        return {"host-a": 101, "host-b": 102}[rid]

    provider = SimpleNamespace(
        peer_fetch_session=SimpleNamespace(ready=True, _closed=False),
        peer_fetch_request_id=producer_id,
    )
    kwargs = dict(
        provider=provider, metadata=metadata, group_idx=0,
        request_ids=("host-a", None, "host-b"), request_generations=(1, 0, 2),
        prompt_lens=(12, 0, 15), access_steps=(18, 0, 21), tokens_per_page=4,
        num_requests=3, block_table_cpu=table, block_table_row_lens=lengths,
        row_index_map=row_map,
    )
    pipeline = wp.AdmissionPipeline.__new__(wp.AdmissionPipeline)
    return SimpleNamespace(
        contexts=contexts, kwargs=kwargs, metadata=metadata, lookups=lookups,
        prepare=lambda: pipeline._writeback_request_metadata(**kwargs),
    )


@pytest.mark.parametrize("reuse_kwargs", [False, True])
def test_writeback_request_metadata_is_step_scoped(
    writeback_metadata_inputs, reuse_kwargs,
):
    from types import SimpleNamespace

    inputs = writeback_metadata_inputs
    first = inputs.prepare()
    assert first.ordinals == [0, 2]
    assert first.row_lens == [3, 2]
    assert first.producer_ids == [101, 102]
    assert first.prompt_lens == [12, 15]
    assert first.access_steps == [18, 21]
    assert first.signature == (("host-a", 1, 0, 3), ("host-b", 2, 2, 2))
    assert inputs.prepare() is first
    assert len(inputs.lookups) == 2
    extra = inputs.contexts[0].additional_kwargs if reuse_kwargs else {}
    inputs.contexts[0] = SimpleNamespace(additional_kwargs=extra)
    second = inputs.prepare()
    assert second is not first and second.step_token is not first.step_token
    assert len(inputs.lookups) == 4


def test_writeback_request_metadata_only_reads_selected_lengths(
    writeback_metadata_inputs, monkeypatch,
):
    def unexpected(*args, **kwargs):
        pytest.fail("whole tensor converted to a Python list")

    monkeypatch.setattr(torch.Tensor, "tolist", unexpected)
    assert writeback_metadata_inputs.prepare().row_lens == [3, 2]


def test_writeback_request_metadata_without_context_is_not_cached(
    writeback_metadata_inputs, monkeypatch,
):
    from vllm.v1.unified_kv import worker_placement as wp

    monkeypatch.setattr(wp, "is_forward_context_available", lambda: False)
    inputs = writeback_metadata_inputs
    assert inputs.prepare() is not inputs.prepare()
    assert len(inputs.lookups) == 4


def _row_cache_task(inputs, worker, data, layer="layer-a"):
    from types import SimpleNamespace

    spec = SimpleNamespace(layer_name=layer, group_idx=data.group_idx)
    return worker._new_ledger_task(spec, inputs.metadata, data)


def test_native_row_cache_shares_dicts_and_skips_validation(writeback_metadata_inputs):
    from types import SimpleNamespace

    from vllm.v1.unified_kv.writeback_worker import NativeCopyWorker

    inputs = writeback_metadata_inputs
    worker = NativeCopyWorker()
    worker._ledger = SimpleNamespace(incarnation=1)
    data = inputs.prepare()
    first = _row_cache_task(inputs, worker, data)
    reads = inputs.metadata.unified_kv_mirror_requests.reads
    second = _row_cache_task(inputs, worker, data, "layer-b")
    assert second.rows is first.rows
    assert second.row_spans is first.row_spans
    assert second.archives is first.archives
    assert inputs.metadata.unified_kv_mirror_requests.reads == reads
    first.rows["host-a"][0] = 99
    assert second.rows["host-a"][0] == 99
    assert first.layer_name != second.layer_name


@pytest.mark.parametrize(
    "change", ["step", "incarnation", "group", "owner", "signature"]
)
def test_native_row_cache_invalidation(writeback_metadata_inputs, change):
    from types import SimpleNamespace

    from vllm.v1.unified_kv.writeback_worker import NativeCopyWorker

    inputs = writeback_metadata_inputs
    worker = NativeCopyWorker()
    worker._ledger = SimpleNamespace(incarnation=1)
    data = inputs.prepare()
    first = _row_cache_task(inputs, worker, data)
    if change == "step":
        inputs.contexts[0] = SimpleNamespace(additional_kwargs={})
    elif change == "incarnation":
        worker._ledger.incarnation = 2
    elif change == "group":
        inputs.kwargs["group_idx"] = 1
    elif change == "owner":
        table = inputs.kwargs["block_table_cpu"].clone()
        inputs.kwargs["block_table_cpu"] = table
        inputs.metadata.unified_kv_block_table_cpu = table
    else:
        inputs.kwargs["request_generations"] = (2, 0, 2)
        inputs.metadata.unified_kv_mirror_requests["host-a"].request_generation = 2
    second = _row_cache_task(inputs, worker, inputs.prepare())
    assert second.rows is not first.rows
    assert second.row_spans is not first.row_spans
    assert second.archives is not first.archives


def test_native_row_cache_reap_clears_without_releasing_task(
    writeback_metadata_inputs, monkeypatch,
):
    from types import SimpleNamespace

    from vllm.v1.unified_kv import writeback_worker as ww

    inputs = writeback_metadata_inputs
    worker = ww.NativeCopyWorker()
    worker._ledger = SimpleNamespace(
        incarnation=1, snapshot=lambda: SimpleNamespace(pending_request_ids=()),
    )
    first = _row_cache_task(inputs, worker, inputs.prepare())
    monkeypatch.setattr(ww, "_WORKER", worker)
    monkeypatch.setattr(worker, "reap", lambda: None)
    assert ww.reap_native_writebacks() == frozenset()
    assert not worker._step_rows
    assert "unified_kv_writeback_requests" not in inputs.contexts[0].additional_kwargs
    assert first.rows["host-a"] == [10, 11, 12]
    second = _row_cache_task(inputs, worker, inputs.prepare())
    assert second.rows is not first.rows
    worker.close()
    assert not worker._step_rows
    assert second.rows["host-a"] == [10, 11, 12]


@pytest.mark.parametrize("report_pending", [False, True])
def test_native_reap_snapshots_only_when_pending_is_reported(
    monkeypatch, report_pending,
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.v1.unified_kv import writeback_worker as ww

    worker = ww.NativeCopyWorker()
    snapshot = Mock(return_value=SimpleNamespace(pending_request_ids={"req"}))
    worker._ledger = SimpleNamespace(incarnation=1, snapshot=snapshot)
    reap = Mock()
    monkeypatch.setattr(ww, "_WORKER", worker)
    monkeypatch.setattr(worker, "reap", reap)
    pending = ww.reap_native_writebacks(report_pending=report_pending)
    reap.assert_called_once_with()
    assert snapshot.called is report_pending
    assert pending == (frozenset({"req"}) if report_pending else frozenset())


def test_native_row_cache_bind_keeps_only_matching_incarnation(
    writeback_metadata_inputs, monkeypatch,
):
    from types import SimpleNamespace

    from vllm.v1.unified_kv.writeback_worker import NativeCopyWorker

    inputs = writeback_metadata_inputs
    worker = NativeCopyWorker()
    ledger = SimpleNamespace(incarnation=1)
    session = inputs.kwargs["provider"].peer_fetch_session
    session._native_writeback_ledger = ledger
    coordinator = SimpleNamespace(
        _native_writeback_ledger=ledger, _native_writeback_session=session,
    )
    worker._ledger, worker._coordinator = ledger, coordinator
    monkeypatch.setattr(worker, "initialize", lambda *args: None)
    first = _row_cache_task(inputs, worker, inputs.prepare())
    worker.bind_session(session, coordinator, object(), 0)
    assert _row_cache_task(inputs, worker, inputs.prepare()).rows is first.rows
    ledger.incarnation = 2
    worker.bind_session(session, coordinator, object(), 0)
    assert not worker._step_rows
    assert _row_cache_task(inputs, worker, inputs.prepare()).rows is not first.rows


def test_warm_pin_groups_reuse_sorted_sequences_and_preserve_old_api(monkeypatch):
    from vllm.v1.unified_kv import warm_pins as pins

    monkeypatch.setattr(pins, "_PINS", {})
    monkeypatch.setattr(pins, "_BY_GROUP", {})
    monkeypatch.setattr(pins, "_KEYS", {})
    pins.register_warm_pins("a", 1, {0: (4, 2, 4), 1: (7,)})
    pins.register_warm_pins("a", 2, {0: (6,)})
    grouped = pins.warm_pin_groups(0)
    assert grouped == {("a", 1): (2, 4), ("a", 2): (6,)}
    assert pins.warm_pin_groups(0)[("a", 1)] is grouped[("a", 1)]
    assert pins.warm_pin_keys(layer_name="layer", group_idx=0) == frozenset({
        ("a", 1, "layer", 0, 2), ("a", 1, "layer", 0, 4),
        ("a", 2, "layer", 0, 6),
    })
    pins.release_warm_pins("a")
    assert pins.warm_pin_groups(0) == {}
    assert grouped[("a", 1)] == (2, 4)


def test_bound_admission_pipeline_skips_startup_checks(monkeypatch):
    from types import SimpleNamespace

    from vllm.v1.unified_kv import worker_placement as wp

    def unexpected(*args, **kwargs):
        pytest.fail("startup capability or environment check repeated")

    owner = object()
    pipeline = SimpleNamespace(_conserve_mode_logged=True)
    monkeypatch.setattr(wp, "_ADMISSION_PIPELINE", pipeline)
    monkeypatch.setattr(wp, "_ADMISSION_PIPELINE_LRU", owner)
    monkeypatch.setattr(wp, "cpp_worker_lru_module", unexpected)
    monkeypatch.setattr(
        wp, "os", SimpleNamespace(environ=SimpleNamespace(get=unexpected))
    )
    assert wp.get_admission_pipeline(owner) is pipeline
    assert wp.get_conserve_admission_pipeline(owner) is pipeline


@pytest.mark.parametrize("failed", [False, True])
def test_native_ticket_retirement_uses_one_call_and_preserves_failure(failed):
    from types import SimpleNamespace

    from vllm.v1.unified_kv.worker_placement import AdmissionWritebackTicket
    from vllm.v1.unified_kv.writeback_worker import NativeCopyWorker

    calls = []

    def wait_staging_both_readers_done(ticket, timeout_s):
        calls.append("native")
        if failed:
            raise RuntimeError("inputs still in use")

    worker = NativeCopyWorker()
    worker._ledger = SimpleNamespace(incarnation=1)
    worker._native = SimpleNamespace(
        wait_staging_both_readers_done=wait_staging_both_readers_done)
    task = SimpleNamespace(
        ticket=SimpleNamespace(incarnation=1, sequence=2), terminal_consumed=False,
    )
    worker._native_tasks[2] = task
    pipeline = SimpleNamespace(
        _plan_ticket=None, _unpark_writeback=lambda ticket: calls.append("unpark"),
    )
    prepared = SimpleNamespace(admission_plan_discard=None, released=False)
    provider = SimpleNamespace(
        release_after_host_sync=lambda prepared: calls.append("release"),
    )
    ticket = AdmissionWritebackTicket(pipeline, prepared, worker, provider)
    ticket.task = task
    pipeline._plan_ticket = ticket
    prepared.admission_plan_discard = ticket.discard
    if failed:
        with pytest.raises(RuntimeError, match="inputs still in use"):
            ticket.retire(timeout_s=1)
        assert calls == ["native"]
        assert pipeline._plan_ticket is ticket
        assert prepared.admission_plan_discard == ticket.discard
    else:
        ticket.retire(timeout_s=1)
        assert calls == ["native", "unpark", "release"]
        assert pipeline._plan_ticket is None
        assert prepared.admission_plan_discard is None
    assert not task.terminal_consumed
    assert worker._native_tasks[2] is task


def test_padded_token_to_req_is_shared_by_the_layers_of_a_step(monkeypatch):
    from types import SimpleNamespace

    from vllm.models.deepseek_v4.nvidia import flashmla

    context = SimpleNamespace(additional_kwargs={})
    monkeypatch.setattr(flashmla, "get_forward_context", lambda: context)
    token_to_req = torch.tensor([0, 1, 2], dtype=torch.int32)
    padded = flashmla._padded_token_to_req(token_to_req, 5)
    assert padded.tolist() == [0, 1, 2, 0, 0]
    # Another SWA group's buffer holds the step's same map.
    assert flashmla._padded_token_to_req(token_to_req.clone(), 5) is padded
    assert flashmla._padded_token_to_req(token_to_req, 6).tolist() == [
        0, 1, 2, 0, 0, 0
    ]
    # The next step's forward context pads afresh.
    context.additional_kwargs = {}
    assert flashmla._padded_token_to_req(token_to_req, 6) is not padded


@pytest.mark.parametrize("native", [False, True])
def test_early_ready_mark_is_only_kept_for_its_consumer(monkeypatch, native):
    from types import SimpleNamespace

    from vllm.models.deepseek_v4.nvidia import flashmla

    calls = []
    pipeline = SimpleNamespace(mark_inputs_ready=calls.append)
    coordinator = SimpleNamespace(
        _native_writeback_ledger=object() if native else None,
    )
    provider = SimpleNamespace(
        _peer_fetch=SimpleNamespace(ready=True),
        pending_remap_coordinator=lambda: coordinator,
    )
    layer = SimpleNamespace(_remote_staging_provider=provider, prefix="layer")
    config = SimpleNamespace(
        worker_page_placement=True, worker_placement_fast_path=True, conserve_pool=True,
    )
    monkeypatch.setattr(flashmla, "EARLY_INPUTS_READY", True)
    monkeypatch.setattr(flashmla, "get_unified_kv_config", lambda: config)
    monkeypatch.setattr(
        flashmla, "get_conserve_admission_pipeline", lambda lru: pipeline
    )
    flashmla.DeepseekV4FlashMLAAttention._mark_admission_inputs_ready(
        layer, SimpleNamespace(unified_kv_worker_lru=object()),
    )
    assert calls == ([] if native else ["layer"])


@pytest.mark.parametrize("reuse_kwargs", [False, True])
def test_decode_request_padding_and_compression_are_step_cached(
    monkeypatch, reuse_kwargs,
):
    from types import SimpleNamespace

    from vllm.models.deepseek_v4.nvidia import flashmla

    contexts = [SimpleNamespace(additional_kwargs={})]
    monkeypatch.setattr(flashmla, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(flashmla, "get_forward_context", lambda: contexts[0])
    metadata = SimpleNamespace(
        unified_kv_request_ids=("a",), unified_kv_request_generations=(2,),
        unified_kv_prompt_lens=(9,), unified_kv_seq_lens_cpu=(12,),
    )
    first = flashmla._pad_request_sequences(metadata, 2, 4)
    assert first == (("a", None), (2, 0), (3, 0), (12, 0))
    assert flashmla._pad_request_sequences(metadata, 2, 4) is first
    extra = contexts[0].additional_kwargs if reuse_kwargs else {}
    contexts[0] = SimpleNamespace(additional_kwargs=extra)
    assert flashmla._pad_request_sequences(metadata, 2, 4) is not first


@pytest.fixture
def prepared_step_case(writeback_metadata_inputs, monkeypatch):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    from vllm.models.deepseek_v4.nvidia import flashmla
    from vllm.v1.unified_kv import config
    from vllm.v1.unified_kv import worker_placement as wp
    from vllm.v1.unified_kv import writeback_worker as ww

    native = wp.cpp_worker_lru_module()
    if native is None or not hasattr(native, "prepare_writeback_step"):
        pytest.skip("step preparation extension is not built")
    inputs = writeback_metadata_inputs
    context = inputs.contexts[0]
    context.is_profile = False
    context.attn_metadata, context.no_compile_layers = {}, {}
    pipeline = wp.AdmissionPipeline.__new__(wp.AdmissionPipeline)
    pipeline.worker_lru = object()
    pipeline._pending, pipeline._plan_ticket, pipeline._parked = {}, None, {}
    submissions = []

    def submit(*args, **kwargs):
        submissions.append(args)
        return NS(status="accepted", ticket=NS(
            incarnation=1, sequence=len(submissions),
        ))

    pipeline._worker = NS(submit_prepared_writeback=submit)
    provider = inputs.kwargs["provider"]
    ledger = NS(incarnation=1)
    session = provider.peer_fetch_session
    session._native_writeback_ledger = ledger
    coordinator = NS(
        _native_writeback_ledger=ledger, _native_writeback_session=session,
    )
    provider.pending_remap_coordinator = lambda: coordinator
    worker = ww.NativeCopyWorker()
    worker._native, worker._ledger = object(), ledger
    worker._coordinator, worker._lru = coordinator, pipeline.worker_lru
    batch = Mock(wraps=native.prepare_writeback_step)
    monkeypatch.setattr(
        wp, "cpp_worker_lru_module", lambda: NS(prepare_writeback_step=batch),
    )
    monkeypatch.setattr(wp, "get_conserve_admission_pipeline", lambda _: pipeline)
    monkeypatch.setattr(ww, "get_bg_copy_worker", lambda: worker)
    monkeypatch.setattr(wp, "_current_raw_stream", lambda _: 0)
    monkeypatch.setattr(config, "get_unified_kv_config", lambda: NS(
        split_attention_enabled=True, conserve_pool=True,
        worker_page_placement=True, worker_placement_fast_path=True,
    ))
    monkeypatch.setattr(flashmla, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(flashmla, "get_forward_context", lambda: inputs.contexts[0])

    class Layer:
        compress_ratio = 4

        def _resolve_staging_provider(self):
            pass

    monkeypatch.setattr(flashmla, "DeepseekV4FlashMLAAttention", Layer)
    context.attn_metadata["swa"] = NS(
        num_decodes=3, num_prefills=0,
        unified_kv_request_ids=("host-a", None, "host-b"),
        unified_kv_request_generations=(1, 0, 2),
        unified_kv_prompt_lens=(48, 0, 60), unified_kv_seq_lens_cpu=(18, 0, 21),
    )
    layers = []
    for group in (0, 1):
        layer = Layer()
        layer.prefix = f"layer-{group}"
        layer.swa_cache_layer = NS(prefix="swa")
        layer.kv_cache = torch.zeros((3, 4), dtype=torch.uint8)
        layer._remote_staging_provider = provider
        metadata = NS(**vars(inputs.metadata))
        metadata.unified_kv_block_table_cpu = (
            inputs.metadata.unified_kv_block_table_cpu.clone()
        )
        metadata.unified_kv_block_table_gpu = (
            metadata.unified_kv_block_table_cpu.clone()
        )
        metadata.unified_kv_block_table_row_lens = (
            inputs.metadata.unified_kv_block_table_row_lens.clone()
        )
        metadata.unified_kv_group_idx = group
        metadata.unified_kv_worker_lru = pipeline.worker_lru
        metadata.block_size = 16
        context.attn_metadata[layer.prefix] = metadata
        context.no_compile_layers[layer.prefix] = layer
        layers.append(layer)
    context.no_compile_layers["unrelated"] = object()
    wp.prepare_unified_kv_writeback_step()
    entries = context.additional_kwargs["unified_kv_prepared_writeback"][1]
    return NS(inputs=inputs, context=context, layers=layers, entries=entries,
              pipeline=pipeline, worker=worker, batch=batch, submissions=submissions)


def test_step_preparation_batches_distinct_groups_once(prepared_step_case):
    case = prepared_step_case
    assert case.batch.call_count == 1
    assert len(case.inputs.lookups) == 2
    first, second = case.entries.values()
    assert first.shared_rows[0] is not second.shared_rows[0]
    assert first.shared_rows[2] is second.shared_rows[2]
    requests = case.inputs.metadata.unified_kv_mirror_requests
    assert first.shared_rows[0]["host-a"] is requests["host-a"].block_ids[0]
    assert second.shared_rows[0]["host-a"] is requests["host-a"].block_ids[1]
    assert first.request_sequences[2] == (12, 0, 15)


def test_step_prepared_layer_has_no_request_traversal(prepared_step_case, monkeypatch):
    from types import SimpleNamespace as NS

    case = prepared_step_case
    requests = case.inputs.metadata.unified_kv_mirror_requests
    reads = requests.reads
    monkeypatch.setattr(case.pipeline, "_writeback_request_metadata",
                        lambda **_: pytest.fail("per-layer metadata construction"))
    monkeypatch.setattr(case.worker, "_new_ledger_task",
                        lambda *args: pytest.fail("per-layer row construction"))
    for index, entry in enumerate(case.entries.values()):
        prepared = NS(compact_slots=True, staging_cache=entry.persistent_cache,
                      fetch_seq=index+11, staging_slot_base=index*4,
                      staging_slot_count=4, staging_partition=index,
                      admission_plan_discard=None, released=False)
        page_ids = torch.tensor([[index]], dtype=torch.int32)
        kwargs = dict(case.inputs.kwargs)
        kwargs.update(
            metadata=entry.metadata, provider=entry.provider, group_idx=entry.group_idx,
            block_table_cpu=entry.metadata.unified_kv_block_table_cpu,
            block_table_row_lens=entry.metadata.unified_kv_block_table_row_lens,
        )
        ticket = case.pipeline.submit_writeback(
            **kwargs, prepared=prepared, writeback_worker=case.worker,
            persistent_kv_cache=entry.persistent_cache, page_ids=page_ids,
            remote_pages=page_ids, token_to_req=page_ids, is_valid=page_ids,
            layer_name=entry.layer_name, prepared_step=entry,
        )
        # With the async submit the registration lands at join (arm) time.
        ticket._join_pending_submit()
        assert ticket.task.rows is entry.shared_rows[0]
        assert case.submissions[-1][3] == index+11
        assert case.submissions[-1][6] is page_ids
        case.pipeline._plan_ticket = None
    assert requests.reads == reads
    assert len(case.inputs.lookups) == 2
    assert case.batch.call_count == 1


@pytest.mark.parametrize(
    "change", ["pins", "context", "incarnation", "metadata", "reap"]
)
def test_step_preparation_rejects_stale_descriptors(
    prepared_step_case, monkeypatch, change,
):
    from types import SimpleNamespace as NS

    from vllm.v1.unified_kv import warm_pins
    from vllm.v1.unified_kv import worker_placement as wp

    case = prepared_step_case
    entry = next(iter(case.entries.values()))
    metadata = entry.metadata
    if change == "pins":
        monkeypatch.setattr(warm_pins, "_REVISION", entry.pin_revision + 1)
    elif change == "context":
        case.inputs.contexts[0] = NS(additional_kwargs={})
    elif change == "incarnation":
        entry.ledger.incarnation += 1
    elif change == "metadata":
        metadata = NS(**vars(metadata))
    else:
        case.worker.clear_step_cache()
    assert wp.get_prepared_writeback_layer(
        entry.layer_name, metadata, entry.provider, entry.persistent_cache,
    ) is None
    assert entry.shared_rows[0]["host-a"] == [10, 11, 12]


def test_step_preparation_can_defer_to_first_layer(prepared_step_case, monkeypatch):
    from vllm.v1.unified_kv import worker_placement as wp

    case = prepared_step_case
    monkeypatch.setattr(wp, "_LAZY_PREPARE", True)
    wp.prepare_unified_kv_writeback_step()
    token, deferred = case.context.additional_kwargs["unified_kv_prepared_writeback"]
    assert deferred is None
    assert case.batch.call_count == 1
    name, eager = next(iter(case.entries.items()))
    args = (name, eager.metadata, eager.provider, eager.persistent_cache)
    entry = wp.get_prepared_writeback_layer(*args)
    assert entry is not None and entry is not eager
    assert entry.request_sequences == eager.request_sequences
    assert case.batch.call_count == 2
    state = case.context.additional_kwargs["unified_kv_prepared_writeback"]
    assert state[0] is token and set(state[1]) == set(case.entries)
    assert wp.get_prepared_writeback_layer(*args) is entry
    assert case.batch.call_count == 2


@pytest.mark.parametrize("mode", ["profile", "microbatch", "prefill", "not_ready"])
def test_step_preparation_skips_unsupported_forward(prepared_step_case, mode):
    from vllm.v1.unified_kv import worker_placement as wp

    case = prepared_step_case
    if mode == "profile":
        case.context.is_profile = True
    elif mode == "microbatch":
        case.context.attn_metadata = [case.context.attn_metadata]
    elif mode == "prefill":
        case.context.attn_metadata["swa"].num_prefills = 1
    else:
        case.layers[0]._remote_staging_provider.peer_fetch_session.ready = False
    wp.prepare_unified_kv_writeback_step()
    assert "unified_kv_prepared_writeback" not in case.context.additional_kwargs
    assert case.batch.call_count == 1


def test_step_preparation_covers_split_mla_layers(prepared_step_case, monkeypatch):
    from types import SimpleNamespace as NS

    from vllm.v1.unified_kv import staging_registry
    from vllm.v1.unified_kv import worker_placement as wp

    case = prepared_step_case
    context, inputs = case.context, case.inputs
    provider = inputs.kwargs["provider"]
    monkeypatch.setattr(staging_registry, "has_staging_provider", lambda _: True)
    monkeypatch.setattr(staging_registry, "get_staging_provider", lambda _: provider)
    monkeypatch.setattr(wp, "_SPLIT_MLA_WRITEBACK_LAYERS", None)
    for layer in case.layers:
        del context.no_compile_layers[layer.prefix]
        del context.attn_metadata[layer.prefix]
    decoder = NS(_unified_kv_decoder_for=lambda layer: None)
    impl = NS(**vars(decoder), kv_cache_dtype="fp8_ds_mla")
    sequences = (("host-a", None, "host-b"), (1, 0, 2), (48, 0, 60), (18, 0, 21))
    layers, ukvs = {}, {}
    for group in (0, 1):
        name = f"model.layers.{group}.self_attn.attn"
        layers[name] = NS(impl=impl, kv_cache=torch.zeros((3, 4), dtype=torch.uint8))
        table = inputs.metadata.unified_kv_block_table_cpu.clone()
        ukvs[name] = NS(
            num_decodes=3,
            request_ids=sequences[0],
            request_generations=sequences[1],
            prompt_lens=sequences[2],
            seq_lens_cpu=sequences[3],
            worker_lru=case.pipeline.worker_lru,
            group_idx=group,
            unified_kv_mirror_requests=inputs.metadata.unified_kv_mirror_requests,
            unified_kv_row_index_map=inputs.metadata.unified_kv_row_index_map,
            unified_kv_block_table_cpu=table,
            unified_kv_block_table_gpu=table.clone(),
            unified_kv_block_table_row_lens=(
                inputs.metadata.unified_kv_block_table_row_lens.clone()
            ),
        )
        context.no_compile_layers[name] = layers[name]
        context.attn_metadata[name] = NS(unified_kv=ukvs[name], block_size=64)
    # A non-fp8_ds_mla impl never reaches split decode.
    other = NS(impl=NS(**vars(decoder), kv_cache_dtype="auto"))
    context.no_compile_layers["other"] = other
    context.attn_metadata["other"] = NS(unified_kv=ukvs[name], block_size=64)

    wp.prepare_unified_kv_writeback_step()

    entries = context.additional_kwargs["unified_kv_prepared_writeback"][1]
    assert set(entries) == set(layers)
    assert case.batch.call_count == 2
    requests = inputs.metadata.unified_kv_mirror_requests
    for group, (name, entry) in enumerate(entries.items()):
        assert entry.metadata is ukvs[name] and entry.group_idx == group
        assert entry.persistent_cache is layers[name].kv_cache
        assert entry.request_sequences == sequences
        assert entry.shared_rows[0]["host-a"] is requests["host-a"].block_ids[group]
        assert (
            wp.get_prepared_writeback_layer(
                name, ukvs[name], provider, layers[name].kv_cache
            )
            is entry
        )
    name, entry = next(iter(entries.items()))
    prepared = NS(compact_slots=True, staging_cache=entry.persistent_cache,
                  fetch_seq=7, staging_slot_base=0, staging_slot_count=4,
                  staging_partition=0, admission_plan_discard=None, released=False)
    page_ids = torch.tensor([[0]], dtype=torch.int32)
    kwargs = dict(inputs.kwargs)
    kwargs.update(metadata=entry.metadata, group_idx=entry.group_idx)
    ticket = case.pipeline.submit_writeback(
        **kwargs, prepared=prepared, writeback_worker=case.worker,
        persistent_kv_cache=entry.persistent_cache, page_ids=page_ids,
        remote_pages=page_ids, token_to_req=page_ids, is_valid=page_ids,
        layer_name=name, prepared_step=entry,
    )
    # With the async submit the native call lands when the ticket is joined.
    ticket._join_pending_submit()
    assert case.submissions[-1][3] == 7


def test_split_mla_writeback_layer_scan_follows_layout(monkeypatch):
    from types import SimpleNamespace as NS

    from vllm.v1.unified_kv import worker_placement as wp

    def layer(dtype):
        return NS(impl=NS(_unified_kv_decoder_for=lambda _: None, kv_cache_dtype=dtype))

    monkeypatch.setattr(wp, "_SPLIT_MLA_WRITEBACK_LAYERS", None)
    split, other = layer("fp8_ds_mla"), layer("auto")
    layers = {"a": split, "b": other, "c": NS(), "d": object()}
    metadata = {"b": 0, "a": 0, "c": 0, "d": 0}
    scanned = wp._split_mla_writeback_layers(layers, metadata)
    assert scanned == [("a", split)]
    assert wp._split_mla_writeback_layers(layers, dict(metadata)) is scanned
    later = layer("fp8_ds_mla")
    layers["e"] = later
    assert wp._split_mla_writeback_layers(layers, {**metadata, "e": 0}) == [
        ("a", split),
        ("e", later),
    ]


def test_c4a_writeback_layer_scan_follows_layout(monkeypatch):
    from types import SimpleNamespace as NS

    from vllm.v1.unified_kv import worker_placement as wp

    class Attention:
        def __init__(self, ratio, swa):
            self.compress_ratio = ratio
            self.swa_cache_layer = NS(prefix=swa)

    monkeypatch.setattr(wp, "_C4A_WRITEBACK_LAYERS", None)
    c4a, c128a = Attention(4, "swa.a"), Attention(128, "swa.b")
    layers = {"a": c4a, "b": c128a, "swa.a": object()}
    metadata = {"swa.a": 0, "b": 0, "a": 0}
    scanned = wp._c4a_writeback_layers(layers, metadata, Attention)
    assert scanned == [("a", c4a, "swa.a")]
    # A fresh dict with the same layout (the next step) reuses the scan.
    assert wp._c4a_writeback_layers(layers, dict(metadata), Attention) is scanned
    # Added layers, a new metadata layout, or another class rescan.
    later = Attention(4, "swa.c")
    layers["c"] = later
    assert wp._c4a_writeback_layers(layers, metadata, Attention) == scanned
    assert wp._c4a_writeback_layers(layers, {**metadata, "c": 0}, Attention) == [
        ("a", c4a, "swa.a"),
        ("c", later, "swa.c"),
    ]
    assert wp._c4a_writeback_layers(layers, metadata, NS) == []


@pytest.fixture
def parked_writebacks(monkeypatch):
    """Two trailing-layer writebacks parked on staging partitions 0 and 1."""
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    from vllm.v1.unified_kv import worker_placement as wp
    from vllm.v1.unified_kv import writeback_worker as ww

    pipeline = wp.AdmissionPipeline.__new__(wp.AdmissionPipeline)
    pipeline._pending, pipeline._plan_ticket, pipeline._parked = {}, None, {}
    pipeline._retire_deferred, pipeline._worker = False, NS()
    retired = []
    # One batch identity per partition, as if two PP phase batches had parked.
    row_maps = [{"a": 0}, {"b": 0}]
    # Whether a ticket can hand its partition to the claiming stream.
    stream_ordered = NS(enabled=False, retired=[])

    class Ticket:
        def __init__(self, partition, group):
            self.prepared = NS(staging_partition=partition)
            self.task = NS(group_idx=group, row_map=row_maps[partition])

        def retire(self):
            retired.append(self.task.group_idx)
            pipeline._unpark_writeback(self)

        def retire_on_stream(self):
            if not stream_ordered.enabled:
                return False
            stream_ordered.retired.append(self.task.group_idx)
            pipeline._unpark_writeback(self)
            return True

    for partition, group in ((0, 19), (1, 20)):
        pipeline._park_writeback(Ticket(partition, group))
    worker = NS(
        _ledger=object(), _closed=False, _replays_remaps=lambda: False, drain=Mock()
    )
    monkeypatch.setattr(wp, "_ADMISSION_PIPELINE", pipeline)
    monkeypatch.setattr(ww, "get_bg_copy_worker", lambda: worker)
    return NS(
        pipeline=pipeline,
        worker=worker,
        retired=retired,
        row_maps=row_maps,
        stream_ordered=stream_ordered,
    )


def test_steady_boundary_parks_writebacks_until_next_claim(parked_writebacks):
    from vllm.v1.unified_kv import worker_placement as wp

    case = parked_writebacks
    assert wp.drain_admission_pipeline(defer_writeback_retire=True) is True
    assert case.retired == [] and case.pipeline._retire_deferred
    case.worker.drain.assert_not_called()
    assert wp.deferred_writeback_groups() == {19, 20}
    # A fetch waits only for the writebacks reading the partition it claims.
    case.pipeline.retire_staging_partition(1)
    assert case.retired == [20]
    case.worker.drain.assert_not_called()
    assert wp.deferred_writeback_groups() == {19}
    case.pipeline.retire_staging_partition(0)
    assert case.retired == [20, 19]
    assert not case.pipeline._parked
    # A commit or dummy run that must see every patch still waits for all.
    wp.retire_deferred_writebacks()
    assert case.retired == [20, 19] and not case.pipeline._retire_deferred
    case.worker.drain.assert_called_once_with()


def test_staging_reuse_hands_the_wait_to_the_stream(parked_writebacks, monkeypatch):
    from vllm.v1.unified_kv import worker_placement as wp

    case = parked_writebacks
    case.stream_ordered.enabled = True
    wp.drain_admission_pipeline(defer_writeback_retire=True)
    case.pipeline.retire_staging_partition(1)
    assert case.stream_ordered.retired == [20] and case.retired == []
    # A boundary that must see every patch keeps the host wait.
    wp.retire_deferred_writebacks()
    assert case.stream_ordered.retired == [20] and case.retired == [19]
    assert not case.pipeline._parked
    # The kill switch restores the host wait at the reuse point too.
    monkeypatch.setattr(wp, "_STREAM_ORDERED_STAGING_REUSE", False)
    case.pipeline._park_writeback(_ParkedTicket(case, partition=0, group=7))
    case.pipeline.retire_staging_partition(0)
    assert case.retired == [19, 7] and case.stream_ordered.retired == [20]


class _ParkedTicket:
    def __init__(self, case, partition, group):
        from types import SimpleNamespace as NS

        self.case = case
        self.prepared = NS(staging_partition=partition)
        self.task = NS(group_idx=group, row_map=None)

    def retire(self):
        self.case.retired.append(self.task.group_idx)
        self.case.pipeline._unpark_writeback(self)

    def retire_on_stream(self):
        self.case.stream_ordered.retired.append(self.task.group_idx)
        self.case.pipeline._unpark_writeback(self)
        return True


@pytest.mark.parametrize("outcome", ["ordered", "refused", "no_fetch"])
def test_native_ticket_retires_on_the_claiming_stream(monkeypatch, outcome):
    from types import SimpleNamespace

    from vllm.v1.unified_kv import worker_placement as wp
    from vllm.v1.unified_kv.staging import WorkerStagingWorkspace
    from vllm.v1.unified_kv.writeback_worker import NativeCopyWorker

    calls = []

    def order(ticket, stream, timeout_s):
        calls.append(("order", stream))
        return outcome == "ordered"

    monkeypatch.setattr(wp, "_current_raw_stream", lambda device: 77)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    worker = NativeCopyWorker()
    worker._ledger = SimpleNamespace(incarnation=1)
    worker._native = SimpleNamespace(order_staging_reuse_on_stream=order)
    task = SimpleNamespace(
        ticket=SimpleNamespace(incarnation=1, sequence=2), terminal_consumed=False,
    )
    worker._native_tasks[2] = task
    pipeline = SimpleNamespace(
        _plan_ticket=None, _unpark_writeback=lambda ticket: calls.append("unpark"),
    )
    prepared = SimpleNamespace(
        admission_plan_discard=None,
        released=False,
        fetch_seq=None if outcome == "no_fetch" else 5,
    )
    provider = SimpleNamespace(
        arena=WorkerStagingWorkspace.__new__(WorkerStagingWorkspace),
        release_after_current_stream=lambda prepared, stream_ordered_reuse: (
            calls.append(("release", stream_ordered_reuse))
        ),
    )
    ticket = wp.AdmissionWritebackTicket(pipeline, prepared, worker, provider)
    ticket.task = task
    pipeline._plan_ticket = ticket
    prepared.admission_plan_discard = ticket.discard
    ordered = ticket.retire_on_stream(timeout_s=1)
    assert ordered == (outcome == "ordered")
    if outcome == "ordered":
        assert calls == [("order", 77), "unpark", ("release", True)]
        assert pipeline._plan_ticket is None
        assert prepared.admission_plan_discard is None
    else:
        assert calls == ([("order", 77)] if outcome == "refused" else [])
        assert pipeline._plan_ticket is ticket
        assert prepared.admission_plan_discard == ticket.discard
    assert worker._native_tasks[2] is task


def test_deferred_writebacks_report_their_batches(parked_writebacks):
    from vllm.v1.unified_kv import worker_placement as wp

    case = parked_writebacks
    assert wp.deferred_writeback_row_maps() == []
    wp.drain_admission_pipeline(defer_writeback_retire=True)
    row_maps = wp.deferred_writeback_row_maps()
    assert len(row_maps) == 2
    assert all(any(m is r for r in row_maps) for m in case.row_maps)
    next(iter(case.pipeline._parked.values()))[0].task.row_map = None
    assert wp.deferred_writeback_row_maps() is None


def test_writeback_patch_sinks_redirect_only_registered_tables(monkeypatch):
    from vllm.v1.unified_kv import worker_placement as wp

    monkeypatch.setattr(wp, "_WRITEBACK_PATCH_SINKS", {})
    family = torch.zeros((2, 4, 8), dtype=torch.int32)
    family_sink = torch.empty_like(family)
    table, other = family[1], torch.zeros((4, 8), dtype=torch.int32)
    wp.set_writeback_patch_sinks([(table, family_sink[1])])
    assert wp.writeback_patch_target(table) is not table
    assert wp.writeback_patch_target(table).data_ptr() == family_sink[1].data_ptr()
    # Same storage but another view object is not redirected.
    view = family[1]
    assert wp.writeback_patch_target(view) is view
    assert wp.writeback_patch_target(other) is other
    with pytest.raises(ValueError, match="layout"):
        wp.set_writeback_patch_sinks([(table, torch.empty((4, 9), dtype=torch.int32))])
    wp.set_writeback_patch_sinks(())
    assert wp.writeback_patch_target(table) is table


def test_ordinary_boundary_retires_parked_writebacks(parked_writebacks):
    from vllm.v1.unified_kv import worker_placement as wp

    case = parked_writebacks
    assert wp.drain_admission_pipeline() is False
    assert sorted(case.retired) == [19, 20]
    case.worker.drain.assert_called_once_with()


@pytest.mark.parametrize(
    "blocker", ["switch", "pending", "replay", "no_ledger", "nothing_parked"]
)
def test_writeback_retire_deferral_preconditions(
    parked_writebacks, monkeypatch, blocker
):
    from vllm.v1.unified_kv import worker_placement as wp

    case = parked_writebacks
    if blocker == "switch":
        monkeypatch.setattr(wp, "_DEFER_STEP_RETIRE", False)
    elif blocker == "pending":
        case.pipeline._pending[0] = object()
    elif blocker == "replay":
        case.worker._replays_remaps = lambda: True
    elif blocker == "no_ledger":
        case.worker._ledger = None
    else:
        case.pipeline._parked.clear()
    assert not wp._writeback_retire_deferrable()


_STEADY_CHANGES = {
    "steady": {},
    "finished": {"finished_req_ids": {"a"}},
    "new": {"scheduled_new_reqs": [object()]},
    "preempted": {"preempted_req_ids": {"a"}},
    "error": {"request_error_ids": ["a"]},
    "resumed": {"resumed_req_ids": {"a"}},
    "spec": {"scheduled_spec_decode_tokens": {"a": [1]}},
    "drafts": {
        "scheduled_spec_decode_tokens": {"a": [1, 2], "b": [-1, -1]},
        "num_scheduled_tokens": {"a": 3, "b": 3},
    },
    "draft_prefill": {
        "scheduled_spec_decode_tokens": {"a": [1, 2]},
        "num_scheduled_tokens": {"a": 3, "b": 3},
    },
    "unscheduled": {"num_scheduled_tokens": {"a": 1}},
    "prefill": {"num_scheduled_tokens": {"a": 2, "b": 1}},
    "foreign": {"num_scheduled_tokens": {"a": 1, "c": 1}},
}


@pytest.mark.parametrize("change", list(_STEADY_CHANGES))
def test_unified_kv_rows_stable_only_for_pure_decode_of_the_batch(change):
    from types import SimpleNamespace as NS

    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    fields = dict(
        finished_req_ids=set(),
        scheduled_new_reqs=[],
        preempted_req_ids=None,
        request_error_ids=[],
        resumed_req_ids=set(),
        scheduled_spec_decode_tokens={},
        num_scheduled_tokens={"a": 1, "b": 1},
    )
    fields.update(_STEADY_CHANGES[change])
    fields["scheduled_cached_reqs"] = NS(resumed_req_ids=fields.pop("resumed_req_ids"))
    runner = NS(
        speculative_config=None, input_batch=NS(req_id_to_index={"a": 0, "b": 1})
    )
    stable = GPUModelRunner._unified_kv_rows_stable(runner, NS(**fields))
    # A decode with drafts schedules one new token plus each of them.
    assert stable is (change in ("steady", "drafts"))


@pytest.mark.parametrize(
    "scheduled, stable",
    [
        ({"a": 1, "b": 1}, True),
        ({"c": 1, "d": 1}, True),
        ({"c": 1}, False),
        ({"a": 1, "c": 1}, False),
        ({}, False),
    ],
)
def test_unified_kv_rows_stable_follows_the_steps_phase_batch(scheduled, stable):
    from types import SimpleNamespace as NS

    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    phase_a = NS(req_id_to_index={"a": 0, "b": 1})
    phase_b = NS(req_id_to_index={"c": 0, "d": 1})
    runner = NS(
        speculative_config=None,
        input_batch=phase_a,
        _pp_phase_batches=[phase_a, phase_b],
    )
    runner._batch_holding = lambda req_id: GPUModelRunner._batch_holding(runner, req_id)
    output = NS(
        finished_req_ids=set(),
        scheduled_new_reqs=[],
        preempted_req_ids=None,
        request_error_ids=[],
        scheduled_cached_reqs=NS(resumed_req_ids=set()),
        scheduled_spec_decode_tokens={},
        num_scheduled_tokens=scheduled,
    )
    # The other phase batch keeps its rows when this step is all of one batch.
    assert GPUModelRunner._unified_kv_rows_stable(runner, output) is stable


@pytest.mark.parametrize(
    "role, drafter_gid, needs",
    [
        # DeepSeek V4 MTP: the drafter's only cache is in a window group.
        ("consumer", 1, False),
        ("consumer", 0, True),
        ("consumer", 2, True),
        ("consumer", -1, True),
        ("producer", 1, True),
    ],
)
def test_drafter_drains_admission_only_when_it_reads_patched_tables(
    monkeypatch, role, drafter_gid, needs
):
    from types import SimpleNamespace as NS

    import vllm.v1.unified_kv.config as config_mod
    from vllm.v1.kv_cache_interface import (
        KVCacheConfig,
        KVCacheGroupSpec,
        MLAAttentionSpec,
        SlidingWindowMLASpec,
        UniformTypeKVCacheSpecs,
    )
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    common = dict(block_size=64, num_kv_heads=1, head_size=512, dtype=torch.uint8)
    c4a = MLAAttentionSpec(**common, compress_ratio=4, model_version="deepseek_v4")
    window = SlidingWindowMLASpec(
        **common, sliding_window=128, model_version="deepseek_v4"
    )
    mixed = UniformTypeKVCacheSpecs(
        block_size=64, kv_cache_specs={"l4.attn": c4a, "l5.attn.swa_cache": window}
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["l2.attn"], c4a),
            KVCacheGroupSpec(["l3.attn.swa_cache", "l5.attn.swa_cache"], window),
            KVCacheGroupSpec(["l4.attn", "l5.attn.swa_cache"], mixed),
        ],
    )
    monkeypatch.setattr(config_mod, "get_unified_kv_config", lambda: NS(role=role))
    runner = NS(kv_cache_config=kv_cache_config, drafter=NS(kv_cache_gid=drafter_gid))
    assert GPUModelRunner._drafter_needs_admission_drain(runner) is needs
    # Cached per KV cache config.
    assert GPUModelRunner._drafter_needs_admission_drain(runner) is needs


@pytest.mark.parametrize(
    "groups, copies, retires",
    [(set(), True, False), ({3}, False, False), ({3}, True, True), (None, True, True)],
)
def test_deferred_writebacks_retire_before_a_commit_of_their_rows(
    monkeypatch, groups, copies, retires
):
    from types import SimpleNamespace as NS

    from vllm.v1.unified_kv import worker_placement as wp
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    calls, queries = [], []
    monkeypatch.setattr(wp, "deferred_writeback_groups", lambda: groups)
    monkeypatch.setattr(wp, "retire_deferred_writebacks", lambda: calls.append(1))

    def commit_copies_rows(group_indices, num_reqs):
        queries.append((group_indices, num_reqs))
        return copies

    block_table = NS(commit_copies_rows=commit_copies_rows)
    runner = NS(input_batch=NS(block_table=block_table, num_reqs=2))
    GPUModelRunner._retire_writebacks_before_commit(runner)
    assert bool(calls) is retires
    assert queries == ([] if groups == set() else [(groups, 2)])


@pytest.mark.parametrize(
    "owners, retires",
    [([], False), (["other"], False), (["current"], True), (None, True)],
)
def test_phase_batch_commit_waits_only_for_its_own_writebacks(
    monkeypatch, owners, retires
):
    from types import SimpleNamespace as NS

    from vllm.v1.unified_kv import worker_placement as wp
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    current, other = {"c": 0}, {"a": 0}
    batches = {"current": current, "other": other}
    row_maps = None if owners is None else [batches[name] for name in owners]
    calls = []
    monkeypatch.setattr(wp, "deferred_writeback_row_maps", lambda: row_maps)
    monkeypatch.setattr(wp, "retire_deferred_writebacks", lambda: calls.append(1))
    runner = NS(
        input_batch=NS(req_id_to_index=current),
        _pp_phase_batches=[NS(req_id_to_index=other), NS(req_id_to_index=current)],
    )
    # Every phase-batch commit copies all rows, so only ownership decides.
    GPUModelRunner._retire_writebacks_before_commit(runner)
    assert bool(calls) is retires
