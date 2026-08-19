# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import random

import pytest

from vllm.v1.unified_kv.worker_lru import (
    WorkerKVLRU,
    WorkerLRUKey,
    WorkerLRURemap,
)

pytestmark = pytest.mark.cpu_test


def _lru() -> WorkerKVLRU:
    return WorkerKVLRU(protected_sink_pages=1)


def _sync(lru: WorkerKVLRU, row: list[int]) -> None:
    lru.sync_row(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        block_row=row,
        prompt_len=64,
        tokens_per_page=16,
        access_step=1,
    )


def test_sync_row_excludes_remote_sentinel_and_tracks_protected_pages():
    lru = _lru()
    state = lru.sync_row(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        block_row=[10, -1, 12, 13],
        prompt_len=64,
        tokens_per_page=16,
        access_step=7,
    )

    assert state.key == WorkerLRUKey("r0", 3, "layer.0", 2)
    assert state.logical_to_block == {0: 10, 2: 12, 3: 13}
    assert state.protected_pages == {0, 3}
    assert state.frequency == {0: 0, 2: 0, 3: 0}


def test_touch_updates_recency_and_frequency_only_for_resident_pages():
    lru = _lru()
    _sync(lru, [10, -1, 12, 13])

    lru.touch(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        logical_page_ids=[0, 1, 2, 2],
        access_step=9,
    )
    state = lru._states[WorkerLRUKey("r0", 3, "layer.0", 2)]

    assert state.last_access_step == {0: 9, 2: 9, 3: 1}
    assert state.frequency == {0: 1, 2: 2, 3: 0}


def test_plan_excludes_selected_protected_and_pinned_pages():
    lru = _lru()
    _sync(lru, [10, -1, 12, 13, 14])

    remaps, fallback = lru.plan(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        miss_page_ids=[1],
        selected_page_ids=[2],
        pinned_page_ids=[4],
        access_step=10,
    )

    assert remaps == []
    assert fallback == [1]


def test_plan_and_commit_use_deterministic_lru_tie_breaking():
    lru = _lru()
    _sync(lru, [10, -1, 12, 13])
    lru.touch(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        logical_page_ids=[2],
        access_step=5,
    )

    remaps, fallback = lru.plan(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        miss_page_ids=[1],
        selected_page_ids=[1],
        access_step=10,
    )

    assert fallback == []
    assert len(remaps) == 1
    assert remaps[0].victim_logical_page_id == 2
    assert remaps[0].logical_page_id == 1
    assert remaps[0].target_block_id == 12

    lru.commit(remaps, access_step=10)
    state = lru._states[WorkerLRUKey("r0", 3, "layer.0", 2)]
    assert state.logical_to_block == {0: 10, 1: 12, 3: 13}
    assert state.version == 1


def test_generation_scoped_cleanup_prevents_cross_request_state_leaks():
    lru = _lru()
    _sync(lru, [10, -1, 12, 13])
    lru.sync_row(
        request_id="r0",
        request_generation=4,
        layer_name="layer.0",
        group_idx=2,
        block_row=[20, -1, 22, 23],
        prompt_len=64,
        tokens_per_page=16,
        access_step=1,
    )

    lru.clear_request("r0", request_generation=3)

    assert WorkerLRUKey("r0", 3, "layer.0", 2) not in lru._states
    assert WorkerLRUKey("r0", 4, "layer.0", 2) in lru._states


def test_plan_refreshes_recency_for_already_resident_miss():
    lru = _lru()
    _sync(lru, [10, -1, 12, 13])

    remaps, fallback = lru.plan(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        miss_page_ids=[2],
        selected_page_ids=[],
        access_step=11,
    )

    assert remaps == []
    assert fallback == []
    state = lru._states[WorkerLRUKey("r0", 3, "layer.0", 2)]
    assert state.last_access_step[2] == 11
    assert state.frequency[2] == 1


def test_plan_consumes_distinct_victims_for_multiple_misses():
    lru = WorkerKVLRU(protected_sink_pages=0)
    lru.sync_row(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        block_row=[10, -1, -1, 12, 13],
        prompt_len=80,
        tokens_per_page=16,
        access_step=1,
    )
    lru.touch(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        logical_page_ids=[3],
        access_step=5,
    )

    remaps, fallback = lru.plan(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        miss_page_ids=[1, 2],
        selected_page_ids=[4],
        access_step=10,
    )

    assert fallback == []
    # Page 0 was never touched, page 3 was; victims come out coldest first
    # and are never reused within one plan.
    assert [(r.victim_logical_page_id, r.logical_page_id) for r in remaps] == [
        (0, 1),
        (3, 2),
    ]
    assert [r.target_block_id for r in remaps] == [10, 12]


def test_plan_keeps_out_of_range_and_protected_misses_transient():
    lru = _lru()
    _sync(lru, [-1, -1, 12, 13])

    remaps, fallback = lru.plan(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        miss_page_ids=[-1, 0, 7, 1],
        selected_page_ids=[1],
        access_step=10,
    )

    # -1 and 7 are out of range, 0 is a non-resident protected sink page:
    # all stay transient. Page 1 takes the sole eligible victim (page 2;
    # page 3 is protected as the last prompt page).
    assert [(r.victim_logical_page_id, r.logical_page_id) for r in remaps] == [(2, 1)]
    assert fallback == [-1, 0, 7]


def test_plan_never_victimizes_decode_growth_pages():
    # prompt_len=80 -> five prompt pages (0-4); pages 5-6 are decode growth.
    lru = WorkerKVLRU(protected_sink_pages=0)
    lru.sync_row(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        block_row=[10, -1, -1, 12, 13, 14, 15],
        prompt_len=80,
        tokens_per_page=16,
        access_step=1,
    )

    remaps, fallback = lru.plan(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        miss_page_ids=[1, 2],
        selected_page_ids=[0],
        access_step=10,
    )

    # Page 3 is the only eligible victim: page 0 is selected, page 4 is
    # protected as the newest prompt page, pages 5/6 are decode-only and must
    # never be victimized. The second miss stays transient instead.
    assert [(r.victim_logical_page_id, r.logical_page_id) for r in remaps] == [(3, 1)]
    assert fallback == [2]


def test_sync_row_skips_reconciliation_when_row_is_unchanged():
    lru = _lru()
    _sync(lru, [10, -1, 12, 13])
    key = WorkerLRUKey("r0", 3, "layer.0", 2)
    state = lru._states[key]
    # Simulate an external mutation a full resync would otherwise undo.
    state.logical_to_block.pop(2)

    lru.sync_row(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        block_row=[10, -1, 12, 13],
        prompt_len=64,
        tokens_per_page=16,
        access_step=99,
    )
    assert 2 not in state.logical_to_block

    # A changed row must still trigger the full reconciliation.
    lru.sync_row(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        block_row=[10, -1, 12, 15],
        prompt_len=64,
        tokens_per_page=16,
        access_step=100,
    )
    assert state.logical_to_block == {0: 10, 2: 12, 3: 15}


def test_sync_row_resyncs_when_prompt_len_changes():
    lru = _lru()
    _sync(lru, [10, -1, 12, 13])
    key = WorkerLRUKey("r0", 3, "layer.0", 2)
    state = lru._states[key]
    state.logical_to_block.pop(2)

    lru.sync_row(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        block_row=[10, -1, 12, 13],
        prompt_len=32,
        tokens_per_page=16,
        access_step=99,
    )

    assert state.logical_to_block == {0: 10, 2: 12, 3: 13}
    assert state.prompt_logical_pages == 2
    assert state.protected_pages == {0, 1}


def test_commit_keeps_row_snapshot_coherent_for_skip():
    lru = _lru()
    _sync(lru, [10, -1, 12, 13])
    key = WorkerLRUKey("r0", 3, "layer.0", 2)
    state = lru._states[key]

    remaps, _ = lru.plan(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        miss_page_ids=[1],
        selected_page_ids=[1],
        access_step=10,
    )
    lru.commit(remaps, access_step=10)
    # The block-table patch mirrors victim -> -1, installed -> target.
    assert state.row_snapshot == [10, 12, -1, 13]

    # An unchanged (already patched) row keeps the skip path coherent: a
    # synthetic mutation survives the next sync, proving no rebuild ran.
    state.logical_to_block.pop(3)
    lru.sync_row(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        block_row=[10, 12, -1, 13],
        prompt_len=64,
        tokens_per_page=16,
        access_step=11,
    )
    assert 3 not in state.logical_to_block
    assert state.logical_to_block[1] == 12


def test_commit_invalidates_snapshot_on_out_of_bounds_remap():
    lru = _lru()
    _sync(lru, [10, -1, 12, 13])
    key = WorkerLRUKey("r0", 3, "layer.0", 2)
    state = lru._states[key]

    lru.commit(
        [
            WorkerLRURemap(
                request_id="r0",
                request_generation=3,
                layer_name="layer.0",
                group_idx=2,
                victim_logical_page_id=2,
                logical_page_id=99,
                target_block_id=12,
            )
        ],
        access_step=10,
    )

    assert state.row_snapshot is None


def _reference_plan(
    *,
    logical_to_block: dict[int, int],
    last_access: dict[int, int],
    frequency: dict[int, int],
    protected: set[int],
    prompt_pages: int,
    miss_page_ids: list[int],
    selected_page_ids: list[int],
    pinned_page_ids: list[int],
    access_step: int,
) -> tuple[list[tuple[int, int, int]], list[int]]:
    """The original O(misses x residents) victim selection, kept verbatim as
    the equivalence oracle for the sorted-candidates implementation."""
    logical_to_block = dict(logical_to_block)
    last_access = dict(last_access)
    frequency = dict(frequency)
    selected = set(selected_page_ids)
    pinned = set(pinned_page_ids)
    used_victims: set[int] = set()
    remaps: list[tuple[int, int, int]] = []
    fallback: list[int] = []
    for page_id in miss_page_ids:
        if page_id in logical_to_block:
            last_access[page_id] = access_step
            frequency[page_id] = frequency.get(page_id, 0) + 1
            continue
        if page_id in pinned:
            # Pending-transaction pages are never re-planned as incoming.
            if page_id not in fallback:
                fallback.append(page_id)
            continue
        if page_id < 0 or page_id >= prompt_pages or page_id in protected:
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
        remaps.append((victim_page, page_id, target_block_id))
        used_victims.add(victim_page)
        logical_to_block.pop(victim_page)
        logical_to_block[page_id] = target_block_id
        selected.add(page_id)
        last_access.pop(victim_page, None)
        frequency.pop(victim_page, None)
        last_access[page_id] = access_step
        frequency[page_id] = 1
    return remaps, fallback


@pytest.mark.parametrize("seed", range(20))
def test_plan_matches_reference_victim_selection(seed: int):
    rng = random.Random(seed)
    num_pages = rng.randint(2, 24)
    row = [
        rng.randint(100, 200) if rng.random() < 0.7 else -1 for _ in range(num_pages)
    ]
    lru = WorkerKVLRU(protected_sink_pages=rng.randint(0, 3))
    prompt_len = num_pages * 16
    lru.sync_row(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        block_row=row,
        prompt_len=prompt_len,
        tokens_per_page=16,
        access_step=1,
    )
    key = WorkerLRUKey("r0", 3, "layer.0", 2)
    state = lru._states[key]
    # Random touch history, including repeated touches.
    for step in range(rng.randint(0, 6)):
        lru.touch(
            request_id="r0",
            request_generation=3,
            layer_name="layer.0",
            group_idx=2,
            logical_page_ids=[
                rng.randrange(num_pages) for _ in range(rng.randint(0, 8))
            ],
            access_step=2 + step,
        )
    resident = sorted(state.logical_to_block)
    all_pages = list(range(num_pages))
    rng.shuffle(all_pages)
    misses = all_pages[: rng.randint(0, num_pages)]
    # Bias misses toward resident pages to exercise the recency-refresh
    # branch and its interaction with later victim picks.
    misses += [page for page in resident if rng.random() < 0.5]
    selected = [page for page in resident if rng.random() < 0.4]
    pinned = [page for page in resident if rng.random() < 0.2]

    expected_remaps, expected_fallback = _reference_plan(
        logical_to_block=state.logical_to_block,
        last_access=state.last_access_step,
        frequency=state.frequency,
        protected=state.protected_pages,
        prompt_pages=state.prompt_logical_pages,
        miss_page_ids=misses,
        selected_page_ids=selected,
        pinned_page_ids=pinned,
        access_step=50,
    )

    remaps, fallback = lru.plan(
        request_id="r0",
        request_generation=3,
        layer_name="layer.0",
        group_idx=2,
        miss_page_ids=misses,
        selected_page_ids=selected,
        pinned_page_ids=pinned,
        access_step=50,
    )

    assert [
        (r.victim_logical_page_id, r.logical_page_id, r.target_block_id) for r in remaps
    ] == expected_remaps
    assert fallback == expected_fallback
