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


# --------------------------------------------------------------------------
# Hot (heat-score) replacement policy
# --------------------------------------------------------------------------

_HOT_KEY = dict(request_id="r0", request_generation=0, layer_name="L", group_idx=0)
# Pages 0-4 and the protected tail page 9 resident; 5-8 remote.
_HOT_ROW = [10, 11, 12, 13, 14, -1, -1, -1, -1, 19]


def _hot_lru(**policy) -> WorkerKVLRU:
    lru = WorkerKVLRU(protected_sink_pages=0, eviction_policy="hot", **policy)
    lru.sync_row(
        **_HOT_KEY,
        block_row=list(_HOT_ROW),
        prompt_len=16 * len(_HOT_ROW),
        tokens_per_page=16,
        access_step=1,
    )
    return lru


def _hot_plan(lru, *, selected, counts, misses, step, pinned=()):
    return lru.plan(
        **_HOT_KEY,
        miss_page_ids=misses,
        selected_page_ids=selected,
        selected_token_counts=counts,
        pinned_page_ids=pinned,
        access_step=step,
    )


def _pairs(remaps):
    return [
        (
            r.victim_logical_page_id,
            r.logical_page_id,
            r.target_block_id,
            r.victim_selected,
        )
        for r in remaps
    ]


def test_hot_heat_decays_lazily_and_counts_each_step_once():
    lru = _hot_lru(hot_max_swaps=0, hot_threshold_mode="none")
    state = lru._states[WorkerLRUKey("r0", 0, "L", 0)]
    _hot_plan(lru, selected=[2, 5], counts=[3, 1], misses=[], step=20)
    assert state.heat == {2: 3.0, 5: 1.0}
    assert state.clock == 1

    # A re-plan of the same step (discard + retry) must not add again.
    _hot_plan(lru, selected=[2, 5], counts=[7, 7], misses=[], step=20)
    assert state.heat == {2: 3.0, 5: 1.0}
    assert state.clock == 1

    _hot_plan(lru, selected=[2], counts=[2], misses=[], step=21)
    assert state.heat[2] == 3.0 * 0.7 + 2.0
    assert state.heat_clock == {2: 2, 5: 1}
    assert lru._heat(state, 5) == 0.7
    # Pages outside the prompt carry no heat.
    _hot_plan(lru, selected=[12], counts=[5], misses=[], step=22)
    assert 12 not in state.heat


def test_hot_swaps_hottest_misses_for_coldest_residents_up_to_cap():
    lru = _hot_lru(hot_max_swaps=2, hot_threshold_mode="none")
    remaps, fallback = _hot_plan(
        lru, selected=[0, 5, 6, 7], counts=[1, 8, 4, 2], misses=[5, 6, 7], step=5
    )
    # Unselected residents 1-4 (heat 0) go first, lowest page first.
    assert _pairs(remaps) == [(1, 5, 11, False), (2, 6, 12, False)]
    assert fallback == [7]


def test_hot_unlimited_swaps_stop_when_incoming_is_not_hotter():
    lru = _hot_lru(hot_max_swaps=0, hot_threshold_mode="none")
    # Every resident page carries heat 2; incoming 3, 2, 1.
    _hot_plan(lru, selected=[0, 1, 2, 3, 4], counts=[2] * 5, misses=[], step=5)
    remaps, fallback = _hot_plan(
        lru,
        selected=[0, 1, 2, 3, 4, 5, 6, 7],
        counts=[0, 0, 0, 0, 0, 3, 2, 1],
        misses=[5, 6, 7],
        step=6,
    )
    # Residents decayed to 1.4: page 5 (3) and 6 (2) win, 7 (1) does not.
    assert [(r.victim_logical_page_id, r.logical_page_id) for r in remaps] == [
        (0, 5),
        (1, 6),
    ]
    assert all(r.victim_selected for r in remaps)
    assert fallback == [7]


def test_hot_relative_threshold_adds_hysteresis():
    lru = _hot_lru(hot_max_swaps=0, hot_threshold_mode="relative", hot_threshold=2.0)
    _hot_plan(lru, selected=[0, 1, 2, 3, 4], counts=[1] * 5, misses=[], step=5)
    # Residents decay to 0.7; incoming 2 passes (>= 1.4), 1 does not.
    remaps, _ = _hot_plan(lru, selected=[5, 6], counts=[2, 1], misses=[5, 6], step=6)
    assert [r.logical_page_id for r in remaps] == [5]


def test_hot_absolute_threshold_requires_minimum_incoming_heat():
    lru = _hot_lru(hot_max_swaps=0, hot_threshold_mode="absolute", hot_threshold=3.0)
    remaps, fallback = _hot_plan(
        lru, selected=[5, 6, 7], counts=[4, 3, 2], misses=[5, 6, 7], step=5
    )
    assert [r.logical_page_id for r in remaps] == [5, 6]
    assert fallback == [7]


def test_hot_evict_selected_switch():
    for evict_selected, expected in ((False, []), (True, [(0, 5, 10, True)])):
        lru = _hot_lru(
            hot_max_swaps=1,
            hot_threshold_mode="none",
            hot_evict_selected=evict_selected,
        )
        remaps, _ = _hot_plan(
            lru,
            selected=[0, 1, 2, 3, 4, 5],
            counts=[1, 2, 2, 2, 2, 5],
            misses=[5],
            step=5,
        )
        assert _pairs(remaps) == expected


def test_hot_excludes_pinned_and_protected_pages_on_both_sides():
    lru = _hot_lru(hot_max_swaps=0, hot_threshold_mode="none")
    remaps, fallback = _hot_plan(
        lru,
        selected=[5, 6, 9],
        counts=[4, 4, 1],
        misses=[5, 6, 6, 12],
        pinned=[6, 1, 2],
        step=5,
    )
    # Victims skip pinned 1/2 and protected tail 9; incoming skips pinned 6
    # and out-of-prompt 12. The duplicate pinned miss is reported once.
    assert [(r.victim_logical_page_id, r.logical_page_id) for r in remaps] == [(0, 5)]
    assert fallback == [6, 12]
    lru = _hot_lru(hot_max_swaps=0, hot_threshold_mode="none")
    remaps, _ = _hot_plan(
        lru, selected=[5], counts=[4], misses=[5], pinned=[0, 1, 2, 3, 4], step=5
    )
    assert remaps == []


def test_hot_commit_keeps_heat_for_victim_and_incoming():
    lru = _hot_lru(hot_max_swaps=1, hot_threshold_mode="none")
    remaps, _ = _hot_plan(lru, selected=[1, 5], counts=[1, 3], misses=[5], step=5)
    assert _pairs(remaps) == [(0, 5, 10, False)]
    lru.commit(remaps, access_step=5)
    state = lru._states[WorkerLRUKey("r0", 0, "L", 0)]
    assert state.logical_to_block[5] == 10 and 0 not in state.logical_to_block
    assert state.heat == {1: 1.0, 5: 3.0}


def test_hot_validates_counts_and_policy():
    lru = _hot_lru()
    assert lru.wants_token_counts()
    assert not WorkerKVLRU().wants_token_counts()
    with pytest.raises(ValueError, match="selected_token_counts"):
        _hot_plan(lru, selected=[1, 2], counts=[1], misses=[], step=5)
    for bad in (
        dict(eviction_policy="lfu"),
        dict(eviction_policy="hot", hot_decay=1.0),
        dict(eviction_policy="hot", hot_max_swaps=-1),
        dict(eviction_policy="hot", hot_threshold_mode="ratio"),
        dict(eviction_policy="hot", hot_threshold=0.5),
        dict(eviction_policy="hot", hot_threshold_mode="absolute", hot_threshold=0.0),
    ):
        with pytest.raises(ValueError):
            WorkerKVLRU(**bad)


def test_hot_missing_counts_default_to_one_token_per_page():
    lru = _hot_lru(hot_max_swaps=0, hot_threshold_mode="none")
    _hot_plan(lru, selected=[2, 6], counts=None, misses=[], step=5)
    assert lru._states[WorkerLRUKey("r0", 0, "L", 0)].heat == {2: 1.0, 6: 1.0}
