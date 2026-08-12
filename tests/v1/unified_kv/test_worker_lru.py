# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.unified_kv.worker_lru import (
    WorkerKVLRU,
    WorkerLRUKey,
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
