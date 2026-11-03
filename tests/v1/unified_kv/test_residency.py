# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.unified_kv.residency import (
    REMOTE_PAGE_BLOCK_ID,
    PageResidencyState,
    ResidencyKey,
    ResidencyRecord,
    ResidencyStateStore,
    ResidencyTransitionError,
    build_page_residency,
)

pytestmark = pytest.mark.cpu_test


def test_remote_page_block_id_is_not_valid_block_zero():
    assert REMOTE_PAGE_BLOCK_ID == -1
    assert REMOTE_PAGE_BLOCK_ID != 0


def test_build_page_residency_marks_local_and_remote_pages():
    entries = build_page_residency(
        5,
        {0: 10, 3: 12},
        remote_owner_rank=7,
        scores=[0.1, 0.2, 0.3, 0.4, 0.5],
    )

    assert [entry.logical_page_id for entry in entries] == [0, 1, 2, 3, 4]
    assert [entry.state for entry in entries] == [
        PageResidencyState.LOCAL_READY,
        PageResidencyState.REMOTE,
        PageResidencyState.REMOTE,
        PageResidencyState.LOCAL_READY,
        PageResidencyState.REMOTE,
    ]
    assert [entry.local_block_id for entry in entries] == [
        10,
        None,
        None,
        12,
        None,
    ]
    assert [entry.block_id_or_remote for entry in entries] == [
        10,
        REMOTE_PAGE_BLOCK_ID,
        REMOTE_PAGE_BLOCK_ID,
        12,
        REMOTE_PAGE_BLOCK_ID,
    ]
    assert all(entry.remote_owner_rank == 7 for entry in entries)
    assert entries[4].score == 0.5


def test_remote_pages_do_not_carry_releasable_local_blocks():
    entries = build_page_residency(3, {1: 42})

    remote_entries = [
        entry for entry in entries if entry.state == PageResidencyState.REMOTE
    ]
    assert remote_entries
    assert all(entry.local_block_id is None for entry in remote_entries)
    assert all(
        entry.block_id_or_remote == REMOTE_PAGE_BLOCK_ID for entry in remote_entries
    )


def test_local_block_id_must_not_use_remote_sentinel():
    with pytest.raises(ValueError, match="remote sentinel"):
        build_page_residency(2, {0: REMOTE_PAGE_BLOCK_ID})


def test_negative_page_count_builds_empty_residency():
    assert build_page_residency(-1, {}) == []


def _key(page=0):
    return ResidencyKey(namespace_id=1, request_id="r0", logical_page_id=page)


def test_state_store_enforces_payload_invariants_and_versions():
    store = ResidencyStateStore()
    key = _key()
    assert store.ensure_remote(key).version == 0

    fetching = store.transition(
        key,
        PageResidencyState.REMOTE,
        PageResidencyState.FETCHING,
        staging_slot=3,
        fetch_epoch=7,
    )
    assert fetching.version == 1
    assert fetching.local_block_id is None
    assert fetching.staging_slot == 3
    assert fetching.fetch_epoch == 7

    staged = store.transition(
        key,
        PageResidencyState.FETCHING,
        PageResidencyState.STAGED,
        expected_epoch=7,
    )
    assert staged.version == 2
    assert staged.staging_slot == 3
    remote = store.transition(
        key,
        PageResidencyState.STAGED,
        PageResidencyState.REMOTE,
        expected_epoch=7,
    )
    assert remote.version == 3
    assert remote.local_block_id is None
    assert remote.staging_slot is None
    assert remote.fetch_epoch is None


def test_state_store_rejects_illegal_and_stale_transitions():
    store = ResidencyStateStore()
    key = _key()
    store.initialize_local(key, 11)

    with pytest.raises(ResidencyTransitionError, match="illegal"):
        store.transition(key, PageResidencyState.LOCAL_READY, PageResidencyState.REMOTE)
    store.transition(key, PageResidencyState.LOCAL_READY, PageResidencyState.EVICTING)
    with pytest.raises(ResidencyTransitionError, match="stale"):
        store.transition(
            key,
            PageResidencyState.EVICTING,
            PageResidencyState.REMOTE,
            expected_epoch=1,
        )


def test_state_store_transition_many_rolls_back_atomically():
    store = ResidencyStateStore()
    first, second = _key(0), _key(1)
    store.ensure_remote(first)
    store.ensure_remote(second)
    before = store.snapshot()

    with pytest.raises(ResidencyTransitionError):
        store.transition_many(
            [
                {
                    "key": first,
                    "expected_state": PageResidencyState.REMOTE,
                    "target_state": PageResidencyState.FETCHING,
                    "staging_slot": 0,
                    "fetch_epoch": 5,
                },
                {
                    "key": second,
                    "expected_state": PageResidencyState.LOCAL_READY,
                    "target_state": PageResidencyState.REMOTE,
                },
            ]
        )
    assert store.snapshot() == before
    assert store.trace(first) == (before[first],)


def test_state_store_snapshots_are_request_ordered_and_discardable():
    store = ResidencyStateStore()
    store.initialize_local(_key(2), 12)
    store.ensure_remote(_key(0))
    store.ensure_remote(ResidencyKey(2, "r0", 1))

    snapshot = store.snapshot_request(1, "r0")
    assert [record.key.logical_page_id for record in snapshot] == [0, 2]
    assert store.discard_request(1, "r0") == 2
    assert store.snapshot_request(1, "r0") == ()


def test_residency_record_rejects_invalid_payload():
    with pytest.raises(ValueError, match="staging_slot"):
        ResidencyRecord(key=_key(), state=PageResidencyState.FETCHING)
    with pytest.raises(ValueError, match="local_block_id"):
        ResidencyRecord(key=_key(), state=PageResidencyState.LOCAL_READY)


def test_staged_page_can_be_promoted_with_epoch_compare_and_swap():
    store = ResidencyStateStore()
    key = _key()
    store.ensure_remote(key)
    store.transition(
        key,
        PageResidencyState.REMOTE,
        PageResidencyState.FETCHING,
        staging_slot=2,
        fetch_epoch=9,
    )
    store.transition(
        key,
        PageResidencyState.FETCHING,
        PageResidencyState.STAGED,
        expected_epoch=9,
    )
    promoted = store.transition(
        key,
        PageResidencyState.STAGED,
        PageResidencyState.LOCAL_READY,
        expected_epoch=9,
        local_block_id=12,
    )
    assert promoted.local_block_id == 12
    assert promoted.staging_slot is None
    assert promoted.fetch_epoch is None


def test_initialize_absent_pages_matches_per_page_creation():
    bulk = ResidencyStateStore()
    single = ResidencyStateStore()
    single.ensure_remote(_key(0), reason="r")
    single.initialize_local(_key(1), 11, reason="l")
    single.ensure_remote(_key(2), reason="r")

    existing = bulk.initialize_absent_pages(
        1,
        "r0",
        [REMOTE_PAGE_BLOCK_ID, 11, REMOTE_PAGE_BLOCK_ID],
        remote_reason="r",
        local_reason="l",
    )

    assert existing == []
    assert bulk.snapshot() == single.snapshot()
    assert bulk.trace(_key(1)) == single.trace(_key(1))


def test_initialize_absent_pages_leaves_existing_pages_to_the_caller():
    store = ResidencyStateStore()
    store.initialize_local(_key(1), 11)

    existing = store.initialize_absent_pages(
        1, "r0", [12, REMOTE_PAGE_BLOCK_ID], start_page=1
    )

    assert existing == [1]
    assert store.snapshot(_key(1)).local_block_id == 11
    assert store.snapshot(_key(2)).state == PageResidencyState.REMOTE


def test_request_index_isolates_requests_and_namespaces():
    store = ResidencyStateStore()
    store.initialize_absent_pages(1, "r0", [REMOTE_PAGE_BLOCK_ID, 3])
    store.initialize_absent_pages(1, "r1", [4])
    store.initialize_absent_pages(2, "r0", [5])

    assert store.discard_request(1, "r0") == 2
    assert store.snapshot_request(1, "r0") == ()
    assert store.discard_request(1, "r0") == 0
    assert [r.local_block_id for r in store.snapshot_request(1, "r1")] == [4]
    assert [r.local_block_id for r in store.snapshot_request(2, "r0")] == [5]


def test_disabled_history_keeps_records_but_not_trace():
    store = ResidencyStateStore(record_history=False)
    store.ensure_remote(_key())
    store.transition(
        _key(),
        PageResidencyState.REMOTE,
        PageResidencyState.LOCAL_READY,
        local_block_id=3,
    )

    assert store.snapshot(_key()).state == PageResidencyState.LOCAL_READY
    assert store.trace(_key()) == ()


def _lazy_and_eager():
    # Without history, large batches are kept as lazily built initial records.
    return ResidencyStateStore(record_history=False), ResidencyStateStore()


def test_lazy_initial_pages_match_eager_records():
    lazy, eager = _lazy_and_eager()
    block_ids = [REMOTE_PAGE_BLOCK_ID if page % 3 else 100 + page for page in range(80)]
    for store in (lazy, eager):
        assert store.initialize_absent_pages(1, "r0", block_ids, local_reason="l") == []
    assert lazy._records[(1, "r0", 0)] == {}

    assert lazy.snapshot(_key(3)) == eager.snapshot(_key(3))
    assert lazy.snapshot(_key(4)).state == PageResidencyState.REMOTE
    assert lazy.snapshot(_key(80)) is None
    assert lazy.snapshot_request(1, "r0") == eager.snapshot_request(1, "r0")
    assert lazy.snapshot() == eager.snapshot()
    for store in (lazy, eager):
        store.transition(
            _key(4),
            PageResidencyState.REMOTE,
            PageResidencyState.FETCHING,
            staging_slot=0,
            fetch_epoch=1,
        )
        with pytest.raises(ResidencyTransitionError, match="not REMOTE"):
            store.ensure_remote(_key(3))
        with pytest.raises(ResidencyTransitionError, match="already exists"):
            store.initialize_local(_key(5), 7)
    assert lazy.snapshot_request(1, "r0") == eager.snapshot_request(1, "r0")
    assert lazy.snapshot_request_in_states(
        1, "r0", (PageResidencyState.FETCHING, PageResidencyState.STAGED)
    ) == (eager.snapshot(_key(4)),)
    assert lazy.snapshot_request_in_states(
        1, "r0", (PageResidencyState.LOCAL_READY,)
    ) == eager.snapshot_request_in_states(1, "r0", (PageResidencyState.LOCAL_READY,))
    assert lazy.discard_request(1, "r0") == eager.discard_request(1, "r0") == 80
    assert lazy.snapshot() == eager.snapshot() == {}


def test_lazy_initial_pages_report_existing_pages_like_eager():
    lazy, eager = _lazy_and_eager()
    for store in (lazy, eager):
        store.initialize_absent_pages(1, "r0", [REMOTE_PAGE_BLOCK_ID] * 70)
        store.ensure_remote(ResidencyKey(1, "r0", 100))
        # Overlapping and gapped batches fall back to per-page creation.
        existing = store.initialize_absent_pages(1, "r0", [5] * 72, start_page=68)
        assert existing == [68, 69, 100]
        assert store.initialize_absent_pages(1, "r0", [6] * 64, start_page=200) == []
        assert store.initialize_absent_pages(1, "r0", [7] * 2, start_page=263) == [263]
    assert lazy.snapshot() == eager.snapshot()
    assert lazy.discard_request(1, "r0") == eager.discard_request(1, "r0") == 205


def test_lazy_initial_pages_random_operations_match_eager():
    import random

    rng = random.Random(7)
    lazy, eager = _lazy_and_eager()
    states = list(PageResidencyState)
    remote, fetching, staged, local, evicting = (
        PageResidencyState.REMOTE,
        PageResidencyState.FETCHING,
        PageResidencyState.STAGED,
        PageResidencyState.LOCAL_READY,
        PageResidencyState.EVICTING,
    )

    def run(method, *args, **kwargs):
        results = []
        for store in (lazy, eager):
            try:
                results.append(("ok", getattr(store, method)(*args, **kwargs)))
            except ResidencyTransitionError as exc:
                results.append(("err", str(exc)))
        assert results[0] == results[1]

    for _ in range(3000):
        request = f"r{rng.randrange(3)}"
        page = rng.randrange(220)
        key = ResidencyKey(1, request, page)
        choice = rng.randrange(9)
        if choice == 0:
            ids = [
                rng.choice((REMOTE_PAGE_BLOCK_ID, rng.randrange(50)))
                for _ in range(rng.choice((1, 3, 64, 100)))
            ]
            start = rng.choice((0, page, 220))
            run("initialize_absent_pages", 1, request, ids, start_page=start)
        elif choice == 1:
            epoch = rng.randrange(3)
            run("transition", key, remote, fetching, staging_slot=0, fetch_epoch=epoch)
        elif choice == 2:
            run("transition", key, fetching, staged)
        elif choice == 3:
            run("transition", key, local, evicting)
        elif choice == 4:
            run("ensure_remote", key)
        elif choice == 5:
            run("initialize_local", key, 9)
        elif choice == 6:
            wanted = rng.sample(states, rng.randrange(1, 3))
            run("snapshot_request_in_states", 1, request, wanted)
        elif choice == 7:
            run("snapshot_request", 1, request)
        elif rng.random() < 0.1:
            run("discard_request", 1, request)
        run("snapshot", key)
    assert lazy.snapshot() == eager.snapshot()
