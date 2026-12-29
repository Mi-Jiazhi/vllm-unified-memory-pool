# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.unified_kv.decode_cache import (
    AdmissionCandidate,
    plan_admission,
    validate_admission_plan,
)
from vllm.v1.unified_kv.residency import PageResidencyState, ResidencyKey


def _candidate(page, state, *, block=None, score=0.0, step=0, **kwargs):
    return AdmissionCandidate(
        key=ResidencyKey(1, "r0", page),
        state=state,
        local_block_id=block,
        score=score,
        last_access_step=step,
        **kwargs,
    )


def test_admission_uses_free_block_before_victim():
    staged = _candidate(3, PageResidencyState.STAGED, score=10)
    victim = _candidate(1, PageResidencyState.LOCAL_READY, block=7, score=1)
    plan = plan_admission(staged, [victim], [4])
    assert plan.action == "install"
    assert plan.target_block_id == 4
    assert plan.victim_key is None
    assert plan.staged_score == 10
    assert plan.victim_score is None


def test_admission_rejects_protected_pinned_and_selected_victims():
    staged = _candidate(3, PageResidencyState.STAGED, score=10)
    candidates = [
        _candidate(1, PageResidencyState.LOCAL_READY, block=1, protected=True),
        _candidate(2, PageResidencyState.LOCAL_READY, block=2, pinned=True),
        _candidate(3, PageResidencyState.LOCAL_READY, block=3),
    ]
    plan = plan_admission(staged, candidates, selected_keys=[candidates[2].key])
    assert plan.action == "staging_only"
    assert plan.victim_key is None


def test_admission_low_score_stages_only_and_tie_breaks_by_page():
    staged = _candidate(9, PageResidencyState.STAGED, score=2)
    first = _candidate(4, PageResidencyState.LOCAL_READY, block=8, score=1, step=5)
    second = _candidate(2, PageResidencyState.LOCAL_READY, block=7, score=1, step=5)
    plan = plan_admission(staged, [first, second])
    assert plan.victim_key == second.key

    low = _candidate(9, PageResidencyState.STAGED, score=1)
    low_plan = plan_admission(low, [first, second])
    assert low_plan.action == "staging_only"
    assert low_plan.victim_key == second.key


def test_admission_validator_rejects_version_epoch_and_state_mismatch():
    staged = _candidate(
        3, PageResidencyState.STAGED, score=10, version=2, fetch_epoch=6
    )
    victim = _candidate(1, PageResidencyState.LOCAL_READY, block=7, score=1)
    plan = plan_admission(staged, [victim])
    assert plan.staged_score == 10
    assert plan.victim_score == 1
    assert validate_admission_plan(plan, staged, victim)
    assert not validate_admission_plan(
        plan,
        _candidate(3, PageResidencyState.STAGED, score=11, version=2, fetch_epoch=6),
        victim,
    )
    assert not validate_admission_plan(
        plan,
        _candidate(3, PageResidencyState.STAGED, score=10, version=3, fetch_epoch=6),
        victim,
    )
    assert not validate_admission_plan(
        plan,
        _candidate(3, PageResidencyState.STAGED, score=10, version=2, fetch_epoch=7),
        victim,
    )
    assert not validate_admission_plan(
        plan,
        _candidate(3, PageResidencyState.FETCHING, score=10, version=2, fetch_epoch=6),
        victim,
    )


def test_admission_does_not_accept_persistent_payload_on_staged_page():
    staged = _candidate(3, PageResidencyState.STAGED, block=9)
    try:
        plan_admission(staged)
    except ValueError as exc:
        assert "persistent block" in str(exc)
    else:
        raise AssertionError("invalid staged payload was accepted")


def test_decode_page_cache_promotes_and_rebalances_protected_segment():
    from vllm.v1.unified_kv.decode_cache import DecodePageCacheState

    state = DecodePageCacheState(
        request_id="r0",
        layer_name="layer.0",
        group_idx=0,
        logical_to_block={1: 10, 2: 11, 3: 12},
        block_to_logical={10: 1, 11: 2, 12: 3},
        last_access_step={1: 1, 2: 2, 3: 3},
        protected_pages={1, 2},
    )

    state.promote(3)
    state.rebalance_segments(protected_budget=2)

    assert state.protected_pages == {2, 3}
    assert state.probationary_pages() == {1}


def test_decode_page_cache_chooses_unpinned_probationary_lru_victim():
    from vllm.v1.unified_kv.decode_cache import DecodePageCacheState

    state = DecodePageCacheState(
        request_id="r0",
        layer_name="layer.0",
        group_idx=0,
        logical_to_block={1: 10, 2: 11, 3: 12},
        block_to_logical={10: 1, 11: 2, 12: 3},
        last_access_step={1: 4, 2: 1, 3: 2},
        protected_pages={1},
    )

    assert state.choose_probationary_victim(pinned_pages=[2]) == 3
