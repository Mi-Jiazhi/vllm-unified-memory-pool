# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Decode-side page-cache data structures for Unified KV."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from vllm.v1.unified_kv.residency import (
    PageResidencyState,
    ResidencyKey,
)


@dataclass(frozen=True, kw_only=True)
class PageInstallPlan:
    """One planned replacement in a decode-side local page cache."""

    logical_page_id: int
    target_block_id: int
    victim_logical_page_id: int | None = None


@dataclass(kw_only=True)
class DecodePageCacheState:
    """Mutable local residency state for one request/layer/group."""

    request_id: str
    layer_name: str
    group_idx: int
    logical_to_block: dict[int, int]
    block_to_logical: dict[int, int]
    last_access_step: dict[int, int] = field(default_factory=dict)
    protected_pages: set[int] = field(default_factory=set)
    reserved_block_ids: tuple[int, ...] = ()
    prompt_logical_pages: int = 0
    logical_page_count: int = 0
    local_page_budget: int = 0
    version: int = 0

    def resident_pages(self) -> frozenset[int]:
        """Return the currently mapped logical pages."""
        return frozenset(self.logical_to_block)

    def probationary_pages(self) -> frozenset[int]:
        """Return resident pages that are not protected."""
        return self.resident_pages() - self.protected_pages

    def promote(self, logical_page_id: int) -> None:
        """Promote one resident page into the protected segment."""
        if logical_page_id not in self.logical_to_block:
            raise KeyError(f"logical page {logical_page_id} is not resident")
        self.protected_pages.add(logical_page_id)

    def demote(self, logical_page_id: int) -> None:
        """Demote one resident page into the probationary segment."""
        self.protected_pages.discard(logical_page_id)

    def rebalance_segments(self, protected_budget: int) -> None:
        """Keep protected pages bounded with deterministic LRU demotion."""
        if protected_budget < 0:
            raise ValueError(
                f"protected_budget must be non-negative, got {protected_budget}."
            )
        protected = self.protected_pages & self.resident_pages()
        if len(protected) <= protected_budget:
            self.protected_pages = protected
            return
        demote_count = len(protected) - protected_budget
        victims = sorted(
            protected,
            key=lambda page_id: (
                self.last_access_step.get(page_id, 0),
                page_id,
            ),
        )[:demote_count]
        self.protected_pages = protected - set(victims)

    def choose_probationary_victim(
        self,
        *,
        excluded_pages: Sequence[int] = (),
        pinned_pages: Sequence[int] = (),
    ) -> int | None:
        """Choose an unpinned probationary LRU victim."""
        excluded = set(excluded_pages) | set(pinned_pages)
        candidates = [
            page_id for page_id in self.probationary_pages() if page_id not in excluded
        ]
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda page_id: (
                self.last_access_step.get(page_id, 0),
                page_id,
                self.logical_to_block[page_id],
            ),
        )


@dataclass(frozen=True, kw_only=True)
class AdmissionCandidate:
    """CPU-only metadata used to decide whether a staged page is promoted."""

    key: ResidencyKey
    state: PageResidencyState
    local_block_id: int | None = None
    score: float = 0.0
    frequency: int = 0
    last_access_step: int = 0
    protected: bool = False
    pinned: bool = False
    probationary: bool = True
    version: int = 0
    fetch_epoch: int | None = None
    # ``epoch`` is accepted as a short spelling for callers that do not expose
    # the residency record's fetch-specific name.
    epoch: int | None = None

    @property
    def effective_epoch(self) -> int | None:
        return self.fetch_epoch if self.fetch_epoch is not None else self.epoch

    @property
    def segment(self) -> Literal["protected", "probationary", "staged"]:
        """Return the cache segment represented by this candidate."""
        if self.state == PageResidencyState.STAGED:
            return "staged"
        return "protected" if self.protected else "probationary"


@dataclass(frozen=True, kw_only=True)
class AdmissionPlan:
    """A side-effect-free promotion or staging-only admission decision."""

    staged_key: ResidencyKey
    action: Literal["install", "staging_only"]
    target_block_id: int | None = None
    victim_key: ResidencyKey | None = None
    expected_staged_version: int = 0
    expected_victim_version: int | None = None
    expected_staged_epoch: int | None = None
    expected_victim_epoch: int | None = None
    staged_score: float | None = None
    victim_score: float | None = None

    @property
    def expected_version(self) -> int:
        """Return the staged record version expected by this plan."""
        return self.expected_staged_version


def plan_admission(
    staged: AdmissionCandidate | Sequence[AdmissionCandidate],
    candidates: Sequence[AdmissionCandidate] = (),
    free_block_ids: Sequence[int] = (),
    selected_keys: Sequence[ResidencyKey | AdmissionCandidate] = (),
    *,
    resident_candidates: Sequence[AdmissionCandidate] | None = None,
    selected_candidates: Sequence[ResidencyKey | AdmissionCandidate] | None = None,
) -> AdmissionPlan | tuple[AdmissionPlan, ...]:
    """Plan CPU-only promotion without mutating residency or block pools.

    A free persistent block always wins.  Otherwise only probationary,
    unprotected and unpinned local pages are considered, with deterministic
    LRU/score/page/block ordering.  Promotion is worthwhile only when the
    staged score is strictly greater than the victim score.

    Passing one candidate returns one plan.  Passing a sequence returns one
    plan per staged candidate and is useful for a layer event.
    """
    scalar = isinstance(staged, AdmissionCandidate)
    if scalar:
        staged_candidates = [staged]
        residents = list(resident_candidates or candidates)
    else:
        all_candidates = list(staged)
        staged_candidates = [
            candidate
            for candidate in all_candidates
            if candidate.state == PageResidencyState.STAGED
        ]
        residents = [
            candidate
            for candidate in all_candidates
            if candidate.state != PageResidencyState.STAGED
        ]
        residents.extend(candidates)
    if not staged_candidates:
        raise ValueError("admission requires at least one STAGED candidate")

    selected = {
        item.key if isinstance(item, AdmissionCandidate) else item
        for item in selected_keys
    }
    if selected_candidates is not None:
        selected.update(
            item.key if isinstance(item, AdmissionCandidate) else item
            for item in selected_candidates
        )
    free = sorted(block_id for block_id in free_block_ids if block_id >= 0)
    used_victims: set[ResidencyKey] = set()
    plans: list[AdmissionPlan] = []
    for staged_candidate in staged_candidates:
        _check_staged_candidate(staged_candidate)
        target = free.pop(0) if free else None
        if target is not None:
            plans.append(
                AdmissionPlan(
                    staged_key=staged_candidate.key,
                    action="install",
                    target_block_id=target,
                    expected_staged_version=staged_candidate.version,
                    expected_staged_epoch=staged_candidate.effective_epoch,
                    staged_score=staged_candidate.score,
                )
            )
            continue

        victim = _choose_victim(residents, selected | used_victims)
        if victim is None or staged_candidate.score <= victim.score:
            plans.append(
                AdmissionPlan(
                    staged_key=staged_candidate.key,
                    action="staging_only",
                    victim_key=None if victim is None else victim.key,
                    expected_staged_version=staged_candidate.version,
                    expected_victim_version=(
                        None if victim is None else victim.version
                    ),
                    expected_staged_epoch=staged_candidate.effective_epoch,
                    expected_victim_epoch=(
                        None if victim is None else victim.effective_epoch
                    ),
                    staged_score=staged_candidate.score,
                    victim_score=None if victim is None else victim.score,
                )
            )
            continue
        used_victims.add(victim.key)
        plans.append(
            AdmissionPlan(
                staged_key=staged_candidate.key,
                action="install",
                target_block_id=victim.local_block_id,
                victim_key=victim.key,
                expected_staged_version=staged_candidate.version,
                expected_victim_version=victim.version,
                expected_staged_epoch=staged_candidate.effective_epoch,
                expected_victim_epoch=victim.effective_epoch,
                staged_score=staged_candidate.score,
                victim_score=victim.score,
            )
        )
    return plans[0] if scalar else tuple(plans)


def _check_staged_candidate(candidate: AdmissionCandidate) -> None:
    if candidate.state != PageResidencyState.STAGED:
        raise ValueError("admission source must be STAGED")
    if candidate.local_block_id is not None:
        raise ValueError("STAGED candidate cannot carry a persistent block")


def _choose_victim(
    candidates: Sequence[AdmissionCandidate],
    selected: set[ResidencyKey],
) -> AdmissionCandidate | None:
    eligible = [
        candidate
        for candidate in candidates
        if candidate.key not in selected
        and candidate.state == PageResidencyState.LOCAL_READY
        and candidate.local_block_id is not None
        and candidate.probationary
        and not candidate.protected
        and not candidate.pinned
    ]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda candidate: (
            candidate.last_access_step,
            candidate.score,
            candidate.key.logical_page_id,
            candidate.local_block_id,
        ),
    )


def validate_admission_plan(
    plan: AdmissionPlan,
    staged: AdmissionCandidate,
    victim: AdmissionCandidate | None = None,
) -> bool:
    """Validate a plan against an unchanged CPU snapshot using CAS fields."""
    try:
        _check_staged_candidate(staged)
    except ValueError:
        return False
    if plan.staged_key != staged.key:
        return False
    if plan.expected_staged_version != staged.version:
        return False
    if plan.expected_staged_epoch != staged.effective_epoch:
        return False
    if plan.staged_score is not None and plan.staged_score != staged.score:
        return False
    if plan.action == "staging_only":
        if plan.target_block_id is not None:
            return False
        if plan.victim_key is None:
            return (
                plan.expected_victim_version is None
                and plan.expected_victim_epoch is None
                and plan.victim_score is None
                and victim is None
            )
        return (
            victim is not None
            and plan.victim_key == victim.key
            and plan.expected_victim_version == victim.version
            and plan.expected_victim_epoch == victim.effective_epoch
            and victim.state == PageResidencyState.LOCAL_READY
            and victim.local_block_id is not None
            and victim.probationary
            and not victim.protected
            and not victim.pinned
            and (plan.victim_score is None or plan.victim_score == victim.score)
            and staged.score <= victim.score
        )
    if plan.action != "install" or plan.target_block_id is None:
        return False
    if plan.target_block_id < 0:
        return False
    if plan.victim_key is None:
        return victim is None and plan.victim_score is None
    if victim is None or plan.victim_key != victim.key:
        return False
    if plan.expected_victim_version != victim.version:
        return False
    if plan.expected_victim_epoch != victim.effective_epoch:
        return False
    return (
        victim.state == PageResidencyState.LOCAL_READY
        and victim.local_block_id == plan.target_block_id
        and victim.probationary
        and not victim.protected
        and not victim.pinned
        and (plan.victim_score is None or plan.victim_score == victim.score)
        and staged.score > victim.score
    )


# Explicit aliases make the contract discoverable without tying callers to one
# spelling while the admission API is still CPU-only.
is_admission_plan_valid = validate_admission_plan
make_admission_plan = plan_admission
