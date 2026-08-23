# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.unified_kv.warm_pages import select_warm_pages

pytestmark = pytest.mark.cpu_test


def test_all_policy_selects_every_page():
    assert select_warm_pages(5, policy="all") == [0, 1, 2, 3, 4]


def test_recent_policy_selects_tail_within_budget():
    assert select_warm_pages(6, policy="recent", page_budget=2) == [4, 5]
    assert select_warm_pages(3, policy="recent", page_budget=10) == [0, 1, 2]


def test_recent_policy_without_budget_selects_all_pages():
    assert select_warm_pages(4, policy="recent", page_budget=0) == [0, 1, 2, 3]


def test_stride_policy_is_stable_and_includes_last_page():
    assert select_warm_pages(8, policy="stride", stride=3) == [0, 3, 6, 7]


def test_stride_policy_respects_budget_without_dropping_last_page():
    assert select_warm_pages(8, policy="stride", stride=2, page_budget=3) == [
        0,
        2,
        7,
    ]
    assert select_warm_pages(8, policy="stride", stride=2, page_budget=1) == [7]


def test_score_topk_uses_scores_when_available():
    assert select_warm_pages(
        5,
        policy="score_topk",
        page_budget=2,
        scores=[0.1, 1.0, 0.4, 0.9, 0.2],
    ) == [1, 3]


def test_score_topk_without_scores_falls_back_to_recent():
    assert select_warm_pages(6, policy="score_topk", page_budget=2) == [4, 5]


def test_score_topk_without_budget_selects_all_pages():
    assert select_warm_pages(7, policy="score_topk") == list(range(7))


def test_ratio_selects_proportional_tail_for_recent():
    assert select_warm_pages(10, policy="recent", page_ratio=0.4) == [6, 7, 8, 9]


def test_ratio_overrides_fixed_budget():
    assert len(
        select_warm_pages(100, policy="recent", page_budget=32, page_ratio=0.4)
    ) == 40
    assert select_warm_pages(6, policy="recent", page_budget=2, page_ratio=0.5) == [
        3,
        4,
        5,
    ]


def test_ratio_without_budget_applies_to_score_topk():
    assert select_warm_pages(10, policy="score_topk", page_ratio=0.4) == [
        6,
        7,
        8,
        9,
    ]
    assert select_warm_pages(
        10,
        policy="score_topk",
        page_ratio=0.4,
        scores=[0.1, 1.0, 0.4, 0.9, 0.2, 0.0, 0.3, 0.0, 0.0, 0.0],
    ) == [1, 2, 3, 6]


def test_ratio_truncates_stride_selection():
    # stride=2 over 8 pages selects [0, 2, 4, 6, 7]; ratio 0.4 -> 4 pages,
    # keeping the last page.
    assert select_warm_pages(8, policy="stride", stride=2, page_ratio=0.4) == [
        0,
        2,
        4,
        7,
    ]


def test_ratio_rounds_up_and_is_clamped():
    # ceil(7 * 0.4) == 3
    assert len(select_warm_pages(7, policy="recent", page_ratio=0.4)) == 3
    # ratio 1.0 selects every page
    assert select_warm_pages(5, policy="recent", page_ratio=1.0) == [0, 1, 2, 3, 4]


def test_ratio_of_one_covers_all_pages_for_score_topk():
    assert select_warm_pages(5, policy="score_topk", page_ratio=1.0) == list(range(5))


def test_empty_or_negative_page_count_selects_nothing():
    assert select_warm_pages(0, policy="all") == []
    assert select_warm_pages(-1, policy="recent", page_budget=2) == []


def test_invalid_policy_raises_clear_error():
    with pytest.raises(ValueError, match="Invalid Unified KV warm policy"):
        select_warm_pages(4, policy="unknown")  # type: ignore[arg-type]
