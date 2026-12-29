# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.v1.unified_kv.policy import UnifiedKVLayerPolicy
from vllm.v1.unified_kv.warm_metadata import UnifiedKVWarmPageCandidate
from vllm.v1.unified_kv.warm_pages import (
    aggregate_ranked_page_scores,
    convert_equal_byte_page_budget,
    select_candidate_warm_pages,
    select_warm_pages,
    select_warm_pages_by_layer,
)


def make_candidate(
    layer_name: str,
    indices: list[int],
    *,
    storage_page_size: int = 16,
    num_pages: int = 8,
) -> UnifiedKVWarmPageCandidate:
    return UnifiedKVWarmPageCandidate(
        request_id="req",
        layer_name=layer_name,
        compressed_topk_indices=torch.tensor(indices, dtype=torch.int64),
        storage_page_size=storage_page_size,
        prompt_logical_pages=num_pages,
    )


def test_rank_score_and_page_aggregation():
    scores = aggregate_ranked_page_scores(
        [0, 16, 17, -1, 9999],
        storage_page_size=16,
        num_pages=4,
    )

    assert scores[0] == 1.0
    assert scores[1] == 1 / 2 + 1 / 3
    assert scores[2:] == [0.0, 0.0]


def test_candidate_fallback_fills_recent_pages():
    pages = select_warm_pages(
        6,
        policy="score_topk",
        page_budget=4,
        scores=[10.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    assert pages == [0, 3, 4, 5]


def test_budget_zero_selects_all_pages():
    assert select_warm_pages(
        6,
        policy="score_topk",
        page_budget=0,
        scores=[10.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ) == list(range(6))


def test_per_layer_budget_and_override():
    candidates = {
        "layer.2": make_candidate("layer.2", [0, 16, 32, 48]),
        "layer.4": make_candidate("layer.4", [112, 96, 80, 64]),
    }
    policies = {
        "layer.2": UnifiedKVLayerPolicy(
            layer_name="layer.2",
            enabled=True,
            warm_policy="score_topk",
            local_page_budget=1,
        ),
        "layer.4": UnifiedKVLayerPolicy(
            layer_name="layer.4",
            enabled=True,
            warm_policy="score_topk",
            local_page_budget=3,
        ),
    }

    selected = select_warm_pages_by_layer(candidates, policies)

    assert selected["layer.2"] == [0]
    assert selected["layer.4"] == [5, 6, 7]


def test_equal_byte_budget_conversion():
    assert (
        convert_equal_byte_page_budget(
            1,
            source_page_size=64,
            target_page_size=16,
        )
        == 4
    )
    assert (
        convert_equal_byte_page_budget(
            2,
            source_page_size=32,
            target_page_size=16,
        )
        == 4
    )


def test_trace_replay_uses_storage_page_size():
    indices = [0, 15, 16, 31, 32, 63, 64]
    scores_16 = aggregate_ranked_page_scores(
        indices,
        storage_page_size=16,
        num_pages=5,
    )
    scores_64 = aggregate_ranked_page_scores(
        indices,
        storage_page_size=64,
        num_pages=2,
    )

    assert sum(score > 0 for score in scores_16) == 5
    assert sum(score > 0 for score in scores_64) == 2


def test_select_candidate_uses_layer_policy():
    candidate = make_candidate("layer.2", [0, 16, 32, 48])
    policy = UnifiedKVLayerPolicy(
        layer_name="layer.2",
        enabled=True,
        warm_policy="score_topk",
        local_page_budget=2,
    )

    assert select_candidate_warm_pages(candidate, policy=policy) == [0, 1]


def test_select_candidate_ratio_overrides_layer_budget():
    candidate = make_candidate("layer.2", [0, 16, 32, 48])
    policy = UnifiedKVLayerPolicy(
        layer_name="layer.2",
        enabled=True,
        warm_policy="score_topk",
        local_page_budget=2,
        local_page_ratio=0.5,
    )

    # ceil(8 * 0.5) == 4 pages, ignoring the fixed budget of 2.
    assert select_candidate_warm_pages(candidate, policy=policy) == [0, 1, 2, 3]


def test_per_layer_ratio_selection():
    candidates = {
        "layer.2": make_candidate("layer.2", [0, 16, 32, 48]),
        "layer.4": make_candidate("layer.4", [112, 96, 80, 64]),
    }
    policies = {
        "layer.2": UnifiedKVLayerPolicy(
            layer_name="layer.2",
            enabled=True,
            warm_policy="score_topk",
            local_page_ratio=0.25,
        ),
        "layer.4": UnifiedKVLayerPolicy(
            layer_name="layer.4",
            enabled=True,
            warm_policy="score_topk",
            local_page_budget=3,
        ),
    }

    selected = select_warm_pages_by_layer(candidates, policies)

    # ceil(8 * 0.25) == 2 top-scored pages.
    assert selected["layer.2"] == [0, 1]
    assert selected["layer.4"] == [5, 6, 7]
