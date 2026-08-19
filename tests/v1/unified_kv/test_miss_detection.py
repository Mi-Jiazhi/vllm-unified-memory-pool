# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU tests for Unified KV miss detection.

These tests pin down the two properties that make miss detection correct but
which fail silently when broken: padding must not be mistaken for page 0, and a
page derived from a remote sentinel must never reach a kernel.
"""

import pytest
import torch

from vllm.v1.unified_kv.miss_detection import (
    assert_no_unresolved_slots,
    compressed_indices_to_page_ids,
    detect_remote_pages,
    unique_miss_pages,
)
from vllm.v1.unified_kv.split_attention import (
    UNSELECTED_SLOT,
    assert_disjoint_cover,
)


@pytest.fixture(autouse=True)
def _enable_disjoint_cover_assert(monkeypatch):
    monkeypatch.setattr(
        "vllm.v1.unified_kv.split_attention._ASSERT_DISJOINT_COVER", True
    )


pytestmark = pytest.mark.cpu_test

BLOCK = 16  # compressed tokens per storage page


def _table(rows, width=4):
    return torch.tensor(rows, dtype=torch.int32).reshape(-1, width)


# ---------------------------------------------------------------------------
# Index -> page reduction
# ---------------------------------------------------------------------------


def test_indices_reduce_to_page_by_floor_division():
    indices = torch.tensor([[0, 15, 16, 31, 32]], dtype=torch.int32)

    pages = compressed_indices_to_page_ids(indices, BLOCK)

    assert pages.tolist() == [[0, 0, 1, 1, 2]]


def test_padding_is_preserved_not_mapped_to_page_zero():
    """Plain floor division maps -1..-16 onto pages 0 and -1, hiding padding.

    If padding became page 0 it would be looked up in the block table and
    reported as a genuine local or remote page, corrupting the selection.
    """
    indices = torch.tensor([[-1, -5, -16, -17]], dtype=torch.int32)

    pages = compressed_indices_to_page_ids(indices, BLOCK)

    assert pages.tolist() == [[UNSELECTED_SLOT] * 4]
    naive = torch.div(indices, BLOCK, rounding_mode="floor")
    assert naive.tolist() != pages.tolist()


@pytest.mark.parametrize("block", [0, -1])
def test_non_positive_block_size_rejected(block):
    with pytest.raises(ValueError):
        compressed_indices_to_page_ids(torch.zeros(1, 1, dtype=torch.int32), block)


# ---------------------------------------------------------------------------
# Residency split
# ---------------------------------------------------------------------------


def test_split_partitions_selection_by_block_table():
    indices = torch.tensor([[0, 20, 33, -1]], dtype=torch.int32)
    # page0 -> block 7 (local), page1 -> remote, page2 -> block 9 (local)
    table = _table([[7, -1, 9, -1]])

    result = detect_remote_pages(indices, table, BLOCK)

    assert result.local_pages.tolist() == [[0, UNSELECTED_SLOT, 2, UNSELECTED_SLOT]]
    assert result.remote_pages.tolist() == [
        [UNSELECTED_SLOT, 1, UNSELECTED_SLOT, UNSELECTED_SLOT]
    ]
    assert result.num_remote == 1
    assert result.num_remote == 1


def test_split_is_disjoint_and_covers_the_selection():
    indices = torch.tensor([[0, 20, 33, 50], [16, 16, 0, -1]], dtype=torch.int32)
    table = _table([[7, -1, 9, -1], [7, -1, 9, -1]])

    result = detect_remote_pages(indices, table, BLOCK)

    assert_disjoint_cover(result.page_ids, result.local_pages, result.remote_pages)


def test_split_preserves_width_for_fixed_topk_plan():
    """The attention plan asserts a fixed top-k width, so widths must match."""
    indices = torch.tensor([[0, 20, 33, -1]], dtype=torch.int32)
    table = _table([[7, -1, 9, -1]])

    result = detect_remote_pages(indices, table, BLOCK)

    assert result.local_pages.shape == indices.shape
    assert result.remote_pages.shape == indices.shape


def test_three_dim_indices_round_trip():
    indices = torch.tensor([[[0, 20, 33, -1]]], dtype=torch.int32)
    table = _table([[7, -1, 9, -1]])

    result = detect_remote_pages(indices, table, BLOCK)

    assert result.local_pages.shape == indices.shape
    assert result.remote_pages.shape == indices.shape


def test_all_local_yields_no_remote_pages():
    indices = torch.tensor([[0, 16, 32]], dtype=torch.int32)
    table = _table([[1, 2, 3, 4]])

    result = detect_remote_pages(indices, table, BLOCK)

    assert result.num_remote == 0
    assert result.local_pages.tolist() == [[0, 1, 2]]


def test_all_remote_yields_no_local_pages():
    indices = torch.tensor([[0, 16, 32]], dtype=torch.int32)
    table = _table([[-1, -1, -1, -1]])

    result = detect_remote_pages(indices, table, BLOCK)

    assert result.num_remote == 3
    assert result.local_pages.tolist() == [[UNSELECTED_SLOT] * 3]


def test_per_layer_tables_can_disagree_about_residency():
    """Under per-layer residency the same page differs between layers."""
    indices = torch.tensor([[20]], dtype=torch.int32)  # page 1

    local_layer = detect_remote_pages(indices, _table([[7, 5, 9, -1]]), BLOCK)
    remote_layer = detect_remote_pages(indices, _table([[7, -1, 9, -1]]), BLOCK)

    assert local_layer.num_remote == 0
    assert remote_layer.num_remote == 1


def test_page_beyond_table_width_fails_closed():
    """A selection outside the table is an upstream bug, not a cache miss."""
    indices = torch.tensor([[16 * 9]], dtype=torch.int32)  # page 9, width 4
    table = _table([[7, -1, 9, -1]])

    with pytest.raises(RuntimeError, match="outside the block-table width"):
        detect_remote_pages(indices, table, BLOCK)


def test_row_count_mismatch_rejected():
    indices = torch.tensor([[0], [16]], dtype=torch.int32)
    table = _table([[7, -1, 9, -1]])

    with pytest.raises(ValueError, match="rows must be aligned"):
        detect_remote_pages(indices, table, BLOCK)


def test_bad_dimensionality_rejected():
    table = _table([[7, -1, 9, -1]])
    with pytest.raises(ValueError):
        detect_remote_pages(torch.zeros(2, 2, 2, 2, dtype=torch.int32), table, BLOCK)


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


def test_dedup_collapses_repeats_across_query_rows():
    """One transfer per page: repeats would race two writes into one slot."""
    indices = torch.tensor([[16, 16, 48, -1], [16, 48, 48, -1]], dtype=torch.int32)
    table = _table([[7, -1, 9, -1], [7, -1, 9, -1]])

    result = detect_remote_pages(indices, table, BLOCK)
    unique = unique_miss_pages(result.remote_pages, ["rA", "rA"])

    # Pages 1 and 3 are remote and each appears several times.
    assert unique == {"rA": [1, 3]}


def test_dedup_keys_on_request_identity_not_page_number():
    """The same page number in two requests is two distinct pages."""
    indices = torch.tensor([[16], [16]], dtype=torch.int32)
    table = _table([[7, -1, 9, -1], [7, -1, 9, -1]])

    result = detect_remote_pages(indices, table, BLOCK)
    unique = unique_miss_pages(result.remote_pages, ["rA", "rB"])

    assert unique == {"rA": [1], "rB": [1]}


def test_dedup_row_count_must_match():
    result = detect_remote_pages(
        torch.tensor([[16]], dtype=torch.int32), _table([[7, -1, 9, -1]]), BLOCK
    )

    with pytest.raises(ValueError):
        unique_miss_pages(result.remote_pages, ["rA", "rB"])


# ---------------------------------------------------------------------------
# Fail-closed guard on resolved slots
# ---------------------------------------------------------------------------


def test_guard_rejects_slot_derived_from_remote_sentinel():
    """``-1 * block_size + offset`` is negative but is not the padding value.

    Such a value is neither a legal slot nor recognizable padding, so without
    this guard the kernel would read the wrong KV and report no error.
    """
    corrupt = -1 * BLOCK + 5
    assert corrupt != UNSELECTED_SLOT
    slots = torch.tensor([[corrupt, 3]], dtype=torch.int32)

    with pytest.raises(RuntimeError, match="invalid slot id"):
        assert_no_unresolved_slots(slots, layer_name="layers.7.attn")


def test_guard_accepts_valid_slots_and_padding():
    slots = torch.tensor([[0, 5, 1000, UNSELECTED_SLOT]], dtype=torch.int32)

    assert_no_unresolved_slots(slots)


def test_guard_names_the_layer_for_diagnosis():
    slots = torch.tensor([[-11]], dtype=torch.int32)

    with pytest.raises(RuntimeError, match="layers.3.attn"):
        assert_no_unresolved_slots(slots, layer_name="layers.3.attn")


@pytest.mark.parametrize("offset", range(1, BLOCK))
def test_guard_catches_every_offset_within_a_page(offset):
    """Only offset 0 collides with the padding sentinel; all others must fire."""
    slots = torch.tensor([[-1 * BLOCK + offset]], dtype=torch.int32)

    if int(slots.min()) == UNSELECTED_SLOT:
        pytest.skip("collides with the padding sentinel")
    with pytest.raises(RuntimeError):
        assert_no_unresolved_slots(slots)
