# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which peer-fetch copy modes fit a page geometry in shared memory."""

from types import SimpleNamespace

import pytest

from vllm.v1.unified_kv import peer_fetch

H20_OPTIN_SMEM = 232448
DSV4_PAGE = 16 * 584
DSV32_PAGE = 64 * 656


@pytest.fixture
def h20(monkeypatch):
    monkeypatch.setattr(
        peer_fetch.torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(shared_memory_per_block_optin=H20_OPTIN_SMEM),
    )


@pytest.mark.parametrize("copy_mode", [1, 3, 5, 6, 7])
def test_deepseek_v4_page_keeps_every_pipelined_mode(h20, copy_mode):
    assert (
        peer_fetch._resolve_copy_mode(copy_mode, payload_bytes=DSV4_PAGE, device=0)
        == copy_mode
    )


def test_deepseek_v32_page_keeps_mode6(h20):
    assert peer_fetch._resolve_copy_mode(6, payload_bytes=DSV32_PAGE, device=0) == 6


@pytest.mark.parametrize("copy_mode", [1, 3, 5, 7])
def test_deepseek_v32_page_falls_back_for_fixed_ring_modes(h20, copy_mode):
    assert (
        peer_fetch._resolve_copy_mode(copy_mode, payload_bytes=DSV32_PAGE, device=0)
        == 0
    )


def test_mode6_falls_back_when_consumer_slots_do_not_fit(h20):
    page = (H20_OPTIN_SMEM - peer_fetch._PERSISTENT_STATIC_SMEM_RESERVE) // 2
    assert peer_fetch._resolve_copy_mode(6, payload_bytes=page, device=0) == 0


@pytest.mark.parametrize("copy_mode", [0, 8])
def test_non_pipelined_modes_pass_through(h20, copy_mode):
    assert (
        peer_fetch._resolve_copy_mode(copy_mode, payload_bytes=DSV32_PAGE, device=0)
        == copy_mode
    )


def test_deepseek_v32_page_keeps_row_masks(h20):
    assert (
        peer_fetch._resolve_copy_mode(
            peer_fetch.COPY_MODE_ROW_MASKS, payload_bytes=DSV32_PAGE, device=0
        )
        == peer_fetch.COPY_MODE_ROW_MASKS
    )


def test_row_masks_fall_back_to_mode6_for_other_pages(h20):
    assert (
        peer_fetch._resolve_copy_mode(
            peer_fetch.COPY_MODE_ROW_MASKS, payload_bytes=DSV4_PAGE, device=0
        )
        == 6
    )


def test_row_mask_fallback_still_fits_shared_memory(h20):
    page = (H20_OPTIN_SMEM - peer_fetch._PERSISTENT_STATIC_SMEM_RESERVE) // 2
    assert (
        peer_fetch._resolve_copy_mode(
            peer_fetch.COPY_MODE_ROW_MASKS, payload_bytes=page, device=0
        )
        == 0
    )


def test_deepseek_v4_layout_keeps_row_masks(h20):
    assert (
        peer_fetch._resolve_copy_mode(
            peer_fetch.COPY_MODE_ROW_MASKS,
            payload_bytes=DSV4_PAGE,
            device=0,
            row_layout=peer_fetch.ROW_LAYOUT_DSV4,
        )
        == peer_fetch.COPY_MODE_ROW_MASKS
    )


def test_deepseek_v32_layout_keeps_row_masks(h20):
    assert (
        peer_fetch._resolve_copy_mode(
            peer_fetch.COPY_MODE_ROW_MASKS,
            payload_bytes=DSV32_PAGE,
            device=0,
            row_layout=peer_fetch.ROW_LAYOUT_MLA,
        )
        == peer_fetch.COPY_MODE_ROW_MASKS
    )


@pytest.mark.parametrize(
    ("row_layout", "payload"),
    [
        # A V4-sized payload read as one contiguous 584-byte row per token.
        ((16, 584, 0), DSV4_PAGE),
        # A geometry with no row engine.
        ((32, 576, 8), 32 * 584),
        # The layout and the payload disagree.
        (peer_fetch.ROW_LAYOUT_DSV4, DSV32_PAGE),
    ],
)
def test_row_masks_fall_back_to_mode6_without_a_row_engine(h20, row_layout, payload):
    assert (
        peer_fetch._resolve_copy_mode(
            peer_fetch.COPY_MODE_ROW_MASKS,
            payload_bytes=payload,
            device=0,
            row_layout=row_layout,
        )
        == 6
    )
