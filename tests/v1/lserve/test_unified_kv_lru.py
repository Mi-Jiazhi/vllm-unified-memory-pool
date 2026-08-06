# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import pytest

from vllm.v1.lserve_unified_kv import (
    LSERVE_REMOTE_BLOCK_ID,
    clear_lserve_decode_lru_residency,
    commit_lserve_decode_lru_installs,
    get_lserve_decode_lru_block_row,
    plan_lserve_decode_lru_installs,
    touch_lserve_decode_lru_pages,
)

pytestmark = pytest.mark.cpu_test


def setup_function() -> None:
    clear_lserve_decode_lru_residency()


def teardown_function() -> None:
    clear_lserve_decode_lru_residency()


def test_decode_lru_installs_miss_into_lru_victim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LSERVE_UNIFIED_KV", "1")
    monkeypatch.setenv("LSERVE_UNIFIED_KV_WARM_POLICY", "recent")
    monkeypatch.setenv("LSERVE_UNIFIED_KV_EVICTION_POLICY", "lru")

    row = [LSERVE_REMOTE_BLOCK_ID] * 18
    row[0] = 100
    row[10] = 110
    row[11] = 111
    row[15] = 115
    row[17] = 200  # Decode-generated page; not part of prompt LRU.

    initial_row, _ = get_lserve_decode_lru_block_row(
        request_id="req",
        layer_name="layers.0.attn",
        group_idx=0,
        block_row=row,
        prompt_len=16 * 16,
        tokens_per_block=16,
        access_step=100,
    )
    assert initial_row[10] == 110
    assert initial_row[17] == 200

    touch_lserve_decode_lru_pages(
        request_id="req",
        layer_name="layers.0.attn",
        group_idx=0,
        logical_page_ids=[11],
        access_step=101,
    )
    installs, fallback_pages = plan_lserve_decode_lru_installs(
        request_id="req",
        layer_name="layers.0.attn",
        group_idx=0,
        miss_page_ids=[12],
        selected_page_ids=[11, 12],
        access_step=102,
    )

    assert fallback_pages == []
    assert len(installs) == 1
    assert installs[0].victim_logical_page_id == 10
    assert installs[0].target_block_id == 110

    commit_lserve_decode_lru_installs(
        request_id="req",
        layer_name="layers.0.attn",
        group_idx=0,
        installs=installs,
        access_step=102,
    )
    dynamic_row, _ = get_lserve_decode_lru_block_row(
        request_id="req",
        layer_name="layers.0.attn",
        group_idx=0,
        block_row=row,
        prompt_len=16 * 16,
        tokens_per_block=16,
        access_step=103,
    )

    assert dynamic_row[10] == LSERVE_REMOTE_BLOCK_ID
    assert dynamic_row[12] == 110
    assert dynamic_row[11] == 111
    assert dynamic_row[15] == 115
    assert dynamic_row[17] == 200


def test_decode_lru_falls_back_when_only_selected_or_protected_pages_exist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LSERVE_UNIFIED_KV", "1")
    monkeypatch.setenv("LSERVE_UNIFIED_KV_WARM_POLICY", "recent")
    monkeypatch.setenv("LSERVE_UNIFIED_KV_EVICTION_POLICY", "lru")

    row = [LSERVE_REMOTE_BLOCK_ID] * 16
    row[0] = 100
    row[10] = 110
    row[15] = 115

    get_lserve_decode_lru_block_row(
        request_id="req",
        layer_name="layers.0.attn",
        group_idx=0,
        block_row=row,
        prompt_len=16 * 16,
        tokens_per_block=16,
        access_step=100,
    )
    installs, fallback_pages = plan_lserve_decode_lru_installs(
        request_id="req",
        layer_name="layers.0.attn",
        group_idx=0,
        miss_page_ids=[12],
        selected_page_ids=[10, 12],
        access_step=101,
    )

    assert installs == []
    assert fallback_pages == [12]
