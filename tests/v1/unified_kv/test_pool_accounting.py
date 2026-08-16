# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.unified_kv.pool_accounting import (
    PendingSwap,
    PendingSwapPhase,
    PoolOwnership,
    UnifiedKVPoolAccounting,
)

pytestmark = pytest.mark.cpu_test


def test_initial_install_and_warm_handoff_conserve_each_layer():
    accounting = UnifiedKVPoolAccounting(
        staging_capacity=4,
        scratch_capacity=2,
        row_metadata_max_bytes=1024,
    )
    accounting.install_request(
        "req",
        layer_page_counts={0: 4, 1: 3},
        row_metadata_bytes=128,
    )

    before = accounting.snapshot()
    assert before.p_owned_prompt_pages == 7
    assert before.d_owned_prompt_pages == 0
    assert before.prompt_pages == 7

    assert (
        accounting.complete_warm_handoff(
            "req",
            {0: {1, 3}, 1: {0}},
        )
        == 3
    )
    accounting.complete_warm_handoff("req", {0: {1}})
    after = accounting.snapshot()
    assert after.p_owned_prompt_pages == 4
    assert after.d_owned_prompt_pages == 3
    assert after.duplicate_warm_pages == 1
    accounting.assert_conserved()

    layers = accounting.layer_snapshot()
    assert layers[("req", 0)][PoolOwnership.P_OWNED] == 2
    assert layers[("req", 0)][PoolOwnership.D_OWNED] == 2
    assert layers[("req", 1)][PoolOwnership.P_OWNED] == 2
    assert layers[("req", 1)][PoolOwnership.D_OWNED] == 1


def test_swap_preserves_unique_ownership_until_d_commit():
    accounting = UnifiedKVPoolAccounting(scratch_capacity=1)
    accounting.install_request("req", layer_page_counts={0: 2})
    accounting.complete_warm_handoff("req", {0: {1}})

    swap = PendingSwap(
        request_id="req",
        layer_index=0,
        incoming_page_id=0,
        victim_page_id=1,
        p_block_id=10,
        d_block_id=20,
        scratch_slot=0,
        required_fetch_seq=4,
        writeback_seq=7,
    )
    accounting.prepare_swap(swap)
    prepared = accounting.snapshot()
    assert prepared.prepared_pending_swaps == 1
    assert prepared.p_owned_prompt_pages == 1
    assert prepared.d_owned_prompt_pages == 1

    committed = accounting.commit_p(swap.key)
    assert committed.phase == PendingSwapPhase.P_COMMITTED
    p_committed = accounting.snapshot()
    assert p_committed.p_owned_prompt_pages == 1
    assert p_committed.d_owned_prompt_pages == 1
    accounting.assert_conserved()

    accounting.commit_d(swap.key)
    final = accounting.snapshot()
    assert final.p_committed_pending_swaps == 0
    assert final.scratch_pages_in_use == 0
    accounting.assert_conserved()


def test_swap_requires_warm_d_owned_victim_and_scratch_capacity():
    accounting = UnifiedKVPoolAccounting(scratch_capacity=0)
    accounting.install_request("req", layer_page_counts={0: 2})
    swap = PendingSwap(
        request_id="req",
        layer_index=0,
        incoming_page_id=0,
        victim_page_id=1,
        p_block_id=10,
        d_block_id=20,
        scratch_slot=0,
        required_fetch_seq=1,
        writeback_seq=2,
    )
    with pytest.raises(RuntimeError, match="victim page must be D-owned"):
        accounting.prepare_swap(swap)

    accounting.complete_warm_handoff("req", {0: {1}})
    with pytest.raises(MemoryError, match="scratch capacity"):
        accounting.prepare_swap(swap)


def test_row_metadata_cap_and_request_removal_are_quiescence_safe():
    accounting = UnifiedKVPoolAccounting(row_metadata_max_bytes=8)
    accounting.install_request("req", layer_page_counts={0: 1}, row_metadata_bytes=8)
    with pytest.raises(MemoryError, match="row metadata cap"):
        accounting.install_request(
            "other", layer_page_counts={0: 1}, row_metadata_bytes=1
        )
    with pytest.raises(RuntimeError, match="live ownership"):
        accounting.remove_request("req")

    accounting.complete_warm_handoff("req", {0: {0}})
    # Ownership is still live: removal is deliberately not a shortcut around
    # terminal request quiescence.
    with pytest.raises(RuntimeError, match="live ownership"):
        accounting.remove_request("req")


def test_transport_usage_and_wait_metrics_are_bounded():
    accounting = UnifiedKVPoolAccounting(staging_capacity=2, scratch_capacity=1)
    accounting.set_staging_pages(2)
    accounting.record_transient_fallback(3)
    accounting.record_bounded_wait(11)
    assert accounting.snapshot().transport_pages_in_use == 2
    assert accounting.snapshot().transient_admission_fallbacks == 3
    assert accounting.snapshot().bounded_wait_time_ns == 11
    with pytest.raises(ValueError):
        accounting.set_staging_pages(3)
