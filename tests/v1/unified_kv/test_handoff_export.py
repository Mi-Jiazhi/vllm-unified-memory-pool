# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt exports taken at the producer handoff: scheduler hook and pins."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from tests.v1.unified_kv.test_c4a_permutation_manager import (
    BLOCK_SIZE,
    C4A_GROUPS,
    INDEXER_GROUP,
    _admit,
    _manager,
    _request,
    _rows,
)
from vllm.v1.request import RequestStatus
from vllm.v1.unified_kv.finalize import UnifiedKVHandoffPrefix

pytestmark = pytest.mark.cpu_test


def _free(case: str, params: dict | None = None):
    scheduler = create_scheduler()
    connector = Mock()
    handoff = SimpleNamespace(handoff_epoch=1)
    connector.get_unified_kv_producer_handoff.return_value = (
        None if case == "consumer" else handoff
    )
    connector.on_unified_kv_handoff.return_value = case != "not_queued"
    scheduler.connector = connector
    scheduler.unified_kv_store_export_at_handoff = case != "off"
    scheduler._connector_finished = lambda request: (case != "no_delay", params)
    [request] = create_requests(num_requests=1, num_tokens=300)
    scheduler.add_request(request)
    connector.reset_mock()
    request.status = (
        RequestStatus.FINISHED_ABORTED
        if case == "abort"
        else RequestStatus.FINISHED_LENGTH_CAPPED
    )
    scheduler._free_request(request)
    return request, connector, handoff


def test_free_request_queues_handoff_export_and_hold_together():
    request, connector, handoff = _free("producer")
    names = [name for name, _, _ in connector.mock_calls]
    assert names == [
        "get_unified_kv_producer_handoff",
        "on_unified_kv_handoff",
        "hold_peer_fetch_binding",
    ]
    [prefix] = connector.on_unified_kv_handoff.call_args.args
    assert isinstance(prefix, UnifiedKVHandoffPrefix)
    assert prefix.request is request and prefix.handoff is handoff
    assert prefix.num_tokens == request.num_prompt_tokens == 300
    connector.hold_peer_fetch_binding.assert_called_once_with(request.request_id)


@pytest.mark.parametrize("case", ["consumer", "abort", "off", "no_delay"])
def test_free_request_offers_no_handoff_export(case):
    _, connector, _ = _free(case)
    connector.on_unified_kv_handoff.assert_not_called()
    connector.hold_peer_fetch_binding.assert_not_called()


def test_free_request_holds_nothing_when_no_export_queued():
    _, connector, _ = _free("not_queued")
    connector.on_unified_kv_handoff.assert_called_once()
    connector.hold_peer_fetch_binding.assert_not_called()


@pytest.mark.parametrize("case", ["producer", "not_queued", "off", "abort"])
def test_free_request_tells_the_consumer_only_of_a_queued_export(case):
    params = {"remote_engine_id": "producer"}
    _free(case, params)
    assert params.pop("ukv_prompt_exported", False) is (case == "producer")
    assert params == {"remote_engine_id": "producer"}


def test_handoff_pins_survive_warm_release(monkeypatch):
    manager = _manager(monkeypatch, caching=True, permute=False)
    pool = manager.block_pool
    num_pages = 12
    request = _request("A", num_pages * BLOCK_SIZE + 9)
    _admit(manager, request)
    rows = _rows(manager, "A")
    indexer = list(rows[INDEXER_GROUP][:num_pages])
    # Page 2 warm in every C4A layer (a whole bundle block), page 5 in one.
    whole, partial = rows[0][2], rows[0][5]
    prefix = UnifiedKVHandoffPrefix(
        request, request.num_prompt_tokens, manager, handoff=None
    )
    lease = prefix.pin(num_pages * BLOCK_SIZE, [None] * (INDEXER_GROUP + 1))
    assert all(block.ref_cnt == 2 for block in indexer)
    free_before = pool.get_num_free_blocks()

    # WARM_DONE: the indexer group whole, the warm C4A pages.
    released = manager.release_unified_kv_pages(
        "A",
        {
            INDEXER_GROUP: list(range(num_pages)),
            **{group: [2] for group in C4A_GROUPS},
            C4A_GROUPS[0]: [2, 5],
        },
    )
    assert len(released[INDEXER_GROUP]) == num_pages
    # Held by the export alone, none of them reached the free queue.
    assert pool.get_num_free_blocks() == free_before
    assert all(block.ref_cnt == 1 for block in indexer)
    assert whole.ref_cnt == 1
    assert partial.ref_cnt == len(C4A_GROUPS)

    lease.release()
    assert all(block.ref_cnt == 0 for block in indexer)
    assert whole.ref_cnt == 0
    assert pool.get_num_free_blocks() == free_before + num_pages + 1
    # Back in the free queue with their keys: the prompt still hits.
    manager.free(request)
    probe = _request("B", num_pages * BLOCK_SIZE + 9)
    _, hit_tokens = manager.coordinator.find_longest_cache_hit(
        probe.block_hashes, num_pages * BLOCK_SIZE
    )
    assert hit_tokens == num_pages * BLOCK_SIZE


def test_handoff_export_resolves_permuted_rows_when_keys_evicted_or_deferred(
    monkeypatch,
):
    """Under C4A_PERMUTE + C4A_PERMUTE_KEYS=evict (or deferred post_dispatch),
    UnifiedKVHandoffPrefix.pin must resolve the post-permutation row[page]
    blocks directly instead of reading stale pre-permutation APC keys!"""
    import numpy as np

    from tests.v1.unified_kv.test_c4a_permutation_manager import (
        NUM_LAYERS,
        SlotBytes,
        _random_warm,
    )
    from vllm.v1.unified_kv.c4a_permutation import plan_c4a_permutation

    manager = _manager(monkeypatch, caching=True, permute=True)
    num_pages = 8
    request = _request("P", num_pages * BLOCK_SIZE + 5)
    _admit(manager, request)
    slots = SlotBytes()
    slots.write_prompt(manager, "P")

    layout = manager.get_unified_kv_c4a_layout("P", request.num_prompt_tokens)
    assert layout is not None
    first, total_pages, block_ids = layout
    warm = _random_warm(np.random.default_rng(11), total_pages)
    plan = plan_c4a_permutation(warm, total_pages, first)
    slots.permute(plan, block_ids, first)

    # Settle row tables ONLY, deferring key eviction (so stale pre-permute keys
    # still sit in cached_block_hash_to_block!)
    key_work = manager.permute_unified_kv_pages(
        request, plan, key_mode="evict", defer_keys=True
    )
    assert key_work is not None

    prefix = UnifiedKVHandoffPrefix(
        request, request.num_prompt_tokens, manager, handoff=None
    )
    lease = prefix.pin(num_pages * BLOCK_SIZE, [None] * (INDEXER_GROUP + 1))
    assert lease.relocated_pages == 0
    for group in range(NUM_LAYERS):
        for page in range(num_pages):
            exported_blk = lease.block_ids[group][page]
            assert slots.page[(group, exported_blk)] == page
    key_work()
    lease.release()
    manager.free(request)


def test_handoff_prefix_refuses_pins_beyond_the_prompt(monkeypatch):
    manager = _manager(monkeypatch, caching=True, permute=False)
    request = _request("A", 4 * BLOCK_SIZE)
    _admit(manager, request)
    prefix = UnifiedKVHandoffPrefix(request, 3 * BLOCK_SIZE, manager, handoff=None)
    with pytest.raises(ValueError, match="beyond_handoff_prefix"):
        prefix.pin(4 * BLOCK_SIZE, [None] * (INDEXER_GROUP + 1))
    manager.free(request)
