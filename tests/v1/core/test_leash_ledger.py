# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest

from vllm.v1.core.sched.leash import LeashLedger
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)

NUM_BLOCKS = 10_001


def _manager(cls, block_size, window=None, bundled=False):
    manager = object.__new__(cls)
    manager.block_pool = SimpleNamespace()
    manager.block_size = block_size
    if window is not None:
        manager.sliding_window = window
    manager.bundle_allocator = object() if bundled else None
    return manager


class _Coordinator:
    def __init__(self):
        self.single_type_managers = (
            _manager(FullAttentionManager, 256),
            _manager(FullAttentionManager, 64, bundled=True),
            _manager(FullAttentionManager, 64, bundled=True),
            _manager(SlidingWindowManager, 64, window=128),
            _manager(SlidingWindowManager, 8, window=8),
        )
        self.block_pool = SimpleNamespace(num_gpu_blocks=NUM_BLOCKS)
        self.held: dict[str, dict] = {}

    def get_num_held_blocks_by_pool(self, request_id):
        return self.held.get(request_id, {})


def _request(request_id, num_tokens, remote_decode=True):
    return SimpleNamespace(
        request_id=request_id,
        num_tokens=num_tokens,
        num_prompt_tokens=num_tokens,
        kv_transfer_params={"do_remote_decode": remote_decode},
    )


def test_budgets_follow_lend_fraction():
    ledger = LeashLedger(_Coordinator(), 0.75, 8192, pipeline_depth=2)
    capacity = NUM_BLOCKS - 1
    assert ledger.capacity == {None: capacity}
    assert ledger.lend_budget == {None: int(capacity * 0.75)}
    local = capacity * (1 - 0.75 - 0.02)
    # Workspace per token: 1/64 + 1/8; slice capped at half the local budget.
    per_tok = 1 / 64 + 1 / 8
    assert ledger.token_budget == int(0.5 * local / (per_tok * 2))
    assert ledger.workspace[None] <= 0.5 * local + 2 * 2
    assert ledger.local_budget[None] == int(local) - ledger.workspace[None]


def test_reserve_release_and_admission():
    ledger = LeashLedger(_Coordinator(), 0.5, 8192, pipeline_depth=2)
    request = _request("a", 64 * 100)
    # 25 blocks of group 0, 100 shared C4A blocks, window tails 3 + 2.
    assert ledger.request_blocks(request) == {None: 25 + 100 + 3 + 2}
    assert ledger.can_admit(request)
    ledger.reserve(request)
    ledger.reserve(request)
    assert ledger.reserved_total[None] == 130
    ledger.release("a")
    ledger.release("a")
    assert ledger.reserved_total[None] == 0

    huge = _request("b", 64 * ledger.local_budget[None])
    assert not ledger.can_admit(huge)
    assert ledger.admit_blocked == 1


def test_lend_gate_counts_held_blocks():
    coordinator = _Coordinator()
    ledger = LeashLedger(coordinator, 0.1, 8192, pipeline_depth=2)
    request = _request("c", 64 * 400)
    assert ledger.lend_fits(request)
    coordinator.held["x"] = {None: ledger.lend_budget[None] - 100}
    ledger.add_lent("x")
    assert not ledger.lend_fits(request)
    ledger.drop_lent("x")
    assert ledger.lend_fits(request)
    assert ledger.stats(0)["lent_blocks"] == 0


def test_rejects_bad_fraction():
    with pytest.raises(ValueError):
        LeashLedger(_Coordinator(), 1.0, 8192, pipeline_depth=2)
