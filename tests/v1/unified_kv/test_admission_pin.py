# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Admission worker core pinning: rank-indexed targets must not collide.

Two admission threads pinned to one physical core time-share it; the
straggling TP ranks then gate every allreduce and decode runs ~2.3x slower
for the whole run (the historical ~35ms/~90ms TPOT bimodality).
"""

import pytest

from vllm.v1.unified_kv import worker_placement
from vllm.v1.unified_kv.worker_placement import _admission_pin_core


def _physical_core(cpu: int) -> frozenset:
    siblings = worker_placement._read_cpulist(
        f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    )
    return frozenset(siblings) if siblings else frozenset({cpu})


@pytest.mark.parametrize("main_cpu", [0, 96])
def test_rank_indexed_pins_are_distinct(monkeypatch, main_cpu):
    """Ranks 0..3 pick pairwise-distinct physical cores for any main CPU."""

    def fake_current_cpu():
        return main_cpu

    monkeypatch.setattr(worker_placement, "_current_cpu", fake_current_cpu)

    ranks = list(range(4))
    it = iter(ranks)

    import vllm.distributed.parallel_state as ps

    monkeypatch.setattr(ps, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(
        ps, "get_tensor_model_parallel_rank", lambda: next(it, 3)
    )

    picks = [_admission_pin_core() for _ in ranks]
    assert all(p is not None for p in picks)
    cores = [_physical_core(p) for p in picks]
    assert len({c for c in cores}) == len(cores), (
        f"admission pins collide across ranks: {picks}"
    )
    # The worker must not share a physical core with its own main thread.
    main_core = _physical_core(main_cpu)
    assert all(c != main_core for c in cores)


def test_uninitialized_falls_back_to_hash(monkeypatch):
    """Without parallel state the pid-hash fallback still returns a core."""
    monkeypatch.setattr(worker_placement, "_current_cpu", lambda: 0)
    import vllm.distributed.parallel_state as ps

    monkeypatch.setattr(ps, "model_parallel_is_initialized", lambda: False)
    pick = _admission_pin_core()
    assert pick is not None
    assert _physical_core(pick) != _physical_core(0)
