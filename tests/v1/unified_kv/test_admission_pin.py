# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Admission worker core pinning: rank-indexed targets must not collide.

Two admission threads pinned to one physical core time-share it; the
straggling TP ranks then gate every allreduce and decode runs ~2.3x slower
for the whole run (the historical ~35ms/~90ms TPOT bimodality).
"""

import pytest

from vllm.v1.unified_kv import worker_placement
from vllm.v1.unified_kv.worker_placement import _admission_pin_cores


def _physical_core(cpu: int) -> frozenset:
    siblings = worker_placement._read_cpulist(
        f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    )
    return frozenset(siblings) if siblings else frozenset({cpu})


@pytest.mark.parametrize("main_cpu", [0, 96])
@pytest.mark.parametrize("lanes", [1, 3])
def test_rank_indexed_pins_are_distinct(monkeypatch, main_cpu, lanes):
    """Ranks 0..3 x lanes pick pairwise-distinct physical cores.

    Lanes are as dangerous as ranks here: three admission threads in one
    process sharing a core would serialize the very pipeline the lanes exist
    to parallelize, and collisions across ranks reproduce the allreduce
    straggler.
    """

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

    picks: list[int] = []
    for _ in ranks:
        got = _admission_pin_cores(lanes)
        assert got is not None and len(got) == lanes
        picks.extend(got)
    cores = [_physical_core(p) for p in picks]
    assert len({c for c in cores}) == len(cores), (
        f"admission pins collide across ranks/lanes: {picks}"
    )
    # The worker must not share a physical core with its own main thread.
    main_core = _physical_core(main_cpu)
    assert all(c != main_core for c in cores)


def test_uninitialized_falls_back_to_hash(monkeypatch):
    """Without parallel state the pid-hash fallback still returns cores."""
    monkeypatch.setattr(worker_placement, "_current_cpu", lambda: 0)
    import vllm.distributed.parallel_state as ps

    monkeypatch.setattr(ps, "model_parallel_is_initialized", lambda: False)
    picks = _admission_pin_cores(3)
    assert picks is not None and len(picks) == 3
    assert len({_physical_core(p) for p in picks}) == 3
    assert all(_physical_core(p) != _physical_core(0) for p in picks)
