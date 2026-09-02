# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Guards for the admission replay harness (admission_replay.py).

The harness exists to measure the admission worker's host phases without a
full P/D benchmark. Its failure mode is silent: if the synthetic workload
degenerates to "every page already resident", the plan emits no remaps and the
enqueue / patch / commit phases time nothing while still printing plausible
numbers. These tests assert the workload actually exercises those phases.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from vllm.v1.unified_kv.worker_lru import cpp_worker_lru_module

# The harness is a script, not a package module (tests/ has no __init__.py), so
# load it by path rather than by import.
_SPEC = importlib.util.spec_from_file_location(
    "ukv_admission_replay", Path(__file__).with_name("admission_replay.py")
)
_replay = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _replay
_SPEC.loader.exec_module(_replay)

_rotate_selection = _replay._rotate_selection
_synthetic_task = _replay._synthetic_task
run = _replay.run

CPP = cpp_worker_lru_module()
pytestmark = pytest.mark.skipif(
    CPP is None or not torch.cuda.is_available(),
    reason="needs the unified_kv_lru extension and a GPU",
)

# Small enough to stay fast; the shapes, not the volume, are what matter.
SMALL = dict(
    num_requests=4,
    topk_width=64,
    pages_per_request=256,
    tokens_per_page=64,
    storage_block_size=8,
    reuse_frac=0.9,
)


def _task():
    return _synthetic_task(device=torch.device("cuda:0"), **SMALL)


def test_synthetic_row_is_only_partially_resident():
    """A fully backed row would make every page a hit and time nothing."""
    task = _task()
    row = task["block_table_cpu"]
    backed = (row >= 0).sum(dim=1)
    assert (backed > 0).all(), "no page is backed; the plan would have no victims"
    assert (backed < row.shape[1]).all(), (
        "every page is backed, so no selection can miss"
    )


def test_rotation_keeps_selection_distinct_and_in_range():
    """Duplicates would be deduped away and shrink the effective width."""
    task = _task()
    _rotate_selection(task)
    selection = task["page_ids"].cpu()
    assert selection.shape == (SMALL["num_requests"], SMALL["topk_width"])
    for row in selection:
        assert len(set(row.tolist())) == len(row), "duplicate pages selected"
        assert int(row.min()) >= 0
        assert int(row.max()) < SMALL["pages_per_request"]
    # remote_pages is the miss-candidate list and must mirror the selection.
    assert torch.equal(selection, task["remote_pages"].cpu())


def test_rotation_carries_locality():
    """Without held-over pages the plan evicts on ~everything (30x too slow)."""
    task = _task()
    _rotate_selection(task)
    first = task["page_ids"].cpu().clone()
    _rotate_selection(task)
    second = task["page_ids"].cpu()
    overlap = [
        len(set(a.tolist()) & set(b.tolist())) for a, b in zip(first, second)
    ]
    expected = int(SMALL["topk_width"] * SMALL["reuse_frac"])
    assert min(overlap) >= expected, (
        f"selection overlap {min(overlap)} below the requested {expected}"
    )


def test_rotate_mode_plans_remaps_every_iteration():
    """The core guard: a degenerate loop reports empty phases as if real."""
    _, counts = run(_task(), iters=6, warmup=2, mode="rotate")
    assert counts, "no measured iterations"
    assert all(c > 0 for c in counts), f"iterations planned no remaps: {counts}"


def test_reset_mode_replays_an_identical_task_each_iteration():
    """reset restores the pre-state, so every iteration must plan the same work.

    (The table is legitimately patched when the loop ends -- the restore runs at
    the START of an iteration. Identical per-iteration remap counts are the
    property that actually matters for A/B use.)
    """
    task = _task()
    _rotate_selection(task)  # freeze one selection, then stop rotating
    _, counts = run(task, iters=4, warmup=0, mode="reset")
    assert len(set(counts)) == 1, f"reset mode drifted across iterations: {counts}"
    assert counts[0] > 0
